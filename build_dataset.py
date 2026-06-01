"""Build a per-task aligned-and-trimmed dataset.

Output structure
----------------
    dataset/
      <task>/
        cam1/
          video.mp4        trimmed to sync window; stream-copied, every input
                           stream preserved (-map 0): video, audio, gpmd track
          gyro.csv         real_t_ns within sync window, native rate (~1576 Hz)
          accel.csv        real_t_ns within sync window, native rate (~200 Hz)
          meta.json        adjusted alignment, trim provenance, QR-fit info
        cam2/ ...  cam3/ ...
        task_meta.json     sync window, fps, reference cam, source alignment

Trim semantics
--------------
The sync window is the intersection of all cameras' recording extents in
real time:

    t_window = [ max(cam_start_real_t), min(cam_end_real_t) ]

For each cam, ffmpeg trims with `-c copy -map 0`, so:
  - all original streams (video bitstream, audio if any, gpmd telemetry)
    are copied byte-for-byte — no re-encode, no quality loss, no lost
    metadata
  - the video starts at the FIRST KEYFRAME at or after the requested seek
    time (GoPro GOP ≈ 1s, so up to ~1s of frames at the leading edge are
    intentionally dropped — they would have required re-encoding to keep)
  - the video ends at the requested end time (precise)
  - IMU CSVs are trimmed sample-precisely to the sync window

Adjusted alignment
------------------
The original alignment said:  real_t_ns = a · orig_frame_idx + b
After trim, the first frame of the trimmed video is original frame K
(where K = first_keyframe_pts_s · fps). The trimmed-video alignment is:

    real_t_ns = a · trimmed_frame_idx + trimmed_b_ns
    where trimmed_b_ns = a · K + b

The meta.json carries both the original b and the trimmed b_ns, plus the
keyframe snap delta in ms so you can see how much was given up.

Usage
-----
    python build_dataset.py                       # all 3 tasks
    python build_dataset.py --tasks box           # one task
    python build_dataset.py --out-dir /Volumes/EXT/dataset
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av


CAMS = ["cam1", "cam2", "cam3"]


def detect_fps(chapters: list[Path]) -> Fraction:
    container = av.open(str(chapters[0]))
    fps = container.streams.video[0].average_rate
    container.close()
    return fps


def chapter_total_frames(chapters: list[Path]) -> int:
    total = 0
    for c in chapters:
        container = av.open(str(c))
        v = container.streams.video[0]
        n = int(round(float(v.duration * v.time_base) * float(v.average_rate)))
        total += n
        container.close()
    return total


def sync_window_ns(task: str, align: dict, video_base: Path
                   ) -> tuple[int, int]:
    """Intersection of all cams' recording extents, in real_t_ns."""
    starts, ends = [], []
    for name, p in align["cameras"].items():
        a, b = p["a_ns_per_frame"], p["b_ns"]
        chapters = sorted((video_base / f"{name}_{task}").glob("GX*.MP4"))
        if not chapters:
            continue
        n = chapter_total_frames(chapters)
        starts.append(b)
        ends.append(a * n + b)
    return int(max(starts)), int(min(ends))


def write_concat_list(chapters: list[Path], path: Path) -> None:
    path.write_text("".join(f"file '{c.resolve()}'\n" for c in chapters))


def find_keyframe_at_or_after(chapters: list[Path], seek_s: float) -> float:
    """Return the smallest video keyframe PTS (in seconds, in the concat'd
    input timeline) that is >= seek_s.

    Uses `ffprobe -skip_frame nokey` so we only enumerate keyframes — fast
    even on multi-chapter 8-min recordings."""
    list_file = Path(f"/tmp/build_dataset_kfprobe.concat.txt")
    write_concat_list(chapters, list_file)
    try:
        p = subprocess.run([
            "ffprobe", "-v", "error",
            "-skip_frame", "nokey",
            "-select_streams", "v:0",
            "-show_entries", "frame=pts_time",
            "-of", "csv=p=0",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
        ], capture_output=True, text=True, check=True)
    finally:
        list_file.unlink(missing_ok=True)
    kfs = sorted(float(s) for s in p.stdout.split() if s)
    for t in kfs:
        if t >= seek_s:
            return t
    raise RuntimeError(f"no keyframe at or after {seek_s}s in concat'd input")


def trim_video(chapters: list[Path], start_s: float, end_s: float,
               out_path: Path) -> None:
    """Stream-copy a [start_s, end_s] slice of the concat'd chapters into
    out_path. `-map 0` keeps every original stream verbatim."""
    list_file = out_path.with_suffix(".concat.txt")
    write_concat_list(chapters, list_file)
    try:
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats", "-y",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-ss", f"{start_s:.6f}",
            "-to", f"{end_s:.6f}",
            "-c", "copy",
            "-map", "0",
            "-movflags", "+faststart",
            str(out_path),
        ], check=True)
    finally:
        list_file.unlink(missing_ok=True)


def trim_csv(in_path: Path, out_path: Path,
             t_start_ns: int, t_end_ns: int) -> int:
    """Keep CSV rows whose first column (real_t_ns) is in [t_start, t_end].

    Comment lines (starting with '#') and the header row pass through
    untouched. Returns the number of data rows kept."""
    kept = 0
    with open(in_path) as fin, open(out_path, "w") as fout:
        header_done = False
        for line in fin:
            if not header_done:
                fout.write(line)
                if not line.startswith("#"):
                    header_done = True
                continue
            t_ns = int(line.split(",", 1)[0])
            if t_start_ns <= t_ns <= t_end_ns:
                fout.write(line)
                kept += 1
    return kept


def probe_trimmed(video_path: Path, fps: Fraction) -> tuple[int, float]:
    """Return (n_frames, duration_s) for the trimmed video."""
    container = av.open(str(video_path))
    v = container.streams.video[0]
    dur_s = float(v.duration * v.time_base)
    container.close()
    n = int(round(dur_s * float(fps)))
    return n, dur_s


def build_one_cam(task: str, cam: str, align: dict, video_base: Path,
                  imu_dir: Path, task_out: Path,
                  t_window_ns: tuple[int, int]) -> dict:
    params = align["cameras"][cam]
    a, b = params["a_ns_per_frame"], params["b_ns"]
    t_start_ns, t_end_ns = t_window_ns

    chapters = sorted((video_base / f"{cam}_{task}").glob("GX*.MP4"))
    if not chapters:
        raise FileNotFoundError(f"no chapters in {video_base}/{cam}_{task}")
    fps = detect_fps(chapters)

    # Cam-local seek times — where in this cam's video timeline to cut.
    seek_start_s = max(0.0, (t_start_ns - b) / 1e9)
    seek_end_s = (t_end_ns - b) / 1e9
    kf_start_s = find_keyframe_at_or_after(chapters, seek_start_s)

    print(f"  {cam}: seek={seek_start_s:.3f}..{seek_end_s:.3f}s  "
          f"keyframe-start={kf_start_s:.3f}s  "
          f"(snap={(kf_start_s-seek_start_s)*1000:.0f}ms)",
          file=sys.stderr, flush=True)

    cam_out = task_out / cam
    cam_out.mkdir(parents=True, exist_ok=True)
    video_out = cam_out / "video.mp4"

    trim_video(chapters, kf_start_s, seek_end_s, video_out)

    n_frames, dur_s = probe_trimmed(video_out, fps)
    first_orig_idx = int(round(kf_start_s * float(fps)))
    b_trimmed = a * first_orig_idx + b

    gyro_kept = trim_csv(imu_dir / f"{task}_{cam}_gyro.csv",
                         cam_out / "gyro.csv", t_start_ns, t_end_ns)
    accel_kept = trim_csv(imu_dir / f"{task}_{cam}_accel.csv",
                          cam_out / "accel.csv", t_start_ns, t_end_ns)

    meta = {
        "task": task,
        "cam": cam,
        "fps": f"{fps.numerator}/{fps.denominator}",
        "fps_float": float(fps),
        "trimmed_video": {
            "filename": "video.mp4",
            "n_frames": n_frames,
            "duration_s": dur_s,
            "first_frame_real_t_ns": int(b_trimmed),
            "last_frame_real_t_ns": int(a * (n_frames - 1) + b_trimmed),
        },
        "alignment_formula":
            "real_t_ns = a_ns_per_frame * trimmed_frame_idx + trimmed_b_ns",
        "alignment": {
            "a_ns_per_frame": a,
            "trimmed_b_ns": b_trimmed,
            "original_b_ns": b,
            "first_frame_orig_idx": first_orig_idx,
        },
        "trim_provenance": {
            "sync_window_real_t_ns": [t_start_ns, t_end_ns],
            "requested_seek_start_s": seek_start_s,
            "actual_keyframe_start_s": kf_start_s,
            "keyframe_snap_ms": (kf_start_s - seek_start_s) * 1000,
            "seek_end_s": seek_end_s,
        },
        "qr_fit": {
            "n_total": params["n_total"],
            "n_inliers": params["n_inliers"],
            "residual_rms_ns": params["residual_rms_ns"],
            "residual_max_ns": params["residual_max_ns"],
            "estimated_fps": params["estimated_fps"],
            "frame_range": params["frame_range"],
        },
        "imu": {
            "gyro": {
                "filename": "gyro.csv",
                "n_samples": gyro_kept,
                "rate_hz_approx": gyro_kept / dur_s if dur_s > 0 else 0,
                "columns": ["real_t_ns", "mp4_pts_us", "gx", "gy", "gz"],
            },
            "accel": {
                "filename": "accel.csv",
                "n_samples": accel_kept,
                "rate_hz_approx": accel_kept / dur_s if dur_s > 0 else 0,
                "columns": ["real_t_ns", "mp4_pts_us", "ax", "ay", "az"],
            },
        },
        "source_chapters": [c.name for c in chapters],
    }
    if "slope_locked_from" in params:
        meta["qr_fit"]["slope_locked_from"] = params["slope_locked_from"]

    (cam_out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"     n_frames={n_frames}  dur={dur_s:.2f}s  "
          f"gyro={gyro_kept}  accel={accel_kept}  "
          f"-> {cam_out}", file=sys.stderr, flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="restrict to these task names (default: all)")
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    ap.add_argument("--imu-dir", type=Path, default=Path("fused"))
    ap.add_argument("--video-base", type=Path,
                    default=Path("/Users/pushpak/Desktop"))
    ap.add_argument("--out-dir", type=Path, default=Path("dataset"))
    args = ap.parse_args()

    align_files = sorted(args.alignments_dir.glob("*.json"))
    if args.tasks:
        align_files = [f for f in align_files if f.stem in args.tasks]
    if not align_files:
        sys.exit("no alignment .json files matched")

    for align_path in align_files:
        task = align_path.stem
        align = json.loads(align_path.read_text())
        print(f"\n=== {task} ===", file=sys.stderr, flush=True)

        t_start_ns, t_end_ns = sync_window_ns(task, align, args.video_base)
        dur_s = (t_end_ns - t_start_ns) / 1e9
        print(f"sync window: real_t = {t_start_ns/1e9:.3f}..{t_end_ns/1e9:.3f}s  "
              f"({dur_s:.3f}s)", file=sys.stderr, flush=True)

        task_out = args.out_dir / task
        task_out.mkdir(parents=True, exist_ok=True)
        cam_metas = {}

        for cam in CAMS:
            if cam not in align["cameras"]:
                print(f"  {cam}: not in alignment, skipping",
                      file=sys.stderr, flush=True)
                continue
            cam_metas[cam] = build_one_cam(
                task, cam, align, args.video_base, args.imu_dir,
                task_out, (t_start_ns, t_end_ns))

        task_meta = {
            "task": task,
            "sync_window_real_t_ns": [t_start_ns, t_end_ns],
            "sync_window_s": [t_start_ns / 1e9, t_end_ns / 1e9],
            "duration_s": dur_s,
            "reference_cam": align.get("reference", "cam1"),
            "cams": list(cam_metas.keys()),
            "alignment_source": str(align_path.resolve()),
            "format_notes": (
                "Per-cam alignment lives in <cam>/meta.json. The video and "
                "the gyro/accel CSVs in each cam folder all use the SAME "
                "global real_t_ns axis. Map a trimmed video frame i to real "
                "time via meta.alignment: real_t_ns = a_ns_per_frame * i + "
                "trimmed_b_ns. IMU rows already carry real_t_ns directly."
            ),
        }
        (task_out / "task_meta.json").write_text(
            json.dumps(task_meta, indent=2))
        print(f"-> wrote {task_out}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
