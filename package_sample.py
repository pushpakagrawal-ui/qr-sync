"""Build per-task sample dataset (no JSON sidecars, share-ready).

For each task, output:
  sample/<task>/
    cam<N>.mp4         1080p H.264, frame-precise trim to the sync window
    cam<N>_gyro.csv    t_seconds, gx, gy, gz   (t=0 == video PTS=0 for this cam)
    cam<N>_accel.csv   t_seconds, ax, ay, az
    README.txt

Frame-precise trim
------------------
The sync window is the intersection of all three cams' recording extents on
the shared real-time axis from the QR alignment:

    t_window = [ max(cam_start_real_t),  min(cam_end_real_t) ]

Each cam contributes the frames whose real-time lies inside that window:

    K_first  =  ceil ( (t_window_start - b) / a )    # first frame at or after window start
    K_last   =  floor( (t_window_end   - b) / a )    # last frame at or before window end

Frames [K_first, K_last] inclusive are re-encoded — no in-window frame is
dropped. Cross-cam drift at PTS=0 is bounded by **one video frame period
(~33 ms at 29.97 fps)**, which is the physical floor: the three cameras
captured frames on their own clocks and can never be sub-frame coincident.

Per-cam, the CSV's t_seconds origin is set to the video's first-frame
real_t, so:

    t_seconds = 0   ⇔   MP4 PTS = 0   ⇔   real_t = a * K_first + b

A receiver opens cam1.mp4 and cam1_gyro.csv side-by-side and sees both
starting at zero, perfectly aligned. Across cams, the same t_seconds value
refers to the same real-world instant within ~33 ms.

Streams preserved in the MP4
----------------------------
ffmpeg re-encodes video only. `-c:a copy` and `-c:d copy` preserve audio
and gpmd telemetry bit-for-bit, so a GPMF parser can still read GPS,
scene/face detection, and the native IMU+timestamps directly from the
trimmed MP4 — video↔gpmd alignment is preserved because ffmpeg applies
the same time shift to every stream during trim.

Usage
-----
    python package_sample.py                          # all 3 tasks
    python package_sample.py --tasks box              # one task
    python package_sample.py --height 720 --bitrate 8M   # smaller
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av


CAMS = ["cam1", "cam2", "cam3"]
DEFAULT_HEIGHT = 1080
DEFAULT_BITRATE = "15M"
MIN_TASK_GAP_S = 60.0   # a "task window" must be at least this long; anything
                        # shorter is presumed to be normal inter-QR spacing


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
    """Intersection of all cams' recording extents in real_t_ns."""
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


def task_window_ns(task: str, align: dict, decoded_dir: Path
                   ) -> tuple[int, int]:
    """Find the longest QR-free interval across the pooled QR observations
    from all cams, in real_t_ns.

    Each cam saw QRs during the sync-setup (start) and sync-verify (end)
    phases, with a long dead zone during the actual task. Pooling
    observations across all 3 cams and finding the largest gap isolates
    that dead zone — that's the task window.

    Falls back to the recording-overlap window if the largest gap is
    shorter than MIN_TASK_GAP_S (probably no real task gap exists, or
    QR observations are too sparse to tell).
    """
    pooled = []
    for cam_name, p in align["cameras"].items():
        a, b = p["a_ns_per_frame"], p["b_ns"]
        for csv_path in decoded_dir.glob(f"*_{task}_{cam_name}.csv"):
            with open(csv_path) as fh:
                r = csv.DictReader(fh)
                for row in r:
                    if row.get("t_ns"):   # decoded — has a QR timestamp
                        frame_idx = int(row["frame_idx"])
                        pooled.append(int(a * frame_idx + b))
    if len(pooled) < 2:
        raise RuntimeError(f"{task}: fewer than 2 QR observations across "
                           f"all cams — cannot detect task window")
    pooled.sort()
    diffs = [pooled[i + 1] - pooled[i] for i in range(len(pooled) - 1)]
    gap_idx = max(range(len(diffs)), key=lambda i: diffs[i])
    gap_start_ns = pooled[gap_idx]
    gap_end_ns = pooled[gap_idx + 1]
    gap_s = (gap_end_ns - gap_start_ns) / 1e9
    if gap_s < MIN_TASK_GAP_S:
        raise RuntimeError(f"{task}: largest QR gap is only {gap_s:.1f}s "
                           f"(< {MIN_TASK_GAP_S}s threshold) — no obvious "
                           f"task window. Use --task-start/--task-end to "
                           f"specify manually.")
    return gap_start_ns, gap_end_ns


def write_concat_list(chapters: list[Path], path: Path) -> None:
    path.write_text("".join(f"file '{c.resolve()}'\n" for c in chapters))


def trim_and_reencode(chapters: list[Path], seek_start_s: float,
                      seek_end_s: float, out_path: Path,
                      height: int, bitrate: str) -> None:
    """Re-encode video at given height/bitrate with frame-precise trim.
    Audio and data (gpmd) streams are copied as-is."""
    list_file = out_path.with_suffix(".concat.txt")
    tmp_out = out_path.with_name(out_path.stem + ".tmp.mp4")
    write_concat_list(chapters, list_file)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats", "-y",
        "-hwaccel", "videotoolbox",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        # output seek (after -i) → frame-precise; with re-encode there is
        # no keyframe-snap. Trim window is [seek_start_s, seek_end_s).
        "-ss", f"{seek_start_s:.9f}",
        "-to", f"{seek_end_s:.9f}",
        # video: re-encode at requested resolution
        "-map", "0:v:0",
        "-c:v", "h264_videotoolbox",
        "-b:v", bitrate,
        "-vf", f"scale=-2:{height}",
        # audio: keep bytes verbatim (if any)
        "-map", "0:a?", "-c:a", "copy",
        # gpmd telemetry: keep bytes verbatim
        "-map", "0:d?", "-c:d", "copy",
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        tmp_out.unlink(missing_ok=True)
        list_file.unlink(missing_ok=True)
        raise
    tmp_out.rename(out_path)
    list_file.unlink(missing_ok=True)


def trim_imu_csv(in_path: Path, out_path: Path,
                 first_real_t_ns: int, last_real_t_ns: int,
                 value_cols: list[str]) -> int:
    """Filter rows whose real_t_ns ∈ [first, last] and rewrite with
    t_seconds = (real_t_ns - first) / 1e9 as the first column."""
    kept = 0
    with open(in_path, newline="") as fin:
        reader = csv.DictReader(fin)
        with open(out_path, "w", newline="") as fout:
            writer = csv.writer(fout)
            writer.writerow(["t_seconds"] + value_cols)
            for row in reader:
                t_ns = int(row["real_t_ns"])
                if first_real_t_ns <= t_ns <= last_real_t_ns:
                    t_s = (t_ns - first_real_t_ns) / 1e9
                    writer.writerow(
                        [f"{t_s:.9f}"] +
                        [f"{float(row[c]):.6f}" for c in value_cols])
                    kept += 1
    return kept


def build_one_cam(task: str, cam: str, align: dict, video_base: Path,
                  imu_dir: Path, task_out: Path,
                  t_window_ns: tuple[int, int],
                  height: int, bitrate: str) -> tuple[int, int, int]:
    """Returns (n_frames, gyro_kept, accel_kept)."""
    params = align["cameras"][cam]
    a, b = params["a_ns_per_frame"], params["b_ns"]
    t_start_ns, t_end_ns = t_window_ns

    chapters = sorted((video_base / f"{cam}_{task}").glob("GX*.MP4"))
    if not chapters:
        raise FileNotFoundError(f"no chapters in {video_base}/{cam}_{task}")
    fps = detect_fps(chapters)
    fps_f = float(fps)

    # First frame whose real_t is ≥ sync_window_start; last frame whose
    # real_t is ≤ sync_window_end. No in-window frame is dropped.
    K_first = max(0, math.ceil((t_start_ns - b) / a))
    K_last = math.floor((t_end_ns - b) / a)
    if K_last < K_first:
        raise RuntimeError(f"{cam}: empty window K_first={K_first} K_last={K_last}")
    n_frames = K_last - K_first + 1

    first_real_t_ns = int(round(a * K_first + b))
    last_real_t_ns = int(round(a * K_last + b))

    # Frame i has PTS = i/fps in seconds. ffmpeg -to is exclusive, so the
    # end-seek time is the PTS of the first frame we DON'T want, i.e.
    # K_last + 1.
    seek_start_s = K_first / fps_f
    seek_end_s = (K_last + 1) / fps_f

    print(f"  {cam}: K=[{K_first}..{K_last}] = {n_frames} frames, "
          f"dur={n_frames/fps_f:.2f}s, "
          f"first_real_t={first_real_t_ns/1e9:.6f}s "
          f"(offset from window start: "
          f"{(first_real_t_ns - t_start_ns)/1e6:+.1f}ms)",
          file=sys.stderr, flush=True)

    video_out = task_out / f"{cam}.mp4"
    trim_and_reencode(chapters, seek_start_s, seek_end_s, video_out,
                      height, bitrate)

    # IMU window: align to the video's first-frame real_t so CSV t=0 ⇔ video
    # PTS=0 for this cam. Up to half an IMU period (~0.3 ms) of samples at
    # each edge may sit outside the video range — negligible vs the
    # cross-cam frame floor.
    gyro_kept = trim_imu_csv(
        imu_dir / f"{task}_{cam}_gyro.csv",
        task_out / f"{cam}_gyro.csv",
        first_real_t_ns, last_real_t_ns,
        ["gx", "gy", "gz"])
    accel_kept = trim_imu_csv(
        imu_dir / f"{task}_{cam}_accel.csv",
        task_out / f"{cam}_accel.csv",
        first_real_t_ns, last_real_t_ns,
        ["ax", "ay", "az"])
    print(f"     -> {video_out.name}  gyro={gyro_kept}  accel={accel_kept}",
          file=sys.stderr, flush=True)
    return n_frames, gyro_kept, accel_kept


def write_readme(task_out: Path, duration_s: float) -> None:
    text = f"""GoPro multi-camera synced dataset — task: {task_out.name}

Three cameras worn during the task:
  cam1.mp4 — head-mounted
  cam2.mp4 — left-wrist
  cam3.mp4 — right-wrist

Each camera's recording is paired with two CSVs:
  cam<N>_gyro.csv    columns: t_seconds, gx, gy, gz      (rad/s, ~1576 Hz)
  cam<N>_accel.csv   columns: t_seconds, ax, ay, az      (m/s^2, ~200 Hz)

Synchronization
---------------
All files in this folder cover the same ~{duration_s:.1f}-second window.

Within a single camera:
  t_seconds = 0 in the CSV  ==  MP4 PTS = 0 in the video, exactly.
  Sub-millisecond alignment, derived from each gpmd packet's MP4 PTS.

Across cameras:
  Same t_seconds value refers to the same real-world moment within
  ~33 ms (one video frame period). This is the physical floor — the
  three cameras captured frames on their own clocks and were aligned to
  a common timeline via a QR-code pulse seen by all three at recording
  time.

Metadata preserved
------------------
Video was re-encoded to 1080p H.264 (for size). Audio and the original
gpmd telemetry stream were copied bit-for-bit and remain inside each MP4.
A GoPro GPMF parser can read the gpmd track for GPS, face detection,
scene tags, and an independent copy of the IMU with the original camera
timestamps — sync with the video is preserved within the trimmed file.
"""
    (task_out / "README.txt").write_text(text)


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
    ap.add_argument("--out-dir", type=Path, default=Path("sample"))
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT,
                    help="video output height in pixels (default 1080)")
    ap.add_argument("--bitrate", default=DEFAULT_BITRATE,
                    help="video target bitrate (default 15M)")
    ap.add_argument("--decoded-dir", type=Path, default=Path("decoded"),
                    help="per-cam QR-decode CSVs (used to auto-detect the "
                         "task window as the longest QR-free interval).")
    ap.add_argument("--window", choices=["task", "sync"], default="task",
                    help="'task' (default): trim to the longest QR-free "
                         "interval — drops the start/end QR-setup phases. "
                         "'sync': trim to the full camera-overlap window — "
                         "includes the QR setup at both ends.")
    ap.add_argument("--task-start", type=float, default=None,
                    help="manual override: real_t (seconds) of task start")
    ap.add_argument("--task-end", type=float, default=None,
                    help="manual override: real_t (seconds) of task end")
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

        # The "sync window" = when all 3 cams were rolling. The "task window"
        # = the QR-free interval inside that. We always clip to the
        # intersection so we never ask for a frame the cam didn't record.
        sync_start_ns, sync_end_ns = sync_window_ns(task, align, args.video_base)
        print(f"sync window:  {sync_start_ns/1e9:.3f}..{sync_end_ns/1e9:.3f}s  "
              f"({(sync_end_ns-sync_start_ns)/1e9:.3f}s — when all 3 cams rolling)",
              file=sys.stderr, flush=True)

        if args.task_start is not None and args.task_end is not None:
            chosen_start_ns = int(args.task_start * 1e9)
            chosen_end_ns = int(args.task_end * 1e9)
            print(f"task window:  {chosen_start_ns/1e9:.3f}..{chosen_end_ns/1e9:.3f}s  "
                  f"(manual override)", file=sys.stderr, flush=True)
        elif args.window == "task":
            try:
                chosen_start_ns, chosen_end_ns = task_window_ns(
                    task, align, args.decoded_dir)
                print(f"task window:  {chosen_start_ns/1e9:.3f}..{chosen_end_ns/1e9:.3f}s  "
                      f"({(chosen_end_ns-chosen_start_ns)/1e9:.3f}s — auto, "
                      f"longest QR-free interval across all cams)",
                      file=sys.stderr, flush=True)
            except RuntimeError as e:
                print(f"  WARNING: {e}\n  falling back to full sync window",
                      file=sys.stderr, flush=True)
                chosen_start_ns, chosen_end_ns = sync_start_ns, sync_end_ns
        else:
            chosen_start_ns, chosen_end_ns = sync_start_ns, sync_end_ns

        # clamp to camera-overlap so every cam actually has frames
        t_start_ns = max(chosen_start_ns, sync_start_ns)
        t_end_ns = min(chosen_end_ns, sync_end_ns)
        dur_s = (t_end_ns - t_start_ns) / 1e9
        print(f"final trim:   {t_start_ns/1e9:.3f}..{t_end_ns/1e9:.3f}s  "
              f"({dur_s:.3f}s)", file=sys.stderr, flush=True)

        task_out = args.out_dir / task
        task_out.mkdir(parents=True, exist_ok=True)

        for cam in CAMS:
            if cam not in align["cameras"]:
                print(f"  {cam}: not in alignment, skipping",
                      file=sys.stderr, flush=True)
                continue
            build_one_cam(task, cam, align, args.video_base, args.imu_dir,
                          task_out, (t_start_ns, t_end_ns),
                          args.height, args.bitrate)

        write_readme(task_out, dur_s)
        print(f"-> wrote {task_out}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
