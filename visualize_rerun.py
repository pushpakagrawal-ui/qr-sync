"""Visualize a synced task in Rerun.

Loads one task (box / cooking / packing) into the Rerun viewer with all 3
cameras and their IMU on a shared `real_time` timeline derived from the QR
alignment.

What gets logged
----------------
Per camera, per chapter MP4:
  world/<cam>/<chap>   AssetVideo (binary blob, logged static)
                       VideoFrameReference at each frame's real_time
                       — the viewer decodes frames on demand, so memory
                       stays low even for full-length recordings.

Per camera, per modality:
  gyro/<cam>/{x,y,z}   Scalars at native sample rate
  accel/<cam>/{x,y,z}  Scalars at native sample rate

A default blueprint puts the 3 cam views in a row on top and the 6
gyro+accel time-series views in two rows below, all linked to `real_time`.

Time math
---------
For each cam, the alignment JSON gives a, b such that
    real_t_ns = a · global_frame_idx + b
where `global_frame_idx` counts video frames since the start of chapter 0.
For chapter k starting at frame `chap_start_frame[k]`, a frame whose intra-
chapter index is `i` has global index `chap_start_frame[k] + i` and PTS
`i / fps` seconds within its chapter — which is exactly what
VideoFrameReference wants as its `seconds` field.

Usage
-----
    python visualize_rerun.py --task box                # 120s synced window
    python visualize_rerun.py --task cooking --full     # full recordings
    python visualize_rerun.py --task packing --no-spawn # connect manually
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import rerun as rr
import rerun.blueprint as rrb


CAMS = ["cam1", "cam2", "cam3"]
PREVIEW_HEIGHT = 720       # px; ~150 MB output per 8-min cam
PREVIEW_BITRATE = "3M"     # 3 Mbps target — plenty for 720p


def load_alignment(task: str, dir: Path) -> dict:
    return json.loads((dir / f"{task}.json").read_text())


def chapter_durations(chapters: list[Path]) -> tuple[list[int], Fraction]:
    """For each chapter, return its frame count, plus the (shared) fps."""
    counts, fps = [], None
    for chap in chapters:
        c = av.open(str(chap))
        v = c.streams.video[0]
        if v.duration is None:
            n = sum(1 for _ in c.decode(v))
        else:
            dur_s = float(v.duration * v.time_base)
            n = int(round(dur_s * float(v.average_rate)))
        if fps is None:
            fps = v.average_rate
        counts.append(n)
        c.close()
    return counts, fps


def load_imu_csv(path: Path, value_cols: list[str]
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Read real_t_ns + value columns from a fused/ CSV (skips '#' comment lines)."""
    t, vals = [], []
    with open(path, newline="") as fh:
        rows = (l for l in fh if not l.startswith("#"))
        for row in csv.DictReader(rows):
            t.append(int(float(row["real_t_ns"])))
            vals.append([float(row[c]) for c in value_cols])
    return np.asarray(t, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def ensure_preview(cam: str, task: str, video_base: Path,
                   preview_dir: Path, fps: Fraction) -> Path:
    """Build (or reuse) a single concatenated, downscaled MP4 per cam_task.

    Rerun's AssetVideo stores the whole MP4 in an Arrow Binary array, capped
    at 2 GB per blob (int32 offsets). GoPro chapters are ~4 GB each, so we
    pre-process: concat in order, scale to PREVIEW_HEIGHT, re-encode at CRF
    28. Result is ~500 MB for an 8-min cam — well under the cap, and quality
    stays fine for a visualizer.

    Output frame rate is locked to `fps` (the same rational the alignment was
    fit against) so global_frame_idx → preview_pts_seconds is exact.
    """
    preview = preview_dir / f"{cam}_{task}.mp4"
    # Reuse an existing preview only if it has a moov atom (i.e. wasn't left
    # over from a Ctrl+C'd encode). Cheap probe: ffprobe -show_format.
    if preview.exists():
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", str(preview)],
            capture_output=True, text=True,
        )
        if probe.returncode == 0:
            return preview
        print(f"  existing {preview.name} is corrupt — rebuilding",
              file=sys.stderr, flush=True)
        preview.unlink()

    chapters = sorted((video_base / f"{cam}_{task}").glob("GX*.MP4"))
    if not chapters:
        raise FileNotFoundError(f"no chapters in {video_base / f'{cam}_{task}'}")
    preview_dir.mkdir(parents=True, exist_ok=True)
    list_file = preview_dir / f"{cam}_{task}.concat.txt"
    list_file.write_text("".join(f"file '{c.resolve()}'\n" for c in chapters))
    # Write to a .tmp.mp4 sibling, rename atomically on success. If ffmpeg
    # gets Ctrl+C'd, the partial file keeps the .tmp.mp4 suffix and the
    # canonical filename never appears — next run rebuilds cleanly.
    tmp_preview = preview.with_name(preview.stem + ".tmp.mp4")

    # VideoToolbox hardware decode + encode on Apple Silicon: typically 5–10×
    # faster than software libx264 for 5K → 720p, with no perceptible quality
    # loss at the visualization bitrate.
    # VideoToolbox hardware decode + encode on Apple Silicon: typically 5–10×
    # faster than software libx264 for 5K → 720p, with no perceptible quality
    # loss at the visualization bitrate. `-loglevel warning -stats` keeps
    # noise low but streams live "frame=NNN fps=…" progress to stderr.
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats", "-y",
        "-hwaccel", "videotoolbox",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-vf", f"scale=-2:{PREVIEW_HEIGHT}",
        "-r", f"{fps.numerator}/{fps.denominator}",
        "-c:v", "h264_videotoolbox", "-b:v", PREVIEW_BITRATE,
        "-an", "-movflags", "+faststart",
        str(tmp_preview),
    ]
    src_gb = sum(c.stat().st_size for c in chapters) / 1e9
    print(f"  building preview {preview.name}  "
          f"({src_gb:.1f} GB orig -> {PREVIEW_HEIGHT}p, hw-encoded)…",
          file=sys.stderr, flush=True)
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        tmp_preview.unlink(missing_ok=True)
        raise
    tmp_preview.rename(preview)
    list_file.unlink()
    return preview


def log_cam_video(cam: str, task: str, params: dict, fps: Fraction,
                  video_base: Path, preview_dir: Path,
                  decimate_fps: float,
                  t_window_ns: tuple[int, int] | None) -> None:
    """Log one AssetVideo per cam (the concatenated preview) plus
    VideoFrameReferences on `real_time` at the requested decimation."""
    preview = ensure_preview(cam, task, video_base, preview_dir, fps)
    total_frames = sum(chapter_durations(
        sorted((video_base / f"{cam}_{task}").glob("GX*.MP4")))[0])

    a = params["a_ns_per_frame"]
    b = params["b_ns"]
    decim_stride = max(1, int(round(float(fps) / decimate_fps)))

    ent = f"world/{cam}"
    rr.log(ent, rr.AssetVideo(path=str(preview)), static=True)

    global_idx = np.arange(0, total_frames, decim_stride, dtype=np.int64)
    real_ns = (a * global_idx + b).astype(np.int64)
    if t_window_ns is not None:
        lo, hi = t_window_ns
        keep = (real_ns >= lo) & (real_ns <= hi)
        global_idx = global_idx[keep]
        real_ns = real_ns[keep]

    # in the preview, frame N sits at exactly N / fps seconds (we forced CFR)
    secs = global_idx.astype(np.float64) / float(fps)

    rr.send_columns(
        ent,
        indexes=[rr.TimeColumn("real_time", duration=1e-9 * real_ns)],
        columns=rr.VideoFrameReference.columns_secs(seconds=secs),
    )

    print(f"  {cam}: preview={preview.stat().st_size/1e6:.0f} MB, "
          f"{total_frames} frames total, {len(real_ns)} refs in window",
          file=sys.stderr)


def log_cam_imu(cam: str, task: str, imu_dir: Path,
                t_window_ns: tuple[int, int] | None) -> None:
    for mod, cols in [("gyro", ["gx", "gy", "gz"]),
                      ("accel", ["ax", "ay", "az"])]:
        csv_path = imu_dir / f"{task}_{cam}_{mod}.csv"
        if not csv_path.exists():
            print(f"  {cam}/{mod}: missing {csv_path}", file=sys.stderr)
            continue
        t_ns, vals = load_imu_csv(csv_path, cols)
        if t_window_ns is not None:
            lo, hi = t_window_ns
            keep = (t_ns >= lo) & (t_ns <= hi)
            t_ns, vals = t_ns[keep], vals[keep]
        if len(t_ns) == 0:
            continue
        for j, ax in enumerate("xyz"):
            rr.send_columns(
                f"{mod}/{cam}/{ax}",
                indexes=[rr.TimeColumn("real_time", duration=1e-9 * t_ns)],
                columns=rr.Scalars.columns(scalars=vals[:, j]),
            )
        print(f"  {cam}/{mod}: {len(t_ns)} samples", file=sys.stderr)


def synced_window_ns(task: str, align: dict, video_base: Path
                     ) -> tuple[int, int]:
    """Real-time interval where all 3 cams have video frames.

    Each cam's recording covers frame 0 .. total_frames-1 in its own video
    timeline. Mapping those endpoints with (a, b) gives the cam's real-time
    span. The intersection is [max start, min end]."""
    starts, ends = [], []
    for name in align["cameras"]:
        p = align["cameras"][name]
        a, b = p["a_ns_per_frame"], p["b_ns"]
        chapters = sorted((video_base / f"{name}_{task}").glob("GX*.MP4"))
        if not chapters:
            continue
        counts, _ = chapter_durations(chapters)
        total = sum(counts)
        starts.append(b)
        ends.append(a * total + b)
    return int(max(starts)), int(min(ends))


def build_blueprint() -> rrb.Blueprint:
    cam_views = [
        rrb.Spatial2DView(name=cam.upper(), origin=f"world/{cam}",
                          contents=f"world/{cam}/**")
        for cam in CAMS
    ]
    gyro_views = [
        rrb.TimeSeriesView(name=f"gyro {cam}", contents=f"gyro/{cam}/**")
        for cam in CAMS
    ]
    accel_views = [
        rrb.TimeSeriesView(name=f"accel {cam}", contents=f"accel/{cam}/**")
        for cam in CAMS
    ]
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(*cam_views, name="cameras"),
            rrb.Horizontal(*gyro_views, name="gyroscope"),
            rrb.Horizontal(*accel_views, name="accelerometer"),
            row_shares=[3, 2, 2],
        ),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="expanded"),
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--task", required=True, choices=["box", "cooking", "packing"])
    ap.add_argument("--video-base", type=Path, default=Path("/Users/pushpak/Desktop"))
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    ap.add_argument("--imu-dir", type=Path, default=Path("fused"))
    ap.add_argument("--preview-dir", type=Path, default=Path("previews"),
                    help="where per-cam concatenated 720p MP4s live "
                         "(auto-generated on first run; reused thereafter)")
    ap.add_argument("--decimate-fps", type=float, default=3.0,
                    help="VideoFrameReference rate (the asset itself is full "
                         "resolution; this just controls how often the timeline "
                         "ticks a frame). Default 3.0.")
    ap.add_argument("--full", action="store_true",
                    help="log frames/IMU over the entire recording, not just "
                         "the 3-cam overlap window")
    ap.add_argument("--no-spawn", action="store_true",
                    help="don't auto-launch the viewer (just save the .rrd)")
    ap.add_argument("--rrd-dir", type=Path, default=Path("recordings"),
                    help="where to save the .rrd file")
    ap.add_argument("--memory-limit", type=str, default="8GB",
                    help="viewer memory cap (passed when spawning)")
    args = ap.parse_args()

    align = load_alignment(args.task, args.alignments_dir)

    # detect fps from cam1's first chapter (all three cams share it)
    cam1_chap0 = sorted((args.video_base / f"cam1_{args.task}").glob("GX*.MP4"))[0]
    _, fps = chapter_durations([cam1_chap0])

    t_window = None if args.full else synced_window_ns(
        args.task, align, args.video_base)
    print(f"task={args.task}  fps={float(fps):.4f}  "
          f"window={'full recording' if t_window is None else f'{t_window[0]/1e9:.2f}..{t_window[1]/1e9:.2f}s'}",
          file=sys.stderr)

    # Always log to a .rrd file on disk: avoids the gRPC proxy's 1 GiB buffer
    # cap, makes the recording reusable, and lets the viewer reload without
    # re-running the script.
    args.rrd_dir.mkdir(parents=True, exist_ok=True)
    rrd_path = args.rrd_dir / f"{args.task}.rrd"
    rr.init(f"gopro_sync_{args.task}",
            default_blueprint=build_blueprint())
    rr.save(str(rrd_path))

    for cam in CAMS:
        if cam not in align["cameras"]:
            print(f"  {cam}: not in alignment — skipping", file=sys.stderr)
            continue
        params = align["cameras"][cam]
        print(f"\n— {cam} —", file=sys.stderr)
        log_cam_video(cam, args.task, params, fps, args.video_base,
                      args.preview_dir, args.decimate_fps, t_window)
        log_cam_imu(cam, args.task, args.imu_dir, t_window)

    # Disconnect closes the .rrd sink and flushes pending writes — without it
    # the viewer can race against a partially-written file.
    rr.disconnect()
    print(f"\nsaved: {rrd_path}  ({rrd_path.stat().st_size/1e6:.0f} MB)",
          file=sys.stderr, flush=True)

    if not args.no_spawn:
        print(f"launching viewer with --memory-limit {args.memory_limit}…",
              file=sys.stderr, flush=True)
        subprocess.run(
            ["rerun", str(rrd_path), "--memory-limit", args.memory_limit],
            check=False,
        )
    else:
        print(f"open it with:  rerun {rrd_path} --memory-limit {args.memory_limit}",
              file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
