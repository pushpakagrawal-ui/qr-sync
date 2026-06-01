"""Add per-frame video timestamp CSVs to an existing sample/<task>/ folder.

For each cam in sample/<task>/:
  - probe cam<N>.mp4 to count actual frames N
  - apply that cam's QR-fit period a_ns_per_frame (from alignment json)
  - write cam<N>_video_times.csv with columns: frame_idx, t_seconds

The t_seconds is on the SAME real-world clock as the cam's gyro.csv and
accel.csv in the same folder. That eliminates the 17 ppm drift between
the MP4's nominal-PTS clock and the QR-measured actual capture clock.

No video re-encoding is done; this is a pure-metadata addition.

Usage:
    python generate_video_times.py --task box
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import av


CAMS = ["cam1", "cam2", "cam3"]


def count_video_frames(mp4_path: Path) -> int:
    """Frame count without decoding — uses container duration + fps."""
    container = av.open(str(mp4_path))
    v = container.streams.video[0]
    if v.frames:                       # if container stores it, use directly
        n = v.frames
    else:                              # fall back to duration × avg_rate
        n = int(round(float(v.duration * v.time_base) * float(v.average_rate)))
    container.close()
    return n


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--task", required=True)
    ap.add_argument("--sample-dir", type=Path, default=Path("sample"))
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    args = ap.parse_args()

    task_dir = args.sample_dir / args.task
    if not task_dir.exists():
        sys.exit(f"{task_dir} does not exist")
    align = json.loads(
        (args.alignments_dir / f"{args.task}.json").read_text())

    print(f"\n=== {args.task} ===", file=sys.stderr, flush=True)
    for cam in CAMS:
        mp4 = task_dir / f"{cam}.mp4"
        if not mp4.exists():
            print(f"  {cam}: {mp4} missing — skipping",
                  file=sys.stderr, flush=True)
            continue
        if cam not in align["cameras"]:
            print(f"  {cam}: not in alignment — skipping",
                  file=sys.stderr, flush=True)
            continue

        a = align["cameras"][cam]["a_ns_per_frame"]
        n_frames = count_video_frames(mp4)

        out = task_dir / f"{cam}_video_times.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame_idx", "t_seconds"])
            for k in range(n_frames):
                t_s = (a * k) / 1e9
                w.writerow([k, f"{t_s:.9f}"])

        last_t = (a * (n_frames - 1)) / 1e9
        print(f"  {cam}: {n_frames} frames  "
              f"period={a/1e6:.6f} ms  "
              f"first=0.000000000s  last={last_t:.9f}s  "
              f"-> {out.name}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
