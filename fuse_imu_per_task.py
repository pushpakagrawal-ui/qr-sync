"""Fuse IMU CSVs onto the real-time axis, per task.

For each alignments/<task>.json, finds matching imu/<task>_<cam>.csv files
and produces fused/<task>_<cam>.csv with a leading `real_t_ns` column. Also
writes plots/<task>_imu_fused.png showing |gyro| and |accel| on the shared
real-time axis (a sanity-check that the three cams sit in the same time
frame).

The math (same as fuse_imu.py):

    frame_equiv  = (cam_t_us - anchor_us) * fps / 1e6
    real_t_ns    = a · frame_equiv + b

`anchor_us` = first IMU sample's cam_t_us. GoPro's gpmd STMP is camera-clock
microseconds since power-on, while the alignment counts video frames since
recording start. Subtracting the first IMU sample's STMP normalizes both to
"time since recording start", since the first IMU sample lines up with
video frame 0 within the gpmd packetization granularity.

Usage:
    python fuse_imu_per_task.py
    python fuse_imu_per_task.py --tasks box cooking
    python fuse_imu_per_task.py --fps 60000/1001    # if recordings were 60p
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fuse_imu import load_imu


def parse_fps(s: str) -> float:
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def fuse_one_task(task: str, align: dict, cam_to_imu: dict[str, Path],
                  fps: float, fused_dir: Path) -> dict[str, tuple]:
    """Returns {name: (real_t_ns, gyro_xyz, accl_xyz)} for plotting."""
    cams = align["cameras"]
    out: dict[str, tuple] = {}
    fused_dir.mkdir(parents=True, exist_ok=True)

    for name in sorted(cam_to_imu.keys()):
        if name not in cams:
            print(f"  {task}/{name}: not in alignment.json — skipping",
                  file=sys.stderr)
            continue
        imu_csv = cam_to_imu[name]
        t_us, gyro, accl = load_imu(imu_csv)
        if len(t_us) == 0:
            print(f"  {task}/{name}: empty IMU CSV — skipping", file=sys.stderr)
            continue
        anchor_us = t_us[0]
        a = cams[name]["a_ns_per_frame"]
        b = cams[name]["b_ns"]
        frame_equiv = (t_us - anchor_us) * fps / 1e6
        real_t_ns = a * frame_equiv + b

        out_p = fused_dir / f"{task}_{name}.csv"
        with open(out_p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["real_t_ns", "cam_t_us",
                        "gx", "gy", "gz", "ax", "ay", "az"])
            for i in range(len(t_us)):
                w.writerow([f"{real_t_ns[i]:.0f}", f"{t_us[i]:.1f}",
                            f"{gyro[i,0]:.6f}", f"{gyro[i,1]:.6f}", f"{gyro[i,2]:.6f}",
                            f"{accl[i,0]:.6f}", f"{accl[i,1]:.6f}", f"{accl[i,2]:.6f}"])
        flag = " [slope-locked]" if "slope_locked_from" in cams[name] else ""
        print(f"  {name}{flag}: {len(t_us)} samples  "
              f"real_t {real_t_ns[0]/1e9:7.2f}s..{real_t_ns[-1]/1e9:7.2f}s "
              f"-> {out_p}", file=sys.stderr)
        out[name] = (real_t_ns, gyro, accl)
    return out


def plot_task(task: str, fused: dict[str, tuple], plot_path: Path) -> None:
    if not fused:
        return
    fig, (axg, axa) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for name in sorted(fused.keys()):
        t, g, a = fused[name]
        gmag = np.linalg.norm(g, axis=1)
        amag = np.linalg.norm(a, axis=1)
        ts = t / 1e9
        axg.plot(ts, gmag, lw=0.5, alpha=0.7, label=name)
        axa.plot(ts, amag, lw=0.5, alpha=0.7, label=name)
    axg.set_ylabel("|gyro| (rad/s)")
    axg.set_title(f"[{task}] IMU on shared real-time axis (from QR alignment)")
    axg.legend()
    axg.grid(alpha=0.3)
    axa.set_ylabel("|accel| (m/s²)")
    axa.set_xlabel("real time (s)")
    axa.axhline(9.81, color="k", lw=0.5, ls="--", alpha=0.5, label="1 g")
    axa.legend()
    axa.grid(alpha=0.3)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    ap.add_argument("--imu-dir", type=Path, default=Path("imu"))
    ap.add_argument("--fused-dir", type=Path, default=Path("fused"))
    ap.add_argument("--plots-dir", type=Path, default=Path("plots"))
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="restrict to these task names")
    ap.add_argument("--fps", type=parse_fps, default=30000 / 1001,
                    help="camera nominal fps (default 30000/1001 = 29.97)")
    ap.add_argument("--pattern", type=str,
                    default=r"^(?P<task>[a-zA-Z0-9]+)_(?P<cam>cam\d+)\.csv$",
                    help="regex on imu/ filenames")
    args = ap.parse_args()

    pattern = re.compile(args.pattern)
    align_files = sorted(args.alignments_dir.glob("*.json"))
    if args.tasks:
        align_files = [f for f in align_files if f.stem in args.tasks]
    if not align_files:
        sys.exit(f"no alignment .json found in {args.alignments_dir}")

    # group IMU CSVs by task
    by_task: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in sorted(args.imu_dir.glob("*.csv")):
        m = pattern.match(p.name)
        if m:
            by_task[m.group("task")][m.group("cam")] = p

    print(f"using fps = {args.fps:.6f}", file=sys.stderr)
    for align_path in align_files:
        task = align_path.stem
        align = json.loads(align_path.read_text())
        cam_to_imu = by_task.get(task, {})
        if not cam_to_imu:
            print(f"\n=== {task}: no IMU CSVs found — skipping", file=sys.stderr)
            continue
        print(f"\n=== {task} ===", file=sys.stderr)
        fused = fuse_one_task(task, align, cam_to_imu, args.fps, args.fused_dir)
        plot_path = args.plots_dir / f"{task}_imu_fused.png"
        plot_task(task, fused, plot_path)
        print(f"  plot -> {plot_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
