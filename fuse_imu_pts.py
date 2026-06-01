"""Fuse MP4-PTS-based IMU CSVs onto the real-time axis from QR alignment.

Reads the per-recording gyro and accel CSVs produced by extract_imu_pts.py
(<task>_<cam>_gyro.csv and <task>_<cam>_accel.csv) and writes one fused CSV
per modality with `real_t_ns` prepended.

Conversion from mp4_pts_us to real time:

    frame_idx_frac = mp4_pts_us * fps / 1e6        # cam clock → fractional video frame
    real_t_ns      = a · frame_idx_frac + b        # apply the QR fit per cam

fps is auto-detected per recording from the video stream of the first
chapter (overridable with --fps). The alignment slope `a` absorbs any drift
between the cam crystal and real-world time.

Outputs (per task and cam):
    fused/<task>_<cam>_gyro.csv    real_t_ns, mp4_pts_us, gx, gy, gz
    fused/<task>_<cam>_accel.csv   real_t_ns, mp4_pts_us, ax, ay, az

Usage:
    python fuse_imu_pts.py
    python fuse_imu_pts.py --tasks box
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

import av
import matplotlib.pyplot as plt
import numpy as np


def parse_fps(s: str) -> Fraction:
    return Fraction(s)


def detect_fps(cam: str, task: str, base: Path) -> Fraction:
    """Read the video stream's exact rational frame rate from the first chapter."""
    chap = sorted((base / f"{cam}_{task}").glob("GX*.MP4"))[0]
    container = av.open(str(chap))
    fps = container.streams.video[0].average_rate
    container.close()
    return fps


def load_csv(csv_path: Path, value_cols: list[str]
             ) -> tuple[np.ndarray, np.ndarray]:
    """Read mp4_pts_us + the specified value columns from a CSV that may
    have leading '#' comment lines."""
    ts, vals = [], []
    with open(csv_path, newline="") as fh:
        rows = (l for l in fh if not l.startswith("#"))
        for row in csv.DictReader(rows):
            ts.append(float(row["mp4_pts_us"]))
            vals.append([float(row[c]) for c in value_cols])
    return np.asarray(ts), np.asarray(vals, dtype=np.float64)


def write_fused(out_path: Path, real_t_ns: np.ndarray, mp4_pts_us: np.ndarray,
                vals: np.ndarray, value_cols: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["real_t_ns", "mp4_pts_us"] + value_cols)
        for i in range(len(real_t_ns)):
            w.writerow([f"{real_t_ns[i]:.0f}", f"{mp4_pts_us[i]:.1f}",
                        *(f"{v:.6f}" for v in vals[i])])


def fuse_one_stream(csv_path: Path, value_cols: list[str], cam_align: dict,
                    fps: Fraction, out_path: Path
                    ) -> tuple[np.ndarray, np.ndarray]:
    t_us, vals = load_csv(csv_path, value_cols)
    a = cam_align["a_ns_per_frame"]
    b = cam_align["b_ns"]
    frame_frac = t_us * float(fps) / 1e6
    real_t_ns = a * frame_frac + b
    write_fused(out_path, real_t_ns, t_us, vals, value_cols)
    return real_t_ns, vals


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    ap.add_argument("--imu-dir", type=Path, default=Path("imu_pts"))
    ap.add_argument("--fused-dir", type=Path, default=Path("fused"))
    ap.add_argument("--plots-dir", type=Path, default=Path("plots"))
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--video-base", type=Path, default=Path("/Users/pushpak/Desktop"),
                    help="root for <cam>_<task>/GX*.MP4 chapters used to "
                         "auto-detect each recording's fps")
    ap.add_argument("--fps", type=parse_fps, default=None,
                    help="override auto-detected fps (e.g. '30000/1001')")
    ap.add_argument("--pattern", type=str,
                    default=r"^(?P<task>[a-zA-Z0-9]+)_(?P<cam>cam\d+)_(?P<mod>gyro|accel)\.csv$")
    args = ap.parse_args()

    pattern = re.compile(args.pattern)
    align_files = sorted(args.alignments_dir.glob("*.json"))
    if args.tasks:
        align_files = [f for f in align_files if f.stem in args.tasks]

    # by_task[task][cam] = {'gyro': path, 'accel': path}
    by_task: dict[str, dict[str, dict[str, Path]]] = defaultdict(
        lambda: defaultdict(dict))
    for p in sorted(args.imu_dir.glob("*.csv")):
        m = pattern.match(p.name)
        if m:
            by_task[m.group("task")][m.group("cam")][m.group("mod")] = p

    for align_path in align_files:
        task = align_path.stem
        align = json.loads(align_path.read_text())
        cam_to_streams = by_task.get(task, {})
        if not cam_to_streams:
            continue
        print(f"\n=== {task} ===", file=sys.stderr)
        plot_data = {}  # name -> (t_real_gyro, gyro, t_real_accel, accel)
        for name in sorted(cam_to_streams.keys()):
            if name not in align["cameras"]:
                continue
            streams = cam_to_streams[name]
            if "gyro" not in streams or "accel" not in streams:
                missing = {"gyro", "accel"} - streams.keys()
                print(f"  {name}: missing {missing} — skipping", file=sys.stderr)
                continue
            fps = args.fps if args.fps is not None else detect_fps(
                name, task, args.video_base)
            cam_align = align["cameras"][name]

            gyro_out = args.fused_dir / f"{task}_{name}_gyro.csv"
            accel_out = args.fused_dir / f"{task}_{name}_accel.csv"
            t_g, gyro = fuse_one_stream(streams["gyro"], ["gx","gy","gz"],
                                        cam_align, fps, gyro_out)
            t_a, accl = fuse_one_stream(streams["accel"], ["ax","ay","az"],
                                        cam_align, fps, accel_out)
            plot_data[name] = (t_g, gyro, t_a, accl)
            flag = " [slope-locked]" if "slope_locked_from" in cam_align else ""
            print(f"  {name}{flag}: fps={float(fps):.4f}  "
                  f"gyro={len(t_g)} samp ({t_g[0]/1e9:.2f}..{t_g[-1]/1e9:.2f}s)  "
                  f"accel={len(t_a)} samp ({t_a[0]/1e9:.2f}..{t_a[-1]/1e9:.2f}s)",
                  file=sys.stderr)

        if plot_data:
            fig, (axg, axa) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
            for name in sorted(plot_data.keys()):
                tg, g, ta, a_arr = plot_data[name]
                axg.plot(tg / 1e9, np.linalg.norm(g, axis=1), lw=0.5,
                         alpha=0.7, label=name)
                axa.plot(ta / 1e9, np.linalg.norm(a_arr, axis=1), lw=0.5,
                         alpha=0.7, label=name)
            axg.set_ylabel("|gyro| (rad/s)")
            axg.set_title(f"[{task}] IMU on shared real-time axis (MP4-PTS based)")
            axg.legend(); axg.grid(alpha=0.3)
            axa.set_ylabel("|accel| (m/s²)"); axa.set_xlabel("real time (s)")
            axa.axhline(9.81, color="k", lw=0.5, ls="--", alpha=0.5)
            axa.legend(); axa.grid(alpha=0.3)
            fig.tight_layout()
            plot_path = args.plots_dir / f"{task}_imu_fused.png"
            plot_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(plot_path, dpi=110)
            plt.close(fig)


if __name__ == "__main__":
    main()
