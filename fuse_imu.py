"""Fuse per-camera IMU CSVs onto the common real-time axis from alignment.json.

Each GoPro stamps both video frames and IMU samples against the same internal
oscillator. The QR sync fit gives us  real_time_ns = a · frame_idx + b. The
IMU's cam_t_us is camera-clock microseconds since boot, so:

    frame_equiv = (cam_t_us - anchor_us) * fps_nominal / 1e6
    real_time_ns = a * frame_equiv + b

`anchor_us` is the camera-clock time at which video frame 0 was captured —
recovered from the IMU CSV's first row (the first IMU sample in the gpmd
stream is at MP4-PTS ≈ 0, same as video frame 0).

Output: one fused CSV per camera with a leading `real_time_ns` column.

Usage:
    python fuse_imu.py alignments/take01.json \\
        --imu imu/cam1.csv imu/cam2.csv \\
        --names cam1 cam2 \\
        --fps 30000/1001
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_fps(s: str) -> float:
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def load_imu(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cam_t_us, gyro_xyz, accl_xyz)."""
    t, gyro, accl = [], [], []
    with open(csv_path, newline="") as fh:
        r = csv.DictReader(fh)
        for row in r:
            t.append(float(row["cam_t_us"]))
            gyro.append([float(row["gx"]), float(row["gy"]), float(row["gz"])])
            accl.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
    return (np.asarray(t),
            np.asarray(gyro, dtype=np.float64),
            np.asarray(accl, dtype=np.float64))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("alignment", type=Path)
    ap.add_argument("--imu", nargs="+", type=Path, default=None,
                    help="IMU CSVs (default: sorted imu/*.csv)")
    ap.add_argument("--names", nargs="+", type=str, default=None,
                    help="camera names matching alignment keys "
                         "(default: imu csv stems)")
    ap.add_argument("--fps", type=parse_fps, default=30000 / 1001,
                    help="camera nominal fps (default: 30000/1001 = 29.97)")
    ap.add_argument("--out", type=Path, default=Path("fused"),
                    help="output dir for fused CSVs (default: fused/)")
    ap.add_argument("--plot-out", type=Path, default=Path("plots/imu_fused.png"))
    args = ap.parse_args()

    if args.imu is None:
        args.imu = sorted(Path("imu").glob("*.csv"))
        if not args.imu:
            sys.exit("no --imu given and imu/ is empty")

    names = args.names if args.names else [p.stem for p in args.imu]
    if len(names) != len(args.imu):
        sys.exit("--names count must match --imu count")

    align = json.loads(args.alignment.read_text())
    cams = align["cameras"]
    missing = [n for n in names if n not in cams]
    if missing:
        sys.exit(f"alignment.json missing cameras: {missing}; "
                 f"available: {list(cams)}")

    args.out.mkdir(parents=True, exist_ok=True)
    args.plot_out.parent.mkdir(parents=True, exist_ok=True)

    print(f"using fps = {args.fps:.6f}", file=sys.stderr)
    fused_data = {}  # name -> (real_t_ns, gyro, accl)

    for name, imu_csv in zip(names, args.imu):
        t_us, gyro, accl = load_imu(imu_csv)
        anchor_us = t_us[0]
        a, b = cams[name]["a_ns_per_frame"], cams[name]["b_ns"]

        # cam_t_us -> equivalent frame index -> real time
        frame_equiv = (t_us - anchor_us) * args.fps / 1e6
        real_t_ns = a * frame_equiv + b

        # write fused CSV
        out_p = args.out / f"{name}.csv"
        with open(out_p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["real_t_ns", "cam_t_us",
                        "gx", "gy", "gz", "ax", "ay", "az"])
            for i in range(len(t_us)):
                w.writerow([f"{real_t_ns[i]:.0f}", f"{t_us[i]:.1f}",
                            f"{gyro[i,0]:.6f}", f"{gyro[i,1]:.6f}", f"{gyro[i,2]:.6f}",
                            f"{accl[i,0]:.6f}", f"{accl[i,1]:.6f}", f"{accl[i,2]:.6f}"])
        print(f"{name}: {len(t_us)} samples  "
              f"real_t {real_t_ns[0]/1e9:.3f}s .. {real_t_ns[-1]/1e9:.3f}s  "
              f"-> {out_p}", file=sys.stderr)
        fused_data[name] = (real_t_ns, gyro, accl)

    # --- plot gyro magnitude + accel magnitude on shared real-time axis ---
    fig, (axg, axa) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for name, (t, g, a) in fused_data.items():
        gmag = np.linalg.norm(g, axis=1)
        amag = np.linalg.norm(a, axis=1)
        t_s = t / 1e9
        axg.plot(t_s, gmag, lw=0.6, alpha=0.8, label=name)
        axa.plot(t_s, amag, lw=0.6, alpha=0.8, label=name)
    axg.set_ylabel("|gyro| (rad/s)")
    axg.set_title("IMU on shared real-time axis (from QR alignment)")
    axg.legend()
    axg.grid(alpha=0.3)
    axa.set_ylabel("|accel| (m/s²)")
    axa.set_xlabel("real time (s)")
    axa.axhline(9.81, color="k", lw=0.5, ls="--", alpha=0.5)
    axa.legend()
    axa.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.plot_out, dpi=110)
    plt.close(fig)
    print(f"\nwrote {args.plot_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
