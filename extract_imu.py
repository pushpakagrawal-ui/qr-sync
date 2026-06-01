"""Extract GoPro IMU (accelerometer + gyroscope) from MP4 telemetry.

Reads the `gpmd` track, splits it into individual DEVC packets, and emits a
CSV with per-sample timestamps in the **camera's own clock** (microseconds).
Sample timestamps within each packet are interpolated linearly between that
packet's STMP and the next packet's STMP.

Multiple inputs are treated as **one continuous recording**. GoPro splits
long recordings into chapter files (~4 GB each, e.g. GX01xxxx.MP4, GX02xxxx,
GX03xxxx). The internal `STMP` clock is monotonic across chapters, so we just
concatenate the parsed DEVCs.

Output CSV columns:
    cam_t_us, gx, gy, gz, ax, ay, az
where g is rad/s, a is m/s², all in the camera body frame (XYZ).

Usage:
    python extract_imu.py GX01xxxx.MP4 GX02xxxx.MP4 GX03xxxx.MP4
"""

from __future__ import annotations

import argparse
import csv
import struct
import sys
from pathlib import Path

import numpy as np

import gpmf.io
import gpmf.parse


def find_devc_offsets(stream: bytes) -> list[int]:
    return [i for i in range(len(stream) - 3) if stream[i:i + 4] == b"DEVC"]


def parse_devc(stream: bytes, off: int):
    _, _, size, repeat = struct.unpack(">4sBBH", stream[off:off + 8])
    payload_size = ((size * repeat + 3) >> 2) << 2
    devc_bytes = stream[off : off + 8 + payload_size]
    return gpmf.parse.expand_klv(devc_bytes)[0]


def strm_dicts(devc) -> list[dict]:
    out = []
    for sub in devc.value:
        if hasattr(sub, "key") and sub.key == "STRM":
            d = {}
            for s in sub.value:
                if hasattr(s, "key"):
                    d[s.key] = s.value
            out.append(d)
    return out


def remap_axes(arr: np.ndarray, orin: str) -> np.ndarray:
    """Reorder columns from ORIN order to canonical XYZ.

    ORIN tells us which physical axis each column represents. We always emit
    X, Y, Z in that order. Negative letters (e.g. 'z') are handled by negating.
    """
    out = np.zeros((arr.shape[0], 3), dtype=np.float64)
    axis_for = {"X": (0, 1), "Y": (1, 1), "Z": (2, 1),
                "x": (0, -1), "y": (1, -1), "z": (2, -1)}
    for col, ch in enumerate(orin):
        if ch not in axis_for:
            raise ValueError(f"unexpected ORIN character {ch!r}")
        dest, sign = axis_for[ch]
        out[:, dest] = sign * arr[:, col]
    return out


def collect_stream(devcs: list, stream_name: str, data_key: str
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return (per_sample_times_us, samples_xyz_phys) for one IMU stream.

    `data_key` is the FourCC of the data array within STRM ('ACCL' or 'GYRO').
    """
    packets = []  # list of (stmp_us, raw_array, scale, orin)
    for d in devcs:
        for s in strm_dicts(d):
            if s.get("STNM") == stream_name:
                packets.append((s["STMP"], np.asarray(s[data_key]),
                                s["SCAL"], s["ORIN"]))
                break

    stmps = np.array([p[0] for p in packets], dtype=np.int64)
    # Per-packet sample interval = (next STMP - this STMP) / n_samples.
    # For the last packet, reuse the mean interval over the previous packets.
    intervals = []
    for i, (stmp, arr, _, _) in enumerate(packets):
        n = len(arr)
        if i + 1 < len(packets):
            dt_us = (int(packets[i + 1][0]) - int(stmp)) / n
        else:
            dt_us = intervals[-1] if intervals else 0
        intervals.append(dt_us)

    all_t = []
    all_xyz = []
    for (stmp, arr, scale, orin), dt_us in zip(packets, intervals):
        n = len(arr)
        ts = stmp + np.arange(n, dtype=np.float64) * dt_us
        xyz = remap_axes(arr.astype(np.float64) / scale, orin)
        all_t.append(ts)
        all_xyz.append(xyz)
    return np.concatenate(all_t), np.concatenate(all_xyz, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="one or more GoPro MP4s (chapter files in order)")
    ap.add_argument("--output", "-o", type=Path, default=None,
                    help="output CSV path (default: imu/<first-input-stem>.csv)")
    args = ap.parse_args()

    if args.output is None:
        args.output = Path("imu") / f"{args.inputs[0].stem}.csv"

    devcs = []
    prev_last_stmp = None
    for path in args.inputs:
        print(f"reading gpmd from {path}", file=sys.stderr)
        stream = gpmf.io.extract_gpmf_stream(str(path))
        offsets = find_devc_offsets(stream)
        chapter_devcs = [parse_devc(stream, o) for o in offsets]
        # sanity-check monotonic STMP across chapter boundaries
        first_accel_stmp = next(
            (s["STMP"] for s in strm_dicts(chapter_devcs[0])
             if s.get("STNM") == "Accelerometer"), None)
        if prev_last_stmp is not None and first_accel_stmp is not None:
            gap_ms = (int(first_accel_stmp) - int(prev_last_stmp)) / 1e3
            if gap_ms < 0 or gap_ms > 1500:
                print(f"  WARNING: STMP gap from previous chapter = {gap_ms:.1f} ms "
                      f"(expected ~1000). Are these really the same recording?",
                      file=sys.stderr)
            else:
                print(f"  STMP continuity across chapter boundary: +{gap_ms:.1f} ms",
                      file=sys.stderr)
        # remember last accel STMP in this chapter
        last_accel_stmp = next(
            (s["STMP"] for s in strm_dicts(chapter_devcs[-1])
             if s.get("STNM") == "Accelerometer"), None)
        prev_last_stmp = last_accel_stmp
        print(f"  DEVC packets: {len(chapter_devcs)}", file=sys.stderr)
        devcs.extend(chapter_devcs)
    print(f"total DEVC packets across {len(args.inputs)} chapter(s): {len(devcs)}",
          file=sys.stderr)

    t_a, accl = collect_stream(devcs, "Accelerometer", "ACCL")
    t_g, gyro = collect_stream(devcs, "Gyroscope",     "GYRO")

    accl_rate = len(t_a) / ((t_a[-1] - t_a[0]) / 1e6)
    gyro_rate = len(t_g) / ((t_g[-1] - t_g[0]) / 1e6)
    print(f"accel: {len(t_a)} samples, {accl_rate:.1f} Hz, "
          f"span {t_a[0]/1e6:.3f}–{t_a[-1]/1e6:.3f}s", file=sys.stderr)
    print(f"gyro:  {len(t_g)} samples, {gyro_rate:.1f} Hz, "
          f"span {t_g[0]/1e6:.3f}–{t_g[-1]/1e6:.3f}s", file=sys.stderr)

    # Resample accel onto the gyro grid (gyro is higher rate).
    # Linear interpolation per axis. Gives one unified timeline per camera.
    ax = np.interp(t_g, t_a, accl[:, 0])
    ay = np.interp(t_g, t_a, accl[:, 1])
    az = np.interp(t_g, t_a, accl[:, 2])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cam_t_us", "gx", "gy", "gz", "ax", "ay", "az"])
        for i in range(len(t_g)):
            w.writerow([f"{t_g[i]:.1f}",
                        f"{gyro[i, 0]:.6f}", f"{gyro[i, 1]:.6f}", f"{gyro[i, 2]:.6f}",
                        f"{ax[i]:.6f}",      f"{ay[i]:.6f}",      f"{az[i]:.6f}"])
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
