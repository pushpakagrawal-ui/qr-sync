"""Align multiple GoPro clips to a common timeline from their decoded QR CSVs.

For each camera we fit a line  t_ns = a * frame_idx + b  by least squares over
all SYNC rows in its CSV. Two iterations of 3-sigma outlier rejection guard
against the occasional misdecoded QR. The slope `a` absorbs per-camera clock
drift; `b` is the offset to the common QR-time origin.

Usage:
    python align.py decoded/cam1.csv decoded/cam2.csv decoded/cam3.csv \\
        --out alignments/take01.json

Once you have alignment.json, convert between cameras like:

    # given camera frame_idx -> common wallclock ns
    t_ns = a * frame_idx + b
    # given wallclock ns -> camera frame_idx
    frame_idx = round((t_ns - b) / a)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def load_sync_rows(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    frames, t_ns = [], []
    with open(csv_path, newline="") as fh:
        r = csv.DictReader(fh)
        for row in r:
            if row.get("kind") != "SYNC":
                continue
            try:
                frames.append(int(row["frame_idx"]))
                t_ns.append(int(row["t_ns"]))
            except (ValueError, KeyError):
                continue
    return np.asarray(frames, dtype=np.float64), np.asarray(t_ns, dtype=np.float64)


def robust_linear_fit(x: np.ndarray, y: np.ndarray,
                      sigma_threshold: float = 3.0,
                      passes: int = 2,
                      sigma_floor_ns: float = 17e6) -> tuple[float, float, np.ndarray]:
    """Iterative least-squares with N-sigma residual rejection.

    `sigma_floor_ns` defaults to ~half the QR display period (34.48 ms / 2),
    which is the QR-quantization noise floor: residuals below this are always
    legitimate and should not be rejected as outliers regardless of how tightly
    the rest of the data fits.

    Returns (slope, intercept, inlier_mask).
    """
    mask = np.ones_like(x, dtype=bool)
    a = b = 0.0
    for _ in range(passes + 1):
        if mask.sum() < 2:
            raise ValueError("not enough inliers to fit a line")
        a, b = np.polyfit(x[mask], y[mask], 1)
        resid = y - (a * x + b)
        sigma = max(float(np.std(resid[mask])), sigma_floor_ns)
        new_mask = np.abs(resid) <= sigma_threshold * sigma
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return float(a), float(b), mask


def fit_locked_slope(x: np.ndarray, y: np.ndarray, a_locked: float,
                     sigma_threshold: float = 3.0,
                     passes: int = 2,
                     sigma_floor_ns: float = 17e6
                     ) -> tuple[float, float, np.ndarray]:
    """Fit only the intercept with a slope borrowed from another camera.

    Use when one camera has only a single QR anchor cluster (e.g. an end-anchor
    QR fails to decode) but other cameras in the same group provide a reliable
    slope. The locked slope is physically justified — same model, same
    nominal fps, sub-ppm drift between identical sensors. With the slope
    fixed, b is just the mean offset of `y - a*x` over inliers.

    Returns (a_locked, b, inlier_mask) — slope is returned unchanged for
    interface symmetry with `robust_linear_fit`.
    """
    if len(x) < 1:
        raise ValueError("need at least one SYNC row to fit intercept")
    mask = np.ones_like(x, dtype=bool)
    for _ in range(passes + 1):
        if mask.sum() < 1:
            raise ValueError("not enough inliers to fit intercept")
        b = float(np.mean(y[mask] - a_locked * x[mask]))
        resid = y - (a_locked * x + b)
        sigma = max(float(np.std(resid[mask])), sigma_floor_ns)
        new_mask = np.abs(resid) <= sigma_threshold * sigma
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return float(a_locked), b, mask


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("csvs", nargs="*", type=Path,
                    help="one decoded CSV per camera "
                         "(default: sorted decoded/*.csv)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write alignment.json here (default: stdout)")
    ap.add_argument("--reference", type=str, default=None,
                    help="name of the reference camera (default: first)")
    ap.add_argument("--names", nargs="+", type=str, default=None,
                    help="override camera names (default: CSV filename stems)")
    args = ap.parse_args()

    if not args.csvs:
        args.csvs = sorted(Path("decoded").glob("*.csv"))
        if not args.csvs:
            sys.exit("no CSVs given and decoded/ is empty")
        print(f"using {len(args.csvs)} CSVs from decoded/:", file=sys.stderr)
        for p in args.csvs:
            print(f"  {p}", file=sys.stderr)

    names = args.names if args.names else [p.stem for p in args.csvs]
    if len(names) != len(args.csvs):
        sys.exit("--names count must match number of CSVs")

    cameras: dict[str, dict] = {}
    for name, csv_path in zip(names, args.csvs):
        x, y = load_sync_rows(csv_path)
        if len(x) < 10:
            print(f"warning: {name} has only {len(x)} SYNC rows", file=sys.stderr)
            if len(x) < 2:
                sys.exit(f"cannot fit {name}: need >=2 SYNC rows")

        a, b, mask = robust_linear_fit(x, y)
        resid = y[mask] - (a * x[mask] + b)
        est_fps = 1e9 / a if a != 0 else float("nan")
        cameras[name] = {
            "csv": str(csv_path),
            "n_total": int(len(x)),
            "n_inliers": int(mask.sum()),
            "a_ns_per_frame": a,
            "b_ns": b,
            "residual_rms_ns": float(np.sqrt(np.mean(resid ** 2))),
            "residual_max_ns": float(np.max(np.abs(resid))),
            "estimated_fps": est_fps,
            "frame_range": [int(x.min()), int(x.max())],
        }

    reference = args.reference or names[0]
    if reference not in cameras:
        sys.exit(f"--reference {reference!r} not in {list(cameras)}")

    out = {
        "reference": reference,
        "cameras": cameras,
        "format": "t_ns = a_ns_per_frame * frame_idx + b_ns",
    }

    text = json.dumps(out, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)

    # short human-readable summary on stderr
    print("\nsummary:", file=sys.stderr)
    for n, c in cameras.items():
        flag = " (ref)" if n == reference else ""
        print(f"  {n}{flag}: fps≈{c['estimated_fps']:.4f}  "
              f"rms={c['residual_rms_ns']/1e6:.3f}ms  "
              f"max={c['residual_max_ns']/1e6:.3f}ms  "
              f"inliers={c['n_inliers']}/{c['n_total']}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
