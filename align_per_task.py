"""Run QR alignment per task across all cameras.

Scans `decoded/` for files named like `*_<task>_<cam>.csv`, groups by task,
and runs the same linear fit as `align.py` for each task. Writes one
`alignments/<task>.json` per task and prints a summary.

Filename convention (default regex):
    <gopro-id>_<task>_<cam>.csv     e.g. GX010088_box_cam1.csv

Override with --pattern if your filenames differ.

Usage:
    python align_per_task.py
    python align_per_task.py --tasks packing box --decoded-dir decoded
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from align import load_sync_rows, robust_linear_fit, fit_locked_slope


def parse_filename(path: Path, pattern: re.Pattern) -> tuple[str, str] | None:
    m = pattern.search(path.name)
    if not m:
        return None
    return m.group("task"), m.group("cam")


def _build_camera_entry(csv_path: Path, x, y, a, b, mask) -> dict:
    resid = y[mask] - (a * x[mask] + b)
    return {
        "csv": str(csv_path),
        "n_total": int(len(x)),
        "n_inliers": int(mask.sum()),
        "a_ns_per_frame": a,
        "b_ns": b,
        "residual_rms_ns": float(np.sqrt(np.mean(resid ** 2))),
        "residual_max_ns": float(np.max(np.abs(resid))),
        "estimated_fps": 1e9 / a if a != 0 else float("nan"),
        "frame_range": [int(x.min()), int(x.max())],
    }


def align_one_task(task: str, cam_to_csv: dict[str, Path],
                   locks: dict[str, str] | None = None) -> dict:
    """`locks` maps donee_cam -> donor_cam. The donee is fitted with intercept
    only, using the donor's slope. Free fits run first so locks can read the
    donor's slope from the pass-1 results."""
    locks = locks or {}
    cameras: dict[str, dict] = {}
    cam_data: dict[str, tuple] = {}

    for name, csv_path in cam_to_csv.items():
        x, y = load_sync_rows(csv_path)
        cam_data[name] = (x, y, csv_path)

    # pass 1: free fits for all non-locked cams
    for name, (x, y, csv_path) in cam_data.items():
        if name in locks:
            continue
        if len(x) < 2:
            print(f"  {task}/{name}: only {len(x)} SYNC rows — skipping",
                  file=sys.stderr)
            continue
        try:
            a, b, mask = robust_linear_fit(x, y)
        except ValueError as e:
            print(f"  {task}/{name}: fit failed ({e})", file=sys.stderr)
            continue
        cameras[name] = _build_camera_entry(csv_path, x, y, a, b, mask)

    # pass 2: locked-slope fits (donor must have been free-fit above)
    for donee, donor in locks.items():
        if donee not in cam_data:
            print(f"  {task}: lock target {donee!r} not present — skipping",
                  file=sys.stderr)
            continue
        if donor not in cameras:
            print(f"  {task}: donor {donor!r} not fit (typo or skipped) "
                  f"— skipping lock", file=sys.stderr)
            continue
        x, y, csv_path = cam_data[donee]
        if len(x) < 1:
            print(f"  {task}/{donee}: 0 SYNC rows, cannot lock", file=sys.stderr)
            continue
        a_locked = cameras[donor]["a_ns_per_frame"]
        try:
            a, b, mask = fit_locked_slope(x, y, a_locked)
        except ValueError as e:
            print(f"  {task}/{donee}: locked fit failed ({e})", file=sys.stderr)
            continue
        entry = _build_camera_entry(csv_path, x, y, a, b, mask)
        entry["slope_locked_from"] = donor
        cameras[donee] = entry
        print(f"  {task}/{donee}: slope LOCKED from {donor} "
              f"(a={a_locked:.2f} ns/frame, fps≈{1e9/a_locked:.4f})",
              file=sys.stderr)

    cam_names = sorted(cameras.keys())
    return {
        "reference": cam_names[0] if cam_names else None,
        "cameras": cameras,
        "format": "t_ns = a_ns_per_frame * frame_idx + b_ns",
    }


def parse_lock_arg(specs: list[str]) -> dict[str, dict[str, str]]:
    """Parse --lock-slope ['box:cam2=cam1', ...] into
    {task: {donee: donor}}.
    """
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for spec in specs or []:
        if ":" not in spec or "=" not in spec:
            sys.exit(f"--lock-slope spec must be 'task:donee=donor', got {spec!r}")
        task, pair = spec.split(":", 1)
        donee, donor = pair.split("=", 1)
        out[task.strip()][donee.strip()] = donor.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--decoded-dir", type=Path, default=Path("decoded"))
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="restrict to these tasks (default: all found)")
    ap.add_argument("--pattern", type=str,
                    default=r"_(?P<task>[a-zA-Z0-9]+)_(?P<cam>cam\d+)(?:_v\d+)?\.csv$",
                    help="regex with named groups 'task' and 'cam' applied to "
                         "each CSV filename")
    ap.add_argument("--lock-slope", action="append", default=[],
                    metavar="task:donee=donor",
                    help="lock a camera's slope from another in the same task, "
                         "fitting only intercept. e.g. 'box:cam2=cam1'. "
                         "Use when the donee has too few anchor clusters for "
                         "a free slope fit. Repeatable.")
    args = ap.parse_args()
    locks_per_task = parse_lock_arg(args.lock_slope)

    pattern = re.compile(args.pattern)
    args.alignments_dir.mkdir(parents=True, exist_ok=True)

    by_task: dict[str, dict[str, Path]] = defaultdict(dict)
    skipped = []
    for csv_path in sorted(args.decoded_dir.glob("*.csv")):
        parsed = parse_filename(csv_path, pattern)
        if parsed is None:
            skipped.append(csv_path.name)
            continue
        task, cam = parsed
        if args.tasks and task not in args.tasks:
            continue
        if cam in by_task[task]:
            print(f"  duplicate {task}/{cam}: {by_task[task][cam].name} vs "
                  f"{csv_path.name} — using the latter", file=sys.stderr)
        by_task[task][cam] = csv_path

    if skipped:
        print(f"skipped {len(skipped)} files not matching pattern: "
              f"{', '.join(skipped[:3])}{'...' if len(skipped) > 3 else ''}",
              file=sys.stderr)
    if not by_task:
        sys.exit("no CSVs grouped into tasks")

    print(f"\n{'task':<12} {'cameras':<30} {'output':<40}", file=sys.stderr)
    print("-" * 82, file=sys.stderr)
    for task, cam_to_csv in sorted(by_task.items()):
        out = args.alignments_dir / f"{task}.json"
        result = align_one_task(task, cam_to_csv, locks=locks_per_task.get(task))
        out.write_text(json.dumps(result, indent=2) + "\n")
        cam_str = ", ".join(sorted(cam_to_csv.keys()))
        print(f"{task:<12} {cam_str:<30} {str(out):<40}", file=sys.stderr)
        for cn in sorted(result["cameras"].keys()):
            c = result["cameras"][cn]
            flag = f" [slope←{c['slope_locked_from']}]" if "slope_locked_from" in c else ""
            print(f"  {cn}{flag}: fps≈{c['estimated_fps']:.4f}  "
                  f"rms={c['residual_rms_ns']/1e6:.2f} ms  "
                  f"max={c['residual_max_ns']/1e6:.2f} ms  "
                  f"inliers={c['n_inliers']}/{c['n_total']}", file=sys.stderr)


if __name__ == "__main__":
    main()
