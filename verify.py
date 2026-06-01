"""Visually verify sync: extract matched frames from each camera and stack them.

Given alignments/<task>.json, pick `N` real-time samples spread across the
overlapping decoded period and, for each, extract the corresponding frame from
every camera. Save:

  - plots/<task>_fit_<cam>.png      raw QR points + fitted line per camera
  - plots/<task>_residuals.png     per-frame residuals of every camera
  - plots/<task>_frame_<i>.jpg     side-by-side matched frames

Cameras may be split across chapter files. Two ways to pass them:

A) explicit per-camera lists (positional, comma-separated chapters in order):
    python verify.py alignments/box.json \\
        --videos cam1=/path/cam1/GX01.MP4,/path/cam1/GX02.MP4 \\
                 cam2=/path/cam2/GX01.MP4 \\
                 cam3=/path/cam3/GX01.MP4,/path/cam3/GX02.MP4

B) layout auto-discovery (preferred when filesystem matches):
    python verify.py alignments/box.json --video-base ~/Desktop
    # looks for <base>/<cam>_<task>/GX*.MP4 per camera in alignment.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_sync_rows(csv_path: Path):
    x, y = [], []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("kind") == "SYNC":
                try:
                    x.append(int(row["frame_idx"]))
                    y.append(int(row["t_ns"]))
                except (ValueError, KeyError):
                    pass
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def build_chapter_index(paths: list[Path]) -> list[tuple[Path, int, int]]:
    """Return [(path, start_global_frame, n_frames), ...] in order."""
    out = []
    cum = 0
    for p in paths:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            sys.exit(f"could not open {p}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        out.append((p, cum, n))
        cum += n
    return out


def extract_frame_chapters(index: list[tuple[Path, int, int]],
                           global_frame: int) -> np.ndarray | None:
    """Open the right chapter and read frame `global_frame`."""
    for path, start, n in index:
        if start <= global_frame < start + n:
            cap = cv2.VideoCapture(str(path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, global_frame - start)
            ok, frame = cap.read()
            cap.release()
            return frame if ok else None
    return None


def annotate(img: np.ndarray, lines: list[str]) -> np.ndarray:
    img = img.copy()
    h, w = img.shape[:2]
    scale = max(0.6, w / 1600)
    pad = int(20 * scale)
    line_h = int(36 * scale)
    box_h = pad * 2 + line_h * len(lines)
    cv2.rectangle(img, (0, 0), (int(w * 0.55), box_h), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (pad, pad + line_h * (i + 1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, int(2 * scale)), cv2.LINE_AA)
    return img


def resolve_videos(args, cam_names: list[str], task: str
                   ) -> dict[str, list[Path]]:
    """Return {cam_name: [chapter_paths]} from CLI args."""
    mapping: dict[str, list[Path]] = {}

    if args.videos:
        for spec in args.videos:
            if "=" not in spec:
                sys.exit(f"--videos entry must be 'cam=path1,path2,...': {spec!r}")
            cam, paths = spec.split("=", 1)
            cam = cam.strip()
            paths_list = [Path(p.strip()).expanduser() for p in paths.split(",")]
            mapping[cam] = paths_list

    if args.video_base:
        base = args.video_base.expanduser()
        for cam in cam_names:
            if cam in mapping:
                continue
            d = base / f"{cam}_{task}"
            if not d.exists():
                continue
            chapters = sorted(d.glob("GX*.MP4"))
            if chapters:
                mapping[cam] = chapters

    missing = [c for c in cam_names if c not in mapping]
    if missing:
        sys.exit(f"no videos resolved for: {missing}. "
                 f"Use --videos cam=path1,... or --video-base.")
    return mapping


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("alignment", type=Path)
    ap.add_argument("--videos", nargs="+", default=None,
                    help="per-camera chapter lists, format 'cam=a.MP4,b.MP4'")
    ap.add_argument("--video-base", type=Path, default=None,
                    help="base directory containing <cam>_<task>/ subdirs")
    ap.add_argument("-n", "--samples", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("plots"))
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    align = json.loads(args.alignment.read_text())
    cams = align["cameras"]
    names = sorted(cams.keys())
    task = args.alignment.stem

    cam_videos = resolve_videos(args, names, task)
    cam_chapters = {n: build_chapter_index(cam_videos[n]) for n in names}

    print(f"task: {task}", file=sys.stderr)
    for n in names:
        total = sum(c[2] for c in cam_chapters[n])
        print(f"  {n}: {len(cam_chapters[n])} chapter(s), {total} frames total",
              file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)

    # --- 1. per-camera fit plots ----------------------------------------
    for name in names:
        c = cams[name]
        x, y = load_sync_rows(Path(c["csv"]))
        a, b = c["a_ns_per_frame"], c["b_ns"]
        resid_ms = (y - (a * x + b)) / 1e6
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6),
                                       gridspec_kw={"height_ratios": [3, 1]},
                                       sharex=True)
        ax1.scatter(x, y / 1e9, s=10, alpha=0.6, label="decoded QR")
        xs = np.linspace(x.min(), x.max(), 200)
        ax1.plot(xs, (a * xs + b) / 1e9, "r-", lw=1,
                 label=f"fit (fps≈{1e9/a:.4f})")
        ax1.set_ylabel("real time (s)")
        ax1.set_title(f"[{task}] {name}: {len(x)} QR obs, "
                      f"rms={c['residual_rms_ns']/1e6:.2f} ms")
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax2.axhline(0, color="k", lw=0.5)
        ax2.scatter(x, resid_ms, s=8, alpha=0.6)
        ax2.set_xlabel("camera frame index")
        ax2.set_ylabel("residual (ms)")
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out / f"{task}_fit_{name}.png", dpi=110)
        plt.close(fig)

    # --- 2. residuals overlay ------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in names:
        c = cams[name]
        x, y = load_sync_rows(Path(c["csv"]))
        resid_ms = (y - (c["a_ns_per_frame"] * x + c["b_ns"])) / 1e6
        ax.scatter(x, resid_ms, s=10, alpha=0.6, label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.axhspan(-34.48 / 2, 34.48 / 2, alpha=0.08, color="green",
               label="QR quantization (±17.24 ms)")
    ax.set_xlabel("camera frame index")
    ax.set_ylabel("residual (ms)")
    ax.set_title(f"[{task}] QR residuals vs. linear fit")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / f"{task}_residuals.png", dpi=110)
    plt.close(fig)
    print(f"wrote fit plots and residuals to {args.out}", file=sys.stderr)

    # --- 3. side-by-side matched frames -------------------------------
    # Sample within the overlap of each camera's FULL recording (not just the
    # QR-decoded windows — those are deliberately disjoint per camera).
    cam_totals = {n: sum(c[2] for c in cam_chapters[n]) for n in names}
    overlap_lo = max(cams[n]["b_ns"] for n in names)
    overlap_hi = min(
        cams[n]["a_ns_per_frame"] * (cam_totals[n] - 1) + cams[n]["b_ns"]
        for n in names
    )
    if overlap_hi <= overlap_lo:
        print("WARNING: cameras' recordings don't overlap in real-time",
              file=sys.stderr)
        return

    sample_ts = np.linspace(overlap_lo, overlap_hi, args.samples)
    print(f"\nsampling {args.samples} points "
          f"[{overlap_lo/1e9:.2f}s .. {overlap_hi/1e9:.2f}s]", file=sys.stderr)

    for i, t_ns in enumerate(sample_ts):
        tiles = []
        info = [f"sample {i+1}/{args.samples}  T = {t_ns/1e9:.3f} s"]
        for name in names:
            c = cams[name]
            frame_f = (t_ns - c["b_ns"]) / c["a_ns_per_frame"]
            frame_i = int(round(frame_f))
            sub_ms = (frame_f - frame_i) * c["a_ns_per_frame"] / 1e6
            img = extract_frame_chapters(cam_chapters[name], frame_i)
            if img is None:
                print(f"  could not read {name} frame {frame_i}", file=sys.stderr)
                continue
            scale = args.height / img.shape[0]
            img = cv2.resize(img, (int(img.shape[1] * scale), args.height))
            tiles.append(annotate(img, [name, f"frame {frame_i}",
                                        f"sub-frame: {sub_ms:+.2f} ms"]))
            info.append(f"  {name}: frame {frame_i} "
                        f"(sub-frame {sub_ms:+.2f} ms)")

        if not tiles:
            continue
        combined = np.hstack(tiles)
        out_p = args.out / f"{task}_frame_{i+1:02d}_T{t_ns/1e9:.2f}s.jpg"
        cv2.imwrite(str(out_p), combined)
        print(f"\nwrote {out_p}", file=sys.stderr)
        for line in info:
            print(line, file=sys.stderr)


if __name__ == "__main__":
    main()
