"""Render one frame-synced composite video per task in a T-shape layout.

  +------------------+------------------+
  |                  |                  |
  |          [    cam1 (head)    ]      |   <- top row, cam1 centered
  |                  |                  |
  +---------+--------+--------+---------+
  |         |                 |         |
  |         |  cam2 (L wrist) |         |   <- bottom row, cam2 + cam3
  |         |                 |         |
  +---------+-----------------+---------+

The layout mirrors how the GoPros are worn on the body — cam1 on the head, the
other two on the wrists below. All three tiles show frames at the SAME real-
time T, so pausing the video gives a frame-matched comparison.

Output: synced/<task>.mp4  (3 videos total, one per task)

Usage:
    python render_synced.py                       # all tasks, 2 min from overlap start
    python render_synced.py --tasks box           # one task
    python render_synced.py --start-sec 600       # 10 min into the real-time overlap
    python render_synced.py --duration 60         # 1 min instead of 2

Cam videos resolve via the same auto-discovery as verify.py: looks for
<base>/<cam>_<task>/GX*.MP4 — override with --video-base.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from verify import build_chapter_index, resolve_videos

# Canvas size — 16:9 720p so it plays cleanly in any viewer.
CANVAS_W, CANVAS_H = 1280, 720
# Each tile keeps the 4:3 GoPro aspect ratio.
TILE_W, TILE_H = 480, 360


class CamReader:
    """Sequential reader across chapter files; opens caps lazily, never seeks
    backwards because the alignment slope is positive (frame_idx grows
    monotonically with real time)."""

    def __init__(self, chapters: list[tuple[Path, int, int]]):
        self.chapters = chapters
        self.total = sum(c[2] for c in chapters)
        self._cap = None
        self._chap_idx = -1
        self._next_local = -1
        self._last_frame = None

    def read_global(self, g: int):
        if g < 0 or g >= self.total:
            return None
        # Find chapter
        for ci, (path, start, n) in enumerate(self.chapters):
            if start <= g < start + n:
                local = g - start
                if ci != self._chap_idx:
                    if self._cap is not None:
                        self._cap.release()
                    self._cap = cv2.VideoCapture(str(path))
                    self._chap_idx = ci
                    self._next_local = -1
                if local != self._next_local:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, local)
                ok, frame = self._cap.read()
                self._next_local = local + 1
                if not ok:
                    return self._last_frame
                self._last_frame = frame
                return frame
        return None

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def make_tile(frame, w: int, h: int) -> np.ndarray:
    if frame is None:
        return np.zeros((h, w, 3), dtype=np.uint8)
    return cv2.resize(frame, (w, h))


def draw_label(img, text: str, scale: float = 0.6) -> None:
    pad = 6
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, th + pad - 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_banner(canvas, text: str) -> None:
    pad = 10
    scale = 0.9
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(canvas, (0, 0), (tw + 2 * pad, th + 2 * pad), (0, 0, 0), -1)
    cv2.putText(canvas, text, (pad, th + pad - 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 255, 0), 2, cv2.LINE_AA)


def src_frame_idx(t_ns: int, cam: dict) -> tuple[int, float]:
    """(integer src frame, sub-frame offset in ms) given real-time t_ns."""
    a, b = cam["a_ns_per_frame"], cam["b_ns"]
    f = (t_ns - b) / a
    g = int(round(f))
    sub_ms = (f - g) * a / 1e6
    return g, sub_ms


def render_task(task: str, align: dict,
                cam_videos: dict[str, list[Path]],
                t0_ns: int, t1_ns: int,
                out_fps: float, out_path: Path) -> None:
    cams = align["cameras"]
    readers = {n: CamReader(build_chapter_index(cam_videos[n])) for n in cams}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps,
                             (CANVAS_W, CANVAS_H))
    if not writer.isOpened():
        sys.exit(f"could not open writer for {out_path}")

    # Tile positions on canvas:
    #   cam1 (head) — top row, centered
    #   cam2 (L wrist) — bottom row, left of center
    #   cam3 (R wrist) — bottom row, right of center
    pos_cam1 = ((CANVAS_W - TILE_W) // 2, 0)
    pos_cam2 = ((CANVAS_W // 2) - TILE_W, TILE_H)
    pos_cam3 = (CANVAS_W // 2,            TILE_H)
    layout = {"cam1": pos_cam1, "cam2": pos_cam2, "cam3": pos_cam3}
    label = {"cam1": "cam1 (head)",
             "cam2": "cam2 (L wrist)",
             "cam3": "cam3 (R wrist)"}

    out_dt_ns = int(1e9 / out_fps)
    n_out = int(round((t1_ns - t0_ns) / out_dt_ns))

    for k in range(n_out):
        t_ns = t0_ns + k * out_dt_ns
        canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)

        for name in ["cam1", "cam2", "cam3"]:
            if name not in cams or name not in layout:
                continue
            g, sub_ms = src_frame_idx(t_ns, cams[name])
            frame = readers[name].read_global(g)
            tile = make_tile(frame, TILE_W, TILE_H)
            draw_label(tile, f"{label[name]}  f{g}  ({sub_ms:+.0f}ms)")
            x, y = layout[name]
            canvas[y:y + TILE_H, x:x + TILE_W] = tile

        draw_banner(canvas, f"[{task}]  T = {t_ns / 1e9:7.3f} s")
        writer.write(canvas)

    writer.release()
    for r in readers.values():
        r.close()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    ap.add_argument("--video-base", type=Path, default=Path("~/Desktop"),
                    help="root for <cam>_<task>/GX*.MP4 chapters")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="restrict to these task names (default: all .json found)")
    ap.add_argument("--start-sec", type=float, default=0.0,
                    help="seconds INTO the real-time overlap to start the clip")
    ap.add_argument("--duration", type=float, default=120.0,
                    help="clip duration in seconds (default 120 = 2 min)")
    ap.add_argument("--fps", type=float, default=29.97,
                    help="output frame rate (default 29.97)")
    ap.add_argument("--out", type=Path, default=Path("synced"),
                    help="output directory; videos go to <out>/<task>.mp4")
    args = ap.parse_args()

    align_files = sorted(args.alignments_dir.glob("*.json"))
    if args.tasks:
        align_files = [f for f in align_files if f.stem in args.tasks]
    if not align_files:
        sys.exit(f"no alignment .json found in {args.alignments_dir}")

    args.out.mkdir(parents=True, exist_ok=True)

    for align_path in align_files:
        align = json.loads(align_path.read_text())
        task = align_path.stem
        cams = align["cameras"]
        names = sorted(cams.keys())

        ns = argparse.Namespace(videos=None, video_base=args.video_base)
        cam_videos = resolve_videos(ns, names, task)
        cam_chapters = {n: build_chapter_index(cam_videos[n]) for n in names}

        cam_totals = {n: sum(c[2] for c in cam_chapters[n]) for n in names}
        overlap_lo = max(int(cams[n]["b_ns"]) for n in names)
        overlap_hi = min(
            int(cams[n]["a_ns_per_frame"] * (cam_totals[n] - 1) + cams[n]["b_ns"])
            for n in names
        )
        t0_ns = overlap_lo + int(args.start_sec * 1e9)
        t1_ns = t0_ns + int(args.duration * 1e9)
        if t1_ns > overlap_hi:
            t1_ns = overlap_hi
            print(f"  {task}: clipping window to overlap end "
                  f"({(overlap_hi - t0_ns)/1e9:.1f}s effective)", file=sys.stderr)
        if t1_ns <= t0_ns:
            print(f"  {task}: empty window — skipping", file=sys.stderr)
            continue

        out_path = args.out / f"{task}.mp4"
        print(f"\n=== {task} ===  T=[{t0_ns/1e9:.2f}s .. {t1_ns/1e9:.2f}s]  "
              f"-> {out_path}", file=sys.stderr)
        render_task(task, align, cam_videos, t0_ns, t1_ns, args.fps, out_path)
        print(f"  wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
