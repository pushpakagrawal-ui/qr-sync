"""Decode QR sync timestamps from GoPro MP4(s) -> CSV.

Multiple inputs are treated as **one continuous recording** — GoPro splits
long recordings into chapter files (~4 GB each, e.g. GX01xxxx.MP4, GX02xxxx,
GX03xxxx). The frame counter and camera clock continue across them seamlessly.
Pass chapter files in order:

    python decode.py GX01xxxx.MP4 GX02xxxx.MP4 GX03xxxx.MP4

The output CSV uses **cumulative** frame indices across all chapters, so
align.py sees one continuous timeline.

Output CSV columns: frame_idx, t_ns, kind, raw
    kind = SYNC    -> t_ns is the QR-encoded nanosecond timestamp
    kind = TAKESEP -> take separator detected, t_ns is blank
    kind = OTHER   -> some other QR (ignored by aligner)
    kind = ""      -> no QR decoded this frame

--start-sec / --end-sec are interpreted against the **combined** timeline.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

from qr_payload import decode_payload, is_take_separator

WECHAT_MODEL_DIR = Path(__file__).parent / ".wechat_models"
WECHAT_MODEL_FILES = ("detect.prototxt", "detect.caffemodel",
                      "sr.prototxt", "sr.caffemodel")


def _make_detector():
    """Prefer WeChat QR detector — only one that reliably decodes GoPro fisheye
    captures of screen-displayed QRs. Tries 4 rotations (0/90/180/270) per
    frame because the phone may be held in any orientation relative to the
    camera. Caches the last-successful rotation as a hint for the next frame
    (usually the operator's hand is steady within an anchor)."""
    rotations = [
        ("0",   None),
        ("270", cv2.ROTATE_90_COUNTERCLOCKWISE),
        ("90",  cv2.ROTATE_90_CLOCKWISE),
        ("180", cv2.ROTATE_180),
    ]
    state = {"last_idx": 0}

    paths = [WECHAT_MODEL_DIR / f for f in WECHAT_MODEL_FILES]
    if all(p.exists() for p in paths) and hasattr(cv2, "wechat_qrcode"):
        det = cv2.wechat_qrcode.WeChatQRCode(*[str(p) for p in paths])
        def run(g):
            texts, _ = det.detectAndDecode(g)
            return texts[0] if texts else ""
        print("decoder: WeChat QR (.wechat_models/) with rotation fallback",
              file=sys.stderr)
    else:
        print("WARNING: WeChat QR models missing — falling back to "
              "cv2.QRCodeDetector. Run:\n"
              "  mkdir -p .wechat_models && cd .wechat_models && for f in "
              "detect.prototxt detect.caffemodel sr.prototxt sr.caffemodel; do "
              "curl -sLO https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/"
              "wechat_qrcode/$f; done", file=sys.stderr)
        det = cv2.QRCodeDetector()
        def run(g):
            try:
                s, _, _ = det.detectAndDecode(g)
                return s
            except cv2.error:
                return ""

    def decode(gray):
        # Try the last successful rotation first, then fall back to scanning
        # all 4. This keeps the common case at 1 detector call.
        order = [state["last_idx"]] + [
            i for i in range(len(rotations)) if i != state["last_idx"]
        ]
        for idx in order:
            _, code = rotations[idx]
            g = gray if code is None else cv2.rotate(gray, code)
            s = run(g)
            if s:
                state["last_idx"] = idx
                return s
        return ""
    return decode


def _parse_crop(s: str) -> tuple[int, int, int, int]:
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be x,y,w,h")
    return tuple(parts)  # type: ignore[return-value]


def _probe_chapter(path: Path) -> tuple[float, int]:
    """Return (fps, total_frames) for a single chapter, without holding the file open."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, total


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="one or more GoPro MP4s (chapter files in order)")
    ap.add_argument("--output", "-o", type=Path, default=None,
                    help="output CSV path (default: decoded/<first-input-stem>.csv)")
    ap.add_argument("--crop", type=_parse_crop, default=None,
                    help="ROI x,y,w,h in pixels where the phone appears")
    ap.add_argument("--start-sec", type=float, default=0.0,
                    help="start time on the COMBINED timeline")
    ap.add_argument("--end-sec", type=float, default=None,
                    help="end time on the COMBINED timeline (default: full)")
    ap.add_argument("--windows", type=str, default=None,
                    help="multiple time windows on the combined timeline, "
                         "e.g. '0-20,1200-1220' decodes the first 20 s and "
                         "the last 20 s of a 1220 s recording. Overrides "
                         "--start-sec / --end-sec.")
    ap.add_argument("--downscale", type=int, default=1,
                    help="integer downscale of the ROI before detection")
    ap.add_argument("--decode-only", action="store_true",
                    help="omit rows with no decoded QR")
    args = ap.parse_args()

    if args.output is None:
        args.output = Path("decoded") / f"{args.inputs[0].stem}.csv"

    # Probe every chapter up front so we know the combined length and have a
    # single global frame budget for --start-sec/--end-sec.
    chapters = []  # list of (path, fps, frame_count, cumulative_start_frame)
    cum = 0
    for p in args.inputs:
        fps, n = _probe_chapter(p)
        chapters.append((p, fps, n, cum))
        cum += n
    total_combined = cum
    fps0 = chapters[0][1]
    fps_mismatch = [c[1] for c in chapters if abs(c[1] - fps0) > 0.01]
    if fps_mismatch:
        print(f"warning: chapter fps mismatch (using {fps0:.3f}): {fps_mismatch}",
              file=sys.stderr)

    print(f"{len(chapters)} chapter(s)  combined frames={total_combined}  "
          f"fps={fps0:.3f}", file=sys.stderr)
    for p, _, n, off in chapters:
        print(f"  {p.name}: {n} frames  [global {off}..{off+n-1}]", file=sys.stderr)

    # Resolve all "windows" (in frame indices on the combined timeline) to
    # process. Either from --windows, or a single window from --start/--end.
    if args.windows:
        windows = []
        for part in args.windows.split(","):
            if "-" not in part:
                sys.exit(f"--windows entry {part!r} must look like 'start-end'")
            lo_s, hi_s = part.split("-", 1)
            lo = max(0, int(float(lo_s) * fps0))
            hi = min(total_combined, int(float(hi_s) * fps0))
            if hi <= lo:
                sys.exit(f"--windows entry {part!r} is empty after clamping")
            windows.append((lo, hi))
        windows.sort()
    else:
        start_frame = int(args.start_sec * fps0) if fps0 > 0 else 0
        end_frame = (int(args.end_sec * fps0)
                     if (args.end_sec is not None and fps0 > 0)
                     else total_combined)
        end_frame = min(end_frame, total_combined)
        start_frame = max(0, start_frame)
        if end_frame <= start_frame:
            sys.exit(f"empty range: start_frame={start_frame} end_frame={end_frame}")
        windows = [(start_frame, end_frame)]

    total_to_process = sum(hi - lo for lo, hi in windows)
    print(f"decoding {len(windows)} window(s), total {total_to_process} frames "
          f"({total_to_process / fps0:.1f} s of footage):", file=sys.stderr)
    for lo, hi in windows:
        print(f"  frames {lo}..{hi}  ({lo/fps0:.2f}s..{hi/fps0:.2f}s)",
              file=sys.stderr)

    decode_qr = _make_detector()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_idx", "t_ns", "kind", "raw"])

        with tqdm(total=total_to_process, unit="frame") as pbar:
            for win_lo, win_hi in windows:
                global_frame = win_lo
                for path, _, n, off in chapters:
                    chap_end_global = off + n
                    if chap_end_global <= win_lo:
                        continue
                    if off >= win_hi:
                        break
                    local_start = max(0, win_lo - off)
                    local_end = min(n, win_hi - off)
                    cap = cv2.VideoCapture(str(path))
                    if local_start:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, local_start)
                    local_frame = local_start
                    global_frame = off + local_start
                    while local_frame < local_end:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        roi = frame
                        if args.crop:
                            x, y, cw, ch = args.crop
                            roi = frame[y:y + ch, x:x + cw]
                        if args.downscale > 1:
                            h, ww = roi.shape[:2]
                            roi = cv2.resize(
                                roi, (ww // args.downscale, h // args.downscale),
                                interpolation=cv2.INTER_AREA,
                            )
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        payload = decode_qr(gray)

                        if payload:
                            if is_take_separator(payload):
                                w.writerow([global_frame, "", "TAKESEP", payload])
                            else:
                                t_ns = decode_payload(payload)
                                if t_ns is not None:
                                    w.writerow([global_frame, t_ns, "SYNC", payload])
                                elif not args.decode_only:
                                    w.writerow([global_frame, "", "OTHER", payload])
                        elif not args.decode_only:
                            w.writerow([global_frame, "", "", ""])

                        local_frame += 1
                        global_frame += 1
                        pbar.update(1)
                    cap.release()

    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
