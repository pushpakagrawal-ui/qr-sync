"""Generate the QR-code time-sync video and the take-separator PNG.

Renders one QR per video frame at exactly 29 fps. Each QR encodes its own
display-time in nanoseconds (`GS|<t_ns>`), so when a GoPro records the playback
the decoder can recover a wall-clock for each captured frame.

The 29 fps choice is intentional: against 30 / 60 fps GoPros it produces the
multi-frame "vernier" pattern that pins each camera's center-of-exposure to a
sub-frame offset (Ego-Exo4D appendix A.1).

Usage:
    python generate_video.py                       # 10 min, ./assets/
    python generate_video.py --minutes 30 --size 1440
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from qr_payload import (
    FRAME_PERIOD_NS,
    PLAYBACK_FPS,
    TAKE_SEPARATOR_PAYLOAD,
    encode_time,
)


def _make_qr(payload: str, size_px: int) -> Image.Image:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=1,
        border=2,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return img.resize((size_px, size_px), Image.NEAREST)


def _load_font(canvas_size: int, div: int) -> ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Menlo.ttc",
                 "/System/Library/Fonts/Supplemental/Andale Mono.ttf"):
        try:
            return ImageFont.truetype(path, canvas_size // div)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_frame(frame_idx: int, t_ns: int, canvas_size: int,
                font: ImageFont.ImageFont) -> np.ndarray:
    canvas = Image.new("RGB", (canvas_size, canvas_size), "white")
    qr_size = int(canvas_size * 0.82)
    canvas.paste(_make_qr(encode_time(t_ns), qr_size),
                 ((canvas_size - qr_size) // 2, int(canvas_size * 0.04)))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (canvas_size // 2, int(canvas_size * 0.93)),
        f"i={frame_idx}  t_ns={t_ns}",
        fill="black", font=font, anchor="mm",
    )
    return np.asarray(canvas)


def render_video(out_path: Path, minutes: float, canvas_size: int) -> None:
    total_frames = int(round(minutes * 60 * PLAYBACK_FPS))
    print(f"Rendering {total_frames} frames "
          f"({total_frames / PLAYBACK_FPS:.1f}s @ {PLAYBACK_FPS} fps) -> {out_path}",
          file=sys.stderr)

    font = _load_font(canvas_size, 36)
    cmd = [
        "ffmpeg", "-y",
        "-loglevel", "warning",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{canvas_size}x{canvas_size}",
        "-r", str(PLAYBACK_FPS),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-r", str(PLAYBACK_FPS),
        "-fps_mode", "cfr",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in tqdm(range(total_frames), unit="frame"):
            proc.stdin.write(
                _make_frame(i, i * FRAME_PERIOD_NS, canvas_size, font).tobytes()
            )
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")


def render_take_separator(out_path: Path, size_px: int) -> None:
    img = Image.new("RGB", (size_px, size_px), "white")
    qr_size = int(size_px * 0.82)
    img.paste(_make_qr(TAKE_SEPARATOR_PAYLOAD, qr_size),
              ((size_px - qr_size) // 2, int(size_px * 0.04)))
    draw = ImageDraw.Draw(img)
    draw.text((size_px // 2, int(size_px * 0.93)),
              "TAKE SEPARATOR", fill="black",
              font=_load_font(size_px, 24), anchor="mm")
    img.save(out_path)
    print(f"Wrote {out_path}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("assets"))
    ap.add_argument("--size", type=int, default=1080,
                    help="square frame edge in pixels (default 1080)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    render_video(args.out / f"qr_sync_{PLAYBACK_FPS}fps.mp4",
                 args.minutes, args.size)
    render_take_separator(args.out / "take_separator.png", args.size)


if __name__ == "__main__":
    main()
