"""QR payload format shared by generator and decoder.

Format: "GS|<t_ns>" where t_ns is the QR's nominal display time in nanoseconds.
The "GS" prefix lets the decoder ignore any incidental QRs in the recorded scene.
"""

from __future__ import annotations

PREFIX = "GS"
SEP = "|"
TAKE_SEPARATOR_PAYLOAD = f"{PREFIX}{SEP}TAKESEP"

# Playback rate of the QR sync video, in fps. This is intentionally 29 (not 30 or
# 29.97) so that 30 fps and 60 fps GoPro recordings exhibit the vernier pattern
# described in Ego-Exo4D appendix A.1, enabling sub-frame alignment.
PLAYBACK_FPS = 29
FRAME_PERIOD_NS = round(1_000_000_000 / PLAYBACK_FPS)  # 34,482,759 ns


def encode_time(t_ns: int) -> str:
    return f"{PREFIX}{SEP}{t_ns}"


def decode_payload(s: str) -> int | None:
    """Return the nanosecond timestamp from a sync-QR payload, or None.

    Returns None for the take separator and for anything not matching the
    expected prefix.
    """
    if not s or not s.startswith(PREFIX + SEP):
        return None
    body = s.split(SEP, 1)[1]
    if body == "TAKESEP":
        return None
    try:
        return int(body)
    except ValueError:
        return None


def is_take_separator(s: str) -> bool:
    return s == TAKE_SEPARATOR_PAYLOAD
