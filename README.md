# gopro-sync

Sub-frame time synchronization for multiple GoPros via a QR-code video shown to
each camera at the start and end of a recording. Replicates the protocol from
**Ego-Exo4D** (arXiv 2311.18259, appendix A.1).

## How it works

1. A pre-rendered MP4 plays a sequence of QR codes on a phone at **exactly 29
   fps**. Each QR encodes its own display time in nanoseconds (`GS|<t_ns>`).
2. You record each GoPro while holding the phone in front of it for a few
   seconds at the start of the take, then again at the end.
3. In post, each GoPro clip is decoded into `(camera_frame_idx, t_ns)` pairs.
4. A robust linear fit per camera gives `t_ns = a · frame_idx + b`, where `a`
   is that camera's true per-frame interval and `b` is its offset to the common
   QR-time origin. All three cameras now share one timeline.

The 29 fps choice is deliberate: against 30 / 60 fps GoPros the rate mismatch
produces the "multi-QR" vernier pattern that pins each camera's center-of-
exposure to ~±0.5 ms instead of the QR's full 34.5 ms display window.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# requires ffmpeg on PATH (brew install ffmpeg)
```

## 1. Generate the sync video and take-separator

```bash
.venv/bin/python generate_video.py --minutes 10
# -> assets/qr_sync_29fps.mp4
# -> assets/take_separator.png
```

Transfer `qr_sync_29fps.mp4` to the phone you'll use during recording. Play it
**full-screen, landscape-locked, brightness max, low-power mode off**. Verify
once with a 240 fps slow-mo camera that playback is genuinely at 29 fps and
the QR changes smoothly.

Print or display `take_separator.png` — you'll flash it to one GoPro between
takes.

## 2. Recording procedure

1. Mount all GoPros on tripods. Set **identical resolution and frame rate**
   on all three (recommended: 60 fps for the 3-frame vernier pattern).
2. Start all three GoPros recording (Quik group control or one by one — the
   exact start time doesn't matter; QR fixes alignment).
3. **Start anchor:** play the QR video on the phone, hold it ~30 cm in front
   of GoPro #1 for ~3 seconds, then move to #2, then #3. Steady, in focus,
   no rotation mid-playback.
4. Run your take. To mark the boundary between takes, flash the take separator
   to **one** GoPro.
5. **End anchor:** repeat step 3.
6. Stop all cameras.

## 3. Decode each clip

For each GoPro MP4, extract the QRs and write a CSV:

```bash
.venv/bin/python decode.py /path/to/GH010001.MP4 decoded/cam1.csv \
    --crop 1200,400,800,800     # ROI where the phone appears (optional, ~10x faster)
```

For long captures, restrict to the anchor regions to save time:

```bash
.venv/bin/python decode.py GH010001.MP4 decoded/cam1.csv --start-sec 0   --end-sec 25
.venv/bin/python decode.py GH010001.MP4 decoded/cam1.csv --start-sec 595 --end-sec 620
```

(Then concatenate the two CSVs into one before alignment.)

## 4. Align

```bash
.venv/bin/python align.py decoded/cam1.csv decoded/cam2.csv decoded/cam3.csv \
    --out alignments/take01.json
```

The output JSON gives `(a_ns_per_frame, b_ns)` per camera. To map frames:

```python
# camera frame_idx -> common wallclock ns
t_ns = a * frame_idx + b
# common wallclock ns -> camera frame_idx
frame_idx = round((t_ns - b) / a)
```

stderr also prints a one-line summary per camera:

```
cam1 (ref): fps≈59.9402  rms=0.412ms  max=1.103ms  inliers=187/189
cam2      : fps≈59.9398  rms=0.451ms  max=1.250ms  inliers=181/184
cam3      : fps≈59.9405  rms=0.388ms  max=0.971ms  inliers=190/192
```

Healthy numbers: `rms < 1 ms`, `max < 5 ms`, `inliers/total > 95%`.

## 5. Verify

Build a side-by-side video at a known event (clap, contact, snap) and confirm
all three frames coincide within ±1 frame. The paper's logic: if the error is
±1 frame at both anchor regions, it stays within ±1 frame across the take.

## Failure modes

- **Phone secretly not at 29 fps.** Validates with a 240 fps slow-mo capture.
- **Orientation flip mid-playback** — lock orientation before hitting play.
- **Power saving / refresh-rate throttling** — disable.
- **Too few decoded QRs.** Increase brightness, reduce camera-to-phone distance,
  hold the phone steadier, or extend each anchor region to 5–10 seconds.
- **High residuals.** Often a rolling-shutter / motion artifact — re-record
  with the phone held perfectly still.

If a take fails QR sync, fall back to event-based manual alignment (paper
recovered ~30% of captures this way).

## Files

| File | Purpose |
| --- | --- |
| `qr_payload.py` | shared encode/decode of the QR payload format |
| `generate_video.py` | build the QR sync MP4 + take-separator PNG |
| `decode.py` | MP4 → CSV of `(frame_idx, t_ns)` |
| `align.py` | CSVs → per-camera `(a, b)` linear fit JSON |
# qr-sync
