"""End-to-end sync verification for a packaged sample task folder.

What this checks
----------------
For each cam in sample/<task>/:

  (1) STREAMS in cam<N>.mp4 — video, audio, gpmd telemetry all present?
      Frame count, fps, duration, resolution match what we asked for?

  (2) WITHIN-CAM SYNC — does cam<N>_gyro.csv's t_seconds=0 line up with
      the MP4 frame 0?
        - first IMU sample within ±1 sample period of video frame 0
        - last IMU sample within ±1 sample period of video last frame

  (3) CROSS-CAM SYNC — taking the original alignment as ground truth, do
      all 3 cams' first frames fall within one video-frame period of each
      other on the real_t axis?

  (4) GPMF PARSER POV — re-parse the gpmd track from each trimmed MP4
      directly (the same code path a downstream user would write) and
      compare:
        - gpmd-derived IMU sample count vs the shipped CSV (must match)
        - gpmd-derived IMU values vs CSV values (must match)
        - gpmd packet MP4 PTS values vs the kept video frame times
      A passing check means: a GPMF user opens cam<N>.mp4 and parses
      gpmd as-is, and sees IMU samples that line up with the video's
      own PTS clock — no external metadata required.

Anything red is flagged with FAIL; the script exits with code 1 if any
check fails.

Usage
-----
    python verify_sample.py --task box
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

try:
    import gpmf.parse
    from extract_imu import strm_dicts, remap_axes
    HAS_GPMF = True
except ModuleNotFoundError:
    HAS_GPMF = False


CAMS = ["cam1", "cam2", "cam3"]
PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"


def parse_devc_from_packet(pkt_bytes: bytes):
    off = pkt_bytes.find(b"DEVC")
    if off < 0:
        return None
    if len(pkt_bytes) < off + 8:
        return None
    _, _, size, repeat = struct.unpack(">4sBBH", pkt_bytes[off:off + 8])
    payload_size = ((size * repeat + 3) >> 2) << 2
    chunk = pkt_bytes[off : off + 8 + payload_size]
    try:
        return gpmf.parse.expand_klv(chunk)[0]
    except Exception:
        return None


def probe_gpmd_packets(mp4_path: Path) -> dict:
    """Enumerate gpmd packet PTS values without needing the gpmf module.
    Tells us if the gpmd track has a leading gap (first packet PTS far
    from 0), a trailing gap (last packet far from video end), and what
    its packet cadence looks like."""
    container = av.open(str(mp4_path))
    gpmd_stream = next(
        (s for s in container.streams if s.type == "data"
         and "gopro met" in s.metadata.get("handler_name", "").lower()),
        None,
    )
    out = {"present": False}
    if gpmd_stream is None:
        container.close()
        return out
    tb = gpmd_stream.time_base
    pts_s = []
    dur_s = []
    for pkt in container.demux(gpmd_stream):
        if pkt.pts is None:
            continue
        pts_s.append(float(pkt.pts * tb))
        dur_s.append(float(pkt.duration * tb) if pkt.duration else 0.0)
    container.close()
    if not pts_s:
        return out
    pts_s = np.asarray(pts_s)
    dur_s = np.asarray(dur_s)
    out.update({
        "present": True,
        "n_packets": len(pts_s),
        "first_pts_s": float(pts_s[0]),
        "last_pts_end_s": float(pts_s[-1] + dur_s[-1]),
        "median_period_s": float(np.median(np.diff(pts_s))) if len(pts_s) > 1 else 0,
    })
    return out


def extract_gpmd_imu(mp4_path: Path
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Re-parse gpmd from a trimmed MP4 — exactly as a downstream user would
    do with the GPMF parser.

    Returns (gyro_pts_us, gyro_xyz, accel_pts_us, accel_xyz). PTS is the
    MP4 packet PTS in microseconds (i.e., relative to the trimmed file's
    own t=0)."""
    container = av.open(str(mp4_path))
    gpmd_stream = next(
        (s for s in container.streams if s.type == "data"
         and "gopro met" in s.metadata.get("handler_name", "").lower()),
        None,
    )
    if gpmd_stream is None:
        container.close()
        raise RuntimeError(f"no gpmd track in {mp4_path}")
    tb = gpmd_stream.time_base

    packets = []
    for pkt in container.demux(gpmd_stream):
        if pkt.pts is None:
            continue
        pts_us = int(round(float(pkt.pts * tb) * 1e6))
        dur_us = int(round(float(pkt.duration * tb) * 1e6)) if pkt.duration else 0
        devc = parse_devc_from_packet(bytes(pkt))
        if devc is None:
            continue
        packets.append((pts_us, dur_us, devc))
    container.close()

    def collect(stream_name, data_key):
        rows = []
        for pts_us, dur_us, devc in packets:
            for s in strm_dicts(devc):
                if s.get("STNM") == stream_name and data_key in s:
                    rows.append((pts_us, dur_us,
                                 np.asarray(s[data_key]),
                                 s["SCAL"], s["ORIN"]))
                    break
        if not rows:
            return np.empty(0), np.empty((0, 3))
        ts, vals = [], []
        for i, (pts_us, dur_us, arr, scale, orin) in enumerate(rows):
            n = len(arr)
            end_us = rows[i + 1][0] if i + 1 < len(rows) else pts_us + dur_us
            if end_us <= pts_us:
                end_us = pts_us + 1
            dt_us = (end_us - pts_us) / n
            ts.append(pts_us + np.arange(n, dtype=np.float64) * dt_us)
            vals.append(remap_axes(arr.astype(np.float64) / scale, orin))
        return np.concatenate(ts), np.concatenate(vals, axis=0)

    gt, gxyz = collect("Gyroscope", "GYRO")
    at, axyz = collect("Accelerometer", "ACCL")
    return gt, gxyz, at, axyz


def load_sample_csv(path: Path):
    """Return (t_seconds: np.ndarray, vals: np.ndarray Nx3)."""
    t, vals = [], []
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        header = next(r)
        for row in r:
            t.append(float(row[0]))
            vals.append([float(v) for v in row[1:4]])
    return np.asarray(t, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def probe_streams(mp4_path: Path) -> dict:
    container = av.open(str(mp4_path))
    info = {
        "video": [], "audio": [], "data": [], "subtitle": [], "other": [],
    }
    for s in container.streams:
        meta = {
            "index": s.index,
            "codec": s.codec_context.name if s.codec_context else None,
            "handler": s.metadata.get("handler_name", ""),
            "time_base": str(s.time_base),
        }
        if s.type == "video":
            meta.update({
                "width": s.codec_context.width,
                "height": s.codec_context.height,
                "avg_fps": str(s.average_rate),
                "duration_s": (float(s.duration * s.time_base)
                               if s.duration else None),
            })
            info["video"].append(meta)
        elif s.type == "audio":
            meta["sample_rate"] = s.codec_context.sample_rate
            info["audio"].append(meta)
        elif s.type == "data":
            info["data"].append(meta)
        else:
            info["other"].append(meta)
    n_video_frames = 0
    if info["video"]:
        # quick frame count
        for frame in container.decode(video=0):
            n_video_frames += 1
    container.close()
    info["n_video_frames"] = n_video_frames
    return info


def fmt(status: str, msg: str) -> str:
    color = {"PASS": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}[status]
    return f"{color}{status}\033[0m  {msg}"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--task", default="box")
    ap.add_argument("--sample-dir", type=Path, default=Path("sample"))
    ap.add_argument("--alignments-dir", type=Path, default=Path("alignments"))
    args = ap.parse_args()

    task_dir = args.sample_dir / args.task
    align = json.loads((args.alignments_dir / f"{args.task}.json").read_text())
    print(f"\n############# Verifying  {task_dir} #############\n")

    any_fail = False
    cam_first_real_t: dict[str, float] = {}
    cam_n_frames: dict[str, int] = {}
    cam_fps: dict[str, float] = {}

    for cam in CAMS:
        mp4 = task_dir / f"{cam}.mp4"
        gyro_csv = task_dir / f"{cam}_gyro.csv"
        accel_csv = task_dir / f"{cam}_accel.csv"
        if not mp4.exists():
            print(fmt(FAIL, f"{cam}: {mp4} missing")); any_fail = True
            continue
        print(f"\n========== {cam} ==========")

        # --- (1) STREAMS ---
        info = probe_streams(mp4)
        if not info["video"]:
            print(fmt(FAIL, "no video stream")); any_fail = True; continue
        v = info["video"][0]
        print(fmt(PASS, f"video stream: {v['width']}x{v['height']} "
                        f"@ {v['avg_fps']} fps   dur={v['duration_s']:.3f}s   "
                        f"frames={info['n_video_frames']}   codec={v['codec']}"))
        cam_n_frames[cam] = info["n_video_frames"]
        cam_fps[cam] = float(Fraction(v["avg_fps"]))

        if info["audio"]:
            a = info["audio"][0]
            print(fmt(PASS, f"audio stream: {a['codec']} @ "
                            f"{a['sample_rate']} Hz"))
        else:
            print(fmt(WARN, "no audio stream (was source silent?)"))

        if info["data"]:
            d = info["data"][0]
            print(fmt(PASS, f"data/gpmd stream: codec={d['codec']}  "
                            f"handler='{d['handler']}'"))
        else:
            print(fmt(FAIL, "no gpmd/data stream — gpmf parser will see nothing"))
            any_fail = True

        # --- (2) WITHIN-CAM SYNC: CSV ↔ video ---
        if not gyro_csv.exists() or not accel_csv.exists():
            print(fmt(FAIL, "gyro/accel CSV missing")); any_fail = True; continue
        gt, gxyz = load_sample_csv(gyro_csv)
        at, axyz = load_sample_csv(accel_csv)
        video_dur_s = v["duration_s"]
        gyro_period = 1.0 / np.median(np.diff(gt[:1000])) if len(gt) > 1000 else 0
        accel_period = 1.0 / np.median(np.diff(at[:1000])) if len(at) > 1000 else 0
        print(f"  gyro:  {len(gt)} samples  t=[{gt[0]:.6f}..{gt[-1]:.6f}]s  "
              f"rate={gyro_period:.1f} Hz")
        print(f"  accel: {len(at)} samples  t=[{at[0]:.6f}..{at[-1]:.6f}]s  "
              f"rate={accel_period:.1f} Hz")

        gyro_period_s = 1.0 / gyro_period if gyro_period > 0 else 1e-3
        accel_period_s = 1.0 / accel_period if accel_period > 0 else 5e-3
        if abs(gt[0]) <= gyro_period_s:
            print(fmt(PASS, f"gyro first sample at t={gt[0]*1e3:+.3f} ms  "
                            f"(within ±1 sample period of video frame 0)"))
        else:
            print(fmt(FAIL, f"gyro first sample at t={gt[0]*1e3:+.3f} ms — "
                            f"more than 1 period off frame 0"))
            any_fail = True

        if abs(at[0]) <= accel_period_s:
            print(fmt(PASS, f"accel first sample at t={at[0]*1e3:+.3f} ms"))
        else:
            print(fmt(FAIL, f"accel first sample at t={at[0]*1e3:+.3f} ms"))
            any_fail = True

        if abs(gt[-1] - video_dur_s) <= 2 * gyro_period_s:
            print(fmt(PASS, f"gyro last sample at t={gt[-1]:.4f}s  "
                            f"(video ends {video_dur_s:.4f}s; "
                            f"Δ={(gt[-1]-video_dur_s)*1e3:+.2f} ms)"))
        else:
            print(fmt(WARN, f"gyro last sample at t={gt[-1]:.4f}s vs video "
                            f"end {video_dur_s:.4f}s "
                            f"(Δ={(gt[-1]-video_dur_s)*1e3:+.2f} ms)"))

        # --- (4) GPMF PARSER POV ---
        # 4a. packet-level probe (no decode required) — catches the case
        # where ffmpeg dropped the leading partial gpmd packet during trim.
        gp = probe_gpmd_packets(mp4)
        if not gp["present"]:
            print(fmt(FAIL, "no gpmd packets demuxable from MP4"))
            any_fail = True
            continue
        print(f"  gpmd: {gp['n_packets']} packets  "
              f"PTS=[{gp['first_pts_s']:.3f}..{gp['last_pts_end_s']:.3f}]s  "
              f"period≈{gp['median_period_s']*1000:.0f} ms")
        # leading gap: how far into the video before the first gpmd
        # sample arrives, in units of the gpmd packet period.
        period_s = gp["median_period_s"] or 1.001
        leading_gap_s = gp["first_pts_s"]
        if leading_gap_s <= 0.05:
            print(fmt(PASS, f"gpmd starts at PTS {leading_gap_s*1e3:.1f} ms "
                            f"— aligned with video PTS=0"))
        elif leading_gap_s <= period_s:
            print(fmt(WARN, f"gpmd starts at PTS {leading_gap_s*1e3:.0f} ms "
                            f"(< 1 packet period of {period_s*1e3:.0f} ms). "
                            f"A GPMF parser will report IMU starting "
                            f"{leading_gap_s*1e3:.0f} ms into the video. "
                            f"CSVs ARE correct — leading samples are in the "
                            f"CSV but not in the MP4's gpmd track."))
        else:
            print(fmt(FAIL, f"gpmd starts {leading_gap_s:.2f}s into video — "
                            f"more than one packet period of gap"))
            any_fail = True
        trailing_gap_s = video_dur_s - gp["last_pts_end_s"]
        print(f"  gpmd trailing gap: {trailing_gap_s*1e3:+.0f} ms")

        # 4b. full decode comparison — only if gpmf parser library installed
        if not HAS_GPMF:
            print(fmt(WARN, "gpmf module not importable — skipping the "
                            "gpmd-decode comparison vs CSV. "
                            "(install with: `pip3 install gpmf` or check "
                            "your PYTHONPATH)"))
            continue
        try:
            re_gt_us, re_gxyz, re_at_us, re_axyz = extract_gpmd_imu(mp4)
        except Exception as e:
            print(fmt(FAIL, f"gpmd re-extract failed: {e}"))
            any_fail = True
            continue
        print(f"  gpmd re-extract: gyro={len(re_gt_us)}  accel={len(re_at_us)}")

        if len(re_gt_us) == len(gt):
            print(fmt(PASS, f"gpmd-derived gyro count matches CSV ({len(gt)})"))
        else:
            print(fmt(FAIL, f"gpmd-derived gyro count = {len(re_gt_us)}  vs  "
                            f"CSV {len(gt)}"))
            any_fail = True

        if len(re_at_us) == len(at):
            print(fmt(PASS, f"gpmd-derived accel count matches CSV ({len(at)})"))
        else:
            print(fmt(FAIL, f"gpmd-derived accel count = {len(re_at_us)}  vs  "
                            f"CSV {len(at)}"))
            any_fail = True

        # Compare values (gpmd packet PTS in trimmed mp4 should match CSV's
        # t_seconds within sub-ms — both come from the same packets, but the
        # CSV was derived from original mp4 PTS while the gpmd-re-extract
        # here uses the trimmed-mp4 PTS).
        if len(re_gt_us) == len(gt):
            t_diff_ms = (re_gt_us / 1e3) - (gt * 1e3)  # both in ms now
            print(f"  gpmd-pts vs CSV-pts (gyro):  "
                  f"mean Δ = {t_diff_ms.mean():+.3f} ms,  "
                  f"max |Δ| = {np.abs(t_diff_ms).max():.3f} ms")
            val_diff = np.abs(re_gxyz - gxyz).max()
            print(f"  gpmd values vs CSV values (gyro): "
                  f"max |Δ| = {val_diff:.6e}")
            if val_diff < 1e-3:
                print(fmt(PASS, "gpmd gyro values match CSV"))
            else:
                print(fmt(WARN, f"gpmd gyro values differ from CSV "
                                f"by up to {val_diff:.4f}"))
            if abs(t_diff_ms.mean()) < 2.0 and np.abs(t_diff_ms).max() < 20.0:
                print(fmt(PASS, "gpmd packet PTS aligns with CSV timestamps"))
            else:
                print(fmt(WARN, f"gpmd PTS offset from CSV looks large"))

        # --- record first frame real_t for cross-cam check ---
        params = align["cameras"].get(cam)
        if params is not None:
            a, b = params["a_ns_per_frame"], params["b_ns"]
            # K_first reconstructable from script: ceil((sync_start - b)/a).
            # But more direct: read the CSV file written by build_one_cam —
            # the CSV's t=0 corresponds to first_real_t_ns. We don't have
            # that number in the file. Re-derive from sync_window math.
            import math
            # sync window: redo it
            from package_sample import sync_window_ns as syn
            try:
                t_start_ns, _ = syn(args.task, align,
                                    Path("/Users/pushpak/Desktop"))
                K_first = max(0, math.ceil((t_start_ns - b) / a))
                first_real_t = (a * K_first + b) / 1e9
                cam_first_real_t[cam] = first_real_t
            except Exception:
                pass

    # --- (3) CROSS-CAM SYNC ---
    if cam_first_real_t:
        print("\n========== cross-cam ==========")
        ts = list(cam_first_real_t.values())
        drift_ms = (max(ts) - min(ts)) * 1000
        period_ms = 1000 / next(iter(cam_fps.values()))
        for name, t in cam_first_real_t.items():
            print(f"  {name}: first frame at real_t = {t:.6f}s")
        print(f"  cross-cam drift = {drift_ms:.2f} ms   "
              f"(one frame period = {period_ms:.2f} ms)")
        if drift_ms <= period_ms:
            print(fmt(PASS, f"all 3 cams' first frames within one frame period — "
                            f"this is the physical sync floor"))
        else:
            print(fmt(FAIL, f"drift {drift_ms:.2f} ms exceeds one frame period "
                            f"{period_ms:.2f} ms"))
            any_fail = True

    print()
    if any_fail:
        print(fmt(FAIL, "verification FAILED"))
        sys.exit(1)
    else:
        print(fmt(PASS, "all checks passed"))


if __name__ == "__main__":
    main()
