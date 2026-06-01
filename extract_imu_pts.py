"""Extract GoPro IMU using MP4 packet PTS (sub-ms within-cam sync).

The old extract_imu.py used the gpmd's internal STMP field, whose origin is
the camera's HW counter (microseconds since power-on) rather than the start
of the recording. That forced us to subtract `first_stmp` as an anchor and
assume IMU sample 0 fires at the same instant as video frame 0 — an
assumption we couldn't verify and that was bounded by ~60 ms (the duration
mismatch between STMP span and video span).

This extractor instead reads each gpmd packet's MP4 PTS directly with PyAV.
gpmd packets and video frames share the MP4 time origin (both start at PTS
0.000 and end at the same chapter duration), so the resulting per-sample
times are video-aligned with no anchor guess required.

Within each packet, samples are linearly interpolated between the packet's
own PTS and the next packet's PTS (or PTS + duration for the last packet).

For chaptered recordings, video frame indices and MP4 PTS are summed across
chapters in order so the output is one continuous timeline matching the
sequence the alignment expects.

Output — two CSVs per recording (kept separate because accel and gyro have
different native sample rates and their own timestamps):

    <prefix>_gyro.csv   columns: mp4_pts_us, gx, gy, gz       (~1576 Hz)
    <prefix>_accel.csv  columns: mp4_pts_us, ax, ay, az       (~197 Hz)

Each file's first line is a `# fps=N/D  video_span_us=K` comment with the
source video frame rate (rational) and span, so downstream tools can recover
those without re-probing the MP4.

Usage:
    python extract_imu_pts.py GX01xxxx.MP4 GX02xxxx.MP4 GX03xxxx.MP4 \\
        -o imu_pts/box_cam1
"""

from __future__ import annotations

import argparse
import csv
import struct
import sys
from pathlib import Path

import av
import numpy as np

import gpmf.parse

from extract_imu import remap_axes, strm_dicts


def parse_devc_bytes(pkt: bytes):
    """Extract the DEVC chunk from a gpmd MP4 packet's payload.

    Each gpmd packet contains a single DEVC chunk possibly followed by
    null padding. `expand_klv` rejects the trailing padding, so we read
    the chunk header, compute its true byte length, and slice only that.
    Returns None if the packet has no DEVC marker (rare metadata-only
    packets we can safely skip)."""
    off = pkt.find(b"DEVC")
    if off < 0:
        return None
    if len(pkt) < off + 8:
        return None
    _, _, size, repeat = struct.unpack(">4sBBH", pkt[off:off + 8])
    payload_size = ((size * repeat + 3) >> 2) << 2
    chunk = pkt[off : off + 8 + payload_size]
    return gpmf.parse.expand_klv(chunk)[0]


def collect_chapter(path: Path, chap_offset_us: int):
    """Iterate gpmd packets in `path`, return list of (pts_us, duration_us,
    devc) tuples. `chap_offset_us` is added to each pts so multi-chapter
    timelines concatenate."""
    container = av.open(str(path))
    # Match the gpmd track by handler name. PyAV exposes the raw handler-name
    # atom which has a leading length byte (e.g. b'\x0bGoPro MET  '), so we
    # check substring rather than equality.
    gpmd_stream = next(
        (s for s in container.streams if s.type == 'data'
         and 'gopro met' in s.metadata.get('handler_name', '').lower()),
        None,
    )
    if gpmd_stream is None:
        container.close()
        raise RuntimeError(f"no gpmd stream in {path}")

    tb = gpmd_stream.time_base  # Fraction (e.g., 1/1000)
    packets = []
    for pkt in container.demux(gpmd_stream):
        if pkt.pts is None or pkt.dts is None:
            continue
        pts_us = int(round(float(pkt.pts * tb) * 1e6))
        dur_us = int(round(float(pkt.duration * tb) * 1e6)) if pkt.duration else 0
        devc = parse_devc_bytes(bytes(pkt))
        if devc is None:
            continue
        packets.append((pts_us + chap_offset_us, dur_us, devc))
    container.close()
    return packets


def chapter_video_meta(path: Path) -> tuple[int, "av.utils.Fraction"]:
    """Return (video_duration_us, video_fps_fraction) for one chapter.

    Duration is needed so we can trim trailing IMU samples that extend
    past the last video frame; fps is needed for downstream alignment math
    and varies by recording mode (30000/1001 for 30p NTSC, 60000/1001 for
    60p, etc.).
    """
    container = av.open(str(path))
    v = container.streams.video[0]
    dur = int(round(float(v.duration * v.time_base) * 1e6))
    fps = v.average_rate
    container.close()
    return dur, fps


def collect_stream(packets: list, stream_name: str, data_key: str):
    """Return (per_sample_pts_us, samples_xyz_phys) for ACCL or GYRO."""
    strms = []  # (pts_us, dur_us, raw_array, scale, orin)
    for pts_us, dur_us, devc in packets:
        for s in strm_dicts(devc):
            if s.get("STNM") == stream_name and data_key in s:
                strms.append((pts_us, dur_us, np.asarray(s[data_key]),
                              s["SCAL"], s["ORIN"]))
                break
    if not strms:
        return np.empty(0), np.empty((0, 3))

    all_t, all_xyz = [], []
    for i, (pts_us, dur_us, arr, scale, orin) in enumerate(strms):
        n = len(arr)
        # Prefer next packet's PTS as the end of this packet (catches GoPro's
        # tendency to slightly truncate the last packet). Fall back to
        # this packet's own duration_us for the final packet.
        if i + 1 < len(strms):
            end_us = strms[i + 1][0]
        else:
            end_us = pts_us + dur_us
        if end_us <= pts_us:
            end_us = pts_us + 1
        dt_us = (end_us - pts_us) / n
        ts = pts_us + np.arange(n, dtype=np.float64) * dt_us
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
    ap.add_argument("--out-prefix", "-o", type=Path, default=None,
                    help="output path prefix; writes <prefix>_gyro.csv and "
                         "<prefix>_accel.csv  "
                         "(default: imu_pts/<first-input-stem>)")
    args = ap.parse_args()

    if args.out_prefix is None:
        args.out_prefix = Path("imu_pts") / args.inputs[0].stem
    gyro_out = Path(str(args.out_prefix) + "_gyro.csv")
    accel_out = Path(str(args.out_prefix) + "_accel.csv")

    all_packets = []
    chap_offset_us = 0
    fps0 = None
    for p in args.inputs:
        print(f"reading gpmd packets from {p}", file=sys.stderr)
        pkts = collect_chapter(p, chap_offset_us)
        print(f"  {len(pkts)} packets,  first pts={pkts[0][0]/1e6:.3f}s  "
              f"last pts+dur={(pkts[-1][0] + pkts[-1][1])/1e6:.3f}s",
              file=sys.stderr)
        all_packets.extend(pkts)
        dur_us, fps = chapter_video_meta(p)
        if fps0 is None:
            fps0 = fps
        elif fps != fps0:
            print(f"  warning: chapter fps {fps} != {fps0}", file=sys.stderr)
        chap_offset_us += dur_us
        print(f"  cumulative MP4 time end = {chap_offset_us/1e6:.3f}s "
              f"(fps={float(fps):.4f} = {fps.numerator}/{fps.denominator})",
              file=sys.stderr)

    video_total_us = chap_offset_us
    print(f"\ntotal: {len(all_packets)} gpmd packets across "
          f"{len(args.inputs)} chapter(s); video span = "
          f"{video_total_us/1e6:.3f}s", file=sys.stderr)

    t_a, accl = collect_stream(all_packets, "Accelerometer", "ACCL")
    t_g, gyro = collect_stream(all_packets, "Gyroscope",     "GYRO")

    if len(t_a) == 0 or len(t_g) == 0:
        sys.exit("no IMU samples extracted")

    # Trim trailing IMU samples that extend past the last video frame.
    # The final gpmd packet is ~1 s wide and may overflow the video end
    # when the operator stops recording mid-packet. Keep only samples
    # whose PTS is within the video span.
    keep_g = t_g <= video_total_us
    keep_a = t_a <= video_total_us
    dropped_g = len(t_g) - int(keep_g.sum())
    dropped_a = len(t_a) - int(keep_a.sum())
    t_g, gyro = t_g[keep_g], gyro[keep_g]
    t_a, accl = t_a[keep_a], accl[keep_a]
    if dropped_g or dropped_a:
        print(f"trimmed trailing samples past video end: "
              f"{dropped_a} accel, {dropped_g} gyro "
              f"(tail width = {(t_g[-1] - video_total_us)/1e3:.1f}ms if any kept)",
              file=sys.stderr)

    a_rate = len(t_a) / ((t_a[-1] - t_a[0]) / 1e6)
    g_rate = len(t_g) / ((t_g[-1] - t_g[0]) / 1e6)
    print(f"accel: {len(t_a)} samples, {a_rate:.1f} Hz, "
          f"MP4 PTS {t_a[0]/1e6:.3f}–{t_a[-1]/1e6:.3f}s", file=sys.stderr)
    print(f"gyro:  {len(t_g)} samples, {g_rate:.1f} Hz, "
          f"MP4 PTS {t_g[0]/1e6:.3f}–{t_g[-1]/1e6:.3f}s", file=sys.stderr)

    gyro_out.parent.mkdir(parents=True, exist_ok=True)
    accel_out.parent.mkdir(parents=True, exist_ok=True)

    # Each file gets a header comment with the source fps and video span so
    # downstream tools can recover them without re-probing the MP4.
    header = (f"# fps={fps0.numerator}/{fps0.denominator}  "
              f"video_span_us={video_total_us}\n")

    with open(gyro_out, "w", newline="") as fh:
        fh.write(header)
        w = csv.writer(fh)
        w.writerow(["mp4_pts_us", "gx", "gy", "gz"])
        for i in range(len(t_g)):
            w.writerow([f"{t_g[i]:.1f}",
                        f"{gyro[i, 0]:.6f}", f"{gyro[i, 1]:.6f}", f"{gyro[i, 2]:.6f}"])

    with open(accel_out, "w", newline="") as fh:
        fh.write(header)
        w = csv.writer(fh)
        w.writerow(["mp4_pts_us", "ax", "ay", "az"])
        for i in range(len(t_a)):
            w.writerow([f"{t_a[i]:.1f}",
                        f"{accl[i, 0]:.6f}", f"{accl[i, 1]:.6f}", f"{accl[i, 2]:.6f}"])

    print(f"\nwrote {gyro_out}  ({len(t_g)} rows)", file=sys.stderr)
    print(f"wrote {accel_out}  ({len(t_a)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
