#!/usr/bin/env python3
"""Post-render check: container/stream sanity plus a real loudness measurement."""

import json
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "out", "cuckoochime-promo.mp4")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def run_err(cmd):
    """ebur128 reports on stderr, so grab both streams for it."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.stdout + p.stderr


def main():
    if not os.path.exists(VIDEO):
        sys.exit(f"missing: {VIDEO}")
    size = os.path.getsize(VIDEO)
    info = json.loads(run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", VIDEO,
    ]))
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])

    print(f"file      {VIDEO}")
    print(f"size      {size/1e6:.2f} MB")
    print(f"duration  {dur:.2f} s   (target 36.00)")
    print(f"video     {v['width']}x{v['height']}  {v['codec_name']} {v['profile']}"
          f"  {v.get('avg_frame_rate')}  {v['pix_fmt']}"
          f"  {int(v.get('bit_rate', 0))/1e6:.1f} Mbps")
    print(f"frames    {v.get('nb_frames', '?')}")
    if a:
        print(f"audio     {a['codec_name']}  {a['sample_rate']} Hz  "
              f"{a['channels']}ch  {int(a.get('bit_rate', 0))/1000:.0f} kbps")
    else:
        print("audio     MISSING")

    print("\nloudness (EBU R128):")
    loud = run_err(["ffmpeg", "-hide_banner", "-nostats", "-i", VIDEO,
                    "-af", "ebur128=peak=true", "-f", "null", "-"])
    keys = ("Integrated loudness", "Loudness range", "True peak",
            "Sample peak", "I:", "LRA:", "Threshold:", "Peak:")
    lines = [l.rstrip() for l in loud.splitlines()]
    try:
        start = max(i for i, l in enumerate(lines) if "Summary" in l)
    except ValueError:
        start = max(0, len(lines) - 30)
    for line in lines[start:]:
        if any(k in line for k in keys):
            print("  ", line.strip())

    warn = []
    if abs(dur - 36.0) > 0.25:
        warn.append(f"duration drifted from 36.0 s ({dur:.2f})")
    if (v["width"], v["height"]) != (1920, 1080):
        warn.append("not 1920x1080")
    if v.get("pix_fmt") != "yuv420p":
        warn.append(f"pix_fmt is {v.get('pix_fmt')}, many players reject non-yuv420p")
    if a is None:
        warn.append("no audio stream")

    # true peak is the one that actually clips on playback; sample peak can
    # read 0.0 and still overshoot once the DAC reconstructs the waveform.
    tp = None
    for line in loud.splitlines():
        s = line.strip()
        if s.startswith("Peak:") and "dBFS" in s:
            tp = float(s.split()[1])
    if tp is not None:
        if tp > -0.5:
            warn.append(f"true peak {tp:+.1f} dBTP will clip; want <= -0.5")
        elif tp < -3.0:
            warn.append(f"true peak {tp:+.1f} dBTP is needlessly quiet")
    print("\n" + ("WARN: " + "; ".join(warn) if warn else "OK: all checks passed"))


if __name__ == "__main__":
    main()