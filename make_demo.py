#!/usr/bin/env python3
"""Scripted live demonstration -> demo.mp4 (2-3 min) and the short mosaic.mp4 sample.

Timeline of the live run (sender and receiver as two processes on localhost, adaptive policy, q60):
    0 s            all camera tiles start (Fun Spot tile stays OFFLINE: not listed on the page)
    FAULT_CAM_AT   one camera's FOX feed is cut on purpose for FAULT_CAM_FOR s -> STALE -> OFFLINE -> recovery
    FAULT_LINK_AT  the sender->receiver TCP link is cut for FAULT_LINK_FOR s -> all tiles STALE -> reconnect
The mosaic shows per-tile kbps / fps / sequence / ACTIVE-QUIET state and total downstream Mbps.
A title card and an end card with the measured numbers of THIS run are added.

    python make_demo.py --mode live            # needs the FOX/WMVision hosts reachable
    python make_demo.py --mode replay          # fallback: recorded footage, every tile says REPLAY
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PY = sys.executable
FF = shutil.which("ffmpeg") or "ffmpeg"


def card(lines, size, path: Path, seconds: float, fps: int) -> None:
    w, h = size
    img = np.full((h, w, 3), 22, np.uint8)
    y = 70
    for i, (text, scale) in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255) if i == 0 else (210, 210, 210), 2 if i == 0 else 1, cv2.LINE_AA)
        y += int(th + 22)
    png = path.with_suffix(".png")
    cv2.imwrite(str(png), img)
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(png), "-t", str(seconds),
                    "-r", str(fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    str(path)], check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["live", "replay"], default="live")
    ap.add_argument("--seconds", type=float, default=150)
    ap.add_argument("--fault-camera", default="kingqueen")
    ap.add_argument("--fault-cam-at", type=float, default=40)
    ap.add_argument("--fault-cam-for", type=float, default=25)
    ap.add_argument("--fault-link-at", type=float, default=100)
    ap.add_argument("--fault-link-for", type=float, default=8)
    ap.add_argument("--quality", type=int, default=60)
    ap.add_argument("--port", type=int, default=9747)
    ap.add_argument("--sample-start", type=float, default=15)
    ap.add_argument("--sample-len", type=float, default=30)
    a = ap.parse_args(argv)
    run = "demo"
    log = ROOT / "runs" / run
    log.mkdir(parents=True, exist_ok=True)
    full = log / "mosaic_full.mp4"
    rx = subprocess.Popen([PY, "receiver.py", "--port", str(a.port), "--duration", str(a.seconds + 4),
                           "--run-name", run, "--out", str(full), "--snapshot-every", "50"],
                          cwd=ROOT, stdout=open(log / "receiver.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(1.0)
    sender = [PY, "sender.py", "--mode", a.mode, "--port", str(a.port), "--duration", str(a.seconds),
              "--policy", "adaptive", "--quality", str(a.quality), "--run-name", run,
              "--fault-camera", f"{a.fault_camera}:{a.fault_cam_at}:{a.fault_cam_for}",
              "--fault-link", f"{a.fault_link_at}:{a.fault_link_for}"]
    print("running", " ".join(sender[1:]), flush=True)
    subprocess.run(sender, cwd=ROOT, stdout=open(log / "sender.log", "w"), stderr=subprocess.STDOUT)
    rx.wait()
    s = json.loads((log / "sender_summary.json").read_text())
    r = json.loads((log / "receiver_summary.json").read_text())

    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,r_frame_rate",
                                       "-of", "json", str(full)], capture_output=True, text=True).stdout)
    w, h = probe["streams"][0]["width"], probe["streams"][0]["height"]
    fps = 10
    when = time.strftime("%Y-%m-%d %H:%M %Z")
    src = "LIVE FOX 5 Netcams" if a.mode == "live" else "REPLAY of recorded FOX 5 Netcams footage (not live)"
    card([("CCIS 727 Lab 9 - Compact multi-camera vision stream", 0.9),
          (f"Ariful Haque   |   {when}", 0.6),
          (f"Source: {src}", 0.6),
          ("sender.py -> VSP/1 framed TCP (JPEG q60, adaptive 2/10 fps) -> receiver.py -> one H.264 mosaic", 0.5),
          (f"Planned faults: {a.fault_camera} feed cut at {a.fault_cam_at:.0f}s for {a.fault_cam_for:.0f}s;"
           f" TCP link cut at {a.fault_link_at:.0f}s for {a.fault_link_for:.0f}s", 0.5),
          ("Course demonstration only - not for public rebroadcast", 0.45)],
         (w, h), log / "title.mp4", 7, fps)
    fox = s["fox_ingest_mbps_total"]
    cam_changes = sum(len(c["policy_changes"]) for c in s["cameras"].values())
    card([("Measured in this run", 0.9),
          (f"FOX -> sender (HLS bodies): {fox:.2f} Mbps    sender -> receiver (VSP/1 wire): {s['tx_mbps']:.3f} Mbps", 0.55),
          (f"{s['tx_messages']} messages, {s['tx_bytes'] / 1e6:.2f} MB on the wire; mosaic file: "
           f"{full.stat().st_size / 1e6:.2f} MB for {r['elapsed_s']:.0f} s", 0.55),
          (f"adaptive policy changes: {cam_changes}   link reconnects: {s['link_reconnects']}   "
           f"receiver connections: {r['connections']}", 0.55),
          (f"transport latency p50/p95: {r['transport_ms_median']:.2f} / {r['transport_ms_p95']:.2f} ms   "
           f"sender-decode -> display p50: {r['sender_decode_to_display_ms_median']:.0f} ms", 0.55),
          ("Source-to-display latency is unknown: HLS segments carry no capture timestamp.", 0.5)],
         (w, h), log / "end.mp4", 9, fps)
    lst = log / "concat.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in ["title.mp4", "mosaic_full.mp4", "end.mp4"]))
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-r", str(fps),
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ROOT / "demo.mp4")], check=True, cwd=log)
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-ss", str(a.sample_start), "-i", str(full),
                    "-t", str(a.sample_len), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ROOT / "mosaic.mp4")], check=True)
    probes = {}
    for name in ("mosaic.mp4", "demo.mp4"):
        pth = ROOT / name
        pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size",
                                        "-of", "json", str(pth)], capture_output=True, text=True).stdout)
        st, fm = pr["streams"][0], pr["format"]
        num, den = st["avg_frame_rate"].split("/")
        dur, size = float(fm["duration"]), int(fm["size"])
        probes[name] = {"codec": st["codec_name"], "width": st["width"], "height": st["height"],
                        "fps": int(num) / int(den), "duration_s": dur, "bytes": size,
                        "mbps": 8 * size / dur / 1e6, "audio": "none"}
    m = probes["mosaic.mp4"]
    probes["summary"] = (f"mosaic.mp4 is {m['codec']} {m['width']}x{m['height']} at {m['fps']:.0f} fps, "
                         f"{m['duration_s']:.1f} s, {m['bytes'] / 1e6:.2f} MB = {m['mbps']:.3f} Mbps, no audio")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "mosaic_probe.json").write_text(json.dumps(probes, indent=2))
    print(probes["summary"])
    print(f"wrote demo.mp4 and mosaic.mp4 ({w}x{h})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
