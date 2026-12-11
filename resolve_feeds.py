#!/usr/bin/env python3
"""Step 2 of the assignment: inventory and validate every FOX 5 Netcams camera.

For each camera in the config (plus any new player id found on the live Netcams page):
  1. load the public player page (exactly what the embedded iframe loads) and read its stream URL;
  2. read the master playlist, list the renditions and choose one (vsp.hls.choose_rendition);
  3. read the media playlist twice, TARGETDURATION apart, to check that it advances (= live);
  4. run `ffprobe` on the resolved stream (codec, dimensions, frame rate, reported bitrate) and
     decode a 4-second local playback check (frames actually decode; thumbnail saved);
  5. write results/inventory.csv + results/inventory.json (tokens stripped).

    python resolve_feeds.py            # all cameras
    python resolve_feeds.py --print-url marietta101   # print a CURRENT signed URL for manual ffprobe/ffplay
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from vsp.config import load_config
from vsp.hls import (PLAYER_URL, REFERER, UA, AccessError, choose_rendition, http_get, parse_master,
                     parse_media, resolve_player)

ROOT = Path(__file__).resolve().parent
NETCAMS = "https://www.fox5atlanta.com/netcams"


def strip_token(url: str) -> str:
    return urllib.parse.urlunsplit(urllib.parse.urlsplit(url)._replace(query=""))


def page_listing(timeout=15):
    """Camera headings and player ids on the official page, in page order (None if unreachable)."""
    try:
        html = http_get(NETCAMS, timeout).decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    uids = re.findall(r"frame\.php\?uid=([0-9a-f]{32})", html)
    seen, ordered = set(), []
    for u in uids:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered, "ok"


def ffprobe(url: str) -> dict:
    ff = shutil.which("ffprobe") or "ffprobe"
    cmd = [ff, "-v", "error", "-user_agent", UA, "-headers", f"Referer: {REFERER}\r\n",
           "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,profile,width,height,avg_frame_rate,r_frame_rate,bit_rate:format=bit_rate,format_name",
           "-of", "json", url]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
        return json.loads(p.stdout or "{}") | ({"stderr": p.stderr.strip()[-300:]} if p.returncode else {})
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def playback_check(url: str, thumb: Path, seconds: float = 4.0) -> dict:
    """Decode a few seconds locally (no file kept except one thumbnail) and count frames."""
    ff = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-user_agent", UA, "-headers", f"Referer: {REFERER}\r\n",
           "-i", url, "-t", str(seconds), "-map", "0:v:0", "-an", "-f", "null", "-"]
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd + ["-progress", "pipe:1"], capture_output=True, text=True, timeout=60)
        frames = [int(m) for m in re.findall(r"frame=(\d+)", p.stdout)]
        thumb.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-user_agent", UA, "-headers",
                        f"Referer: {REFERER}\r\n", "-i", url, "-frames:v", "1", "-vf", "scale=320:-2", str(thumb)],
                       capture_output=True, timeout=60)
        return {"decoded_frames": frames[-1] if frames else 0, "seconds_requested": seconds,
                "wall_s": round(time.monotonic() - t0, 2), "ok": bool(frames and frames[-1] > 0),
                "thumbnail": str(thumb.relative_to(ROOT)) if thumb.exists() else ""}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def check_camera(cam: dict, listed_uids, thumbs: Path) -> dict:
    row = {"camera_id": cam["id"], "camera_name": cam["name"], "source_page": NETCAMS,
           "player_url": PLAYER_URL.format(uid=cam["uid"]) if cam.get("uid") else "",
           "access_time_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "listed_on_page": "unknown" if listed_uids is None else (cam.get("uid") in listed_uids)}
    if not cam.get("uid"):
        row.update(status="inaccessible", reason=cam.get("offline_reason", "no player id"))
        return row
    try:
        master_url = resolve_player(cam["uid"])
    except Exception as exc:  # noqa: BLE001
        row.update(status="inaccessible", reason=f"player page: {exc}")
        return row
    row["stream_url_no_token"] = strip_token(master_url)
    try:
        text = http_get(master_url).decode("utf-8", "replace")
        rends = parse_master(text, master_url)
        row["playlist_type"] = "master" if rends else "media"
        row["renditions"] = [{"bandwidth": r.bandwidth, "resolution": f"{r.width}x{r.height}",
                              "frame_rate": r.frame_rate, "codecs": r.codecs} for r in rends]
        media_url = choose_rendition(rends).url if rends else master_url
        if rends:
            ch = choose_rendition(rends)
            row["chosen_rendition"] = f"{ch.width}x{ch.height}@{ch.frame_rate:g} {ch.bandwidth} bps (declared)"
        target, seq0, segs, _ = parse_media(http_get(media_url).decode("utf-8", "replace"), media_url)
        row["segment_target_s"] = target
        time.sleep(min(target, 9) + 0.5)
        _, seq1, segs1, _ = parse_media(http_get(media_url).decode("utf-8", "replace"), media_url)
        row["media_sequence_advanced"] = seq1 > seq0 or (segs1 and segs and segs1[-1][0] > segs[-1][0])
        if segs1:
            seg = http_get(segs1[-1][2])
            row["last_segment_bytes"] = len(seg)
            row["last_segment_duration_s"] = segs1[-1][1]
            row["measured_segment_kbps"] = round(8 * len(seg) / segs1[-1][1] / 1e3, 1)
    except AccessError as exc:
        row.update(status="offline", reason=str(exc))
        return row
    except Exception as exc:  # noqa: BLE001
        row.update(status="inaccessible", reason=f"playlist: {exc}")
        return row
    pr = ffprobe(master_url)
    st = (pr.get("streams") or [{}])[0]
    row["ffprobe"] = {k: st.get(k) for k in ("codec_name", "profile", "width", "height", "avg_frame_rate",
                                             "r_frame_rate", "bit_rate")}
    row["ffprobe_note"] = ("bit_rate not reported by ffprobe (missing metadata is not a measured zero)"
                           if not st.get("bit_rate") or st.get("bit_rate") in ("0", "N/A") else "")
    row["playback_check"] = playback_check(master_url, thumbs / f"{cam['id']}.jpg")
    live = row.get("media_sequence_advanced") and row["playback_check"].get("ok")
    row["status"] = "live" if live else "offline"
    row["reason"] = "" if live else "playlist not advancing or no decodable frames"
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--print-url", metavar="CAMERA_ID")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.print_url:
        cam = next(c for c in cfg["cameras"] if c["id"] == a.print_url)
        print(resolve_player(cam["uid"]))       # expires after 30 min; never commit it
        return 0
    listed, page_status = page_listing()
    print(f"Netcams page: {page_status}; {0 if listed is None else len(listed)} player ids found")
    cams = list(cfg["cameras"])
    known = {c.get("uid") for c in cams}
    for u in listed or []:
        if u not in known:
            cams.append({"id": f"new_{u[:6]}", "name": f"NEW camera {u[:6]} (add a name to config)", "uid": u})
    out_dir = ROOT / "results"
    rows = []
    for c in cams:
        r = check_camera(c, listed, out_dir / "thumbs")
        print(f"{r['camera_name']:38s} {r['status']:12s} {r.get('ffprobe', {})} {r.get('reason', '')}")
        rows.append(r)
    meta = {"checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "netcams_page_status": page_status, "player_ids_on_page": listed, "cameras": rows}
    out_dir.mkdir(exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps(meta, indent=2, default=str))
    with open(out_dir / "inventory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera_name", "camera_id", "source_page", "access_time_utc", "status", "reason", "codec",
                    "width", "height", "avg_frame_rate", "ffprobe_bit_rate", "declared_bandwidth_bps",
                    "measured_segment_kbps", "stream_url_no_token"])
        for r in rows:
            fp = r.get("ffprobe", {})
            w.writerow([r["camera_name"], r["camera_id"], r["source_page"], r["access_time_utc"], r["status"],
                        r.get("reason", ""), fp.get("codec_name", ""), fp.get("width", ""), fp.get("height", ""),
                        fp.get("avg_frame_rate", ""), fp.get("bit_rate") or "not reported",
                        (r.get("renditions") or [{}])[0].get("bandwidth", ""), r.get("measured_segment_kbps", ""),
                        r.get("stream_url_no_token", "")])
    print(f"wrote {out_dir / 'inventory.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
