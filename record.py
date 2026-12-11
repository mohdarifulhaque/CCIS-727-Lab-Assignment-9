#!/usr/bin/env python3
"""Record one matched window of every live camera (course submission only, never public).

All cameras are recorded by parallel threads that start together, so every file covers the same
wall-clock interval (+/- one 8-second HLS segment). Segments are stored byte-for-byte as received
from the FOX/WMVision server (no re-encode), so the file size is the measured FOX-to-sender traffic.

    python record.py --seconds 72          # -> recordings/<camera_id>.ts + recordings/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from vsp.config import load_config
from vsp.hls import HLSFetcher, IngestStats

ROOT = Path(__file__).resolve().parent


def record(cam: dict, seconds: float, out: Path, result: dict) -> None:
    stats = IngestStats()
    stop = threading.Event()
    got = {"dur": 0.0, "n": 0}
    t0 = time.time()
    with open(out, "wb") as f:
        def sink(data: bytes) -> None:
            f.write(data)
            got["n"] += 1
            got["dur"] += 8.0
            if got["dur"] >= seconds:
                stop.set()
        try:
            HLSFetcher(cam["uid"], stats, stop, start_segments=1).run(sink)
            err = ""
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
    result[cam["id"]] = {"name": cam["name"], "file": out.name, "segments": stats.segments,
                         "segment_bytes": stats.segment_bytes, "all_http_body_bytes": stats.body_bytes,
                         "start_unix": t0, "end_unix": time.time(), "rendition": stats.rendition, "error": err}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=72.0)
    ap.add_argument("--out-dir", default=str(ROOT / "recordings"))
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    threads = [threading.Thread(target=record, args=(c, a.seconds, out / f"{c['id']}.ts", result))
               for c in cfg["cameras"] if c.get("uid") and c.get("listed", True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    manifest = {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "note": "FOX 5 footage for course demonstration only. Do not publish or rebroadcast.",
                "cameras": result}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for cid, r in result.items():
        print(f"{cid:12s} {r['segments']} segments {r['segment_bytes'] / 1e6:.2f} MB {r['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
