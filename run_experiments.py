#!/usr/bin/env python3
"""Streaming (TCP) runs of every configuration on the SAME recorded window (replay, real time).

Each run starts receiver.py and sender.py as two separate processes on localhost, replays the
matched recording once (no loop) and keeps both summaries. This measures what really crossed the
socket (payload + protocol overhead), achieved fps per camera, drops/discards, latency, CPU, memory.

    python run_experiments.py --seconds 60      # -> runs/exp_<cfg>/..., results/streaming_runs.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from evaluate import CONFIGS
from vsp.envinfo import describe

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def one_run(name, policy, fps, q, seconds, port, mosaic: bool):
    run = f"exp_{name}"
    log = ROOT / "runs" / run
    log.mkdir(parents=True, exist_ok=True)
    rx = subprocess.Popen([PY, "receiver.py", "--port", str(port), "--duration", str(seconds + 6),
                           "--run-name", run, "--out", str(log / "mosaic.mp4") if mosaic else ""],
                          cwd=ROOT, stdout=open(log / "receiver.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(1.0)
    args = [PY, "sender.py", "--mode", "replay", "--no-loop", "--port", str(port), "--duration", str(seconds),
            "--policy", policy, "--quality", str(q), "--run-name", run]
    if fps:
        args += ["--fps", str(fps)]
    subprocess.run(args, cwd=ROOT, stdout=open(log / "sender.log", "w"), stderr=subprocess.STDOUT)
    rx.wait()
    s = json.loads((log / "sender_summary.json").read_text())
    r = json.loads((log / "receiver_summary.json").read_text())
    live = {k: v for k, v in r["cameras"].items() if v["frames"] > 0}
    fps_list = [v["frames"] / s["elapsed_s"] for v in live.values()]
    return {
        "config": name, "seconds": round(s["elapsed_s"], 2), "cameras_with_frames": len(live),
        "sender_tx_bytes": s["tx_bytes"], "sender_payload_bytes": s["tx_payload_bytes"],
        "sender_to_receiver_mbps": round(s["tx_mbps"], 4), "receiver_rx_bytes": r["rx_bytes"],
        "fox_to_sender_bytes_replayed": sum(c["fox_segment_bytes"] for c in s["cameras"].values()),
        "achieved_fps_mean": round(statistics.mean(fps_list), 2) if fps_list else 0,
        "achieved_fps_min": round(min(fps_list), 2) if fps_list else 0,
        "decoder_slot_dropped": sum(c["decoder_slot_dropped"] for c in s["cameras"].values()),
        "frames_decoded": sum(c["frames_decoded"] for c in s["cameras"].values()),
        "tx_obsolete_discarded": sum(c["tx_obsolete_discarded"] for c in s["cameras"].values()),
        "sequence_gaps": sum(v["sequence_gaps"] for v in r["cameras"].values()),
        "transport_ms_p50": r["transport_ms_median"], "transport_ms_p95": r["transport_ms_p95"],
        "decode_ms_p50": r["decode_ms_median"],
        "decode_to_display_ms_p50": r["sender_decode_to_display_ms_median"],
        "decode_to_display_ms_p95": r["sender_decode_to_display_ms_p95"],
        "sender_cpu_pct_one_core": s["resources"]["cpu_pct_of_one_core"],
        "receiver_cpu_pct_one_core": r["resources"]["cpu_pct_of_one_core"],
        "sender_peak_rss_mb": s["resources"]["peak_rss_mb_python"],
        "receiver_peak_rss_mb": r["resources"]["peak_rss_mb_python"],
        "policy_changes": sum(len(c["policy_changes"]) for c in s["cameras"].values()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--port", type=int, default=9737)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    rows = []
    for name, policy, fps, q in CONFIGS:
        if a.only and name not in a.only:
            continue
        print(f"== {name}", flush=True)
        rows.append(one_run(name, policy, fps, q, a.seconds, a.port, mosaic=(name == "A60")))
        print(json.dumps(rows[-1]), flush=True)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "streaming_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "environment.json").write_text(json.dumps(describe(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
