#!/usr/bin/env python3
"""VSP/1 sender: FOX 5 cameras -> capture/decode -> policy + JPEG -> framed TCP to receiver.py.

    python sender.py --mode live   --policy adaptive --quality 60 --duration 120
    python sender.py --mode replay --replay-dir recordings --policy fixed --quality 30

Run receiver.py first (it listens; the sender connects and reconnects with backoff).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import socket
import sys
import threading
import time
from pathlib import Path

from vsp import protocol
from vsp.capture import CameraSource
from vsp.envinfo import resource_usage
from vsp.config import load_config, camera_replay_path
from vsp.imaging import AdaptivePolicy, FixedPolicy, jpeg_encode, letterbox, sender_motion_score

ROOT = Path(__file__).resolve().parent


class TxSlot:
    """Per-camera outgoing mailbox of capacity 1. If the link is slower than the camera, the older
    encoded frame is obsolete: it is discarded (and counted) instead of building a backlog."""

    def __init__(self):
        self.item = None
        self.obsolete = 0


class Sender:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.t0 = time.monotonic()
        self.tile = tuple(cfg["tile"])
        self.lock = threading.Condition()
        self.slots: dict[str, TxSlot] = {}
        self.seq: dict[str, int] = {}
        self.sources: dict[str, CameraSource] = {}
        self.policies = {}
        self.stop = threading.Event()
        self.tx_bytes = 0
        self.tx_payload = 0
        self.tx_msgs = 0
        self.link_state = "down"
        self.link_reconnects = 0
        self._link_pause_until = 0.0
        self.events: list[dict] = []
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.msg_log = open(self.log_dir / "sender_messages.csv", "w", newline="")
        self.msg_csv = csv.writer(self.msg_log)
        self.msg_csv.writerow(["t_s", "camera_id", "type", "sequence", "frame_index", "quality", "reason",
                               "payload_bytes", "overhead_bytes", "wire_bytes", "encode_ms", "motion_score",
                               "policy_mode"])
        self.log_lock = threading.Lock()

    # ------------------------------------------------------------- utilities
    def now(self) -> float:
        return time.monotonic() - self.t0

    def log(self, msg: str) -> None:
        print(f"[sender {self.now():7.2f}s] {msg}", flush=True)

    def event(self, camera_id: str, text: str) -> None:
        self.events.append({"t_s": round(self.now(), 3), "camera_id": camera_id, "event": text})
        self.log(f"EVENT {camera_id}: {text}")
        self.enqueue(camera_id, "status", {"event": text})

    def enqueue(self, cam_id: str, kind: str, meta: dict, payload: bytes = b"") -> None:
        with self.lock:
            slot = self.slots[cam_id]
            if slot.item is not None and slot.item[0] == "frame" and kind == "frame":
                slot.obsolete += 1
            if slot.item is not None and slot.item[0] == "status" and kind != "status":
                return                                   # never let a frame overwrite an event
            slot.item = (kind, meta, payload)
            self.lock.notify()

    # ------------------------------------------------------------- camera workers
    def make_policy(self, cam_id: str):
        a = self.args
        if a.policy == "fixed":
            return FixedPolicy(a.fps, a.quality)
        p = self.cfg["adaptive"]
        return AdaptivePolicy(low_fps=p["low_fps"], high_fps=p["high_fps"], quality=a.quality,
                              on_thr=p["on_thr"], off_thr=p["off_thr"], hold_s=p["hold_s"],
                              refresh_s=p["refresh_s"], refresh_quality=p["refresh_quality"], camera_id=cam_id)

    def worker(self, cam: dict) -> None:
        cid = cam["id"]
        src = self.sources[cid]
        pol = self.policies[cid]
        prev = None
        last_hb = 0.0
        last_state = None
        n_changes = 0
        while not self.stop.is_set():
            fr = src.slot.get(timeout=0.5)
            t = self.now()
            if src.state in ("live", "offline") and src.state != last_state:
                if last_state is not None:              # report only real outages and recoveries
                    self.event(cid, "camera feed lost" + (f" ({src.last_error})" if src.last_error else "")
                               if src.state == "offline" else "camera feed recovered")
                last_state = src.state
            if fr is None:
                if t - last_hb >= self.cfg["heartbeat_s"]:
                    last_hb = t
                    age = (time.monotonic_ns() - src.last_frame_ns) / 1e9 if src.last_frame_ns else -1
                    self.enqueue(cid, "heartbeat", {"state": src.state, "last_error": src.last_error,
                                                    "frame_age_s": round(age, 2), "reconnects": src.reconnects})
                continue
            prev, score = sender_motion_score(prev, fr.image)
            d = pol.decide(t, score)
            if len(pol.changes) > n_changes:
                for ch in pol.changes[n_changes:]:
                    self.log(f"POLICY {cid}: {ch['from']} -> {ch['to']} (score {ch['score']:.4f})")
                n_changes = len(pol.changes)
            if not d.send:
                continue
            te = time.perf_counter()
            tile = letterbox(fr.image, self.tile)
            payload = jpeg_encode(tile, d.quality)
            enc_ms = (time.perf_counter() - te) * 1000
            last_hb = t
            self.enqueue(cid, "frame", {"frame_index": fr.index, "capture_ts": fr.t_ns, "quality": d.quality,
                                        "reason": d.reason, "motion_score": round(score, 5),
                                        "policy_mode": pol.mode, "encode_ms": round(enc_ms, 3),
                                        "width": tile.shape[1], "height": tile.shape[0]}, payload)

    def unlisted_worker(self, cam: dict) -> None:
        """A listed-but-inaccessible camera keeps its tile: periodic heartbeat saying why."""
        while not self.stop.wait(self.cfg["heartbeat_s"]):
            self.enqueue(cam["id"], "heartbeat", {"state": "offline", "last_error": cam.get("offline_reason", "")})

    # ------------------------------------------------------------- transmitter
    def connect(self) -> socket.socket | None:
        delay = 0.5
        while not self.stop.is_set():
            pause = self._link_pause_until - time.monotonic()
            if pause > 0:
                self.stop.wait(pause)
                continue
            try:
                s = socket.create_connection((self.args.host, self.args.port), timeout=5)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(self.cfg["send_timeout_s"])
                hello = {"cameras": [{"id": c["id"], "name": c["name"]} for c in self.cfg["cameras"]],
                         "source_mode": self.args.mode, "policy": self.args.policy, "quality": self.args.quality,
                         "fps": self.args.fps, "tile": list(self.tile), "run": self.args.run_name}
                s.sendall(protocol.pack(protocol.make_header("hello", "*", 0, **hello)))
                self.link_state = "up"
                self.connections = getattr(self, "connections", 0) + 1
                if self.connections > 1:
                    self.events.append({"t_s": round(self.now(), 3), "camera_id": "*",
                                        "event": "TCP link re-established"})
                self.log(f"connected to {self.args.host}:{self.args.port}")
                return s
            except OSError as exc:
                self.link_state = "down"
                d = min(10.0, delay) * (0.8 + 0.4 * random.random())
                self.log(f"connect failed ({exc}); retry in {d:.1f}s")
                self.stop.wait(d)
                delay *= 2
        return None

    def transmitter(self) -> None:
        sock = None
        order = list(self.slots)
        rr = 0
        while not self.stop.is_set():
            if sock is None:
                sock = self.connect()
                if sock is None:
                    break
                with self.lock:                      # frames queued while down are obsolete now
                    for s in self.slots.values():
                        if s.item is not None and s.item[0] == "frame":
                            s.item = None
                            s.obsolete += 1
            with self.lock:
                item = None
                for k in range(len(order)):
                    cid = order[(rr + k) % len(order)]
                    if self.slots[cid].item is not None:
                        item = (cid,) + self.slots[cid].item
                        self.slots[cid].item = None
                        rr = (rr + k + 1) % len(order)
                        break
                if item is None:
                    self.lock.wait(0.2)
                    continue
            cid, kind, meta, payload = item
            self.seq[cid] = self.seq.get(cid, 0) + 1
            meta = dict(meta)
            w, h = meta.pop("width", 0), meta.pop("height", 0)
            hdr = protocol.make_header(kind, cid, self.seq[cid], width=w, height=h,
                                       codec="jpeg" if kind == "frame" else "none",
                                       payload_bytes=len(payload), **meta)
            wire = protocol.pack(hdr, payload)
            try:
                if time.monotonic() < self._link_pause_until:
                    raise ConnectionAbortedError("injected link fault")
                sock.sendall(wire)
            except OSError as exc:
                self.log(f"link lost: {exc}")
                self.link_state = "down"
                self.link_reconnects += 1
                try:
                    sock.close()
                except OSError:
                    pass
                sock = None
                continue
            self.tx_bytes += len(wire)
            self.tx_payload += len(payload)
            self.tx_msgs += 1
            with self.log_lock:
                self.msg_csv.writerow([f"{self.now():.4f}", cid, kind, self.seq[cid], meta.get("frame_index", ""),
                                       meta.get("quality", ""), meta.get("reason", ""), len(payload),
                                       len(wire) - len(payload), len(wire), meta.get("encode_ms", ""),
                                       meta.get("motion_score", ""), meta.get("policy_mode", "")])
        if sock is not None:
            try:
                sock.sendall(protocol.pack(protocol.make_header("bye", "*", 0)))
                sock.close()
            except OSError:
                pass

    # ------------------------------------------------------------- faults (controlled demo)
    def schedule_faults(self) -> None:
        for spec in self.args.fault_camera or []:
            cid, start, dur = spec.split(":")
            threading.Timer(float(start), self._cam_fault, args=(cid, float(dur))).start()
        for spec in self.args.fault_link or []:
            start, dur = spec.split(":")
            threading.Timer(float(start), self._link_fault, args=(float(dur),)).start()

    def _cam_fault(self, cid: str, dur: float) -> None:
        if cid in self.sources and not self.stop.is_set():
            self.event(cid, f"FAULT: camera feed cut for {dur:.0f}s (controlled test)")
            self.sources[cid].inject_outage(dur)

    def _link_fault(self, dur: float) -> None:
        if not self.stop.is_set():
            self.events.append({"t_s": round(self.now(), 3), "camera_id": "*", "event": f"FAULT: TCP link cut {dur:.0f}s"})
            self.log(f"FAULT: closing TCP link for {dur:.0f}s (controlled test)")
            self._link_pause_until = time.monotonic() + dur

    # ------------------------------------------------------------- main
    def run(self) -> dict:
        a, cfg = self.args, self.cfg
        cams = [c for c in cfg["cameras"] if not a.cameras or c["id"] in a.cameras]
        cfg["cameras"] = cams
        for c in cams:
            self.slots[c["id"]] = TxSlot()
        threads = []
        for c in cams:
            if c.get("uid") and c.get("listed", True):
                rp = camera_replay_path(c, a.replay_dir) if a.mode == "replay" else None
                if a.mode == "replay" and not (rp and os.path.exists(rp)):
                    c["offline_reason"] = f"no replay file for {c['id']}"
                    threads.append(threading.Thread(target=self.unlisted_worker, args=(c,), daemon=True))
                    continue
                src = CameraSource(c, a.mode, canvas=tuple(cfg["ingest_canvas"]), fps=cfg["ingest_fps"],
                                   replay_path=rp, frame_timeout=cfg["frame_timeout_s"],
                                   loop_replay=not a.no_loop, log=self.log)
                self.sources[c["id"]] = src
                self.policies[c["id"]] = self.make_policy(c["id"])
                threads.append(threading.Thread(target=self.worker, args=(c,), daemon=True))
            else:
                threads.append(threading.Thread(target=self.unlisted_worker, args=(c,), daemon=True))
        tx = threading.Thread(target=self.transmitter, daemon=True)
        tx.start()
        for s in self.sources.values():
            s.start()
        for t in threads:
            t.start()
        self.schedule_faults()
        self.log(f"{len(self.sources)} capture workers, policy={a.policy} q={a.quality} fps={a.fps} mode={a.mode}")
        t_start = time.monotonic()
        try:
            while time.monotonic() - t_start < a.duration:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        elapsed = time.monotonic() - t_start
        self.stop.set()
        for s in self.sources.values():
            s.stop()
        for s in self.sources.values():
            s.join(timeout=8)
        tx.join(timeout=5)
        self.msg_log.close()
        return self.summary(elapsed)

    def summary(self, elapsed: float) -> dict:
        per = {}
        for cid, src in self.sources.items():
            st = src.stats
            per[cid] = {"state_at_end": src.state, "frames_decoded": src.frames_decoded,
                        "decoder_slot_dropped": src.slot.dropped, "tx_obsolete_discarded": self.slots[cid].obsolete,
                        "reconnects": src.reconnects, "last_error": src.last_error,
                        "fox_ingest_body_bytes": st.body_bytes, "fox_segment_bytes": st.segment_bytes,
                        "fox_segments": st.segments, "fox_resolves": st.resolves, "rendition": st.rendition,
                        "fox_ingest_mbps": 8 * st.body_bytes / max(elapsed, 1e-9) / 1e6,
                        "policy_changes": self.policies[cid].changes}
        out = {"run": self.args.run_name, "mode": self.args.mode, "policy": self.args.policy,
               "quality": self.args.quality, "fps": self.args.fps, "tile": list(self.tile),
               "elapsed_s": elapsed, "tx_bytes": self.tx_bytes, "tx_payload_bytes": self.tx_payload,
               "tx_messages": self.tx_msgs, "tx_mbps": 8 * self.tx_bytes / max(elapsed, 1e-9) / 1e6,
               "fox_ingest_mbps_total": sum(p["fox_ingest_mbps"] for p in per.values()),
               "link_reconnects": self.link_reconnects, "events": self.events, "cameras": per}
        out["resources"] = resource_usage(elapsed)
        (self.log_dir / "sender_summary.json").write_text(json.dumps(out, indent=2))
        with open(self.log_dir / "policy_changes.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "camera_id", "from", "to", "score", "wall"])
            for p in self.policies.values():
                for ch in p.changes:
                    w.writerow([ch["t_s"], ch["camera_id"], ch["from"], ch["to"], ch["score"], ch["wall"]])
        self.log(f"done: {self.tx_bytes} bytes in {elapsed:.1f}s = {out['tx_mbps']:.3f} Mbps downstream; "
                 f"FOX ingest {out['fox_ingest_mbps_total']:.3f} Mbps")
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.json"))
    ap.add_argument("--mode", choices=["live", "replay", "test"], default="live")
    ap.add_argument("--replay-dir", default=str(ROOT / "recordings"))
    ap.add_argument("--no-loop", action="store_true", help="replay once instead of looping")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9727)
    ap.add_argument("--policy", choices=["fixed", "adaptive"], default="adaptive")
    ap.add_argument("--quality", type=int, default=60)
    ap.add_argument("--fps", type=float, default=10.0, help="fixed-policy frame rate")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--cameras", nargs="*", help="subset of camera ids")
    ap.add_argument("--fault-camera", action="append", help="CAMID:START_S:DURATION_S")
    ap.add_argument("--fault-link", action="append", help="START_S:DURATION_S")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args(argv)
    a.log_dir = a.log_dir or str(ROOT / "runs" / a.run_name)
    cfg = load_config(a.config)
    Sender(a, cfg).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
