#!/usr/bin/env python3
"""VSP/1 receiver: framed TCP -> parse/validate -> JPEG decode -> motion CV -> labeled tile grid
-> ONE encoded mosaic video (H.264 MP4 via FFmpeg) and an optional live window.

    python receiver.py --out mosaic.mp4 --duration 130 [--show]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from vsp import protocol
from vsp.envinfo import resource_usage
from vsp.config import load_config
from vsp.imaging import MotionDetector, jpeg_decode

ROOT = Path(__file__).resolve().parent
FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_H = 34
HEADER_H = 44
GREEN, YELLOW, RED, GREY, WHITE = (80, 220, 80), (0, 210, 255), (60, 60, 230), (150, 150, 150), (235, 235, 235)


class Tile:
    def __init__(self, cid: str, name: str, size):
        self.cid, self.name = cid, name
        self.img = None
        self.boxes: list = []
        self.seq = 0
        self.frame_seq_gaps = 0
        self.last_frame_mono = 0.0
        self.last_msg_mono = 0.0
        self.cam_state = "connecting"
        self.last_error = ""
        self.quality = None
        self.policy_mode = ""
        self.frames = 0
        self.bytes = 0
        self.recent: list[tuple[float, int]] = []       # (t, wire bytes) for rolling rate
        self.detector = None
        self.pending_display: list[tuple[int, int]] = []  # (capture_ts, frame seq) awaiting first display
        self.size = size


class Receiver:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.tile_w, self.tile_h = cfg["tile"]
        self.tiles = {c["id"]: Tile(c["id"], c["name"], (self.tile_w, self.tile_h)) for c in cfg["cameras"]}
        self.order = [c["id"] for c in cfg["cameras"]]
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.link = "waiting"
        self.source_mode = "?"
        self.policy = "?"
        self.events: list[tuple[float, str]] = []
        self.policy_events: list[tuple[float, str]] = []
        self.policy_change_count = 0
        self.rx_bytes = 0
        self.rx_payload = 0
        self.rx_msgs = 0
        self.connections = 0
        self.t0 = time.monotonic()
        self.log_dir = Path(args.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.rx_log = open(self.log_dir / "receiver_messages.csv", "w", newline="")
        self.rx_csv = csv.writer(self.rx_log)
        self.rx_csv.writerow(["t_s", "camera_id", "type", "sequence", "quality", "policy_mode", "payload_bytes",
                              "wire_bytes", "transport_ms", "decode_ms", "cv_ms", "n_boxes", "gap"])
        self.disp_lat_ms: list[float] = []
        self.transport_ms: list[float] = []
        self.decode_ms: list[float] = []

    def now(self) -> float:
        return time.monotonic() - self.t0

    def log(self, msg: str) -> None:
        print(f"[receiver {self.now():7.2f}s] {msg}", flush=True)

    # ------------------------------------------------------------- network
    def serve(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.args.host, self.args.port))
        srv.listen(1)
        srv.settimeout(0.5)
        self.log(f"listening on {self.args.host}:{self.args.port}")
        while not self.stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            self.connections += 1
            self.link = "up"
            if self.connections > 1:
                self.add_event("link re-established")
            self.log(f"sender connected from {addr}")
            conn.settimeout(self.args.recv_timeout)
            try:
                self.handle(conn)
            except (ConnectionError, socket.timeout, OSError) as exc:
                self.log(f"link lost: {exc}")
                self.add_event(f"link lost ({type(exc).__name__})")
            except protocol.ProtocolError as exc:
                self.log(f"PROTOCOL ERROR, dropping connection: {exc}")
                self.add_event("protocol error")
            finally:
                self.link = "down"
                conn.close()
        srv.close()

    def add_event(self, text: str) -> None:
        with self.lock:
            self.events.append((time.monotonic(), text))

    def handle(self, conn: socket.socket) -> None:
        while not self.stop.is_set():
            hdr, payload, wire = protocol.recv_message(conn)
            t_rx = protocol.now_ns()
            self.rx_bytes += wire
            self.rx_payload += len(payload)
            self.rx_msgs += 1
            kind, cid = hdr["type"], hdr["camera_id"]
            if kind == "hello":
                self.source_mode, self.policy = hdr.get("source_mode", "?"), f"{hdr.get('policy')} q{hdr.get('quality')}"
                continue
            if kind == "bye":
                self.log("sender said bye")
                return
            tile = self.tiles.get(cid)
            if tile is None:
                continue
            gap = 0
            if tile.seq and hdr["sequence"] != tile.seq + 1 and hdr["sequence"] > tile.seq:
                gap = hdr["sequence"] - tile.seq - 1
            if hdr["sequence"] < tile.seq:          # sender restarted
                gap = 0
            tile.seq = hdr["sequence"]
            tile.frame_seq_gaps += gap
            tile.last_msg_mono = time.monotonic()
            tile.bytes += wire
            tile.recent.append((tile.last_msg_mono, wire))
            transport = (t_rx - hdr["send_timestamp"]) / 1e6
            dec_ms = cv_ms = ""
            nb = ""
            if kind == "frame":
                td = time.perf_counter()
                img = jpeg_decode(payload)
                dec = (time.perf_counter() - td) * 1000
                if img.shape[1] != hdr["width"] or img.shape[0] != hdr["height"]:
                    raise protocol.ProtocolError("decoded size does not match header")
                tc = time.perf_counter()
                if tile.detector is None:
                    tile.detector = MotionDetector(**self.cfg["motion"])
                boxes, _ = tile.detector.update(img, t_rx / 1e9)
                cvm = (time.perf_counter() - tc) * 1000
                with self.lock:
                    tile.img, tile.boxes = img, boxes
                    tile.frames += 1
                    tile.last_frame_mono = tile.last_msg_mono
                    tile.cam_state = "live"
                    new_mode = hdr.get("policy_mode", "")
                    if tile.policy_mode in ("ACTIVE", "QUIET") and new_mode in ("ACTIVE", "QUIET") \
                            and new_mode != tile.policy_mode:
                        self.policy_events.append((time.monotonic(), f"{tile.name}: {tile.policy_mode} -> {new_mode}"))
                        self.policy_change_count += 1
                    tile.quality, tile.policy_mode = hdr.get("quality"), new_mode
                    tile.pending_display.append((hdr.get("capture_ts", 0), tile.seq))
                self.transport_ms.append(transport)
                self.decode_ms.append(dec)
                dec_ms, cv_ms, nb = f"{dec:.3f}", f"{cvm:.3f}", len(boxes)
            elif kind == "heartbeat":
                tile.cam_state = hdr.get("state", tile.cam_state)
                tile.last_error = hdr.get("last_error", "")
            elif kind == "status":
                self.add_event(f"{tile.name}: {hdr.get('event', '')}")
            self.rx_csv.writerow([f"{self.now():.4f}", cid, kind, hdr["sequence"], hdr.get("quality", ""),
                                  hdr.get("policy_mode", ""), len(payload), wire, f"{transport:.3f}", dec_ms,
                                  cv_ms, nb, gap])

    # ------------------------------------------------------------- mosaic
    def grid(self):
        n = len(self.order)
        cols = min(n, math.ceil(math.sqrt(2 * n)))
        rows = math.ceil(n / cols)
        return cols, rows

    def compose(self) -> np.ndarray:
        cols, rows = self.grid()
        cw, ch = self.tile_w, self.tile_h + LABEL_H
        W, H = cols * cw, HEADER_H + rows * ch
        canvas = np.full((H, W, 3), 18, np.uint8)
        now = time.monotonic()
        total_rate = 0.0
        for i, cid in enumerate(self.order):
            t = self.tiles[cid]
            x, y = (i % cols) * cw, HEADER_H + (i // cols) * ch
            with self.lock:
                img, boxes = t.img, list(t.boxes)
                t.recent = [r for r in t.recent if now - r[0] <= 5.0]
                rate = 8 * sum(b for _, b in t.recent) / 5.0 / 1e3
                fps = sum(1 for _ in t.recent) / 5.0
                pend, t.pending_display = t.pending_display, []
            total_rate += rate
            for cap_ts, _ in pend:
                if cap_ts:
                    self.disp_lat_ms.append((time.monotonic_ns() - cap_ts) / 1e6)
            age = now - t.last_frame_mono if t.last_frame_mono else None
            msg_age = now - t.last_msg_mono if t.last_msg_mono else None
            if msg_age is None or msg_age > self.cfg["offline_after_s"] or \
                    (t.cam_state == "offline" and (self.link == "up" or t.img is None)):
                status, col = "OFFLINE", RED
            elif age is None or age > self.cfg["stale_after_s"]:
                status, col = "STALE", YELLOW
            else:
                status, col = "LIVE", GREEN
            if status != "OFFLINE" and self.source_mode == "replay":
                status = "REPLAY " + status
            elif status != "OFFLINE" and self.source_mode == "test":
                status = "TEST " + status
            cell = canvas[y:y + self.tile_h, x:x + cw]
            if img is not None:
                tile_img = img.copy()
                if status.endswith("OFFLINE") or status.endswith("STALE"):
                    tile_img = (tile_img * 0.45).astype(np.uint8)        # dim the last good frame
                for (bx, by, bw, bh) in boxes:
                    cv2.rectangle(tile_img, (bx, by), (bx + bw, by + bh), (0, 255, 0), 1)
                cell[:] = tile_img
            if img is None or status == "OFFLINE":
                msg = "OFFLINE" if img is None else "OFFLINE (last frame)"
                cv2.putText(cell, msg, (10, self.tile_h // 2), FONT, 0.6, RED, 2, cv2.LINE_AA)
                if t.last_error:
                    import textwrap
                    for k, line in enumerate(textwrap.wrap(t.last_error, 50)[:3]):
                        cv2.putText(cell, line, (10, self.tile_h // 2 + 22 + 14 * k), FONT, 0.33, WHITE, 1,
                                    cv2.LINE_AA)
            cv2.putText(cell, f"motion: {len(boxes) if status.endswith('LIVE') else '-'}", (6, 14), FONT, 0.38,
                        (0, 255, 0), 1, cv2.LINE_AA)
            lab = canvas[y + self.tile_h:y + ch, x:x + cw]
            lab[:] = (35, 35, 35)
            cv2.putText(lab, t.name[:30], (5, 13), FONT, 0.42, WHITE, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(status, FONT, 0.4, 1)
            cv2.putText(lab, status, (cw - tw - 5, 13), FONT, 0.4, col, 1, cv2.LINE_AA)
            age_s = f"upd {age:.1f}s ago" if age is not None else "no frames"
            info = f"seq {t.seq}  {age_s}  {fps:.1f}fps  {rate:.0f}kbps"
            if t.quality:
                info += f"  q{t.quality}"
            cv2.putText(lab, info, (5, 28), FONT, 0.33, GREY, 1, cv2.LINE_AA)
            if t.policy_mode in ("ACTIVE", "QUIET"):
                (iw, _), _ = cv2.getTextSize(info, FONT, 0.33, 1)
                cv2.putText(lab, t.policy_mode, (5 + iw + 6, 28), FONT, 0.33,
                            (0, 165, 255) if t.policy_mode == "ACTIVE" else (200, 160, 90), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x, y), (x + cw - 1, y + ch - 1), (70, 70, 70), 1)
        # header bar: run-wide measurements and the latest event
        clock = time.strftime("%Y-%m-%d %H:%M:%S")
        mb = self.rx_bytes / 1e6
        hdr = (f"FOX 5 Netcams via VSP/1  |  {self.source_mode.upper()}  |  {self.policy}  |  link {self.link}  |  "
               f"downstream {total_rate / 1e3:.3f} Mbps  |  {mb:.2f} MB rx  |  {clock}")
        cv2.putText(canvas, hdr, (6, 18), FONT, 0.43, WHITE, 1, cv2.LINE_AA)
        with self.lock:
            pe = self.policy_events[-1] if self.policy_events else None
        line2 = f"adaptive changes: {self.policy_change_count}"
        if pe:
            line2 += f"   latest: {pe[1]} ({now - pe[0]:.0f}s ago)"
        cv2.putText(canvas, line2, (6, 37), FONT, 0.4, (0, 200, 255), 1, cv2.LINE_AA)
        with self.lock:
            ev = [e for e in self.events if now - e[0] < 8.0]
        if ev:
            text = "EVENT: " + ev[-1][1]
            (tw, _), _ = cv2.getTextSize(text, FONT, 0.5, 1)
            ox = max(0, (W - tw) // 2)
            oy = HEADER_H + ch - LABEL_H // 2
            cv2.rectangle(canvas, (ox - 6, oy - 16), (ox + tw + 6, oy + 6), (0, 0, 140), -1)
            cv2.putText(canvas, text, (ox, oy), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
        return canvas

    def run(self) -> dict:
        net = threading.Thread(target=self.serve, daemon=True)
        net.start()
        writer = None
        cols, rows = self.grid()
        W, H = cols * self.tile_w, HEADER_H + rows * (self.tile_h + LABEL_H)
        if self.args.out:
            ff = shutil.which("ffmpeg") or "ffmpeg"
            writer = subprocess.Popen(
                [ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{W}x{H}", "-r", str(self.cfg["mosaic_fps"]), "-i", "pipe:0", "-an",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.args.crf), "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", self.args.out], stdin=subprocess.PIPE)
        period = 1.0 / self.cfg["mosaic_fps"]
        nxt = time.monotonic()
        frames = 0
        start = time.monotonic()
        try:
            while time.monotonic() - start < self.args.duration:
                img = self.compose()
                if writer:
                    writer.stdin.write(img.tobytes())
                frames += 1
                if self.args.show:
                    cv2.imshow("VSP/1 mosaic", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if self.args.snapshot_every and frames % self.args.snapshot_every == 0:
                    cv2.imwrite(str(self.log_dir / f"mosaic_{frames:05d}.png"), img)
                nxt += period
                time.sleep(max(0.0, nxt - time.monotonic()))
        except KeyboardInterrupt:
            pass
        self.stop.set()
        elapsed = time.monotonic() - start
        if writer:
            writer.stdin.close()
            writer.wait()
        net.join(timeout=2)
        self.rx_log.close()
        return self.summary(elapsed, frames)

    def summary(self, elapsed: float, frames: int) -> dict:
        def pct(v, q):
            return float(np.percentile(v, q)) if v else None
        per = {cid: {"name": t.name, "frames": t.frames, "achieved_fps": t.frames / max(elapsed, 1e-9),
                     "wire_bytes": t.bytes, "sequence_gaps": t.frame_seq_gaps, "final_state": t.cam_state}
               for cid, t in self.tiles.items()}
        out = {"run": self.args.run_name, "elapsed_s": elapsed, "mosaic_frames": frames,
               "mosaic_fps_target": self.cfg["mosaic_fps"], "rx_bytes": self.rx_bytes,
               "rx_payload_bytes": self.rx_payload, "rx_messages": self.rx_msgs,
               "rx_mbps": 8 * self.rx_bytes / max(elapsed, 1e-9) / 1e6, "connections": self.connections,
               "transport_ms_median": pct(self.transport_ms, 50), "transport_ms_p95": pct(self.transport_ms, 95),
               "decode_ms_median": pct(self.decode_ms, 50), "decode_ms_p95": pct(self.decode_ms, 95),
               "sender_decode_to_display_ms_median": pct(self.disp_lat_ms, 50),
               "sender_decode_to_display_ms_p95": pct(self.disp_lat_ms, 95),
               "source_to_display_latency": "unknown (FOX segments carry no capture wall-clock timestamp)",
               "cameras": per, "mosaic_file": self.args.out}
        out["resources"] = resource_usage(elapsed)
        (self.log_dir / "receiver_summary.json").write_text(json.dumps(out, indent=2))
        self.log(f"done: {self.rx_bytes} bytes, {frames} mosaic frames, transport p50 "
                 f"{out['transport_ms_median']} ms")
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9727)
    ap.add_argument("--out", default=str(ROOT / "mosaic.mp4"), help="mosaic MP4 ('' to disable)")
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--duration", type=float, default=70.0)
    ap.add_argument("--recv-timeout", type=float, default=10.0)
    ap.add_argument("--show", action="store_true", help="also show the mosaic in a window")
    ap.add_argument("--snapshot-every", type=int, default=0)
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args(argv)
    a.log_dir = a.log_dir or str(ROOT / "runs" / a.run_name)
    Receiver(a, load_config(a.config)).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
