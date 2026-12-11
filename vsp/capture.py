"""One capture worker per camera: FOX HLS (or a labeled replay file) -> FFmpeg decode -> latest-frame slot.

Design rules from the assignment:
  * one worker per camera, so one stalled feed never freezes the other tiles;
  * a bounded latest-frame slot (capacity 1): an old frame is overwritten, never queued up;
  * timeouts + exponential reconnect backoff (with jitter) and a fresh player-page resolve.

FFmpeg decodes H.264 and resizes with aspect-preserving padding to the ingest canvas, then writes
raw BGR24 to a pipe. A raw pipe carries decoded pixels; it is NOT a compressed network stream.
"""

from __future__ import annotations

import random
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

from .hls import HLSFetcher, IngestStats

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


@dataclass
class Frame:
    index: int            # decoded-frame counter for this camera (restarts never reuse a number)
    t_ns: int             # monotonic time the frame left the decoder at the sender
    image: np.ndarray     # BGR uint8, ingest canvas size


class LatestSlot:
    """Capacity-1 mailbox. put() overwrites; the overwritten frame is counted as dropped."""

    def __init__(self):
        self._cv = threading.Condition()
        self._item = None
        self.dropped = 0

    def put(self, item) -> None:
        with self._cv:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cv.notify()

    def get(self, timeout: float):
        with self._cv:
            if self._item is None:
                self._cv.wait(timeout)
            item, self._item = self._item, None
            return item


class CameraSource(threading.Thread):
    def __init__(self, cam: dict, mode: str, canvas=(640, 360), fps: float = 10.0,
                 replay_path: str | None = None, frame_timeout: float = 25.0,
                 backoff=(1.0, 30.0), loop_replay: bool = True, log=print):
        super().__init__(daemon=True, name=f"cap-{cam['id']}")
        self.cam, self.mode, self.canvas, self.fps = cam, mode, canvas, fps
        self.replay_path, self.frame_timeout = replay_path, frame_timeout
        self.backoff_min, self.backoff_max = backoff
        self.loop_replay, self.log = loop_replay, log
        self.slot = LatestSlot()
        self.stats = IngestStats()
        self.state = "connecting"          # connecting | live | offline
        self.last_error = ""
        self.reconnects = 0
        self.frames_decoded = 0
        self.last_frame_ns = 0
        self._outage_until = 0.0
        self._halt = threading.Event()
        self._attempt_stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._index = 0

    # ---------------------------------------------------------------- control
    def stop(self) -> None:
        self._halt.set()
        self._kill()

    def inject_outage(self, seconds: float) -> None:
        """Controlled failure for the demo: drop the feed and refuse to reconnect for `seconds`."""
        self._outage_until = time.monotonic() + seconds
        self.log(f"[{self.cam['id']}] FAULT INJECTED: feed cut for {seconds:.0f}s")
        self._kill()

    def _kill(self) -> None:
        self._attempt_stop.set()
        p = self._proc
        if p and p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass

    # ---------------------------------------------------------------- pipeline
    def _cmd(self) -> list[str]:
        w, h = self.canvas
        vf = (f"fps={self.fps},scale={w}:{h}:force_original_aspect_ratio=decrease,"
              f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"] if self.mode != "live" else \
              [FFMPEG, "-hide_banner", "-loglevel", "error"]
        if self.mode == "live":
            cmd += ["-re", "-f", "mpegts", "-i", "pipe:0"]
        elif self.mode == "replay":
            if self.loop_replay:
                cmd += ["-stream_loop", "-1"]
            cmd += ["-re", "-i", self.replay_path]
        elif self.mode == "test":           # synthetic pattern for unit tests only; tile says TEST
            cmd += ["-re", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30"]
        else:
            raise ValueError(self.mode)
        return cmd + ["-map", "0:v:0", "-an", "-vf", vf, "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]

    def _feed(self, proc: subprocess.Popen) -> None:
        """Live mode: HLS segments -> ffmpeg stdin."""
        def sink(data: bytes) -> None:
            proc.stdin.write(data)
            proc.stdin.flush()
        try:
            HLSFetcher(self.cam["uid"], self.stats, self._attempt_stop).run(sink)
        except Exception as exc:          # noqa: BLE001 - any failure ends this attempt
            self.last_error = f"ingest: {type(exc).__name__}: {exc}"[:200]
            self.stats.errors += 1
        finally:
            self._kill()

    def _read(self, proc: subprocess.Popen) -> None:
        w, h = self.canvas
        nbytes = w * h * 3
        while not self._attempt_stop.is_set():
            buf = bytearray(nbytes)                   # read exactly one frame's byte count
            view, got = memoryview(buf), 0
            while got < nbytes:
                k = proc.stdout.readinto(view[got:])  # a pipe read may return a partial frame
                if not k:
                    break
                got += k
            if got < nbytes:
                break
            img = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            self._index += 1
            self.frames_decoded += 1
            self.last_frame_ns = time.monotonic_ns()
            self.state = "live"
            self.slot.put(Frame(self._index, self.last_frame_ns, img))
        self._kill()

    def _attempt(self) -> None:
        self._attempt_stop.clear()
        cmd = self._cmd()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if self.mode == "live" else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._proc = proc
        if self.mode == "replay":
            try:
                import os
                self.stats.add(os.path.getsize(self.replay_path), segment=True)
            except OSError:
                pass
        threads = [threading.Thread(target=self._read, args=(proc,), daemon=True)]
        if self.mode == "live":
            threads.append(threading.Thread(target=self._feed, args=(proc,), daemon=True))
        for t in threads:
            t.start()
        start = time.monotonic()
        while not self._attempt_stop.is_set() and not self._halt.is_set():
            time.sleep(0.5)
            ref = max(self.last_frame_ns / 1e9, start)
            if time.monotonic() - ref > self.frame_timeout:          # watchdog
                self.last_error = f"no frame for {self.frame_timeout:.0f}s"
                break
        self._kill()
        try:
            err = proc.stderr.read().decode("utf-8", "replace").strip()
            if err and not self.last_error:
                self.last_error = err.splitlines()[-1][:200]
        except Exception:  # noqa: BLE001
            pass
        for t in threads:
            t.join(timeout=2)
        try:
            proc.wait(timeout=5)                      # reap, so its CPU time is accounted
        except subprocess.TimeoutExpired:
            pass

    def run(self) -> None:
        delay = self.backoff_min
        while not self._halt.is_set():
            wait_outage = self._outage_until - time.monotonic()
            if wait_outage > 0:
                self.state = "offline"
                self.last_error = "injected outage (demo)"
                self._halt.wait(wait_outage)
                continue
            self.state = "connecting"
            t0 = time.monotonic()
            got_before = self.frames_decoded
            self.last_error = ""
            self._attempt()
            if self._halt.is_set():
                break
            self.state = "offline"
            self.reconnects += 1
            if self.frames_decoded > got_before and time.monotonic() - t0 > 30:
                delay = self.backoff_min                       # healthy run: reset backoff
            if self._outage_until > time.monotonic():
                continue
            sleep = min(self.backoff_max, delay) * (0.8 + 0.4 * random.random())
            self.log(f"[{self.cam['id']}] offline ({self.last_error or 'ended'}); reconnect in {sleep:.1f}s")
            self._halt.wait(sleep)
            delay = min(self.backoff_max, delay * 2)
