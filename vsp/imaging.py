"""Pixel-side helpers: letterboxing, the JPEG codec path, fidelity metrics, the CV task and the
sending policies. Nothing here knows about sockets."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np


# ------------------------------------------------------------------ geometry
def letterbox(img: np.ndarray, size: tuple[int, int], color=(0, 0, 0)) -> np.ndarray:
    """Resize to fit inside size=(w, h) preserving aspect ratio, pad the rest (no stretching)."""
    tw, th = size
    h, w = img.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    if (nw, nh) == (w, h) and (w, h) == (tw, th):
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    small = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.full((th, tw, 3), color, np.uint8)
    x, y = (tw - nw) // 2, (th - nh) // 2
    out[y:y + nh, x:x + nw] = small
    return out


# ------------------------------------------------------------------ codec (JPEG, via libjpeg in OpenCV)
def jpeg_encode(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


def jpeg_decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cv2.imdecode failed")
    return img


# ------------------------------------------------------------------ fidelity
def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float32) - b.astype(np.float32)
    return float(np.mean(d * d))


def psnr(m: float) -> float:
    return float("inf") if m == 0 else 10.0 * np.log10(255.0 ** 2 / m)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Wang et al. (2004) SSIM on luma, 11x11 Gaussian window, sigma 1.5, K1=0.01, K2=0.03."""
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)  # noqa: E731
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m[5:-5, 5:-5].mean())


# ------------------------------------------------------------------ CV task: background-subtraction motion
class MotionDetector:
    """MOG2 foreground -> morphology -> boxes. Runs on the RECEIVED (decoded) tiles.

    `active` is the task output used for evaluation: True when at least one moving blob of
    >= min_area pixels is present. History is defined in seconds so that the 2 fps and 10 fps
    policies adapt their background model over the same wall-clock span.
    """

    def __init__(self, history_s: float = 10.0, var_threshold: float = 32.0, min_area: int = 40,
                 warmup_s: float = 2.0):
        self.history_s, self.var_threshold, self.min_area = history_s, var_threshold, min_area
        self.warmup_s = warmup_s
        self._bg = None
        self._t0 = None
        self._last_t = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def update(self, img: np.ndarray, t_s: float):
        if self._bg is None:
            self._bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=self.var_threshold,
                                                          detectShadows=False)
            self._t0 = t_s
        dt = 0.1 if self._last_t is None else max(1e-3, t_s - self._last_t)
        self._last_t = t_s
        rate = min(1.0, dt / self.history_s)            # same time constant at any frame rate
        blur = cv2.GaussianBlur(img, (3, 3), 0)
        fg = self._bg.apply(blur, learningRate=rate if t_s - self._t0 > self.warmup_s else -1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        fg = cv2.dilate(fg, self.kernel, iterations=2)
        n, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        boxes = [tuple(int(v) for v in st[i, :4]) for i in range(1, n) if st[i, 4] >= self.min_area]
        warm = (t_s - self._t0) > self.warmup_s
        return (boxes if warm else []), warm


def sender_motion_score(prev_gray, img: np.ndarray, thr: int = 18):
    """Cheap sender-side activity score for the adaptive policy: fraction of 160x90 luma pixels
    that changed by more than `thr` grey levels since the previous decoded frame (0.1 s earlier)."""
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA),
                                      cv2.COLOR_BGR2GRAY), (3, 3), 0)
    if prev_gray is None:
        return g, 0.0
    return g, float(np.count_nonzero(cv2.absdiff(g, prev_gray) > thr)) / g.size


# ------------------------------------------------------------------ sending policies
@dataclass
class Decision:
    send: bool
    quality: int
    reason: str = ""


class FixedPolicy:
    name = "fixed"

    def __init__(self, fps: float, quality: int):
        self.fps, self.quality = fps, quality
        self._next = 0.0
        self.mode = f"fixed {fps:g}fps"
        self.changes: list[dict] = []

    def decide(self, t_s: float, score: float) -> Decision:
        if t_s + 1e-6 >= self._next:
            self._next = max(self._next + 1.0 / self.fps, t_s - 0.5 / self.fps)
            return Decision(True, self.quality)
        return Decision(False, self.quality)


@dataclass
class AdaptivePolicy:
    """Motion-gated frame rate.

    QUIET  -> ACTIVE  when score >= on_thr (one frame is enough: react fast)
    ACTIVE -> QUIET   when score <  off_thr for hold_s seconds (hysteresis avoids flapping)
    QUIET sends low_fps (the tile keeps a heartbeat, it is never frozen), ACTIVE sends high_fps.
    Every refresh_s a refresh frame at refresh_quality is sent so a quiet tile is periodically
    re-anchored at high fidelity. Every mode change is appended to `changes` (and logged).
    """
    low_fps: float = 2.0
    high_fps: float = 10.0
    quality: int = 60
    on_thr: float = 0.004
    off_thr: float = 0.002
    hold_s: float = 3.0
    refresh_s: float = 10.0
    refresh_quality: int = 90
    camera_id: str = ""
    name: str = "adaptive"
    mode: str = "QUIET"
    changes: list = field(default_factory=list)
    _next: float = 0.0
    _below_since: float | None = None
    _next_refresh: float = 0.0

    def decide(self, t_s: float, score: float) -> Decision:
        if self.mode == "QUIET" and score >= self.on_thr:
            self._switch("ACTIVE", t_s, score)
            self._next = t_s                                       # send immediately
        elif self.mode == "ACTIVE":
            if score < self.off_thr:
                self._below_since = self._below_since if self._below_since is not None else t_s
                if t_s - self._below_since >= self.hold_s:
                    self._switch("QUIET", t_s, score)
            else:
                self._below_since = None
        if t_s >= self._next_refresh:
            self._next_refresh = t_s + self.refresh_s
            self._next = t_s + 1.0 / (self.high_fps if self.mode == "ACTIVE" else self.low_fps)
            return Decision(True, self.refresh_quality, "refresh")
        if t_s + 1e-6 >= self._next:
            fps = self.high_fps if self.mode == "ACTIVE" else self.low_fps
            self._next = max(self._next + 1.0 / fps, t_s - 0.5 / fps)
            return Decision(True, self.quality, self.mode.lower())
        return Decision(False, self.quality)

    def _switch(self, new: str, t_s: float, score: float) -> None:
        self.changes.append({"t_s": round(t_s, 3), "camera_id": self.camera_id, "from": self.mode,
                             "to": new, "score": round(score, 5), "wall": time.strftime("%H:%M:%S")})
        self.mode = new
        self._below_since = None
