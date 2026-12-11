"""Configuration loading. config/config.json overrides config/config.example.json (the template)."""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULTS = {
    "tile": [320, 180],
    "ingest_canvas": [640, 360],
    "ingest_fps": 10,
    "heartbeat_s": 1.0,
    "frame_timeout_s": 25.0,
    "send_timeout_s": 5.0,
    "stale_after_s": 3.0,
    "offline_after_s": 10.0,
    "mosaic_fps": 10,
    "adaptive": {"low_fps": 2, "high_fps": 10, "on_thr": 0.004, "off_thr": 0.002, "hold_s": 3.0,
                 "refresh_s": 10.0, "refresh_quality": 90},
    "motion": {"history_s": 10.0, "var_threshold": 32, "min_area": 40, "warmup_s": 2.0},
    "cameras": [],
}


def load_config(path: str | None = None) -> dict:
    root = Path(__file__).resolve().parent.parent / "config"
    p = Path(path) if path else root / "config.json"
    if not p.exists():
        p = root / "config.example.json"
    cfg = json.loads(json.dumps(DEFAULTS))
    user = json.loads(p.read_text(encoding="utf-8"))
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    cfg["_path"] = str(p)
    return cfg


def camera_replay_path(cam: dict, replay_dir: str) -> str:
    return os.path.join(replay_dir, f"{cam['id']}.ts")
