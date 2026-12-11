#!/usr/bin/env python3
"""Pick the instants to label and render labelling sheets.

Sampling (deterministic, seed 727): per camera, up to 3 instants where the uncompressed reference
detector fires and the rest where it does not (so both classes are present), all in [3 s, 59 s] and
at least 3 s apart. Sampling uses the reference detector only to balance the classes; the human
label decides the truth.

Each sheet row shows the frame 1 s BEFORE and the frame AT the instant (original 640x360 decode),
so the labeller can see whether something moved. Question per row:
  "Is a real object (vehicle, aircraft, person, boat...) moving in the view between the two frames?"
  1 = yes, 0 = no. Camera pan/zoom, lighting changes, rain, flags/trees and compression noise are 0.

    python make_label_sheets.py --per-camera 6    # -> labels/sheets/*.png and labels/labels_template.csv
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from vsp.config import load_config

ROOT = Path(__file__).resolve().parent


def grab(path: Path, t: float, size=(480, 270)) -> np.ndarray:
    ff = shutil.which("ffmpeg") or "ffmpeg"
    w, h = size
    p = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(path),
                        "-frames:v", "1", "-vf", f"scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
                       capture_output=True)
    if len(p.stdout) < w * h * 3:
        return np.zeros((h, w, 3), np.uint8)
    return np.frombuffer(p.stdout[:w * h * 3], np.uint8).reshape(h, w, 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-camera", type=int, default=6)
    ap.add_argument("--recordings", default=str(ROOT / "recordings"))
    a = ap.parse_args(argv)
    cfg = load_config()
    cache = np.load(ROOT / "results" / "eval_cache.npz")
    rng = np.random.default_rng(727)
    fps = cfg["ingest_fps"]
    samples = []
    for c in cfg["cameras"]:
        key = f"{c['id']}__REF"
        if key not in cache:
            continue
        ref = cache[key]
        idx = np.arange(3 * fps, min(len(ref), 59 * fps))
        pos, neg = idx[ref[idx]], idx[~ref[idx]]
        chosen: list[int] = []

        def take(pool, k):
            pool = list(rng.permutation(pool))
            for i in pool:
                if len([x for x in chosen if abs(x - i) < 3 * fps]) == 0:
                    chosen.append(int(i))
                    k -= 1
                if k == 0:
                    return

        take(pos, min(3, a.per_camera // 2))
        take(neg, a.per_camera - len(chosen))
        take(idx, a.per_camera - len(chosen))
        samples += [(c["id"], c["name"], i / fps) for i in sorted(chosen)]
    out = ROOT / "labels"
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    with open(out / "labels_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "camera_id", "t_s", "moving_object", "what", "labeler"])
        for k, (cid, _, t) in enumerate(samples):
            w.writerow([k, cid, f"{t:.1f}", "", "", ""])
    rows_per = 6
    for s0 in range(0, len(samples), rows_per):
        rows = []
        for k in range(s0, min(s0 + rows_per, len(samples))):
            cid, name, t = samples[k]
            path = Path(a.recordings) / f"{cid}.ts"
            a_img, b_img = grab(path, t - 1.0), grab(path, t)
            bar = np.full((24, 960 + 8, 3), 40, np.uint8)
            cv2.putText(bar, f"#{k}  {name}  t={t:.1f}s   [left: t-1s | right: t]", (6, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            row = np.hstack([a_img, np.full((270, 8, 3), 255, np.uint8), b_img])
            rows.append(np.vstack([bar, row]))
        cv2.imwrite(str(sheets / f"sheet_{s0 // rows_per:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{len(samples)} samples -> {out / 'labels_template.csv'}, sheets in {sheets}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
