#!/usr/bin/env python3
"""Offline, frame-exact evaluation on ONE matched 60-second recorded window of every camera.

Every configuration sees exactly the same decoded frames, so differences come from the policy and
the codec only. For each camera and configuration:
  * the sender path is reproduced with the SAME code as sender.py (motion score, policy decision,
    letterbox, cv2.imencode JPEG, VSP/1 header via protocol.pack) -> payload + overhead bytes;
  * the receiver path is reproduced with the SAME code as receiver.py (cv2.imdecode, MotionDetector);
  * fidelity: MSE / PSNR / SSIM of each decoded frame against its own pre-encode frame (same
    resolution, same timestamp), plus "display PSNR": what the tile shows vs. the true current frame
    at every 0.1 s tick (this also charges a low frame rate for showing an old frame);
  * CV utility at manually labelled instants (labels/labels.csv): precision / recall / F1.

    python evaluate.py --window 60          # -> results/eval_results.json, results/results.csv ...
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from vsp import protocol
from vsp.config import load_config
from vsp.imaging import (AdaptivePolicy, FixedPolicy, MotionDetector, jpeg_decode, jpeg_encode, letterbox, mse,
                         psnr, sender_motion_score, ssim)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

CONFIGS = [  # name, policy, fps, quality
    ("F90", "fixed", 10, 90),
    ("F60", "fixed", 10, 60),
    ("F30", "fixed", 10, 30),
    ("F60_2fps", "fixed", 2, 60),
    ("A60", "adaptive", None, 60),
]


def frames(path: Path, canvas, fps, seconds):
    w, h = canvas
    ff = shutil.which("ffmpeg") or "ffmpeg"
    vf = (f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
    p = subprocess.Popen([ff, "-hide_banner", "-loglevel", "error", "-i", str(path), "-t", str(seconds),
                          "-map", "0:v:0", "-an", "-vf", vf, "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
                         stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def make_policy(kind, fps, q, cfg, cid):
    if kind == "fixed":
        return FixedPolicy(fps, q)
    p = cfg["adaptive"]
    return AdaptivePolicy(low_fps=p["low_fps"], high_fps=p["high_fps"], quality=q, on_thr=p["on_thr"],
                          off_thr=p["off_thr"], hold_s=p["hold_s"], refresh_s=p["refresh_s"],
                          refresh_quality=p["refresh_quality"], camera_id=cid)


def evaluate_camera(cam, path, cfg, seconds, closeup_dir, closeup_t):
    tile_wh = tuple(cfg["tile"])
    fps_in = cfg["ingest_fps"]
    st = {}
    for name, kind, fps, q in CONFIGS:
        st[name] = dict(policy=make_policy(kind, fps, q, cfg, cam["id"]), det=MotionDetector(**cfg["motion"]),
                        shown=None, boxes=[], payload=0, overhead=0, sent=0, mse=[], psnr=[], ssim=[],
                        disp_psnr=[], active=[], enc_ms=[], dec_ms=[], q_used=[])
    ref_det = MotionDetector(**cfg["motion"])
    ref_active, scores = [], []
    raw_bytes = 0
    prev = None
    n = 0
    for i, img in enumerate(frames(path, tuple(cfg["ingest_canvas"]), fps_in, seconds)):
        t = i / fps_in
        prev, score = sender_motion_score(prev, img)
        scores.append(score)
        tile = letterbox(img, tile_wh)
        raw_bytes += tile.nbytes
        b, _ = ref_det.update(tile, t)
        ref_active.append(len(b) > 0)
        for name, *_ in CONFIGS:
            s = st[name]
            d = s["policy"].decide(t, score)
            if d.send:
                t0 = time.perf_counter()
                payload = jpeg_encode(tile, d.quality)
                t1 = time.perf_counter()
                dec = jpeg_decode(payload)
                t2 = time.perf_counter()
                hdr = protocol.make_header("frame", cam["id"], s["sent"] + 1, width=tile_wh[0], height=tile_wh[1],
                                           codec="jpeg", payload_bytes=len(payload), frame_index=i + 1,
                                           capture_ts=protocol.now_ns(), quality=d.quality, reason=d.reason,
                                           motion_score=round(score, 5), policy_mode=s["policy"].mode,
                                           encode_ms=round((t1 - t0) * 1000, 3))
                s["payload"] += len(payload)
                s["overhead"] += protocol.overhead_bytes(hdr)
                s["sent"] += 1
                m = mse(tile, dec)
                s["mse"].append(m)
                s["psnr"].append(psnr(m))
                s["ssim"].append(ssim(tile, dec))
                s["enc_ms"].append((t1 - t0) * 1000)
                s["dec_ms"].append((t2 - t1) * 1000)
                s["q_used"].append(d.quality)
                s["shown"] = dec
                s["boxes"], _ = s["det"].update(dec, t)
                if closeup_dir and abs(t - closeup_t) < 0.05:
                    cv2.imwrite(str(closeup_dir / f"{cam['id']}_{name}.png"), dec)
            s["active"].append(len(s["boxes"]) > 0)
            if s["shown"] is not None:
                s["disp_psnr"].append(psnr(mse(tile, s["shown"])))
        if closeup_dir and abs(t - closeup_t) < 0.05:
            cv2.imwrite(str(closeup_dir / f"{cam['id']}_original.png"), tile)
        n += 1
    return st, np.array(ref_active), np.array(scores), raw_bytes, n


def finite_mean(v):
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", default=str(ROOT / "recordings"))
    ap.add_argument("--labels", default=str(ROOT / "labels" / "labels.csv"))
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--closeup-t", type=float, default=30.0)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    rec = Path(a.recordings)
    manifest = json.loads((rec / "manifest.json").read_text())
    RES.mkdir(exist_ok=True)
    closeup = RES / "closeup_raw"
    closeup.mkdir(exist_ok=True)
    cams = [c for c in cfg["cameras"] if (rec / f"{c['id']}.ts").exists()]
    per_cam, cache = {}, {}
    t_start = time.time()
    for c in cams:
        t0 = time.time()
        st, ref, scores, raw, n = evaluate_camera(c, rec / f"{c['id']}.ts", cfg, a.window, closeup, a.closeup_t)
        per_cam[c["id"]] = (st, raw, n)
        cache[f"{c['id']}__REF"] = ref
        cache[f"{c['id']}__score"] = scores
        for name, *_ in CONFIGS:
            cache[f"{c['id']}__{name}"] = np.array(st[name]["active"])
        print(f"{c['id']:12s} {n} frames in {time.time() - t0:.1f}s; sent " +
              " ".join(f"{k}={v['sent']}" for k, v in st.items()), flush=True)
    np.savez_compressed(RES / "eval_cache.npz", **cache)

    labels = []
    lp = Path(a.labels)
    if lp.exists():
        with open(lp) as f:
            labels = [r for r in csv.DictReader(f) if r["camera_id"] in per_cam]

    def prf(key: str):
        tp = fp = fn = tn = 0
        for r in labels:
            arr = cache[f"{r['camera_id']}__{key}"]
            idx = min(len(arr) - 1, int(round(float(r["t_s"]) * cfg["ingest_fps"])))
            pred, truth = bool(arr[idx]), r["moving_object"] == "1"
            tp += pred and truth
            fp += pred and not truth
            fn += (not pred) and truth
            tn += (not pred) and not truth
        p = tp / (tp + fp) if tp + fp else float("nan")
        rcl = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * p * rcl / (p + rcl) if p + rcl and np.isfinite(p) and np.isfinite(rcl) else float("nan")
        acc = (tp + tn) / len(labels) if labels else float("nan")
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=rcl, f1=f1, accuracy=acc)

    total_raw = sum(v[1] for v in per_cam.values())
    n_frames = sum(v[2] for v in per_cam.values())
    seconds = a.window
    source_bytes = 0
    for cid in per_cam:
        m = manifest["cameras"][cid]
        dur = m["segments"] * 8.0
        source_bytes += m["segment_bytes"] * min(1.0, seconds / dur) if dur else 0
    rows = []
    for name, kind, fps, q in CONFIGS:
        pay = sum(v[0][name]["payload"] for v in per_cam.values())
        ovh = sum(v[0][name]["overhead"] for v in per_cam.values())
        sent = sum(v[0][name]["sent"] for v in per_cam.values())
        allm = [x for v in per_cam.values() for x in v[0][name]["mse"]]
        allp = [x for v in per_cam.values() for x in v[0][name]["psnr"]]
        alls = [x for v in per_cam.values() for x in v[0][name]["ssim"]]
        alld = [x for v in per_cam.values() for x in v[0][name]["disp_psnr"]]
        enc = [x for v in per_cam.values() for x in v[0][name]["enc_ms"]]
        changes = sum(len(v[0][name]["policy"].changes) for v in per_cam.values())
        tx = pay + ovh
        r = dict(config=name, policy=kind, fps=fps if fps else "2/10 adaptive", quality=q,
                 tile=f"{cfg['tile'][0]}x{cfg['tile'][1]}", cameras=len(per_cam), seconds=seconds,
                 frames_offered=n_frames, frames_sent=sent, mean_fps_per_camera=sent / len(per_cam) / seconds,
                 payload_bytes=pay, overhead_bytes=ovh, transmitted_bytes=tx,
                 overhead_pct=100 * ovh / tx, mbps=8 * tx / seconds / 1e6,
                 cr_vs_raw10fps=total_raw / tx, saving_vs_raw10fps=1 - tx / total_raw,
                 mean_jpeg_bytes=pay / max(sent, 1), mse=finite_mean(allm), psnr_db=finite_mean(allp),
                 ssim=finite_mean(alls), display_psnr_db=finite_mean(alld),
                 encode_ms_median=float(np.median(enc)) if enc else float("nan"), policy_changes=changes)
        r.update({f"cv_{k}": v for k, v in prf(name).items()})
        rows.append(r)
    ref = prf("REF")
    per_camera_rows = []
    for cid, (st, raw, n) in per_cam.items():
        for name, *_ in CONFIGS:
            s = st[name]
            per_camera_rows.append(dict(camera_id=cid, config=name, frames_sent=s["sent"],
                                        payload_bytes=s["payload"], overhead_bytes=s["overhead"],
                                        kbps=8 * (s["payload"] + s["overhead"]) / seconds / 1e3,
                                        psnr_db=finite_mean(s["psnr"]), ssim=finite_mean(s["ssim"]),
                                        policy_changes=len(s["policy"].changes)))
    changes = [ch for v in per_cam.values() for ch in v[0]["A60"]["policy"].changes]
    out = {"window_s": seconds, "cameras": list(per_cam), "frames_per_camera": {k: v[2] for k, v in per_cam.items()},
           "baseline": {"name": "decoded raw BGR24 frames at tile size (320x180) and 10 fps (the sender's "
                                "pre-encode frames)", "bytes": total_raw, "mbps": 8 * total_raw / seconds / 1e6},
           "fox_source_context": {"bytes_in_window_est": source_bytes, "mbps": 8 * source_bytes / seconds / 1e6,
                                  "note": "original 1280x720 30 fps H.264 as fetched; NOT used as the CR baseline"},
           "labels": len(labels), "labels_positive": sum(r["moving_object"] == "1" for r in labels),
           "cv_reference_uncompressed_10fps": ref, "configs": rows, "per_camera": per_camera_rows,
           "adaptive_policy_changes": changes, "eval_wall_s": time.time() - t_start}
    (RES / "eval_results.json").write_text(json.dumps(out, indent=2, default=float))
    with open(RES / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(RES / "results_per_camera.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_camera_rows[0]))
        w.writeheader()
        for r in per_camera_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(RES / "adaptive_policy_changes_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "camera_id", "from", "to", "score"])
        for ch in changes:
            w.writerow([ch["t_s"], ch["camera_id"], ch["from"], ch["to"], ch["score"]])
    for r in rows:
        print(f"{r['config']:9s} {r['mbps']:.3f} Mbps CR {r['cr_vs_raw10fps']:.1f} PSNR {r['psnr_db']:.2f} "
              f"SSIM {r['ssim']:.3f} dispPSNR {r['display_psnr_db']:.2f} F1 {r['cv_f1']:.3f}")
    print(f"REF (uncompressed) F1 {ref['f1']:.3f}; labels {len(labels)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
