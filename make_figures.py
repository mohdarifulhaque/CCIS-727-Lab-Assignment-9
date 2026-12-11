#!/usr/bin/env python3
"""Figures for the report, from results/*.json|csv and runs/demo snapshots (no numbers typed by hand)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = RES / "figures"
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8})


def rate_quality():
    ev = json.loads((RES / "eval_results.json").read_text())
    rows = ev["configs"]
    x = [r["mbps"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    panels = [("psnr_db", "Mean PSNR of sent frames (dB)", BLUE),
              ("display_psnr_db", "Display PSNR every 0.1 s (dB)", ORANGE),
              ("cv_f1", "Motion-detection F1 vs. labels", AQUA)]
    for ax, (key, title, col) in zip(axes, panels):
        y = [r[key] for r in rows]
        ax.plot(x, y, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        for xi, yi, r in zip(x, y, rows):
            ax.annotate(r["config"], (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=8, color=INK)
        if key == "cv_f1":
            ref = ev["cv_reference_uncompressed_10fps"]["f1"]
            if np.isfinite(ref):
                ax.axhline(ref, color=GREY, lw=1.2, ls="--")
                ax.annotate("uncompressed 10 fps", (min(x), ref), textcoords="offset points", xytext=(0, 4),
                            fontsize=7.5, color=INK2)
            ax.set_ylim(0, 1.05)
        ax.set_xscale("log")
        ax.set_xlabel("sender -> receiver rate, 7 cameras (Mbps, log)")
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "rate_vs_quality.png", dpi=200)
    plt.close(fig)


def closeup():
    raw = RES / "closeup_raw"
    cams = sorted({p.name.split("_original")[0] for p in raw.glob("*_original.png")})
    if not cams:
        return
    best, best_v = None, -1
    for c in cams:
        g = cv2.cvtColor(cv2.imread(str(raw / f"{c}_original.png")), cv2.COLOR_BGR2GRAY)
        v = cv2.Laplacian(g, cv2.CV_64F).var()
        if v > best_v:
            best, best_v = c, v
    orig = cv2.imread(str(raw / f"{best}_original.png"))
    g = cv2.Laplacian(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY), cv2.CV_64F) ** 2
    cw, ch = 80, 45
    integ = cv2.integral(g)
    best_xy, best_s = (0, 0), -1
    for y in range(0, orig.shape[0] - ch, 5):
        for x in range(0, orig.shape[1] - cw, 5):
            s = integ[y + ch, x + cw] - integ[y, x + cw] - integ[y + ch, x] + integ[y, x]
            if s > best_s:
                best_xy, best_s = (x, y), s
    x, y = best_xy
    names = ["original", "F90", "F60", "F30"]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 3.9), gridspec_kw={"height_ratios": [1, 1]})
    for i, n in enumerate(names):
        img = cv2.imread(str(raw / f"{best}_{n}.png"))
        if img is None:
            continue
        full = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        boxed = full.copy()
        cv2.rectangle(boxed, (x, y), (x + cw, y + ch), (255, 64, 64), 1)
        axes[0, i].imshow(boxed)
        label = "pre-encode tile" if n == "original" else f"JPEG q{n[1:]}"
        axes[0, i].set_title(label, fontsize=9, color=INK)
        crop = cv2.resize(full[y:y + ch, x:x + cw], (cw * 5, ch * 5), interpolation=cv2.INTER_NEAREST)
        axes[1, i].imshow(crop)
        axes[1, i].set_title("5x nearest-neighbour close-up", fontsize=8, color=INK2)
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.suptitle(f"Compression artifacts, camera '{best}', same frame (t = 30 s, 320x180 tile)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "artifacts_closeup.png", dpi=200)
    plt.close(fig)


def adaptive_timeline():
    cache = np.load(RES / "eval_cache.npz")
    cfg = json.loads((ROOT / "config" / "config.example.json").read_text())
    on, off = cfg["adaptive"]["on_thr"], cfg["adaptive"]["off_thr"]
    cams = [k.split("__")[0] for k in cache.files if k.endswith("__score")]
    act = {c: float(np.mean(cache[f"{c}__score"] > on)) for c in cams}
    pick = sorted(cams, key=lambda c: act[c])
    pick = [pick[0], pick[len(pick) // 2], pick[-1]] if len(pick) >= 3 else pick
    changes = []
    p = RES / "adaptive_policy_changes_eval.csv"
    if p.exists():
        with open(p) as f:
            changes = list(csv.DictReader(f))
    fig, axes = plt.subplots(len(pick), 1, figsize=(10.5, 1.45 * len(pick) + 0.6), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, pick):
        s = cache[f"{c}__score"]
        t = np.arange(len(s)) / 10.0
        mode = np.zeros_like(t)
        state, k = 0, 0
        ch = sorted((float(r["t_s"]), r["to"]) for r in changes if r["camera_id"] == c)
        for i, ti in enumerate(t):
            while k < len(ch) and ch[k][0] <= ti + 1e-9:
                state = 1 if ch[k][1] == "ACTIVE" else 0
                k += 1
            mode[i] = state
        top = max(float(s.max()) * 1.1, on * 3)
        ax.fill_between(t, 0, top, where=mode > 0, color=ORANGE, alpha=0.15, step="post", lw=0,
                        label="ACTIVE (10 fps)")
        ax.plot(t, s, color=BLUE, lw=1.2, label="sender motion score")
        ax.axhline(on, color=INK2, lw=0.8, ls="--")
        ax.axhline(off, color=GREY, lw=0.8, ls=":")
        ax.set_ylim(0, top)
        ax.set_ylabel(c, fontsize=8)
        ax.text(t[-1], on, " on", va="center", fontsize=7, color=INK2)
        ax.text(t[-1], off, " off", va="center", fontsize=7, color=INK2)
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    axes[-1].set_xlabel("time in matched window (s)")
    fig.suptitle("Adaptive policy: score, thresholds, and ACTIVE periods (unshaded = QUIET, 2 fps)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIG / "adaptive_timeline.png", dpi=200)
    plt.close(fig)


def demo_frames():
    """Pick mosaic snapshots of the demo run: normal, camera fault, link fault."""
    d = ROOT / "runs" / "demo"
    snaps = sorted(d.glob("mosaic_*.png"))
    if not snaps:
        return
    rs = json.loads((d / "sender_summary.json").read_text())
    ev = rs["events"]
    def at(t_s):
        k = int(round((t_s + 1.0) * 10 / 50.0)) * 50              # receiver started ~1 s before sender
        p = d / f"mosaic_{max(50, k):05d}.png"
        return p if p.exists() else snaps[min(len(snaps) - 1, max(0, k // 50 - 1))]
    cam_fault = next((e["t_s"] for e in ev if e["event"].startswith("FAULT: camera")), None)
    link_fault = next((e["t_s"] for e in ev if e["event"].startswith("FAULT: TCP")), None)
    picks = [("Normal operation", at(25))]
    if cam_fault is not None:
        picks.append(("Camera feed cut (controlled)", at(cam_fault + 14)))
    if link_fault is not None:
        picks.append(("TCP link cut (controlled)", at(link_fault + 5)))
    for i, (title, p) in enumerate(picks):
        img = cv2.imread(str(p))
        cv2.imwrite(str(FIG / f"demo_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (FIG / "demo_frames.json").write_text(json.dumps([{"title": t, "file": f"demo_{i}.jpg", "source": p.name}
                                                      for i, (t, p) in enumerate(picks)], indent=2))


def architecture():
    """Static data-flow diagram (no data)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10.5, 2.5))
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 25)
    ax.axis("off")
    boxes = [
        (1, "FOX 5 Netcams\nWMVision HLS\n720p30 H.264", "#eef3fb"),
        (14.5, "HLS fetch\n(per camera,\nbytes counted)", "#eef3fb"),
        (28, "FFmpeg decode\nfps=10, scale+pad\nraw BGR pipe", "#eef3fb"),
        (41.5, "latest-frame slot\nmotion score\n2/10 fps policy", "#fff1e8"),
        (55, "letterbox 320x180\nJPEG encode\n(codec)", "#fff1e8"),
        (68.5, "VSP/1 framing\nlen+JSON+payload\nTCP localhost", "#e6f7f2"),
        (82, "receive-exact\nJPEG decode\nMOG2 motion CV", "#e6f7f2"),
        (95.5, "tile grid\n+ labels\n-> mosaic.mp4", "#e6f7f2"),
    ]
    for x, text, col in boxes:
        ax.add_patch(FancyBboxPatch((x, 7), 9, 11, boxstyle="round,pad=0.4", fc=col, ec="#999999", lw=0.8))
        ax.text(x + 4.5, 12.5, text, ha="center", va="center", fontsize=7.2, color=INK)
    for x, _, _ in boxes[:-1]:
        ax.annotate("", xy=(x + 13.2, 12.5), xytext=(x + 9.6, 12.5),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    ax.text(14.5, 21.5, "one capture worker per camera (isolated, backoff)", fontsize=7.5, color=INK2)
    ax.text(41.5, 21.5, "sender.py process", fontsize=7.5, color="#b8561f")
    ax.text(82, 21.5, "receiver.py process", fontsize=7.5, color="#007a62")
    ax.text(1, 2.5, "Measured points:  A = FOX-to-sender HLS bytes   B = sender-to-receiver VSP/1 wire bytes   "
            "C = mosaic file bytes", fontsize=7.5, color=INK2)
    for x, lab in ((12.3, "A"), (79.6, "B"), (103.5, "C")):
        ax.text(x, 19, lab, fontsize=9, color="#c0392b", weight="bold", ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=220)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    rate_quality()
    closeup()
    adaptive_timeline()
    demo_frames()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
