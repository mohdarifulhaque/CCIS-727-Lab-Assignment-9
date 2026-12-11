#!/usr/bin/env python3
"""Build report.pdf (3-5 pages) from results/*.json|csv and runs/demo, so the text cannot drift from the run."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = RES / "figures"
OUT = ROOT / "report.pdf"


def jload(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def cload(p: Path):
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def f(v, d=2, unit=""):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(v):
        return "n/a"
    if math.isinf(v):
        return "inf"
    return f"{v:,.{d}f}{unit}"


def asc(s: str) -> str:
    """Core PDF fonts are Latin-1: replace the few non-Latin-1 characters we might meet."""
    rep = {"→": "->", "–": "-", "—": "-", "×": "x", "’": "'", "“": '"',
           "”": '"', "≤": "<=", "≥": ">=", "…": "..."}
    for k, v in rep.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


class Report(FPDF):
    def multi_cell(self, *args, **kwargs):
        kwargs.setdefault("new_x", "LMARGIN")
        kwargs.setdefault("new_y", "NEXT")
        return super().multi_cell(*args, **kwargs)

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 7.5)
            self.set_text_color(110, 110, 110)
            self.cell(0, 0.18, "CCIS 727 Lab 9 - Compact multi-camera vision stream from the FOX 5 Atlanta Netcams",
                      align="L")
            self.ln(0.25)
            self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-0.4)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(110, 110, 110)
        self.cell(0, 0.2, f"Ariful Haque  |  page {self.page_no()} / {{nb}}", align="C")
        self.set_text_color(0, 0, 0)

    def sec(self, text):
        self.ln(0.04)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(25, 60, 120)
        self.multi_cell(0, 0.22, asc(text))
        self.set_text_color(0, 0, 0)
        self.ln(0.02)

    def p(self, text, size=8.8):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 0.165, asc(text), markdown=True)
        self.ln(0.05)

    def bullets(self, items, size=8.6):
        self.set_font("Helvetica", "", size)
        for it in items:
            x = self.get_x()
            self.cell(0.15, 0.16, "-")
            self.set_x(x + 0.15)
            self.multi_cell(0, 0.16, asc(it), markdown=True)
            self.set_x(x)
        self.ln(0.04)

    def table(self, header, rows, widths, size=7.2, align=None):
        self.set_font("Helvetica", "B", size)
        self.set_fill_color(232, 238, 248)
        lh = size / 72 * 1.45
        for h, w in zip(header, widths):
            self.cell(w, lh, asc(h), border=1, align="C", fill=True)
        self.ln(lh)
        self.set_font("Helvetica", "", size)
        for i, r in enumerate(rows):
            if self.get_y() > self.h - 0.8:
                self.add_page()
            fill = i % 2 == 1
            self.set_fill_color(247, 247, 247)
            for j, (c, w) in enumerate(zip(r, widths)):
                a = (align[j] if align else ("L" if j == 0 else "C"))
                self.cell(w, lh, asc(str(c)), border=1, align=a, fill=fill)
            self.ln(lh)
        self.ln(0.06)

    def image_w(self, path: Path, w: float, caption: str = ""):
        if not path.exists():
            self.p(f"[missing figure: {path.name}]")
            return
        from PIL import Image
        iw, ih = Image.open(path).size
        hgt = w * ih / iw
        if self.get_y() + hgt + 0.3 > self.h - 0.55:
            self.add_page()
        x = (self.w - w) / 2
        self.image(str(path), x=x, w=w)
        if caption:
            self.set_font("Helvetica", "I", 7.6)
            self.set_text_color(70, 70, 70)
            self.multi_cell(0, 0.14, asc(caption), align="C")
            self.set_text_color(0, 0, 0)
        self.ln(0.05)


def main():
    inv = jload(RES / "inventory.json", {"cameras": []})
    ev = jload(RES / "eval_results.json", {})
    env = jload(RES / "environment.json", {})
    sr = {r["config"]: r for r in cload(RES / "streaming_runs.csv")}
    demo_s = jload(ROOT / "runs" / "demo" / "sender_summary.json", {})
    demo_r = jload(ROOT / "runs" / "demo" / "receiver_summary.json", {})
    rec = jload(ROOT / "recordings" / "manifest.json", {})
    mosaic_probe = jload(RES / "mosaic_probe.json", {})
    cfgs = {r["config"]: r for r in ev.get("configs", [])}
    cal = jload(RES / "adaptive_calibration.json", {"cameras": {}})

    pdf = Report(format="letter", unit="in")
    pdf.set_margins(0.6, 0.5, 0.6)
    pdf.set_auto_page_break(True, 0.55)
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 0.28, "Lab 9: One compact video from the FOX 5 Atlanta cameras", align="C")
    pdf.set_font("Helvetica", "", 9.5)
    when = inv.get("checked_utc", "")[:10]
    pdf.multi_cell(0, 0.18, asc(f"Ariful Haque  -  CCIS 727 Intro to Computer Vision  -  feeds checked {when} (UTC)"),
                   align="C")
    pdf.ln(0.08)

    live = [c for c in inv.get("cameras", []) if c.get("status") == "live"]
    a60, f60 = cfgs.get("A60", {}), cfgs.get("F60", {})
    pdf.p(
        f"I built a small vision streaming system. **sender.py** acquires every FOX 5 Netcams camera through the "
        f"page's own HLS player, samples and JPEG-compresses each camera into a 320x180 tile stream, and sends the "
        f"frames over my framed TCP protocol **VSP/1**. **receiver.py** parses, decodes and runs background-subtraction "
        f"motion detection. It then composes every camera into one labeled grid and encodes that grid as **one H.264 video** "
        f"(mosaic.mp4). {len(live)} of {len(inv.get('cameras', []))} inventoried cameras were live. On a matched "
        f"{f(ev.get('window_s'), 0)}-second window of all live cameras, JPEG quality 90/60/30 at 10 fps needed "
        f"{f(cfgs.get('F90', {}).get('mbps'), 2)}/{f(f60.get('mbps'), 2)}/{f(cfgs.get('F30', {}).get('mbps'), 2)} Mbps "
        f"sender-to-receiver (PSNR {f(cfgs.get('F90', {}).get('psnr_db'), 1)}/{f(f60.get('psnr_db'), 1)}/"
        f"{f(cfgs.get('F30', {}).get('psnr_db'), 1)} dB). **Honest result on the adaptive policy:** it made "
        f"{a60.get('policy_changes', 0)} mode changes, because its motion score was too coarse for these distant "
        f"views (Section 4.1). It therefore behaved as a fixed 2 fps stream ({f(a60.get('mbps'), 3)} Mbps) plus a q90 "
        f"refresh every 10 s. Motion detection reached F1 {f(f60.get('cv_f1'))}-{f(cfgs.get('F30', {}).get('cv_f1'))} "
        f"on {ev.get('labels', 0)} hand-labelled instants, limited by the detector more than by compression.")

    # ------------------------------------------------------------------ 1. inventory
    pdf.sec("1. Camera inventory and acquisition")
    rows = []
    for c in inv.get("cameras", []):
        fp = c.get("ffprobe", {}) or {}
        fr = fp.get("avg_frame_rate") or ""
        if fr and "/" in fr:
            n, d = fr.split("/")
            fr = f"{int(n) / int(d):.2f}" if int(d) else fr
        br = fp.get("bit_rate")
        br = f"{int(br) / 1e3:.0f}k" if br and str(br).isdigit() and int(br) > 0 else "not rep."
        declared = (c.get("renditions") or [{}])[0].get("bandwidth")
        rows.append([c["camera_name"][:34], c.get("status", "?"), c.get("access_time_utc", "")[11:19],
                     fp.get("codec_name", "-"), f"{fp.get('width', '-')}x{fp.get('height', '-')}" if fp else "-",
                     fr or "-", br, f"{declared / 1e3:.0f}k" if declared else "-",
                     f(c.get("measured_segment_kbps"), 0, "k") if c.get("measured_segment_kbps") else "-"])
    pdf.table(["camera (source: fox5atlanta.com/netcams)", "status", "UTC", "codec", "size", "fps",
               "ffprobe bit_rate", "declared BW", "measured seg."], rows,
              [2.15, 0.62, 0.6, 0.48, 0.72, 0.42, 0.82, 0.7, 0.79])
    pdf.p(
        "**How the feeds were found.** On the Netcams page every camera is an iframe "
        "`api.wetmet.net/widgets/stream/frame.php?uid=...` (WeatherMet WMVision player). In DevTools -> Network the "
        "player requests `playlist.m3u8?wmsAuthSign=...`. This is a **master** playlist with one 1280x720 30 fps H.264 "
        "rendition. It points to `chunks.m3u8`, the **media** playlist of 8-second MPEG-TS segments. The video "
        "element itself only shows a `blob:` URL, which is not portable. The signed token is handed to every visitor "
        "and states `validminutes=30`. My `vsp/hls.py` reloads the public player page to get a fresh token, exactly as "
        "the player does, and nothing bypasses authentication or DRM. Tokens are never written to disk. Each source was "
        "validated with ffprobe and a 4-second decode (`resolve_feeds.py`). "
        "Missing ffprobe bit_rate metadata is shown as *not rep.*, not as zero. The 'declared BW' is the playlist's "
        "BANDWIDTH attribute; 'measured seg.' is bytes x 8 / duration of the newest segment. The Fun Spot camera named "
        "in the assignment (page checked Nov 4) is no longer listed. It keeps a permanent OFFLINE tile with that reason.")

    # ------------------------------------------------------------------ 2. architecture
    pdf.sec("2. Architecture: codec vs. protocol")
    pdf.image_w(FIG / "architecture.png", 7.2)
    pdf.bullets([
        "**Capture (isolated per camera).** One thread follows each camera's live playlist (starting at the live edge), "
        "counts every HTTP body byte (A) and pipes the TS segments into its own FFmpeg process. FFmpeg (`-re`) decodes "
        "H.264, samples 10 fps and scales with aspect-preserving padding, then writes raw BGR24 to a pipe. The reader "
        "reads exactly one frame's byte count. A raw pipe carries decoded pixels; it is not a compressed stream. "
        "Frames go into a capacity-1 latest-frame slot. A watchdog (25 s), exponential reconnect backoff (1-30 s, "
        "jitter) and token refresh keep one stalled feed from freezing the others.",
        "**Codec.** Each selected frame is letterboxed to 320x180 and JPEG-encoded with `cv2.imencode` "
        "(quality q), then decoded with `cv2.imdecode`. JPEG removes *spatial* redundancy (DCT), *irrelevant* "
        "information (quantization and 4:2:0 chroma) and *coding* redundancy (Huffman).",
        "**Protocol (VSP/1, my own format, not a standard).** Each message is a 4-byte big-endian header length, "
        "then a UTF-8 JSON header (version, camera_id, sequence, send_timestamp in monotonic ns, width, height, codec, "
        "payload_bytes, plus quality/policy fields), then exactly payload_bytes bytes. The receiver uses a "
        "receive-exact loop and limits (header <= 16 KiB, payload <= 4 MiB). Control messages are hello, heartbeat "
        "(1 s when a camera has no frame), status (fault/recovery events) and bye. Full specification: PROTOCOL.md.",
        "**Receiver and mosaic.** Decoding, MOG2 motion detection (boxes = CV overlay) and a 10 fps compositor feed "
        "a dynamic grid (4x2 for 8 cameras, 1280x456 with labels). Each tile shows the camera name, "
        "LIVE/REPLAY/STALE/OFFLINE, sequence, update age, fps, kbps, q and the ACTIVE/QUIET policy state. The grid is "
        "piped into one libx264 encoder (C). Tiles shown together were **not** captured synchronously: each camera has "
        "its own HLS clock and segment phase.",
    ])

    # ------------------------------------------------------------------ 3. lectures
    pdf.sec("3. Connection to the lectures")
    pdf.bullets([
        "**Basic_compression slides 4-5:** CR = n1/n2 and R_D = 1 - 1/CR. My 'saving' is exactly R_D. The three "
        "redundancies map to my design as follows: coding (JPEG Huffman), spatial/temporal (DCT; frame-rate policy), "
        "irrelevant information (quantization, downscaling).",
        "**Slides 18-25:** objective fidelity criteria (rms error, MS-SNR) -> my MSE/PSNR. Encoder = mapper -> "
        "quantizer -> symbol encoder; decoder = symbol decoder -> inverse mapper. JPEG's mapper is the colour transform "
        "and DCT, its quantizer is the quality-scaled table (the only irreversible stage), and its symbol coder is "
        "Huffman.",
        "**Slides 62-79:** transform coding packs energy into few DCT coefficients; compression happens at "
        "quantization. Lower q scales up the table, so more high-frequency coefficients become zero, which works like "
        "threshold coding (slides 70-73). The DC term is coded predictively (DPCM, slides 74-79). This is why q "
        "is a codec control and not a 'percent of information kept'.",
        "**Slides 90-96:** H.261/H.264-style video uses I, P and B frames to remove *temporal* redundancy. The FOX "
        "source already does this. My JPEG path is intra-only (every frame acts like an I frame), so I remove temporal "
        "redundancy one level up instead: the adaptive policy skips frames that the motion score says add little "
        "(similar to conditional replenishment). The rate-vs-quality plot is an empirical operational "
        "rate-distortion curve (slide 96).",
        "**Slides 106-108:** baseline JPEG uses 8x8 blocks, a -128 level shift, DCT, quantization, zigzag ordering, "
        "differential DC coding and Huffman categories. This is the exact coder behind cv2.imencode.",
        "**Image compression slides 8-9:** encoder -> bytes -> decoder; lossless vs. lossy. **22-26:** PNG "
        "(filter prediction + DEFLATE) is lossless and far larger for camera frames, so it suits overlays, not video. "
        "**31-42:** JPEG YCbCr 4:2:0, 8x8 DCT, quantization and entropy coding; at low rates it produces blocking and "
        "staircase artifacts (my q30 close-up). MSE/PSNR do not equal perceived quality, so I also report SSIM.",
        "**45-62 (human/semantic compression):** this motivates task-aware choices. My live display always "
        "reconstructs the real observed frames. Nothing is generated. I check task accuracy against hand labels, "
        "because a visually pleasing reconstruction is not proof that the vision task still works.",
    ], size=8.4)

    # ------------------------------------------------------------------ 4. evaluation
    pdf.sec("4. Evaluation on one matched recorded window")
    base = ev.get("baseline", {})
    srcctx = ev.get("fox_source_context", {})
    cpu = env.get("cpu", "?")
    if cpu in ("arm", "arm64") and "macOS" in env.get("platform", ""):
        cpu = "Apple silicon Mac (arm64)"
    mem = f", {env['memory']}" if env.get("memory") else ""
    hw = (f"{cpu}, {env.get('logical_cpus', '?')} logical CPUs{mem}; "
          f"{env.get('platform', '')}; Python {env.get('python', '?')}, OpenCV {env.get('opencv', '?')}, "
          f"NumPy {env.get('numpy', '?')}, {env.get('ffmpeg', '')}")
    pdf.p(
        f"**Setup.** All {len(ev.get('cameras', []))} live cameras were recorded at the same time by "
        f"`record.py` (raw HLS segments, recorded {rec.get('recorded_utc', '?')}). Every configuration then "
        f"processed the identical first {f(ev.get('window_s'), 0)} s: 10 fps from the decoder, 320x180 tiles. "
        f"`evaluate.py` runs the same sender/receiver code frame-exactly for fidelity and CV. `run_experiments.py` "
        f"replays the same window in real time through the real TCP sender/receiver for measured wire bytes, fps, "
        f"drops, latency, CPU and memory. Hardware/software: {hw}.")
    pdf.p(
        f"**Baseline (one, not mixed).** CR and saving use the decoded raw BGR24 tiles at 320x180 and 10 fps (the "
        f"sender's pre-encode frames): {f(base.get('mbps'), 2)} Mbps for all cameras. For context only, the original "
        f"FOX source in the same window was about {f(srcctx.get('mbps'), 2)} Mbps of 1280x720 30 fps H.264, and "
        f"that is what crosses the Internet to my sender (measured point A). Down-sampling to 320x180 and 10 fps is an "
        f"**additional** reduction of sampled information (16x fewer pixels per frame, 3x fewer frames) that the "
        f"JPEG CR does not include. The 2 fps and adaptive rows also discard frames.")
    rows = []
    for name in ["F90", "F60", "F30", "F60_2fps", "A60"]:
        r = cfgs.get(name)
        if not r:
            continue
        s = sr.get(name, {})
        rows.append([name, r["fps"] if isinstance(r["fps"], str) else f"{r['fps']}", r["quality"],
                     f(s.get("sender_to_receiver_mbps", r["mbps"]), 3), f(r["cr_vs_raw10fps"], 1),
                     f(100 * r["saving_vs_raw10fps"], 1, "%"), f(r["overhead_pct"], 1, "%"), f(r["mse"], 1),
                     f(r["psnr_db"], 2), f(r["ssim"], 3), f(r["display_psnr_db"], 2),
                     f(r["cv_precision"], 2), f(r["cv_recall"], 2), f(r["cv_f1"], 2),
                     f(s.get("achieved_fps_mean"), 1), f(s.get("transport_ms_p50"), 2),
                     f(s.get("transport_ms_p95"), 2)])
    pdf.table(["config", "fps", "q", "Mbps (TCP)", "CR", "saving", "ovh", "MSE", "PSNR", "SSIM", "dispPSNR",
               "P", "R", "F1", "fps/cam", "lat p50", "p95"], rows,
              [0.62, 0.62, 0.25, 0.6, 0.38, 0.45, 0.38, 0.4, 0.42, 0.42, 0.52, 0.3, 0.3, 0.3, 0.45, 0.42, 0.37],
              size=6.6)
    ref = ev.get("cv_reference_uncompressed_10fps", {})
    pdf.p(
        f"Mbps = 8 x (payload + VSP/1 header bytes) / elapsed s, counted at the sender socket over the "
        f"{f(next(iter(sr.values()), {}).get('seconds'), 0)}-s TCP replay. CR/saving/ovh/MSE/PSNR/SSIM come from "
        f"the frame-exact run. PSNR/SSIM compare each decoded frame with its own pre-encode frame (same size, same "
        f"timestamp). dispPSNR compares what the tile shows every 0.1 s with the true current frame, so it also "
        f"charges low frame rates for stale content. P/R/F1: 'moving object present' at {ev.get('labels', 0)} "
        f"hand-labelled instants ({ev.get('labels_positive', 0)} positive). The same detector on uncompressed 10 fps "
        f"tiles scores F1 {f(ref.get('f1'))} (P {f(ref.get('precision'))}, R {f(ref.get('recall'))}). Latency = "
        f"sender socket write -> receiver parse on one host, monotonic clock, in ms. Source-to-display latency is "
        f"unknown because HLS segments carry no capture time; the 8-s segments alone add >= 8 s.", size=8.2)
    pdf.image_w(FIG / "rate_vs_quality.png", 7.2,
                "Rate vs. fidelity and vs. task performance (same window, same labels). Log x-axis.")
    resp = []
    for name in ["F90", "F60", "F30", "F60_2fps", "A60"]:
        s = sr.get(name)
        if s:
            resp.append([name, f(s["achieved_fps_mean"], 2), f(s["achieved_fps_min"], 2), s["frames_decoded"],
                         s["decoder_slot_dropped"], s["tx_obsolete_discarded"], s["sequence_gaps"],
                         f(s["decode_to_display_ms_p50"], 0), f(s["decode_to_display_ms_p95"], 0),
                         f(s["sender_cpu_pct_one_core"], 0, "%"), f(s["receiver_cpu_pct_one_core"], 0, "%"),
                         f(s["sender_peak_rss_mb"], 0), f(s["receiver_peak_rss_mb"], 0)])
    if resp:
        pdf.p("**Responsiveness (real-time TCP replay of the same window).**", size=8.6)
        pdf.table(["config", "fps mean", "fps min", "decoded", "slot drops", "tx obsolete", "seq gaps",
                   "dec->disp p50 ms", "p95", "sender CPU", "recv CPU", "sender MB", "recv MB"], resp,
                  [0.62, 0.5, 0.45, 0.5, 0.52, 0.56, 0.5, 0.85, 0.4, 0.58, 0.55, 0.55, 0.5], size=6.6)
        pdf.p("CPU is % of one core including FFmpeg children; MB is peak RSS of the Python process. 'slot drops' "
              "are decoded frames overwritten before the sender used them (bursty HLS delivery). 'tx obsolete' are "
              "encoded frames replaced before the link took them. Sequence gaps on TCP equal sender-side "
              "discards. Nothing is lost in transit.", size=8.0)
    pdf.p("**4.1 Adaptive policy: what happened and why.**", size=8.8)
    cc = cal.get("cameras", {})
    sim_changes = sum(v["simulated_changes"] for v in cc.values())
    busy = [k for k, v in cc.items() if v["simulated_active_fraction"] >= 0.75]
    quiet = [k for k, v in cc.items() if v["simulated_active_fraction"] == 0]
    pdf.p(
        f"The policy was meant to send 2 fps while quiet and 10 fps during activity (on if score >= 0.004, off after "
        f"3 s below 0.002). On the real footage it made **{a60.get('policy_changes', 0)} changes**, in the evaluation "
        f"and in the live demo alike. Its score counted pixels of a **160x90** thumbnail that changed by more than "
        f"**18** grey levels in **0.1 s**. In these wide sunset views the moving objects are distant cars, a crane "
        f"and an aircraft, only a few pixels in size. In 0.1 s they barely change a 160x90 pixel, so the score stayed "
        f"near 0 (99th percentile <= 0.0006) and the policy never left QUIET. As a result A60 equals F60_2fps plus the "
        f"q90 refreshes: 5% more bytes, slightly higher PSNR (refresh frames), and identical CV results. The thresholds "
        f"were chosen before any real data existed, and this experiment shows that the trigger has to be calibrated "
        f"on the target cameras.")
    if cc:
        pdf.p(
            f"**Offline calibration on the same recording** (results/adaptive_calibration.json, not re-run through "
            f"the pipeline). I changed the score to use 640x360 pixels, a 0.5-s difference and a 10-level threshold, "
            f"and set on/off to 0.002/0.001. The 95th-percentile score then ranges from "
            f"{min(v['score_p95'] for v in cc.values()):.4f} to {max(v['score_p95'] for v in cc.values()):.4f}, and "
            f"the simulated policy switches {sim_changes} times. It stays QUIET on {', '.join(quiet) or 'none'}, but "
            f"it is ACTIVE >= 75% of the time on {', '.join(busy) or 'none'} (likely haze/heat "
            f"shimmer, the moving crane at the stadium and changing sunset light). The rate saving of a correctly triggered policy would therefore be much smaller than the "
            f"5x of fixed 2 fps on these cameras. Without object-level gating, global lighting change dominates a "
            f"pixel-difference trigger.", size=8.4)
    pdf.image_w(FIG / "adaptive_timeline.png", 5.6,
                "Shipped policy on three cameras: sender score vs. the on/off thresholds. The score never reached "
                "'on', so no ACTIVE period occurred (0 changes, results/adaptive_policy_changes_eval.csv).")
    pdf.image_w(FIG / "artifacts_closeup.png", 6.0, "Close-ups of JPEG artifacts at q90/q60/q30 on the same frame.")

    # ------------------------------------------------------------------ 5. failure test
    pdf.sec("5. Controlled failure and recovery test (demo run)")
    if demo_s:
        evs = demo_s.get("events", [])
        lines = [f"t={e['t_s']:.1f} s  {e['camera_id']}: {e['event']}" for e in evs
                 if "FAULT" in e["event"] or "lost" in e["event"] or "recovered" in e["event"]
                 or "re-established" in e["event"]]
        pdf.p(
            f"The {f(demo_s.get('elapsed_s'), 0)}-s demo run ({demo_s.get('mode')} source, adaptive q"
            f"{demo_s.get('quality')}) cut one camera's FOX feed and later the sender-receiver TCP link on purpose. "
            f"Event log from sender_summary.json:")
        pdf.bullets(lines[:10], size=8.0)
        pdf.p(
            f"Other cameras kept updating during the camera outage (isolated workers). During the link cut every "
            f"tile went STALE, the header showed 'link down', and the sender discarded queued frames as obsolete and "
            f"reconnected with backoff ({demo_s.get('link_reconnects', 0)} link reconnect(s); the receiver accepted "
            f"{demo_r.get('connections', '?')} connections). Demo traffic: FOX -> sender "
            f"{f(demo_s.get('fox_ingest_mbps_total'), 2)} Mbps, sender -> receiver {f(demo_s.get('tx_mbps'), 3)} Mbps. "
            f"Mosaic: {mosaic_probe.get('summary', 'see README')}.")
        frames = jload(FIG / "demo_frames.json", [])
        for fr in frames[1:3]:
            pdf.image_w(FIG / fr["file"], 5.4, fr["title"])
    else:
        pdf.p("Demo run not found (run make_demo.py).")

    # ------------------------------------------------------------------ 6. discussion
    pdf.sec("6. What I would deploy, where aggressive compression fails, limitations")
    f30, f90 = cfgs.get("F30", {}), cfgs.get("F90", {})
    f2 = cfgs.get("F60_2fps", {})
    ref = ev.get("cv_reference_uncompressed_10fps", {})
    pdf.p(
        f"**What I would deploy.** JPEG q60 at 2 fps with the periodic q90 refresh, i.e. the configuration A60 "
        f"actually ran: {f(a60.get('mbps'), 3)} Mbps for all cameras ({f(a60.get('cr_vs_raw10fps'), 0)}:1 vs. raw "
        f"tiles), PSNR {f(a60.get('psnr_db'), 1)} dB and SSIM {f(a60.get('ssim'), 3)}, plus the recalibrated trigger "
        f"from 4.1 to raise busy cameras to 10 fps. Its motion F1 ({f(a60.get('cv_f1'))}) is within one or two "
        f"labels of every 10-fps configuration (F1 {f(min(f60.get('cv_f1', 0), f30.get('cv_f1', 0), f90.get('cv_f1', 0)))}-"
        f"{f(max(f60.get('cv_f1', 0), f30.get('cv_f1', 0), f90.get('cv_f1', 0)))}). With "
        f"{ev.get('labels', 0)} labels, a difference of one label moves F1 by about 0.05, so those differences are "
        f"noise. The detector on uncompressed tiles scores the same (F1 {f(ref.get('f1'))}), so here compression is "
        f"not what limits the vision task.")
    pdf.p(
        f"**Where aggressive compression fails.** At q30 the fidelity loss is clear: PSNR "
        f"{f(f30.get('psnr_db'), 1)} dB vs. {f(f90.get('psnr_db'), 1)} dB at q90, and SSIM {f(f30.get('ssim'), 3)} vs. "
        f"{f(f90.get('ssim'), 3)}. The close-up shows 8x8 blocking, ringing on building edges, and fine detail such as "
        f"windows, distant cars and the aircraft merging into flat blocks. q30 saves only "
        f"{f(100 * (1 - f30.get('mbps', 0) / f60.get('mbps', 1)), 0)}% over q60, because a 320x180 tile is already small "
        f"and the fixed JPEG/protocol overhead per frame weighs more. Its slightly higher F1 here "
        f"({f(f30.get('cv_f1'))}) is within label noise and is not evidence that q30 helps: a detector looking for "
        f"objects only a few pixels wide cannot gain from losing them. Dropping frames is the other aggressive "
        f"lever. At 2 fps, display PSNR ({f(f2.get('display_psnr_db'), 2)} dB) stays close to per-frame PSNR only "
        f"because these scenes are nearly static. Any event shorter than 0.5 s, for example a fast car crossing a "
        f"320-px tile, can fall entirely between samples.", size=8.6)
    pdf.bullets([
        f"**CV sensitivity:** MOG2 with a 10-s background flagged the sunset airport views (haze over the runways, "
        f"changing light) as moving most of the time: {ref.get('fp', 0)} false positives against "
        f"{ref.get('tp', 0)} true positives on uncompressed tiles. It also missed most few-pixel targets, such as "
        f"the Rome aircraft and distant King & Queen traffic (recall {f(ref.get('recall'))}). Camera pan/zoom, "
        f"auto-exposure, rain, headlights and compression flicker at low q cause further false alarms. A 1-s frame "
        f"difference that matches the labelling question, or a small object detector on a larger tile, would suit "
        f"this task better.",
        "**Labels:** 6 sampled instants per camera, labelled by me on the original recording. Half were drawn "
        "where the reference detector fired, to balance the classes. That is a small sample and it favours detectable "
        "events, so P/R are indicative, not a benchmark.",
        "**Bandwidth:** reducing size at the sender does not reduce what I download from FOX (point A is roughly "
        "1 Mbps per camera). The JSON header costs about 300 bytes per frame. A binary header would remove most of "
        "that overhead.",
        "**Timing:** all latencies are local monotonic measurements on one host. Tiles are not synchronised across "
        "cameras, and source-to-display latency is unknown.",
        "**Use of footage:** recordings, the mosaic and the demo are for the course submission only and are "
        "git-ignored. The public code contains only page references and player ids, never tokens or footage.",
    ], size=8.3)

    pdf.sec("References")
    pdf.bullets([
        "Basic_compression.pdf (module lecture), slides 4-5, 18-25, 62-79, 90-96, 106-108.",
        "I. Fischer-Hwang, *EE 376A Lecture 17: Image compression*, Stanford, 2019 (Image compression.pdf), slides 8-9, "
        "22-26, 31-42, 45-62.",
        "Z. Wang et al., Image quality assessment: from error visibility to structural similarity, IEEE TIP 13(4), 2004.",
        "Z. Zivkovic, Improved adaptive Gaussian mixture model for background subtraction, ICPR 2004 (OpenCV MOG2).",
        "ITU-T T.81 / ISO/IEC 10918-1 (JPEG); RFC 8216 (HTTP Live Streaming).",
        "FOX 5 Atlanta Netcams, https://www.fox5atlanta.com/netcams; OpenCV VideoCapture, FFmpeg ffprobe and filter "
        "documentation; Chrome DevTools Network reference.",
    ], size=8.0)
    pdf.output(str(OUT))
    print(f"wrote {OUT} ({pdf.page_no()} pages)")


if __name__ == "__main__":
    main()
