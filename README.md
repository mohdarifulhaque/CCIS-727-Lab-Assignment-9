# Lab Assignment 9: One compact video from the FOX 5 Atlanta cameras
**Ariful Haque, CCIS 727 Intro to Computer Vision**

This lab builds a small vision streaming protocol. `sender.py` acquires every FOX 5 Atlanta Netcams feed through the
page's own HLS player and compresses each camera into a 320×180 JPEG tile stream. It sends the tiles over my framed
TCP protocol **VSP/1**. `receiver.py` parses and decodes the stream, runs background-subtraction motion detection,
and composes all cameras into **one** labeled mosaic that is encoded as a single H.264 video (`mosaic.mp4`).
The experiments measure the rate, fidelity, motion-detection accuracy and responsiveness of fixed vs. adaptive
policies on one matched recorded window.

> Codec vs. protocol: JPEG (`cv2.imencode`/`cv2.imdecode`) compresses **pixels**. VSP/1 (`vsp/protocol.py`,
> specified in `PROTOCOL.md`) only **packages and transports** those bytes. VSP/1 is my own application format, not
> an industry standard.

## Contents
| Path | Purpose |
|---|---|
| `sender.py` | FOX feeds → per-camera capture workers → motion score + fixed/adaptive policy → letterbox + JPEG → VSP/1 over TCP. Supports fault injection. |
| `receiver.py` | VSP/1 server: receive-exact parsing and validation → JPEG decode → MOG2 motion overlay → labeled tile grid → one `libx264` mosaic MP4 (+ optional live window `--show`). |
| `vsp/protocol.py` | VSP/1 framing: 4-byte length + JSON header + payload; limits; `recv_exact`. |
| `vsp/hls.py` | Normal-player HLS acquisition: player page → master → media playlist → segments; byte counting; token refresh. |
| `vsp/capture.py` | One capture worker per camera: FFmpeg decode to a raw BGR pipe, latest-frame slot, watchdog, reconnect backoff, controlled outage. |
| `vsp/imaging.py` | Letterbox, JPEG codec path, MSE/PSNR/SSIM, MOG2 motion detector, fixed and adaptive policies. |
| `resolve_feeds.py` | Camera inventory + validation (ffprobe, playlist advancing, 4-s decode) → `results/inventory.csv/json`. |
| `record.py` | Records one matched window of all live cameras (raw HLS segments) for fair comparisons. Course use only. |
| `evaluate.py` | Frame-exact evaluation of 5 configurations on that window → `results/results.csv`, `eval_results.json`. |
| `make_label_sheets.py`, `label_tool.py` | Pick ≥ 30 instants and label them manually → `labels/labels.csv`. |
| `run_experiments.py` | Real-time TCP replay of every configuration → `results/streaming_runs.csv` (wire bytes, fps, drops, latency, CPU, memory). |
| `make_demo.py` | Scripted live run with controlled camera and link faults → `demo.mp4` (2–3 min) and `mosaic.mp4` (30-s sample). |
| `make_figures.py`, `make_report.py` | Figures and `report.pdf`. All numbers are read from the result files. |
| `run_all.sh` | Runs every step above in order. |
| `make_submission_zip.sh` | Builds the Canvas ZIP and refuses to run if labels are missing or a signed token leaked into a file. |
| `config/config.example.json` | Configuration template: tile size, rates, thresholds, cameras (public player ids, no tokens). Copy it to `config/config.json` to change settings. |
| `PROTOCOL.md` | VSP/1 specification: framing, fields, clocks, limits, message types, flow control, failure handling. |
| `results/inventory_browser_2026-12-11.json` | The first inventory, taken in a browser on 2026-12-11. |

## Setup (macOS or Linux)
```bash
brew install ffmpeg                  # or: sudo apt install ffmpeg
cd Assignment9
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # numpy, opencv-python, matplotlib, fpdf2
```
The machine must be able to reach `www.fox5atlanta.com`, `api.wetmet.net` and `wmso-us-ea1.wetmet.net` (HTTPS).

## Run everything (≈ 20–25 min, one manual labelling step)
```bash
bash run_all.sh
```
Step 5 opens a window for labelling: press `1` if a real object moves between the two frames, `0` if not.

## Run the live system by hand
```bash
python resolve_feeds.py                                   # inventory + ffprobe validation
python receiver.py --show --duration 300 --out mosaic_live.mp4      # terminal 1 (listens on 127.0.0.1:9727)
python sender.py --mode live --policy adaptive --quality 60 --duration 290   # terminal 2
# fixed policy:          python sender.py --mode live --policy fixed --fps 10 --quality 30
# controlled failures:   add  --fault-camera kingqueen:40:25  --fault-link 100:8
# labeled replay:        python sender.py --mode replay        (tiles say REPLAY)
```
Stop with Ctrl-C at any time. Each run writes logs to `runs/<run-name>/`:
`sender_messages.csv`, `receiver_messages.csv`, `policy_changes.csv` and both `*_summary.json` files.

## Access instructions: how the feeds were found and validated
1. I opened https://www.fox5atlanta.com/netcams and inventoried the camera headings. On 2026-12-11 the page lists
   seven cameras: 101 Marietta, Mercedes-Benz Stadium, CDC, Aerotropolis/Hartsfield-Jackson Airport,
   DeKalb Peachtree Airport, King & Queen Buildings and Rome. **Fun Spot**, which the Nov 4 list in the
   assignment includes, is no longer listed. It keeps a labeled OFFLINE tile with that reason.
2. Each camera player is an iframe: `https://api.wetmet.net/widgets/stream/frame.php?uid=<id>` (WeatherMet
   WMVision). In DevTools → Network (Media, Fetch/XHR, filter `m3u8`), starting the player requests
   `https://wmso-us-ea1.wetmet.net/live/<stream>/playlist.m3u8?wmsAuthSign=…`. That is the camera's request, not an
   ad. The `<video>` element itself only shows a `blob:` URL, which is not portable.
3. `playlist.m3u8` is a **master** playlist with a single rendition (1280×720, 30 fps, H.264). It points to
   `chunks.m3u8`, the **media** playlist of ~8-s MPEG-TS segments. `choose_rendition()` takes the
   lowest-bandwidth rendition with ≥ 360 lines (with one rendition, that one).
4. The `wmsAuthSign` token is issued to every visitor of the public page and expires after 30 minutes. My code
   gets a fresh one by loading the same player page again, as the player does when it reloads. There is no DRM or
   login, and nothing is bypassed. Tokens exist only in memory and are never written to a file.
   For a manual check:
   ```bash
   export STREAM_URL="$(python resolve_feeds.py --print-url marietta101)"   # valid for 30 min, never commit
   ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,avg_frame_rate,bit_rate -of json "$STREAM_URL"
   ffplay "$STREAM_URL"
   ```
5. `resolve_feeds.py` checks every camera. It loads the player, reads master and media playlists, checks that the
   media sequence advances, then runs ffprobe and a 4-s decode. It writes camera, source page, access time,
   live/offline/inaccessible status, codec, size, frame rate and bit-rate fields. A missing ffprobe `bit_rate` is
   reported as *not reported*, never as 0.

## Footage policy
The FOX footage is used only for this course demonstration. `recordings/`, `runs/`, every `*.mp4`, thumbnails,
labelling sheets and `report.pdf` are listed in `.gitignore`, so the public repository holds code and
configuration only. The Canvas ZIP contains the short `mosaic.mp4` sample. `demo.mp4` is uploaded to Canvas
separately and is not published anywhere.

## Results
See `report.pdf` (3–5 pages) and the CSV files in `results/`:
`inventory.csv`, `results.csv` (rate / CR / saving / MSE / PSNR / SSIM / display PSNR / precision / recall / F1 per
configuration), `results_per_camera.csv`, `streaming_runs.csv` (measured TCP bytes, fps, drops, latency, CPU,
memory), `adaptive_policy_changes_eval.csv`, `mosaic_probe.json` and `environment.json`.

## Repository
git@github.com-mohdarifulhaque:mohdarifulhaque/CCIS-727-Lab-Assignment-9.git
(GitHub: https://github.com/mohdarifulhaque/CCIS-727-Lab-Assignment-9)
