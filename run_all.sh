#!/usr/bin/env bash
# Full Lab 9 pipeline on a laptop that can reach the FOX 5 / WMVision hosts (about 20-25 min).
# Each step can also be run on its own; see README.md.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi
PY=.venv/bin/python
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo "Install FFmpeg first (brew install ffmpeg)"; exit 1; }

step() { echo; echo "==== $* ===="; }

step "1/9 inventory + ffprobe validation of every camera (~2 min)"
$PY resolve_feeds.py

step "2/9 record one matched window of all live cameras (~80 s)"
$PY record.py --seconds 72

step "3/9 first evaluation pass (builds the reference detector cache)"
$PY evaluate.py --window 60

step "4/9 sample instants to label"
$PY make_label_sheets.py --per-camera 6

step "5/9 MANUAL LABELLING: a window opens; press 1 (moving object) or 0 (none) for each pair"
$PY label_tool.py --labeler "Ariful Haque"

step "6/9 final evaluation with labels"
$PY evaluate.py --window 60

step "7/9 real-time TCP runs of every configuration on the same window (~6 min)"
$PY run_experiments.py --seconds 60

step "8/9 live demo with controlled camera + link faults -> demo.mp4, mosaic.mp4 (~3 min)"
$PY make_demo.py --mode live

step "9/9 figures, report.pdf, submission ZIP"
$PY make_figures.py
$PY make_report.py
bash make_submission_zip.sh
