#!/usr/bin/env bash
# Builds the Canvas ZIP. Contains code, config template, docs, results CSV/JSON, figures, labels,
# report.pdf and the short mosaic.mp4 sample. Recordings and demo.mp4 are NOT included
# (demo.mp4 is uploaded to Canvas separately; footage is never published).
set -euo pipefail
cd "$(dirname "$0")"
ZIP=Lab9_Ariful_Haque_FOX5_Mosaic.zip

for f in report.pdf mosaic.mp4 results/results.csv results/inventory.csv results/streaming_runs.csv labels/labels.csv; do
  [ -f "$f" ] || { echo "missing $f: run the pipeline first (run_all.sh)"; exit 1; }
done
n=$(($(wc -l < labels/labels.csv) - 1))
[ "$n" -ge 30 ] || { echo "only $n labels; at least 30 are required"; exit 1; }
if grep -rlE "wmsAuthSign=[A-Za-z0-9+/]{8}" --include='*.json' --include='*.csv' --include='*.py' --include='*.md' . 2>/dev/null \
     | grep -v '^./.venv' | grep -v '^./runs' | grep -v '^./recordings' ; then
  echo "a signed token was found in the files above; remove it before submitting"; exit 1
fi
rm -f "$ZIP"
zip -r -q "$ZIP" README.md PROTOCOL.md requirements.txt .env.example .gitignore run_all.sh make_submission_zip.sh \
    sender.py receiver.py resolve_feeds.py record.py evaluate.py run_experiments.py make_label_sheets.py \
    label_tool.py make_demo.py make_figures.py make_report.py vsp config/config.example.json \
    report.pdf mosaic.mp4 results labels \
    -x '*.DS_Store' -x '*__pycache__*' -x 'results/closeup_raw/*' -x 'labels/sheets/*'
echo "wrote $ZIP ($(du -h "$ZIP" | cut -f1))"
unzip -l "$ZIP" | tail -3
