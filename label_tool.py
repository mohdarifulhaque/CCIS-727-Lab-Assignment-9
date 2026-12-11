#!/usr/bin/env python3
"""Manual labelling of the sampled instants (the ground truth for the CV-utility metric).

Shows, for each sample in labels/labels_template.csv, the frame 1 s BEFORE (left) and the frame AT
the instant (right) from the ORIGINAL recording (not the compressed versions), so the labels do
not depend on any configuration being compared.

Question: "Is a real object (vehicle, aircraft, person, boat, ...) moving in the view between the
two frames?"   1 = yes   0 = no  (camera pan/zoom, lighting, rain, trees/flags, noise = 0)

Keys:  1 / 0  label and go on     b  back one     s  skip     q  save and quit (resume later)

    python label_tool.py --labeler "Ariful Haque"        # -> labels/labels.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from make_label_sheets import grab

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "labels"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeler", default="Ariful Haque")
    ap.add_argument("--recordings", default=str(ROOT / "recordings"))
    a = ap.parse_args(argv)
    with open(LAB / "labels_template.csv") as f:
        rows = list(csv.DictReader(f))
    out_path = LAB / "labels.csv"
    done = {}
    if out_path.exists():
        with open(out_path) as f:
            done = {r["sample_id"]: r for r in csv.DictReader(f) if r.get("moving_object") in ("0", "1")}
    k, back = 0, False
    while 0 <= k < len(rows):
        r = rows[k]
        if r["sample_id"] in done and not back:
            k += 1
            continue
        back = False
        path = Path(a.recordings) / f"{r['camera_id']}.ts"
        t = float(r["t_s"])
        img = np.hstack([grab(path, t - 1.0, (640, 360)), np.full((360, 10, 3), 255, np.uint8),
                         grab(path, t, (640, 360))])
        bar = np.full((60, img.shape[1], 3), 30, np.uint8)
        prev = done.get(r["sample_id"], {}).get("moving_object", "-")
        cv2.putText(bar, f"#{r['sample_id']} ({k + 1}/{len(rows)})  {r['camera_id']}  t={t:.1f}s   left: t-1s | right: t"
                         f"   current label: {prev}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(bar, "Real object moving?  1 = yes   0 = no   b = back   s = skip   q = save+quit", (8, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1)
        cv2.imshow("label", np.vstack([bar, img]))
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("1"), ord("0")):
            done[r["sample_id"]] = dict(r, moving_object=chr(key), labeler=a.labeler)
            k += 1
        elif key == ord("b"):
            k = max(0, k - 1)
            back = True
        elif key == ord("s"):
            k += 1
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "camera_id", "t_s", "moving_object", "what", "labeler"])
        w.writeheader()
        for r in rows:
            if r["sample_id"] in done:
                w.writerow({k2: done[r["sample_id"]].get(k2, "") for k2 in w.fieldnames})
    n = len(done)
    pos = sum(v["moving_object"] == "1" for v in done.values())
    print(f"{n}/{len(rows)} labelled ({pos} positive) -> {out_path}")
    if n < 30:
        print("WARNING: the assignment needs at least 30 labelled instants; run again to continue.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
