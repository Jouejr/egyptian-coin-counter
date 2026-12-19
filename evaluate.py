"""Score the counter on photos with known answers.

For each photo: match found coins to true coins (centre within half a radius),
then report detection precision/recall, centre and diameter error in mm,
denomination accuracy, the scale error and how often the TOTAL is exactly right.
Ablations switch off one part at a time to show what each part is worth.

    python evaluate.py synthetic/            # full table + ablations
    python evaluate.py synthetic/ --quick    # full pipeline only
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from coins.count import count
from coins.spec import COINS

VALUE = {c.name: c.value for c in COINS}
DIAM = {c.name: c.diameter for c in COINS}


def match(found, truth):
    """Greedy nearest match; returns list of (found_i, truth_j)."""
    pairs, used = [], set()
    cand = []
    for i, f in enumerate(found):
        for j, (tx, ty, tr, _) in enumerate(truth):
            d = np.hypot(f.x - tx, f.y - ty)
            if d < 0.5 * tr:
                cand.append((d, i, j))
    taken_i = set()
    for d, i, j in sorted(cand):
        if i in taken_i or j in used:
            continue
        pairs.append((i, j))
        taken_i.add(i)
        used.add(j)
    return pairs


def run(folder, **kw):
    s = dict(tp=0, fp=0, fn=0, right=0, photos=0, exact=0, centre=[], dmm=[], scale=[], abs_total=[],
             src={}, confusion={})
    for jp in sorted(Path(folder).glob("*.json")):
        gt = json.loads(jp.read_text())
        img = cv2.imread(str(jp.with_suffix(".jpg")))
        res = count(img, **kw)
        truth = gt["coins"]
        pairs = match(res.coins, truth)
        s["tp"] += len(pairs)
        s["fp"] += len(res.coins) - len(pairs)
        s["fn"] += len(truth) - len(pairs)
        for i, j in pairs:
            f, t = res.coins[i], truth[j]
            s["centre"].append(np.hypot(f.x - t[0], f.y - t[1]) / gt["px_per_mm"])
            s["dmm"].append(2 * f.r_px / gt["px_per_mm"] - DIAM[t[3]])
            s["right"] += f.coin.name == t[3]
            key = (t[3], f.coin.name)
            s["confusion"][key] = s["confusion"].get(key, 0) + 1
        s["photos"] += 1
        s["exact"] += abs(res.total - gt["total"]) < 1e-6
        s["abs_total"].append(abs(res.total - gt["total"]))
        if res.px_per_mm:
            s["scale"].append(abs(res.px_per_mm / gt["px_per_mm"] - 1) * 100)
        s["src"][res.scale_source] = s["src"].get(res.scale_source, 0) + 1
    return s


def summary(name, s):
    p = s["tp"] / max(1, s["tp"] + s["fp"])
    r = s["tp"] / max(1, s["tp"] + s["fn"])
    acc = s["right"] / max(1, s["tp"])
    return (f"| {name} | {100 * p:.1f}% | {100 * r:.1f}% | {np.median(np.abs(s['dmm'])):.2f} | "
            f"{np.median(s['scale']):.2f}% | {100 * acc:.1f}% | {s['exact']}/{s['photos']} | "
            f"{np.mean(s['abs_total']):.2f} |")


HEAD = ("| Setting | Precision | Recall | Median diameter error (mm) | Median scale error | "
        "Denomination correct | Exact total | Mean total error (EGP) |\n|---|---|---|---|---|---|---|---|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    runs = [("Full pipeline", {})]
    if not a.quick:
        runs += [("No radius refinement", dict(refine=False)),
                 ("No colour check", dict(use_colour=False)),
                 ("No card (self-calibrating)", dict(use_card=False))]
    print(HEAD)
    full = None
    for name, kw in runs:
        s = run(a.folder, **kw)
        full = full or s
        print(summary(name, s))
    print("\nScale source used (full pipeline):", full["src"])
    print("\nConfusion (true -> predicted), full pipeline:")
    for (t, p), n in sorted(full["confusion"].items()):
        print(f"  {t:>13} -> {p:<13} {n}")


if __name__ == "__main__":
    main()
