"""Full pipeline: photo -> coins -> denominations -> total in EGP."""
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from .classify import (background_b, classify, colour_features, metal_labels, scale_from_bimetal,
                       scale_from_ratios)
from .detect import find_card, find_coins


@dataclass
class Found:
    x: float
    y: float
    r_px: float
    diameter_mm: float
    coin: object
    centre_db: float
    ring_db: float


@dataclass
class Result:
    coins: list
    total: float
    counts: dict
    scale_source: str               # card | bimetal coin | size ratios | given
    px_per_mm: float | None
    card: np.ndarray | None = None
    debug: dict = field(default_factory=dict)


def count(img, use_card=True, use_colour=True, refine=True, px_per_mm=None, work_max=1600):
    s = min(1.0, work_max / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    card, ppm, src = None, None, "none"
    if px_per_mm:
        ppm, src = px_per_mm * s, "given"
    elif use_card:
        card, ppm = find_card(small)
        if ppm:
            src = "card"
    circles = find_coins(small, ppm=ppm, card=card, refine=refine)

    def colours(circs):
        bg = background_b(small, circs)
        f = [colour_features(small, cx, cy, r) for cx, cy, r, _ in circs]
        return f, (metal_labels(f, bg) if use_colour else [(None, None)] * len(f))

    feats, labels = colours(circles)
    if ppm is None and use_colour:
        ppm = scale_from_bimetal(circles, labels)
        if ppm:  # re-detect with the tight radius range now that the scale is known
            src = "bimetal coin"
            circles = find_coins(small, ppm=ppm, refine=refine)
            feats, labels = colours(circles)
            # one badly measured pound would shift every coin: let all coins vote near it
            ppm = scale_from_ratios(circles, labels, around=ppm)
    if ppm is None:
        ppm = scale_from_ratios(circles, labels)
        src = "size ratios"
    found = []
    for (cx, cy, r, _), (cb, rb), (cg, rg) in zip(circles, feats, labels):
        d = 2 * r / ppm if ppm else 0
        coin, _ = classify(d, cg, rg, use_colour=use_colour)
        found.append(Found(cx / s, cy / s, r / s, d, coin, cb, rb))
    counts = Counter(f.coin.name for f in found)
    total = round(sum(f.coin.value for f in found), 2)
    return Result(found, total, dict(counts), src, ppm / s if ppm else None,
                  None if card is None else card / s)


COLOURS = {"25 pt": (255, 150, 40), "50 pt": (0, 200, 255), "1 EGP": (0, 140, 255), "50 pt (2005)": (0, 255, 255)}


def draw(img, res: Result):
    out = img.copy()
    t = max(2, img.shape[1] // 500)
    fs = max(0.5, img.shape[1] / 1600)
    if res.card is not None:
        cv2.polylines(out, [res.card.astype(np.int32)], True, (255, 0, 255), t, cv2.LINE_AA)
        cv2.putText(out, "reference card", tuple(res.card[1].astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 0, 255), t, cv2.LINE_AA)
    for f in res.coins:
        c = COLOURS.get(f.coin.name, (0, 255, 0))
        cv2.circle(out, (int(f.x), int(f.y)), int(f.r_px), c, t, cv2.LINE_AA)
        label = f.coin.name
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        org = (int(f.x - tw / 2), int(f.y + th / 2))
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t + 3, cv2.LINE_AA)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    txt = f"{len(res.coins)} coins = {res.total:.2f} EGP"
    cv2.rectangle(out, (0, 0), (int(len(txt) * 22 * fs) + 20, int(50 * fs) + 10), (0, 0, 0), -1)
    cv2.putText(out, txt, (10, int(42 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * fs, (255, 255, 255), t, cv2.LINE_AA)
    return out
