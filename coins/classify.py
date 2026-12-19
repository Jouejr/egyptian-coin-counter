"""Denomination from size + colour, and the scale when there is no card.

Colour (the stretch goal): in CIE Lab, the b* channel measures yellow vs
blue. Brass is clearly yellow, nickel is not. We compare the coin's centre
disc (r < 0.5 R) and outer ring (0.76-0.9 R). A coin's centre vs its own
ring, and coins vs each other, are compared rather than fixed thresholds,
so a warm room light doesn't turn every coin "gold".
"""
import cv2
import numpy as np

from .spec import COINS


def colour_features(img, cx, cy, r, bg_b=0.0):
    """Median b* (yellowness) of the centre disc and of the outer ring of one coin."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h, w = img.shape[:2]
    x0, x1 = int(max(0, cx - r)), int(min(w, cx + r + 1))
    y0, y1 = int(max(0, cy - r)), int(min(h, cy + r + 1))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    b = lab[y0:y1, x0:x1, 2].astype(np.float32) - 128
    centre = b[d < 0.5 * r]
    ring = b[(d > 0.76 * r) & (d < 0.9 * r)]
    if centre.size == 0 or ring.size == 0:
        return 0.0, 0.0
    return float(np.median(centre)), float(np.median(ring))


def background_b(img, circles):
    """Median b* of the image outside all coins (the table/paper colour)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = np.ones(img.shape[:2], np.uint8)
    for cx, cy, r, *_ in circles:
        cv2.circle(mask, (int(cx), int(cy)), int(r * 1.15), 0, -1)
    b = lab[..., 2][mask > 0].astype(np.float32) - 128
    return float(np.median(b)) if b.size else 0.0


def is_bimetal(cb, rb, margin=8.0):
    """Centre clearly yellower than its own ring. Compared WITHIN one coin, so the
    colour of the room light cancels out."""
    return cb - rb > margin


def metal_labels(feats, bg_b=0.0, min_gap=10.0, fallback=12.0):
    """Decide gold/silver for each coin's centre and ring, all coins together.

    1. A bimetallic coin is its own reference: its centre is brass, its ring nickel.
    2. Otherwise split all coins' yellowness into two groups (largest gap); if the two
       groups are far apart, the yellower one is brass.
    3. If every coin looks alike, compare with the table colour (weakest test).
    Returns a list of (centre_is_gold, ring_is_gold)."""
    if not feats:
        return []
    bi = [is_bimetal(cb, rb) for cb, rb in feats]
    if any(bi):
        g = np.median([cb for (cb, rb), k in zip(feats, bi) if k])
        sv = np.median([rb for (cb, rb), k in zip(feats, bi) if k])
        thr = (g + sv) / 2
    else:
        m = np.sort([(cb + rb) / 2 for cb, rb in feats])
        gaps = np.diff(m)
        if len(m) >= 2 and gaps.max() > min_gap:
            i = int(gaps.argmax())
            thr = (m[i] + m[i + 1]) / 2
        else:
            thr = bg_b + fallback
    out = []
    for (cb, rb), k in zip(feats, bi):
        if k:
            out.append((True, False))
        else:
            gold = (cb + rb) / 2 > thr
            out.append((gold, gold))
    return out


def classify(diam_mm, centre_gold=None, ring_gold=None, use_colour=True):
    """Score every coin type: size error (mm) plus 4 per colour mismatch. Returns (Coin, score).
    A colour mismatch costs more than the 2 mm between neighbouring sizes, because the
    two-metal look is a stronger clue than a size that a shadow or a worn rim can shift."""
    best, best_s = None, 1e9
    for c in COINS:
        s = abs(diam_mm - c.diameter)
        if use_colour and centre_gold is not None:
            s += 4.0 * ((centre_gold != (c.centre == "gold")) + (ring_gold != (c.ring == "gold")))
        if s < best_s:
            best, best_s = c, s
    if (not use_colour or centre_gold is None) and best.diameter == 25.0:
        best = COINS[2]                                  # without colour, a 25 mm coin is assumed to be 1 EGP
    return best, best_s


def scale_from_bimetal(circles, labels):
    """No card? A bimetallic coin (gold centre, silver ring) can only be the 25 mm pound."""
    rs = [c[2] for c, (cg, rg) in zip(circles, labels) if cg and not rg]
    if not rs:
        return None
    return 2 * float(np.median(rs)) / 25.0


def scale_from_ratios(circles, labels, around=None, span=0.12):
    """Choose px/mm so diameters + colours best fit the known coins (1-D search).
    With `around`, only a +-12 % window around a first estimate is searched: this checks a
    scale taken from one or two pound coins against every coin in the photo."""
    ds = np.array([2 * c[2] for c in circles])
    if len(ds) == 0:
        return None
    best, best_cost = None, 1e18
    grid = (np.linspace(around * (1 - span), around * (1 + span), 241) if around
            else np.linspace(ds.min() / 26, ds.max() / 20, 400))
    for ppm in grid:
        cost = sum(classify(d / ppm, cg, rg)[1] for d, (cg, rg) in zip(ds, labels))
        if cost < best_cost:
            best, best_cost = ppm, cost
    return float(best)
