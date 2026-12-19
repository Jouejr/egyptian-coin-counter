"""Synthetic overhead coin photos with KNOWN answers (ground truth).

Each photo: a random table (wood, paper, cloth, stone), an ID-1 card for
scale (optional), 4-15 Egyptian coins at true relative sizes, with metal
shading, a bevelled rim, embossed relief, a soft shadow, a warm or cool
room light, uneven lighting, sensor noise and JPEG compression. Coins may
touch. The true positions, denominations and total are saved next to
each photo, so the counter can be scored exactly.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from coins.spec import CARD_MM, COINS  # noqa: E402

W, H = 1600, 1200
GOLD = np.array([70, 165, 210], np.float32)      # brass, BGR
SILVER = np.array([190, 186, 182], np.float32)   # nickel, BGR


def table(rng, kind):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "wood":
        base = np.array([60, 105, 150], np.float32)
        grain = np.sin(yy / rng.uniform(6, 14) + 3 * np.sin(xx / 180)) * 18
        img = base + grain[..., None] * np.array([0.6, 0.8, 1.0])
    elif kind == "paper":
        img = np.full((H, W, 3), 232, np.float32)
    elif kind == "cloth":
        c = rng.choice([[90, 40, 30], [40, 70, 40], [60, 60, 65]])
        img = np.array(c, np.float32) + 6 * np.sin(xx / 2.5)[..., None] * np.sin(yy / 2.5)[..., None]
    else:  # stone
        n = cv2.resize(rng.normal(0, 1, (H // 20, W // 20)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        img = (150 + 18 * n)[..., None] * np.array([1.0, 1.0, 0.98])
    noise = cv2.GaussianBlur(rng.normal(0, 6, (H, W)).astype(np.float32), (0, 0), 1.2)
    return img + noise[..., None]


def disc_alpha(size, cx, cy, r, ss=4):
    """Anti-aliased disc coverage via supersampling a small patch."""
    yy, xx = np.mgrid[0:size * ss, 0:size * ss].astype(np.float32) / ss
    m = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r).astype(np.float32)
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)


def coin_patch(rng, coin, r, light_dir):
    """Return (rgb patch, alpha) for one coin of radius r px."""
    size = int(2 * r + 8)
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.hypot(xx - c, yy - c) / r
    alpha = disc_alpha(size, c, c, r)
    inner = 0.70 if coin.centre != coin.ring else 0.0
    col = np.where((d < inner)[..., None], GOLD if coin.centre == "gold" else SILVER,
                   GOLD if coin.ring == "gold" else SILVER).astype(np.float32)
    # metal shading: a directional gradient, a darker bevel at the rim, a raised lip
    lx, ly = light_dir
    shade = 1.0 + 0.18 * (((xx - c) * lx + (yy - c) * ly) / r)
    # raised rim (0.86-1.0 R): its outer slope catches the light on one side and is in
    # shade on the other, like a real coin under a lamp
    ang = np.arctan2(yy - c, xx - c)
    facing = -(np.cos(ang) * lx + np.sin(ang) * ly)            # +1 on the side towards the light
    bevel = np.where((d > 0.86) & (d < 0.93), 1.10, 1.0)
    bevel = np.where(d >= 0.93, 0.95 + 0.25 * facing, bevel)
    if inner:
        bevel *= np.where(np.abs(d - inner) < 0.02, 0.7, 1.0)
    # embossed relief: random blobs and strokes, like the portrait and the writing
    relief = np.zeros((size, size), np.float32)
    for _ in range(int(rng.integers(15, 35))):
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.75 * r)
        p = (int(c + rr * np.cos(a)), int(c + rr * np.sin(a)))
        q = (int(p[0] + rng.normal(0, r / 5)), int(p[1] + rng.normal(0, r / 5)))
        cv2.line(relief, p, q, float(rng.choice([-1, 1])), max(1, int(r / 18)), cv2.LINE_AA)
    relief = cv2.GaussianBlur(relief, (0, 0), max(0.8, r / 40))
    emboss = 1.0 + 0.12 * (cv2.Sobel(relief, cv2.CV_32F, 1, 0) * lx + cv2.Sobel(relief, cv2.CV_32F, 0, 1) * ly)
    # specular highlight
    hx, hy = c - lx * 0.4 * r, c - ly * 0.4 * r
    spec = 40 * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (0.35 * r) ** 2))
    rgb = col * (shade * bevel * emboss)[..., None] + spec[..., None] * rng.uniform(0.3, 1.0)
    rgb *= rng.uniform(0.85, 1.1)                    # worn or shiny
    return np.clip(rgb, 0, 255), alpha


def card_layer(rng, img, ppm, occupied):
    cw, ch = CARD_MM[0] * ppm, CARD_MM[1] * ppm
    for _ in range(50):
        ang = rng.uniform(-40, 40)
        cx, cy = rng.uniform(cw * 0.6, W - cw * 0.6), rng.uniform(cw * 0.6, H - cw * 0.6)
        box = cv2.boxPoints(((cx, cy), (cw, ch), ang))
        if box.min() < 5 or box[:, 0].max() > W - 5 or box[:, 1].max() > H - 5:
            continue
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [box.astype(np.int32)], 255, cv2.LINE_AA)
        colour = np.array(rng.choice([[160, 90, 30], [235, 235, 235], [40, 40, 40], [60, 120, 200]]), np.float32)
        layer = np.zeros_like(img)
        layer[:] = colour
        # a few printed lines, like a real card
        M = cv2.getRotationMatrix2D((cx, cy), -ang, 1.0)
        txt = np.zeros((H, W), np.float32)
        for k in range(4):
            y = cy - ch * 0.25 + k * ch * 0.15
            cv2.line(txt, (int(cx - cw * 0.35), int(y)), (int(cx + cw * rng.uniform(-0.1, 0.35)), int(y)), 1.0, 3)
        txt = cv2.warpAffine(txt, M, (W, H))
        layer -= (txt * 80)[..., None] * (1 if colour.mean() > 100 else -1)
        a = cv2.GaussianBlur(mask.astype(np.float32) / 255, (3, 3), 0)[..., None]
        shadow = cv2.GaussianBlur(np.roll(np.roll(mask, 4, 0), 4, 1).astype(np.float32) / 255, (0, 0), 5)
        img *= (1 - 0.3 * shadow)[..., None]
        img[:] = img * (1 - a) + layer * a
        occupied.append(("card", box))
        return box
    return None


def make_photo(seed, with_card=True, n_range=(4, 15), allow_touch=True, old50=True):
    rng = np.random.default_rng(seed)
    ppm = rng.uniform(5.5, 9.0)                     # pixels per mm at this working size
    img = table(rng, rng.choice(["wood", "paper", "cloth", "stone"]))
    occupied, truth = [], []
    card = card_layer(rng, img, ppm, occupied) if with_card else None
    light = rng.normal(0, 1, 2)
    light /= np.linalg.norm(light)
    types = COINS if old50 else COINS[:3]
    weights = np.array([0.35, 0.3, 0.3, 0.05])[:len(types)]
    n = int(rng.integers(*n_range))
    for _ in range(n):
        coin = types[rng.choice(len(types), p=weights / weights.sum())]
        r = coin.diameter / 2 * ppm
        for _ in range(200):
            x, y = rng.uniform(r + 10, W - r - 10), rng.uniform(r + 10, H - r - 10)
            gap = rng.uniform(0, 3) if allow_touch and rng.random() < 0.25 else rng.uniform(8, 40)
            ok = all(np.hypot(x - tx, y - ty) > r + tr + gap for tx, ty, tr, _ in truth)
            if card is not None:
                ok &= cv2.pointPolygonTest(card.astype(np.float32), (x, y), True) < -(r + 6)
            if ok:
                break
        else:
            continue
        patch, alpha = coin_patch(rng, coin, r, light)
        s = patch.shape[0]
        x0, y0 = int(round(x - s / 2)), int(round(y - s / 2))
        sub_dx, sub_dy = x - (x0 + s / 2), y - (y0 + s / 2)
        Mt = np.float32([[1, 0, sub_dx], [0, 1, sub_dy]])
        patch = cv2.warpAffine(patch, Mt, (s, s))
        alpha = cv2.warpAffine(alpha, Mt, (s, s))
        # soft shadow opposite the light
        sh = cv2.GaussianBlur(alpha, (0, 0), r * 0.08)
        sx, sy = int(-light[0] * r * 0.08), int(-light[1] * r * 0.08)
        ya, xa = max(0, y0 + sy), max(0, x0 + sx)          # clip the shadow at the photo edge
        yb, xb = min(H, y0 + sy + s), min(W, x0 + sx + s)
        img[ya:yb, xa:xb] *= (1 - 0.45 * sh[ya - (y0 + sy):yb - (y0 + sy), xa - (x0 + sx):xb - (x0 + sx)])[..., None]
        reg = img[y0:y0 + s, x0:x0 + s]
        reg[:] = reg * (1 - alpha[..., None]) + patch * alpha[..., None]
        truth.append((float(x), float(y), float(r), coin.name))

    # room light: colour cast + uneven brightness, then camera blur, noise, JPEG
    cast = np.array(rng.choice([[0.85, 0.95, 1.1], [1.0, 1.0, 1.0], [1.08, 1.0, 0.92]]), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = 1 - 0.25 * (((xx - rng.uniform(0, W)) / W) ** 2 + ((yy - rng.uniform(0, H)) / H) ** 2)
    img = img * cast * g[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.1))
    img += rng.normal(0, rng.uniform(2, 5), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    total = round(sum(next(c.value for c in COINS if c.name == t[3]) for t in truth), 2)
    return img, {"coins": truth, "total": total, "px_per_mm": ppm, "card": card is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="synthetic")
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0, help="first random seed (use a new range for a test set)")
    ap.add_argument("--no-card-every", type=int, default=4, help="every k-th photo has no card")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        img, gt = make_photo(a.seed + i, with_card=(i % a.no_card_every != 0))
        cv2.imwrite(str(out / f"photo_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / f"photo_{i:03d}.json").write_text(json.dumps(gt))
    print(f"wrote {a.n} photos to {out}/")


if __name__ == "__main__":
    main()
