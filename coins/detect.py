"""Find the coins and the reference card.

1. Reference card (ID-1, 85.6 x 54 mm): the largest 4-sided contour with
   the right aspect ratio gives the scale in pixels per mm.
2. Coins: Gaussian blur -> HoughCircles. Every edge pixel votes for the
   centres it could belong to; peaks in the vote space are circle centres.
3. Radius refinement: Hough radii are coarse (+-1-2 px), but 21, 23 and
   25 mm coins differ by only ~8 %. So for each circle we cast 72 rays from
   the centre and find, on each ray, where the image gradient is strongest
   (the coin's edge). The median over rays is robust to text on the coin,
   shadows and a touching neighbour.
"""
import cv2
import numpy as np

from .spec import CARD_MM


def _card_candidates(img, min_area):
    """Outlines that could be the card, from two sources:
    1. Regions that differ in colour from the table (the table is most of the photo, so the
       median colour is the table). A white or black card on wood stands out here even when
       its edges are soft, and a coin touching it is cut off by an opening.
    2. Closed edge outlines at several blur levels, from L, a and b separately, for cards
       whose colour is close to the table's but whose edges are sharp."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    table = np.median(lab.reshape(-1, 3), axis=0)
    d = np.sqrt((((lab - table) * np.float32([0.6, 1.0, 1.0])) ** 2).sum(axis=2))
    d8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(5, int(0.012 * max(img.shape[:2])))
    for ksz in (k, 3 * k):
        mm = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
        mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            if cv2.contourArea(c) >= min_area:
                yield c
    chans = [lab[..., 0], cv2.normalize(lab[..., 1], None, 0, 255, cv2.NORM_MINMAX),
             cv2.normalize(lab[..., 2], None, 0, 255, cv2.NORM_MINMAX)]
    chans = [c.astype(np.uint8) for c in chans]
    for sigma in (2.0, 3.5, 5.0):
        edges = np.zeros(img.shape[:2], np.uint8)
        for ch in chans:
            blur = cv2.GaussianBlur(ch, (0, 0), sigma)
            gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
            hi = max(12.0, float(np.percentile(np.abs(gx) + np.abs(gy), 98)))
            edges |= cv2.Canny(blur, 0.35 * hi, hi)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        hulls = [(cv2.contourArea(cv2.convexHull(c)), c) for c in cnts if len(c) >= 20]
        for a_, c in sorted(hulls, key=lambda t: -t[0])[:30]:
            if a_ < min_area:
                break
            yield c


def _refine_box(grad, box, n=40, reach=8):
    """Snap each side of a rough rectangle to the strongest gradient along its normal, then
    intersect the fitted lines. Removes the 1-2 px bias of dilated/closed edge maps."""
    box = box.astype(np.float64)
    lines = []
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        ts = np.linspace(0.12, 0.88, n)
        base = a + np.outer(ts, b - a)
        offs = np.linspace(-reach, reach, 4 * reach + 1)
        xs = (base[:, None, 0] + offs[None, :] * nrm[0]).astype(np.float32)
        ys = (base[:, None, 1] + offs[None, :] * nrm[1]).astype(np.float32)
        prof = cv2.remap(grad, xs, ys, cv2.INTER_LINEAR)
        k = np.clip(prof.argmax(axis=1), 1, len(offs) - 2)
        r = np.arange(n)
        y0, y1, y2 = prof[r, k - 1], prof[r, k], prof[r, k + 1]
        den = y0 - 2 * y1 + y2
        with np.errstate(divide="ignore", invalid="ignore"):
            sub = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / den, 0) * (offs[1] - offs[0])
        pts = base + (offs[k] + sub)[:, None] * nrm[None, :]
        vx, vy, x0, y0_ = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0_]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-9:
            return box
        t = np.linalg.solve(A, p2 - p1)[0]
        out.append(p1 + t * d1)
    return np.array(out)


def _quad(c):
    """Four corners for a contour: approxPolyDP on its hull, else its min-area rectangle."""
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05):
        q = cv2.approxPolyDP(hull, eps * peri, True)
        if len(q) == 4:
            return q.reshape(4, 2).astype(np.float64)
    return cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)


def _order(box):
    """Corners in image-positive winding, starting so that side 0 is a long side."""
    x, y = box[:, 0], box[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        box = box[::-1]
    sides = [np.linalg.norm(box[i] - box[(i + 1) % 4]) for i in range(4)]
    if sides[0] + sides[2] < sides[1] + sides[3]:
        box = np.roll(box, -1, axis=0)
    return box


def find_card(img, min_frac=0.008):
    """Return (corners 4x2, px_per_mm) of an ID-1 card, or (None, None).

    The card may look like a trapezoid when the phone is tilted, so any convex 4-sided
    outline that fills its own quadrilateral and has roughly the card's proportions is
    accepted. Corners are ordered (long side first) so count.py can undo the tilt."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    target = CARD_MM[0] / CARD_MM[1]
    g = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    for c in _card_candidates(img, min_frac * h * w):
        q = _quad(c)
        qa = cv2.contourArea(q.astype(np.float32))
        if qa < min_frac * h * w or not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
            continue
        ha = cv2.contourArea(cv2.convexHull(c))
        if cv2.contourArea(c) < 0.9 * ha:          # a card outline is convex: no bites, no tails
            continue
        fill = ha / qa
        sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
        long_, short = max(sides[0] + sides[2], sides[1] + sides[3]) / 2, min(sides[0] + sides[2], sides[1] + sides[3]) / 2
        if not (0.9 < fill < 1.15 and abs(long_ / short - target) / target < 0.2):
            continue
        # snap sides to the sharpest edge (a soft shadow halo can lie a few px outside)
        reach = int(max(5, 0.03 * short))      # small: printed lines run parallel to the edges
        box = _refine_box(grad, q, reach=reach)
        box = _refine_box(grad, box, reach=4)
        box = _order(box)
        sides = [np.linalg.norm(box[i] - box[(i + 1) % 4]) for i in range(4)]
        long_, short = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
        if abs(long_ / short - target) / target > 0.2 or min(sides) < 10:
            continue
        # a card seen from a hand-held phone is close to a rectangle: corners near 90 degrees
        # and opposite sides of similar length; anything else is a wrong outline
        ang = []
        for i in range(4):
            u, v = box[i - 1] - box[i], box[(i + 1) % 4] - box[i]
            ang.append(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
        if max(abs(a_ - 90) for a_ in ang) > 12 or max(sides[0], sides[2]) > 1.2 * min(sides[0], sides[2]) \
                or max(sides[1], sides[3]) > 1.2 * min(sides[1], sides[3]):
            continue
        ppm = (long_ / CARD_MM[0] + short / CARD_MM[1]) / 2
        return box.astype(np.float32), float(ppm)
    return None, None


def card_homography(box, ppm):
    """Homography that turns the card into an exact 85.6 x 54 mm rectangle at ppm px/mm,
    keeping the card where it is. Everything lying flat on the same table is corrected too."""
    L, S = CARD_MM[0] * ppm, CARD_MM[1] * ppm
    dst = np.float32([[0, 0], [L, 0], [L, S], [0, S]])
    dst += box.mean(axis=0) - dst.mean(axis=0)
    return cv2.getPerspectiveTransform(box.astype(np.float32), dst)


def colour_gradients(img, sigma=1.0):
    """Per-channel x and y gradients of L, a, b (a, b weighted 1.5x), for radial edge tests."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (0, 0), sigma).astype(np.float32)
    out = []
    for ch, wgt in ((0, 1.0), (1, 1.5), (2, 1.5)):
        out.append((wgt * cv2.Sobel(lab[..., ch], cv2.CV_32F, 1, 0), wgt * cv2.Sobel(lab[..., ch], cv2.CV_32F, 0, 1)))
    return out


def hough(gray, r_min, r_max, min_dist):
    blur = cv2.GaussianBlur(gray, (0, 0), max(1.0, r_min / 25))
    c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=min_dist,
                         param1=60, param2=0.8, minRadius=int(r_min), maxRadius=int(r_max))
    if c is None:
        return np.zeros((0, 3))
    return c.reshape(-1, 3).astype(float)


def _radial(grads, cx, cy, rs, n_rays=90):
    """Edge strength ACROSS the circle (radial component only) on n_rays rays x radii rs.
    A coin outline is crossed at right angles on every ray; wood grain runs one way, so on
    most rays it is crossed at a slant and its radial part is weak."""
    th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
    xs = (cx + c * rs[None, :]).astype(np.float32)
    ys = (cy + s_ * rs[None, :]).astype(np.float32)
    acc = np.zeros(xs.shape, np.float32)
    for gx, gy in grads:
        sx = cv2.remap(gx, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        sy = cv2.remap(gy, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        acc += (sx * c + sy * s_) ** 2
    return np.sqrt(acc), th


def _subpix(prof, k):
    n, m = prof.shape
    k = np.clip(k, 1, m - 2)
    r = np.arange(n)
    a, b, c = prof[r, k - 1], prof[r, k], prof[r, k + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / den, 0)
    return k + np.clip(off, -1, 1)


def _median_profile(grads, cx, cy, rs):
    prof, _ = _radial(grads, cx, cy, rs)
    m = np.median(prof, axis=0)
    return np.convolve(m, [0.25, 0.5, 0.25], mode="same")


def _band_median(bmap, cx, cy, r_in, r_out):
    h, w = bmap.shape
    x0, x1 = int(max(0, cx - r_out)), int(min(w, cx + r_out + 1))
    y0, y1 = int(max(0, cy - r_out)), int(min(h, cy + r_out + 1))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    v = bmap[y0:y1, x0:x1][(d >= r_in) & (d < r_out)]
    return float(np.median(v)) if v.size else 0.0


def outline_radius(grads, cx, cy, r0, bmap=None):
    """Radius of the coin's outline near the Hough radius r0.

    Edge strength across the circle is sampled on 90 rays, and the MEDIAN over rays is taken
    at each radius: a coin's outline is a full circle, strong on almost every ray, while wood
    grain, a card edge or a neighbouring coin is strong on only some rays.
    1. The best circular edge in [0.85, 1.15] x r0 is taken.
    2. Hough sometimes locks onto the brass centre of a pound (0.70 of its diameter). A second
       full circle at 1.30-1.55 x that radius means the outline is out there. It must be nearly
       as strong, or, when the disc is clearly yellower than the band around it (brass inside
       nickel, the pound's signature), at least a third as strong."""
    rs = np.linspace(r0 * 0.85, r0 * 1.15, 48)
    m = _median_profile(grads, cx, cy, rs)
    r1, s1 = float(rs[m.argmax()]), float(m.max())
    rs2 = np.linspace(r1 * 1.30, r1 * 1.55, 40)
    m2 = _median_profile(grads, cx, cy, rs2)
    need = 0.6
    if bmap is not None:
        bmap, cmap = bmap
        band_b = _band_median(bmap, cx, cy, 1.08 * r1, 1.3 * r1)
        # brass inside, and around it a band that is both less yellow and nearly grey (nickel),
        # not a yellow-orange table
        if _band_median(bmap, cx, cy, 0, 0.8 * r1) - band_b > 8 and _band_median(cmap, cx, cy, 1.08 * r1, 1.3 * r1) < 18:
            need = 0.3
    if m2.max() > need * s1:
        return float(rs2[m2.argmax()])
    return r1


def fit_circle(grads, cx, cy, r, iters=3, band=0.05):
    """Refine centre and radius: per ray, the strongest radial edge within +-5 % of the
    outline (sub-pixel), then a least-squares circle with outlier rejection, so rays where
    wood grain or a neighbour wins are dropped before the final fit."""
    support = 0.0
    for _ in range(iters):
        rs = np.linspace(r * (1 - band), r * (1 + band), 21)
        prof, th = _radial(grads, cx, cy, rs)
        k = _subpix(prof, prof.argmax(axis=1))
        rr = np.interp(k, np.arange(len(rs)), rs)
        px, py = cx + rr * np.cos(th), cy + rr * np.sin(th)
        good = prof.max(axis=1) > 0.3 * np.median(prof.max(axis=1))
        nx, ny, nr = cx, cy, r
        for _ in range(3):
            if good.sum() < 20:
                return cx, cy, r, 0.0
            A = np.column_stack([px[good], py[good], np.ones(good.sum())])
            D, E, F = np.linalg.lstsq(A, -(px[good] ** 2 + py[good] ** 2), rcond=None)[0]
            nx, ny = -D / 2, -E / 2
            nr = float(np.sqrt(max(nx * nx + ny * ny - F, 1e-9)))
            res = np.abs(np.hypot(px - nx, py - ny) - nr)
            good &= res < max(1.0, 0.02 * nr)
        if np.hypot(nx - cx, ny - cy) > 0.2 * r or abs(nr - r) > 0.08 * r:
            break
        cx, cy, r, support = float(nx), float(ny), nr, float(good.mean())
    return cx, cy, r, support


def find_coins(img, ppm=None, card=None, d_range_mm=(18, 28), refine=True):
    """Return list of (cx, cy, r_px, edge_support). If ppm is known the radius search is tight."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if ppm:
        r_min, r_max = d_range_mm[0] / 2 * ppm, d_range_mm[1] / 2 * ppm
    else:
        r_min, r_max = 0.015 * min(h, w), 0.12 * min(h, w)
    circles = hough(gray, r_min, r_max, min_dist=0.8 * 2 * r_min)
    grads = colour_gradients(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) - np.float32([0, 128, 128])
    bmap = (lab[..., 2], np.hypot(lab[..., 1], lab[..., 2]))
    out = []
    for cx, cy, r in circles:
        if card is not None and cv2.pointPolygonTest(card.astype(np.float32), (float(cx), float(cy)), False) >= 0:
            continue                                     # printing on the card is not a coin
        support = 1.0
        if refine:
            r = outline_radius(grads, cx, cy, r, bmap)
            cx, cy, r, support = fit_circle(grads, cx, cy, r)
        out.append((float(cx), float(cy), float(r), support))
    # non-maximum suppression: two circles whose centres are closer than the smaller radius
    out.sort(key=lambda c: -c[3])
    keep = []
    for c in out:
        if all(np.hypot(c[0] - k[0], c[1] - k[1]) > 0.7 * min(c[2], k[2]) for k in keep):
            keep.append(c)
    return keep
