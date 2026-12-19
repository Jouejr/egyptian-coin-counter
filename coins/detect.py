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
    """Closed outlines at several blur levels; the card is large, flat and 4-sided.
    Edges come from L, a and b separately (OR-ed), because a coloured card can have the
    same brightness as the table, as an orange card on grey stone does."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    chans = [lab[..., 0], cv2.normalize(lab[..., 1], None, 0, 255, cv2.NORM_MINMAX),
             cv2.normalize(lab[..., 2], None, 0, 255, cv2.NORM_MINMAX)]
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
        # sort by hull area: an outline broken by one gap has ~0 contour area but a full hull
        hulls = [(cv2.contourArea(cv2.convexHull(c)), c) for c in cnts if len(c) >= 20]
        for a, c in sorted(hulls, key=lambda t: -t[0])[:30]:
            if a < min_area:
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


def find_card(img, min_frac=0.008):
    """Return (corners 4x2, px_per_mm) of an ID-1 card, or (None, None)."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    target = CARD_MM[0] / CARD_MM[1]
    for c in _card_candidates(img, min_frac * h * w):
        rect = cv2.minAreaRect(c)
        (cw, ch) = rect[1]
        if min(cw, ch) < 1:
            continue
        ratio = max(cw, ch) / min(cw, ch)
        fill = cv2.contourArea(cv2.convexHull(c)) / (cw * ch)
        if abs(ratio - target) / target < 0.08 and fill > 0.9:
            g = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
            grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
            # reach scales with card size: covers a soft shadow halo the closed edge map may follow;
            # the card's own edge is the sharpest step, so the gradient peak lands on it
            reach = int(max(6, 0.07 * min(cw, ch)))
            box = _refine_box(grad, cv2.boxPoints(rect), reach=reach)
            box = _refine_box(grad, box, reach=4)
            sides = [np.linalg.norm(box[i] - box[(i + 1) % 4]) for i in range(4)]
            long_, short = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            if long_ < short:
                long_, short = short, long_
            if abs(long_ / short - target) / target > 0.05:
                continue
            ppm = (long_ / CARD_MM[0] + short / CARD_MM[1]) / 2
            return box.astype(np.float32), float(ppm)
    return None, None


def colour_gradient(img, sigma=1.0):
    """Edge strength from L, a and b together: a brass coin on grey stone may have the same
    brightness as the stone but not the same colour."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (0, 0), sigma).astype(np.float32)
    g2 = np.zeros(img.shape[:2], np.float32)
    for ch, wgt in ((0, 1.0), (1, 1.5), (2, 1.5)):
        gx = cv2.Sobel(lab[..., ch], cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(lab[..., ch], cv2.CV_32F, 0, 1)
        g2 += wgt * wgt * (gx * gx + gy * gy)
    return np.sqrt(g2)


def hough(gray, r_min, r_max, min_dist):
    blur = cv2.GaussianBlur(gray, (0, 0), max(1.0, r_min / 25))
    c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=min_dist,
                         param1=60, param2=0.8, minRadius=int(r_min), maxRadius=int(r_max))
    if c is None:
        return np.zeros((0, 3))
    return c.reshape(-1, 3).astype(float)


def _outer_peak(prof, frac=0.5):
    """Per ray, the index of the OUTERMOST local maximum above frac x that ray's max.
    A coin has several circular edges (bevel, raised lip, the outline); the outline against
    the table is the outermost sharp one, while a soft shadow outside it stays below frac."""
    n, m = prof.shape
    loc = np.zeros_like(prof, bool)
    loc[:, 1:-1] = (prof[:, 1:-1] >= prof[:, :-2]) & (prof[:, 1:-1] >= prof[:, 2:])
    loc &= prof >= frac * prof.max(axis=1, keepdims=True)
    idx = np.where(loc, np.arange(m)[None, :], -1).max(axis=1)
    return np.where(idx < 0, prof.argmax(axis=1), idx)


def refine_radius(grad, cx, cy, r0, n_rays=72, lo=0.82, hi=1.55):
    """Median over rays of the radius of the outer edge, searched in [0.82, 1.55] x r0.
    The upper bound is wide on purpose: Hough sometimes locks onto the brass centre of a
    1-pound coin (0.7 of its diameter); the outermost edge then is the real outline.
    Rays that hit a neighbouring coin are outvoted by the median."""
    rs = np.linspace(r0 * lo, r0 * hi, 72)
    th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    xs = (cx + np.outer(np.cos(th), rs)).astype(np.float32)
    ys = (cy + np.outer(np.sin(th), rs)).astype(np.float32)
    prof = cv2.remap(grad, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    k = _outer_peak(prof)
    strong = prof[np.arange(n_rays), k] > 0.3 * prof.max()
    if strong.sum() < n_rays // 4:
        return r0, 0.0
    # sub-pixel: parabola through the peak and its neighbours
    ks = np.clip(k[strong], 1, len(rs) - 2)
    p = prof[strong]
    a, b, c = p[np.arange(len(ks)), ks - 1], p[np.arange(len(ks)), ks], p[np.arange(len(ks)), ks + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / den, 0)
    r = rs[ks] + np.clip(off, -1, 1) * (rs[1] - rs[0])
    return float(np.median(r)), float(strong.mean())


def recentre(grad, cx, cy, r, iters=2):
    """Nudge the centre so the edge distances are balanced (fits x0, y0, r by least squares)."""
    for _ in range(iters):
        th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        rs = np.linspace(r * 0.85, r * 1.15, 30)
        xs = (cx + np.outer(np.cos(th), rs)).astype(np.float32)
        ys = (cy + np.outer(np.sin(th), rs)).astype(np.float32)
        prof = cv2.remap(grad, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        k = _outer_peak(prof)
        good = prof[np.arange(72), k] > 0.3 * prof.max()
        if good.sum() < 12:
            return cx, cy
        px = xs[np.arange(72), k][good]
        py = ys[np.arange(72), k][good]
        # algebraic circle fit: x^2 + y^2 + D x + E y + F = 0
        A = np.column_stack([px, py, np.ones_like(px)])
        bb = -(px ** 2 + py ** 2)
        D, E, _ = np.linalg.lstsq(A, bb, rcond=None)[0]
        nx, ny = -D / 2, -E / 2
        if np.hypot(nx - cx, ny - cy) > 0.2 * r:
            return cx, cy
        cx, cy = nx, ny
    return cx, cy


def find_coins(img, ppm=None, card=None, d_range_mm=(18, 28), refine=True):
    """Return list of (cx, cy, r_px, edge_support). If ppm is known the radius search is tight."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if ppm:
        r_min, r_max = d_range_mm[0] / 2 * ppm, d_range_mm[1] / 2 * ppm
    else:
        r_min, r_max = 0.015 * min(h, w), 0.12 * min(h, w)
    circles = hough(gray, r_min, r_max, min_dist=0.8 * 2 * r_min)
    grad = colour_gradient(img)
    out = []
    for cx, cy, r in circles:
        if card is not None and cv2.pointPolygonTest(card.astype(np.float32), (float(cx), float(cy)), False) >= 0:
            continue                                     # printing on the card is not a coin
        support = 1.0
        if refine:
            cx, cy = recentre(grad, cx, cy, r)
            r, support = refine_radius(grad, cx, cy, r)
        out.append((float(cx), float(cy), float(r), support))
    # non-maximum suppression: two circles whose centres are closer than the smaller radius
    out.sort(key=lambda c: -c[3])
    keep = []
    for c in out:
        if all(np.hypot(c[0] - k[0], c[1] - k[1]) > 0.7 * min(c[2], k[2]) for k in keep):
            keep.append(c)
    return keep
