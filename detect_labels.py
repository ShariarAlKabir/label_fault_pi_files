"""Classical (cv2-only) detector for garment labels on fabric.

Recall-first: the goal is to capture every label whole, not to bound it
tightly. Finds each label as a rotated rectangle. No training, no GPU.

Usage: python detect_labels.py IMG [IMG ...] --out DIR
"""
import cv2, numpy as np, glob, os, sys

MIN_FRAC, MAX_FRAC = 0.0020, 0.45

def bg_mode(ch):
    return float(np.argmax(cv2.calcHist([ch], [0], None, [256], [0, 256])))

def wide_blur(img, sigma, factor=8):
    """Large-sigma Gaussian, computed on a downscaled copy.

    cv2.GaussianBlur with sigma=60 needs a ~361-tap kernel and drops off
    OpenCV's SIMD fast paths: measured 1345ms on one 900x675 float32 plane
    on a Pi 5 -- about 80% of this detector's entire runtime for a single
    call. But a sigma-60 blur by definition keeps nothing finer than ~60px,
    so the detail thrown away by shrinking 8x first was never going to
    survive it. Shrink, blur with sigma/8, scale back: 8.8ms, 153x faster.

    Measured against the exact blur on a real frame: max difference 1.8 out
    of an L range of 24..255, mean 0.18, and the 'lum' feature map it feeds
    lands within 7 of 255 levels (mean 0.65) -- far below what Otsu
    thresholding downstream can resolve.
    """
    h, w = img.shape[:2]
    sw, sh = max(1, w // factor), max(1, h // factor)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / float(factor))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

def cloth_mask(small):
    """Pixels that are confidently the background cloth: chroma matches the
    dominant colour. Printed bands and text on a label do NOT match, so this
    re-opens real gaps between touching labels without re-splitting one label."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    a, b = lab[:, :, 1].astype(np.float32), lab[:, :, 2].astype(np.float32)
    d = np.sqrt((a - bg_mode(lab[:, :, 1])) ** 2 + (b - bg_mode(lab[:, :, 2])) ** 2)
    d = cv2.GaussianBlur(d, (5, 5), 0)
    return (d < max(5.0, np.percentile(d, 40))).astype(np.uint8) * 255


def sources(small):
    """Feature maps in which a label is bright and the cloth is dark."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L, a, b = [lab[:, :, i].astype(np.float32) for i in range(3)]
    out = {}

    # Chroma deviation from the dominant cloth colour. Near-immune to the
    # lighting gradient, and it is what separates black/khaki labels from navy.
    for nm, ch in (('a', a), ('b', b)):
        d = np.abs(ch - bg_mode(lab[:, :, 1] if nm == 'a' else lab[:, :, 2]))
        out['chroma_' + nm] = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Lightness with the illumination gradient divided out, both polarities.
    flat = L / (wide_blur(L, 60) + 1e-3)
    flat = cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out['lum'] = flat
    out['lum_inv'] = 255 - flat

    # Local contrast: printed labels carry text, plain cloth does not.
    m = cv2.boxFilter(L, -1, (15, 15))
    sd = np.sqrt(np.maximum(cv2.boxFilter(L * L, -1, (15, 15)) - m * m, 0))
    sd = cv2.normalize(sd, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out['texture'] = sd
    out['texture_inv'] = 255 - sd          # flat label on a shadowed surface
    return out

def edge_ratio(grad, rr):
    """Mean gradient on the box outline over the frame mean. A label has a real
    physical border (3-8x); glare and shadows fade into the cloth (~1x)."""
    ring = np.zeros(grad.shape, np.uint8)
    cv2.drawContours(ring, [np.intp(cv2.boxPoints(rr))], 0, 255, 5)
    return cv2.mean(grad, mask=ring)[0] / max(grad.mean(), 0.5)


def feat_grad(feat):
    return cv2.convertScaleAbs(cv2.magnitude(cv2.Sobel(feat, cv2.CV_32F, 1, 0, 3),
                                             cv2.Sobel(feat, cv2.CV_32F, 0, 1, 3)) / 8)


def rect_of(c):
    rr = cv2.minAreaRect(c)
    w, h = rr[1]
    return rr, cv2.contourArea(c) / max(w * h, 1)


def watershed_split(blob, area):
    """Separate labels that touch. The mask is already closed, so one label is a
    single distance ridge and two side-by-side labels are two."""
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    if dist.max() < 3:
        return None
    _, peaks = cv2.threshold(dist, 0.55 * dist.max(), 255, cv2.THRESH_BINARY)
    peaks = peaks.astype(np.uint8)
    n, mk = cv2.connectedComponents(peaks)
    if n - 1 < 2:
        return None
    mk = mk + 1
    mk[cv2.subtract(cv2.dilate(blob, np.ones((3, 3), np.uint8), iterations=3),
                    peaks) > 0] = 0
    cv2.watershed(cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR), mk)
    parts = []
    for lb in range(2, n + 1):
        seg = np.where(mk == lb, 255, 0).astype(np.uint8)
        cs, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < MIN_FRAC * area:
            return None
        rr, sc = rect_of(c)
        if sc < 0.75:
            return None
        parts.append((rr, sc))
    return parts if len(parts) >= 2 else None


def blobs(feat, area, close_px, cloth):
    grad = feat_grad(cv2.GaussianBlur(feat, (5, 5), 0))
    """Threshold, then close hard so text and colour bands merge into one body."""
    _, m = cv2.threshold(cv2.GaussianBlur(feat, (5, 5), 0), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)      # fill text gaps / dark bands
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    # Re-open true cloth gaps -- but only when the cloth test is actually
    # discriminative here. If it would eat most of the mask, label and
    # background share a chroma (e.g. black labels on a white table) and the
    # test means nothing.
    cut = cv2.bitwise_and(m, cv2.bitwise_not(cloth))
    if m.any() and cut.sum() > 0.75 * m.sum():
        m = cv2.morphologyEx(cut, cv2.MORPH_OPEN, ko)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = []
    for c in cnts:
        A = cv2.contourArea(c)
        if not (MIN_FRAC * area < A < MAX_FRAC * area):
            continue
        rr = cv2.minAreaRect(c)
        w, h = rr[1]
        lo, hi = min(w, h), max(w, h)
        if lo < 10 or hi / max(lo, 1) > 12:
            continue
        if edge_ratio(grad, rr) < 2.0:          # no real border -> glare / shadow
            continue
        one = np.zeros(m.shape, np.uint8)
        cv2.drawContours(one, [c], -1, 255, -1)
        parts = watershed_split(one, area)
        if parts:
            keep.extend(parts)
        else:
            keep.append((rr, A / max(w * h, 1)))
    return keep, m

def detect(path, want_debug=False):
    img = cv2.imread(path)
    sc = 900.0 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=sc, fy=sc)
    area = small.shape[0] * small.shape[1]
    close_px = max(9, int(0.022 * max(small.shape[:2])) | 1)

    cloth = cloth_mask(small)
    scored = []
    for nm, feat in sources(small).items():
        got, m = blobs(feat, area, close_px, cloth)
        if not got:
            continue
        cover = sum(r[1][0] * r[1][1] for r, _ in got) / area
        rect = np.mean([s for _, s in got])
        # Recall first: prefer the reading that covers the most image with
        # solidly rectangular bodies. Whole labels beat text fragments.
        # The texture operator dilates blobs by its own window, which inflates
        # its coverage, so it has to win clearly rather than marginally.
        prior = 0.85 if nm.startswith('texture') else 1.0
        scored.append((cover * rect * prior, nm, got))

    if not scored:
        return img, [], {}
    scored.sort(reverse=True, key=lambda t: t[0])
    best = scored[0][2]

    boxes = [(( cx/sc, cy/sc), (w/sc, h/sc), ang) for (cx, cy), (w, h), ang in
             [r for r, _ in best]]
    return img, boxes, {'src': scored[0][1], 'rank': [(round(s,3), n) for s,n,_ in scored[:4]]}

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='+')
    ap.add_argument('--out', default='out')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in a.images:
        img, boxes, dbg = detect(f)
        for rr in boxes:
            cv2.drawContours(img, [np.intp(cv2.boxPoints(rr))], 0, (0, 0, 255), 6)
        cv2.imwrite(os.path.join(a.out, os.path.basename(f)), img)
        if not a.quiet:
            print(f"{os.path.basename(f)}  {len(boxes)} label(s)  via {dbg.get('src')}")
