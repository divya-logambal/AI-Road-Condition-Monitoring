import os
import json

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(BASE_DIR, "opencv_params.json")

MAX_SIDE = 1024        # longest side is resized to 1024 px (speed)
MAX_DETECTIONS = 20

COLORS = {"pothole": (32, 176, 255), "crack": (122, 93, 255)}   # BGR

# ------------------------------------------------------------
# Parameters that train_opencv.py tunes
# ------------------------------------------------------------
DEFAULT_PARAMS = {
    "roi_top": 0.30,            # ignore top 30% of image (sky, trees)
    "crack_min_len": 0.10,      # crack length >= 10% of image size
    "crack_min_elong": 3.0,     # crack length / width ratio
    "crack_bh_min": 25,         # minimum blackhat threshold
    "pot_percentile": 18,       # darkest 18% of road = pothole candidates
    "pot_min_frac": 0.004,      # pothole area >= 0.4% of image
    "pot_min_solidity": 0.65,   # how "filled / oval" the blob is
    "pot_min_contrast": 0.06,   # darker than surroundings by this much
}

PARAM_RANGES = {
    "roi_top": (0.0, 0.45),
    "crack_min_len": (0.05, 0.30),
    "crack_min_elong": (2.0, 6.0),
    "crack_bh_min": (15, 60),
    "pot_percentile": (8, 30),
    "pot_min_frac": (0.001, 0.02),
    "pot_min_solidity": (0.50, 0.85),
    "pot_min_contrast": (0.02, 0.15),
}


def load_params():
    params = dict(DEFAULT_PARAMS)
    if os.path.exists(PARAMS_PATH):
        try:
            with open(PARAMS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for k in DEFAULT_PARAMS:
                if k in saved:
                    params[k] = float(saved[k])
        except Exception as e:
            print("[opencv_detector] could not read opencv_params.json:", e)
    return params


TUNED_PARAMS = load_params()


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _mean_in_contour(img, c):
    x, y, w, h = cv2.boundingRect(c)
    crop = img[y:y + h, x:x + w]
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(m, [(c - [x, y]).astype(np.int32)], -1, 255, -1)
    return cv2.mean(crop, mask=m)[0]


def _ring_contrast(g, c, pad=20):
    """How much darker the blob is than the ring around it (0..1)."""
    H, W = g.shape
    x, y, w, h = cv2.boundingRect(c)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    crop = g[y0:y1, x0:x1]
    m = np.zeros(crop.shape, np.uint8)
    cv2.drawContours(m, [(c - [x0, y0]).astype(np.int32)], -1, 255, -1)
    ring = cv2.subtract(cv2.dilate(m, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)), m)
    inside = cv2.mean(crop, mask=m)[0]
    around = cv2.mean(crop, mask=ring)[0]
    return (around - inside) / 255.0


# ------------------------------------------------------------
# CRACKS  ->  thin, long, DARK lines
# ------------------------------------------------------------
def _find_cracks(gray, top, P):
    h, w = gray.shape
    longest = max(h, w)

    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)

    otsu, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blackhat > max(otsu, P["crack_bh_min"])).astype(np.uint8) * 255
    mask[:top, :] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:40]

    found = []
    for c in contours:
        if len(c) < 5:
            continue

        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        long_s, short_s = max(rw, rh), max(1.0, min(rw, rh))
        elong = long_s / short_s

        if long_s < P["crack_min_len"] * longest or elong < P["crack_min_elong"]:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        contrast = _mean_in_contour(blackhat, c)

        conf = (0.35
                + 0.25 * min(1.0, elong / 12.0)
                + 0.20 * min(1.0, long_s / (0.4 * longest))
                + 0.20 * min(1.0, contrast / 60.0))

        found.append(("crack", conf, (x, y, x + bw, y + bh)))

    return found


# ------------------------------------------------------------
# POTHOLES  ->  dark, compact, roughly oval blobs
# ------------------------------------------------------------
def _find_potholes(gray, top, P):
    h, w = gray.shape

    g = cv2.GaussianBlur(gray, (9, 9), 0)
    roi = g[top:, :]
    if roi.size == 0:
        return []

    thr = np.percentile(roi, P["pot_percentile"])

    mask = np.zeros_like(g)
    mask[top:, :] = (roi < thr).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    found = []
    for c in contours:
        area = cv2.contourArea(c)
        frac = area / float(h * w)
        if frac < P["pot_min_frac"]:
            break                      # sorted by area, the rest are smaller
        if frac > 0.30:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(c))
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < P["pot_min_solidity"]:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / float(max(1, bh))
        if aspect < 0.4 or aspect > 3.5:
            continue

        contrast = _ring_contrast(g, c)
        if contrast < P["pot_min_contrast"]:
            continue

        conf = (0.35
                + 0.35 * min(1.0, contrast / 0.25)
                + 0.20 * min(1.0, max(0.0, (solidity - 0.65) / 0.30))
                + 0.10 * min(1.0, frac / 0.03))

        found.append(("pothole", conf, (x, y, x + bw, y + bh)))

    return found


# ------------------------------------------------------------
# MAIN FUNCTION (used by app.py, compare_models.py, train_opencv.py)
# ------------------------------------------------------------
def detect_road_damage(image_bgr, min_conf=0.45, draw=True, params=None):
    """Returns (detections, annotated_image). Same format as the other models."""

    P = dict(TUNED_PARAMS)
    if params:
        P.update(params)

    oh, ow = image_bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / float(max(oh, ow)))

    if scale < 1.0:
        small = cv2.resize(image_bgr, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = image_bgr

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    top = int(gray.shape[0] * P["roi_top"])

    candidates = _find_potholes(gray, top, P) + _find_cracks(gray, top, P)
    candidates.sort(key=lambda c: c[1], reverse=True)

    kept = []
    for kind, conf, box in candidates:
        if conf < min_conf:
            continue
        if any(_iou(box, k[2]) > 0.4 for k in kept):
            continue
        kept.append((kind, conf, box))
        if len(kept) >= MAX_DETECTIONS:
            break

    detections = []
    for kind, conf, (x1, y1, x2, y2) in kept:
        detections.append({
            "class_name": kind,
            "damage_type": kind,
            "confidence": round(min(conf, 0.99) * 100, 1),
            "x1": max(0, int(x1 / scale)), "y1": max(0, int(y1 / scale)),
            "x2": min(ow - 1, int(x2 / scale)), "y2": min(oh - 1, int(y2 / scale)),
        })

    annotated = image_bgr.copy()

    if draw:
        thick = max(2, int(round(max(oh, ow) / 500)))
        fscale = max(0.6, max(oh, ow) / 1200.0)

        for d in detections:
            color = COLORS.get(d["damage_type"], (255, 255, 255))
            cv2.rectangle(annotated, (d["x1"], d["y1"]), (d["x2"], d["y2"]), color, thick)

            text = f"{d['damage_type']} {d['confidence']:.1f}%"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fscale, thick)
            ty = max(th + 8, d["y1"])
            cv2.rectangle(annotated, (d["x1"], ty - th - 8), (d["x1"] + tw + 8, ty), color, -1)
            cv2.putText(annotated, text, (d["x1"] + 4, ty - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 0, 0), thick)

    return detections, annotated


# Quick test:  python opencv_detector.py test.jpg
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    img = cv2.imread(path)
    if img is None:
        print("Could not read image:", path)
        sys.exit(1)
    print("Using tuned params" if os.path.exists(PARAMS_PATH) else "Using default params")
    dets, out = detect_road_damage(img)
    cv2.imwrite("opencv_test_result.jpg", out)
    print(f"{len(dets)} detections")
    for d in dets:
        print(d["damage_type"], d["confidence"], (d["x1"], d["y1"], d["x2"], d["y2"]))
    print("Saved: opencv_test_result.jpg")