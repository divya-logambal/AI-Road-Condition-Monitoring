import cv2
import numpy as np

# ------------------------------------------------------------
# SETTINGS (tune these if you get too many / too few detections)
# ------------------------------------------------------------
MAX_SIDE = 1024        # image is resized so the longest side is 1024 px (speed)
ROI_TOP = 0.30         # ignore the top 30% of the image (sky, trees, buildings)
MAX_DETECTIONS = 20

COLORS = {"pothole": (32, 176, 255), "crack": (122, 93, 255)}   # BGR


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------
# CRACKS  ->  thin, long, DARK lines
# ------------------------------------------------------------
def _find_cracks(gray, top):
    h, w = gray.shape
    longest = max(h, w)

    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = cv2.GaussianBlur(g, (5, 5), 0)

    # Blackhat highlights thin dark structures on a lighter background
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)

    otsu, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blackhat > max(otsu, 25)).astype(np.uint8) * 255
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

        # a crack must be long and thin
        if long_s < 0.10 * longest or elong < 3.0:
            continue

        x, y, bw, bh = cv2.boundingRect(c)

        cmask = np.zeros_like(gray)
        cv2.drawContours(cmask, [c], -1, 255, -1)
        contrast = cv2.mean(blackhat, mask=cmask)[0]

        conf = (0.35
                + 0.25 * min(1.0, elong / 12.0)
                + 0.20 * min(1.0, long_s / (0.4 * longest))
                + 0.20 * min(1.0, contrast / 60.0))

        found.append(("crack", conf, (x, y, x + bw, y + bh)))

    return found


# ------------------------------------------------------------
# POTHOLES  ->  dark, compact, roughly oval blobs
# ------------------------------------------------------------
def _find_potholes(gray, top):
    h, w = gray.shape

    g = cv2.GaussianBlur(gray, (9, 9), 0)
    roi = g[top:, :]
    thr = np.percentile(roi, 18)                    # darkest ~18% of the road area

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
        if frac < 0.004 or frac > 0.30:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(c))
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.65:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / float(max(1, bh))
        if aspect < 0.4 or aspect > 3.5:
            continue

        # darker than the surrounding road?
        cmask = np.zeros_like(gray)
        cv2.drawContours(cmask, [c], -1, 255, -1)
        ring = cv2.subtract(cv2.dilate(cmask, np.ones((41, 41), np.uint8)), cmask)
        inside = cv2.mean(g, mask=cmask)[0]
        around = cv2.mean(g, mask=ring)[0]
        contrast = (around - inside) / 255.0
        if contrast < 0.06:
            continue

        conf = (0.35
                + 0.35 * min(1.0, contrast / 0.25)
                + 0.20 * min(1.0, max(0.0, (solidity - 0.65) / 0.30))
                + 0.10 * min(1.0, frac / 0.03))

        found.append(("pothole", conf, (x, y, x + bw, y + bh)))

    return found


# ------------------------------------------------------------
# MAIN FUNCTION (used by app.py and compare_models.py)
# ------------------------------------------------------------
def detect_road_damage(image_bgr, min_conf=0.45, draw=True):
    """Returns (detections, annotated_image). Same format as the other models."""

    oh, ow = image_bgr.shape[:2]
    scale = min(1.0, MAX_SIDE / float(max(oh, ow)))

    if scale < 1.0:
        small = cv2.resize(image_bgr, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = image_bgr

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    top = int(gray.shape[0] * ROI_TOP)

    candidates = _find_potholes(gray, top) + _find_cracks(gray, top)
    candidates.sort(key=lambda c: c[1], reverse=True)

    kept = []
    for kind, conf, box in candidates:
        if conf < min_conf:
            continue
        if any(_iou(box, k[2]) > 0.4 for k in kept):     # remove duplicates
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
            p1, p2 = (d["x1"], d["y1"]), (d["x2"], d["y2"])
            cv2.rectangle(annotated, p1, p2, color, thick)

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
    dets, out = detect_road_damage(img)
    cv2.imwrite("opencv_test_result.jpg", out)
    print(f"{len(dets)} detections")
    for d in dets:
        print(d["damage_type"], d["confidence"], (d["x1"], d["y1"], d["x2"], d["y2"]))
    print("Saved: opencv_test_result.jpg")