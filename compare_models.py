import os
import sys
import csv
import json
import time
import glob

import cv2
import torch
import yaml
import torchvision.transforms as T
from PIL import Image
from torchvision.ops import box_iou
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from ultralytics import YOLO

from opencv_detector import detect_road_damage


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Leave these as None -> auto-detected from your dataset folder.
# Set them manually ONLY if auto-detect fails.
DATA_YAML = None
VAL_IMAGES = None
VAL_LABELS = None

# Same weight paths as app.py
MODELS = [
    {
        "name": "YOLOv8",
        "type": "yolo",
        "path": r"C:\Users\USER\Downloads\Road_Project\runs\detect\runs\detect\road_damage_model\weights\best.pt",
    },
    {
        "name": "YOLOv11",
        "type": "yolo",
        "path": r"C:\Users\USER\Downloads\Road_Project\runs\detect\road_damage_yolov11\weights\best.pt",
    },
    {
        "name": "Faster R-CNN",
        "type": "frcnn",
        "path": r"C:\Users\USER\Downloads\Road_Project\runs\fasterrcnn\best_frcnn.pth",
        "num_classes": 4,   # background + pothole + crack + other (same as app.py)
    },
    {
        "name": "OpenCV",
        "type": "opencv",
        "path": None,       # classical CV, no weights needed
    },
]

CONF_THRESHOLD = 0.45     # same threshold the website uses (precision / recall)
IOU_THRESHOLD = 0.5       # detection is correct if IoU >= 0.5
IMGSZ = 640               # YOLO inference size
MAX_IMAGES = 300          # limit images so CPU run is quick. None = ALL images

OUTPUT_JSON = os.path.join(BASE_DIR, "model_metrics.json")
OUTPUT_CSV = os.path.join(BASE_DIR, "model_metrics.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Unified label ids used for ALL models (fair comparison)
LABEL_IDS = {"pothole": 1, "crack": 2, "other": 3}


# ============================================================
# CLASS MAPPING (same logic as app.py)
# ============================================================

def name_to_label(class_name):
    name = str(class_name).lower().strip()
    if "pothole" in name or name == "d40":
        return LABEL_IDS["pothole"]
    if "crack" in name or name in ["d00", "d10", "d20"]:
        return LABEL_IDS["crack"]
    return LABEL_IDS["other"]


# ============================================================
# AUTO-DETECT DATASET (yaml, val images, val labels)
# ============================================================

def find_data_yaml():

    if DATA_YAML and os.path.exists(DATA_YAML):
        return DATA_YAML

    found = glob.glob(os.path.join(BASE_DIR, "*.yaml"))
    found += glob.glob(os.path.join(BASE_DIR, "dataset", "**", "*.yaml"), recursive=True)

    for path in found:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict) and "names" in data and (
                "val" in data or "valid" in data or "test" in data
            ):
                return path
        except Exception:
            continue

    return None


def images_to_labels(img_dir):
    parts = os.path.normpath(img_dir).split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return os.sep.join(parts)
    return None


def resolve_dataset(yaml_path):

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data["names"]
    if isinstance(names, list):
        class_names = {i: str(n) for i, n in enumerate(names)}
    else:
        class_names = {int(k): str(v) for k, v in names.items()}

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))

    val = data.get("val") or data.get("valid") or data.get("test")
    if isinstance(val, list):
        val = val[0]

    # ---------- validation images folder ----------
    img_dir = VAL_IMAGES

    if not img_dir and val:

        bases = []
        p = data.get("path")
        if p:
            bases.append(p if os.path.isabs(p) else os.path.join(yaml_dir, p))
        bases += [yaml_dir, BASE_DIR]

        stripped = str(val).replace("\\", "/")
        while stripped.startswith("../") or stripped.startswith("./"):
            stripped = stripped[3:] if stripped.startswith("../") else stripped[2:]

        for b in bases:
            for v in (val, stripped):
                cand = os.path.normpath(os.path.join(b, v))
                if os.path.isdir(cand):
                    img_dir = cand
                    break
            if img_dir:
                break

    # ---------- validation labels folder ----------
    lbl_dir = VAL_LABELS or (images_to_labels(img_dir) if img_dir else None)

    return class_names, img_dir, lbl_dir


# ============================================================
# LOAD VALIDATION DATA (YOLO txt labels -> pixel boxes)
# ============================================================

def load_samples(img_dir, lbl_dir, class_names):

    files = sorted(
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    if MAX_IMAGES:
        files = files[:MAX_IMAGES]

    samples = []

    for fname in files:

        img_path = os.path.join(img_dir, fname)
        label_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")

        w, h = Image.open(img_path).size

        boxes, labels = [], []

        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue

                    cls_id = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])

                    boxes.append([
                        (xc - bw / 2) * w, (yc - bh / 2) * h,
                        (xc + bw / 2) * w, (yc + bh / 2) * h,
                    ])
                    labels.append(name_to_label(class_names.get(cls_id, "other")))

        samples.append({
            "path": img_path,
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        })

    return samples


# ============================================================
# PREDICTORS  (each returns boxes, scores, labels for one image)
# ============================================================

def empty_prediction():
    return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.int64)


def make_yolo_predictor(path):

    model = YOLO(path)

    def predict(img_path):
        r = model.predict(
            source=img_path, conf=0.001, iou=0.6, imgsz=IMGSZ,
            max_det=100, device=YOLO_DEVICE, verbose=False
        )[0]

        if r.boxes is None or len(r.boxes) == 0:
            return empty_prediction()

        boxes = r.boxes.xyxy.cpu()
        scores = r.boxes.conf.cpu()
        labels = torch.tensor(
            [name_to_label(model.names[int(c)]) for c in r.boxes.cls.cpu()],
            dtype=torch.int64
        )
        return boxes, scores, labels

    return predict


def make_frcnn_predictor(path, num_classes):

    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.roi_heads.score_thresh = 0.01
    model.to(DEVICE)
    model.eval()

    to_tensor = T.ToTensor()

    def predict(img_path):
        img = Image.open(img_path).convert("RGB")
        tensor = to_tensor(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(tensor)[0]
        return out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu()

    return predict


def make_opencv_predictor():

    def predict(img_path):
        image = cv2.imread(img_path)
        if image is None:
            return empty_prediction()

        dets, _ = detect_road_damage(image, min_conf=0.05, draw=False)

        if not dets:
            return empty_prediction()

        boxes = torch.tensor([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in dets], dtype=torch.float32)
        scores = torch.tensor([d["confidence"] / 100.0 for d in dets], dtype=torch.float32)
        labels = torch.tensor([name_to_label(d["damage_type"]) for d in dets], dtype=torch.int64)
        return boxes, scores, labels

    return predict


# ============================================================
# PRECISION / RECALL AT A FIXED CONFIDENCE
# ============================================================

def match_counts(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels):

    keep = pred_scores >= CONF_THRESHOLD
    pred_boxes, pred_scores, pred_labels = pred_boxes[keep], pred_scores[keep], pred_labels[keep]

    order = torch.argsort(pred_scores, descending=True)
    pred_boxes, pred_labels = pred_boxes[order], pred_labels[order]

    tp = fp = 0
    matched = set()

    ious = box_iou(pred_boxes, gt_boxes) if (len(pred_boxes) and len(gt_boxes)) else None

    for i in range(len(pred_boxes)):

        best_j, best_iou = -1, IOU_THRESHOLD

        if ious is not None:
            for j in range(len(gt_boxes)):
                if j in matched or gt_labels[j] != pred_labels[i]:
                    continue
                if ious[i, j] >= best_iou:
                    best_iou, best_j = float(ious[i, j]), j

        if best_j >= 0:
            matched.add(best_j)
            tp += 1
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched)
    return tp, fp, fn


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate(name, predict, samples):

    print(f"\n>>> Evaluating {name} on {len(samples)} images ...")

    predict(samples[0]["path"])   # warm-up (first call is always slow)

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    tp = fp = fn = 0
    total_time = 0.0

    for idx, s in enumerate(samples, start=1):

        start = time.perf_counter()
        boxes, scores, labels = predict(s["path"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time += time.perf_counter() - start

        metric.update(
            [{"boxes": boxes, "scores": scores, "labels": labels}],
            [{"boxes": s["boxes"], "labels": s["labels"]}],
        )

        a, b, c = match_counts(boxes, scores, labels, s["boxes"], s["labels"])
        tp, fp, fn = tp + a, fp + b, fn + c

        if idx % 50 == 0 or idx == len(samples):
            print(f"    {idx}/{len(samples)} images done")

    res = metric.compute()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fps = len(samples) / total_time if total_time > 0 else 0.0

    return {
        "model": name,
        "mAP50": round(max(0.0, float(res["map_50"])), 4),
        "mAP50-95": round(max(0.0, float(res["map"])), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "fps": round(fps, 2),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("   AI ROADGUARD  -  MODEL COMPARISON")
    print("=" * 70)
    print("Device:", DEVICE)

    yaml_path = find_data_yaml()

    if not yaml_path:
        print("\nERROR: dataset yaml not found (searched Road_Project and Road_Project\\dataset).")
        print("Set DATA_YAML = r'full\\path\\to\\your\\data.yaml' at the top of this file.")
        sys.exit(1)

    class_names, img_dir, lbl_dir = resolve_dataset(yaml_path)

    print("Dataset yaml   :", yaml_path)
    print("Dataset classes:", class_names)
    print("Val images     :", img_dir)
    print("Val labels     :", lbl_dir)

    if not img_dir or not os.path.isdir(img_dir) or not lbl_dir or not os.path.isdir(lbl_dir):
        print("\nERROR: validation image/label folders not found.")
        print("Set VAL_IMAGES and VAL_LABELS manually at the top of this file.")
        sys.exit(1)

    samples = load_samples(img_dir, lbl_dir, class_names)

    if not samples:
        print("\nERROR: no images found in", img_dir)
        sys.exit(1)

    print(f"Validation images used: {len(samples)}")

    results = []

    for cfg in MODELS:

        if cfg["path"] is not None and not os.path.exists(cfg["path"]):
            print(f"\n[skip] {cfg['name']}: weights not found at\n       {cfg['path']}")
            continue

        try:
            if cfg["type"] == "yolo":
                predictor = make_yolo_predictor(cfg["path"])
            elif cfg["type"] == "frcnn":
                predictor = make_frcnn_predictor(cfg["path"], cfg["num_classes"])
            else:
                predictor = make_opencv_predictor()

            results.append(evaluate(cfg["name"], predictor, samples))

        except Exception as e:
            print(f"\n[error] {cfg['name']} failed: {e}")

    if not results:
        print("\nNo model could be evaluated. Check the weight paths in MODELS.")
        sys.exit(1)

    print("\n" + "=" * 78)
    print(f"{'MODEL':<15}{'mAP50':<10}{'mAP50-95':<12}{'PRECISION':<12}{'RECALL':<10}{'FPS':<8}")
    print("=" * 78)
    for r in results:
        print(f"{r['model']:<15}{r['mAP50']:<10}{r['mAP50-95']:<12}{r['precision']:<12}{r['recall']:<10}{r['fps']:<8}")
    print("=" * 78)

    best_acc = max(results, key=lambda r: r["mAP50"])
    best_speed = max(results, key=lambda r: r["fps"])
    print(f"Most accurate (mAP50): {best_acc['model']}")
    print(f"Fastest (FPS)        : {best_speed['model']}")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved: {OUTPUT_JSON}")
    print(f"Saved: {OUTPUT_CSV}")
    print("Now run 'python app.py' and open the Comparison page.")


if __name__ == "__main__":
    main()