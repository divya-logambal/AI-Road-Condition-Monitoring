from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from datetime import datetime
import os, json, time, uuid, sqlite3, cv2, torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as T

from opencv_detector import detect_road_damage

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "results")
PREDICTION_FOLDER = os.path.join(RESULT_FOLDER, "prediction")
DB_PATH = os.path.join(BASE_DIR, "road_condition.db")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")

for folder in (UPLOAD_FOLDER, RESULT_FOLDER, PREDICTION_FOLDER):
    os.makedirs(folder, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# MODEL REGISTRY  -->  EDIT THE PATHS TO YOUR TRAINED WEIGHTS
# (this dictionary is what fills the model list in the sidebar)
# ============================================================
MODELS = {
    "yolov8": {
        "label": "YOLOv8", "icon": "fa-bolt", "type": "yolo",
        "tag": "One-stage • Fast", "color": "#00d9ff",
        "path": r"C:\Users\USER\Downloads\Road_Project\runs\detect\runs\detect\road_damage_model\weights\best.pt",
    },
    "yolov11": {
        "label": "YOLOv11", "icon": "fa-rocket", "type": "yolo",
        "tag": "One-stage • Latest", "color": "#8b5cf6",
        "path": r"C:\Users\USER\Downloads\Road_Project\runs\detect\road_damage_yolov11\weights\best.pt",
    },
    "fasterrcnn": {
        "label": "Faster R-CNN", "icon": "fa-brain", "type": "frcnn",
        "tag": "Two-stage • Accurate", "color": "#ff9d00",
        "path": r"C:\Users\USER\Downloads\Road_Project\runs\fasterrcnn\best_frcnn.pth",
        "num_classes": 4,
        "label_map": {1: "pothole", 2: "crack", 3: "other"},
    },
    "opencv": {
        "label": "OpenCV", "icon": "fa-eye", "type": "opencv",
        "tag": "Classical CV • No training", "color": "#00e89a",
        "path": None,     # no weights needed
    },
}
DEFAULT_MODEL_KEY = "yolov8"
_loaded = {}


def models_view():
    return {k: {**v, "available": (v["path"] is None) or os.path.exists(v["path"])}
            for k, v in MODELS.items()}


def load_frcnn(path, num_classes):
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def get_model(key):
    cfg = MODELS[key]

    if cfg["type"] == "opencv":          # nothing to load
        return None, cfg

    if key in _loaded:
        return _loaded[key], cfg
    if not os.path.exists(cfg["path"]):
        raise FileNotFoundError(f"{cfg['label']} weights not found. Train it first and fix the path in MODELS.")

    print(f"Loading {cfg['label']} ...")
    _loaded[key] = YOLO(cfg["path"]) if cfg["type"] == "yolo" else load_frcnn(cfg["path"], cfg["num_classes"])
    print(f"{cfg['label']} loaded.")
    return _loaded[key], cfg


print("\n=== AI ROADGUARD ===")
try:
    get_model(DEFAULT_MODEL_KEY)
except Exception as e:
    print("Default model not loaded:", e)


# ============================================================
# DATABASE
# ============================================================
def init_database():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, total_damage INTEGER,
            potholes INTEGER, cracks INTEGER, other_damage INTEGER, risk_level TEXT,
            risk_percentage INTEGER, road_status TEXT, date_time TEXT)
    """)
    cur.execute("PRAGMA table_info(detection_history)")
    cols = [r[1] for r in cur.fetchall()]
    if "risk_percentage" not in cols:
        cur.execute("ALTER TABLE detection_history ADD COLUMN risk_percentage INTEGER")
    if "road_status" not in cols:
        cur.execute("ALTER TABLE detection_history ADD COLUMN road_status TEXT")
    if "other_damage" not in cols:
        cur.execute("ALTER TABLE detection_history ADD COLUMN other_damage INTEGER DEFAULT 0")
    if "model_used" not in cols:
        cur.execute("ALTER TABLE detection_history ADD COLUMN model_used TEXT DEFAULT 'YOLOv8'")
    conn.commit()
    conn.close()


init_database()


def save_history(filename, total, potholes, cracks, other, level, pct, status, model_used):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO detection_history (filename, total_damage, potholes, cracks, other_damage,
        risk_level, risk_percentage, road_status, date_time, model_used)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (filename, total, potholes, cracks, other, level, pct, status,
         datetime.now().strftime("%d-%m-%Y %H:%M:%S"), model_used))
    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM detection_history ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    return rows


# ============================================================
# HELPERS
# ============================================================
def classify_damage(class_name):
    name = str(class_name).lower().strip()
    if "pothole" in name or name == "d40":
        return "pothole"
    if "crack" in name or name in ["d00", "d10", "d20"]:
        return "crack"
    return "other"


def calculate_risk(total):
    if total == 0:
        return {"level": "LOW", "percentage": 5, "status": "SAFE",
                "message": "No significant road damage detected."}
    if total <= 2:
        return {"level": "LOW", "percentage": 30 + (total - 1) * 10, "status": "SAFE",
                "message": "Minor road damage detected. Routine monitoring is recommended."}
    if total <= 5:
        return {"level": "MEDIUM", "percentage": 55 + (total - 3) * 7, "status": "NEEDS INSPECTION",
                "message": "Multiple road damages detected. Inspection and maintenance are recommended."}
    return {"level": "HIGH", "percentage": min(99, 80 + (total - 6) * 3), "status": "HIGH RISK",
            "message": "High number of road damages detected. Immediate maintenance is recommended."}


def save_upload(file):
    original = secure_filename(file.filename) or "image.jpg"
    unique = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:8] + "_" + original
    path = os.path.join(UPLOAD_FOLDER, unique)
    file.save(path)
    return original, unique, path


def run_yolo(model_obj, path, conf=0.45):
    res = model_obj.predict(source=path, conf=conf, iou=0.45, imgsz=1024,
                            max_det=20, device="cpu", save=False, verbose=False)[0]
    dets = []
    if res.boxes is not None:
        for box in res.boxes:
            c = float(box.conf[0])
            if c < conf:
                continue
            name = model_obj.names[int(box.cls[0])]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            dets.append({"class_name": str(name), "damage_type": classify_damage(name),
                         "confidence": round(c * 100, 1), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return dets, res.plot(conf=True, labels=True, boxes=True, line_width=2)


FRCNN_COLORS = {"pothole": (32, 176, 255), "crack": (122, 93, 255), "other": (0, 217, 255)}


def run_frcnn(model_obj, cfg, path, conf=0.45):
    bgr = cv2.imread(path)
    tensor = T.ToTensor()(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model_obj(tensor)[0]
    dets, annotated = [], bgr.copy()
    for box, score, lid in zip(pred["boxes"].cpu().numpy(), pred["scores"].cpu().numpy(),
                               pred["labels"].cpu().numpy()):
        if score < conf:
            continue
        dtype = cfg["label_map"].get(int(lid), "other")
        x1, y1, x2, y2 = map(int, box)
        dets.append({"class_name": dtype, "damage_type": dtype,
                     "confidence": round(float(score) * 100, 1), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        color = FRCNN_COLORS.get(dtype, (255, 255, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{dtype} {score * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return dets, annotated


def run_opencv(path, conf=0.45):
    image = cv2.imread(path)
    if image is None:
        raise ValueError("Could not read the image file.")
    return detect_road_damage(image, min_conf=conf)


def analyze_image(key, path):
    model_obj, cfg = get_model(key)
    start = time.time()
    if cfg["type"] == "yolo":
        dets, annotated = run_yolo(model_obj, path)
    elif cfg["type"] == "frcnn":
        dets, annotated = run_frcnn(model_obj, cfg, path)
    else:
        dets, annotated = run_opencv(path)
    time_ms = round((time.time() - start) * 1000)

    p = sum(d["damage_type"] == "pothole" for d in dets)
    c = sum(d["damage_type"] == "crack" for d in dets)
    o = sum(d["damage_type"] == "other" for d in dets)
    total = p + c + o
    risk = calculate_risk(total)

    fname = "result_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:8] + ".jpg"
    result_image = None
    try:
        cv2.imwrite(os.path.join(PREDICTION_FOLDER, fname), annotated)
        result_image = "/results/prediction/" + fname
    except Exception as e:
        print("Result image error:", e)

    return {
        "label": cfg["label"], "detections": dets, "potholes": p, "cracks": c, "other_damage": o,
        "total_damage": total, "risk_level": risk["level"], "risk_percentage": risk["percentage"],
        "road_status": risk["status"], "risk_message": risk["message"], "result_image": result_image,
        "time_ms": time_ms,
        "avg_conf": round(sum(d["confidence"] for d in dets) / len(dets), 1) if dets else 0,
    }


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return []
    try:
        with open(METRICS_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    out = []
    for r in data:
        cfg = next((v for v in MODELS.values() if v["label"] == r.get("model")), {})
        prec = r.get("precision")
        out.append({
            "model": r.get("model"), "color": cfg.get("color", "#00d9ff"),
            "icon": cfg.get("icon", "fa-microchip"), "tag": cfg.get("tag", ""),
            "group": "classical" if cfg.get("type") == "opencv" else "dl",
            "map50": float(r.get("mAP50", 0)), "map5095": float(r.get("mAP50-95", 0)),
            "precision": float(prec) if isinstance(prec, (int, float)) else None,
            "recall": float(r.get("recall", 0)), "fps": float(r.get("fps", 0)), "best": False,
        })
    return out


def render_page(page, **kw):
    all_metrics = load_metrics() if page == "compare" else []
    dl_metrics = [m for m in all_metrics if m["group"] == "dl"]
    cv_metrics = [m for m in all_metrics if m["group"] == "classical"]
    if dl_metrics:
        max(dl_metrics, key=lambda m: m["map50"])["best"] = True
    ctx = dict(page=page, models=models_view(), selected_model=kw.pop("selected_model", DEFAULT_MODEL_KEY),
               history=get_history() if page == "detect" else [],
               metrics=dl_metrics, cv_metrics=cv_metrics, result=False, error=None)
    ctx.update(kw)
    return render_template("index.html", **ctx)


# ============================================================
# ROUTES
# ============================================================
@app.route("/")
def home():
    return render_page("detect")


@app.route("/predict", methods=["POST"])
def predict():
    key = request.form.get("model", DEFAULT_MODEL_KEY)
    if key not in MODELS:
        key = DEFAULT_MODEL_KEY
    file = request.files.get("image")
    if not file or file.filename == "":
        return render_page("detect", selected_model=key, error="Please select a road image.")

    original, unique, path = save_upload(file)
    try:
        r = analyze_image(key, path)
    except Exception as e:
        print("PREDICTION ERROR:", e)
        return render_page("detect", selected_model=key, error=f"{e}")

    save_history(original, r["total_damage"], r["potholes"], r["cracks"], r["other_damage"],
                 r["risk_level"], r["risk_percentage"], r["road_status"], r["label"])
    print(f"{r['label']} -> total {r['total_damage']} | {r['risk_level']} | {r['time_ms']} ms")

    return render_page("detect", selected_model=key, result=True, model_used=r["label"],
                       original_filename=original, **r)


@app.route("/compare")
def compare():
    return render_page("compare")


@app.route("/compare_predict", methods=["POST"])
def compare_predict():
    file = request.files.get("image")
    if not file or file.filename == "":
        return render_page("compare", error="Please select a road image.")

    original, unique, path = save_upload(file)
    results = []
    for key, cfg in MODELS.items():
        item = {"key": key, "label": cfg["label"], "icon": cfg["icon"], "tag": cfg["tag"],
                "color": cfg["color"], "error": None, "badges": [],
                "group": "classical" if cfg["type"] == "opencv" else "dl"}
        try:
            r = analyze_image(key, path)
            for k in ("total_damage", "potholes", "cracks", "other_damage", "risk_level",
                      "risk_percentage", "time_ms", "avg_conf", "result_image"):
                item[k] = r[k]
        except Exception as e:
            item["error"] = str(e)
        results.append(item)

    for grp in ("dl", "classical"):
        ok = [r for r in results if r["group"] == grp and not r["error"]]
        if len(ok) > 1:
            min(ok, key=lambda r: r["time_ms"])["badges"].append("Fastest")
            with_det = [r for r in ok if r["total_damage"] > 0]
            if with_det:
                max(with_det, key=lambda r: r["total_damage"])["badges"].append("Most detections")
                max(with_det, key=lambda r: r["avg_conf"])["badges"].append("Highest confidence")

    return render_page("compare", compare_results=results, original_url="/uploads/" + unique)


@app.route("/results/<path:filename>")
def serve_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    print("\nOpen browser: http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)