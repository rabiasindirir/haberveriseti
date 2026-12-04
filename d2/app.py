import base64
from datetime import datetime
import io
import json
import shutil
import traceback
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, jsonify, render_template, request
import tensorflow as tf

from train_model import (
    CUSTOM_DIR,
    EMOTIONS,
    IMG_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    train_and_evaluate,
)

app = Flask(__name__)

STRESS_WEIGHTS = {
    "kaygi": 82,
    "ofke": 86,
    "uzuntu": 72,
    "saskinlik": 55,
    "mutlu": 20,
    "notr": 38,
}


def ensure_model_ready():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_evaluate(epochs=8)
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


MODEL, MODEL_METRICS = ensure_model_ready()


def preprocess_base64_image(data_url: str) -> tuple[np.ndarray, Image.Image]:
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError("Boş görüntü verisi")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw_bytes = base64.b64decode(encoded, validate=False)
    with Image.open(io.BytesIO(raw_bytes)) as raw_im:
        pil_img = ImageOps.autocontrast(raw_im.convert("L")).resize(IMG_SIZE)
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=(0, -1)), pil_img


def synthetic_frame_for_emotion(emotion_key: str) -> np.ndarray:
    h, w = IMG_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1)) * 2.0 - 1.0
    ny = (yy / max(1, h - 1)) * 2.0 - 1.0

    if emotion_key == "kaygi":
        img = 0.45 + 0.25 * np.sin(nx * 14.0) * np.cos(ny * 10.0)
    elif emotion_key == "ofke":
        img = 0.35 + 0.45 * np.clip(1.0 - np.abs(ny + 0.35) * 2.2, 0.0, 1.0) * (1.0 - 0.4 * np.abs(nx))
    elif emotion_key == "uzuntu":
        img = 0.25 + 0.35 * np.clip((ny + 0.6) * 0.8, 0.0, 1.0)
    elif emotion_key == "saskinlik":
        r = np.sqrt(nx**2 + ny**2)
        img = 0.30 + 0.50 * np.exp(-((r - 0.35) ** 2) / 0.04)
    elif emotion_key == "mutlu":
        smile_curve = ny - (0.35 - 0.45 * (nx**2))
        img = 0.35 + 0.50 * np.exp(-(smile_curve**2) / 0.03)
    else:
        img = 0.50 + 0.08 * np.sin(nx * 3.0)

    return np.clip(img, 0.0, 1.0).reshape(1, h, w, 1).astype(np.float32)


def get_custom_counts() -> dict:
    counts = {}
    for emo in EMOTIONS:
        folder = CUSTOM_DIR / emo
        counts[emo] = len(list(folder.glob("*.png"))) if folder.exists() else 0
    return counts


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    payload = dict(MODEL_METRICS)
    payload["custom_counts"] = get_custom_counts()
    payload["total_custom"] = sum(payload["custom_counts"].values())
    return jsonify(payload)


@app.route("/api/calibrate", methods=["POST"])
def calibrate_emotion():
    global MODEL, MODEL_METRICS
    try:
        payload = request.get_json(silent=True) or {}
        images = payload.get("images") or []
        single_image = payload.get("image")
        if single_image and not images:
            images = [single_image]

        emotion_key = payload.get("emotion", "notr")
        if emotion_key not in EMOTIONS or not isinstance(images, list) or len(images) == 0:
            return jsonify({"ok": False, "error": "Geçersiz duygu veya kamera karesi"}), 400

        emo_dir = CUSTOM_DIR / emotion_key
        emo_dir.mkdir(parents=True, exist_ok=True)

        saved_count = 0
        for idx, data_url in enumerate(images):
            _, pil_img = preprocess_base64_image(data_url)
            fname = f"{emotion_key}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{idx}.png"
            pil_img.save(emo_dir / fname)
            saved_count += 1

        counts = get_custom_counts()
        total_samples = sum(counts.values())

        trained_now = False
        if total_samples >= 6:
            MODEL_METRICS = train_and_evaluate(epochs=8)
            MODEL = tf.keras.models.load_model(MODEL_PATH)
            trained_now = True

        return jsonify({
            "ok": True,
            "saved_emotion": emotion_key,
            "saved_now": saved_count,
            "custom_counts": counts,
            "total_custom": total_samples,
            "trained": trained_now,
            "metrics": MODEL_METRICS,
        })
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/reset_calibration", methods=["POST"])
def reset_calibration():
    global MODEL, MODEL_METRICS
    try:
        if CUSTOM_DIR.exists():
            shutil.rmtree(CUSTOM_DIR)
        MODEL_METRICS = train_and_evaluate(epochs=8)
        MODEL = tf.keras.models.load_model(MODEL_PATH)
        return jsonify({
            "ok": True,
            "metrics": MODEL_METRICS,
            "custom_counts": get_custom_counts(),
        })
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/predict_emotion", methods=["POST"])
def predict_emotion():
    try:
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        simulated_emotion = payload.get("emotion", "kaygi")
        if simulated_emotion not in EMOTIONS:
            simulated_emotion = "notr"

        news_tension = int(payload.get("news_tension", 70))
        news_tension = max(0, min(100, news_tension))

        if image_data:
            inp, _ = preprocess_base64_image(image_data)
            total_custom = sum(get_custom_counts().values())
            source = (
                "Canlı Kamera (Kişisel CNN)"
                if total_custom >= 6
                else "Canlı Kamera (Kalibrasyon Önerilir)"
            )
        else:
            inp = synthetic_frame_for_emotion(simulated_emotion)
            source = "Manuel / Simülasyon Seçimi"

        raw_probs = MODEL.predict(inp, verbose=0)[0]
        pct_probs = {
            emo: int(round(float(prob) * 100))
            for emo, prob in zip(EMOTIONS, raw_probs)
        }

        diff = 100 - sum(pct_probs.values())
        top_emo = max(pct_probs, key=pct_probs.get)
        pct_probs[top_emo] = max(0, pct_probs[top_emo] + diff)

        weighted_emotion_stress = sum(
            (pct_probs[emo] / 100.0) * STRESS_WEIGHTS[emo] for emo in EMOTIONS
        )
        stress_index = int(
            np.clip(round(weighted_emotion_stress * 0.65 + news_tension * 0.35), 10, 98)
        )

        return jsonify({
            "ok": True,
            "dominant_emotion": top_emo,
            "confidence": pct_probs[top_emo],
            "probs": pct_probs,
            "stress_index": stress_index,
            "source": source,
        })
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)