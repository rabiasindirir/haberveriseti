import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models

EMOTIONS = ["kaygi", "ofke", "uzuntu", "saskinlik", "mutlu", "notr"]
IMG_SIZE = (48, 48)
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "emotion_cnn.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"


def normalize_gray_image(pil_img: Image.Image) -> np.ndarray:
    gray = pil_img.convert("L").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    auto = ImageOps.autocontrast(gray, cutoff=2)
    eq = ImageOps.equalize(auto)
    arr = np.asarray(eq, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def generate_facial_feature_dataset(n_samples_per_class=110, seed=42):
    """Yüz bölgelerine (üst kaş/göz/ağız) karşılık gelen mimik desenleri üretir."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    h, w = IMG_SIZE

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1)) * 2.0 - 1.0
    ny = (yy / max(1, h - 1)) * 2.0 - 1.0

    for label_idx, emo in enumerate(EMOTIONS):
        for _ in range(n_samples_per_class):
            j_x = float(rng.uniform(-0.08, 0.08))
            j_y = float(rng.uniform(-0.08, 0.08))
            px = nx - j_x
            py = ny - j_y

            if emo == "mutlu":
                # Yanak/ağız bölgesinde yukarı kıvrımlı parlaklık ve göz çevresi yumuşaklığı
                mouth_arc = np.exp(-(((py - (0.36 - 0.35 * (px**2))) ** 2) / 0.025))
                cheek_lift = np.exp(-(((np.abs(px) - 0.38) ** 2 + (py - 0.12) ** 2) / 0.04))
                img = 0.42 + 0.42 * mouth_arc + 0.18 * cheek_lift

            elif emo == "ofke":
                # Kaş çatma: iç kaş bölgesinde aşağı/içe koyulaşma ve gergin ağız hattı
                brow_furrow = np.exp(-(((np.abs(px) - 0.22) ** 2 + (py + 0.34) ** 2) / 0.03))
                mouth_line = np.exp(-(((py - 0.42) ** 2 + (px * 1.4) ** 2) / 0.02))
                img = 0.56 - 0.38 * brow_furrow - 0.18 * mouth_line

            elif emo == "kaygi":
                # Kaş ortasında yükselme ve göz/ağız çevresinde mikro dalgalanma
                brow_raise = np.exp(-(((px * 1.3) ** 2 + (py + 0.40) ** 2) / 0.035))
                jitter = 0.09 * np.sin(px * 16.0) * np.cos(py * 12.0)
                img = 0.48 + 0.22 * brow_raise + jitter

            elif emo == "uzuntu":
                # Aşağı eğimli kaş/ağız ve alt bölgede koyu ton
                sad_brow = np.exp(-(((np.abs(px) - 0.32) ** 2 + (py + 0.25) ** 2) / 0.04))
                sad_mouth = np.exp(-(((py - (0.35 + 0.30 * (px**2))) ** 2) / 0.025))
                img = 0.50 - 0.22 * sad_brow - 0.20 * sad_mouth

            elif emo == "saskinlik":
                # Göz ve ağız merkezlerinde belirgin açıklık/odak halkaları
                left_eye = np.exp(-(((px + 0.32) ** 2 + (py + 0.22) ** 2) / 0.022))
                right_eye = np.exp(-(((px - 0.32) ** 2 + (py + 0.22) ** 2) / 0.022))
                open_mouth = np.exp(-(((px) ** 2 + (py - 0.40) ** 2) / 0.03))
                img = 0.34 + 0.42 * (left_eye + right_eye) + 0.46 * open_mouth

            else:  # notr
                img = 0.50 + 0.05 * np.exp(-((py - 0.36) ** 2 + (px * 1.2) ** 2) / 0.04)

            noise = rng.normal(0.0, 0.05, size=(h, w)).astype(np.float32)
            sample = np.clip(img + noise, 0.0, 1.0)
            X.append(np.expand_dims(sample, axis=-1))
            y.append(label_idx)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def build_cnn_model(num_classes=len(EMOTIONS)):
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.15),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.20),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),

        layers.Dropout(0.25),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.15),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(epochs=10):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_all, y_all = generate_facial_feature_dataset(n_samples_per_class=110, seed=42)
    split = int(len(X_all) * 0.8)
    X_train, y_train = X_all[:split], y_all[:split]
    X_test, y_test = X_all[split:], y_all[split:]

    model = build_cnn_model(len(EMOTIONS))
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=32,
        verbose=0,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(EMOTIONS))),
        target_names=EMOTIONS,
        output_dict=True,
        zero_division=0,
    )

    model.save(MODEL_PATH)

    metrics_payload = {
        "model_name": "AegisSense-MimicAudioCNN v2.0",
        "dataset": "Mimik & Yüz Bölgesi Veri Seti",
        "epochs": epochs,
        "test_samples": int(len(y_test)),
        "test_accuracy": round(float(test_acc) * 100, 2),
        "test_loss": round(float(test_loss), 4),
        "macro_f1": round(macro_f1 * 100, 2),
        "weighted_f1": round(weighted_f1 * 100, 2),
        "per_class_f1": {
            emo: round(float(report[emo]["f1-score"]) * 100, 2) for emo in EMOTIONS if emo in report
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload


if __name__ == "__main__":
    result = train_and_evaluate(epochs=10)
    print(json.dumps(result, ensure_ascii=False, indent=2))