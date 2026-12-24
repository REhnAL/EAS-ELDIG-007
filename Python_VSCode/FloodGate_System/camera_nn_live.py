
import cv2
import numpy as np
import pandas as pd
import joblib
import math
import time
import csv

from pathlib import Path
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "nn_results" / "floodgate_nn.joblib"

WIDTH = 800
HEIGHT = 600

CENTER_X = 400
LEFT_BOUND = 370
RIGHT_BOUND = 430

CAMERA_INDEX = 1

FEATURE_NAMES = [
    "detected",
    "center_x",
    "center_y",
    "area",
    "circularity",
    "aspect_ratio",
    "hue",
    "saturation",
    "value"
]

CLASS_NAMES = {
    0: "DOWN",
    1: "UP",
    2: "NO_OBJECT",
    3: "TRANSITION"
}

COLORS = {
    "UP": (0, 255, 0),
    "DOWN": (255, 150, 0),
    "TRANSITION": (0, 255, 255),
    "NO_OBJECT": (0, 0, 255)
}

# ==========================================
# LOAD NEURAL NETWORK
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

bundle = joblib.load(MODEL_PATH)

scaler = None
encoder = None

if isinstance(bundle, dict):
    print("Model keys:", list(bundle.keys()))

    model = bundle.get("model")

    if model is None:
        model = bundle.get("pipeline")

    if model is None:
        model = bundle.get("classifier")

    scaler = bundle.get("scaler")
    encoder = bundle.get("label_encoder")

    if model is None:
        raise ValueError("Model tidak ditemukan dalam bundle")

else:
    model = bundle

print("Neural Network berhasil dimuat!")

# ==========================================
# CAMERA CONNECTION
# ==========================================

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("DroidCam tidak terdeteksi!")

lower_blue = np.array([95, 70, 25])
upper_blue = np.array([135, 255, 255])

kernel = np.ones((5, 5), np.uint8)

# ==========================================
# CSV LOGGING
# ==========================================

log_dir = BASE_DIR / "live_results"
log_dir.mkdir(exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

log_path = log_dir / f"nn_live_{timestamp}.csv"

log_file = open(log_path, "w", newline="")
writer = csv.writer(log_file)

writer.writerow([
    "timestamp",
    *FEATURE_NAMES,
    "rule_state",
    "nn_state",
    "confidence",
    "agreement",
    "inference_ms",
    "fps"
])

previous_time = time.perf_counter()
last_log = 0

print("FLOODGATE - REALTIME NN")
print("Tekan Q untuk keluar")

# ==========================================
# MAIN LOOP
# ==========================================

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Frame kamera gagal dibaca")
            break

        frame = cv2.resize(frame, (WIDTH, HEIGHT))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(
            hsv, lower_blue, upper_blue
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        detected = 0
        cx = -1
        cy = -1
        area = 0.0
        circularity = 0.0
        aspect_ratio = 0.0
        hue = 0.0
        saturation = 0.0
        value = 0.0

        rule_state = "NO_OBJECT"

        if contours:

            cnt = max(contours, key=cv2.contourArea)

            candidate_area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)

            if candidate_area > 500 and perimeter > 0:

                detected = 1
                area = candidate_area

                circularity = (
                    4 * math.pi * area / perimeter**2
                )

                x, y, w, h = cv2.boundingRect(cnt)

                aspect_ratio = w / max(h, 1)

                M = cv2.moments(cnt)

                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx = x + w // 2
                    cy = y + h // 2

                mean_hsv = cv2.mean(hsv, mask=mask)

                hue = mean_hsv[0]
                saturation = mean_hsv[1]
                value = mean_hsv[2]

                if cx < LEFT_BOUND:
                    rule_state = "UP"

                elif cx > RIGHT_BOUND:
                    rule_state = "DOWN"

                else:
                    rule_state = "TRANSITION"

        # ==================================
        # NEURAL NETWORK INFERENCE
        # ==================================

        features = [
            detected,
            cx,
            cy,
            area,
            circularity,
            aspect_ratio,
            hue,
            saturation,
            value
        ]

        X = pd.DataFrame(
            [features],
            columns=FEATURE_NAMES
        )

        start_inference = time.perf_counter()

        if scaler is not None:
            X = scaler.transform(X)

        prediction = model.predict(X)[0]

        probabilities = model.predict_proba(X)[0]

        confidence = float(np.max(probabilities))

        if encoder is not None:
            prediction = encoder.inverse_transform(
                [prediction]
            )[0]

        if isinstance(prediction, (int, np.integer)):
            nn_state = CLASS_NAMES[int(prediction)]
        else:
            nn_state = str(prediction).upper()

        inference_ms = (
            time.perf_counter() - start_inference
        ) * 1000

        agreement = int(nn_state == rule_state)

        color = COLORS.get(
            nn_state, (255, 255, 255)
        )

        # ==================================
        # FPS
        # ==================================

        current_time = time.perf_counter()

        fps = 1 / max(
            current_time - previous_time, 0.000001
        )

        previous_time = current_time

        # ==================================
        # VISUALIZATION
        # ==================================

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (LEFT_BOUND, HEIGHT),
            (0, 100, 0),
            -1
        )

        cv2.rectangle(
            overlay,
            (RIGHT_BOUND, 0),
            (WIDTH, HEIGHT),
            (100, 50, 0),
            -1
        )

        cv2.rectangle(
            overlay,
            (LEFT_BOUND, 0),
            (RIGHT_BOUND, HEIGHT),
            (0, 150, 150),
            -1
        )

        frame = cv2.addWeighted(
            overlay, 0.15, frame, 0.85, 0
        )

        cv2.line(
            frame, (CENTER_X, 0),
            (CENTER_X, HEIGHT),
            (0, 255, 255), 2
        )

        for boundary in [LEFT_BOUND, RIGHT_BOUND]:

            cv2.line(
                frame,
                (boundary, 0),
                (boundary, HEIGHT),
                (0, 165, 255), 1
            )

        if detected:

            cv2.drawContours(
                frame, [cnt], -1, color, 2
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color, 2
            )

            cv2.circle(
                frame, (cx, cy),
                5, (0, 0, 255), -1
            )

        # Information panel

        cv2.rectangle(
            frame, (0, 0),
            (WIDTH, 145),
            (20, 20, 20), -1
        )

        lines = [
            ("FLOODGATE - NEURAL NETWORK", (255,255,255)),
            (f"NN Prediction: {nn_state}", color),
            (f"Confidence: {confidence*100:.2f}%", color),
            (f"Rule-based: {rule_state}", (220,220,220)),
            (
                f"Agreement: {'MATCH' if agreement else 'MISMATCH'}",
                (0,255,0) if agreement else (0,0,255)
            )
        ]

        for i, (text, text_color) in enumerate(lines):

            cv2.putText(
                frame, text,
                (15, 25 + i * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, text_color, 2
            )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (590, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255,255,255), 1
        )

        cv2.putText(
            frame,
            f"NN: {inference_ms:.2f} ms",
            (590, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255,255,255), 1
        )

        cv2.putText(
            frame, "UP ZONE (1)",
            (80, 520),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0,255,0), 2
        )

        cv2.putText(
            frame, "DOWN ZONE (0)",
            (510, 520),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255,150,0), 2
        )

        cv2.rectangle(
            frame, (0, 550),
            (WIDTH, HEIGHT),
            (20,20,20), -1
        )

        cv2.putText(
            frame,
            f"NN STATE: {nn_state}",
            (15, 583),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, color, 2
        )

        # ==================================
        # SAVE LOG AT APPROX. 10 HZ
        # ==================================

        if current_time - last_log >= 0.1:

            writer.writerow([
                datetime.now().isoformat(
                    timespec="milliseconds"
                ),
                *features,
                rule_state,
                nn_state,
                confidence,
                agreement,
                inference_ms,
                fps
            ])

            log_file.flush()
            last_log = current_time

        cv2.imshow("FLOODGATE - NN Live", frame)
        cv2.imshow("FLOODGATE - HSV Mask", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()
    log_file.close()

    print("Pengujian selesai")
    print("CSV tersimpan:", log_path)
