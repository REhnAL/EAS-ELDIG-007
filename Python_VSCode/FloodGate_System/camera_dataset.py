
import cv2
import numpy as np
import math
import csv
import time
import uuid
from pathlib import Path
from collections import Counter
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================

WIDTH = 800
HEIGHT = 600

CENTER_X = 400
DEADBAND = 30

LEFT_LIMIT = CENTER_X - DEADBAND
RIGHT_LIMIT = CENTER_X + DEADBAND

TARGET = 500
SAMPLE_INTERVAL = 0.2

CSV_FILE = Path(__file__).with_name("camera_dataset.csv")

SESSION_ID = uuid.uuid4().hex[:12]

CLASSES = {
    0: "DOWN",
    1: "UP",
    2: "NO_OBJECT",
    3: "TRANSITION"
}

COLORS = {
    0: (255, 150, 0),
    1: (0, 255, 0),
    2: (0, 0, 255),
    3: (0, 255, 255)
}

FIELDS = [
    "timestamp",
    "session_id",
    "detected",
    "center_x",
    "center_y",
    "area",
    "circularity",
    "aspect_ratio",
    "hue",
    "saturation",
    "value",
    "label",
    "class_name"
]

lower_blue = np.array([95, 70, 25])
upper_blue = np.array([135, 255, 255])

kernel = np.ones((5, 5), np.uint8)

# ==========================================
# CAMERA INITIALIZATION
# ==========================================

cap = None

for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:

    camera = cv2.VideoCapture(1, backend)

    if camera.isOpened():
        ret, frame = camera.read()

        if ret and frame is not None:
            cap = camera
            break

    camera.release()

if cap is None:
    print("ERROR: DroidCam gagal dibuka!")
    raise SystemExit

# ==========================================
# LOAD EXISTING DATASET
# ==========================================

counts = Counter()

if CSV_FILE.exists() and CSV_FILE.stat().st_size > 0:

    with open(CSV_FILE, "r", newline="") as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDS:
            cap.release()
            raise SystemExit("Format CSV lama tidak sesuai.")

        for row in reader:
            counts[int(row["label"])] += 1

new_file = (
    not CSV_FILE.exists()
    or CSV_FILE.stat().st_size == 0
)

file = open(CSV_FILE, "a", newline="")

writer = csv.DictWriter(file, fieldnames=FIELDS)

if new_file:
    writer.writeheader()
    file.flush()

# ==========================================
# RECORDING VARIABLES
# ==========================================

active_label = None
last_sample = 0

print("=" * 45)
print("FLOODGATE - DATASET COLLECTION")
print("=" * 45)
print("0 : Record DOWN")
print("1 : Record UP")
print("2 : Record NO_OBJECT")
print("3 : Record TRANSITION")
print("S : Stop recording")
print("Q : Save and exit")
print("=" * 45)
print("Session:", SESSION_ID)
print("File:", CSV_FILE)

# ==========================================
# MAIN LOOP
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("ERROR: Camera disconnected")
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

        # Default features
        detected = 0

        cx = -1
        cy = -1

        area = 0.0
        circularity = 0.0
        aspect_ratio = 0.0

        hue = 0.0
        saturation = 0.0
        value = 0.0

        # ==================================
        # FEATURE EXTRACTION
        # ==================================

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

                aspect_ratio = w / h

                M = cv2.moments(cnt)

                if M["m00"] != 0:

                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                else:

                    cx = x + w // 2
                    cy = y + h // 2

                object_mask = np.zeros_like(mask)

                cv2.drawContours(
                    object_mask, [cnt], -1, 255, -1
                )

                object_mask = cv2.bitwise_and(
                    object_mask, mask
                )

                mean_hsv = cv2.mean(
                    hsv, mask=object_mask
                )

                hue = mean_hsv[0]
                saturation = mean_hsv[1]
                value = mean_hsv[2]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0), 2
                )

                cv2.circle(
                    frame, (cx, cy),
                    5, (0, 0, 255), -1
                )

        # ==================================
        # RULE-BASED REFERENCE
        # ==================================

        if not detected:
            reference = 2

        elif cx < LEFT_LIMIT:
            reference = 1

        elif cx > RIGHT_LIMIT:
            reference = 0

        else:
            reference = 3

        # ==================================
        # DATA RECORDING
        # ==================================

        now = time.monotonic()

        if active_label is not None:

            if counts[active_label] >= TARGET:

                print(
                    CLASSES[active_label],
                    "TARGET COMPLETE"
                )

                active_label = None

            elif now - last_sample >= SAMPLE_INTERVAL:

                # Label tetap berasal dari operator.
                # Jangan menggantinya dengan reference.

                writer.writerow({
                    "timestamp": datetime.now().isoformat(
                        timespec="milliseconds"
                    ),
                    "session_id": SESSION_ID,
                    "detected": detected,
                    "center_x": cx,
                    "center_y": cy,
                    "area": round(area, 3),
                    "circularity": round(circularity, 5),
                    "aspect_ratio": round(aspect_ratio, 5),
                    "hue": round(hue, 3),
                    "saturation": round(saturation, 3),
                    "value": round(value, 3),
                    "label": active_label,
                    "class_name": CLASSES[active_label]
                })

                file.flush()

                counts[active_label] += 1

                last_sample = now

                print(
                    f"{CLASSES[active_label]}: "
                    f"{counts[active_label]}/{TARGET}"
                )

        # ==================================
        # ZONE VISUALIZATION
        # ==================================

        overlay = frame.copy()

        cv2.rectangle(
            overlay, (0, 0),
            (LEFT_LIMIT-1, HEIGHT-1),
            COLORS[1], -1
        )

        cv2.rectangle(
            overlay, (LEFT_LIMIT, 0),
            (RIGHT_LIMIT, HEIGHT-1),
            COLORS[3], -1
        )

        cv2.rectangle(
            overlay, (RIGHT_LIMIT+1, 0),
            (WIDTH-1, HEIGHT-1),
            COLORS[0], -1
        )

        frame = cv2.addWeighted(
            overlay, 0.08, frame, 0.92, 0
        )

        for line_x in [
            LEFT_LIMIT, CENTER_X, RIGHT_LIMIT
        ]:

            cv2.line(
                frame,
                (line_x, 0),
                (line_x, HEIGHT-1),
                (0, 255, 255), 1
            )

        # ==================================
        # DATASET PROGRESS PANEL
        # ==================================

        cv2.rectangle(
            frame, (0, 0),
            (WIDTH-1, 140),
            (20, 20, 20), -1
        )

        cv2.putText(
            frame, "FLOODGATE DATASET COLLECTION",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2
        )

        for i, label in enumerate([1, 0, 2, 3]):

            text = (
                f"{CLASSES[label]}: "
                f"{counts[label]}/{TARGET}"
            )

            cv2.putText(
                frame, text,
                (15, 50+i*25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, COLORS[label], 2
            )

        total = sum(counts.values())

        cv2.putText(
            frame, f"TOTAL: {total}/{TARGET*4}",
            (480, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2
        )

        cv2.putText(
            frame,
            f"Reference: {CLASSES[reference]}",
            (480, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, COLORS[reference], 2
        )

        cv2.putText(
            frame, f"Center X: {cx}",
            (480, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )

        # Zone labels

        cv2.putText(
            frame, "UP ZONE (1)",
            (80, 490),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, COLORS[1], 2
        )

        cv2.putText(
            frame, "DOWN ZONE (0)",
            (510, 490),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, COLORS[0], 2
        )

        # Recording status

        cv2.rectangle(
            frame, (0, 520),
            (WIDTH-1, HEIGHT-1),
            (20, 20, 20), -1
        )

        if active_label is None:

            status = "PAUSED - SELECT CLASS"
            color = (255, 255, 255)

        else:

            status = (
                "RECORDING: " + CLASSES[active_label]
            )

            color = COLORS[active_label]

        cv2.putText(
            frame, status,
            (15, 550),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2
        )

        if (
            active_label is not None
            and active_label != reference
        ):

            cv2.putText(
                frame,
                "WARNING: LABEL / DETECTION MISMATCH",
                (15, 515),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 255), 2
            )

        cv2.putText(
            frame,
            "0:DOWN  1:UP  2:NO_OBJECT  3:TRANSITION  S:STOP  Q:EXIT",
            (15, 580),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (200, 200, 200), 1
        )

        cv2.imshow("FLOODGATE - Dataset", frame)
        cv2.imshow("FLOODGATE - HSV Mask", mask)

        key = cv2.waitKey(1) & 0xFF

        if key in [
            ord("0"), ord("1"), ord("2"), ord("3")
        ]:

            selected = int(chr(key))

            if counts[selected] < TARGET:

                active_label = selected
                last_sample = time.monotonic()

                print(
                    "Recording:", CLASSES[selected]
                )

            else:

                print("Class already complete")
                active_label = None

        elif key in [ord("s"), ord("S")]:

            active_label = None
            print("Recording paused")

        elif key in [ord("q"), ord("Q")]:

            break

finally:

    file.close()
    cap.release()
    cv2.destroyAllWindows()

    print("\n=== DATASET SUMMARY ===")

    for label in [0, 1, 2, 3]:

        print(
            f"{CLASSES[label]}: "
            f"{counts[label]}/{TARGET}"
        )

    print("TOTAL:", sum(counts.values()))
    print("Saved to:", CSV_FILE)

