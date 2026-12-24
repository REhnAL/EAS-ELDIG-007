
import cv2
import numpy as np
import pandas as pd
import joblib
import serial
import threading
import math
import time
import csv

from pathlib import Path
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================

PORT = "COM8"
BAUD = 115200

CAMERA_INDEX = 1

WIDTH = 800
HEIGHT = 600

CENTER_X = 400
LEFT_BOUND = 370
RIGHT_BOUND = 430

STALE_SECONDS = 0.75
LOG_INTERVAL = 0.1

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "nn_results" / "floodgate_nn.joblib"
)

FEATURES = [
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

CLASSES = {
    0: "DOWN",
    1: "UP",
    2: "NO_OBJECT",
    3: "TRANSITION"
}

SERIAL_FIELDS = [
    "stm_ms",
    "distance_raw",
    "adc",
    "U",
    "H",
    "L",
    "Q",
    "servo_command_deg",
    "led_command",
    "buzzer_command"
]

COLORS = {
    "UP": (0, 255, 0),
    "DOWN": (255, 150, 0),
    "TRANSITION": (0, 255, 255),
    "NO_OBJECT": (0, 0, 255),
    "CAMERA_ERROR": (0, 0, 255)
}

LOWER_BLUE = np.array([95, 70, 25])
UPPER_BLUE = np.array([135, 255, 255])

KERNEL = np.ones((5, 5), np.uint8)

# ==========================================
# SERIAL SHARED DATA
# ==========================================

stop_event = threading.Event()
serial_lock = threading.Lock()

shared = {
    "packet": None,
    "received": 0.0,
    "error": "Waiting for STM32"
}

# ==========================================
# SERIAL PACKET PARSER
# ==========================================

def parse_packet(line):

    values = tuple(
        map(int, line.strip().split(","))
    )

    if len(values) != 10:
        raise ValueError("Invalid packet length")

    digital_values = (
        values[3:7] + values[8:10]
    )

    if any(v not in (0, 1) for v in digital_values):
        raise ValueError("Invalid digital value")

    return dict(zip(SERIAL_FIELDS, values))


# ==========================================
# SERIAL THREAD
# ==========================================

def serial_reader():

    try:

        with serial.Serial(
            PORT,
            BAUD,
            timeout=0.1
        ) as stm:

            print(f"STM32 CONNECTED: {PORT}")

            buffer = b""

            while not stop_event.is_set():

                buffer += stm.read(
                    stm.in_waiting or 1
                )

                while b"\n" in buffer:

                    line, buffer = buffer.split(
                        b"\n", 1
                    )

                    try:

                        packet = parse_packet(
                            line.decode("ascii")
                        )

                    except (ValueError, UnicodeError):
                        continue

                    with serial_lock:

                        shared["packet"] = packet

                        shared["received"] = (
                            time.monotonic()
                        )

                        shared["error"] = ""

                if len(buffer) > 4096:
                    buffer = b""

    except (serial.SerialException, OSError) as error:

        with serial_lock:

            shared["packet"] = None
            shared["received"] = 0.0
            shared["error"] = str(error)

        print("SERIAL ERROR:", error)


# ==========================================
# CAMERA INITIALIZATION
# ==========================================

def open_camera():

    for backend in [
        cv2.CAP_DSHOW,
        cv2.CAP_MSMF
    ]:

        camera = cv2.VideoCapture(
            CAMERA_INDEX, backend
        )

        if camera.isOpened():

            ret, frame = camera.read()

            if ret and frame is not None:

                print("DROIDCAM CONNECTED")

                return camera

        camera.release()

    raise RuntimeError(
        "DroidCam gagal dibuka!"
    )


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(frame):

    hsv = cv2.cvtColor(
        frame, cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv, LOWER_BLUE, UPPER_BLUE
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, KERNEL
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, KERNEL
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

    if contours:

        cnt = max(
            contours,
            key=cv2.contourArea
        )

        candidate_area = cv2.contourArea(cnt)

        perimeter = cv2.arcLength(
            cnt, True
        )

        if candidate_area > 500 and perimeter > 0:

            detected = 1

            area = candidate_area

            circularity = (
                4 * math.pi * area
                / perimeter**2
            )

            x, y, w, h = cv2.boundingRect(cnt)

            aspect_ratio = w / h

            M = cv2.moments(cnt)

            if M["m00"] != 0:

                cx = int(
                    M["m10"] / M["m00"]
                )

                cy = int(
                    M["m01"] / M["m00"]
                )

            else:

                cx = x + w // 2
                cy = y + h // 2

            # HSV extraction consistent
            # with training dataset

            object_mask = np.zeros_like(mask)

            cv2.drawContours(
                object_mask,
                [cnt],
                -1,
                255,
                -1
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
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

    features = [
        detected,
        cx,
        cy,
        round(area, 3),
        round(circularity, 5),
        round(aspect_ratio, 5),
        round(hue, 3),
        round(saturation, 3),
        round(value, 3)
    ]

    return features, mask


# ==========================================
# RULE-BASED REFERENCE
# ==========================================

def get_rule_state(features):

    detected = features[0]
    cx = features[1]

    if not detected:
        return "NO_OBJECT"

    if cx < LEFT_BOUND:
        return "UP"

    if cx > RIGHT_BOUND:
        return "DOWN"

    return "TRANSITION"


# ==========================================
# SENSOR FUSION LOGIC
# ==========================================

def verify_sensor(packet, age, nn_state):

    if packet is None or age > STALE_SECONDS:

        return "SERIAL UNAVAILABLE"

    if nn_state in [
        "NO_OBJECT",
        "CAMERA_ERROR"
    ]:

        return "CAMERA UNVERIFIED"

    if nn_state == "TRANSITION":

        return "WAITING VERIFICATION"

    float_state = (
        "UP" if packet["L"] == 1
        else "DOWN"
    )

    if float_state == nn_state:

        return f"VERIFIED {float_state}"

    return "MISMATCH"


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("=" * 55)
    print("FLOODGATE - SENSOR FUSION SYSTEM")
    print("=" * 55)

    # Load trained neural network

    if not MODEL_PATH.exists():

        raise FileNotFoundError(MODEL_PATH)

    model = joblib.load(MODEL_PATH)

    print("NEURAL NETWORK LOADED")

    # Open camera

    cap = open_camera()

    # Start serial communication

    worker = threading.Thread(
        target=serial_reader,
        daemon=True
    )

    worker.start()

    # Create logging folder

    log_dir = BASE_DIR / "fusion_results"

    log_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    log_path = (
        log_dir / f"fusion_{timestamp}.csv"
    )

    last_log = 0.0

    previous_time = time.monotonic()

    print("CSV:", log_path)
    print("Tekan Q untuk keluar")
    print("=" * 55)

    try:

        with open(
            log_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as log_file:

            writer = csv.writer(log_file)

            writer.writerow([
                "timestamp",
                *SERIAL_FIELDS,
                "distance_cm",
                "serial_age_ms",
                "serial_valid",
                *FEATURES,
                "rule_state",
                "nn_state",
                "confidence",
                "inference_ms",
                "fps",
                "verification"
            ])

            log_file.flush()

            while True:

                # ==========================
                # CAMERA ACQUISITION
                # ==========================

                ret, frame = cap.read()

                if ret and frame is not None:

                    frame = cv2.resize(
                        frame, (WIDTH, HEIGHT)
                    )

                    features, mask = (
                        extract_features(frame)
                    )

                    rule_state = get_rule_state(
                        features
                    )

                    # ======================
                    # NN INFERENCE
                    # ======================

                    X = pd.DataFrame(
                        [features],
                        columns=FEATURES
                    )

                    start = time.perf_counter()

                    probabilities = (
                        model.predict_proba(X)[0]
                    )

                    index = int(
                        np.argmax(probabilities)
                    )

                    prediction = int(
                        model.classes_[index]
                    )

                    nn_state = CLASSES[prediction]

                    confidence = float(
                        probabilities[index]
                    )

                    inference_ms = (
                        time.perf_counter() - start
                    ) * 1000

                else:

                    frame = np.zeros(
                        (HEIGHT, WIDTH, 3),
                        dtype=np.uint8
                    )

                    mask = np.zeros(
                        (HEIGHT, WIDTH),
                        dtype=np.uint8
                    )

                    features = [""] * 9

                    nn_state = "CAMERA_ERROR"

                    rule_state = "CAMERA_ERROR"

                    confidence = ""
                    inference_ms = ""

                    time.sleep(0.05)

                # ==========================
                # READ STM32 DATA
                # ==========================

                with serial_lock:

                    packet = shared["packet"]

                    received = shared["received"]

                now = time.monotonic()

                age = (
                    now - received
                    if packet is not None
                    else float("inf")
                )

                serial_valid = (
                    packet is not None
                    and age <= STALE_SECONDS
                )

                if serial_valid:

                    float_state = (
                        "UP" if packet["L"] == 1
                        else "DOWN"
                    )

                else:

                    float_state = "UNKNOWN"

                # ==========================
                # SENSOR FUSION
                # ==========================

                verification = verify_sensor(
                    packet,
                    age,
                    nn_state
                )

                if verification.startswith(
                    "VERIFIED"
                ):

                    status_color = (0, 255, 0)

                elif verification == "MISMATCH":

                    status_color = (0, 0, 255)

                else:

                    status_color = (0, 220, 255)

                # ==========================
                # FPS CALCULATION
                # ==========================

                fps = 1 / max(
                    now - previous_time,
                    0.000001
                )

                previous_time = now

                # ==========================
                # CAMERA ZONE VISUALIZATION
                # ==========================

                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (0, 0),
                    (LEFT_BOUND - 1, HEIGHT - 1),
                    (0, 100, 0),
                    -1
                )

                cv2.rectangle(
                    overlay,
                    (LEFT_BOUND, 0),
                    (RIGHT_BOUND, HEIGHT - 1),
                    (0, 150, 150),
                    -1
                )

                cv2.rectangle(
                    overlay,
                    (RIGHT_BOUND + 1, 0),
                    (WIDTH - 1, HEIGHT - 1),
                    (100, 50, 0),
                    -1
                )

                frame = cv2.addWeighted(
                    overlay,
                    0.12,
                    frame,
                    0.88,
                    0
                )

                for boundary in [
                    LEFT_BOUND,
                    CENTER_X,
                    RIGHT_BOUND
                ]:

                    cv2.line(
                        frame,
                        (boundary, 0),
                        (boundary, HEIGHT - 1),
                        (0, 255, 255),
                        1
                    )

                cv2.putText(
                    frame,
                    "UP ZONE (1)",
                    (60, 565),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "DOWN ZONE (0)",
                    (510, 565),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 150, 0),
                    2
                )

                # ==========================
                # MONITORING PANEL
                # ==========================

                panel = np.zeros(
                    (240, WIDTH, 3),
                    dtype=np.uint8
                )

                confidence_text = (
                    f"{confidence * 100:.2f}%"
                    if confidence != ""
                    else "N/A"
                )

                lines = [

                    (
                        "FLOODGATE - SENSOR FUSION",
                        (255, 255, 255)
                    ),

                    (
                        f"Float Switch: {float_state}"
                        f" | Camera: {nn_state}",
                        (255, 255, 255)
                    ),

                    (
                        f"Status: {verification}",
                        status_color
                    ),

                    (
                        f"Confidence: {confidence_text}"
                        f" | Rule: {rule_state}",
                        (200, 200, 200)
                    )

                ]

                if serial_valid:

                    distance_cm = (
                        packet["distance_raw"] / 100
                    )

                    distance_text = (
                        f"{distance_cm:.2f} cm"
                        if distance_cm >= 0
                        else "INVALID"
                    )

                    lines.append((

                        f"US100: {distance_text}"
                        f" | ADC: {packet['adc']}"
                        f" | UHL: "
                        f"{packet['U']}"
                        f"{packet['H']}"
                        f"{packet['L']}",

                        (220, 220, 220)

                    ))

                    lines.append((

                        f"Q: {packet['Q']}"
                        f" | Servo: "
                        f"{packet['servo_command_deg']} deg"
                        f" | LED: {packet['led_command']}"
                        f" | Buzzer: "
                        f"{packet['buzzer_command']}",

                        (220, 220, 220)

                    ))

                else:

                    lines.append((

                        "STM32 DATA UNAVAILABLE",

                        (0, 165, 255)

                    ))

                lines.append((

                    f"FPS: {fps:.1f}"
                    f" | Press Q to exit",

                    (180, 180, 180)

                ))

                for i, (text, color) in enumerate(
                    lines
                ):

                    cv2.putText(
                        panel,
                        text,
                        (12, 25 + i * 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2
                    )

                # ==========================
                # CSV DATA LOGGING
                # ==========================

                if now - last_log >= LOG_INTERVAL:

                    serial_values = [

                        packet[key]
                        if serial_valid
                        else ""

                        for key in SERIAL_FIELDS

                    ]

                    distance_log = (

                        packet["distance_raw"] / 100

                        if serial_valid
                        and packet["distance_raw"] >= 0

                        else ""

                    )

                    age_log = (

                        round(age * 1000, 2)

                        if packet is not None

                        else ""

                    )

                    writer.writerow([

                        datetime.now().isoformat(
                            timespec="milliseconds"
                        ),

                        *serial_values,

                        distance_log,

                        age_log,

                        int(serial_valid),

                        *features,

                        rule_state,

                        nn_state,

                        confidence,

                        inference_ms,

                        fps,

                        verification

                    ])

                    log_file.flush()

                    last_log = now

                # ==========================
                # DISPLAY
                # ==========================

                display = np.vstack(
                    (panel, frame)
                )

                cv2.imshow(
                    "FLOODGATE - Sensor Fusion",
                    display
                )

                cv2.imshow(
                    "FLOODGATE - HSV Mask",
                    mask
                )

                key = cv2.waitKey(1) & 0xFF

                if key in [
                    ord("q"),
                    ord("Q")
                ]:

                    break

    except KeyboardInterrupt:

        pass

    finally:

        stop_event.set()

        worker.join(timeout=1)

        cap.release()

        cv2.destroyAllWindows()

        print("=" * 55)
        print("PENGUJIAN SELESAI")
        print("CSV tersimpan:", log_path)
        print("=" * 55)


if __name__ == "__main__":

    main()
