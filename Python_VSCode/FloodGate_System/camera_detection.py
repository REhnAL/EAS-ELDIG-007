
import cv2
import numpy as np
import math

# ==========================================
# CAMERA CONFIGURATION
# ==========================================

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(1, cv2.CAP_MSMF)

if not cap.isOpened():
    print("ERROR: DroidCam tidak terdeteksi!")
    exit()

WIDTH = 800
HEIGHT = 600

# Pembatas zona
CENTER_X = 400
DEADBAND = 30

LEFT_LIMIT = CENTER_X - DEADBAND
RIGHT_LIMIT = CENTER_X + DEADBAND

# Threshold HSV biru dongker
lower_blue = np.array([95, 70, 25])
upper_blue = np.array([135, 255, 255])

kernel = np.ones((5, 5), np.uint8)

# Warna BGR
GREEN = (0, 255, 0)
BLUE = (255, 150, 0)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)

print("===================================")
print("FLOODGATE - CAMERA DETECTION")
print("Kiri   : UP (1)")
print("Kanan  : DOWN (0)")
print("Tengah : TRANSITION")
print("Tekan Q untuk keluar")
print("===================================")

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Gagal membaca frame")
        break

    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    # Konversi BGR ke HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Segmentasi warna biru
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Menghilangkan noise
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    # Mencari kontur objek
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detected = False
    camera_state = "NO_OBJECT"
    state_color = RED

    # ======================================
    # OBJECT DETECTION
    # ======================================

    if contours:

        cnt = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)

        if area > 500 and perimeter > 0:

            detected = True

            # Ekstraksi fitur bentuk
            circularity = (
                4 * math.pi * area / perimeter**2
            )

            x, y, w, h = cv2.boundingRect(cnt)

            aspect_ratio = w / h

            # Menghitung titik pusat
            M = cv2.moments(cnt)

            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx = x + w // 2
                cy = y + h // 2

            # Ekstraksi warna objek terpilih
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

            # ==============================
            # POSITION CLASSIFICATION
            # ==============================

            if cx < LEFT_LIMIT:

                camera_state = "UP"
                state_color = GREEN

            elif cx > RIGHT_LIMIT:

                camera_state = "DOWN"
                state_color = BLUE

            else:

                camera_state = "TRANSITION"
                state_color = YELLOW

            # Menggambar kontur
            cv2.drawContours(
                frame, [cnt], -1,
                state_color, 2
            )

            # Bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                state_color, 2
            )

            # Titik pusat objek
            cv2.circle(
                frame, (cx, cy), 5, RED, -1
            )

            # Informasi fitur
            features = [
                "STATUS: DETECTED",
                f"Center X: {cx}",
                f"Center Y: {cy}",
                f"Area: {area:.1f} px2",
                f"Circularity: {circularity:.3f}",
                f"Aspect Ratio: {aspect_ratio:.3f}",
                f"Hue: {mean_hsv[0]:.1f}",
                f"Saturation: {mean_hsv[1]:.1f}",
                f"Value: {mean_hsv[2]:.1f}"
            ]

            for i, text in enumerate(features):

                cv2.putText(
                    frame,
                    text,
                    (15, 30 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    GREEN,
                    2
                )

    # ======================================
    # NO OBJECT
    # ======================================

    if not detected:

        cv2.putText(
            frame,
            "STATUS: NOT DETECTED",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            RED,
            2
        )

    # ======================================
    # ZONE VISUALIZATION
    # ======================================

    overlay = frame.copy()

    # Zona UP
    cv2.rectangle(
        overlay,
        (0, 0),
        (LEFT_LIMIT - 1, HEIGHT - 1),
        GREEN, -1
    )

    # Zona TRANSITION
    cv2.rectangle(
        overlay,
        (LEFT_LIMIT, 0),
        (RIGHT_LIMIT, HEIGHT - 1),
        YELLOW, -1
    )

    # Zona DOWN
    cv2.rectangle(
        overlay,
        (RIGHT_LIMIT + 1, 0),
        (WIDTH - 1, HEIGHT - 1),
        BLUE, -1
    )

    # Warna zona transparan
    frame = cv2.addWeighted(
        overlay, 0.08,
        frame, 0.92, 0
    )

    # Garis tengah
    cv2.line(
        frame,
        (CENTER_X, 0),
        (CENTER_X, HEIGHT - 1),
        YELLOW, 2
    )

    # Batas kiri deadband
    cv2.line(
        frame,
        (LEFT_LIMIT, 0),
        (LEFT_LIMIT, HEIGHT - 1),
        ORANGE, 1
    )

    # Batas kanan deadband
    cv2.line(
        frame,
        (RIGHT_LIMIT, 0),
        (RIGHT_LIMIT, HEIGHT - 1),
        ORANGE, 1
    )

    # Label zona kiri
    cv2.putText(
        frame,
        "UP ZONE (1)",
        (80, 520),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        GREEN, 2
    )

    # Label zona kanan
    cv2.putText(
        frame,
        "DOWN ZONE (0)",
        (510, 520),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        BLUE, 2
    )

    # Panel status bawah
    cv2.rectangle(
        frame,
        (0, 545),
        (WIDTH - 1, HEIGHT - 1),
        (15, 15, 15), -1
    )

    cv2.putText(
        frame,
        f"CAMERA STATE: {camera_state}",
        (15, 580),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        state_color, 2
    )

    # ======================================
    # DISPLAY
    # ======================================

    cv2.imshow("FLOODGATE - Detection", frame)
    cv2.imshow("FLOODGATE - HSV Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Program selesai.")
