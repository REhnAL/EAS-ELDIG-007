
import cv2

cap = None

for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:
    camera = cv2.VideoCapture(1, backend)

    if camera.isOpened():
        ret, frame = camera.read()

        if ret and frame is not None:
            cap = camera
            print(f"BERHASIL: DroidCam terhubung!")
            print(f"Backend: {backend}")
            break

    camera.release()

if cap is None:
    print("ERROR: DroidCam gagal dibuka!")
    exit()

print("Tekan Q untuk keluar.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame.")
        break

    cv2.imshow("FLOODGATE - DroidCam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
