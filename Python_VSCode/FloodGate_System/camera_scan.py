
import cv2
from cv2_enumerate_cameras import enumerate_cameras

print("=== DAFTAR KAMERA ===")

for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF]:
    print(f"\nBackend: {backend}")

    for camera in enumerate_cameras(backend):
        print(f"Index   : {camera.index}")
        print(f"Nama    : {camera.name}")
        print(f"Backend : {camera.backend}")
        print("-" * 35)
