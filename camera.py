from pathlib import Path

import cv2
from ultralytics import YOLO


CAMERA_INDEX = 0
MODEL_PATH = Path(__file__).resolve().parent / "yolo11n.pt"


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")

    # Model YOLO lokal, jadi tidak perlu mencari best.pt di folder runs.
    model = YOLO(str(MODEL_PATH))

    # DirectShow biasanya lebih cocok untuk webcam di Windows.
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError(
            "Kamera tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera, "
            "atau coba ganti CAMERA_INDEX dari 0 ke 1."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Kamera aktif. Tekan Q atau Esc pada jendela kamera untuk keluar.")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Frame kamera gagal dibaca.")
                break

            result = model.predict(frame, conf=0.5, verbose=False)[0]
            annotated_frame = result.plot()
            cv2.imshow("Deteksi Objek - Tekan Q untuk keluar", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
