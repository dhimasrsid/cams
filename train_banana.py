"""Deteksi pisang dan perkirakan kondisi kulitnya dari gambar."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
INPUT_BANANA = BASE_DIR / "input_banana"
OUTPUT_BANANA = BASE_DIR / "output_banana"
DETECTION_MODEL = BASE_DIR / "yolo11n.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def predict(args: argparse.Namespace) -> None:
    source = Path(args.predict).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Gambar atau folder tidak ditemukan: {source}")
    images = (
        sorted(
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if source.is_dir()
        else [source]
    )
    if not images:
        print(f"Belum ada gambar untuk diprediksi di: {source}")
        return
    if not DETECTION_MODEL.is_file():
        raise FileNotFoundError(f"Model deteksi objek tidak ditemukan: {DETECTION_MODEL}")

    detector = YOLO(str(DETECTION_MODEL))
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Gambar tidak bisa dibaca: {image_path}")
            continue

        # Ukuran deteksi 640 menjaga pisang gelap/kecil tetap terlihat; ambang 0.30
        # mengurangi kotak duplikat pada setiap buah dalam satu sisir pisang.
        result = detector.predict(image, imgsz=640, conf=0.30, verbose=False)[0]
        annotated = image.copy()
        banana_count = 0
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                if result.names.get(class_id, "").lower() != "banana":
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                label, brown_ratio = classify_banana_appearance(crop)
                banana_count += 1
                color = (0, 0, 255) if label == "ROTTEN" else (0, 180, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    f"{label} | bercak gelap {brown_ratio:.0%}",
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                print(f"{image_path.name} - pisang {banana_count}: {label} (bercak gelap {brown_ratio:.1%})")

        if banana_count == 0:
            print(f"{image_path.name}: objek pisang tidak terdeteksi")
        output_path = OUTPUT_BANANA / image_path.name
        cv2.imwrite(str(output_path), annotated)

    print(f"Gambar hasil prediksi disimpan di: {OUTPUT_BANANA}")


def classify_banana_appearance(crop: np.ndarray) -> tuple[str, float]:
    """Perkirakan kondisi visual dari proporsi kulit pisang berwarna cokelat gelap."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    # Mask warna kulit pisang: kuning/oranye/cokelat. Background putih tidak dihitung.
    skin = (saturation > 45) & (value > 35) & (hue <= 35)
    dark_brown = skin & (hue <= 22) & (value < 105)
    skin_pixels = int(np.count_nonzero(skin))
    brown_ratio = float(np.count_nonzero(dark_brown) / skin_pixels) if skin_pixels else 0.0

    # Ambang ini hanya perkiraan tampilan: bercak sedikit dapat muncul pada pisang matang.
    label = "ROTTEN" if brown_ratio >= 0.22 else "GOOD"
    return label, brown_ratio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deteksi dan klasifikasi visual pisang good atau rotten.")
    parser.add_argument(
        "--predict",
        nargs="?",
        const=str(INPUT_BANANA),
        metavar="GAMBAR_ATAU_FOLDER",
        help=f"Prediksi gambar; tanpa path, gunakan folder {INPUT_BANANA.name}",
    )
    return parser.parse_args()


def main() -> None:
    INPUT_BANANA.mkdir(exist_ok=True)
    OUTPUT_BANANA.mkdir(exist_ok=True)
    args = parse_args()
    if args.predict is None:
        args.predict = str(INPUT_BANANA)
    predict(args)


if __name__ == "__main__":
    main()
