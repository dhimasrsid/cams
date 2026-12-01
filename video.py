import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolo11n.pt"
INPUT_FOLDER = BASE_DIR / "input_videos"
OUTPUT_FOLDER = BASE_DIR / "output_videos"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv")
CONFIDENCE = 0.5


def detect_video(model, input_path, output_path):
    """Deteksi objek pada satu video, lalu simpan hasilnya (tanpa jendela preview)."""
    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        print(f"Video tidak bisa dibuka: {input_path}")
        return

    # Ukuran & FPS mengikuti video asli, jadi hasilnya tidak zoom/berubah.
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS) or 30  # cadangan kalau FPS tidak terbaca
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    print(f"Memproses: {input_path.name} ({width}x{height}, {fps:.1f} FPS, {total_frames} frame)")

    frame_count = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:  # video habis
                break

            result = model.predict(frame, conf=CONFIDENCE, verbose=False)[0]
            annotated_frame = result.plot()

            # Jaga-jaga: pastikan ukuran frame sama persis dengan video asli.
            if annotated_frame.shape[1] != width or annotated_frame.shape[0] != height:
                annotated_frame = cv2.resize(annotated_frame, (width, height))

            writer.write(annotated_frame)

            frame_count += 1
            if frame_count % 30 == 0:
                persen = f" ({frame_count / total_frames * 100:.0f}%)" if total_frames > 0 else ""
                print(f"  Frame {frame_count}/{total_frames}{persen}")
    finally:
        video.release()
        writer.release()

    print(f"Selesai. Hasil disimpan di: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Deteksi objek pada video dengan YOLO")
    parser.add_argument(
        "--source",
        help="Path satu file video. Kalau kosong, semua video di folder input_videos diproses.",
    )
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))

    OUTPUT_FOLDER.mkdir(exist_ok=True)

    if args.source:
        videos = [Path(args.source)]
    else:
        INPUT_FOLDER.mkdir(exist_ok=True)
        videos = sorted(p for p in INPUT_FOLDER.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)

    if not videos:
        print(f"Tidak ada video. Taruh file video di folder: {INPUT_FOLDER}")
        return

    for video_path in videos:
        output_path = OUTPUT_FOLDER / f"{video_path.stem}_detected.mp4"
        detect_video(model, video_path, output_path)

    print("Semua video selesai diproses.")


if __name__ == "__main__":
    main()
