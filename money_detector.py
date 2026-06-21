"""
Money Detector - Deteksi Uang Rupiah menggunakan YOLOv8-OBB + EasyOCR
Dataset: Yolo.v1i.yolov8-obb (685 gambar, 7 kelas)
Kelas: rp1000, rp2000, rp5000, rp10000, rp20000, rp50000, rp100000
"""

import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
from pathlib import Path
import argparse
import time

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
# Cari path model terbaik yang ada
_MODEL_CANDIDATES = [
    "runs/obb/runs/detect/money_detector/weights/best.pt",
    "runs/detect/money_detector/weights/best.pt",
    "yolov8n-obb.pt"
]
MODEL_PATH = "runs/detect/money_detector/weights/best.pt"  # Default fallback
for _path in _MODEL_CANDIDATES:
    if Path(_path).exists():
        MODEL_PATH = _path
        break

CONF_THRESH  = 0.5      # Threshold confidence deteksi
IOU_THRESH   = 0.45     # Threshold IoU NMS
USE_OCR      = True     # Aktifkan EasyOCR untuk verifikasi nominal
OCR_LANG     = ['id']   # Bahasa Indonesia

# Warna per kelas (BGR)
CLASS_COLORS = {
    "rp1000":   (0,   200, 255),
    "rp2000":   (0,   255, 128),
    "rp5000":   (255, 100,   0),
    "rp10000":  (200,   0, 255),
    "rp20000":  (255, 200,   0),
    "rp50000":  (0,   100, 255),
    "rp100000": (50,  255,  50),
}

# Nominal uang untuk akumulasi total
NOMINAL_MAP = {
    "rp1000":   1_000,
    "rp2000":   2_000,
    "rp5000":   5_000,
    "rp10000":  10_000,
    "rp20000":  20_000,
    "rp50000":  50_000,
    "rp100000": 100_000,
}


# ─────────────────────────────────────────────────────────────────────────────
# KELAS UTAMA
# ─────────────────────────────────────────────────────────────────────────────
class MoneyDetector:
    def __init__(self, model_path: str, use_ocr: bool = True):
        print("🔄 Memuat model YOLOv8-OBB...")
        self.model = YOLO(model_path)
        self.class_names = self.model.names  # dict {0: 'rp1000', ...}

        self.use_ocr = use_ocr
        if use_ocr:
            print("🔄 Memuat EasyOCR (bahasa Indonesia)...")
            self.reader = easyocr.Reader(OCR_LANG, gpu=False)
            print("✅ EasyOCR siap.")

        print(f"✅ Model siap | Kelas: {list(self.class_names.values())}")

    def detect(self, frame: np.ndarray):
        """Jalankan deteksi YOLOv8-OBB pada satu frame."""
        results = self.model.predict(
            source=frame,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            verbose=False,
        )
        return results[0]

    def ocr_verify(self, crop: np.ndarray) -> str:
        """Gunakan EasyOCR untuk membaca nominal dari crop gambar."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ocr_results = self.reader.readtext(gray, detail=0)
        # Gabungkan semua teks, filter karakter angka
        text = " ".join(ocr_results)
        digits = "".join(filter(str.isdigit, text))
        if digits:
            # Format ke nominal rupiah
            try:
                val = int(digits)
                return f"Rp{val:,}".replace(",", ".")
            except Exception:
                pass
        return ""

    def draw_obb(self, frame: np.ndarray, result) -> tuple[np.ndarray, int]:
        """Gambar Oriented Bounding Box dan label pada frame."""
        total = 0
        annotated = frame.copy()

        # Cek apakah ada hasil OBB
        if result.obb is None or len(result.obb) == 0:
            return annotated, total

        obb_data = result.obb
        for i in range(len(obb_data)):
            cls_id   = int(obb_data.cls[i].item())
            conf     = float(obb_data.conf[i].item())
            cls_name = self.class_names.get(cls_id, f"cls{cls_id}")
            color    = CLASS_COLORS.get(cls_name, (255, 255, 255))
            nominal  = NOMINAL_MAP.get(cls_name, 0)
            total   += nominal

            # Ambil titik-titik polygon OBB (4 titik x 2 koordinat)
            # obb_data.xyxyxyxy shape: (N, 4, 2)
            pts = obb_data.xyxyxyxy[i].cpu().numpy().astype(int)
            pts = pts.reshape((-1, 1, 2))

            # Gambar polygon
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

            # Titik pojok kiri atas untuk label
            x_min = int(obb_data.xyxyxyxy[i][:, 0].min().item())
            y_min = int(obb_data.xyxyxyxy[i][:, 1].min().item())

            # OCR pada crop (opsional)
            ocr_text = ""
            if self.use_ocr:
                x_max = int(obb_data.xyxyxyxy[i][:, 0].max().item())
                y_max = int(obb_data.xyxyxyxy[i][:, 1].max().item())
                # Pastikan crop dalam batas frame
                x1 = max(0, x_min)
                y1 = max(0, y_min)
                x2 = min(frame.shape[1], x_max)
                y2 = min(frame.shape[0], y_max)
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    ocr_text = self.ocr_verify(crop)

            # Buat label teks
            label_yolo = f"{cls_name} {conf:.2f}"
            label_ocr  = f"OCR: {ocr_text}" if ocr_text else ""
            label_nom  = f"Rp{nominal:,}".replace(",", ".")

            # Gambar background label
            font       = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness  = 1
            (tw, th), _ = cv2.getTextSize(label_yolo, font, font_scale, thickness)
            cv2.rectangle(annotated,
                          (x_min, y_min - th - 8),
                          (x_min + tw + 4, y_min),
                          color, -1)
            cv2.putText(annotated, label_yolo,
                        (x_min + 2, y_min - 4),
                        font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

            if label_ocr:
                (tw2, th2), _ = cv2.getTextSize(label_ocr, font, 0.45, 1)
                cv2.rectangle(annotated,
                              (x_min, y_min),
                              (x_min + tw2 + 4, y_min + th2 + 6),
                              (30, 30, 30), -1)
                cv2.putText(annotated, label_ocr,
                            (x_min + 2, y_min + th2 + 2),
                            font, 0.45, (200, 255, 200), 1, cv2.LINE_AA)

        return annotated, total

    def draw_summary(self, frame: np.ndarray, total: int, fps: float = 0) -> np.ndarray:
        """Tampilkan ringkasan total uang dan FPS di sudut layar."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Panel bawah
        panel_h = 70
        cv2.rectangle(overlay, (0, h - panel_h), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        total_text = f"TOTAL: Rp {total:,}".replace(",", ".")
        fps_text   = f"FPS: {fps:.1f}"

        cv2.putText(frame, total_text,
                    (15, h - panel_h + 42),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 200), 2, cv2.LINE_AA)
        cv2.putText(frame, fps_text,
                    (w - 130, h - panel_h + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)
        return frame

    # ── MODE 1: Gambar statis ────────────────────────────────────────────────
    def detect_image(self, image_path: str, save_path: str = "output.jpg"):
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Gambar tidak ditemukan: {image_path}")
            return

        result   = self.detect(frame)
        annotated, total = self.draw_obb(frame, result)
        annotated = self.draw_summary(annotated, total)

        cv2.imwrite(save_path, annotated)
        print(f"✅ Deteksi selesai | Total: Rp {total:,} | Disimpan: {save_path}".replace(",", "."))

        cv2.imshow("Money Detector", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ── MODE 2: Kamera / Video real-time ────────────────────────────────────
    def detect_realtime(self, source=0):
        """
        source: 0 = kamera default, atau path ke file video
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"❌ Tidak bisa membuka sumber: {source}")
            return

        print("📷 Tekan 'q' untuk keluar | 's' untuk screenshot")
        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result   = self.detect(frame)
            annotated, total = self.draw_obb(frame, result)

            # Hitung FPS
            curr_time = time.time()
            fps       = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            annotated = self.draw_summary(annotated, total, fps)

            cv2.imshow("Money Detector - Real Time", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                fname = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(fname, annotated)
                print(f"📸 Screenshot disimpan: {fname}")

        cap.release()
        cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Money Detector - YOLOv8-OBB + EasyOCR")
    parser.add_argument("--mode",   choices=["image", "realtime"], default="realtime",
                        help="Mode deteksi: 'image' atau 'realtime'")
    parser.add_argument("--source", default="0",
                        help="Path gambar/video atau indeks kamera (default: 0)")
    parser.add_argument("--model",  default=MODEL_PATH,
                        help="Path model .pt hasil training")
    parser.add_argument("--no-ocr", action="store_true",
                        help="Nonaktifkan EasyOCR (lebih cepat)")
    parser.add_argument("--output", default="output.jpg",
                        help="Path output untuk mode image")
    args = parser.parse_args()

    detector = MoneyDetector(
        model_path=args.model,
        use_ocr=not args.no_ocr,
    )

    if args.mode == "image":
        detector.detect_image(args.source, args.output)
    else:
        src = int(args.source) if args.source.isdigit() else args.source
        detector.detect_realtime(src)
