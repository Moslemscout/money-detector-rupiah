"""
Script Training YOLOv8-OBB untuk Money Detector
Dataset: Yolo.v1i.yolov8-obb
"""

from ultralytics import YOLO
import os
import torch

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI TRAINING
# ─────────────────────────────────────────────────────────────────────────────
DATASET_YAML  = "data.yaml"
MODEL_BASE    = "yolov8n-obb.pt"   # n=nano | s=small | m=medium | l=large
EPOCHS        = 100
IMGSZ         = 512
BATCH         = 16   # Kurangi ke 8 jika VRAM < 6GB
WORKERS       = 4
PROJECT       = "runs/detect"
NAME          = "money_detector"
DEVICE        = 0 if torch.cuda.is_available() else "cpu"



def train():
    print("=" * 60)
    print("  TRAINING YOLOv8-OBB - Money Detector Rupiah")
    print("=" * 60)
    print(f"  Model  : {MODEL_BASE}")
    print(f"  Dataset: {DATASET_YAML}")
    print(f"  Epochs : {EPOCHS}")
    print(f"  Imgsz  : {IMGSZ}")
    print(f"  Batch  : {BATCH}")
    print("=" * 60)

    # Load model YOLOv8-OBB pretrained atau checkpoint terakhir (resume)
    checkpoint_path = "runs/obb/runs/detect/money_detector/weights/last.pt"
    if os.path.exists(checkpoint_path):
        print(f"🔄 Checkpoint ditemukan! Melanjutkan training dari: {checkpoint_path}")
        model = YOLO(checkpoint_path)
        resume_flag = True
    else:
        print(f"🔄 Checkpoint tidak ditemukan. Memulai training baru menggunakan: {MODEL_BASE}")
        model = YOLO(MODEL_BASE)
        resume_flag = False

    # Mulai training
    results = model.train(
        resume=resume_flag,
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        project=PROJECT,
        name=NAME,
        device=DEVICE,
        patience=20,        # Early stopping jika tidak ada improvement
        save=True,
        save_period=10,     # Simpan checkpoint setiap 10 epoch
        plots=True,         # Generate grafik training
        verbose=True,
        # Augmentasi
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=45.0,       # OBB butuh rotasi augmentasi
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    print("\n✅ Training selesai!")
    print(f"📁 Model terbaik: {PROJECT}/{NAME}/weights/best.pt")
    return results


def evaluate():
    """Evaluasi model pada dataset validasi."""
    model_path = f"{PROJECT}/{NAME}/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"❌ Model tidak ditemukan: {model_path}")
        print("   Jalankan train() terlebih dahulu!")
        return

    model   = YOLO(model_path)
    metrics = model.val(data=DATASET_YAML)

    print("\n📊 HASIL EVALUASI:")
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["train", "eval", "all"], default="all")
    args = parser.parse_args()

    if args.action in ("train", "all"):
        train()
    if args.action in ("eval", "all"):
        evaluate()
