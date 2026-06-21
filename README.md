# 💰 Money Detector — YOLOv8-OBB + EasyOCR

Sistem deteksi dan pengenalan **uang kertas Rupiah Indonesia** menggunakan **YOLOv8 Oriented Bounding Box (OBB)** untuk deteksi objek, dan **EasyOCR** untuk pembacaan nominal secara real-time.

## 🎯 Kelas yang Dideteksi

| Nominal | Kelas |
|---------|-------|
| Rp 1.000 | `rp1000` |
| Rp 2.000 | `rp2000` |
| Rp 5.000 | `rp5000` |
| Rp 10.000 | `rp10000` |
| Rp 20.000 | `rp20000` |
| Rp 50.000 | `rp50000` |
| Rp 100.000 | `rp100000` |

## 📦 Dataset

- **685 gambar** (train/val/test)
- Format: **YOLOv8-OBB** (Oriented Bounding Box)
- Resolusi: **512×512 px**
- Sumber: [Roboflow Universe](https://universe.roboflow.com/9azmi-muhammad-bakir-s-workspace/yolo-wgy5m)
- Lisensi: CC BY 4.0

## ⚙️ Instalasi

```bash
# Clone repo
git clone https://github.com/<USERNAME>/<REPO_NAME>.git
cd <REPO_NAME>

# Install dependencies
pip install -r requirements.txt

# Jika menggunakan GPU NVIDIA (direkomendasikan)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 🚀 Cara Penggunaan

### 1. Training Model

```bash
python train_model.py
```

Model terbaik tersimpan di: `runs/detect/money_detector/weights/best.pt`

### 2. Deteksi Real-time (Kamera)

```bash
python money_detector.py --mode realtime --source 0
```

### 3. Deteksi pada Gambar

```bash
python money_detector.py --mode image --source "path/ke/gambar.jpg"
```

### 4. Tanpa EasyOCR (lebih cepat)

```bash
python money_detector.py --mode realtime --no-ocr
```

## 🗂️ Struktur Folder

```
.
├── data.yaml            # Konfigurasi dataset YOLO
├── requirements.txt     # Library yang dibutuhkan
├── train_model.py       # Script training YOLOv8-OBB
├── money_detector.py    # Script inferensi (gambar & real-time)
├── train/               # Data training
├── valid/               # Data validasi
└── test/                # Data pengujian
```

## 🛠️ Teknologi

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — Deteksi objek dengan OBB
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) — Optical Character Recognition
- [OpenCV](https://opencv.org/) — Pemrosesan gambar dan video

## 📊 Pilihan Model

| Model | Kecepatan | Akurasi | VRAM |
|-------|-----------|---------|------|
| `yolov8n-obb` | ⚡⚡⚡ | ⭐⭐ | ~2GB |
| `yolov8s-obb` | ⚡⚡ | ⭐⭐⭐ | ~4GB |
| `yolov8m-obb` | ⚡ | ⭐⭐⭐⭐ | ~6GB |

Edit `MODEL_BASE` di `train_model.py` untuk mengganti model.
