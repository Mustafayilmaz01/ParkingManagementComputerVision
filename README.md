# 🅿️ Parking Management & License Plate Recognition System

> End-to-end computer vision pipeline for automated parking management — custom-trained YOLOv8 three-stage pipeline vs. zero-training RT-DETR + EasyOCR comparison.

**CEN 462 — Introduction to Computer Vision**  
Mustafa Yılmaz (2021555071) · Mustafa Kayıklık (2021555037)

---

## 📌 Project Overview

This project develops a three-stage computer vision pipeline that fully automates parking lot management:

1. **Parking Spot Detection** — Classifies each spot as empty or occupied using a fine-tuned YOLOv8n model
2. **License Plate Detection** — Localizes the plate region on each vehicle
3. **License Plate Reading** — Performs character-level recognition across 33 classes (digits 0–9, letters A–Z)

The system also benchmarks the custom YOLO pipeline against a zero-training **RT-DETR-L + EasyOCR** approach and presents all results through an interactive Streamlit dashboard.

---

## 🏆 Model Performance

| Model | Task | mAP@50 | mAP@50-95 | Precision | Recall | Training Time |
|---|---|---|---|---|---|---|
| YOLOv8n | Parking Spot Detection | **97.78%** | 84.25% | 96.98% | 94.67% | ~78 min |
| YOLOv8n | License Plate Detection | **99.09%** | 84.32% | 99.25% | 97.79% | ~27 min |
| YOLOv8n | Character Recognition | **98.46%** | 72.45% | 97.53% | 98.84% | ~16 min |

> Total training time ~121 minutes · Hardware: NVIDIA RTX 3050 Ti

---

## 📁 Project Structure

```
├── app.py                  # Streamlit web interface (main application)
├── parking_system.py       # Standalone parking management system
├── comparemodels.py        # YOLO vs RT-DETR comparison script
├── train_models.py         # Model training script (three tasks)
├── convert_videos.py       # Converts output videos to H.264
│
├── models/
│   ├── parking_spots_yeni.pt   # Parking spot detection model
│   ├── plate_detection.pt      # License plate detection model
│   └── plate_reading.pt        # Character recognition model
│
├── input/                  # Input images / videos
├── output/
│   ├── images/             # Processed images
│   ├── video/              # Processed videos
│   ├── compare/            # YOLO vs RT-DETR comparison outputs
│   ├── dashboard.html      # HTML analysis report
│   └── report.json         # JSON output report
└── datasets/               # Training datasets
```

---

## ⚙️ Installation

### Requirements

```bash
pip install ultralytics easyocr streamlit opencv-python imageio[ffmpeg]
```

> ffmpeg must be installed on your system (required for video conversion).

### Download Models

Place the trained `.pt` files in the `models/` directory:

- `models/parking_spots_yeni.pt`
- `models/plate_detection.pt`
- `models/plate_reading.pt`

---

## 🚀 Usage

### 1. Streamlit Web Interface (Recommended)

```bash
streamlit run app.py
```

The interface provides three tabs: **Photo**, **Video**, and **Report**.

### 2. Single Image / Folder Processing

```bash
# Process all images in the input/ folder
python parking_system.py

# Process a specific file
python parking_system.py --input input/parking_lot.jpg
```

The HTML report is saved to `output/dashboard.html` and JSON output to `output/report.json`.

### 3. YOLO vs RT-DETR Comparison

```bash
# Photo comparison (all images in input/)
python comparemodels.py

# Video comparison
python comparemodels.py --video input/parking.mp4

# With frame skipping (faster)
python comparemodels.py --video input/parking.mp4 --skip 3
```

Outputs are saved under `output/compare/` with an HTML report generated automatically.

### 4. Video Format Conversion

If browser playback issues occur:

```bash
python convert_videos.py
```

### 5. Model Training

```bash
# Single task
python train_models.py --task parking_spots
python train_models.py --task plate_detection
python train_models.py --task plate_reading

# Train all models
python train_models.py --task all --api-key YOUR_ROBOFLOW_KEY

# Demo mode (no API key required)
python train_models.py --task all --demo
```

---

## 📊 Dataset Information

| Dataset | Task | Images | Classes | Split |
|---|---|---|---|---|
| toplama (Roboflow) | Parking Spot Detection | 3,125 | 2 (empty, occupied) | 70% / 20% / 10% |
| plate-detection-vh2rk | License Plate Detection | 1,946 | 1 (plate) | 60% / 20% / 20% |
| plaka-cript | Character Recognition | 2,723 | 33 (0–9, A–Z) | 92% / 8% / 0% |

---

## 🔬 Training Details

All models were fine-tuned from **YOLOv8n** (Nano) initialized with official COCO pre-trained weights.

| Parameter | Parking Detection | Plate Detection | Character Recognition |
|---|---|---|---|
| Epochs | 100 / 100 | 100 / 100 | 83 / 150 (early stop) |
| Batch Size | 16 | 16 | 32 |
| Image Size | 640 × 640 | 640 × 640 | 320 × 320 |
| Patience | 100 | 20 | 20 |
| Horizontal Flip | ✅ 0.5 | ❌ 0.0 | ❌ 0.0 |
| Mixup | 0.0 | 0.1 | 0.1 |
| Optimizer | SGD (mom: 0.937) | SGD (mom: 0.937) | SGD (mom: 0.937) |
| Learning Rate | lr0: 0.01, lrf: 0.01 | lr0: 0.01, lrf: 0.01 | lr0: 0.01, lrf: 0.01 |

> Horizontal flip (`fliplr: 0.0`) is disabled for plate and character models — enabling it produces mirrored plates that become unreadable.

---

## 🏗️ System Architecture

```
Input Image
     │
     ▼
[Stage 1] YOLOv8n ──► Parking Spot Detection (empty / occupied)
     │
     ▼
[Stage 2] YOLOv8n ──► License Plate Localization
     │
     ▼
[Stage 3] YOLOv8n ──► Character Recognition (33 classes)
     │
     ▼
Visualization + HTML / JSON Report
```

The **comparison pipeline** sends the same input to two approaches in parallel:

- **Pipeline A** — Custom-trained 3× YOLOv8n
- **Pipeline B** — RT-DETR-L (zero training) + EasyOCR

---

## 💡 Key Design Decisions

- **Three specialized models** — Splitting the task into three dedicated models significantly outperforms a single multi-class model.
- **320 px for character recognition** — Smaller input size is sufficient for fine character detail; it also allowed doubling the batch size on the same VRAM budget.
- **Early stopping on character model** — Training halted at epoch 83 (best checkpoint: epoch 57), indicating healthy convergence with no overfitting.
- **AMP enabled** — Automatic Mixed Precision was used across all training runs, reducing memory usage and speeding up training without accuracy loss.
- **No horizontal flip on plate models** — Preserves correct character orientation; mirrored plates would confuse the character recognizer.

---

## 🔮 Future Work

- Unify the three models into a single multi-task architecture
- Expand datasets to cover night-time, rainy, and occluded plate scenarios
- Edge deployment on Jetson Nano / Raspberry Pi (TorchScript export already configured)
- Database integration for automated vehicle entry/exit logging and billing
- Explore YOLOv8s/m variants for improved accuracy where latency is less critical

---

## 📚 References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com)
- [RT-DETR Paper](https://arxiv.org/abs/2304.08069)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Roboflow — Parking Dataset](https://universe.roboflow.com/mustafa-yilmaz-rfhx3/toplama)
- [Roboflow — Plate Detection](https://universe.roboflow.com/guler-kandeger/plate-detection-vh2rk)
- [Roboflow — Plate Reading](https://universe.roboflow.com/metehan-yasar/plaka-cript)
