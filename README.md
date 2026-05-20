 🚗 Car Parking Detection System

Bu proje, otopark alanlarında araç tespiti ve boş park yeri analizini gerçekleştiren bir bilgisayarlı görü sistemidir.

## 📌 Özellikler

- 🔍 YOLOv8 ile araç tespiti
- 🧠 RT-DETR (Transformer tabanlı model) karşılaştırması
- 🎥 Video üzerinden gerçek zamanlı analiz
- 🅿️ Park alanı doluluk/boşluk tespiti
- 🔢 (Opsiyonel) plaka okuma entegrasyonu
- 📊 Performans metrikleri (mAP50, Precision, Recall)

---

## 🛠️ Kullanılan Teknolojiler

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- RT-DETR
- EasyOCR

---

## 📂 Proje Yapısı


car-parking-detection/
│
├── datasets/ # Eğitim verileri
├── models/ # Eğitilmiş modeller
├── outputs/
│ └── videos/ # Çıkış videoları
├── input/ # Giriş videoları
├── scripts/ # Python scriptleri
├── runs/ # Eğitim sonuçları
└── README.md


---

## ▶️ Kullanım

### 1. Video ile çalıştırma

```bash
python comparemodels.py --video input/video.mp4 --skip 2
Parametreler
--video → giriş videosu
--skip → frame atlama (performans için)
🎥 Örnek Çıktılar

outputs/videos/ klasöründe işlenmiş videolar bulunmaktadır.

Bu videolar:

Araç tespiti (bounding box)
Park alanı doluluk analizi
Model karşılaştırması

içermektedir.

📊 Model Performansı
Model	Precision	Recall	mAP50
YOLOv8	Yüksek	Yüksek	Yüksek
RT-DETR	Orta	Yüksek	Orta