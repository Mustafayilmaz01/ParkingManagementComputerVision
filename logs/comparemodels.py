"""
╔══════════════════════════════════════════════════════════════════════╗
║         AKADEMİK MODEL KARŞILAŞTIRMA: CNN vs TRANSFORMER             ║
╠══════════════════════════════════════════════════════════════════════╣
║  A Takımı: Özel Eğitilmiş YOLOv8 (CNN Mimarisi)                      ║
║  B Takımı: Sıfır Eğitimli RT-DETR (Transformer Mimarisi) + EasyOCR   ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os, time, glob, base64
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO, RTDETR  # RTDETR'yi özel olarak içeri aktarıyoruz
import easyocr

# Dizinleri oluştur
for _d in ("output", "output/compare", "input", "models"):
    os.makedirs(_d, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════
#  PIPELINE A: SENİN ÖZEL EĞİTTİĞİN SİSTEM (YOLO)
# ══════════════════════════════════════════════════════════════════════════
class CustomTrainedPipeline:
    def __init__(self):
        self.spot_model = YOLO("models/parking_spots_yeni.pt")
        self.plate_det = YOLO("models/plate_detection.pt")
        self.plate_read = YOLO("models/plate_reading.pt")
        
    def process(self, frame: np.ndarray):
        start_time = time.time()
        
        # 1. Park Yerleri
        spots = []
        for r in self.spot_model(frame, conf=0.4, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_name = self.spot_model.names[int(box.cls[0])].lower()
                status = "occupied" if cls_name in ["occupied", "dolu", "1"] else "empty"
                spots.append({"bbox": (x1, y1, x2, y2), "class": status})
                
        # 2. Plakalar (YOLO Karakter Okuma ile)
        plates = []
        for r in self.plate_det(frame, conf=0.5, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                
                if crop.size > 0:
                    chars = []
                    for cr in self.plate_read(crop, conf=0.5, verbose=False):
                        for cbox in cr.boxes:
                            chars.append((float(cbox.xyxy[0][0]), cr.names[int(cbox.cls[0])]))
                    if chars:
                        chars.sort(key=lambda x: x[0])
                        text = "".join(c[1] for c in chars)
                        plates.append({"bbox": (x1, y1, x2, y2), "text": text})

        end_time = time.time()
        return spots, plates, (end_time - start_time)

# ══════════════════════════════════════════════════════════════════════════
#  PIPELINE B: SIFIR EĞİTİM TRANSFORMER (RT-DETR) + EASYOCR
# ══════════════════════════════════════════════════════════════════════════
class TransformerPipeline:
    def __init__(self):
        # YOLO DEĞİL! Tamamen Transformer tabanlı, fabrikadan çıktığı gibi bir model.
        # İlk çalıştırdığında rtdetr-l.pt (Large) dosyasını otomatik indirecektir.
        print("🤖 RT-DETR (Transformer) modeli yükleniyor...")
        self.car_model = RTDETR("rtdetr-l.pt") 
        
        # EasyOCR Motoru
        print("📖 EasyOCR (Plaka Okuyucu) yükleniyor...")
        self.reader = easyocr.Reader(['tr', 'en'], gpu=True)
        
        # COCO Veri Seti Araç Sınıfları (Araba, Motosiklet, Otobüs, Kamyon)
        self.vehicle_classes = [2, 3, 5, 7] 

    def process(self, frame: np.ndarray):
        start_time = time.time()
        
        spots = []
        plates = []
        
        # RT-DETR ile araçları bul
        results = self.car_model.predict(frame, classes=self.vehicle_classes, conf=0.4, verbose=False)
        
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Transformer sadece aracı bulur, boş park yerlerini bilemez
                spots.append({"bbox": (x1, y1, x2, y2), "class": "occupied"})
                
                # Aracın plakasını bulmak için aracı kırpıp doğrudan EasyOCR'a veriyoruz
                car_crop = frame[max(0, y1):y2, max(0, x1):x2]
                if car_crop.size > 0:
                    ocr_result = self.reader.readtext(car_crop, detail=0)
                    if ocr_result:
                        text = "".join(ocr_result).replace(" ", "").upper()
                        if len(text) >= 5: 
                            plates.append({"bbox": (x1, y1, x2, y2), "text": text})

        end_time = time.time()
        return spots, plates, (end_time - start_time)

# ══════════════════════════════════════════════════════════════════════════
#  ÇİZİM VE KARŞILAŞTIRMA MOTORU
# ══════════════════════════════════════════════════════════════════════════
def draw_results(frame, spots, plates, title, infer_time):
    out = frame.copy()
    
    occ_count = 0
    for s in spots:
        x1, y1, x2, y2 = s["bbox"]
        is_occ = s["class"] == "occupied"
        color = (0, 0, 255) if is_occ else (0, 255, 0)
        if is_occ: occ_count += 1
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        
    for p in plates:
        x1, y1, x2, y2 = p["bbox"]
        cv2.rectangle(out, (x1, y1 - 25), (x1 + 150, y1), (0,0,0), -1)
        cv2.putText(out, p["text"], (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
    cv2.rectangle(out, (10, 10), (450, 110), (20, 20, 20), -1)
    cv2.putText(out, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, f"Hiz: {infer_time:.3f} sn ({int(1/infer_time)} FPS)", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.putText(out, f"Bulunan Arac: {occ_count}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    
    return out

def generate_comparison_html(results):
    html_cards = ""
    for r in results:
        with open(r["custom_img"], "rb") as f: c_b64 = base64.b64encode(f.read()).decode()
        with open(r["trans_img"], "rb") as f: z_b64 = base64.b64encode(f.read()).decode()
        
        custom_plates = ", ".join([p["text"] for p in r["custom_plates"]])
        trans_plates = ", ".join([p["text"] for p in r["trans_plates"]])
        
        html_cards += f"""
        <div style="background:#1e1e2e; padding:20px; border-radius:10px; margin-bottom:30px; color:white; font-family:sans-serif;">
            <h3 style="margin-top:0; color:#cbd5e1;">Dosya: {r['file']}</h3>
            <div style="display:flex; gap:20px;">
                <div style="flex:1;">
                    <h4 style="color:#6366f1;">Özel Eğitilmiş YOLO Sistemi (CNN)</h4>
                    <img src="data:image/jpeg;base64,{c_b64}" style="width:100%; border-radius:8px; margin-bottom:10px;">
                    <p style="margin:5px 0;">🕒 İşlem Süresi: <b style="color:#fcd34d;">{r['custom_time']:.3f} sn</b></p>
                    <p style="margin:5px 0;">🚘 Okunan Plakalar: <b style="color:#86efac;">{custom_plates if custom_plates else 'Yok'}</b></p>
                </div>
                <div style="flex:1;">
                    <h4 style="color:#f43f5e;">Sıfır Eğitimli RT-DETR (Transformer) + EasyOCR</h4>
                    <img src="data:image/jpeg;base64,{z_b64}" style="width:100%; border-radius:8px; margin-bottom:10px;">
                    <p style="margin:5px 0;">🕒 İşlem Süresi: <b style="color:#fcd34d;">{r['trans_time']:.3f} sn</b></p>
                    <p style="margin:5px 0;">🚘 Okunan Plakalar: <b style="color:#86efac;">{trans_plates if trans_plates else 'Yok'}</b></p>
                </div>
            </div>
        </div>
        """
        
    html = f"""<html><head><meta charset="utf-8"><title>Mimari Karşılaştırma</title></head>
    <body style="background:#0f0f13; padding:40px;">
        <h1 style="color:white; font-family:sans-serif;">Akademik Karşılaştırma: Özelleştirilmiş CNN vs Hazır Transformer</h1>
        {html_cards}
    </body></html>"""
    
    with open("output/compare/dashboard.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("✅ Karşılaştırma Raporu Oluşturuldu: output/compare/dashboard.html")

def main():
    pipe_a = CustomTrainedPipeline()
    pipe_b = TransformerPipeline()
    
    files = []
    for e in ("jpg","jpeg","png","JPG","PNG"):
        files.extend(glob.glob(f"input/*.{e}"))
    
    if not files:
        print("⚠️ 'input' klasöründe resim bulunamadı!")
        return
        
    results = []
    for idx, file in enumerate(files):
        print(f"İşleniyor [{idx+1}/{len(files)}]: {file}")
        frame = cv2.imread(file)
        if frame is None: continue
        
        # A Takımı (Senin Özel YOLO Sistemin)
        c_spots, c_plates, c_time = pipe_a.process(frame)
        img_c = draw_results(frame, c_spots, c_plates, "YOLO (Ozel Egitim)", c_time)
        path_c = f"output/compare/yolo_{Path(file).name}"
        cv2.imwrite(path_c, img_c)
        
        # B Takımı (Sıfır Eğitimli Transformer Sistemi)
        t_spots, t_plates, t_time = pipe_b.process(frame)
        img_t = draw_results(frame, t_spots, t_plates, "RT-DETR (Sifir Egitim) + OCR", t_time)
        path_t = f"output/compare/rtdetr_{Path(file).name}"
        cv2.imwrite(path_t, img_t)
        
        results.append({
            "file": Path(file).name,
            "custom_img": path_c, "custom_time": c_time, "custom_plates": c_plates,
            "trans_img": path_t, "trans_time": t_time, "trans_plates": t_plates
        })
        
    generate_comparison_html(results)

if __name__ == "__main__":
    main()