"""
╔══════════════════════════════════════════════════════════════════════╗
║         OTOPARK YÖNETİM SİSTEMİ  —  Kendi Modelinle (Tam Akış)     ║
╠══════════════════════════════════════════════════════════════════════╣
║  Kullanılan Modeller:                                                ║
║  1. models/parking_spots_yeni.pt → Otopark boş/dolu tespiti        ║
║  2. models/plate_detection.pt    → Plaka kutusu bulma                ║
║  3. models/plate_reading.pt      → Plaka karakterlerini okuma        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import argparse, base64, glob, json, logging, os, sys
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ─── Dizinler ────────────────────────────────────────────────────────────
for _d in ("logs", "output", "output/images", "models", "input"):
    os.makedirs(_d, exist_ok=True)

# ─── Logging ─────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ─── Renkler ─────────────────────────────────────────────────────────────
C_GREEN  = (34,  197,  94)
C_RED    = (239,  68,  68)
C_YELLOW = (251, 191,  36)
C_BLUE   = ( 99, 102, 241)
C_DARK   = ( 15,  23,  42)
C_WHITE  = (255, 255, 255)
C_GRAY   = (156, 163, 175)
FONT     = cv2.FONT_HERSHEY_SIMPLEX

# ══════════════════════════════════════════════════════════════════════════
#  MODÜL 1 — YENİ PARK YERİ MODELİN
# ══════════════════════════════════════════════════════════════════════════
class SpotDetectionModel:
    def __init__(self, model_path: str):
        self._model = None
        self._names = {}
        if Path(model_path).exists():
            try:
                self._model = YOLO(model_path)
                self._names = self._model.names
                log.info(f"✅ [Park Modeli] Yüklendi: {model_path}")
            except Exception as e:
                log.error(f"Model yüklenemedi: {e}")
        else:
            log.warning(f"⚠️ Model bulunamadı: {model_path}")

    def predict(self, frame: np.ndarray, conf: float = 0.40) -> list:
        if self._model is None: return []
        results = []
        for r in self._model(frame, conf=conf, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                c = float(box.conf[0])
                name_raw = self._names.get(cls_id, str(cls_id)).lower()
                
                # Roboflow sınıf eşleştirmesi
                status = "occupied" if name_raw in ["occupied", "dolu", "1", "vehicle"] else "empty"

                results.append({"bbox": (x1, y1, x2, y2), "class": status, "confidence": c})
        return results

# ══════════════════════════════════════════════════════════════════════════
#  MODÜL 2 — TÜRK PLAKA TANIMA
# ══════════════════════════════════════════════════════════════════════════
class TurkishPlateRecognizer:
    def __init__(self, det_path: str, read_path: str, conf: float = 0.50):
        self.conf  = conf
        self._det  = self._load(det_path,  "plaka-tespit")
        self._read = self._load(read_path, "plaka-okuma")

    @staticmethod
    def _load(path: str, tag: str):
        if not Path(path).exists(): return None
        try:
            m = YOLO(path)
            log.info(f"✅ [{tag}] Yüklendi: {path}")
            return m
        except: return None

    def process(self, frame: np.ndarray) -> list:
        results = []
        if self._det is None: return results
        
        for r in self._det(frame, conf=self.conf, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                det_conf = float(box.conf[0])
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                
                if crop.size > 0 and self._read:
                    chars = []
                    for cr in self._read(crop, conf=self.conf, verbose=False):
                        for cbox in cr.boxes:
                            chars.append((float(cbox.xyxy[0][0]), cr.names[int(cbox.cls[0])], float(cbox.conf[0])))
                    
                    if chars:
                        chars.sort(key=lambda x: x[0])
                        text = "".join(c[1] for c in chars)
                        avg_conf = sum(c[2] for c in chars) / len(chars)
                        text = self._normalize(text)
                        
                        results.append({"bbox": (x1,y1,x2,y2), "plate": text, "confidence": round((det_conf+avg_conf)/2, 3)})
        return results

    @staticmethod
    def _normalize(text: str) -> str:
        text = "".join(c for c in text.upper() if c.isalnum())
        if len(text) >= 6:
            city, rest = text[:2], text[2:]
            letters = "".join(c for c in rest if c.isalpha())
            digits  = "".join(c for c in rest if c.isdigit())
            if letters and digits: return f"{city} {letters} {digits}"
        return text

# ══════════════════════════════════════════════════════════════════════════
#  MODÜL 3 — GÖRSELLEŞTİRME VE HTML
# ══════════════════════════════════════════════════════════════════════════
class ParkingVisualizer:
    def draw(self, frame: np.ndarray, detections: list, plates: list, stats: dict) -> np.ndarray:
        out, overlay = frame.copy(), frame.copy()
        
        # Park yerleri çizimi
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            occupied = det["class"] == "occupied"
            color = C_RED if occupied else C_GREEN
            
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.30, out, 0.70, 0, out)
            overlay = out.copy()
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            label = f"{'DOLU' if occupied else 'BOS'} %{int(det.get('confidence',0)*100)}"
            (lw, lh), _ = cv2.getTextSize(label, FONT, 0.42, 1)
            cv2.rectangle(out, (x1, y1-lh-6), (x1+lw+4, y1), color, -1)
            cv2.putText(out, label, (x1+2, y1-3), FONT, 0.42, C_WHITE, 1, cv2.LINE_AA)

        # Plaka çizimi
        for pl in plates:
            if not pl.get("plate"): continue
            x1, y1, x2, y2 = pl["bbox"]
            text = pl["plate"]
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            px, py = (x1+x2)//2 - tw//2 - 4, max(y1 - th - 12, 5)
            cv2.rectangle(out, (px, py), (px+tw+8, py+th+6), C_DARK, -1)
            cv2.rectangle(out, (px, py), (px+tw+8, py+th+6), C_YELLOW, 1)
            cv2.putText(out, text, (px+4, py+th+2), cv2.FONT_HERSHEY_DUPLEX, 0.55, C_YELLOW, 1, cv2.LINE_AA)
            cv2.rectangle(out, (x1, y1), (x2, y2), C_YELLOW, 2)

        # İstatistik Paneli
        pw, ph, x, y = 270, 155, 10, 10
        sub = out[y:y+ph, x:x+pw]
        cv2.addWeighted(np.full_like(sub, C_DARK), 0.87, sub, 0.13, 0, sub)
        out[y:y+ph, x:x+pw] = sub
        cv2.rectangle(out, (x, y), (x+pw, y+ph), C_BLUE, 2)
        
        tot, occ, emp = stats.get("total", 0), stats.get("occupied", 0), stats.get("empty", 0)
        rate = (occ/tot*100) if tot else 0
        
        lines = [
            ("OTOPARK ANALIZ SISTEMI", C_WHITE, 0.50, 1),
            (f"Toplam: {tot} spot", C_GRAY, 0.46, 1),
            (f"Dolu  : {occ}", C_RED, 0.46, 1),
            (f"Bos   : {emp}", C_GREEN, 0.46, 1),
            (f"Doluluk: %{rate:.1f}", C_YELLOW, 0.44, 1),
        ]
        for i, (txt, col, sc, th) in enumerate(lines):
            cv2.putText(out, txt, (x+10, y+25+i*24), FONT, sc, col, th, cv2.LINE_AA)
            
        return out

class DashboardGenerator:
    def generate(self, report: dict, output_path: str = "output/dashboard.html"):
        images = report.get("images", [])
        summary = report.get("summary", {})
        cards = "".join(self._card(img, i) for i, img in enumerate(images))

        html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Otopark Raporu</title>
<style>
body {{background:#080c14;color:#e2e8f0;font-family:sans-serif;padding:30px;}}
.grid {{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:15px;margin-bottom:30px;}}
.card {{background:#111827;border:1px solid #1e293b;padding:20px;border-radius:10px;text-align:center;}}
.val {{font-size:2rem;font-weight:bold;color:#6366f1;margin:10px 0;}}
.img-card {{background:#111827;border:1px solid #1e293b;border-radius:10px;overflow:hidden;margin-bottom:20px;}}
.img-card img {{width:100%;display:block;}}
.meta {{padding:15px;display:flex;justify-content:space-between;align-items:center;}}
.plates span {{background:#f59e0b22;color:#f59e0b;padding:4px 8px;border-radius:4px;margin-right:5px;font-size:12px;}}
</style>
</head>
<body>
    <h2>Otopark Analiz Raporu</h2>
    <div class="grid">
        <div class="card">İşlenen<div class="val">{summary.get('total_images',0)}</div>Görüntü</div>
        <div class="card">Dolu Spot<div class="val" style="color:#ef4444">{summary.get('total_occupied',0)}</div>Toplam</div>
        <div class="card">Boş Spot<div class="val" style="color:#22c55e">{summary.get('total_empty',0)}</div>Toplam</div>
        <div class="card">Plaka<div class="val" style="color:#f59e0b">{summary.get('total_plates',0)}</div>Okundu</div>
    </div>
    {cards}
</body></html>"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        log.info(f"🌐 Dashboard oluşturuldu: {output_path}")

    def _card(self, img_data: dict, idx: int) -> str:
        out_path = img_data.get("output_image", "")
        fname = Path(img_data.get("file", "")).name
        plates = img_data.get("plates", [])
        
        b64 = ""
        if Path(out_path).exists():
            with open(out_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()

        chips = "".join(f'<span>🚘 {p["plate"]}</span>' for p in plates if p.get("plate"))
        
        return f"""
        <div class="img-card">
            <img src="data:image/jpeg;base64,{b64}" alt="{fname}">
            <div class="meta">
                <strong>{fname}</strong>
                <div class="plates">{chips}</div>
            </div>
        </div>"""

# ══════════════════════════════════════════════════════════════════════════
#  MODÜL 4 — ANA SİSTEM ORKESTRATÖRÜ
# ══════════════════════════════════════════════════════════════════════════
class ParkingSystem:
    def __init__(self):
        log.info("=" * 60)
        log.info("  OTOPARK YONETIM SISTEMI — Yeni Model")
        log.info("=" * 60)

        # Modelleri yükle
        self.ps_model = SpotDetectionModel("models/parking_spots_yeni.pt")
        self.plate_rec = TurkishPlateRecognizer("models/plate_detection.pt", "models/plate_reading.pt")
        
        self.visualizer = ParkingVisualizer()
        self.dashboard = DashboardGenerator()

    def process_image(self, image_path: str):
        frame = cv2.imread(image_path)
        if frame is None: return None
        
        # Park yerleri
        preds = self.ps_model.predict(frame)
        occ = sum(1 for p in preds if p["class"] == "occupied")
        stats = {"total": len(preds), "occupied": occ, "empty": len(preds) - occ}
        
        # Plakalar
        plates = self.plate_rec.process(frame)
        valid_plates = [p for p in plates if p["plate"]]
        
        # Çizim
        out_frame = self.visualizer.draw(frame.copy(), preds, valid_plates, stats)
        out_path = f"output/images/{Path(image_path).stem}_analyzed.jpg"
        cv2.imwrite(out_path, out_frame)
        
        log.info(f"📷 {Path(image_path).stem} | Dolu:{occ} Boş:{stats['empty']} Plaka:{len(valid_plates)}")
        return {
            "file": image_path,
            "output_image": out_path,
            "stats": stats,
            "plates": valid_plates
        }

    def process_folder(self, folder: str):
        files = []
        for e in ("jpg","jpeg","png","JPG","PNG"):
            files.extend(glob.glob(f"{folder}/**/*.{e}", recursive=True))
            files.extend(glob.glob(f"{folder}/*.{e}", recursive=False))
            
        files = list(set(files)) # Tekrarları sil
        
        if not files:
            log.warning(f"⚠️ '{folder}' klasöründe hiç resim bulunamadı!")
            return

        log.info(f"📁 {len(files)} görüntü işleniyor...")
        results = []
        for fp in files:
            res = self.process_image(fp)
            if res: results.append(res)
            
        self._finalize(results)

    def _finalize(self, results: list):
        if not results: return

        tot_occ = sum(r["stats"].get("occupied", 0) for r in results)
        tot_emp = sum(r["stats"].get("empty", 0) for r in results)
        tot_plates = sum(len(r.get("plates", [])) for r in results)

        summary = {
            "total_images": len(results),
            "total_occupied": tot_occ,
            "total_empty": tot_emp,
            "total_plates": tot_plates
        }

        report = {
            "generated_at": datetime.now().isoformat(),
            "summary": summary,
            "images": results
        }

        # JSON kaydet
        with open("output/report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            
        # HTML oluştur
        self.dashboard.generate(report)

        print("\n" + "═"*65)
        print("  ANALIZ TAMAMLANDI")
        print("═"*65)
        print(f"  Rapor: output/dashboard.html")
        print(f"  Resimler: output/images/")
        print("═"*65 + "\n")

def main():
    p = argparse.ArgumentParser()
    # Varsayılan klasör 'input' yapıldı
    p.add_argument("--input", default="input", help="İşlenecek klasör veya dosya (varsayılan: input)")
    args = p.parse_args()

    system = ParkingSystem()
    inp = args.input.strip()
    
    if os.path.isdir(inp):
        # Klasörse hepsini işle ve HTML oluştur
        system.process_folder(inp)
    elif os.path.isfile(inp):
        # Tek dosyaysa onu işle ve HTML oluştur
        res = system.process_image(inp)
        if res: system._finalize([res])

if __name__ == "__main__":
    main()