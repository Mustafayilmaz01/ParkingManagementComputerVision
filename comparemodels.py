"""
╔══════════════════════════════════════════════════════════════════════╗
║              MODEL KARŞILAŞTIRMA: YOLO vs RT-DETR                    ║
╠══════════════════════════════════════════════════════════════════════╣
║  A Takımı: Özel Eğitilmiş YOLO                                        ║
║  B Takımı: Sıfır Eğitimli RT-DETR + EasyOCR                          ║
╠══════════════════════════════════════════════════════════════════════╣
║  KULLANIM:                                                            ║
║    Fotoğraf → python comparemodels.py                                 ║
║    Video    → python comparemodels.py --video input/video.mp4         ║
║    Video    → python comparemodels.py --video input/video.mp4 --skip 3║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os, time, glob, base64, argparse
from datetime import datetime
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO, RTDETR
import easyocr

# Dizinleri oluştur
for _d in ("output", "output/compare", "output/video", "input", "models"):
    os.makedirs(_d, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
#  ÇİZİM MOTORU
# ══════════════════════════════════════════════════════════════════════════

def draw_results(frame: np.ndarray, spots: list, plates: list,
                 title: str, infer_ms: float) -> np.ndarray:
    """
    - Kırmızı kutu + DOLU etiketi → dolu park yeri / araç
    - Yeşil kutu  + BOS  etiketi → boş park yeri
    - Sarı metin aracın üstünde  → plaka numarası
    - Sol üst panel              → model adı, ms/FPS, araç sayısı, boş yer sayısı
    """
    out = frame.copy()
    occ_count   = 0
    empty_count = 0

    # ── Park yerleri ──────────────────────────────────────────────────────
    for s in spots:
        x1, y1, x2, y2 = s["bbox"]
        is_occ = s["class"] == "occupied"

        if is_occ:
            occ_count  += 1
            box_color   = (0, 0, 220)
            label_color = (0, 0, 180)
            label_txt   = "DOLU"
        else:
            empty_count += 1
            box_color   = (0, 210, 0)
            label_color = (0, 160, 0)
            label_txt   = "BOS"

        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, 2)

        (lw, lh), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(out, (x1, y1), (x1 + lw + 8, y1 + lh + 6), label_color, -1)
        cv2.putText(out, label_txt, (x1 + 4, y1 + lh + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Plaka overlay'leri ────────────────────────────────────────────────
    for p in plates:
        x1, y1, x2, y2 = p["bbox"]
        text = p["text"]

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        pad = 5
        bx1 = x1
        by1 = max(0, y1 - th - 2 * pad - 2)
        bx2 = x1 + tw + 2 * pad
        by2 = y1

        roi = out[by1:by2, bx1:bx2]
        if roi.size > 0:
            black = np.zeros_like(roi)
            out[by1:by2, bx1:bx2] = cv2.addWeighted(black, 0.6, roi, 0.4, 0)

        cv2.putText(out, text, (bx1 + pad, by2 - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 1)

    # ── Sol üst bilgi paneli ──────────────────────────────────────────────
    fps_val  = int(1000 / infer_ms) if infer_ms > 0 else 0
    panel_w, panel_h = 460, 128

    roi_p = out[8: 8 + panel_h, 8: 8 + panel_w]
    if roi_p.size > 0:
        dark = np.full_like(roi_p, (15, 15, 25))
        out[8: 8 + panel_h, 8: 8 + panel_w] = cv2.addWeighted(dark, 0.78, roi_p, 0.22, 0)
    cv2.rectangle(out, (8, 8), (8 + panel_w, 8 + panel_h), (70, 70, 100), 1)

    cv2.putText(out, title,
                (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"{infer_ms:.1f} ms  |  {fps_val} FPS",
                (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"Arac Sayisi : {occ_count}",
                (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 80), 1, cv2.LINE_AA)
    cv2.putText(out, f"Bos Yer     : {empty_count}",
                (18, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 80), 1, cv2.LINE_AA)

    return out   # BGR


# ══════════════════════════════════════════════════════════════════════════
#  PIPELINE A: ÖZEL EĞİTİLMİŞ YOLO
# ══════════════════════════════════════════════════════════════════════════

class CustomTrainedPipeline:
    def __init__(self):
        print("🔵 Özel YOLO modelleri yükleniyor...")
        self.spot_model = YOLO("models/parking_spots_yeni.pt")
        self.plate_det  = YOLO("models/plate_detection.pt")
        self.plate_read = YOLO("models/plate_reading.pt")
        print("✅ YOLO hazır.")

    def process(self, frame: np.ndarray):
        t0 = time.time()
        spots, plates = [], []

        for r in self.spot_model(frame, conf=0.4, verbose=False):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_name = self.spot_model.names[int(box.cls[0])].lower()
                status = "occupied" if cls_name in ["occupied", "dolu", "1", "vehicle"] else "empty"
                spots.append({"bbox": (x1, y1, x2, y2), "class": status})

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
                        plates.append({"bbox": (x1, y1, x2, y2),
                                       "text": "".join(c[1] for c in chars).upper()})

        return spots, plates, (time.time() - t0) * 1000   # ms cinsinden


# ══════════════════════════════════════════════════════════════════════════
#  PIPELINE B: RT-DETR + EASYOCR
# ══════════════════════════════════════════════════════════════════════════

class RTDETRPipeline:
    def __init__(self):
        print("🔴 RT-DETR modeli yükleniyor...")
        self.car_model = RTDETR("rtdetr-l.pt")
        print("📖 EasyOCR yükleniyor...")
        self.reader = easyocr.Reader(['tr', 'en'], gpu=True)
        self.vehicle_classes = [2, 3, 5, 7]
        print("✅ RT-DETR + EasyOCR hazır.")

    def process(self, frame: np.ndarray):
        t0 = time.time()
        spots, plates = [], []

        results = self.car_model.predict(frame, classes=self.vehicle_classes,
                                         conf=0.4, verbose=False)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                spots.append({"bbox": (x1, y1, x2, y2), "class": "occupied"})

                car_crop = frame[max(0, y1):y2, max(0, x1):x2]
                if car_crop.size > 0:
                    for raw in self.reader.readtext(car_crop, detail=0):
                        text = raw.replace(" ", "").replace("-", "").upper()
                        if (4 <= len(text) <= 12
                                and any(c.isdigit() for c in text)
                                and any(c.isalpha() for c in text)):
                            plates.append({"bbox": (x1, y1, x2, y2), "text": text})
                            break

        return spots, plates, (time.time() - t0) * 1000   # ms cinsinden


# ══════════════════════════════════════════════════════════════════════════
#  FOTOĞRAF İŞLEME
# ══════════════════════════════════════════════════════════════════════════

def process_photos(pipe_a: CustomTrainedPipeline, pipe_b: RTDETRPipeline):
    files = []
    for e in ("jpg", "jpeg", "png", "JPG", "PNG"):
        files.extend(glob.glob(f"input/*.{e}"))

    if not files:
        print("⚠️  'input/' klasöründe fotoğraf bulunamadı!")
        return

    print(f"\n📷 {len(files)} fotoğraf işleniyor...\n")
    results = []

    for idx, file in enumerate(files):
        print(f"  [{idx+1}/{len(files)}] {Path(file).name}")
        frame = cv2.imread(file)
        if frame is None:
            continue

        c_spots, c_plates, c_ms = pipe_a.process(frame)
        t_spots, t_plates, t_ms = pipe_b.process(frame)

        img_c = draw_results(frame, c_spots, c_plates, "YOLO", c_ms)
        img_t = draw_results(frame, t_spots, t_plates, "RT-DETR + EasyOCR", t_ms)

        path_c = f"output/compare/yolo_{Path(file).name}"
        path_t = f"output/compare/rtdetr_{Path(file).name}"
        cv2.imwrite(path_c, img_c)
        cv2.imwrite(path_t, img_t)

        print(f"         YOLO  → {c_ms:.0f} ms | Araç: {sum(1 for s in c_spots if s['class']=='occupied')} | Plaka: {len(c_plates)}")
        print(f"         RTDET → {t_ms:.0f} ms | Araç: {len(t_spots)} | Plaka: {len(t_plates)}")

        results.append({
            "file": Path(file).name,
            "custom_img": path_c, "custom_time": c_ms / 1000, "custom_plates": c_plates,
            "trans_img":  path_t, "trans_time":  t_ms / 1000, "trans_plates":  t_plates,
        })

    _generate_html(results)
    print(f"\n✅ Tamamlandı → output/compare/")


# ══════════════════════════════════════════════════════════════════════════
#  VİDEO İŞLEME
# ══════════════════════════════════════════════════════════════════════════

def process_video(video_path: str,
                  pipe_a: CustomTrainedPipeline,
                  pipe_b: RTDETRPipeline,
                  frame_skip: int = 2):
    """
    Ham videoyu işler, iki ayrı çıktı videosu üretir (timestamp'li):
      output/video/yolo_YYYYMMDD_HHMMSS.mp4
      output/video/rtdetr_YYYYMMDD_HHMMSS.mp4
    app.py Demo Modunda otomatik görünür.
    """
    cap    = cv2.VideoCapture(video_path)
    fps    = max(1, int(cap.get(cv2.CAP_PROP_FPS)))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_a  = f"output/video/yolo_{ts}_tmp.mp4"
    tmp_b  = f"output/video/rtdetr_{ts}_tmp.mp4"
    out_a  = f"output/video/yolo_{ts}.mp4"
    out_b  = f"output/video/rtdetr_{ts}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wrt_a  = cv2.VideoWriter(tmp_a, fourcc, fps, (width, height))
    wrt_b  = cv2.VideoWriter(tmp_b, fourcc, fps, (width, height))

    print(f"\n🎥 Video: {Path(video_path).name}")
    print(f"   {width}×{height} @ {fps} FPS | {total} kare | skip={frame_skip}")
    print(f"   Tahmini işlenecek kare: ~{total // frame_skip}\n")

    # Önceki kare sonuçları (skip'li kareler için)
    prev_c = ([], [], 0.0)
    prev_t = ([], [], 0.0)
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip == 0:
            prev_c = pipe_a.process(frame)
            prev_t = pipe_b.process(frame)

        c_spots, c_plates, c_ms = prev_c
        t_spots, t_plates, t_ms = prev_t

        img_a = draw_results(frame, c_spots, c_plates, "YOLO", c_ms)
        img_b = draw_results(frame, t_spots, t_plates, "RT-DETR + EasyOCR", t_ms)

        wrt_a.write(img_a)
        wrt_b.write(img_b)

        # Konsol ilerleme çubuğu — her 50 karede bir
        if frame_idx % 50 == 0:
            pct = frame_idx / total * 100
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"  [{bar}] {pct:5.1f}%  "
                  f"kare {frame_idx}/{total}  "
                  f"YOLO={c_ms:.0f}ms  RTDETR={t_ms:.0f}ms", end="\r")

        frame_idx += 1

    cap.release()
    wrt_a.release()
    wrt_b.release()

    print(f"\n\n✅ Video tamamlandı! {frame_idx} kare işlendi.")
    print("\n🔄 H.264 (tarayıcı uyumlu) formatına dönüştürülüyor...")

    import subprocess
    for tmp, out in [(tmp_a, out_a), (tmp_b, out_b)]:
        cmd = [
            "ffmpeg", "-y", "-i", tmp,
            "-c:v", "libx264", "-preset", "fast",
            "-crf", "23", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            out
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            os.remove(tmp)
            print(f"   ✅ {out}")
        else:
            print(f"   ⚠️ ffmpeg hatası: {tmp}")
            print(result.stderr[-300:])

    print(f"\n   🔵 YOLO   → {out_a}")
    print(f"   🔴 RTDETR → {out_b}")
    print(f"\n   ➜ Bu iki dosyayı app.py'nin '🎬 Demo Modu'na yükle → akıcı izle.")


# ══════════════════════════════════════════════════════════════════════════
#  HTML RAPORU (fotoğraf modu için)
# ══════════════════════════════════════════════════════════════════════════

def _generate_html(results: list):
    cards = ""
    for r in results:
        with open(r["custom_img"], "rb") as f: c_b64 = base64.b64encode(f.read()).decode()
        with open(r["trans_img"],  "rb") as f: z_b64 = base64.b64encode(f.read()).decode()
        cp = ", ".join(p["text"] for p in r["custom_plates"]) or "Yok"
        tp = ", ".join(p["text"] for p in r["trans_plates"])  or "Yok"
        cards += f"""
        <div style="background:#1e1e2e;padding:20px;border-radius:10px;
                    margin-bottom:30px;color:white;font-family:sans-serif;">
            <h3 style="margin-top:0;color:#cbd5e1;">{r['file']}</h3>
            <div style="display:flex;gap:20px;">
                <div style="flex:1;">
                    <h4 style="color:#6366f1;">YOLO</h4>
                    <img src="data:image/jpeg;base64,{c_b64}"
                         style="width:100%;border-radius:8px;margin-bottom:8px;">
                    <p>🕒 {r['custom_time']*1000:.0f} ms &nbsp;|&nbsp;
                       🚘 Plakalar: <b style="color:#86efac;">{cp}</b></p>
                </div>
                <div style="flex:1;">
                    <h4 style="color:#f43f5e;">RT-DETR + EasyOCR</h4>
                    <img src="data:image/jpeg;base64,{z_b64}"
                         style="width:100%;border-radius:8px;margin-bottom:8px;">
                    <p>🕒 {r['trans_time']*1000:.0f} ms &nbsp;|&nbsp;
                       🚘 Plakalar: <b style="color:#86efac;">{tp}</b></p>
                </div>
            </div>
        </div>"""

    html = f"""<html><head><meta charset="utf-8"><title>Karşılaştırma</title></head>
    <body style="background:#0f0f13;padding:40px;">
    <h1 style="color:white;font-family:sans-serif;">YOLO vs RT-DETR — Karşılaştırma</h1>
    {cards}</body></html>"""

    out = "output/compare/dashboard.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"🌐 HTML rapor → {out}")


# ══════════════════════════════════════════════════════════════════════════
#  GİRİŞ NOKTASI
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="YOLO vs RT-DETR karşılaştırma aracı"
    )
    parser.add_argument(
        "--video", "-v",
        default=None,
        help="İşlenecek video dosyasının yolu (örn: input/otopark.mp4)"
    )
    parser.add_argument(
        "--skip", "-s",
        type=int, default=2,
        help="Kare atlama değeri (varsayılan: 2)"
    )
    args = parser.parse_args()

    pipe_a = CustomTrainedPipeline()
    pipe_b = RTDETRPipeline()
    print()

    if args.video:
        if not Path(args.video).exists():
            print(f"❌ Dosya bulunamadı: {args.video}")
            return
        process_video(args.video, pipe_a, pipe_b, frame_skip=args.skip)
    else:
        process_photos(pipe_a, pipe_b)


if __name__ == "__main__":
    main()
