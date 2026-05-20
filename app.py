"""
Otopark AI Analiz Sistemi
YOLO vs RT-DETR — Park Yeri Tespit ve Plaka Okuma Karşılaştırması
"""

import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import time
import tempfile
import os
import io
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

from ultralytics import YOLO, RTDETR
import easyocr

st.set_page_config(
    page_title="Otopark AI Analizi",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded"
)

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.stApp { background: #0a0c10; }
[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #1e2530; }
.stMarkdown p, .stMarkdown li { color: #c9d1d9; }
.stSlider label { color: #c9d1d9 !important; font-size: 13px !important; }
div[data-testid="metric-container"] {
    background: #161b22; border: 1px solid #21262d; border-radius: 10px; padding: 12px;
}
div[data-testid="metric-container"] label { color: #8b949e !important; }
div[data-testid="metric-container"] [data-testid="metric-value"] {
    font-family: 'JetBrains Mono', monospace !important;
    color: #f0f6fc !important; font-size: 22px !important;
}
.section-title {
    display: flex; align-items: center; gap: 10px;
    font-size: 13px; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: #8b949e;
    border-bottom: 1px solid #21262d;
    padding-bottom: 10px; margin: 28px 0 16px;
}
.section-title .dot { width:6px;height:6px;border-radius:50%;background:#6366f1;display:inline-block; }
.model-header {
    background: #161b22; border: 1px solid #21262d; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 16px;
    display: flex; align-items: center; justify-content: space-between;
}
.model-name { font-size: 14px; font-weight: 700; color: #f0f6fc; }
.model-badge {
    font-family: 'JetBrains Mono', monospace; font-size: 10px;
    padding: 3px 8px; border-radius: 20px; font-weight: 700; letter-spacing: 0.05em;
}
.badge-yolo  { background:rgba(99,102,241,0.15);color:#818cf8;border:1px solid rgba(99,102,241,0.3); }
.badge-rtdetr{ background:rgba(239,68,68,0.15);color:#f87171;border:1px solid rgba(239,68,68,0.3); }
.thresh-info {
    background:#161b22;border:1px solid #21262d;border-left:3px solid #6366f1;
    border-radius:6px;padding:10px 14px;margin-top:8px;font-size:12px;color:#8b949e;line-height:1.6;
}
.thresh-info b { color: #c9d1d9; }
.thresh-info .applies {
    display:inline-block;margin-top:6px;background:rgba(99,102,241,0.1);color:#818cf8;
    border-radius:4px;padding:1px 6px;font-size:10px;font-weight:700;letter-spacing:0.05em;
}
.hero-title { font-size:28px;font-weight:700;color:#f0f6fc;letter-spacing:-0.02em;margin-bottom:4px; }
.hero-sub   { font-size:14px;color:#6e7681;margin-bottom:28px; }
button[data-baseweb="tab"] { font-family:'Sora',sans-serif!important;font-size:13px!important;color:#8b949e!important; }
button[data-baseweb="tab"][aria-selected="true"] { color:#f0f6fc!important;border-bottom-color:#6366f1!important; }
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
#  HTML RENDER
# ══════════════════════════════════════════════════════════════════════════
def render_html(html_content: str, height: int = 200):
    full = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
    <style>*{{margin:0;padding:0;box-sizing:border-box;}}body{{background:transparent;font-family:'Sora',sans-serif;color:#c9d1d9;}}</style>
    </head><body>{html_content}</body></html>"""
    components.html(full, height=height, scrolling=False)

# ══════════════════════════════════════════════════════════════════════════
#  MODEL YÜKLEME
# ══════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    with st.spinner("🧠 Modeller yükleniyor..."):
        try:
            spot_model = YOLO("models/parking_spots_yeni.pt")
            plate_det  = YOLO("models/plate_detection.pt")
            plate_read = YOLO("models/plate_reading.pt")
        except Exception as e:
            st.error(f"YOLO modelleri yüklenirken hata: {e}")
            st.stop()
        try:
            rtdetr_model = RTDETR("rtdetr-l.pt")
        except:
            rtdetr_model = YOLO("yolov8n.pt")
        try:
            reader = easyocr.Reader(['tr', 'en'], gpu=True)
        except:
            reader = easyocr.Reader(['tr', 'en'], gpu=False)
        return spot_model, plate_det, plate_read, rtdetr_model, reader

spot_model, plate_det, plate_read, rtdetr_model, reader = load_models()

# ══════════════════════════════════════════════════════════════════════════
#  ÇİZİM — FOTOĞRAF MODU
# ══════════════════════════════════════════════════════════════════════════
def draw_results(frame, spots, plates):
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(2, int(w / 400))
    for s in spots:
        x1, y1, x2, y2 = s["bbox"]
        color = (0, 50, 255) if s["class"] == "occupied" else (0, 220, 80)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = "DOLU" if s["class"] == "occupied" else "BOS"
        cv2.rectangle(out, (x1, y1 - 20), (x1 + 60, y1), color, -1)
        cv2.putText(out, label, (x1+3, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)
    for p in plates:
        x1, y1, x2, y2 = p["bbox"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), thick)
        text = p["text"]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, y2), (x1+tw+12, y2+th+8), (0,0,0), -1)
        cv2.putText(out, text, (x1+6, y2+th+2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,255), 2, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

# ══════════════════════════════════════════════════════════════════════════
#  ÇİZİM — VİDEO MODU
# ══════════════════════════════════════════════════════════════════════════
def draw_video_frame(frame: np.ndarray, spots: list, plates: list,
                     title: str, infer_ms: float) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(2, int(w / 500))
    occ_count = empty_count = 0

    # ── Spot kutuları ────────────────────────────────────────────────────────
    for s in spots:
        x1, y1, x2, y2 = s["bbox"]
        is_occ = s["class"] == "occupied"
        color = (0, 45, 220) if is_occ else (0, 210, 70)
        if is_occ: occ_count += 1
        else:      empty_count += 1
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        lbl = "DOLU" if is_occ else "BOS"
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(out, (x1, y1), (x1+lw+8, y1+lh+6), color, -1)
        cv2.putText(out, lbl, (x1+4, y1+lh+2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255,255,255), 1, cv2.LINE_AA)

    # ── Plakalar ─────────────────────────────────────────────────────────────
    for p in plates:
        x1, y1, x2, y2 = p["bbox"]
        text = p["text"]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        pad = 5
        bx1, by1 = x1, max(0, y1-th-2*pad-2)
        bx2, by2 = x1+tw+2*pad, y1
        roi = out[by1:by2, bx1:bx2]
        if roi.size > 0:
            out[by1:by2, bx1:bx2] = cv2.addWeighted(np.zeros_like(roi), 0.6, roi, 0.4, 0)
        cv2.putText(out, text, (bx1+pad, by2-pad), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0,220,255), 2, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0,220,255), thick)

    # ── Şık köşe paneli ──────────────────────────────────────────────────────
    fps_val = int(1000 / infer_ms) if infer_ms > 0 else 0
    total   = occ_count + empty_count
    ratio   = occ_count / total if total else 0.0
    scale   = min(w, h) / 720.0
    scale   = max(scale, 0.65)

    PW = int(230 * scale)
    PH = int(160 * scale)
    mg = 12                          # sağ-üst köşe, 12 px içeride
    px1 = w - PW - mg
    py1 = mg
    px2 = px1 + PW
    py2 = py1 + PH

    # Arka plan — yarı saydam koyu lacivert
    roi_p = out[py1:py2, px1:px2]
    if roi_p.size > 0:
        solid = np.full_like(roi_p, (18, 20, 30))
        out[py1:py2, px1:px2] = cv2.addWeighted(solid, 0.82, roi_p, 0.18, 0)

    # İnce indigo çerçeve
    cv2.rectangle(out, (px1, py1), (px2, py2), (241, 102, 99), 1, cv2.LINE_AA)

    # Üst renkli şerit (başlık arka planı)
    strip_h = int(26 * scale)
    cv2.rectangle(out, (px1, py1), (px2, py1 + strip_h), (241, 102, 99), -1)

    # Başlık metni (üst şerit üzerinde)
    title_short = title[:14]  # taşmasın
    ts = max(0.35, 0.42 * scale)
    (tw2, th2), _ = cv2.getTextSize(title_short, cv2.FONT_HERSHEY_DUPLEX, ts, 1)
    cv2.putText(out, title_short,
                (px1 + (PW - tw2) // 2, py1 + strip_h - 6),
                cv2.FONT_HERSHEY_DUPLEX, ts, (240, 246, 252), 1, cv2.LINE_AA)

    # Doluluk yüzdesi — ortada büyük
    pct_txt = f"%{int(ratio * 100)}"
    pct_col = (80, 80, 239) if ratio > 0.8 else ((36, 191, 251) if ratio > 0.5 else (153, 211, 52))
    ps = max(0.65, 0.88 * scale)
    (pw3, ph3), _ = cv2.getTextSize(pct_txt, cv2.FONT_HERSHEY_DUPLEX, ps, 2)
    cv2.putText(out, pct_txt,
                (px1 + (PW - pw3) // 2, py1 + strip_h + int(40 * scale)),
                cv2.FONT_HERSHEY_DUPLEX, ps, pct_col, 2, cv2.LINE_AA)

    # "Doluluk" alt etiket
    sub = "Doluluk"
    ss = max(0.27, 0.32 * scale)
    (sw2, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, ss, 1)
    cv2.putText(out, sub,
                (px1 + (PW - sw2) // 2, py1 + strip_h + int(54 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, ss, (110, 120, 140), 1, cv2.LINE_AA)

    # Progress bar
    bar_y  = py1 + strip_h + int(62 * scale)
    bar_m  = int(12 * scale)
    bar_h2 = max(4, int(5 * scale))
    bar_x1, bar_x2 = px1 + bar_m, px2 - bar_m
    cv2.rectangle(out, (bar_x1, bar_y), (bar_x2, bar_y + bar_h2), (35, 37, 50), -1)
    filled = bar_x1 + int((bar_x2 - bar_x1) * min(ratio, 1.0))
    if filled > bar_x1:
        cv2.rectangle(out, (bar_x1, bar_y), (filled, bar_y + bar_h2), pct_col, -1)
    cv2.rectangle(out, (bar_x1, bar_y), (bar_x2, bar_y + bar_h2), (80, 85, 100), 1)

    # Dikey ayraç + DOLU / BOŞ sayıları
    row_y    = py1 + strip_h + int(88 * scale)
    col_mid  = px1 + PW // 2
    cv2.line(out, (col_mid, row_y - 2), (col_mid, row_y + int(36 * scale)),
             (80, 85, 100), 1, cv2.LINE_AA)

    for val, lbl2, col2, ax in [
        (occ_count,   "DOLU", (80,  80, 239), px1 + PW // 4),
        (empty_count, "BOS",  (52, 211, 153), px1 + 3 * PW // 4),
    ]:
        ns = max(0.50, 0.68 * scale)
        (nw2, nh2), _ = cv2.getTextSize(str(val), cv2.FONT_HERSHEY_DUPLEX, ns, 2)
        cv2.putText(out, str(val),
                    (ax - nw2 // 2, row_y + nh2),
                    cv2.FONT_HERSHEY_DUPLEX, ns, col2, 2, cv2.LINE_AA)
        ls = max(0.24, 0.30 * scale)
        (lw3, _), _ = cv2.getTextSize(lbl2, cv2.FONT_HERSHEY_SIMPLEX, ls, 1)
        cv2.putText(out, lbl2,
                    (ax - lw3 // 2, row_y + nh2 + int(14 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, ls, (110, 120, 140), 1, cv2.LINE_AA)

    # FPS — alt orta
    if fps_val > 0:
        fps_txt = f"{infer_ms:.1f} ms  {fps_val} FPS"
        fs2 = max(0.24, 0.30 * scale)
        (fw2, _), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, fs2, 1)
        cv2.putText(out, fps_txt,
                    (px1 + (PW - fw2) // 2, py2 - int(7 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs2, (0, 220, 255), 1, cv2.LINE_AA)

    return out  # BGR

# ══════════════════════════════════════════════════════════════════════════
#  PIPELINE YARDIMCILARI
# ══════════════════════════════════════════════════════════════════════════
def _filter_spots(spots, frame_h, frame_w, max_area_ratio=0.60):
    """
    Görüntünün %60'ından büyük kutuları filtrele.
    YOLO'nun bazen tüm sahneyi 'occupied' diye işaretlemesini engeller.
    """
    frame_area = frame_h * frame_w
    out = []
    for s in spots:
        x1, y1, x2, y2 = s["bbox"]
        box_area = (x2 - x1) * (y2 - y1)
        if box_area / frame_area <= max_area_ratio:
            out.append(s)
    return out

def _run_yolo(frame, conf_spot, conf_plate):
    h, w = frame.shape[:2]
    spots, plates = [], []
    for r in spot_model(frame, conf=conf_spot, verbose=False):
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            cls_name = spot_model.names[int(box.cls[0])].lower()
            status = "occupied" if cls_name in ["occupied","dolu","1","vehicle"] else "empty"
            spots.append({"bbox":(x1,y1,x2,y2),"class":status,"conf":float(box.conf[0])})
    spots = _filter_spots(spots, h, w)

    for r in plate_det(frame, conf=conf_plate, verbose=False):
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            crop = frame[max(0,y1):y2, max(0,x1):x2]
            if crop.size > 0:
                chars = []
                for cr in plate_read(crop, conf=0.5, verbose=False):
                    for cbox in cr.boxes:
                        chars.append((float(cbox.xyxy[0][0]), cr.names[int(cbox.cls[0])]))
                if chars:
                    chars.sort(key=lambda x: x[0])
                    plates.append({"bbox":(x1,y1,x2,y2),"text":"".join(c[1] for c in chars).upper()})
    return spots, plates

def _run_rtdetr(frame, conf_spot):
    """
    RT-DETR araç tespit eder (boş yer bilemez — mimari sınırlama).
    Plaka için EasyOCR: filtre gevşetildi (3+ karakter, rakam VE harf şartı kaldırıldı).
    """
    spots, plates = [], []
    results = rtdetr_model.predict(frame, classes=[2,3,5,7], conf=conf_spot, verbose=False)
    for r in results:
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            spots.append({"bbox":(x1,y1,x2,y2),"class":"occupied","conf":float(box.conf[0])})
            car_crop = frame[max(0,y1):y2, max(0,x1):x2]
            if car_crop.size > 0:
                # Daha geniş alan — aracın alt %40'ı plaka bölgesi
                crop_h = car_crop.shape[0]
                plate_zone = car_crop[int(crop_h*0.55):, :]
                if plate_zone.size > 0:
                    ocr_res = reader.readtext(plate_zone, detail=1)
                    for (bbox_ocr, text, conf_ocr) in ocr_res:
                        text = text.replace(" ","").replace("-","").upper()
                        # Gevşek filtre: 3-12 karakter, en az 1 alfanümerik
                        if 3 <= len(text) <= 12 and conf_ocr > 0.3 and any(c.isalnum() for c in text):
                            plates.append({"bbox":(x1,y1,x2,y2),"text":text})
                            break
    return spots, plates

# ══════════════════════════════════════════════════════════════════════════
#  HTML BILEŞENLER
# ══════════════════════════════════════════════════════════════════════════
def build_plates_html(plates_list):
    if not plates_list:
        return '<p style="color:#6e7681;font-style:italic;font-size:13px;padding:8px 0;">📭 Plaka okunamadı.</p>', 50
    cards = ""
    for i, p in enumerate(plates_list):
        text = p.get("text","")
        cards += f"""
        <div style="display:flex;align-items:center;gap:12px;background:#0d1117;border:1px solid #21262d;
                    border-radius:8px;padding:10px 14px;margin-bottom:8px;">
            <span style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#6e7681;min-width:24px;">#{i+1}</span>
            <div style="display:inline-flex;align-items:stretch;border:2.5px solid #1a1a1a;border-radius:5px;
                        background:#fff;height:40px;box-shadow:0 2px 10px rgba(0,0,0,0.6);">
                <div style="background:#003399;color:white;width:24px;display:flex;flex-direction:column;
                            justify-content:flex-end;align-items:center;padding-bottom:2px;font-size:8px;
                            font-weight:900;border-right:1.5px solid #1a1a1a;border-radius:3px 0 0 3px;">TR</div>
                <div style="color:#1a1a1a;padding:0 14px;font-size:19px;letter-spacing:2px;font-weight:900;
                            line-height:36px;font-family:'Arial Black',sans-serif;">{text}</div>
            </div>
        </div>"""
    return cards, len(plates_list)*68+16


def build_kpi_html(y_occ, y_empty, y_total, rt_occ, y_plates_n, rt_plates_n):
    return f"""
    <style>
      .kpi-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;}}
      .kpi{{background:#161b22;border:1px solid #21262d;border-radius:12px;padding:18px 20px;position:relative;overflow:hidden;}}
      .kpi::before{{content:'';position:absolute;top:0;left:0;right:0;height:2px;border-radius:2px;}}
      .kpi.red::before{{background:linear-gradient(90deg,#ef4444,#f87171);}}
      .kpi.green::before{{background:linear-gradient(90deg,#22c55e,#4ade80);}}
      .kpi.blue::before{{background:linear-gradient(90deg,#6366f1,#818cf8);}}
      .kpi.yellow::before{{background:linear-gradient(90deg,#f59e0b,#fcd34d);}}
      .kpi-lbl{{font-size:10px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#8b949e;margin-bottom:6px;}}
      .kpi-val{{font-family:'JetBrains Mono',monospace;font-size:30px;font-weight:700;color:#f0f6fc;line-height:1;}}
      .kpi-sub{{font-size:11px;color:#6e7681;margin-top:4px;}}
    </style>
    <div class="kpi-grid">
      <div class="kpi red"><div class="kpi-lbl">Dolu Park (YOLO)</div><div class="kpi-val">{y_occ}</div>
        <div class="kpi-sub">Tespit edilen dolu yer</div></div>
      <div class="kpi green"><div class="kpi-lbl">Boş Park (YOLO)</div><div class="kpi-val">{y_empty}</div>
        <div class="kpi-sub">Kullanılabilir</div></div>
      <div class="kpi blue"><div class="kpi-lbl">Plaka (YOLO)</div><div class="kpi-val">{y_plates_n}</div>
        <div class="kpi-sub">Karakter modeli</div></div>
      <div class="kpi yellow"><div class="kpi-lbl">Plaka (RT-DETR)</div><div class="kpi-val">{rt_plates_n}</div>
        <div class="kpi-sub">EasyOCR</div></div>
    </div>"""


def build_speed_html(t_yolo, t_rt):
    max_t = max(t_yolo, t_rt, 0.001)
    yp, rp = int(t_yolo/max_t*100), int(t_rt/max_t*100)
    fps_y = int(1/t_yolo) if t_yolo > 0 else 0
    fps_r = int(1/t_rt)   if t_rt   > 0 else 0
    return f"""
    <style>
      .tb{{background:#161b22;border:1px solid #21262d;border-radius:10px;padding:20px 24px;}}
      .tb-lbl{{font-size:12px;color:#8b949e;margin-bottom:6px;}}
      .tb-bg{{background:#21262d;border-radius:6px;height:28px;overflow:hidden;margin-bottom:14px;}}
      .tb-fill{{height:100%;border-radius:6px;display:flex;align-items:center;padding-left:12px;
                font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:700;color:white;}}
    </style>
    <div class="tb">
      <div class="tb-lbl">🔵 YOLO — {t_yolo:.3f} sn · {fps_y} FPS</div>
      <div class="tb-bg"><div class="tb-fill" style="width:{yp}%;background:linear-gradient(90deg,#6366f1,#818cf8);">{t_yolo:.3f}s</div></div>
      <div class="tb-lbl">🔴 RT-DETR + OCR — {t_rt:.3f} sn · {fps_r} FPS</div>
      <div class="tb-bg"><div class="tb-fill" style="width:{rp}%;background:linear-gradient(90deg,#ef4444,#f87171);">{t_rt:.3f}s</div></div>
    </div>"""


def build_compare_table(t_yolo, t_rt, y_occ, y_empty, rt_occ, y_plates_n, rt_plates_n):
    rows = [
        ("İşlem Süresi",        f"{t_yolo:.3f} sn", f"{t_rt:.3f} sn"),
        ("Tespit Edilen Araç",  str(y_occ),          str(rt_occ)),
        ("Boş Park Yeri",       str(y_empty),         "Mimari sınır — tespit edilemiyor"),
        ("Okunan Plaka",        str(y_plates_n),      str(rt_plates_n)),
        ("Boş Alan Tespiti",    "✅ Evet",            "❌ Hayır"),
        ("Plaka Yöntemi",       "YOLO Karakter",      "EasyOCR TR+EN"),
        ("Eğitim",              "Özel veri seti",     "Sıfır eğitim — genel amaçlı"),
    ]
    trs = "".join(f"""<tr><td style="color:#8b949e;font-weight:600;font-size:13px;">{l}</td>
        <td style="color:#818cf8;font-size:13px;">{a}</td>
        <td style="color:#f87171;font-size:13px;">{b}</td></tr>"""
        for l,a,b in rows)
    return f"""
    <style>table{{width:100%;border-collapse:collapse;font-family:'Sora',sans-serif;}}
      th{{background:#161b22;color:#6e7681;font-size:11px;font-weight:700;letter-spacing:0.08em;
          text-transform:uppercase;padding:10px 14px;border-bottom:1px solid #21262d;text-align:left;}}
      td{{padding:10px 14px;border-bottom:1px solid #0d1117;vertical-align:middle;}}
      tr:hover td{{background:#161b22;}}</style>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:12px;overflow:hidden;">
      <table><thead><tr><th>Kriter</th><th>🔵 YOLO</th><th>🔴 RT-DETR + OCR</th></tr></thead>
      <tbody>{trs}</tbody></table></div>"""


def build_report_html(results_log: list) -> str:
    """
    Fotoğraf analizlerinin birleşik raporunu üretir — profesyonel görünüm.
    """
    if not results_log:
        return ""

    total_imgs   = len(results_log)
    avg_y_occ    = sum(r["y_occ"]   for r in results_log) / total_imgs
    avg_y_empty  = sum(r["y_empty"] for r in results_log) / total_imgs
    avg_t_yolo   = sum(r["t_yolo"]  for r in results_log) / total_imgs
    avg_t_rt     = sum(r["t_rt"]    for r in results_log) / total_imgs
    total_plates_y  = sum(len(r["y_plates"])  for r in results_log)
    total_plates_rt = sum(len(r["rt_plates"]) for r in results_log)
    total_yolo_ms   = avg_t_yolo * 1000
    total_rt_ms     = avg_t_rt   * 1000
    faster_model    = "YOLO" if avg_t_yolo < avg_t_rt else "RT-DETR"
    speed_diff_ms   = abs(avg_t_rt - avg_t_yolo) * 1000

    # Analiz satırları: anlamlı içerik
    rows = ""
    for i, r in enumerate(results_log):
        yp_list = ", ".join(p["text"] for p in r["y_plates"]) or "—"
        rp_list = ", ".join(p["text"] for p in r["rt_plates"]) or "—"
        rows += f"""
        <tr>
          <td style="color:#6e7681;font-family:'JetBrains Mono',monospace;">{i+1:02d}</td>
          <td style="color:#c9d1d9;">{r['timestamp']}</td>
          <td style="color:#f87171;font-family:'JetBrains Mono',monospace;font-weight:700;">{r['y_occ']}</td>
          <td style="color:#4ade80;font-family:'JetBrains Mono',monospace;font-weight:700;">{r['y_empty']}</td>
          <td style="color:#f87171;font-family:'JetBrains Mono',monospace;">{r['rt_occ']}</td>
          <td style="color:#818cf8;font-family:'JetBrains Mono',monospace;">{r['t_yolo']*1000:.0f} ms</td>
          <td style="color:#f87171;font-family:'JetBrains Mono',monospace;">{r['t_rt']*1000:.0f} ms</td>
          <td style="color:#86efac;font-family:'JetBrains Mono',monospace;font-size:11px;">{yp_list}</td>
          <td style="color:#fda4af;font-family:'JetBrains Mono',monospace;font-size:11px;">{rp_list}</td>
        </tr>"""

    return f"""
    <style>
      body{{font-family:'Sora',sans-serif;color:#c9d1d9;}}
      .sum-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:28px;}}
      .sum-card{{background:#161b22;border:1px solid #21262d;border-radius:12px;padding:18px 22px;position:relative;overflow:hidden;}}
      .sum-card::after{{content:'';position:absolute;top:0;left:0;right:0;height:2px;}}
      .sum-card.blue::after{{background:linear-gradient(90deg,#6366f1,#818cf8);}}
      .sum-card.red::after{{background:linear-gradient(90deg,#ef4444,#f87171);}}
      .sum-card.green::after{{background:linear-gradient(90deg,#22c55e,#4ade80);}}
      .sum-card.amber::after{{background:linear-gradient(90deg,#f59e0b,#fcd34d);}}
      .sum-card.purple::after{{background:linear-gradient(90deg,#8b5cf6,#a78bfa);}}
      .sum-card.teal::after{{background:linear-gradient(90deg,#14b8a6,#2dd4bf);}}
      .sum-lbl{{font-size:10px;color:#6e7681;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;font-weight:700;}}
      .sum-val{{font-family:'JetBrains Mono',monospace;font-size:26px;font-weight:700;color:#f0f6fc;line-height:1;}}
      .sum-sub{{font-size:11px;color:#6e7681;margin-top:6px;}}
      table{{width:100%;border-collapse:collapse;font-size:12px;}}
      th{{background:#0d1117;color:#6e7681;font-size:10px;font-weight:700;text-transform:uppercase;
          letter-spacing:0.08em;padding:10px 12px;border-bottom:1px solid #21262d;text-align:left;}}
      td{{padding:10px 12px;border-bottom:1px solid #0d1117;vertical-align:middle;}}
      tr:hover td{{background:#161b22;}}
      .tbl-wrap{{background:#0d1117;border:1px solid #21262d;border-radius:12px;overflow:hidden;}}
      .section-hdr{{font-size:11px;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;
                    color:#8b949e;padding:0 0 10px;margin-bottom:14px;border-bottom:1px solid #21262d;}}
    </style>

    <!-- ÖZET KPI KARTI GRİDİ -->
    <div class="sum-grid">
      <div class="sum-card blue">
        <div class="sum-lbl">Toplam Analiz</div>
        <div class="sum-val">{total_imgs}</div>
        <div class="sum-sub">görüntü işlendi</div>
      </div>
      <div class="sum-card green">
        <div class="sum-lbl">Ort. Boş Park (YOLO)</div>
        <div class="sum-val">{avg_y_empty:.1f}</div>
        <div class="sum-sub">yer ortalama müsait</div>
      </div>
      <div class="sum-card red">
        <div class="sum-lbl">Ort. Dolu Park (YOLO)</div>
        <div class="sum-val">{avg_y_occ:.1f}</div>
        <div class="sum-sub">araç ortalama tespit</div>
      </div>
      <div class="sum-card amber">
        <div class="sum-lbl">Ort. YOLO Hızı</div>
        <div class="sum-val">{total_yolo_ms:.0f}<span style="font-size:14px;"> ms</span></div>
        <div class="sum-sub">çıkarım süresi</div>
      </div>
      <div class="sum-card purple">
        <div class="sum-lbl">Ort. RT-DETR Hızı</div>
        <div class="sum-val">{total_rt_ms:.0f}<span style="font-size:14px;"> ms</span></div>
        <div class="sum-sub">çıkarım süresi</div>
      </div>
      <div class="sum-card teal">
        <div class="sum-lbl">Toplam Plaka Okunan</div>
        <div class="sum-val">Y:{total_plates_y} <span style="font-size:14px;color:#6e7681;">RT:{total_plates_rt}</span></div>
        <div class="sum-sub">{faster_model} {speed_diff_ms:.0f} ms daha hızlı</div>
      </div>
    </div>

    <!-- DETAY TABLO -->
    <div class="section-hdr">Analiz Detayları</div>
    <div class="tbl-wrap">
      <table>
        <thead><tr>
          <th>#</th>
          <th>Saat</th>
          <th>YOLO Dolu</th>
          <th>YOLO Boş</th>
          <th>RT Araç</th>
          <th>YOLO ms</th>
          <th>RT ms</th>
          <th>YOLO Plaka</th>
          <th>RT Plaka</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>"""

# ══════════════════════════════════════════════════════════════════════════
#  VİDEO İŞLEME (Canlı mod)
# ══════════════════════════════════════════════════════════════════════════
def _ffmpeg_encode(src: str, dst: str) -> bool:
    """
    mp4v ile yazılan ham videoyu H.264 (libx264) ile yeniden encode eder.
    Tarayıcılar yalnızca H.264/AAC mp4'ü sorunsuz oynatır.
    ffmpeg yoksa src'yi doğrudan kopyalar (fallback).
    """
    import subprocess, shutil
    cmd = [
        "ffmpeg", "-y", "-i", src,
        "-vcodec", "libx264", "-preset", "fast",
        "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",   # web için critical: moov atom başa alınır
        dst
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        if result.returncode == 0 and os.path.exists(dst):
            return True
        # ffmpeg başarısız olduysa ham dosyayı kullan
        shutil.copy2(src, dst)
        return False
    except Exception:
        shutil.copy2(src, dst)
        return False


def process_video(video_path: str, conf_spot: float, conf_plate: float,
                  frame_skip: int) -> tuple[str, str]:
    cap    = cv2.VideoCapture(video_path)
    fps    = max(1, int(cap.get(cv2.CAP_PROP_FPS)))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    os.makedirs("output/video", exist_ok=True)
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp_a = f"output/video/yolo_{ts}_tmp.mp4"
    tmp_b = f"output/video/rtdetr_{ts}_tmp.mp4"
    out_a = f"output/video/yolo_{ts}.mp4"
    out_b = f"output/video/rtdetr_{ts}.mp4"

    # Ham yazım — mp4v (hızlı, platform-native)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wrt_a  = cv2.VideoWriter(tmp_a, fourcc, fps, (width, height))
    wrt_b  = cv2.VideoWriter(tmp_b, fourcc, fps, (width, height))

    st.markdown('<div class="section-title"><span class="dot"></span>İşlem Durumu</div>', unsafe_allow_html=True)
    prog = st.progress(0.0)
    stat = st.empty()
    col1, col2 = st.columns(2)
    col1.markdown('<div class="model-header"><span class="model-name">🔵 YOLO</span></div>', unsafe_allow_html=True)
    col2.markdown('<div class="model-header"><span class="model-name">🔴 RT-DETR + EasyOCR</span></div>', unsafe_allow_html=True)
    prev_a = col1.empty()
    prev_b = col2.empty()

    py_spots, py_plates, py_ms = [], [], 0.0
    pr_spots, pr_plates, pr_ms = [], [], 0.0
    idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if idx % frame_skip == 0:
            t0 = time.time()
            try: py_spots, py_plates = _run_yolo(frame, conf_spot, conf_plate)
            except: pass
            py_ms = (time.time()-t0)*1000

            t0 = time.time()
            try: pr_spots, pr_plates = _run_rtdetr(frame, conf_spot)
            except: pass
            pr_ms = (time.time()-t0)*1000

        img_a = draw_video_frame(frame, py_spots, py_plates, "YOLO", py_ms)
        img_b = draw_video_frame(frame, pr_spots, pr_plates, "RT-DETR + EasyOCR", pr_ms)
        wrt_a.write(img_a)
        wrt_b.write(img_b)

        if idx % 8 == 0:
            prev_a.image(cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB), use_container_width=True)
            prev_b.image(cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB), use_container_width=True)
            prog.progress(min(idx/total, 1.0))
            stat.markdown(f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:12px;color:#8b949e;">'
                          f'Kare {idx}/{total} · YOLO: {py_ms:.0f}ms · RT-DETR: {pr_ms:.0f}ms</span>',
                          unsafe_allow_html=True)
        idx += 1

    cap.release(); wrt_a.release(); wrt_b.release()

    # ── Önizleme alanlarını temizle ────────────────────────────────────────
    prev_a.empty()
    prev_b.empty()

    # ── H.264 encode ───────────────────────────────────────────────────────
    prog.progress(1.0)
    stat.markdown('<span style="color:#fcd34d;font-family:\'JetBrains Mono\',monospace;font-size:12px;">'
                  '⏳ Video web formatına dönüştürülüyor (H.264)...</span>', unsafe_allow_html=True)

    _ffmpeg_encode(tmp_a, out_a)
    _ffmpeg_encode(tmp_b, out_b)

    # Geçici ham dosyaları sil
    for p in (tmp_a, tmp_b):
        try: os.unlink(p)
        except: pass

    stat.markdown(f'<span style="color:#4ade80;font-family:\'JetBrains Mono\',monospace;font-size:12px;">'
                  f'✅ Tamamlandı — {idx} kare işlendi, videolar hazır.</span>', unsafe_allow_html=True)
    return out_a, out_b

# ══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:10px 0 20px;">
      <div style="font-size:20px;font-weight:700;color:#f0f6fc;letter-spacing:-0.02em;">🅿️ Otopark AI</div>
      <div style="font-size:11px;color:#6e7681;margin-top:2px;">Fotoğraf · Video · Rapor</div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title"><span class="dot"></span>Threshold Ayarları</div>', unsafe_allow_html=True)

    conf_spot = st.slider("Spot Tespit Eşiği", 0.10, 0.95, 0.40, 0.05)
    st.markdown("""<div class="thresh-info"><b>Araç / Park Yeri Güven Eşiği</b><br>Her iki modele de uygulanır.<br>
      <span class="applies">✦ YOLO</span>
      <span class="applies" style="background:rgba(239,68,68,0.1);color:#f87171;border-color:rgba(239,68,68,0.3);">✦ RT-DETR</span>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
    conf_plate = st.slider("Plaka Tespit Eşiği", 0.10, 0.95, 0.50, 0.05)
    st.markdown("""<div class="thresh-info"><b>Plaka Tespit Güven Eşiği</b><br>Sadece YOLO'ya uygulanır.
      <br><span class="applies">✦ Sadece YOLO</span></div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title"><span class="dot"></span>Video Ayarları</div>', unsafe_allow_html=True)
    frame_skip = st.slider("Kare Atlama", 1, 6, 2,
                            help="1=Her kare (yavaş). 4-6=Hızlı ama seyrek.")
    st.markdown("""<div class="thresh-info"><b>Kare Atlama</b><br>
      Arttırmak işlemi hızlandırır, atlanan kareler önceki sonuçla doldurulur.</div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title"><span class="dot"></span>Model Bilgisi</div>', unsafe_allow_html=True)
    st.markdown("""<div style="font-size:12px;color:#8b949e;line-height:1.9;">
      🔵 <b style="color:#818cf8;">A — YOLO</b><br>
      <span style="padding-left:12px;color:#6e7681;">parking_spots_yeni.pt<br>plate_detection.pt<br>plate_reading.pt</span><br>
      🔴 <b style="color:#f87171;">B — RT-DETR + EasyOCR</b><br>
      <span style="padding-left:12px;color:#6e7681;">rtdetr-l.pt (genel)<br>EasyOCR TR+EN</span>
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
#  ANA BAŞLIK
# ══════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-title">Otopark Analiz Sistemi</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">YOLO vs RT-DETR — Park Yeri Tespit ve Plaka Okuma Karşılaştırması</div>', unsafe_allow_html=True)

# Session state — rapor logu
if "results_log" not in st.session_state:
    st.session_state.results_log = []

# ══════════════════════════════════════════════════════════════════════════
#  SEKMELER
# ══════════════════════════════════════════════════════════════════════════
tab_photo, tab_video, tab_report = st.tabs(["📷 Fotoğraf Analizi", "🎥 Video Analizi", "📊 Rapor"])

# ─────────────────────────────────────────────────────────────────────────
#  📷 FOTOĞRAF SEKMESİ
# ─────────────────────────────────────────────────────────────────────────
with tab_photo:
    uploaded_file = st.file_uploader("Görüntü Yükle", type=["jpg","jpeg","png"], key="photo_up")

    if uploaded_file is None:
        st.markdown("""
        <div style="text-align:center;padding:80px 20px;background:#161b22;border-radius:16px;
             border:1px dashed #30363d;color:#6e7681;">
          <div style="font-size:48px;margin-bottom:16px;">🅿️</div>
          <div style="font-size:18px;font-weight:600;color:#8b949e;margin-bottom:8px;">Görüntü Yükleyin</div>
          <div style="font-size:13px;">Otopark fotoğrafı yükleyin — iki model karşılaştırılsın.</div>
        </div>""", unsafe_allow_html=True)
    else:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        if frame is None:
            st.error("Görüntü okunamadı!"); st.stop()

        h_fr, w_fr = frame.shape[:2]

        # Pipeline A
        y_spots, y_plates = [], []
        t0 = time.time()
        try: y_spots, y_plates = _run_yolo(frame, conf_spot, conf_plate)
        except Exception as e: st.warning(f"YOLO hatası: {e}")
        t_yolo = time.time() - t0

        # Pipeline B
        rt_spots, rt_plates = [], []
        t0 = time.time()
        try: rt_spots, rt_plates = _run_rtdetr(frame, conf_spot)
        except Exception as e: st.warning(f"RT-DETR hatası: {e}")
        t_rt = time.time() - t0

        y_occ   = sum(1 for s in y_spots if s["class"] == "occupied")
        y_empty = sum(1 for s in y_spots if s["class"] == "empty")
        y_total = len(y_spots)
        rt_occ  = len(rt_spots)

        img_yolo = draw_results(frame, y_spots, y_plates)
        img_rt   = draw_results(frame, rt_spots, rt_plates)

        # Rapora kaydet
        st.session_state.results_log.append({
            "filename": uploaded_file.name,
            "y_occ": y_occ, "y_empty": y_empty, "y_total": y_total,
            "rt_occ": rt_occ,
            "y_plates": y_plates, "rt_plates": rt_plates,
            "t_yolo": t_yolo, "t_rt": t_rt,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

        # ── Görsel
        st.markdown('<div class="section-title"><span class="dot"></span>Görsel Analiz</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="model-header"><span class="model-name">🔵 YOLO</span></div>', unsafe_allow_html=True)
            st.image(img_yolo, use_container_width=True)
        with c2:
            st.markdown('<div class="model-header"><span class="model-name">🔴 RT-DETR + EasyOCR</span></div>', unsafe_allow_html=True)

            # RT-DETR boş yer uyarısı
            st.markdown("""<div style="background:#1a1010;border:1px solid #3d2020;border-left:3px solid #f87171;
                border-radius:6px;padding:8px 12px;margin-bottom:8px;font-size:11px;color:#f87171;">
                ⚠️ RT-DETR sadece araçları tespit eder. Boş park yeri tespiti için park yeri veri setiyle eğitim gerekir.
            </div>""", unsafe_allow_html=True)
            st.image(img_rt, use_container_width=True)

        # ── KPI
        st.markdown('<div class="section-title"><span class="dot"></span>Anlık Özet</div>', unsafe_allow_html=True)
        render_html(build_kpi_html(y_occ, y_empty, y_total, rt_occ, len(y_plates), len(rt_plates)), height=140)

        # ── Plakalar
        st.markdown('<div class="section-title"><span class="dot"></span>Okunan Plakalar</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**🔵 YOLO**")
            h_y, hy_px = build_plates_html(y_plates)
            render_html(h_y, height=max(hy_px, 56))
        with p2:
            st.markdown("**🔴 RT-DETR + EasyOCR**")
            h_r, hr_px = build_plates_html(rt_plates)
            render_html(h_r, height=max(hr_px, 56))

        # ── Hız
        st.markdown('<div class="section-title"><span class="dot"></span>Hız Karşılaştırması</div>', unsafe_allow_html=True)
        render_html(build_speed_html(t_yolo, t_rt), height=150)

        # ── Tablo
        st.markdown('<div class="section-title"><span class="dot"></span>Model Karşılaştırma Tablosu</div>', unsafe_allow_html=True)
        render_html(build_compare_table(t_yolo, t_rt, y_occ, y_empty, rt_occ, len(y_plates), len(rt_plates)), height=320)

# ─────────────────────────────────────────────────────────────────────────
#  🎥 VİDEO SEKMESİ
# ─────────────────────────────────────────────────────────────────────────
with tab_video:
    render_html("""
    <div style="background:#161b22;border:1px solid #21262d;border-left:3px solid #6366f1;
                border-radius:8px;padding:14px 18px;font-size:13px;color:#8b949e;line-height:1.8;">
      <b style="color:#c9d1d9;">İki mod mevcut:</b><br>
      <b style="color:#818cf8;">🎬 Demo Modu</b> — comparemodels.py ile önceden işlenmiş iki videoyu yükle, akıcı izle<br>
      <b style="color:#f87171;">⚙️ Canlı İşleme</b> — Ham video yükle, modeller anlık işlesin (kısa videolar için)
    </div>""", height=100)

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

    video_mode = st.radio("Mod", ["🎬 Demo Modu", "⚙️ Canlı İşleme"], label_visibility="collapsed")
    st.markdown("---")

   # ── DEMO MODU ─────────────────────────────────────────────────────────
    if video_mode == "🎬 Demo Modu":

        vid_dir = "output/video"
        os.makedirs(vid_dir, exist_ok=True)

        # Tüm yolo_*.mp4 dosyalarını bul — tmp ve raw hariç
        yolo_files = sorted([
            f for f in os.listdir(vid_dir)
            if f.startswith("yolo_") and f.endswith(".mp4")
            and "_tmp" not in f and "_raw" not in f
        ], key=lambda x: os.path.getmtime(os.path.join(vid_dir, x)), reverse=True)

        if not yolo_files:
            st.markdown("""
            <div style="text-align:center;padding:60px 20px;background:#161b22;border-radius:16px;
                 border:1px dashed #30363d;color:#6e7681;">
              <div style="font-size:36px;margin-bottom:12px;">🎬</div>
              <div style="font-size:16px;font-weight:600;color:#8b949e;margin-bottom:6px;">Henüz İşlenmiş Video Yok</div>
              <div style="font-size:12px;">Canlı İşleme modunda bir video işleyin — burada otomatik görünür.</div>
            </div>""", unsafe_allow_html=True)
        else:
            # Her yolo_X.mp4 için eşleşen rtdetr_X.mp4 veya rtdetr_output.mp4 bul
            pairs = []
            for yf in yolo_files:
                suffix = yf[len("yolo_"):]           # "output.mp4" veya "20250424_221300.mp4"
                ypath  = os.path.join(vid_dir, yf)

                # Olası rtdetr eşleri: önce aynı suffix, sonra alternatifler
                candidates = [
                    os.path.join(vid_dir, f"rtdetr_{suffix}"),
                    os.path.join(vid_dir, f"rtdetr_output{suffix.replace('output','').replace(yf[len('yolo_'):].split('.')[0],'')}"),
                ]
                rpath = next((c for c in candidates if os.path.exists(c)), None)

                # Etiket oluştur
                name = suffix.replace(".mp4", "")
                try:
                    dt    = datetime.strptime(name, "%Y%m%d_%H%M%S")
                    label = dt.strftime("%d %b %Y  %H:%M:%S")
                except Exception:
                    mtime = os.path.getmtime(ypath)
                    label = datetime.fromtimestamp(mtime).strftime("%d %b %Y  %H:%M:%S") + f"  ({name})"

                pairs.append((label, ypath, rpath))

            labels = [p[0] for p in pairs]
            sel_label = st.selectbox("📂 Video Seç", labels, index=0,
                                     help="En yeni video üstte listelenir.")
            sel = next(p for p in pairs if p[0] == sel_label)
            _, vid_a_path, vid_b_path = sel

            st.markdown('<div class="section-title"><span class="dot"></span>Karşılaştırmalı Oynatma</div>', unsafe_allow_html=True)
            play1, play2 = st.columns(2)

            with play1:
                st.markdown('<div class="model-header"><span class="model-name">🔵 YOLO Çıktı Videosu</span></div>', unsafe_allow_html=True)
                if os.path.exists(vid_a_path):
                    with open(vid_a_path, "rb") as f:
                        st.video(f.read(), format="video/mp4")
                else:
                    st.error("⚠️ Video bulunamadı: " + vid_a_path)

            with play2:
                st.markdown('<div class="model-header"><span class="model-name">🔴 RT-DETR Çıktı Videosu</span></div>', unsafe_allow_html=True)
                if vid_b_path and os.path.exists(vid_b_path):
                    with open(vid_b_path, "rb") as f:
                        st.video(f.read(), format="video/mp4")
                else:
                    st.warning("⚠️ Bu video için eşleşen RT-DETR çıktısı bulunamadı.")

            # Bilgi satırı + silme
            st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
            info_col, del_col = st.columns([5, 1])
            with info_col:
                size_a = os.path.getsize(vid_a_path) / 1024 / 1024 if os.path.exists(vid_a_path) else 0
                size_b = os.path.getsize(vid_b_path) / 1024 / 1024 if vid_b_path and os.path.exists(vid_b_path) else 0
                st.markdown(
                    f'<span style="font-size:11px;color:#6e7681;">💾 YOLO: {size_a:.1f} MB'
                    f'{"  ·  RT-DETR: " + f"{size_b:.1f} MB" if size_b else ""}  ·  {len(pairs)} video mevcut</span>',
                    unsafe_allow_html=True)
            with del_col:
                if st.button("🗑️ Sil", help="Seçili video çiftini sil"):
                    for p in filter(None, [vid_a_path, vid_b_path]):
                        try: os.unlink(p)
                        except: pass
                    st.rerun()

    # ── CANLI İŞLEME ──────────────────────────────────────────────────────
    else:
        render_html("""
        <div style="background:#1a1010;border:1px solid #3d1f1f;border-left:3px solid #f87171;
                    border-radius:8px;padding:12px 16px;font-size:12px;color:#f87171;line-height:1.6;">
          ⚠️ <b>RT-DETR + EasyOCR her karede ağır çalışır.</b>
          Uzun videolarda Demo Modunu kullanın. Kısa klipler (≤60 sn) için uygundur.
        </div>""", height=70)

        up_vid = st.file_uploader("Ham Video Yükle", type=["mp4","avi","mov","mkv"], key="live_vid")

        if up_vid is None:
            st.markdown("""
            <div style="text-align:center;padding:70px 20px;background:#161b22;border-radius:16px;
                 border:1px dashed #30363d;color:#6e7681;">
              <div style="font-size:40px;margin-bottom:12px;">⚙️</div>
              <div style="font-size:16px;font-weight:600;color:#8b949e;margin-bottom:6px;">Ham Video Yükleyin</div>
              <div style="font-size:12px;">Modeller her kareyi işleyecek. Kısa video önerilir.</div>
            </div>""", unsafe_allow_html=True)
        else:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(up_vid.read()); tfile.flush(); tfile.close()

            cap_i = cv2.VideoCapture(tfile.name)
            v_fps = int(cap_i.get(cv2.CAP_PROP_FPS))
            v_fr  = int(cap_i.get(cv2.CAP_PROP_FRAME_COUNT))
            v_w   = int(cap_i.get(cv2.CAP_PROP_FRAME_WIDTH))
            v_h   = int(cap_i.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_i.release()
            v_dur = v_fr / max(v_fps, 1)

            render_html(f"""
            <div style="display:flex;gap:16px;">
              <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:12px 18px;flex:1;">
                <div style="font-size:10px;color:#6e7681;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">Çözünürlük</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:16px;color:#f0f6fc;">{v_w}×{v_h}</div></div>
              <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:12px 18px;flex:1;">
                <div style="font-size:10px;color:#6e7681;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">FPS</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:16px;color:#f0f6fc;">{v_fps}</div></div>
              <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:12px 18px;flex:1;">
                <div style="font-size:10px;color:#6e7681;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">Kare</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:16px;color:#f0f6fc;">{v_fr}</div></div>
              <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;padding:12px 18px;flex:1;">
                <div style="font-size:10px;color:#6e7681;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">Süre</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:16px;color:#f0f6fc;">{v_dur:.1f} sn</div></div>
            </div>""", height=90)

            st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

            if st.button("▶️ Videoyu İşle", type="primary"):
                pa, pb = process_video(tfile.name, conf_spot, conf_plate, frame_skip)

                st.markdown('<div class="section-title"><span class="dot"></span>İşlenmiş Videolar</div>', unsafe_allow_html=True)
                vc1, vc2 = st.columns(2)
                with vc1:
                    st.markdown('<div class="model-header"><span class="model-name">🔵 YOLO</span></div>', unsafe_allow_html=True)
                    with open(pa,"rb") as f:
                        vid_bytes = f.read()
                    st.video(vid_bytes)
                    st.download_button("⬇️ YOLO Videoyu İndir", vid_bytes, "yolo_output.mp4", "video/mp4")
                with vc2:
                    st.markdown('<div class="model-header"><span class="model-name">🔴 RT-DETR + EasyOCR</span></div>', unsafe_allow_html=True)
                    with open(pb,"rb") as f:
                        vid_bytes2 = f.read()
                    st.video(vid_bytes2)
                    st.download_button("⬇️ RT-DETR Videoyu İndir", vid_bytes2, "rtdetr_output.mp4", "video/mp4")

            try: os.unlink(tfile.name)
            except: pass

# ─────────────────────────────────────────────────────────────────────────
#  📊 RAPOR SEKMESİ
# ─────────────────────────────────────────────────────────────────────────
with tab_report:
    log = st.session_state.results_log

    if not log:
        st.markdown("""
        <div style="text-align:center;padding:80px 20px;background:#161b22;border-radius:16px;
             border:1px dashed #30363d;color:#6e7681;">
          <div style="font-size:48px;margin-bottom:16px;">📊</div>
          <div style="font-size:18px;font-weight:600;color:#8b949e;margin-bottom:8px;">Henüz Analiz Yok</div>
          <div style="font-size:13px;">Fotoğraf sekmesinden görüntü yükleyin — sonuçlar burada birikir.</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="section-title"><span class="dot"></span>Oturum Özeti</div>', unsafe_allow_html=True)
        render_html(build_report_html(log), height=max(250 + len(log)*42, 350))

        # Raporu sıfırla butonu
        st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
        col_clr, _ = st.columns([1, 4])
        with col_clr:
            if st.button("🗑️ Raporu Temizle"):
                st.session_state.results_log = []
                st.rerun()

        # Son analiz detayı
        if log:
            st.markdown('<div class="section-title"><span class="dot"></span>Son Analiz Detayı</div>', unsafe_allow_html=True)
            last = log[-1]
            render_html(f"""
            <div style="background:#161b22;border:1px solid #21262d;border-radius:10px;padding:20px 24px;">
              <div style="font-size:12px;color:#6e7681;margin-bottom:12px;">
                🕒 Son Analiz &nbsp;·&nbsp; {last['timestamp']}
              </div>
              <div style="display:flex;gap:24px;flex-wrap:wrap;">
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">YOLO Dolu</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#f87171;">{last['y_occ']}</div></div>
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">YOLO Boş</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#4ade80;">{last['y_empty']}</div></div>
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">RT-DETR Araç</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#f87171;">{last['rt_occ']}</div></div>
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">YOLO Plaka</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#818cf8;">{len(last['y_plates'])}</div></div>
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">RT Plaka</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#f87171;">{len(last['rt_plates'])}</div></div>
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">YOLO Hız</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#fcd34d;">{last['t_yolo']*1000:.0f} ms</div></div>
                <div><div style="font-size:10px;color:#8b949e;text-transform:uppercase;margin-bottom:4px;">RT Hız</div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:22px;color:#fcd34d;">{last['t_rt']*1000:.0f} ms</div></div>
              </div>
            </div>""", height=160)

# ══════════════════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="height:40px;"></div>
<div style="text-align:center;font-size:12px;color:#6e7681;border-top:1px solid #21262d;padding-top:16px;">
  Otopark AI &nbsp;·&nbsp; YOLO vs RT-DETR &nbsp;·&nbsp; Fotoğraf · Video · Rapor
</div>""", unsafe_allow_html=True)
