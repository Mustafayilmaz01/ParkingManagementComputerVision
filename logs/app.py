"""
Otopark AI Analiz Sistemi v6.0 — Video Desteği Eklendi
"""

import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import time
import tempfile
import os
import pandas as pd
from ultralytics import YOLO, RTDETR
import easyocr
import warnings

warnings.filterwarnings("ignore")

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
.section-title .dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: #6366f1; display: inline-block;
}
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
.badge-cnn  { background: rgba(99,102,241,0.15); color: #818cf8; border: 1px solid rgba(99,102,241,0.3); }
.badge-trans{ background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
.thresh-info {
    background: #161b22; border: 1px solid #21262d; border-left: 3px solid #6366f1;
    border-radius: 6px; padding: 10px 14px; margin-top: 8px;
    font-size: 12px; color: #8b949e; line-height: 1.6;
}
.thresh-info b { color: #c9d1d9; }
.thresh-info .applies {
    display: inline-block; margin-top: 6px;
    background: rgba(99,102,241,0.1); color: #818cf8;
    border-radius: 4px; padding: 1px 6px;
    font-size: 10px; font-weight: 700; letter-spacing: 0.05em;
}
.hero-title {
    font-size: 28px; font-weight: 700; color: #f0f6fc;
    letter-spacing: -0.02em; margin-bottom: 4px;
}
.hero-sub { font-size: 14px; color: #6e7681; margin-bottom: 28px; }
/* Tab stilleri */
button[data-baseweb="tab"] {
    font-family: 'Sora', sans-serif !important;
    font-size: 13px !important;
    color: #8b949e !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #f0f6fc !important;
    border-bottom-color: #6366f1 !important;
}
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
#  HTML RENDER
# ══════════════════════════════════════════════════════════════════════════
def render_html(html_content: str, height: int = 200):
    full = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
    <style>* {{margin:0;padding:0;box-sizing:border-box;}} body {{background:transparent;font-family:'Sora',sans-serif;color:#c9d1d9;}}</style>
    </head><body>{html_content}</body></html>"""
    components.html(full, height=height, scrolling=False)

# ══════════════════════════════════════════════════════════════════════════
#  MODELLERİ ÖNBELLEĞE ALMA
# ══════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    with st.spinner("🧠 Modeller yükleniyor..."):
        try:
            spot_model = YOLO("models/parking_spots_yeni.pt")
            plate_det  = YOLO("models/plate_detection.pt")
            plate_read = YOLO("models/plate_reading.pt")
        except Exception as e:
            st.error(f"Özel modeller yüklenirken hata: {e}")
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
#  YARDIMCI FONKSİYONLAR
# ══════════════════════════════════════════════════════════════════════════
def draw_results(frame, spots, plates):
    """Fotoğraf modu için çizim (orijinal)"""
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


def draw_video_frame(frame: np.ndarray, spots: list, plates: list,
                     title: str, infer_ms: float) -> np.ndarray:
    """
    Video modu için gelişmiş çizim:
    • Kırmızı kutu + DOLU etiketi  → dolu park yeri / araç
    • Yeşil kutu  + BOS  etiketi  → boş park yeri
    • Sarı metin aracın üstünde   → plaka numarası
    • Sol üst panel               → model adı, ms/FPS, araç sayısı, boş yer sayısı
    """
    out = frame.copy()
    h, w = out.shape[:2]
    thick = max(2, int(w / 500))

    occ_count   = 0
    empty_count = 0

    # ── Park yerleri ──────────────────────────────────────────────────────
    for s in spots:
        x1, y1, x2, y2 = s["bbox"]
        is_occ = s["class"] == "occupied"
        color  = (0, 45, 220) if is_occ else (0, 210, 70)
        if is_occ:
            occ_count += 1
            lbl = "DOLU"
        else:
            empty_count += 1
            lbl = "BOS"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

        # Durum etiketi
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(out, (x1, y1), (x1 + lw + 8, y1 + lh + 6), color, -1)
        cv2.putText(out, lbl, (x1 + 4, y1 + lh + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Plaka overlay'leri ────────────────────────────────────────────────
    for p in plates:
        x1, y1, x2, y2 = p["bbox"]
        text = p["text"]

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        pad = 5
        bg_x1 = x1
        bg_y1 = max(0, y1 - th - 2 * pad - 2)
        bg_x2 = x1 + tw + 2 * pad
        bg_y2 = y1

        # Yarı saydam siyah zemin
        roi = out[bg_y1:bg_y2, bg_x1:bg_x2]
        if roi.size > 0:
            black = np.zeros_like(roi)
            out[bg_y1:bg_y2, bg_x1:bg_x2] = cv2.addWeighted(black, 0.6, roi, 0.4, 0)

        # "PLAKA" yazısı sarı renkte
        cv2.putText(out, text,
                    (bg_x1 + pad, bg_y2 - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (0, 220, 255), 2, cv2.LINE_AA)

        # Plaka kutu çerçevesi
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), thick)

    # ── Sol üst bilgi paneli ──────────────────────────────────────────────
    fps_val   = int(1000 / infer_ms) if infer_ms > 0 else 0
    panel_w   = 460
    panel_h   = 128
    roi_panel = out[8: 8 + panel_h, 8: 8 + panel_w]
    if roi_panel.size > 0:
        dark = np.full_like(roi_panel, (15, 15, 25))
        out[8: 8 + panel_h, 8: 8 + panel_w] = cv2.addWeighted(dark, 0.78, roi_panel, 0.22, 0)
    cv2.rectangle(out, (8, 8), (8 + panel_w, 8 + panel_h), (70, 70, 100), 1)

    cv2.putText(out, title,
                (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"{infer_ms:.1f} ms  |  {fps_val} FPS",
                (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"Arac Sayisi : {occ_count}",
                (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 80), 1, cv2.LINE_AA)
    cv2.putText(out, f"Bos Yer     : {empty_count}",
                (18, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 220, 80), 1, cv2.LINE_AA)

    return out   # BGR olarak döner (VideoWriter için)


def build_plates_html(plates_list):
    if not plates_list:
        return (
            '<p style="color:#6e7681;font-style:italic;font-size:13px;padding:8px 0;">'
            '📭 Bu modelde plaka okunamadı.</p>'
        ), 50

    cards = ""
    for i, p in enumerate(plates_list):
        text = p.get("text", "")
        cards += f"""
        <div style="display:flex;align-items:center;gap:12px;
                    background:#0d1117;border:1px solid #21262d;
                    border-radius:8px;padding:10px 14px;margin-bottom:8px;">
            <span style="font-family:'JetBrains Mono',monospace;
                         font-size:11px;color:#6e7681;min-width:24px;">#{i+1}</span>
            <div style="display:inline-flex;align-items:stretch;
                        border:2.5px solid #1a1a1a;border-radius:5px;
                        background:#ffffff;height:40px;
                        box-shadow:0 2px 10px rgba(0,0,0,0.6);">
                <div style="background:#003399;color:white;width:24px;
                            display:flex;flex-direction:column;
                            justify-content:flex-end;align-items:center;
                            padding-bottom:2px;font-size:8px;font-weight:900;
                            border-right:1.5px solid #1a1a1a;
                            border-radius:3px 0 0 3px;">TR</div>
                <div style="color:#1a1a1a;padding:0 14px;font-size:19px;
                            letter-spacing:2px;font-weight:900;line-height:36px;
                            font-family:'Arial Black',sans-serif;">{text}</div>
            </div>
        </div>
        """
    height = len(plates_list) * 68 + 16
    return cards, height


def build_kpi_html(y_occ, y_empty, y_total, rt_occ, y_plates_n, rt_plates_n):
    pct_y = int(y_occ / y_total * 100) if y_total > 0 else 0
    return f"""
    <style>
      .kpi-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;}}
      .kpi{{background:#161b22;border:1px solid #21262d;border-radius:12px;
            padding:18px 20px;position:relative;overflow:hidden;}}
      .kpi::before{{content:'';position:absolute;top:0;left:0;right:0;
                    height:2px;border-radius:2px;}}
      .kpi.red::before{{background:linear-gradient(90deg,#ef4444,#f87171);}}
      .kpi.green::before{{background:linear-gradient(90deg,#22c55e,#4ade80);}}
      .kpi.blue::before{{background:linear-gradient(90deg,#6366f1,#818cf8);}}
      .kpi.yellow::before{{background:linear-gradient(90deg,#f59e0b,#fcd34d);}}
      .kpi-lbl{{font-size:10px;font-weight:700;letter-spacing:0.08em;
                text-transform:uppercase;color:#8b949e;margin-bottom:6px;}}
      .kpi-val{{font-family:'JetBrains Mono',monospace;font-size:30px;
                font-weight:700;color:#f0f6fc;line-height:1;}}
      .kpi-sub{{font-size:11px;color:#6e7681;margin-top:4px;}}
      .bar-bg{{background:#21262d;border-radius:8px;height:6px;margin-top:10px;overflow:hidden;}}
      .bar-fill{{height:100%;border-radius:8px;
                 background:linear-gradient(90deg,#ef4444,#f87171);}}
    </style>
    <div class="kpi-grid">
      <div class="kpi red">
        <div class="kpi-lbl">Dolu Park (YOLO)</div>
        <div class="kpi-val">{y_occ}</div>
        <div class="kpi-sub">Özel model tespiti</div>
        <div class="bar-bg"><div class="bar-fill" style="width:{pct_y}%;"></div></div>
      </div>
      <div class="kpi green">
        <div class="kpi-lbl">Boş Park (YOLO)</div>
        <div class="kpi-val">{y_empty}</div>
        <div class="kpi-sub">Kullanılabilir</div>
      </div>
      <div class="kpi blue">
        <div class="kpi-lbl">Plaka (YOLO)</div>
        <div class="kpi-val">{y_plates_n}</div>
        <div class="kpi-sub">Karakter modeli ile</div>
      </div>
      <div class="kpi yellow">
        <div class="kpi-lbl">Plaka (RT-DETR)</div>
        <div class="kpi-val">{rt_plates_n}</div>
        <div class="kpi-sub">EasyOCR ile</div>
      </div>
    </div>
    """


def build_speed_html(t_yolo, t_rt):
    max_t = max(t_yolo, t_rt, 0.001)
    yp = int(t_yolo / max_t * 100)
    rp = int(t_rt   / max_t * 100)
    fps_y = int(1/t_yolo) if t_yolo > 0 else 0
    fps_r = int(1/t_rt)   if t_rt   > 0 else 0
    winner = "🔵 YOLO daha hızlı" if t_yolo < t_rt else "🔴 RT-DETR daha hızlı"
    diff = abs(t_rt - t_yolo)
    return f"""
    <style>
      .tb{{background:#161b22;border:1px solid #21262d;border-radius:10px;padding:20px 24px;}}
      .tb-lbl{{font-size:12px;color:#8b949e;margin-bottom:6px;font-family:'Sora',sans-serif;}}
      .tb-bg{{background:#21262d;border-radius:6px;height:28px;overflow:hidden;margin-bottom:14px;}}
      .tb-fill{{height:100%;border-radius:6px;display:flex;align-items:center;
                padding-left:12px;font-family:'JetBrains Mono',monospace;
                font-size:12px;font-weight:700;color:white;}}
      .winner{{margin-top:8px;font-size:12px;color:#4ade80;font-family:'JetBrains Mono',monospace;}}
    </style>
    <div class="tb">
      <div class="tb-lbl">🔵 Özel YOLO — {t_yolo:.3f} sn &nbsp;·&nbsp; {fps_y} FPS</div>
      <div class="tb-bg">
        <div class="tb-fill" style="width:{yp}%;background:linear-gradient(90deg,#6366f1,#818cf8);">
          {t_yolo:.3f}s
        </div>
      </div>
      <div class="tb-lbl">🔴 RT-DETR + OCR — {t_rt:.3f} sn &nbsp;·&nbsp; {fps_r} FPS</div>
      <div class="tb-bg">
        <div class="tb-fill" style="width:{rp}%;background:linear-gradient(90deg,#ef4444,#f87171);">
          {t_rt:.3f}s
        </div>
      </div>
      <div class="winner">⚡ {winner} &nbsp;({diff:.3f} sn fark)</div>
    </div>
    """


def build_compare_table(t_yolo, t_rt, y_occ, y_empty, rt_occ, y_plates_n, rt_plates_n):
    def win():
        return '<span style="background:rgba(34,197,94,0.1);color:#4ade80;border:1px solid rgba(34,197,94,0.3);border-radius:20px;font-size:10px;font-weight:700;padding:2px 8px;white-space:nowrap;">✦ KAZANAN</span>'

    rows = [
        ("İşlem Süresi",       f"{t_yolo:.3f} sn", f"{t_rt:.3f} sn",
         win() if t_yolo < t_rt else "", win() if t_rt <= t_yolo else ""),
        ("Tespit Edilen Araç",  str(y_occ),          str(rt_occ),      "", ""),
        ("Boş Park Yeri",       str(y_empty),         "❌ Desteklenmez", win(), ""),
        ("Okunan Plaka",        str(y_plates_n),      str(rt_plates_n),
         win() if y_plates_n >= rt_plates_n else "", win() if rt_plates_n > y_plates_n else ""),
        ("Boş Alan Tespiti",    "✅ Evet",            "❌ Hayır",        win(), ""),
        ("Plaka Yöntemi",       "YOLO Karakter",      "EasyOCR TR+EN",  "", ""),
        ("Eğitim Gereksiniimi", "Özel veri seti",     "Sıfır eğitim",   win(), ""),
    ]
    trs = ""
    for lbl, a, b, wa, wb in rows:
        trs += f"""
        <tr>
          <td style="color:#8b949e;font-weight:600;font-size:13px;">{lbl}</td>
          <td style="color:#818cf8;font-size:13px;">{a} {wa}</td>
          <td style="color:#f87171;font-size:13px;">{b} {wb}</td>
        </tr>"""
    return f"""
    <style>
      table{{width:100%;border-collapse:collapse;font-family:'Sora',sans-serif;}}
      th{{background:#161b22;color:#6e7681;font-size:11px;font-weight:700;
          letter-spacing:0.08em;text-transform:uppercase;
          padding:10px 14px;border-bottom:1px solid #21262d;text-align:left;}}
      td{{padding:10px 14px;border-bottom:1px solid #0d1117;vertical-align:middle;}}
      tr:hover td{{background:#161b22;}}
    </style>
    <div style="background:#0d1117;border:1px solid #21262d;border-radius:12px;overflow:hidden;">
      <table>
        <thead>
          <tr>
            <th>Kriter</th>
            <th>🔵 Özel YOLO (CNN)</th>
            <th>🔴 RT-DETR + OCR</th>
          </tr>
        </thead>
        <tbody>{trs}</tbody>
      </table>
    </div>
    """

# ══════════════════════════════════════════════════════════════════════════
#  VIDEO İŞLEME FONKSİYONU
# ══════════════════════════════════════════════════════════════════════════
def process_video(video_path: str, conf_spot: float, conf_plate: float,
                  frame_skip: int) -> tuple[str, str]:
    """
    Video'yu kare kare işler.
    - Her frame'de YOLO ve RT-DETR pipeline'larını çalıştırır.
    - Plaka metnini aracın üstüne, araç sayacını sol üst panele yazar.
    - Boş park yerlerini yeşil, dolu olanları kırmızı kutuyla gösterir.
    """
    cap       = cv2.VideoCapture(video_path)
    fps       = max(1, int(cap.get(cv2.CAP_PROP_FPS)))
    width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total     = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    os.makedirs("output/video", exist_ok=True)
    out_path_a = "output/video/yolo_output.mp4"
    out_path_b = "output/video/rtdetr_output.mp4"

    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer_a = cv2.VideoWriter(out_path_a, fourcc, fps, (width, height))
    writer_b = cv2.VideoWriter(out_path_b, fourcc, fps, (width, height))

    # ── Streamlit UI ─────────────────────────────────────────────────────
    st.markdown('<div class="section-title"><span class="dot"></span>İşlem Durumu</div>',
                unsafe_allow_html=True)
    progress_bar = st.progress(0.0)
    status_text  = st.empty()

    st.markdown('<div class="section-title"><span class="dot"></span>Canlı Önizleme</div>',
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    col1.markdown('<div class="model-header"><span class="model-name">🔵 A Takımı — Özel YOLO</span>'
                  '<span class="model-badge badge-cnn">CNN</span></div>',
                  unsafe_allow_html=True)
    col2.markdown('<div class="model-header"><span class="model-name">🔴 B Takımı — RT-DETR + EasyOCR</span>'
                  '<span class="model-badge badge-trans">TRANSFORMER</span></div>',
                  unsafe_allow_html=True)
    preview_a = col1.empty()
    preview_b = col2.empty()

    # Önceki kare sonuçlarını sakla (frame_skip için)
    prev_y_spots, prev_y_plates, prev_y_ms = [], [], 0.0
    prev_r_spots, prev_r_plates, prev_r_ms = [], [], 0.0

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # ── Pipeline A: Özel YOLO ─────────────────────────────────────────
        if frame_idx % frame_skip == 0:
            t0 = time.time()
            y_spots, y_plates = [], []
            try:
                for r in spot_model(frame, conf=conf_spot, verbose=False):
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cls_name = spot_model.names[int(box.cls[0])].lower()
                        status = "occupied" if cls_name in ["occupied","dolu","1","vehicle"] else "empty"
                        y_spots.append({"bbox": (x1,y1,x2,y2), "class": status})
                for r in plate_det(frame, conf=conf_plate, verbose=False):
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        crop = frame[max(0,y1):y2, max(0,x1):x2]
                        if crop.size > 0:
                            chars = []
                            for cr in plate_read(crop, conf=0.5, verbose=False):
                                for cbox in cr.boxes:
                                    chars.append((float(cbox.xyxy[0][0]), cr.names[int(cbox.cls[0])]))
                            if chars:
                                chars.sort(key=lambda x: x[0])
                                y_plates.append({"bbox": (x1,y1,x2,y2),
                                                 "text": "".join(c[1] for c in chars).upper()})
            except:
                pass
            prev_y_spots, prev_y_plates = y_spots, y_plates
            prev_y_ms = (time.time() - t0) * 1000

            # ── Pipeline B: RT-DETR + EasyOCR ─────────────────────────────
            t0 = time.time()
            r_spots, r_plates = [], []
            try:
                results = rtdetr_model.predict(frame, classes=[2,3,5,7],
                                               conf=conf_spot, verbose=False)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        r_spots.append({"bbox": (x1,y1,x2,y2), "class": "occupied"})
                        car_crop = frame[max(0,y1):y2, max(0,x1):x2]
                        if car_crop.size > 0:
                            ocr_res = reader.readtext(car_crop, detail=0)
                            for raw in ocr_res:
                                text = raw.replace(" ","").replace("-","").upper()
                                has_digit  = any(c.isdigit()  for c in text)
                                has_letter = any(c.isalpha() for c in text)
                                if 4 <= len(text) <= 12 and has_digit and has_letter:
                                    r_plates.append({"bbox": (x1,y1,x2,y2), "text": text})
                                    break
            except:
                pass
            prev_r_spots, prev_r_plates = r_spots, r_plates
            prev_r_ms = (time.time() - t0) * 1000

        # ── Frame'leri çiz ve yaz ─────────────────────────────────────────
        img_a = draw_video_frame(frame, prev_y_spots, prev_y_plates,
                                 "YOLO (CNN | Ozel Egitim)", prev_y_ms)
        img_b = draw_video_frame(frame, prev_r_spots, prev_r_plates,
                                 "RT-DETR + EasyOCR", prev_r_ms)

        writer_a.write(img_a)
        writer_b.write(img_b)

        # ── Streamlit önizleme (her 8 karede bir) ────────────────────────
        if frame_idx % 8 == 0:
            preview_a.image(cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB),
                            use_container_width=True)
            preview_b.image(cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB),
                            use_container_width=True)
            pct = min(frame_idx / total, 1.0)
            progress_bar.progress(pct)
            status_text.markdown(
                f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:12px;color:#8b949e;">'
                f'Kare {frame_idx}/{total} &nbsp;·&nbsp; '
                f'YOLO: {prev_y_ms:.0f} ms &nbsp;·&nbsp; '
                f'RT-DETR: {prev_r_ms:.0f} ms</span>',
                unsafe_allow_html=True
            )

        frame_idx += 1

    cap.release()
    writer_a.release()
    writer_b.release()
    progress_bar.progress(1.0)
    status_text.markdown(
        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:12px;color:#4ade80;">'
        f'✅ Tamamlandı — {frame_idx} kare işlendi.</span>',
        unsafe_allow_html=True
    )
    return out_path_a, out_path_b

# ══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:10px 0 20px;">
      <div style="font-size:20px;font-weight:700;color:#f0f6fc;letter-spacing:-0.02em;">🅿️ Otopark AI</div>
      <div style="font-size:11px;color:#6e7681;margin-top:2px;">v6.0 — Fotoğraf & Video Karşılaştırma</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title"><span class="dot"></span>Threshold Ayarları</div>',
                unsafe_allow_html=True)

    conf_spot = st.slider("Spot Tespit Eşiği", 0.10, 0.95, 0.40, 0.05)
    st.markdown("""
    <div class="thresh-info">
      <b>Araç / Park Yeri Güven Eşiği</b><br>
      Her iki modele de uygulanır.<br>
      <span class="applies">✦ Özel YOLO</span>
      <span class="applies" style="background:rgba(239,68,68,0.1);color:#f87171;border-color:rgba(239,68,68,0.3);">✦ RT-DETR</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)

    conf_plate = st.slider("Plaka Tespit Eşiği", 0.10, 0.95, 0.50, 0.05)
    st.markdown("""
    <div class="thresh-info">
      <b>Plaka Tespit Güven Eşiği</b><br>
      Sadece Özel YOLO'ya uygulanır.
      <br>
      <span class="applies">✦ Sadece Özel YOLO</span>
    </div>
    """, unsafe_allow_html=True)

    # Video özel ayar
    st.markdown('<div class="section-title"><span class="dot"></span>Video Ayarları</div>',
                unsafe_allow_html=True)
    frame_skip = st.slider("Kare Atlama", 1, 6, 2,
                            help="1 = Her kare işlenir (yavaş). 4-6 = Hızlı ama daha seyrek.")
    st.markdown("""
    <div class="thresh-info">
      <b>Kare Atlama Değeri</b><br>
      Arttırmak işlemi hızlandırır, aradaki kareler önceki sonuçla doldurulur.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title"><span class="dot"></span>Model Bilgisi</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:12px;color:#8b949e;line-height:1.9;">
      🔵 <b style="color:#818cf8;">A — Özel YOLO (CNN)</b><br>
      <span style="padding-left:12px;color:#6e7681;">
        parking_spots_yeni.pt<br>plate_detection.pt<br>plate_reading.pt
      </span><br>
      🔴 <b style="color:#f87171;">B — RT-DETR + EasyOCR</b><br>
      <span style="padding-left:12px;color:#6e7681;">
        rtdetr-l.pt (genel model)<br>EasyOCR TR+EN
      </span>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
#  ANA İÇERİK — Başlık
# ══════════════════════════════════════════════════════════════════════════
st.markdown('<div class="hero-title">Otopark Analiz Sistemi</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">CNN (Özel YOLO) vs Transformer (RT-DETR) — Mimari Karşılaştırma</div>',
            unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
#  SEKMELER
# ══════════════════════════════════════════════════════════════════════════
tab_photo, tab_video = st.tabs(["📷 Fotoğraf Analizi", "🎥 Video Analizi"])

# ─────────────────────────────────────────────────────────────────────────
#  FOTOĞRAF SEKMESİ  (Orijinal akış, hiç değişmedi)
# ─────────────────────────────────────────────────────────────────────────
with tab_photo:
    uploaded_file = st.file_uploader("Görüntü Yükle", type=["jpg","jpeg","png"],
                                     key="photo_uploader")

    if uploaded_file is None:
        st.markdown("""
        <div style="text-align:center;padding:80px 20px;background:#161b22;
             border-radius:16px;border:1px dashed #30363d;color:#6e7681;">
          <div style="font-size:48px;margin-bottom:16px;">🅿️</div>
          <div style="font-size:18px;font-weight:600;color:#8b949e;margin-bottom:8px;">Görüntü Yükleyin</div>
          <div style="font-size:13px;">Sol panelden eşik ayarlarını yapıp bir fotoğraf yükleyin.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)
            if frame is None:
                st.error("Görüntü okunamadı!")
                st.stop()
        except Exception as e:
            st.error(f"Hata: {e}")
            st.stop()

        # Pipeline A: Özel YOLO
        y_spots, y_plates = [], []
        t0 = time.time()
        try:
            for r in spot_model(frame, conf=conf_spot, verbose=False):
                for box in r.boxes:
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    cls_name = spot_model.names[int(box.cls[0])].lower()
                    status = "occupied" if cls_name in ["occupied","dolu","1","vehicle"] else "empty"
                    y_spots.append({"bbox":(x1,y1,x2,y2),"class":status,"conf":float(box.conf[0])})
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
                            text = "".join(c[1] for c in chars).upper()
                            y_plates.append({"bbox":(x1,y1,x2,y2),"text":text})
        except Exception as e:
            st.warning(f"YOLO hatası: {e}")
        t_yolo = time.time() - t0

        # Pipeline B: RT-DETR + EasyOCR
        rt_spots, rt_plates = [], []
        t0 = time.time()
        try:
            results = rtdetr_model.predict(frame, classes=[2,3,5,7], conf=conf_spot, verbose=False)
            for r in results:
                for box in r.boxes:
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    rt_spots.append({"bbox":(x1,y1,x2,y2),"class":"occupied","conf":float(box.conf[0])})
                    car_crop = frame[max(0,y1):y2, max(0,x1):x2]
                    if car_crop.size > 0:
                        ocr_res = reader.readtext(car_crop, detail=0)
                        for raw in ocr_res:
                            text = raw.replace(" ","").replace("-","").upper()
                            has_digit  = any(c.isdigit() for c in text)
                            has_letter = any(c.isalpha() for c in text)
                            if 4 <= len(text) <= 12 and has_digit and has_letter:
                                rt_plates.append({"bbox":(x1,y1,x2,y2),"text":text})
                                break
        except Exception as e:
            st.warning(f"RT-DETR/OCR hatası: {e}")
        t_rt = time.time() - t0

        y_occ   = sum(1 for s in y_spots if s["class"] == "occupied")
        y_empty = sum(1 for s in y_spots if s["class"] == "empty")
        y_total = len(y_spots)
        rt_occ  = len(rt_spots)

        img_yolo = draw_results(frame, y_spots, y_plates)
        img_rt   = draw_results(frame, rt_spots, rt_plates)

        # Görsel Analiz
        st.markdown('<div class="section-title"><span class="dot"></span>Görsel Analiz</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="model-header"><span class="model-name">🔵 A Takımı — Özel YOLO</span>'
                        '<span class="model-badge badge-cnn">CNN</span></div>', unsafe_allow_html=True)
            st.image(img_yolo, use_container_width=True)
        with c2:
            st.markdown('<div class="model-header"><span class="model-name">🔴 B Takımı — RT-DETR + EasyOCR</span>'
                        '<span class="model-badge badge-trans">TRANSFORMER</span></div>', unsafe_allow_html=True)
            st.image(img_rt, use_container_width=True)

        # KPI
        st.markdown('<div class="section-title"><span class="dot"></span>Anlık Özet</div>',
                    unsafe_allow_html=True)
        render_html(build_kpi_html(y_occ, y_empty, y_total, rt_occ, len(y_plates), len(rt_plates)), height=140)

        # Plakalar
        st.markdown('<div class="section-title"><span class="dot"></span>Okunan Plakalar</div>',
                    unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**🔵 Özel YOLO Sistemi**")
            html_y, h_y = build_plates_html(y_plates)
            render_html(html_y, height=max(h_y, 56))
        with p2:
            st.markdown("**🔴 RT-DETR + EasyOCR**")
            html_r, h_r = build_plates_html(rt_plates)
            render_html(html_r, height=max(h_r, 56))

        # Doluluk Raporu
        st.markdown('<div class="section-title"><span class="dot"></span>Doluluk Raporu</div>',
                    unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        pct_y = int(y_occ / y_total * 100) if y_total > 0 else 0
        with d1:
            st.markdown("**🔵 YOLO — Park Yeri Durumu**")
            render_html(f"""
            <style>
              .obar-bg{{background:#21262d;border-radius:8px;height:10px;margin:8px 0 4px;overflow:hidden;}}
              .obar-fill{{height:100%;border-radius:8px;background:linear-gradient(90deg,#ef4444,#f87171);}}
              .big{{font-family:'JetBrains Mono',monospace;font-size:24px;font-weight:700;color:#f0f6fc;}}
              .lbl{{font-size:11px;color:#8b949e;margin-bottom:2px;text-transform:uppercase;letter-spacing:0.08em;}}
            </style>
            <div style="background:#161b22;border:1px solid #21262d;border-radius:10px;padding:16px 20px;">
              <div style="display:flex;gap:32px;margin-bottom:10px;">
                <div><div class="lbl">Dolu</div><div class="big" style="color:#f87171;">{y_occ}</div></div>
                <div><div class="lbl">Boş</div><div class="big" style="color:#4ade80;">{y_empty}</div></div>
                <div><div class="lbl">Toplam</div><div class="big">{y_total}</div></div>
                <div><div class="lbl">Doluluk</div><div class="big" style="color:#fcd34d;">{pct_y}%</div></div>
              </div>
              <div class="obar-bg"><div class="obar-fill" style="width:{pct_y}%;"></div></div>
            </div>
            """, height=130)
        with d2:
            st.markdown("**🔴 RT-DETR — Araç Tespiti**")
            render_html(f"""
            <div style="background:#161b22;border:1px solid #21262d;border-left:3px solid #f87171;
                        border-radius:8px;padding:16px 18px;font-family:'Sora',sans-serif;">
              <div style="font-size:11px;color:#8b949e;margin-bottom:6px;text-transform:uppercase;
                          letter-spacing:0.08em;">Tespit Edilen Araç</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:30px;
                          font-weight:700;color:#f87171;">{rt_occ}</div>
              <div style="font-size:12px;color:#6e7681;margin-top:8px;">
                RT-DETR genel bir dedektördür — boş park yeri tespiti için özel eğitim gerekir.
              </div>
            </div>
            """, height=130)

        # Hız
        st.markdown('<div class="section-title"><span class="dot"></span>Hız Karşılaştırması</div>',
                    unsafe_allow_html=True)
        render_html(build_speed_html(t_yolo, t_rt), height=150)

        # Tablo
        st.markdown('<div class="section-title"><span class="dot"></span>Model Karşılaştırma Tablosu</div>',
                    unsafe_allow_html=True)
        render_html(build_compare_table(t_yolo, t_rt, y_occ, y_empty, rt_occ,
                                        len(y_plates), len(rt_plates)), height=320)

# ─────────────────────────────────────────────────────────────────────────
#  VİDEO SEKMESİ
# ─────────────────────────────────────────────────────────────────────────
with tab_video:
    st.markdown("""
    <div style="background:#161b22;border:1px solid #21262d;border-left:3px solid #6366f1;
                border-radius:8px;padding:14px 18px;margin-bottom:20px;font-size:13px;color:#8b949e;line-height:1.7;">
      <b style="color:#c9d1d9;">Video Modu Hakkında</b><br>
      Her kare iki pipeline tarafından işlenir. Plaka metinleri aracın üstüne,
      araç sayacı ve boş yer sayısı sol üst panele yazılır.<br>
      <span style="color:#6e7681;">İpucu: Sol paneldeki <b style="color:#c9d1d9;">Kare Atlama</b> değerini artırarak işlemi hızlandırabilirsiniz.</span>
    </div>
    """, unsafe_allow_html=True)

    uploaded_video = st.file_uploader(
        "Video Yükle",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader"
    )

    if uploaded_video is None:
        st.markdown("""
        <div style="text-align:center;padding:80px 20px;background:#161b22;
             border-radius:16px;border:1px dashed #30363d;color:#6e7681;">
          <div style="font-size:48px;margin-bottom:16px;">🎥</div>
          <div style="font-size:18px;font-weight:600;color:#8b949e;margin-bottom:8px;">Video Yükleyin</div>
          <div style="font-size:13px;">MP4, AVI, MOV veya MKV formatları desteklenir.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Geçici dosyaya kaydet
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.flush()
        tfile.close()

        # Video bilgisi göster
        cap_info = cv2.VideoCapture(tfile.name)
        v_fps    = int(cap_info.get(cv2.CAP_PROP_FPS))
        v_frames = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
        v_w      = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
        v_h      = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_info.release()
        v_dur    = v_frames / max(v_fps, 1)

        render_html(f"""
        <div style="display:flex;gap:16px;">
          <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;
                      padding:12px 18px;flex:1;">
            <div style="font-size:10px;color:#6e7681;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:4px;">Çözünürlük</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:16px;
                        color:#f0f6fc;">{v_w}×{v_h}</div>
          </div>
          <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;
                      padding:12px 18px;flex:1;">
            <div style="font-size:10px;color:#6e7681;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:4px;">FPS</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:16px;
                        color:#f0f6fc;">{v_fps}</div>
          </div>
          <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;
                      padding:12px 18px;flex:1;">
            <div style="font-size:10px;color:#6e7681;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:4px;">Kare Sayısı</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:16px;
                        color:#f0f6fc;">{v_frames}</div>
          </div>
          <div style="background:#161b22;border:1px solid #21262d;border-radius:8px;
                      padding:12px 18px;flex:1;">
            <div style="font-size:10px;color:#6e7681;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:4px;">Süre</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:16px;
                        color:#f0f6fc;">{v_dur:.1f} sn</div>
          </div>
        </div>
        """, height=90)

        st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)

        if st.button("▶️ Videoyu İşle", type="primary"):
            path_a, path_b = process_video(
                tfile.name, conf_spot, conf_plate, frame_skip
            )

            # Sonuç videoları
            st.markdown('<div class="section-title"><span class="dot"></span>İşlenmiş Videolar</div>',
                        unsafe_allow_html=True)
            vc1, vc2 = st.columns(2)
            with vc1:
                st.markdown('<div class="model-header"><span class="model-name">🔵 YOLO (CNN)</span>'
                            '<span class="model-badge badge-cnn">CNN</span></div>',
                            unsafe_allow_html=True)
                st.video(path_a)
                with open(path_a, "rb") as f:
                    st.download_button("⬇️ YOLO Videoyu İndir", f,
                                       file_name="yolo_output.mp4", mime="video/mp4")
            with vc2:
                st.markdown('<div class="model-header"><span class="model-name">🔴 RT-DETR + EasyOCR</span>'
                            '<span class="model-badge badge-trans">TRANSFORMER</span></div>',
                            unsafe_allow_html=True)
                st.video(path_b)
                with open(path_b, "rb") as f:
                    st.download_button("⬇️ RT-DETR Videoyu İndir", f,
                                       file_name="rtdetr_output.mp4", mime="video/mp4")

        try:
            os.unlink(tfile.name)
        except:
            pass

# ══════════════════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="height:40px;"></div>
<div style="text-align:center;font-size:12px;color:#6e7681;
            border-top:1px solid #21262d;padding-top:16px;">
  Otopark AI v6.0 &nbsp;·&nbsp; CNN vs Transformer &nbsp;·&nbsp; Fotoğraf & Video Desteği
</div>
""", unsafe_allow_html=True)
