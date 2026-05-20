"""
Model Eğitim Skripti
════════════════════
1. Türk Plaka Tespiti  → Roboflow dataset (plate-detection-vh2rk)
2. Türk Plaka Okuma    → Roboflow dataset (plaka-cript)
3. Park Yeri Tespiti   → PKLot Dataset (boş/dolu)

Kullanım:
    python train_models.py --task plate_detection
    python train_models.py --task plate_reading
    python train_models.py --task parking_spots
    python train_models.py --task all
"""

import argparse
import os
import shutil
import yaml
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# DATASET KONFİGÜRASYONLARI
# ──────────────────────────────────────────────

DATASET_CONFIGS = {

    # Plaka tespiti (araç üzerindeki plakayı bul)
    "plate_detection": {
        "name": "Türk Plaka Tespiti",
        "roboflow": {
            "workspace": "guler-kandeger",
            "project": "plate-detection-vh2rk",
            "version": 2,
            "format": "yolov8",
        },
        "classes": ["plate"],
        "model": "yolov8n.pt",
        "epochs": 100,
        "imgsz": 640,
        "batch": 16,
        "yaml_path": "datasets/plate_detection/data.yaml",
        "output_name": "plate_detection",
    },

    # Plaka okuma (karakter bazlı tanıma)
    "plate_reading": {
        "name": "Türk Plaka Karakter Okuma",
        "roboflow": {
            "workspace": "metehan-yasar",
            "project": "plaka-cript",
            "version": 1,
            "format": "yolov8",
        },
        "classes": [
            "0","1","2","3","4","5","6","7","8","9",
            "A","B","C","Ç","D","E","F","G","Ğ","H",
            "I","İ","J","K","L","M","N","O","Ö","P",
            "R","S","Ş","T","U","Ü","V","Y","Z"
        ],
        "model": "yolov8n.pt",
        "epochs": 150,
        "imgsz": 320,
        "batch": 32,
        "yaml_path": "datasets/plate_reading/data.yaml",
        "output_name": "plate_reading",
    },

    # Park yeri tespiti (boş/dolu)
    "parking_spots": {
        "name": "Park Yeri Tespiti (PKLot)",
        "roboflow": {
            "workspace": "parking-lot-dataset",
            "project": "pklot",
            "version": 1,
            "format": "yolov8",
        },
        "classes": ["empty", "occupied"],
        "model": "yolov8n.pt",
        "epochs": 80,
        "imgsz": 640,
        "batch": 16,
        "yaml_path": "datasets/parking_spots/data.yaml",
        "output_name": "parking_spots",
    },
}


# ──────────────────────────────────────────────
# DATASET İNDİRME
# ──────────────────────────────────────────────

def download_dataset(task: str, api_key: str):
    """Roboflow'dan dataset indirir."""
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.error("roboflow paketi kurulu değil. Kurun: pip install roboflow")
        return False

    cfg = DATASET_CONFIGS[task]
    rf_cfg = cfg["roboflow"]

    logger.info(f"📥 Dataset indiriliyor: {cfg['name']}")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(rf_cfg["workspace"]).project(rf_cfg["project"])
    version = project.version(rf_cfg["version"])

    out_dir = f"datasets/{task}"
    os.makedirs(out_dir, exist_ok=True)

    dataset = version.download(rf_cfg["format"], location=out_dir)
    logger.info(f"✅ Dataset indirildi: {out_dir}")
    return True


# ──────────────────────────────────────────────
# MANUEL DATASET OLUŞTURMA (API KEY YOK İSE)
# ──────────────────────────────────────────────

def create_demo_dataset(task: str):
    """
    Gerçek dataset yokken eğitim pipeline'ını test etmek için
    minimal yapı oluşturur.
    """
    cfg = DATASET_CONFIGS[task]
    base = Path(f"datasets/{task}")

    for split in ["train", "valid", "test"]:
        (base / split / "images").mkdir(parents=True, exist_ok=True)
        (base / split / "labels").mkdir(parents=True, exist_ok=True)

    # data.yaml
    n_classes = len(cfg["classes"])
    yaml_content = {
        "path": str(base.absolute()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": n_classes,
        "names": cfg["classes"],
    }
    yaml_path = base / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_content, f, allow_unicode=True, default_flow_style=False)

    logger.info(f"📁 Demo dataset yapısı oluşturuldu: {base}")
    logger.info(f"   → Gerçek görüntülerinizi şuraya koyun: {base}/train/images/")
    logger.info(f"   → Etiketleri şuraya koyun:             {base}/train/labels/")
    return str(yaml_path)


# ──────────────────────────────────────────────
# EĞİTİM
# ──────────────────────────────────────────────

def train_model(task: str, yaml_path: str, device: str = "0"):
    """YOLOv8 modelini eğitir."""
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics kurulu değil: pip install ultralytics")
        return None

    cfg = DATASET_CONFIGS[task]
    logger.info(f"🚀 Eğitim başlıyor: {cfg['name']}")
    logger.info(f"   Model     : {cfg['model']}")
    logger.info(f"   Epochs    : {cfg['epochs']}")
    logger.info(f"   Batch     : {cfg['batch']}")
    logger.info(f"   Görüntü   : {cfg['imgsz']}px")

    model = YOLO(cfg["model"])

    results = model.train(
        data=yaml_path,
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=device,
        name=cfg["output_name"],
        project="runs/train",
        patience=20,
        save=True,
        plots=True,
        # Türkçe karakter seti için augmentasyon
        augment=True,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
    )

    # En iyi modeli models/ dizinine kopyala
    best_model = Path(f"runs/train/{cfg['output_name']}/weights/best.pt")
    if best_model.exists():
        os.makedirs("models", exist_ok=True)
        dest = f"models/{cfg['output_name']}.pt"
        shutil.copy(best_model, dest)
        logger.info(f"✅ Model kaydedildi: {dest}")

    return results


# ──────────────────────────────────────────────
# MODEL OPTİMİZASYONU (ONNX → TensorRT)
# ──────────────────────────────────────────────

def export_to_onnx(model_path: str) -> str:
    """PT modelini ONNX formatına dönüştürür."""
    from ultralytics import YOLO
    model = YOLO(model_path)
    onnx_path = model.export(format="onnx", simplify=True, opset=12)
    logger.info(f"✅ ONNX export: {onnx_path}")
    return str(onnx_path)


def export_to_tensorrt(onnx_path: str) -> str:
    """ONNX modelini TensorRT Engine'e dönüştürür (NVIDIA GPU gerekli)."""
    try:
        import tensorrt as trt
    except ImportError:
        logger.warning("TensorRT kurulu değil. Bu adım atlanıyor.")
        return ""

    logger.info("🔧 TensorRT dönüşümü başlıyor...")

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("FP16 modu aktif")

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"ONNX parse hatası: {parser.get_error(i)}")
            return ""

    engine_bytes = builder.build_serialized_network(network, config)
    engine_path = onnx_path.replace(".onnx", ".engine")

    with open(engine_path, "wb") as f:
        f.write(engine_bytes)

    logger.info(f"✅ TensorRT engine kaydedildi: {engine_path}")
    return engine_path


# ──────────────────────────────────────────────
# DEĞERLENDİRME
# ──────────────────────────────────────────────

def evaluate_model(model_path: str, data_yaml: str):
    """Eğitilmiş modeli test seti üzerinde değerlendirir."""
    from ultralytics import YOLO
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml, split="test")

    logger.info("=" * 50)
    logger.info("MODEL DEĞERLENDİRME SONUÇLARI")
    logger.info("=" * 50)
    logger.info(f"Precision  (P)   : {metrics.box.mp:.4f}")
    logger.info(f"Recall     (R)   : {metrics.box.mr:.4f}")
    logger.info(f"mAP@50           : {metrics.box.map50:.4f}")
    logger.info(f"mAP@50-95        : {metrics.box.map:.4f}")
    logger.info("=" * 50)
    return metrics


# ──────────────────────────────────────────────
# ANA AKIŞ
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Otopark Sistemi Model Eğitimi")
    parser.add_argument("--task", choices=["plate_detection", "plate_reading", "parking_spots", "all"],
                        default="all", help="Eğitilecek model")
    parser.add_argument("--api-key", default="", help="Roboflow API anahtarı")
    parser.add_argument("--device", default="0", help="GPU ID (cpu veya 0,1,2...)")
    parser.add_argument("--demo", action="store_true", help="Demo mod (dataset indirmeden)")
    parser.add_argument("--export-onnx", action="store_true", help="ONNX'e dönüştür")
    parser.add_argument("--export-trt", action="store_true", help="TensorRT Engine'e dönüştür")
    args = parser.parse_args()

    tasks = list(DATASET_CONFIGS.keys()) if args.task == "all" else [args.task]

    for task in tasks:
        logger.info(f"\n{'='*60}")
        logger.info(f"GÖREV: {DATASET_CONFIGS[task]['name']}")
        logger.info(f"{'='*60}")

        base_path = f"datasets/{task}"
        yaml_path = f"{base_path}/data.yaml"

        # 1. Önce klasörde manuel indirilmiş data.yaml var mı diye bak
        if os.path.exists(yaml_path):
            logger.info("✅ Mevcut data.yaml bulundu, indirme atlanıyor.")
        else:
            # 2. Yoksa API ile indirmeyi dene
            if args.api_key and not args.demo:
                success = download_dataset(task, args.api_key)
                # Alt klasöre indiyse bul
                if success:
                    yaml_path = None
                    for root, dirs, files in os.walk(base_path):
                        if "data.yaml" in files:
                            yaml_path = os.path.join(root, "data.yaml").replace("\\", "/")
                            break

            # 3. Hala yoksa demo oluştur
            if not yaml_path or not os.path.exists(yaml_path):
                logger.warning(f"⚠️ {task} için data.yaml bulunamadı! Demo verisi oluşturuluyor.")
                yaml_path = create_demo_dataset(task)

        # Eğitim
        train_model(task, yaml_path, device=args.device)

        # Export
        model_pt = f"models/{DATASET_CONFIGS[task]['output_name']}.pt"
        if Path(model_pt).exists():
            if args.export_onnx or args.export_trt:
                onnx_path = export_to_onnx(model_pt)
                if args.export_trt and onnx_path:
                    export_to_tensorrt(onnx_path)

if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
