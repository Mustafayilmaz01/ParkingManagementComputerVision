"""
Mevcut mp4v videolarını tarayıcı uyumlu formata dönüştürür.
Gereksinim: pip install imageio[ffmpeg]
Çalıştırma:  python convert_videos.py
"""

import sys
import os

def convert_with_imageio():
    try:
        import imageio
    except ImportError:
        print("imageio yükleniyor...")
        os.system(f"{sys.executable} -m pip install imageio[ffmpeg] -q")
        import imageio

    videos = [
        ("output/video/yolo_20260424_224625_tmp.mp4",   "output/video/yolo_20260424_224625.mp4"),
        ("output/video/rtdetr_20260424_224625_tmp.mp4", "output/video/rtdetr_20260424_224625.mp4"),
    ]

    for src, dst in videos:
        if not os.path.exists(src):
            print(f"⚠️  Bulunamadı: {src}")
            continue

        tmp = src.replace(".mp4", "_tmp.mp4")
        print(f"🔄 Dönüştürülüyor: {src} ...", end=" ", flush=True)

        try:
            reader = imageio.get_reader(src)
            fps    = reader.get_meta_data().get("fps", 25)
            writer = imageio.get_writer(
                tmp,
                fps=fps,
                codec="libx264",
                quality=None,
                output_params=["-crf", "23", "-preset", "fast",
                                "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart"]
            )
            for frame in reader:
                writer.append_data(frame)
            reader.close()
            writer.close()

            # Orijinalin üzerine yaz
            os.remove(src)
            os.rename(tmp, dst)
            size_mb = os.path.getsize(dst) / 1024 / 1024
            print(f"✅  {size_mb:.1f} MB")

        except Exception as e:
            print(f"❌  Hata: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)

    print("\nTamamlandı. Streamlit'i yenile ve Demo Modunu tekrar dene.")


if __name__ == "__main__":
    convert_with_imageio()
