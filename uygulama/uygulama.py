"""Gece ve Sisli Havada Araç Tespiti — masaüstü demo uygulaması.

Bilgisayarda internetsiz çalışır. Eğitilmiş YOLOv8s modelleri `modeller/` klasöründen,
örnek fotoğraflar `ornekler/` klasöründen okunur. Arayüz tarayıcıda açılır.
Çalıştırmak için: Uygulamayi_Ac.bat (ya da: .venv\\Scripts\\python uygulama.py)
"""
import os
import time
from collections import Counter

import numpy as np
import gradio as gr
from ultralytics import YOLO

try:  # iPhone fotoğrafları (.HEIC) ve AVIF de açılabilsin
    import pillow_heif
    pillow_heif.register_heif_opener()
    pillow_heif.register_avif_opener()
except Exception:
    pass

KLASOR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(KLASOR, "modeller")
ORNEK_DIR = os.path.join(KLASOR, "ornekler")

DENEYLER = {
    "A: Sadece gündüz (baz model)": "A_sadece_gunduz",
    "B: + Karartma (gece için en iyi)": "B_gunduz_karartma",
    "C: + CycleGAN": "C_gunduz_GAN",
    "D: + Gerçek gece (üst sınır)": "D_gunduz_gercek_gece",
    "S1: + Basit sis": "S1_gunduz_basit_sis",
    "S2: + Fiziksel sis (sis için en iyi)": "S2_gunduz_fiziksel_sis",
    "S3: + Gerçek sis (üst sınır)": "S3_gunduz_gercek_sis",
}
BAZ = "A: Sadece gündüz (baz model)"
GECE_EN_IYI = "B: + Karartma (gece için en iyi)"
SIS_EN_IYI = "S2: + Fiziksel sis (sis için en iyi)"

print("Modeller yükleniyor...")
MODELLER = {}
for ad, dosya in DENEYLER.items():
    yol = os.path.join(MODEL_DIR, dosya + ".pt")
    if os.path.exists(yol):
        MODELLER[ad] = YOLO(yol)
        print("  yüklendi:", ad)
    else:
        print("  BULUNAMADI, atlanıyor:", ad)
if BAZ not in MODELLER:
    raise SystemExit("Baz model A bulunamadı: modeller/A_sadece_gunduz.pt olmalı.")

# İlk tahmin yavaş olur; arayüz açılmadan önce modelleri bir kez ısıt.
_bos = np.zeros((360, 640, 3), dtype=np.uint8)
for m in MODELLER.values():
    m.predict(_bos, imgsz=640, verbose=False)

TR = {"car": "araba", "truck": "kamyon", "bus": "otobüs"}


def tespit(model, resim, esik):
    bgr = np.ascontiguousarray(resim[..., ::-1])          # Gradio RGB verir, YOLO BGR bekler
    sonuc = model.predict(bgr, conf=esik, imgsz=640, verbose=False)[0]
    cizili = sonuc.plot(line_width=2)[..., ::-1]           # BGR -> RGB
    sinif = Counter(TR.get(sonuc.names[int(c)], sonuc.names[int(c)]) for c in sonuc.boxes.cls.tolist())
    return cizili, len(sonuc.boxes), sinif


def ozet(ad, n, sinif):
    detay = ", ".join(f"{v} {k}" for k, v in sinif.most_common()) or "araç yok"
    return f"**{ad}** → **{n} araç** ({detay})"


def karsilastir(resim, secilen, esik):
    if resim is None:
        return None, None, "Önce bir fotoğraf yükle ya da aşağıdaki örneklerden birine tıkla."
    t0 = time.time()
    a_resim, a_n, a_sinif = tespit(MODELLER[BAZ], resim, esik)
    s_resim, s_n, s_sinif = tespit(MODELLER[secilen], resim, esik)
    metin = ozet(BAZ, a_n, a_sinif) + "\n\n" + ozet(secilen, s_n, s_sinif)
    if s_n > a_n:
        metin += f"\n\n### ✅ Seçilen model **{s_n - a_n} araç daha fazla** buldu."
    elif s_n == a_n:
        metin += "\n\nİki model aynı sayıda araç buldu."
    metin += f"\n\n<small>Süre: {time.time() - t0:.1f} sn (işlemci)</small>"
    return a_resim, s_resim, metin


def uygun_model(dosya):
    """Örnek fotoğrafın adına göre uygun model: gece → B, sis → S2."""
    ad = os.path.basename(dosya).lower()
    if "gece" in ad and GECE_EN_IYI in MODELLER:
        return GECE_EN_IYI
    return SIS_EN_IYI if SIS_EN_IYI in MODELLER else [m for m in MODELLER if m != BAZ][0]


secenekler = [m for m in MODELLER if m != BAZ]
varsayilan = SIS_EN_IYI if SIS_EN_IYI in MODELLER else secenekler[0]
ornekler = sorted(os.path.join(ORNEK_DIR, f) for f in os.listdir(ORNEK_DIR)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))) if os.path.isdir(ORNEK_DIR) else []

CSS = """
#baslik h1 {margin-bottom: 0}
#baslik p {opacity: .8}
footer {display: none !important}
"""

with gr.Blocks(title="Gece ve Sisli Havada Araç Tespiti") as demo:
    gr.Markdown("# 🚗 Gece ve Sisli Havada Araç Tespiti\n"
                "Bir trafik fotoğrafı yükle: **baz model A** (sadece gündüzle eğitildi) ile "
                "**seçtiğin model** aynı fotoğrafta yan yana karşılaştırılır.", elem_id="baslik")
    with gr.Row():
        with gr.Column(scale=1):
            giris = gr.Image(type="numpy", label="Trafik fotoğrafı", height=300)
            secim = gr.Dropdown(secenekler, value=varsayilan, label="Karşılaştırılacak model")
            esik = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Güven eşiği")
            buton = gr.Button("🔍 Araçları bul", variant="primary", size="lg")
        with gr.Column(scale=2):
            with gr.Row():
                cikti_a = gr.Image(label="Baz model A (sadece gündüz)", height=360)
                cikti_s = gr.Image(label="Seçilen model", height=360)
            sonuc_metni = gr.Markdown()
    if ornekler:
        gr.Examples(examples=[[p, uygun_model(p)] for p in ornekler], inputs=[giris, secim],
                    label="Örnek fotoğraflar (tıkla, sonra 'Araçları bul')", examples_per_page=8)
    gr.Markdown("<small>YOLOv8s · BDD100K · Bitlis Eren Üniversitesi — Makine Öğrenmesi dersi projesi</small>")
    buton.click(karsilastir, [giris, secim, esik], [cikti_a, cikti_s, sonuc_metni])

if __name__ == "__main__":
    demo.launch(inbrowser=True, server_name="127.0.0.1", theme=gr.themes.Soft(primary_hue="amber"), css=CSS)
