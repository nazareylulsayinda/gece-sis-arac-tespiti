# Masaüstü demo uygulaması

Eğitilen modelleri **internetsiz**, bilgisayarda çalıştıran basit bir arayüz. Bir trafik fotoğrafı yüklenir, karşılaştırılacak model seçilir (gece için **B**, sis için **S2**); uygulama aynı fotoğrafı hem baz model **A**'ya hem seçilen modele verir ve sonuçları kutularıyla yan yana gösterir.

![Uygulamanın ekranı](uygulama_ekrani.jpg)

- **Arayüz:** Python + [Gradio](https://www.gradio.app/), tarayıcıda açılır (yalnızca `127.0.0.1`, dışarıya açık değil)
- **Model:** YOLOv8s (Ultralytics), işlemciyle çalışır; ekran kartı gerekmez
- **Hız:** tek fotoğraf için yaklaşık 0,2 saniye (video hızı ölçülmedi)
- **Biçimler:** JPG, PNG, WEBP, telefon fotoğrafı (HEIC)

## Kurulum (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Klasör yapısı şöyle olmalı:

```
uygulama.py
Uygulamayi_Ac.bat
modeller/      A_sadece_gunduz.pt, B_gunduz_karartma.pt, C_gunduz_GAN.pt, D_gunduz_gercek_gece.pt,
               S1_gunduz_basit_sis.pt, S2_gunduz_fiziksel_sis.pt, S3_gunduz_gercek_sis.pt
ornekler/      (isteğe bağlı) adında "gece" ya da "sis" geçen örnek fotoğraflar
```

Model dosyaları, Colab not defterlerinin Drive'da `ML_Proje/deneyler/<deney>/weights/best.pt` olarak kaydettiği ağırlıklardır; deney klasörünün adıyla `modeller/` içine kopyalanır. Boyutları nedeniyle (her biri ~22 MB) depoya konmamıştır. Örnek fotoğraflar da veri seti lisansları nedeniyle depoda yoktur.

## Çalıştırma

`Uygulamayi_Ac.bat` dosyasına çift tıkla; birkaç saniye sonra tarayıcıda uygulama açılır. Kapatmak için arkadaki siyah pencereyi kapat.

Colab'da çalışan sürümü: [`notebooks/Adim6_Canli_Demo.ipynb`](../notebooks/Adim6_Canli_Demo.ipynb).
