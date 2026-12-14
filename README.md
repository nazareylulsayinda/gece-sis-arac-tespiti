# Gece ve Sisli Havada Araç Tespiti

**Bitlis Eren Üniversitesi · Makine Öğrenmesi · Dönem Projesi (Aralık 2026)**
Hazırlayan: Nazar Eylül Sayında (24080410213) · Ders sorumlusu: Öğr. Gör. İbrahim Ayaz

Gündüz fotoğraflarıyla eğitilen bir araç dedektörü gece ve siste başarısını kaybeder. Bu projede gerçek gece ya da sis fotoğrafı toplamak yerine **gündüz fotoğraflarını bilgisayarla geceye ve sise çevirdik** ve bunun YOLOv8s dedektörüne katkısını ölçtük.

- **Gece:** basit karartma ve kendi eğittiğimiz CycleGAN ile sahte gece
- **Sis:** derinlik haritası + fiziksel sis formülü (Koschmieder) ile sahte sis
- **Dedektör:** YOLOv8s (COCO ön-eğitimli), bütün deneylerde aynı ayarlar; değişen tek şey eğitim verisi

## Sonuçlar

**Gece testi** (gerçek gece fotoğrafları, BDD100K test parçası, mAP@0.5)

| Model | Eğitim verisi | mAP@0.5 |
|---|---|---|
| A | Sadece gündüz (baz model) | 0,441 |
| B | Gündüz + karartma | **0,485** (+%10) |
| C | Gündüz + CycleGAN sahte gece | 0,457 |
| D | Gündüz + gerçek gece (üst sınır) | 0,559 |

**Sis testi** (gerçek sisli fotoğraflar, mAP@0.5)

| Model | Eğitim verisi | DAWN (hiç görülmemiş) | RTTS |
|---|---|---|---|
| A | Sadece gündüz | 0,628 | 0,570 |
| S1 | Gündüz + basit sis | 0,693 | 0,614 |
| S2 | Gündüz + fiziksel sis | **0,738** (+%17,5) | 0,647 |
| S3 | Gündüz + gerçek sis (üst sınır) | 0,874 | 0,907* |

\* S3, RTTS'nin eğitim kısmıyla eğitildiği için RTTS skoru iyimserdir.

**Anlamlılık testi:** Fotoğraf başına araç sayım hatasında, A'ya göre 9 karşılaştırmanın 8'i anlamlıdır (eşleştirilmiş Wilcoxon + Benjamini–Hochberg, p < 0,01; 10.000 bootstrap ile %95 güven aralığı). Tek istisna gecede B'dir (p = 0,13). Ayrıntı: [`analiz/`](analiz/).

## Teslim dosyaları

| Dosya | İçerik |
|---|---|
| [`rapor/`](rapor/) | Proje raporu (PDF ve Word, 16 sayfa) |
| [`MODEL_KARTI.md`](MODEL_KARTI.md) | Model kartı: amaç, veri, sonuçlar, sınırlılıklar, etik |
| [`sunum/`](sunum/) | Proje sunumu (PowerPoint, konuşmacı notlarıyla) |
| [`notebooks/`](notebooks/) | Kod: Colab not defterleri |
| [`uygulama/`](uygulama/) | Masaüstü demo uygulaması (internetsiz, Gradio) |

## Klasörler

| Klasör | İçerik |
|---|---|
| [`notebooks/`](notebooks/) | Colab not defterleri, sırayla çalıştırılır |
| [`sonuclar/sekiller/`](sonuclar/sekiller/) | Not defterlerinin ürettiği bütün grafikler |
| [`sonuclar/tablolar/`](sonuclar/tablolar/) | Veri özeti, bölme, deney sonuçları, fotoğraf başına sayımlar |
| [`analiz/`](analiz/) | Anlamlılık testi betiği ve çıktısı |
| [`sunum/`](sunum/) | Proje sunumu (PowerPoint, konuşmacı notlarıyla) |

## Not defterleri

| Adım | Not defteri | Ne yapıyor? | Yaklaşık süre (Colab GPU) |
|---|---|---|---|
| 1 | `Adim1_Veri_Tanima` | BDD100K'yi indirir, keşifsel veri analizi | GPU gerekmez |
| 2 | `Adim2_Ayirma_ve_Baz_Model` | Tabakalı bölme, baz model A | ~1 saat |
| 3 | `Adim3_GAN_Egitimi` | CycleGAN eğitimi (24 epoch), FID | ~3,5 saat |
| 4 | `Adim4_Sentetik_Veri_Deneyleri` | Gece modelleri B, C, D ve gece testi | ~6 saat |
| 5 | `Adim5_Sis_Deneyleri` | Sis üretimi, S1, S2, S3, DAWN ve RTTS testi | ~6 saat |
| 6 | `Adim6_Canli_Demo` | Colab'da Gradio arayüzü (masaüstü uygulamasının yedeği, bkz. [`uygulama/`](uygulama/)) | GPU gerekmez |

Not defterleri, Colab'da çalıştırıldıkları haliyle **çıktıları ve grafikleriyle birlikte** depodadır. Toplam eğitim süresi yaklaşık 16–17 saattir (7 YOLO + 1 CycleGAN). Not defterleri ara sonuçları Google Drive'da `ML_Proje/` klasörüne yazar ve sonraki adım oradan okur.

**Eğitilmiş modeller** (`best.pt`, her biri ~20 MB) boyutları nedeniyle bu depoya konmadı; Google Drive'da `ML_Proje/deneyler/` altında duruyor ve istenirse paylaşılabilir.

## Doğrulama ve sızıntı önleme

- BDD100K, gece oranı ve kamyon/otobüs oranı korunarak **eğitim / doğrulama / test** olarak bölündü (6.430 / 1.378 / 1.379).
- En iyi epoch ve erken durdurma yalnızca doğrulama parçasına bakılarak seçildi; test parçası sadece en sonda bir kez kullanıldı.
- Sis testinde hiçbir modelin görmediği DAWN veri seti kullanıldı.

## Veri setleri ve lisanslar

- **BDD100K** (Yu vd., CVPR 2020): eğitim ve araştırma amaçlı kullanım
- **DAWN** (Kenk ve Hassaballah, 2020): akademik kullanım serbest, ticari kullanım yasak
- **RTTS / RESIDE** (Li vd., IEEE TIP 2019): araştırma amaçlı kullanım

Veri setlerinin kendisi bu depoda yoktur; not defterleri onları kaynağından indirir.

## Sınırlılıklar

- mAP sonuçlarında her deney tek eğitimle (seed 42) yapıldı.
- Sis için kullanılan uzaklık haritası bir modelin tahminidir, gerçek ölçüm değildir.
- Model gerçek yol testinin yerini tutmaz.
