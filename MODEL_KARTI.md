# Model Kartı: Gece ve Sisli Havada Araç Tespiti (YOLOv8s)

Bu belge, projede eğitilen araç tespit modellerinin **kimlik kartıdır**: modellerin ne için yapıldığını, hangi veriyle eğitildiğini, ne kadar başarılı olduğunu, nerede yanıldığını ve nerede kullanılmaması gerektiğini anlatır. Biçim, Mitchell vd. (2019) "Model Cards for Model Reporting" önerisini izler.

## 1. Model bilgileri

| | |
|---|---|
| **Hazırlayan** | Nazar Eylül Sayında (24080410213), Bitlis Eren Üniversitesi |
| **Ders** | Makine Öğrenmesi · Öğr. Gör. İbrahim Ayaz |
| **Tarih** | Aralık 2026 |
| **Model türü** | Nesne tespiti (fotoğraftaki her araç için kutu + sınıf) |
| **Mimari** | YOLOv8s (Ultralytics), COCO'da ön-eğitimli ağırlıklardan başlanarak ince ayar (transfer öğrenme) |
| **Sınıflar** | `car` (araba), `truck` (kamyon), `bus` (otobüs) |
| **Girdi / çıktı** | 640 piksellik RGB fotoğraf → kutu koordinatları, sınıf ve güven skoru |
| **Yardımcı modeller** | CycleGAN (sahte gece üretimi, bu projede eğitildi) · Depth Anything V2 Small (sis için uzaklık tahmini, hazır model) |
| **Yazılım** | Python, PyTorch, Ultralytics, Gradio · Eğitim: Google Colab Pro GPU |
| **Lisans** | Ultralytics YOLOv8 AGPL-3.0 lisanslıdır; eğitilen ağırlıklar ders projesi kapsamında, araştırma amaçlıdır |
| **Kod** | Bu depo: `notebooks/` (Adım 1–6) |

### Eğitilen modeller

Bütün modeller **aynı ayarlarla** eğitildi; değişen tek şey eğitim verisidir.

| Kod | Eğitim verisi | Rolü |
|---|---|---|
| A | 3.680 gündüz fotoğrafı | Baz model |
| B | Gündüz + 2.750 **karartılmış** gündüz fotoğrafı | **Gece için önerilen model** |
| C | Gündüz + 2.750 **CycleGAN** sahte gece fotoğrafı | Gece, GAN yöntemi |
| D | Gündüz + 2.750 **gerçek** gece fotoğrafı | Gece üst sınırı (karşılaştırma için) |
| S1 | Gündüz + 2.750 **basit sis** eklenmiş fotoğraf | Sis, basit yöntem |
| S2 | Gündüz + 2.750 **fiziksel sis** eklenmiş fotoğraf | **Sis için önerilen model** |
| S3 | Gündüz + 2.750 **gerçek sisli** RTTS fotoğrafı | Sis üst sınırı (karşılaştırma için) |

**Eğitim ayarları:** en çok 50 epoch, erken durdurma sabrı 15, girdi 640 piksel, batch 16, seed 42; piksel değerleri 0–1 aralığına normalize; veri artırma (mozaik, yatay çevirme, renk oynatma); kamyon/otobüs içeren fotoğraflar sınıf dengesizliği nedeniyle eğitimde iki kez gösterildi. En iyi epoch yalnızca doğrulama kümesine göre seçildi.

## 2. Kullanım amacı

**Amaçlanan kullanım**
- Gündüz fotoğraflarından üretilen sentetik gece ve sis verisinin, kötü hava ve ışık koşullarında araç tespitine katkısını **araştırmak**.
- Ders ve eğitim amaçlı gösterim (`uygulama/` klasöründeki internetsiz masaüstü uygulaması; Colab'da Adım 6).

**Kapsam dışı kullanımlar (kullanılmamalı)**
- Gerçek bir araçta sürüş kararı vermek, sürücü destek sistemi ya da otonom sürüş. Model hiçbir gerçek yol testinden geçmedi.
- Yaya, bisikletli ya da motosiklet tespiti: model bunları öğrenmedi.
- Kişi, plaka ya da araç takibi gibi gözetim amaçları.
- Ticari kullanım: DAWN verisinin şartları ticari kullanımı yasaklar, BDD100K yalnızca araştırma ve eğitim amaçlıdır.

## 3. Değerlendirmeyi etkileyen faktörler

- **Işık:** gündüz ve gece (BDD100K'nin kendi etiketlerine göre).
- **Hava:** açık ve sisli; sis yoğunluğu fotoğraftan fotoğrafa değişir.
- **Coğrafya ve kamera:** BDD100K ABD'deki şehirlerde araç içi kamerayla çekildi. Başka ülkelerde, farklı kameralarda veya farklı araç tiplerinde başarı farklı olabilir.
- **Sınıf:** araba sayıca baskın (%94,6); kamyon (%3,9) ve otobüs (%1,5) daha az örnekle öğrenildi.
- **Kalabalık sahneler:** araç sayısı arttıkça kaçırılan araç sayısı da artıyor (tahmin–gerçek grafikleri).

## 4. Metrikler

- **mAP@0.5 (ana ölçüt):** tahmin kutusu gerçek kutuyla en az %50 örtüşürse (IoU ≥ 0,5) doğru sayılır; 0–1 arası not.
- **mAP@0.5:0.95:** daha katı; kutunun tam oturmasını da ölçer.
- **Precision:** "araç" dediklerinin ne kadarı doğru (yanlış alarm ölçüsü).
- **Recall:** gerçek araçların ne kadarı bulundu (kaçırma ölçüsü).
- **Sayım hatası (MAE):** fotoğraf başına bulunan araç sayısı ile gerçek sayı arasındaki ortalama mutlak fark (güven eşiği 0,25).
- **Anlamlılık:** sayım hatası farkları için 10.000 tekrarlı bootstrap ile %95 güven aralığı, eşleştirilmiş Wilcoxon işaretli sıralar testi ve Benjamini–Hochberg düzeltmesi.

## 5. Değerlendirme verisi

| Test kümesi | Fotoğraf | Not |
|---|---|---|
| BDD100K gece testi | 589 | Gerçek gece; eğitimde hiç kullanılmadı |
| BDD100K gündüz testi | 790 | Gündüz başarısının korunup korunmadığını görmek için |
| DAWN sis | 299 | **Hiçbir modelin eğitiminde kullanılmadı**; en tarafsız sis testi |
| RTTS test | 311 | Gerçek sis; S3 RTTS'nin *eğitim* parçasıyla eğitildiği için S3 skoru iyimser |

BDD100K kümesi gece oranı (%42,8) ve kamyon/otobüs oranı (%35,2) korunarak **tabakalı** biçimde eğitim / doğrulama / test olarak bölündü (6.430 / 1.378 / 1.379). Test fotoğraflarını ne YOLO modelleri ne de CycleGAN eğitimde gördü.

## 6. Eğitim verisi

- **BDD100K** (Yu vd., 2020): 10.000 fotoğraflık etiketli doğrulama kümesinden gündüz ve gece olan 9.187 fotoğraf, 99.434 araç kutusu. Alacakaranlık (778) ve saati belirsiz (35) fotoğraflar çıkarıldı.
- **Sentetik gece:** eğitim kümesindeki 2.750 gündüz fotoğrafı, kamyon/otobüs oranı korunarak seçildi ve (B) parlaklığı gerçek gece ortalamasına indirilip mavi ton ve gürültü eklenerek, (C) bu projede eğitilen CycleGAN ile geceye çevrildi.
- **Sentetik sis:** aynı 2.750 fotoğrafa Koschmieder formülüyle sis eklendi: I = J·t + A·(1 − t), t = e^(−β·d), β 1,5–4,0 arasında rastgele. S1'de uzaklık her yerde sabit; S2'de uzaklık Depth Anything V2 ile tahmin edildi.
- **Etiketler:** sahte gece ve sis araçların yerini değiştirmediği için gündüz fotoğraflarının kutuları aynen kullanıldı; **yeni etiketleme yapılmadı**.

## 7. Sonuçlar

### Gece (BDD100K gece testi)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Sayım hatası |
|---|---|---|---|---|---|
| A | 0,565 | 0,428 | 0,441 | 0,288 | 3,00 |
| **B** | **0,623** | 0,454 | **0,485** | 0,305 | 2,87 |
| C | 0,522 | 0,454 | 0,457 | 0,299 | 2,59 |
| D (üst sınır) | 0,617 | 0,511 | 0,559 | 0,379 | 1,93 |

### Sis (gerçek sisli fotoğraflar, tek sınıf "araç")

| Model | DAWN P | DAWN R | DAWN mAP@0.5 | RTTS mAP@0.5 | Sayım hatası (DAWN + RTTS) |
|---|---|---|---|---|---|
| A | 0,840 | 0,546 | 0,628 | 0,570 | 3,28 |
| S1 | 0,847 | 0,609 | 0,693 | 0,614 | 2,79 |
| **S2** | **0,880** | **0,644** | **0,738** | **0,647** | 2,59 |
| S3 (üst sınır) | 0,876 | 0,803 | 0,874 | 0,907* | 1,45 |

\* İyimser: S3, RTTS'nin eğitim parçasıyla eğitildi.

**Gündüz başarısı korundu:** gece modelleri gündüz testinde 0,59–0,61, sis modelleri 0,76 civarında kaldı.

### Anlamlılık (sayım hatasında A'ya göre azalma, %95 güven aralığı)

| Karşılaştırma | Azalma (araç/foto) | %95 GA | p (BH düzeltmeli) |
|---|---|---|---|
| Gece: A → B | 0,13 | −0,01 … 0,26 | 0,13 (anlamlı değil) |
| Gece: A → C | 0,41 | 0,23 … 0,59 | < 0,001 |
| Gece: A → D | 1,06 | 0,89 … 1,24 | < 0,001 |
| DAWN: A → S1 | 0,32 | 0,13 … 0,53 | 0,002 |
| DAWN: A → S2 | 0,43 | 0,18 … 0,69 | 0,010 |
| DAWN: A → S3 | 0,99 | 0,68 … 1,32 | < 0,001 |
| RTTS: A → S1 | 0,64 | 0,31 … 0,98 | 0,006 |
| RTTS: A → S2 | 0,94 | 0,52 … 1,41 | < 0,001 |
| RTTS: A → S3 | 2,63 | 1,88 … 3,46 | < 0,001 |

9 karşılaştırmanın 8'inde fark anlamlıdır. Ayrıntı: [`analiz/`](analiz/).

## 8. Bilinen hatalar ve zayıflıklar

- **GAN yanlış alarmı artırdı:** C modelinin gece precision'ı 0,52 ile baz modelden bile düşük. CycleGAN'ın şerit çizgilerini ve ışıkları stop lambası gibi boyadığı görüldü; model bu sahte ışıklara araç demeyi öğrenmiş olabilir.
- **Gerçekçi ≠ faydalı:** GAN geceleri gerçeğe en yakın olanlar (FID 38; karartma 114, gerçek gece 27) ama mAP'te basit karartma daha iyi.
- **Kalabalık sahnelerde kaçırma:** A modeli 22 araçlık gece fotoğraflarında ortalama 14 araç buluyor; sentetik veri bunu azaltıyor ama gidermiyor.
- **Az örnekli sınıflar:** otobüs ve kamyon AP değerleri arabaya göre belirgin şekilde düşük.
- **Recall hâlâ düşük:** en iyi gece modeli gerçek araçların yaklaşık yarısını buluyor; bu model tek başına güvenlik için yeterli değildir.

## 9. Sınırlılıklar

- mAP sonuçlarında her model **tek bir eğitimle (seed 42)** elde edildi; farklı seed'lerle tekrar yapılmadı. Anlamlılık testi sayım hatası üzerindedir.
- Sis için kullanılan uzaklık haritası bir modelin **tahminidir**, gerçek ölçüm değildir.
- CycleGAN süre nedeniyle 256×256 parçalarla ve 24 epoch eğitildi.
- Gece ve sisin **birlikte** olduğu durum (sisli gece) denenmedi.
- Hız (FPS) ölçülmedi; gerçek zamanlı çalışma iddia edilmez.

## 10. Etik değerlendirme

- **Lisanslar:** BDD100K araştırma ve eğitim amaçlı, DAWN akademik ve ticari olmayan kullanım için, RTTS araştırma amaçlı kullanıldı; hepsine kaynak gösterildi. Veri setlerinin kendisi bu depoda yeniden paylaşılmadı.
- **Gizlilik:** fotoğraflarda yayalar ve plakalar bulunabilir. Bu depoda yalnızca grafikler ve birkaç örnek kare paylaşıldı; model kişi ya da plaka tanımaz.
- **Güvenlik:** sentetik veriyle eğitilmiş bir model gerçek yol testinin yerini tutmaz. Kaçırılan bir araç gerçek trafikte kazaya yol açabilir; bu nedenle model güvenlik kararı veren bir sistemde kullanılmamalıdır.
- **Yanlılık:** veri ABD şehirlerinden geliyor ve araba baskın; başka bölgelerde ve az görülen araç tiplerinde başarı düşük olabilir.

## 11. Öneriler

- Gece için **B**, sis için **S2** önerilir; ikisi de baz modelden daha iyi ve gündüz başarısını korur.
- Kullanmadan önce hedeflenen ortamdan (ülke, kamera, hava) etiketli bir test kümesiyle yeniden ölçülmelidir.
- Sonraki adımlar: farklı seed'lerle tekrar, CycleGAN'ı tam çözünürlükte eğitmek, sisli gece koşulunu denemek.
