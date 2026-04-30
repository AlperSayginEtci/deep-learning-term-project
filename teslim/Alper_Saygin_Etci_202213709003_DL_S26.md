<div align="center">
  <strong>BALIKESİR ÜNİVERSİTESİ</strong><br>
  <strong>MÜHENDİSLİK FAKÜLTESİ / BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ</strong><br>
  <strong>DERİN ÖĞRENME DERSİ DÖNEM ÖDEVİ</strong>
</div>

<br>

**Ödev Konusu:** Derin Evrişimli Sinir Ağlarında (CNN) Hiperparametre Optimizasyonu ve Model Performansının Analizi  
**Öğrenci Adı Soyadı:** Alper Saygın Etci  
**Öğrenci Numarası:** 202213709003  

---

## 1. Veri Seti Seçimi ve Ön İşleme Adımları

**Seçilen Veri Seti:** GTSRB (German Traffic Sign Recognition Benchmark)  
**Kullanılan Platform:** Kaggle  
**Görüntü Sayısı:** Yaklaşık 39.200 Eğitim, 12.600 Test Görüntüsü (Toplam 43 sınıf, 1000 limitini fazlasıyla karşılamaktadır).

Trafik işaretlerinin tanınması, otonom araç teknolojileri için kritik bir problemdir. Veri seti içerisinde farklı ışık koşullarında, açılarda ve çözünürlüklerde çekilmiş görüntüler bulunmaktadır.

### Ön İşleme ve Data Augmentation
Derin öğrenme modellerinin istikrarlı (stable) eğitilebilmesi için verilerin standart bir forma sokulması elzemdir.
*   **Yeniden Boyutlandırma (Resize):** Görüntülerin tamamı 64x64 veya 224x224 (kullanılan mimariye göre) boyutuna getirilerek ağın giriş boyutları eşitlenmiştir.
*   **Normalizasyon:** Görüntü pikselleri [0, 1] aralığına çekilmiş ve veri setinin genel ortalama (mean) ve standart sapma (std) değerlerine göre normalize edilmiştir. Bu adım, gradyanların (gradients) çok büyümesini (patlamasını) veya sıfıra yaklaşmasını (vanishing) engelleyerek eğitim kararlılığını sağlamıştır.
*   **Data Augmentation (Veri Artırımı):** Eğitim sırasında görüntülere rastgele döndürme (RandomRotation), parlaklık değişimi (ColorJitter) ve yatay çevirme (HorizontalFlip) uygulanmıştır. Bu yöntemler, modelin ezberlemesini (overfitting) zorlaştırmış ve daha iyi genelleme (generalization) yapabilmesine olanak tanımıştır.

---

## 2. Evrişim (Convolution) ve Backpropagation Mantığı

Derin öğrenme ağlarında "Convolution" (Evrişim), bir filtrenin (kernel) giriş görüntüsü üzerinde kaydırılarak özelliklerin (kenar, köşe vb.) çıkarılması işlemidir. 

**Örnek 5x5 Giriş Matrisi (I) ve 3x3 Kernel (K):**
```text
I (Giriş) =            K (Kernel) =
[1, 1, 1, 0, 0]        [1, 0, 1]
[0, 1, 1, 1, 0]        [0, 1, 0]
[0, 0, 1, 1, 1]        [1, 0, 1]
[0, 0, 1, 1, 0]
[0, 1, 1, 0, 0]
```

**Adım Adım Hesaplama (Stride=1, Padding=0):**
Filtre matrisin sol üst köşesine yerleştirilir ve karşılıklı elemanlar çarpılıp toplanır.
*   **Adım 1 (Sol Üst 3x3):**
    (1*1) + (1*0) + (1*1) + 
    (0*0) + (1*1) + (1*0) + 
    (0*1) + (0*0) + (1*1) = 1+0+1 + 0+1+0 + 0+0+1 = **4**
*   **Adım 2 (Bir sağa kaydırılır):**
    (1*1) + (1*0) + (0*1) + 
    (1*0) + (1*1) + (1*0) + 
    (0*1) + (1*0) + (1*1) = 1+0+0 + 0+1+0 + 0+0+1 = **3**
Bu işlem tüm matris üzerinde kaydırılarak 3x3'lük bir Çıkış (Feature Map) matrisi elde edilir.

**Backpropagation (Geri Yayılım) Mantığı:** 
İleri yönde (Forward Pass) yapılan bu işlemlerin sonucunda bir hata (Loss) hesaplanır. Backpropagation, zincir kuralı (chain rule) kullanılarak bu hatanın ağırlıklara (kernel içindeki değerlere) ne kadar bağlı olduğunu (gradyan) hesaplar ve optimizasyon algoritması (örn. Adam) ile bu ağırlıkları günceller.

---

## 3. Ağların Toplam Parametre Sayısı ve Bellek Yoğunluğu Analizi

Proje kapsamında 5 farklı mimari test edilmiştir: BaseCNN (Özel Tasarım), VGG16-BN, ResNet50, MobileNetV2 ve EfficientNetB0. 

*   **VGG16-BN (Hantal Model):** Yaklaşık **138 Milyon** parametreye sahiptir. Devasa boyutu nedeniyle eğitim süresi çok uzundur ve deneyler sırasında sıklıkla CUDA OutOfMemory (OOM) hatalarına sebep olmuştur. Bellek yoğunluğunu azaltmak için Batch Size'ı 32'ye kadar düşürmek gerekmiştir.
*   **ResNet50:** Yaklaşık **25 Milyon** parametre içerir. Residual bağlantılar sayesinde VGG'ye kıyasla daha derindir ancak parametre sayısı 5 kat daha azdır. Hız ve başarı dengesi çok iyidir.
*   **MobileNetV2 (Hafif Model):** Yalnızca **3.5 Milyon** parametre ile mobil cihazlar için optimize edilmiştir. "Depthwise Separable Convolutions" mekanizması kullanarak işlemci yükünü muazzam ölçüde düşürür.
*   **EfficientNetB0:** Yaklaşık **5 Milyon** parametre ile minimum bellek ayak izine (memory footprint) sahip olup, maksimum doğruluk sunar.

Kıyaslama: VGG16'nın bir epoch'u aynı donanımda (RTX 3060 Ti) dakikalar sürerken, MobileNetV2 ve EfficientNet saniyeler içinde tamamlanmıştır.

---

## 4. Deneysel Çalışmalar ve Hiperparametre Analizi

### Senaryo 1: Overfitting (Aşırı Öğrenme) Deneyi ve Çözümü
Veri seti boyutu kasıtlı olarak düşürülmüş ve modeller aşırı öğrenmeye zorlanmıştır.
*   **VGG16-BN (No-Reg vs L2 Reg):** Korumasız eğitimde (Dropout=0.0, L2=0) VGG16, eğitim verisini tamamen ezberlemiş (Train %98.0) ancak test başarısı düşük kalarak (Test %92.6) %5.4'lük bir overfitting boşluğu (gap) yaratmıştır. L2 Regularization (1e-4) ve Dropout (0.5) uygulandığında bu gap %4.3'e düşmüş ve test doğruluğu %94.1'e yükselerek genelleme yeteneği artmıştır.
*   **MobileNetV2 / EfficientNetB0 Direnci:** Bu modern mimariler, içerdikleri doğal düzenleyiciler (Stochastic Depth, BatchNorm vb.) ve düşük parametre sayıları nedeniyle, çok agresif koşullarda (örn. 0.005 LR ve %3 veri) bile aşırı öğrenmeye karşı büyük direnç göstermişlerdir. Hatta ekstra L2 ve Dropout uygulamak bu modellerde Underfitting'e (kapasite kısıtlanmasına) sebep olmuştur.

### Senaryo 2: Öğrenme Hızı (Learning Rate) Analizi
Farklı LR değerleri (0.1, 0.001, 0.0001) test edilmiştir:
*   **LR = 0.1:** VGG16 gibi modellerde gradyan patlamasına (Gradient Explosion) sebep olmuş, kayıp değeri (Loss) 60.000 seviyelerine çıkarak modelin çökmesine (%5 başarı) yol açmıştır.
*   **LR = 0.001:** Daha hafif modellerde (BaseCNN) başarılı olurken, çok derin ve parametreli VGG16 modelinde optimizasyon kararsızlıklarına yol açmış ve yakınsamayı geciktirmiştir.
*   **LR = 0.0001:** Devasa VGG16 modeli için en stabil ve derin minimumları bulan "Sweet Spot" olmuştur. Model daha küçük ama sağlam adımlarla çok daha yüksek doğruluğa (%93+) ulaşmıştır.

### Senaryo 3: Transfer Learning (Önceden Eğitilmiş Ağırlıklar)
*   **Training from Scratch (Sıfırdan Eğitim):** VGG16-BN'nin sıfırdan öğrenmesi oldukça hantal gerçekleşmiş, 5 epoch sonunda test başarısı %93.40 seviyelerinde kalmıştır.
*   **Fine-Tuning (Pretrained=True):** ImageNet ağırlıklarıyla başlatılan model, daha **ilk epoch'un sonunda %90'ın üzerine** fırlamış ve eğitim maliyetini (zaman ve enerji) devasa ölçüde düşürerek %98 civarı kesinlik sağlamıştır.

---

## 5. Performans Değerlendirmesi ve Hata Analizi

Doğruluk (Accuracy) oranının yanında, veri setindeki dengesizliklerin analiz edilebilmesi için şu metrikler incelenmiştir:

*   **Confusion Matrix:** Hangi levhaların daha çok karıştırıldığı matris üzerinden tespit edilmiştir. Özellikle "Hız Limiti (30)" ile "Hız Limiti (50)" ve "Dikkat (Üçgen Levhalar)" birbirleriyle sıkça karıştırılmıştır.
*   **Precision, Recall, F1-Score:** Nadir görülen trafik işaretleri sınıflarında recall oranlarının düştüğü gözlemlenmiştir. F1-Score metrikleri kullanılarak bu sınıflar özelinde modelin güvenilirliği tartılmıştır.
*   **Hata Analizi (Mühendislik Yorumu):** Modelin yanlış tahmin ettiği örnekler (Misclassified Images) görselleştirildiğinde temel hata sebeplerinin şunlar olduğu saptanmıştır:
    1.  **Düşük Aydınlatma (Karanlık/Gece Çekimleri):** Görüntü detaylarının kaybolması.
    2.  **Hareket Bulanıklığı (Motion Blur):** Kameranın veya aracın hareketinden kaynaklı piksellenme.
    3.  **Benzer Doku Geometrisi:** İç içe geçmiş yuvarlak ve üçgen hatların (örn. 100 km hız sınırı ile 120 km hız sınırı levhalarının çözünürlük düşüklüğünde aynı görünmesi) filtreleri yanıltması.

---

## 6. Sonuç ve Öz Değerlendirme

Bu projenin geliştirilme sürecinde hem yazılımsal hem de donanımsal önemli çıkarımlar yapılmıştır.

*   **En İdeal Mimari ve Parametre Seti:** Zaman-başarı maliyet eğrisi göz önüne alındığında, **ResNet50 ve EfficientNetB0**, en ideal performans/bellek oranını sağlamıştır. En uygun hiperparametre seti ise Adam Optimizer, LR=0.0001 ve hafif bir L2 regülarizasyon (1e-4) olarak belirlenmiştir.
*   **Karşılaşılan Zorluklar:** RTX 3060 Ti (8GB VRAM) donanımı kullanılmasına rağmen, özellikle VGG16 modelinde Adam Optimizer'ın parametre başına tuttuğu ekstra bellek (moment buffer vb.) nedeniyle "CUDA OutOfMemory" hataları yaşanmış, Batch Size kısılarak ve `gc.collect()` yapılarak aşılmıştır. Ayrıca depolama alanından ekran kartına veri transferindeki (CPU darboğazı) gecikmeler, `DataLoader` optimizasyonları ile giderilmiştir.
*   **Son Söz:** Model boyutu büyüdükçe performansın artacağı yanılgısı kırılmış; problemin doğasına uygun (MobileNet gibi) akıllı mimarilerin, kaba kuvvetten (VGG gibi) çok daha değerli olduğu mühendislik deneyleriyle kanıtlanmıştır.
