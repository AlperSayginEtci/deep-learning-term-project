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
*   **Yeniden Boyutlandırma (Resize):** Görüntülerin tamamı model yapılarına göre yeniden boyutlandırılarak ağın giriş boyutları eşitlenmiştir.
*   **Normalizasyon:** Görüntü pikselleri normalize edilmiştir. Bu adım, gradyanların (gradients) çok büyümesini (patlamasını) veya sıfıra yaklaşmasını (vanishing) engelleyerek eğitim kararlılığını sağlamıştır.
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

## 3. Deneysel Çalışmalar: Modeller Üzerinden Hiperparametre Analizi

Bu bölümde proje zorunluluğu olan 5 farklı mimari üzerinden karşılaşılan sorunlar, uygulanan mühendislik çözümleri ve senaryo sonuçları (Overfitting, Learning Rate, Transfer Learning) incelenmiştir.

### 3.1. BaseCNN (Özel Tasarım Ağ)
**Model Tanıtımı:** Projenin temelini oluşturan, birkaç evrişim ve havuzlama (pooling) katmanından oluşan basit bir mimaridir. Yaklaşık 1-2 Milyon parametreye sahiptir.
**Yaşanan Sorunlar ve Çözümler:** Basit yapısı nedeniyle çok karmaşık trafik levhalarında (özellikle gece çekimleri) ayırt ediciliği düşük kalmıştır. Çözüm olarak Batch Normalization eklenerek eğitim kararlılığı ve gradyan akışı artırılmıştır.
*   **Senaryo 1 (Overfitting):** Kapasitesi düşük olduğu için devasa bir overfit yaşanmamış, ancak L2 Regularization ile test başarısı stabilize edilerek aradaki fark (gap) dengelenmiştir.
*   **Senaryo 2 (Öğrenme Hızı):** LR=0.001 değeri bu hafif model için en ideal yakınsama (convergence) hızını sağlamıştır.
*   **Senaryo 3 (Transfer Learning):** Bu model sıfırdan tasarlandığı için ImageNet ağırlıkları bulunmamaktadır. Testler sıfırdan eğitim ile gerçekleştirilmiştir.

### 3.2. VGG16-BN (Hantal Model)
**Model Tanıtımı:** Yaklaşık **138 Milyon** parametreye sahiptir. Devasa boyutu nedeniyle eğitim süresi çok uzundur ve bellek yoğunluğu en yüksek modeldir.
**Yaşanan Sorunlar ve Çözümler:** Deneyler sırasında uzun süren hesaplamalar ve sürekli **CUDA OutOfMemory (OOM)** hataları yaşanmıştır. Çözüm olarak bellek yoğunluğunu azaltmak için **Batch Size 64'ten 32'ye** düşürülmüş ve kod aralarında `gc.collect()`, `torch.cuda.empty_cache()` ile manuel bellek temizliği yapılmıştır.
**Kullanılan Hiperparametreler:** Optimizer: Adam, LR: 0.0001, Batch Size: 32.
*   **Senaryo 1 (Overfitting):** Korumasız (No-Reg) eğitimde model eğitim verisini ezberlemiş (Train %99.5) ve %3.6'lık bir overfitting boşluğu yaratmıştır. Dropout(0.5) ve L2(1e-4) uygulandığında bu gap daralmış ve test doğruluğu yükselerek modelin genelleme yeteneği artırılmıştır.
*   **Senaryo 2 (Öğrenme Hızı):** Devasa bir model olduğu için LR=0.1 hızında gradyanlar patlamış (Loss: 60000+), LR=0.001'de ise eğitim çok yavaş kalmış ve kararsızlaşmıştır. En iyi stabil sonucu daha küçük adımlarla ilerleyen LR=0.0001 vermiştir.
*   **Senaryo 3 (Transfer Learning):** Sıfırdan eğitimde 5 epoch'ta test başarısı %93 civarlarında seyrederken, Pretrained (hazır ağırlık) kullanıldığında ilk epoch'tan itibaren %90'ın üzerine fırlamış ve eğitim maliyeti büyük ölçüde düşmüştür.

### 3.3. ResNet50
**Model Tanıtımı:** Yaklaşık **25 Milyon** parametre içerir. Residual bağlantılar (Skip Connections) sayesinde VGG'ye kıyasla daha derindir ancak parametre sayısı 5 kat daha azdır. Hız ve başarı dengesi çok iyidir.
**Yaşanan Sorunlar ve Çözümler:** VGG'ye kıyasla daha hızlı eğitilmiş ve bellek yönetimi daha kolay olmuştur. 
*   **Senaryolar Genel Sonucu:** Residual yapısı ve Batch Normalization sayesinde aşırı öğrenmeye (overfitting) VGG kadar meyilli olmamıştır. Öğrenme hızı testlerinde 0.001 seviyesini tolere edebilmiştir. Transfer Learning aşamasında projenin en yüksek doğruluk (Accuracy) oranlarına ulaşan modellerinden biri olmuştur.

### 3.4. MobileNetV2 (Hafif Model)
**Model Tanıtımı:** Yalnızca **3.5 Milyon** parametre ile mobil cihazlar için optimize edilmiştir. "Depthwise Separable Convolutions" mekanizması kullanarak işlemci yükünü muazzam ölçüde düşürür.
**Yaşanan Sorunlar ve Çözümler:** Senaryo 1'de modelin parametre sayısı çok az ve mimarisi çok verimli olduğu için, standart denemelerde bir türlü aşırı öğrenmeye (overfit) zorlanamamıştır. Çözüm olarak Data Augmentation kapatılmış, **veri seti %3'e düşürülmüş** ve LR=0.005 gibi agresif bir hız verilerek modelin kısıtlı verileri "ezberlemesi" sağlanmıştır.
*   **Senaryo 1 (Overfitting):** Yukarıdaki "Nükleer Seçenek" ile doğal direnci kırılarak No-Reg durumunda overfit ettirilmiştir. S1B'de uygulanan yüksek L2(1e-2) cezası ile bu ezberleme eğilimi net bir şekilde baskılanmış ve grafiklerdeki uçurum sergilenmiştir.
*   **Senaryo 2 & 3:** Çok hafif olduğu için LR değişimlerine hızlı tepki vermiş ve saniyeler içinde tüm iterasyonları tamamlamıştır.

### 3.5. EfficientNetB0
**Model Tanıtımı:** Yaklaşık **5 Milyon** parametre ile minimum bellek ayak izine (memory footprint) sahip olup, maksimum doğruluk sunar. İçerisinde doğal regülarizasyon mekanizmaları (Stochastic Depth, Swish vb.) barındırır.
**Yaşanan Sorunlar ve Çözümler:** Senaryo 1'de modele dışarıdan ekstra L2 cezası (1e-2) ve Dropout uygulandığında, modelin test başarısı düşmüş ve Underfitting (öğrenme kapasitesinin kısıtlanması) yaşanmıştır. Bunun sebebi mimarinin halihazırda güçlü bir düzene sokulmuş olmasıdır.
*   **Senaryo 1 (Overfitting):** No-Reg (S1A) durumunda Train %96.5, Test %95.7 ile mükemmel bir genelleme sağlamıştır. Klasik modellere eklenen regülarizasyonların, modern EfficientNet mimarisinde kapasite daralttığı bilimsel olarak kanıtlanmıştır.
*   **Senaryo 2 & 3:** Proje genelinde en hızlı eğitim süreleri ve en düşük kayıp (Loss) değerleri ile en tatmin edici sonuçları vermiştir.

---

## 4. Performans Değerlendirmesi ve Hata Analizi

Doğruluk (Accuracy) oranının yanında, veri setindeki dengesizliklerin analiz edilebilmesi için şu metrikler incelenmiştir:

*   **Confusion Matrix:** Hangi levhaların daha çok karıştırıldığı karmaşıklık matrisi üzerinden tespit edilmiştir. Özellikle "Hız Limiti (30)" ile "Hız Limiti (50)" ve "Dikkat (Üçgen Levhalar)" birbirleriyle sıkça karıştırılmıştır. *(Not: Modelin test aşamasında ürettiği confusion matrix görseli kod çıktılarıyla birlikte sunulmuştur.)*
*   **Precision, Recall, F1-Score:** Nadir görülen trafik işaretleri sınıflarında recall oranlarının düştüğü gözlemlenmiştir. F1-Score metrikleri kullanılarak bu sınıflar özelinde modelin güvenilirliği tartılmıştır.
*   **Hata Analizi (Mühendislik Yorumu):** Modelin yanlış tahmin ettiği görseller incelendiğinde temel hata sebeplerinin şunlar olduğu saptanmıştır:
    1.  **Düşük Aydınlatma (Karanlık/Gece Çekimleri):** Görüntü detaylarının kaybolması modelin hata oranını artırmıştır.
    2.  **Hareket Bulanıklığı (Motion Blur):** Kameranın veya aracın hareketinden kaynaklı piksellenmeler tahmin başarısını düşürmüştür.
    3.  **Benzer Doku Geometrisi:** İç içe geçmiş yuvarlak ve üçgen hatların çözünürlük düşüklüğünde aynı görünmesi filtreleri yanıltmıştır.

---

## 5. Sonuç ve Öz Değerlendirme

Bu projenin geliştirilme sürecinde hem yazılımsal hem de donanımsal önemli çıkarımlar yapılmıştır.

*   **En İdeal Mimari ve Parametre Seti:** Zaman-başarı maliyet eğrisi göz önüne alındığında, **ResNet50 ve EfficientNetB0**, projedeki en ideal performans/bellek oranını sağlamıştır. VGG16 gibi hantal modeller yüksek doğruluk verse de maliyetleri ödev kapsamında pratik bulunmamıştır. En uygun hiperparametre seti ise Adam Optimizer, LR=0.0001 ve hafif bir L2 regülarizasyon (1e-4) olarak belirlenmiştir.
*   **Karşılaşılan Zorluklar:** RTX 3060 Ti donanımı kullanılmasına rağmen VGG16 modelinin ağırlıkları nedeniyle yaşanan VRAM tıkanıklıkları (OOM), bellek yönetimi pratiği kazandırmıştır. Ayrıca modellerin mimari karakteristiğinin (MobileNet'in overfit olmaması gibi) dışarıdan uygulanan standart tekniklere (Dropout) verdiği tepkilerin farklılığı gözlemlenmiştir.
*   **Son Söz:** Model boyutu büyüdükçe performansın doğrusal artacağı yanılgısı kırılmış; problemin doğasına uygun akıllı mimarilerin, kaba kuvvetten çok daha değerli olduğu deneylerle kanıtlanmıştır.
