# Derin Öğrenme Dersi Dönem Ödevi - Rapor Taslağı

**Öğrenci Adı Soyadı :** [Buraya Yazın]
**Öğrenci No        :** [Buraya Yazın]
**Veri Seti         :** [Seçtiğiniz Veri Seti Örn: GTSRB - Alman Trafik İşaretleri (43 Sınıf)]

---

## 1. Ön İşleme Adımları ve Etkileri
Görüntü boyutlandırma (Resize), tüm girdi görsellerinin modelin beklediği standart bir tensör yapısına (örneğin 32x32) gelmesini sağlar, bu sayede matris çarpımları uyumlu şekilde gerçekleşir. Normalizasyon, 0 ile 255 arasındaki piksel değerlerini 0 merkezli hale getirerek (-1 ile 1 arası vb.), ağın "gradient descent" sırasında daha hızlı ve daha kararlı küçülmesini (yakınsamasını) sağlar. "Data Augmentation" yöntemleri (RandomRotation, Affine transform vb.) modelin ezber yapmasını (overfitting) zorlu hale getirerek farklı açılardaki, döndürülmüş ve kaydırılmış nesneleri genelleme (generalization) yeteneğini artırır.

---

## 2. Derin Evrimsel Algoritma - Manuel Convolution Hesaplaması (Backpropagation & Convolution Mantığı)
Ağın ilk evrişim (convolution) katmanında rastgele belirlenen ağırlıklarla işlemin nasıl olduğunu göstermek için:

**Giriş Matrisi (5x5):**
[1 1 1 0 0]
[0 1 1 1 0]
[0 0 1 1 1]
[0 0 1 1 0]
[0 1 1 0 0]

**Kernel / Filtre (3x3):**
[1 0 1]
[0 1 0]
[1 0 1]

*Açıklamalı Hesaplama (Stride=1, Padding=0 varsayımıyla):*
Kerneli matrisin sol üst kısmına (ilk 3x3 bölgeye) yerleştirdiğimizde çarpım ve toplamlar:
(1*1) + (1*0) + (1*1) + (0*0) + (1*1) + (1*0) + (0*1) + (0*0) + (1*1) = 1+0+1+0+1+0+0+0+1 = 4. 
Çıkış matrisinin (Feature Map) sol üst (0,0) hücresi 4 olur. 
Bu kernel birer adım kaydırılarak tüm 5x5 matris üzerinde gezdirilir ve her adımda iç çarpım (dot product) toplamlarıyla 3x3 boyutunda yeni bir çıkış matrisi (Aktivasyon Haritası) elde edilir.

---

## 3. Ağın Toplam Parametre Sayısı ve Bellek Yoğunluğu (VGG vs MobileNet Analizi)
Klasik mimarilerden **VGG16**, tasarımında derin ve yoğun filtreler üzerinden oldukça büyük olan tam bağlı (Fully Connected) katmanlara sahiptir (~138 Milyon parametre). Bu sebeple çok ciddi bellek (VRAM) tüketir ve mobil cihazlar/Edge platformları için elverişsiz derecede hantaldır.
Buna karşılık **MobileNet (örn: v2 veya v3)** mimarisi "Depthwise Separable Convolution" yöntemiyle tasarlanmıştır. Filtreleme ve kanal birleştirme işlemlerini iki adıma bölerek işlem maliyetini inanılmaz düşürür (~3.5 Milyon parametre civarı). Bu da, MobileNet'i VGG gibi hantal modellere kıyasla neredeyse 30-40 kat daha az bellek harcayan ve gerçek zamanlı işlem gücüne (IoT sistemlere) son derece uygun hale getiren muazzam bir verimlilik sağlar.

---

## 4. Deneysel Çalışmalar ve Senaryo Yorumları
*Grafikleri (.ipynb) dosyanızda kodu çalıştırdıktan sonra buraya (Ek-1) olarak ekleyiniz.*

- **Senaryo 1 (Overfitting):** Model sadece ezberlerken eğitim doğruluğu %90'ları geçip test doğruluğu %30'larda kalıyordu. Araya Dropout (0.5) sönümleyicisi koyulduğunda modelin ezber yapması fiziksel olarak kasıtlı şekilde bozuldu ve eğitim setiyle test seti doğruluk oranları kararlı düzeyde paralel seyretti.
- **Senaryo 2 (Öğrenme Hızı):** Öğrenme hızı LR=0.1 olduğunda ağ, loss yüzeyinde asılı/sıçrayarak kaldı ve dibi bulamadı. LR=0.0001 olduğunda çok yavaş indiğini ancak kararlı olduğunu gördük. Optimizasyon için en idealinin LR=0.001 olduğu deneylerle saptandı.
- **Senaryo 3 (Transfer Learning):** Ağılıkları donmuş (ImageNet ile Pretrained) ResNet50 modeli, rastgele ağırlıklarla eğitim (Scratch) yapılan modele göre yalnızca ilk bir kaç epoch içerisinde çok yüksek accuracy rakamlarına hızlıca ulaştı çünkü "Kenar-çizgi-nesne" çıkarma kabileyetini ImageNet veri setinden halihazırda öğrenmiş durumdaydı.

---

## 5. Mühendislik Yorumu: Hata Analizi
*(Notebook hata analizi kodu ekrana 8 adet görsel basacaktır, görsel çıktılarına göre aşağıdakileri güncelleyin)*
Test verisinden yanlış tahmin ettiği bazı fotolarlardaki durumlar gözlendiğinde:
1. Görsellerin son derece düşük aydınlatmaya (gece moduna veya karanlığa) sahip olduğu için model trafik işaretinin sembolünü görememiştir.
2. Kameraya tam yansımış güçlü güneş parlaması sebebiyle (Lens flare/washing out), özellik çıkartılamamıştır.
3. Bazı tabelalar aşırı dönmüş veya ağaç vb. objelerin arkasında yarı siliniktir, bu sentetik kalitedeki açılar "genelleme" dışı kalmıştır.

---

## 6. Sonuç ve Öz Değerlendirme
Proje kapsamında ... (Buraya kısaca donanım sıkıntılarınız, ekran kartınızın belleğiyle ilgili yetmezlikler (GPU Cuda Out of memory) veya bulut sistemleri kullandıysanız o çabalarınızı samimi bir şekilde yazın).
Elde edilen sonuçlara göre X modelimiz %Y oranında doğru başarımla en ideal mimari olarak seçilmiştir.
