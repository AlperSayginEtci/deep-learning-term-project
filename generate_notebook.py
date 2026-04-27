import json

def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.12.9"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_md(text):
        nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().split("\n")]})

    def add_code(text):
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip().split("\n")]})

    add_md("""# Derin Öğrenme Dersi Dönem Ödevi (DL_S26)
**Hazırlayan:** [Adınız] [Soyadınız]  
**Öğrenci No:** [Numaranız]  
""")

    add_md("## 1. Kütüphaneler, Veri Ön İşleme (Preprocessing) ve Data Augmentation")
    add_code("""import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Cihaz ayarı (GPU varsa kullanılır)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Kullanılan Cihaz: {device}')

# Veri seti yolları (Klasör adlarını Kaggle dizinine göre güncelledik)
train_dir = 'archive/Train' 
test_csv = 'archive/Test.csv'
root_dir = 'archive'

# Sınıf sayısını veri setine göre güncelleyeceğiz. Projede GTSRB olduğunu varsayarak 43 diyebiliriz.
num_classes = 43""")

    add_code("""# Veri Ön İşleme ve Data Augmentation (Yönerge Madde: Ön İşleme Adımları)
# 1. Boyutlandırma (Resize): Tüm resimleri standart modele uygun hale getirir.
# 2. Normalizasyon: Eğitim kararlılığını artırır (değerleri 0 merkezli yapar).
# 3. Data Augmentation: Döndürme, kaydırma vb. ile overfitti engeller.

train_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.RandomRotation(15), # Veriyi çoğaltarak Overfitti önler
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Klasörleri okuyup DataLoader oluşturuyoruz
try:
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    
    # Test seti için özel Dataset sınıfı (Test klasöründe alt klasörler olmadığı için)
    class GTSRBTestDataset(Dataset):
        def __init__(self, csv_file, root_dir, class_to_idx, transform=None):
            self.annotations = pd.read_csv(csv_file)
            self.root_dir = root_dir
            self.class_to_idx = class_to_idx
            self.transform = transform

        def __len__(self):
            return len(self.annotations)

        def __getitem__(self, index):
            # Path kolonu 7. indeks (Test/00000.png)
            img_path = os.path.join(self.root_dir, self.annotations.iloc[index, 7])
            image = Image.open(img_path).convert("RGB")
            # ClassId kolonu 6. indeks
            real_class = str(int(self.annotations.iloc[index, 6]))
            y_label = torch.tensor(self.class_to_idx[real_class])
            if self.transform:
                image = self.transform(image)
            return (image, y_label)
            
    test_dataset = GTSRBTestDataset(csv_file=test_csv, root_dir=root_dir, class_to_idx=train_dataset.class_to_idx, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    print(f"Toplam Sınıf: {num_classes}, Train Adet: {len(train_dataset)}, Test Adet: {len(test_dataset)}")
except Exception as e:
    print("Veri Seti Bulunamadı! 'archive' klasörünün doğru yerde olduğuna emin olun.", e)
    # Kodun hata vermeden incelenebilmesi için mock data
    print("Test amaçlı dummy veriler oluşturulacak.")
    class_names = [str(i) for i in range(num_classes)]""")

    add_md("## 2. Eğitim ve Değerlendirme Fonksiyonları (Genel Şablon)")
    add_code("""# -----------------------------------------------------
# GENEL EĞİTİM VE TEST DÖNGÜSÜ (Ödevdeki Senaryolar İçin)
# -----------------------------------------------------

def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=5):
    history = {'loss': [], 'acc': [], 'val_loss': [], 'val_acc': []}
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        history['loss'].append(epoch_loss)
        history['acc'].append(epoch_acc)
        
        val_loss = 0.0
        val_correct, val_total = 0, 0
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            val_loss = val_loss / len(val_loader)
            val_acc = 100 * val_correct / val_total
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {epoch_loss:.4f}, Train Acc: %{epoch_acc:.2f} | Val Loss: {val_loss:.4f}, Val Acc: %{val_acc:.2f}")
        else:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}, Acc: %{epoch_acc:.2f}")
            
    return history

def plot_history(histories, title="Öğrenme Hızı Analizi"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss grafiği
    for label, hist in histories.items():
        ax1.plot(hist['loss'], label=f"{label} Train Loss", linestyle='-')
        if 'val_loss' in hist and len(hist['val_loss']) > 0:
            ax1.plot(hist['val_loss'], label=f"{label} Val Loss", linestyle='--')
    ax1.set_title(f"{title} - Kayıp (Loss)")
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy grafiği
    for label, hist in histories.items():
        ax2.plot(hist['acc'], label=f"{label} Train Acc", linestyle='-')
        if 'val_acc' in hist and len(hist['val_acc']) > 0:
            ax2.plot(hist['val_acc'], label=f"{label} Val Acc", linestyle='--')
    ax2.set_title(f"{title} - Doğruluk (Accuracy)")
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()""")

    add_md("## 3. Modelleme ve Çeşitlilik (En Az 5 Farklı Model Kurulumu)")
    add_md("Yönerge gereği projede BaseCNN'in yanı sıra VGG16_BN, ResNet50, MobileNetV2 ve EfficientNetB0 eklenecektir.")
    add_code("""# Sınıf yapıları
class BaseCNN(nn.Module):
    def __init__(self, num_classes=43, use_dropout=False):
        super(BaseCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 16 * 16, 512)
        self.dropout = nn.Dropout(0.5) if use_dropout else nn.Identity()
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def get_vgg16_bn(num_classes):
    model = models.vgg16_bn(pretrained=False)
    # Sınıflandırıcı kısmını proje verimize göre değiştiriyoruz
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    return model

def get_resnet50(num_classes, pretrained=False):
    model = models.resnet50(pretrained=pretrained)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def get_mobilenet(num_classes):
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def get_efficientnet(num_classes):
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model""")

    add_md("## 4. Senaryo 1: Overfitting Deneyi (Dropout Kullanımı)")
    add_code("""# Dropout OLMADAN (Aşırı ezberleme potansiyeli)
print("-- Model: Dropout KAPALI --")
model_overfit = BaseCNN(use_dropout=False).to(device)
optimizer = optim.Adam(model_overfit.parameters(), lr=0.001)
history_overfit = train_model(model_overfit, train_loader, test_loader, nn.CrossEntropyLoss(), optimizer, device, epochs=5)

# Dropout AKTİF (Regularization - Ödev Şartı)
print("\\n-- Model: Dropout AÇIK (Overfit Çözümü) --")
model_dropout = BaseCNN(use_dropout=True).to(device)
optimizer_drop = optim.Adam(model_dropout.parameters(), lr=0.001)
history_dropout = train_model(model_dropout, train_loader, test_loader, nn.CrossEntropyLoss(), optimizer_drop, device, epochs=5)

# Grafikleri Çizdir
plot_history({'Dropout Kapalı': history_overfit, 'Dropout Açık': history_dropout}, title="Overfitting Analizi: Dropout Etkisi")""")

    add_md("## 5. Senaryo 2: Öğrenme Hızı (Learning Rate) Analizi")
    add_code("""learning_rates = [0.1, 0.001, 0.0001]
lr_histories = {}

for lr in learning_rates:
    print(f"\\n--- LR={lr} Deneniyor ---")
    model_lr = BaseCNN(use_dropout=True).to(device)
    opt = optim.Adam(model_lr.parameters(), lr=lr)
    hist = train_model(model_lr, train_loader, test_loader, nn.CrossEntropyLoss(), opt, device, epochs=3)
    lr_histories[f"LR={lr}"] = hist

plot_history(lr_histories, "Farklı LR Değerlerinin Kayıp (Loss) Azalmasına Etkisi")
""")

    add_md("## 6. Senaryo 3: Transfer Learning (Pre-trained vs Scratch)")
    add_code("""# ResNet50 Sıfırdan Eğitim (Scratch)
print("ResNet50 (Scratch) Mimarisi Hazırlanıyor...")
resnet_scratch = get_resnet50(num_classes, pretrained=False).to(device)

# ResNet50 Transfer Learning (ImageNet Ağırlıklarıyla)
print("ResNet50 (Pretrained - Fine tuning) Hazırlanıyor...")
resnet_pretrained = get_resnet50(num_classes, pretrained=True).to(device)

# Burada iki modeli çalıştırıp Loss eğrisinde Pretrained'in çok daha hızlı yakınsadığını gözlemleyeceğiz.
hist_scratch = train_model(resnet_scratch, train_loader, test_loader, nn.CrossEntropyLoss(), optim.Adam(resnet_scratch.parameters(), lr=0.001), device, epochs=5)
hist_pretrained = train_model(resnet_pretrained, train_loader, test_loader, nn.CrossEntropyLoss(), optim.Adam(resnet_pretrained.parameters(), lr=0.001), device, epochs=5)

# Grafikleri Çizdir
plot_history({'Scratch': hist_scratch, 'Pretrained': hist_pretrained}, title="Transfer Learning: Öğrenme Hızı Karşılaştırması")
""")

    add_md("## 7. Performans ve Hata Analizi (Confusion Matrix, F1-Score, Yanlış Görseller)")
    add_code("""def evaluate_and_error_analysis(model, test_loader, device, class_names):
    model.eval()
    y_true = []
    y_pred = []
    wrong_images = []
    wrong_labels = []
    wrong_preds = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            
            # Yanlış tahminleri yakalayalım (Hata Analizi İçin)
            for i in range(len(labels)):
                if predicted[i] != labels[i] and len(wrong_images) < 8:
                    # Görüntüyü CPU'ya alıp tensor halinden çıkartalım
                    img = images[i].cpu().numpy().transpose((1, 2, 0))
                    # Normalizasyonu tersine çevir
                    img = img * 0.5 + 0.5 
                    wrong_images.append(img)
                    wrong_labels.append(labels[i].item())
                    wrong_preds.append(predicted[i].item())

    # Slaytlarda istenen Metrikler
    print("\\n--- SINIFLANDIRMA RAPORU (Precision, Recall, F1-Score) ---")
    print(classification_report(y_true, y_pred))
    
    # Karmaşıklık Matrisi
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=False, cmap='Blues')
    plt.title('Karmaşıklık Matrisi (Confusion Matrix)')
    plt.xlabel('Tahmin Edilen')
    plt.ylabel('Gerçek Sınıf')
    plt.show()

    # HATA ANALİZİ: Yanlış Tahmin Edilen 8 Görsel (Mühendislik Yorumu İçin)
    if len(wrong_images) > 0:
        print("\\n--- HATA ANALİZİ (MÜHENDİSLİK YORUMU ALANI) ---")
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        for idx, ax in enumerate(axes.flatten()):
            if idx < len(wrong_images):
                ax.imshow(np.clip(wrong_images[idx], 0, 1))
                ax.set_title(f"Gerçek: Sınıf {wrong_labels[idx]}\\nTahmin: Sınıf {wrong_preds[idx]}", color="red")
                ax.axis('off')
        plt.tight_layout()
        plt.show()

    # Modelin doğruluğunu (Accuracy) geri döndür
    from sklearn.metrics import accuracy_score
    return accuracy_score(y_true, y_pred) * 100

# Değerlendirme Çalıştırması (Model Önceden eğitildiğinde çalıştırılmalıdır)
# evaluate_and_error_analysis(model_dropout, test_loader, device, class_names)""")

    add_md("## 8. Ekstra: Toplu Model Karşılaştırması (5 Model)\nBu hücre, tanımlanan 5 modelin hepsini tek döngüde çalıştırarak anında bir karşılaştırma tablosu çıkartır.")
    add_code("""# == TÜM MODELLERİN OTOMATİK EĞİTİMİ VE KARŞILAŞTIRILMASI ==
# (Bu hücre daha önce eğitilen modelleri tekrar eğitmez, sadece VGG16_BN, MobileNetV2 ve EfficientNetB0 modellerini eğitip hepsini kıyaslar)

models_to_train = {
    'VGG16_BN': get_vgg16_bn(num_classes).to(device),
    'MobileNetV2': get_mobilenet(num_classes).to(device),
    'EfficientNetB0': get_efficientnet(num_classes).to(device)
}

pre_trained_models = {
    'BaseCNN': model_dropout,              # Senaryo 1'de eğitilen dropout'lu model
    'ResNet50 (Scratch)': resnet_scratch   # Senaryo 3'te sıfırdan eğitilen ResNet50
}

model_test_accuracies = {}

# 1. Sadece Yeni Eklenen Modelleri Eğit
for model_name, m in models_to_train.items():
    print(f'\\n>> {model_name} Modeli Eğitiliyor...')
    opt = optim.Adam(m.parameters(), lr=0.001)
    
    # Tüm modellerle eşit kıyaslama yapabilmek için epochs=5 olarak ayarlanmıştır.
    train_model(m, train_loader, test_loader, nn.CrossEntropyLoss(), opt, device, epochs=5)

# 2. Tüm Modelleri Birleştir ve Test Doğruluklarını Ölç
all_models = {**pre_trained_models, **models_to_train}

print('\\n>> Tüm modellerin detaylı performans ve hata analizleri yapılıyor...')
for model_name, m in all_models.items():
    print(f'\\n======================================================')
    print(f'>>> {model_name} MODELİ İÇİN DETAYLI ANALİZ')
    print(f'======================================================')
    
    # 7. Hücrede yazdığımız fonksiyonu her bir model için çağırıyoruz
    # Bu sayede hem Classification Report, hem Confusion Matrix, hem de Yanlış Görseller basılacak
    acc = evaluate_and_error_analysis(m, test_loader, device, class_names)
    model_test_accuracies[model_name] = acc

print('\\n======================================================')
print('TÜM MODELLERİN KARŞILAŞTIRMALI ÖZET SONUÇ TABLOSU')
print('======================================================')
for model_name, acc in model_test_accuracies.items():
    print(f'{model_name:18s} | Doğruluk (Accuracy) : %{acc:.2f}')
print('======================================================')""")

    add_md("## Son Açıklama\nProjeyi .txt (Notepad) formatında dışarı aktarmak için Jupyter Notebook File > Download as > Python (.py) veya metin belgesine tüm hücreleri kopyalayabilirsiniz.")

    import os
    with open(r'c:\\Users\\teknogenetik\\Desktop\\DLÖdev\\Odev_Sifirdan.ipynb', 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Notebook başarıyla oluşturuldu!")

if __name__ == '__main__':
    create_notebook()
