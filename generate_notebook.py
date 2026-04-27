import json
NB = r"c:\Users\teknogenetik\Desktop\DLÖdev\Odev_Sifirdan.ipynb"
def md(t): return {"cell_type":"markdown","metadata":{},"source":[t]}
def code(t): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[t]}
cells=[]

# BAŞLIK
cells.append(md("# Derin Öğrenme Dönem Ödevi\n**Öğrenci:** [Ad Soyad] | **No:** [Numara] | **Veri Seti:** GTSRB (43 Sınıf)"))

# 1. SETUP
cells.append(md("## 1. Kurulum ve Veri Yükleme"))
cells.append(code("""import torch, torch.nn as nn, torch.optim as optim
import torchvision.transforms as T
from torchvision import datasets, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt, numpy as np, seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Cihaz: {device}')
NUM_CLASSES = 43
# 64x64 – AlexNet ve tüm modeller için yeterli
IMG_SIZE    = 64

# RTX 3060 Ti – Per-model epoch ayarları (VGG yavaş olduğu için az tutuldu)
MODEL_EPOCHS = {
    'AlexNet'       : {'s1':15, 's2':7, 's3':10},
    'VGG16-BN'      : {'s1': 8, 's2':5, 's3': 5},
    'ResNet50'      : {'s1':12, 's2':7, 's3':10},
    'MobileNetV2'   : {'s1':15, 's2':7, 's3':10},
    'EfficientNetB0': {'s1':12, 's2':7, 's3':10},
}"""))

cells.append(code("""train_tf = T.Compose([T.Resize((IMG_SIZE,IMG_SIZE)), T.RandomRotation(15),
                      T.RandomAffine(0,translate=(0.1,0.1)),
                      T.ToTensor(), T.Normalize((.5,.5,.5),(.5,.5,.5))])
test_tf  = T.Compose([T.Resize((IMG_SIZE,IMG_SIZE)),
                      T.ToTensor(), T.Normalize((.5,.5,.5),(.5,.5,.5))])
try:
    train_ds = datasets.ImageFolder('Train', transform=train_tf)
    test_ds  = datasets.ImageFolder('Test',  transform=test_tf)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=2)
    NUM_CLASSES  = len(train_ds.classes)
    print(f'Train:{len(train_ds)} Test:{len(test_ds)} Sınıf:{NUM_CLASSES}')
except Exception as e:
    print('Veri yüklenemedi:', e)"""))

# 2. YARDIMCI FONKSİYONLAR
cells.append(md("## 2. Yardımcı Fonksiyonlar"))
cells.append(code("""# --- Temel eğitim (S2 ve S3 için) ---
def train_model(model, loader, crit, opt, epochs):
    h={'loss':[],'acc':[]}
    for ep in range(epochs):
        model.train(); rl,corr,tot=0,0,0
        for imgs,lbls in loader:
            imgs,lbls=imgs.to(device),lbls.to(device)
            opt.zero_grad(); out=model(imgs); loss=crit(out,lbls)
            loss.backward(); opt.step()
            rl+=loss.item(); _,p=torch.max(out,1)
            tot+=lbls.size(0); corr+=(p==lbls).sum().item()
        h['loss'].append(rl/len(loader)); h['acc'].append(100*corr/tot)
        print(f'  Ep[{ep+1}/{epochs}] Loss:{rl/len(loader):.4f} Acc:%{100*corr/tot:.1f}')
    return h

# --- S1 için: her epoch sonunda test'i de hesapla ---
def train_with_val(model, tr_loader, te_loader, crit, opt, epochs):
    h={'loss':[],'train_acc':[],'test_acc':[]}
    for ep in range(epochs):
        model.train(); rl,corr,tot=0,0,0
        for imgs,lbls in tr_loader:
            imgs,lbls=imgs.to(device),lbls.to(device)
            opt.zero_grad(); out=model(imgs); loss=crit(out,lbls)
            loss.backward(); opt.step()
            rl+=loss.item(); _,p=torch.max(out,1)
            tot+=lbls.size(0); corr+=(p==lbls).sum().item()
        tr_acc=100*corr/tot
        model.eval(); c2,t2=0,0
        with torch.no_grad():
            for imgs,lbls in te_loader:
                imgs,lbls=imgs.to(device),lbls.to(device)
                _,p=torch.max(model(imgs),1); t2+=lbls.size(0); c2+=(p==lbls).sum().item()
        te_acc=100*c2/t2
        h['loss'].append(rl/len(tr_loader)); h['train_acc'].append(tr_acc); h['test_acc'].append(te_acc)
        print(f'  Ep[{ep+1}/{epochs}] Loss:{rl/len(tr_loader):.4f} Train:%{tr_acc:.1f} Test:%{te_acc:.1f}')
    return h

def get_acc(model, loader):
    model.eval(); c,t=0,0
    with torch.no_grad():
        for imgs,lbls in loader:
            imgs,lbls=imgs.to(device),lbls.to(device)
            _,p=torch.max(model(imgs),1); t+=lbls.size(0); c+=(p==lbls).sum().item()
    return 100*c/t"""))

cells.append(code("""# --- Senaryo bazlı görselleştirme ---

def plot_s1(h_noreg, h_reg, name):
    \"\"\"S1: Train vs Test Accuracy – Overfitting Görselleştirmesi\"\"\"
    fig,ax=plt.subplots(1,2,figsize=(13,4))
    for i,(h,title) in enumerate([(h_noreg,'Regularization YOK (Overfitting)'),(h_reg,'Regularization VAR')]):
        ax[i].plot(h['train_acc'],marker='o',label='Train Acc')
        ax[i].plot(h['test_acc'], marker='s',label='Test Acc')
        ax[i].set_title(f'{name} – {title}'); ax[i].set_xlabel('Epoch'); ax[i].set_ylabel('Accuracy (%)')
        ax[i].legend(); ax[i].grid()
    plt.tight_layout(); plt.show()

def plot_s2(histories, name):
    \"\"\"S2: Loss eğrisi – LR karşılaştırması\"\"\"
    fig,ax=plt.subplots(1,2,figsize=(13,4))
    for lbl,h in histories.items():
        ax[0].plot(h['loss'],  label=lbl)
        ax[1].plot(h['acc'],   label=lbl)
    ax[0].set_title(f'{name} S2 – Loss'); ax[0].set_xlabel('Epoch'); ax[0].legend(); ax[0].grid()
    ax[1].set_title(f'{name} S2 – Accuracy'); ax[1].set_xlabel('Epoch'); ax[1].legend(); ax[1].grid()
    plt.tight_layout(); plt.show()

def plot_s3(h_pt, h_sc, name):
    \"\"\"S3: Pretrained vs Scratch – Loss ve Accuracy\"\"\"
    fig,ax=plt.subplots(1,2,figsize=(13,4))
    for h,lbl in [(h_pt,'Pretrained'),(h_sc,'Scratch')]:
        ax[0].plot(h['loss'], marker='o', label=lbl)
        ax[1].plot(h['acc'],  marker='s', label=lbl)
    ax[0].set_title(f'{name} S3 – Loss'); ax[0].set_xlabel('Epoch'); ax[0].legend(); ax[0].grid()
    ax[1].set_title(f'{name} S3 – Accuracy'); ax[1].set_xlabel('Epoch'); ax[1].legend(); ax[1].grid()
    plt.tight_layout(); plt.show()

def final_eval(model, loader, name):
    \"\"\"FINAL: Confusion Matrix + F1/Precision/Recall + Hata Analizi\"\"\"
    model.eval(); yt,yp,imgs_e,lt_e,lp_e=[],[],[],[],[]
    with torch.no_grad():
        for imgs,lbls in loader:
            imgs,lbls=imgs.to(device),lbls.to(device)
            _,p=torch.max(model(imgs),1)
            yt.extend(lbls.cpu().numpy()); yp.extend(p.cpu().numpy())
            for i in range(len(lbls)):
                if p[i]!=lbls[i] and len(imgs_e)<8:
                    im=imgs[i].cpu().numpy().transpose(1,2,0)*0.5+0.5
                    imgs_e.append(im); lt_e.append(lbls[i].item()); lp_e.append(p[i].item())
    print(f'\\n=== {name} – Final Performans ===')
    print(classification_report(yt,yp,zero_division=0))
    cm=confusion_matrix(yt,yp)
    plt.figure(figsize=(9,7)); sns.heatmap(cm,annot=False,cmap='Blues')
    plt.title(f'{name} – Confusion Matrix'); plt.xlabel('Tahmin'); plt.ylabel('Gerçek'); plt.show()
    if imgs_e:
        fig,axes=plt.subplots(2,4,figsize=(14,6))
        for idx,ax in enumerate(axes.flatten()):
            if idx<len(imgs_e):
                ax.imshow(np.clip(imgs_e[idx],0,1))
                ax.set_title(f'G:{lt_e[idx]} T:{lp_e[idx]}',color='red',fontsize=8); ax.axis('off')
        plt.suptitle(f'{name} – Hata Analizi (Yanlış Tahminler)'); plt.tight_layout(); plt.show()"""))

# 3. MODEL TANIMLARI
cells.append(md("## 3. Model Tanımları (5 Model)\n> AlexNet (2012), VGG16-BN, ResNet50, MobileNetV2, EfficientNetB0"))
cells.append(code("""def make_alexnet(n, pretrained=False):
    m=models.alexnet(pretrained=pretrained)
    m.classifier[6]=nn.Linear(m.classifier[6].in_features, n)
    return m

def make_vgg(n, pretrained=False):
    m=models.vgg16_bn(pretrained=pretrained)
    m.classifier[6]=nn.Linear(m.classifier[6].in_features, n)
    return m

def make_resnet(n, pretrained=False):
    m=models.resnet50(pretrained=pretrained)
    m.fc=nn.Linear(m.fc.in_features, n)
    return m

def make_mobilenet(n, pretrained=False):
    m=models.mobilenet_v2(pretrained=pretrained)
    m.classifier[1]=nn.Linear(m.classifier[1].in_features, n)
    return m

def make_efficientnet(n, pretrained=False):
    m=models.efficientnet_b0(pretrained=pretrained)
    m.classifier[1]=nn.Linear(m.classifier[1].in_features, n)
    return m

# Parametre sayısı özeti
for name,fn in [('AlexNet',make_alexnet),('VGG16-BN',make_vgg),
                ('ResNet50',make_resnet),('MobileNetV2',make_mobilenet),('EfficientNetB0',make_efficientnet)]:
    p=sum(x.numel() for x in fn(NUM_CLASSES).parameters())
    print(f'{name:15s}: {p/1e6:.1f}M parametre')"""))

# Senaryo şablonunu her model için üret
MODELS=[
    ('AlexNet',      'alexnet',   'make_alexnet'),
    ('VGG16-BN',     'vgg',       'make_vgg'),
    ('ResNet50',     'res',       'make_resnet'),
    ('MobileNetV2',  'mob',       'make_mobilenet'),
    ('EfficientNetB0','eff',      'make_efficientnet'),
]


for model_name, prefix, factory in MODELS:
    cells.append(md(f"---\n## Model: {model_name}"))

    # S1
    cells.append(md(f"### Senaryo 1 – Overfitting vs Regularization ({model_name})"))
    cells.append(code(f"""crit=nn.CrossEntropyLoss()

# S1A – Regularization YOK
print('--- {model_name} No-Reg ---')
{prefix}_noreg={factory}(NUM_CLASSES,pretrained=False).to(device)
opt_nr=optim.Adam({prefix}_noreg.parameters(),lr=0.001)
h_{prefix}_nr=train_with_val({prefix}_noreg,train_loader,test_loader,crit,opt_nr,MODEL_EPOCHS['{model_name}']['s1'])

# S1B – L2 Regularization (weight_decay=1e-4)
print('--- {model_name} L2 Reg ---')
{prefix}_reg={factory}(NUM_CLASSES,pretrained=False).to(device)
opt_r=optim.Adam({prefix}_reg.parameters(),lr=0.001,weight_decay=1e-4)
h_{prefix}_r=train_with_val({prefix}_reg,train_loader,test_loader,crit,opt_r,MODEL_EPOCHS['{model_name}']['s1'])

plot_s1(h_{prefix}_nr, h_{prefix}_r, '{model_name}')"""))

    cells.append(md(f"#### {model_name} S1 – Performans Değerlendirmesi"))
    cells.append(code(f"""final_eval({prefix}_noreg, test_loader, '{model_name}_NoReg')
final_eval({prefix}_reg,   test_loader, '{model_name}_L2Reg')"""))

    # S2
    cells.append(md(f"### Senaryo 2 – Learning Rate Analizi ({model_name})"))
    cells.append(code(f"""{prefix}_lr_hist={{}}
{prefix}_lr_models={{}}
{prefix}_best=None; {prefix}_best_acc=0

for lr in [0.1, 0.001, 0.0001]:
    print(f'--- {model_name} LR={{lr}} ---')
    m={factory}(NUM_CLASSES,pretrained=False).to(device)
    opt=optim.Adam(m.parameters(),lr=lr,weight_decay=1e-4)
    h=train_model(m,train_loader,crit,opt,MODEL_EPOCHS['{model_name}']['s2'])
    {prefix}_lr_hist[f'LR={{lr}}']=h
    {prefix}_lr_models[f'LR={{lr}}']=m
    acc=get_acc(m,test_loader)
    print(f'  Test Acc: %{{acc:.2f}}')
    if acc>{prefix}_best_acc:
        {prefix}_best_acc=acc; {prefix}_best=m

plot_s2({prefix}_lr_hist, '{model_name}')"""))

    cells.append(md(f"#### {model_name} S2 – Her LR için Performans Değerlendirmesi"))
    cells.append(code(f"""for lr_key, m in {prefix}_lr_models.items():
    final_eval(m, test_loader, f'{model_name}_{{lr_key}}')"""))

    # S3
    cells.append(md(f"### Senaryo 3 – Transfer Learning ({model_name}: Pretrained vs Scratch)"))
    cells.append(code(f"""print('--- {model_name} Scratch ---')
{prefix}_sc={factory}(NUM_CLASSES,pretrained=False).to(device)
h_{prefix}_sc=train_model({prefix}_sc,train_loader,crit,optim.Adam({prefix}_sc.parameters(),lr=0.001),MODEL_EPOCHS['{model_name}']['s3'])
sc_acc=get_acc({prefix}_sc,test_loader); print(f'Scratch: %{{sc_acc:.2f}}')

print('--- {model_name} Pretrained ---')
{prefix}_pt={factory}(NUM_CLASSES,pretrained=True).to(device)
h_{prefix}_pt=train_model({prefix}_pt,train_loader,crit,optim.Adam({prefix}_pt.parameters(),lr=0.0001),MODEL_EPOCHS['{model_name}']['s3'])
pt_acc=get_acc({prefix}_pt,test_loader); print(f'Pretrained: %{{pt_acc:.2f}}')

plot_s3(h_{prefix}_pt, h_{prefix}_sc, '{model_name}')

# Final için en iyiyi sakla
{prefix}_final = {prefix}_pt if pt_acc>sc_acc else {prefix}_sc
{prefix}_final_acc = max(pt_acc, sc_acc)"""))

    cells.append(md(f"#### {model_name} S3 – Performans Değerlendirmesi (Scratch vs Pretrained)"))
    cells.append(code(f"""final_eval({prefix}_sc, test_loader, '{model_name}_Scratch')
final_eval({prefix}_pt, test_loader, '{model_name}_Pretrained')"""))

# FINAL KARŞILAŞTIRMA
cells.append(md("---\n## Final: 5 Model Karşılaştırmalı Özet"))
cells.append(code("""results={
    'AlexNet':       alexnet_final_acc,
    'VGG16-BN':      vgg_final_acc,
    'ResNet50':      res_final_acc,
    'MobileNetV2':   mob_final_acc,
    'EfficientNetB0':eff_final_acc,
}
best=max(results,key=results.get)
print('\\n'+'='*52)
print(f"{'Model':<16} | {'Best Accuracy':>18}")
print('='*52)
for n,a in results.items():
    print(f'{n:<16} | %{a:>17.2f}{\" ← EN İYİ\" if n==best else \"\"}')
print('='*52)

plt.figure(figsize=(9,5))
plt.bar(results.keys(),results.values(),color=['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f'])
plt.title('5 Model – En İyi Test Doğruluğu'); plt.ylabel('Accuracy (%)'); plt.ylim(0,100); plt.grid(axis='y')
plt.tight_layout(); plt.show()"""))

nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10.0"}},"nbformat":4,"nbformat_minor":5}
with open(NB,'w',encoding='utf-8') as f: json.dump(nb,f,indent=1)
print(f"Notebook yazıldı. Toplam hücre: {len(cells)}")
