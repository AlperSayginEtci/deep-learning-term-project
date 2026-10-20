# 🚦 Traffic Sign Recognition — CNN Architecture & Hyperparameter Study

A comparative deep learning study on the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset: 43 classes, about 39k training images and **12,630 test images**. I trained **five CNN architectures** in PyTorch and measured how each one responds to regularization, learning-rate choices and transfer learning.

**Best result: 98.62 % test accuracy** (VGG16-BN, ImageNet-pretrained and fine-tuned).

Term project for the *Deep Learning* course at Balıkesir University (Spring 2026). Trained locally on an **NVIDIA RTX 3060 Ti**.

<p align="center">
  <img src="docs/screenshots/transfer-learning-vgg16.png" alt="Transfer learning vs training from scratch (VGG16-BN)" width="800">
  <br><em>Fine-tuning a pretrained VGG16-BN vs. training it from scratch</em>
</p>

## Models

| Model | Params | Notes |
|---|---|---|
| BaseCNN (custom) | ~1 M | 3 conv blocks + BatchNorm + Dropout, built from scratch. Its "pretrained" variant uses a ResNet18 backbone |
| VGG16-BN | ~138 M | Heavy, memory-hungry baseline |
| ResNet50 | ~25 M | Residual connections |
| MobileNetV2 | ~3.5 M | Depthwise separable convolutions |
| EfficientNetB0 | ~5 M | Compound scaling, built-in regularization |

Input size 64×64. Adam optimizer. Preprocessing: resize, normalization and augmentation (`RandomRotation`, `ColorJitter`, `RandomHorizontalFlip`).

## Experiments & Results

Every number below is **test accuracy on the full 12,630-image test set**.

| Model | S1: no reg. → L2 + Dropout | S2: LR 0.1 / 0.001 / 0.0001 | S3: scratch → pretrained |
|---|---|---|---|
| BaseCNN | 77.6 → 74.4 % | 5.9 / **87.1** / 76.3 % | 89.7 → **97.7 %** |
| VGG16-BN | 92.6 → **94.1 %** | 5.5 / 8.8 / **77.3 %** | 93.1 → **98.6 %** |
| ResNet50 | 89.5 → **93.5 %** | 55.1 / **95.6** / 80.6 % | 95.0 → **98.3 %** |
| MobileNetV2 | 89.8 → **91.7 %** | 18.4 / **92.7** / 57.7 % | 93.8 → **95.8 %** |
| EfficientNetB0 | 93.5 → **93.8 %** | 32.3 / **96.2** / 77.4 % | **97.1** → 97.0 % |

- **S1 — Overfitting vs. regularization:** trained on a stratified subset, with and without L2 weight decay and Dropout
- **S2 — Learning rate:** the same model trained with three learning rates
- **S3 — Transfer learning:** ImageNet-pretrained weights (fine-tuned at LR 1e-4) vs. random initialization (LR 1e-3)

<p align="center">
  <img src="docs/screenshots/overfitting-vgg16.png" alt="Overfitting vs regularization (VGG16-BN)" width="800">
  <br><em>S1: train/test gap without regularization (left) and with L2 + Dropout (right)</em><br><br>
  <img src="docs/screenshots/learning-rate-resnet50.png" alt="Learning rate comparison (ResNet50)" width="800">
  <br><em>S2: LR = 0.1 never converges; LR = 0.001 converges fastest</em>
</p>

## Key Findings

- **Transfer learning was the biggest single improvement.** Fine-tuning pretrained weights raised accuracy by 2 to 8 points for 4 of the 5 models. Pretrained VGG16-BN was at about 82 % training accuracy after its first epoch, compared with about 12 % when trained from scratch.
- **LR = 0.1 broke every model** (5–55 %). **LR = 0.001** worked best for 4 of the 5 models. The much larger VGG16-BN only trained stably at **LR = 0.0001**.
- **Regularization helps the large models** (VGG16 +1.5, ResNet50 +4.0 points). It slightly **hurt** the small BaseCNN, which already had little capacity to spare.
- **EfficientNetB0** was the most robust model. It reached 97.1 % even from scratch, and pretraining added nothing.
- **VGG16-BN** gave the best accuracy but caused CUDA out-of-memory errors on 8 GB of VRAM. I solved them by lowering the batch size and freeing GPU memory between runs (`gc.collect()`, `torch.cuda.empty_cache()`).

### Error analysis

<p align="center">
  <img src="docs/screenshots/confusion-matrix-vgg16.png" alt="Confusion matrix of the best model" width="460"><br>
  <img src="docs/screenshots/error-samples.png" alt="Misclassified samples" width="800">
  <br><em>Misclassified test images (P = predicted, T = true class)</em>
</p>

Most remaining errors come from **very dark or overexposed images** and from visually similar classes, for example different triangular warning signs (18 ↔ 20, 24 ↔ 13) and speed-limit signs.

## Tech Stack
Python · PyTorch · torchvision · scikit-learn · pandas · matplotlib · seaborn · Jupyter · CUDA

## Repository Contents
| File | Description |
|---|---|
| `Odev_Sifirdan.ipynb` | Main notebook: 5 models × 3 scenarios, with plots and evaluation (outputs included) |
| `report/` | Final project report (Turkish) |

## Running
1. Download [GTSRB from Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and extract it into an `archive/` folder next to the notebook.
2. `pip install torch torchvision scikit-learn pandas matplotlib seaborn jupyter`
3. Open `Odev_Sifirdan.ipynb` and run the cells in order. A CUDA GPU is strongly recommended.
