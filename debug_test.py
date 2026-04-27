import torch
import pandas as pd
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os

train_dir = 'archive/Train'
test_csv = 'archive/Test.csv'
root_dir = 'archive'

train_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)

class GTSRBTestDataset(Dataset):
    def __init__(self, csv_file, root_dir, class_to_idx, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_path = os.path.join(self.root_dir, self.annotations.iloc[index, 7])
        real_class = str(int(self.annotations.iloc[index, 6]))
        mapped_class = self.class_to_idx.get(real_class, -1)
        return img_path, real_class, mapped_class

test_dataset = GTSRBTestDataset(csv_file=test_csv, root_dir=root_dir, class_to_idx=train_dataset.class_to_idx, transform=train_transform)

print("First 5 test samples:")
for i in range(5):
    img_path, real_class, mapped_class = test_dataset[i]
    print(f"Index {i}: {img_path} | Real Class: {real_class} | Mapped Class: {mapped_class}")
