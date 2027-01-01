import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import matplotlib.pyplot as plt
from pipeline.utils import read_config

class HAMDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_dir, row['image'] + ".jpg")
        image = Image.open(img_path).convert("RGB")
        label = row['label']
        image_id = row['image']
        if self.transform:
            image = self.transform(image=np.array(image))['image']
        return image, label, image_id

# Data augmentation
def get_transforms(input_size):
    train_transform = A.Compose([
        A.Resize(input_size, input_size),

        A.HorizontalFlip(p=0.5),

        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.05,
            rotate_limit=15,
            p=0.5
        ),

        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05,
            p=0.5
        ),

        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),

        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(input_size, input_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])

    return train_transform, val_transform

def load_data(train_csv, val_csv, test_csv=None):
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    test_df = None
    if test_csv is not None:
        test_df = pd.read_csv(test_csv)

    class_columns = [
        c for c in train_df.columns
        if c not in ["image", "label"]
        and train_df[c].dropna().isin([0, 1]).all()
    ]

    # convert one-hot into numeric label
    train_df["label"] = train_df[class_columns].values.argmax(axis=1)
    val_df["label"] = val_df[class_columns].values.argmax(axis=1)

    if test_df is not None and "label" in test_df.columns:
        test_df["label"] = test_df[class_columns].values.argmax(axis=1)

    return train_df, val_df, test_df, class_columns
