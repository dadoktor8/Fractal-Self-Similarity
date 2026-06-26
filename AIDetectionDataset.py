import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import cv2
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score
import os
import io
import random
from PIL import Image


class CustomAIDetectionDataset(Dataset):
    def __init__(self, real_paths, fake_paths, transform=None, augment=False):
        self.file_paths = real_paths + fake_paths
        # Labels: 0 for real, 1 for fake
        self.labels = [0] * len(real_paths) + [1] * len(fake_paths)
        self.transform = transform
        self.augment = augment

    def __len__(self):
        return len(self.file_paths)

    # ------------------------------------------------------------------
    # Paper augmentations (Section 4.1) — each applied independently
    # at 10% probability, matching the original implementation exactly.
    # ------------------------------------------------------------------

    def _jpeg_compress(self, image):
        """Simulate JPEG compression (quality 70–100) to mimic social-media distortion."""
        quality = random.randint(70, 100)
        img_uint8 = (image * 255).clip(0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode='L')
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        compressed = np.array(Image.open(buf), dtype=np.float32) / 255.0
        return compressed

    def _gaussian_blur(self, image):
        """Apply Gaussian blur with random sigma in [0, 1]."""
        sigma = random.uniform(0, 1)
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return blurred

    def _downsample(self, image):
        """Downsample to 0.5× then restore to original size (loses high-freq detail)."""
        h, w = image.shape
        small = cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return restored

    def __getitem__(self, index):
        path = self.file_paths[index]
        label = self.labels[index]

        try:
            # 1. Load as grayscale — DnCNN expects 1 channel
            img = Image.open(path).convert('L')

            # 2. Resize to 256×256 then center-crop to 224×224 (paper Section 4.1)
            img = img.resize((256, 256), Image.Resampling.LANCZOS)
            image = np.array(img, dtype=np.float32)
            # Center crop: remove 16px from each side
            image = image[16:240, 16:240]   # 256 - 2*16 = 224

            # 3. Normalise to [0, 1]
            if image.max() > 1.0:
                image = image / 255.0

            # 4. Paper augmentations — each at 10% probability (training only)
            if self.augment:
                if random.random() < 0.1:
                    image = self._jpeg_compress(image)
                if random.random() < 0.1:
                    image = self._gaussian_blur(image)
                if random.random() < 0.1:
                    image = self._downsample(image)

            # 5. Add channel dimension → [1, 224, 224]
            image = image[np.newaxis, :, :]

        except Exception:
            image = np.zeros((1, 224, 224), dtype=np.float32)

        return torch.tensor(image, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
