"""
Robustness evaluation for FractalCNN + DnCNN.

Tests the trained model on the held-out test split under four corruptions:
  - No corruption (baseline)
  - JPEG Q90 / Q70 / Q50
  - 2× downsample (0.5× then back to original size)

Usage:
    python robustness_eval.py
"""

import io, os, random, glob
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from Fractal_CNN import FractalCNN

# ── Config ─────────────────────────────────────────────────────────────────────
TRAIN_PATH = r"D:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\Dataset\Train"
MODEL_PATH = 'checkpoint_epoch40_0.9683.pth'
MAX_TOTAL_IMAGES = 300000
BATCH_SIZE = 16
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ── Reproduce the exact same test split as training ────────────────────────────
def get_test_split(dataset_path, max_total_images):
    real_files = glob.glob(os.path.join(dataset_path, 'Real', '*'))
    fake_files = glob.glob(os.path.join(dataset_path, 'Fake', '*'))
    max_per_class = max_total_images // 2
    n = min(len(real_files), len(fake_files), max_per_class)
    real_files, fake_files = real_files[:n], fake_files[:n]

    _, real_temp = train_test_split(real_files, test_size=0.3, random_state=42)
    _, fake_temp = train_test_split(fake_files, test_size=0.3, random_state=42)
    _, real_test = train_test_split(real_temp,  test_size=0.5, random_state=42)
    _, fake_test = train_test_split(fake_temp,  test_size=0.5, random_state=42)
    return real_test, fake_test


# ── Corruption functions ───────────────────────────────────────────────────────
def corrupt_jpeg(image_f32, quality):
    """image_f32: H×W float32 in [0,1]. Returns corrupted float32 array."""
    img_uint8 = (image_f32 * 255).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(img_uint8, mode='L')
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf), dtype=np.float32) / 255.0


def corrupt_downsample(image_f32):
    """Downsample to 0.5× then restore — loses high-freq detail."""
    import cv2
    h, w = image_f32.shape
    small   = cv2.resize(image_f32, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(small,   (w, h),             interpolation=cv2.INTER_LINEAR)
    return restored


CORRUPTIONS = {
    'None (baseline)': lambda x: x,
    'JPEG Q90':        lambda x: corrupt_jpeg(x, 90),
    'JPEG Q70':        lambda x: corrupt_jpeg(x, 70),
    'JPEG Q50':        lambda x: corrupt_jpeg(x, 50),
    '2× Downsample':  corrupt_downsample,
}


# ── Dataset with on-the-fly corruption ────────────────────────────────────────
class RobustnessDataset(Dataset):
    def __init__(self, real_paths, fake_paths, corrupt_fn):
        self.paths      = real_paths + fake_paths
        self.labels     = [0] * len(real_paths) + [1] * len(fake_paths)
        self.corrupt_fn = corrupt_fn

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert('L')
            img = img.resize((256, 256), Image.Resampling.LANCZOS)
            arr = np.array(img, dtype=np.float32) / 255.0
            arr = arr[16:240, 16:240]               # 224×224 centre crop
            arr = self.corrupt_fn(arr)              # apply corruption
            arr = arr.clip(0.0, 1.0)
        except Exception:
            arr = np.zeros((224, 224), dtype=np.float32)
        tensor = torch.tensor(arr[np.newaxis, :, :], dtype=torch.float32)
        return tensor, torch.tensor(self.labels[idx], dtype=torch.long)


# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return correct / total * 100


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("FractalCNN Robustness Evaluation")
    print("=" * 50)

    # Load model
    model = FractalCNN(num_fractal_levels=3, hidden_channels=32,
                       num_classes=2, denoiser_type='dncnn')
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE).eval()
    print(f"Model loaded: {MODEL_PATH}\n")

    # Reproduce test split
    print("Reproducing test split (random_state=42)...")
    real_test, fake_test = get_test_split(TRAIN_PATH, MAX_TOTAL_IMAGES)
    print(f"Test set: {len(real_test)} real + {len(fake_test)} fake = {len(real_test)+len(fake_test)} total\n")

    # Run each corruption
    results = {}
    for name, fn in CORRUPTIONS.items():
        dataset = RobustnessDataset(real_test, fake_test, fn)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=False)
        acc = evaluate(model, loader)
        results[name] = acc
        print(f"  {name:<20} → {acc:.2f}%")

    # Print table
    print("\n" + "=" * 50)
    print(f"{'Corruption':<22} {'Accuracy':>10}  {'Drop vs baseline':>18}")
    print("-" * 52)
    baseline = results['None (baseline)']
    for name, acc in results.items():
        drop = acc - baseline
        drop_str = f"{drop:+.2f}%" if name != 'None (baseline)' else "—"
        print(f"{name:<22} {acc:>9.2f}%  {drop_str:>18}")
    print("=" * 50)

    # Save to CSV for the paper
    import csv
    out_file = 'robustness_results.csv'
    with open(out_file, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['corruption', 'accuracy_pct', 'drop_vs_baseline_pct'])
        for name, acc in results.items():
            drop = acc - baseline if name != 'None (baseline)' else 0.0
            w.writerow([name, f'{acc:.2f}', f'{drop:.2f}'])
    print(f"\nResults saved to: {out_file}")


if __name__ == '__main__':
    main()
