"""
ablation_experiment.py
======================
Architecture ablation study for FractalCNN.
Tests fractal levels: 2, 3 (baseline), 4, 5

Usage:
    python ablation_experiment.py

Outputs:
    - ablation_results.json  (all metrics)
    - best_fractal_level{N}_model.pth (per config)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import time
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# ── Import your existing modules ──────────────────────────────────────────────
from FractalTrainer import FractalTrainer

# ── Copy of FractalUnit (unchanged) ──────────────────────────────────────────
class FractalUnit(nn.Module):
    def __init__(self, input_channel=32, hidden_channel=32):
        super().__init__()
        self.branch_conv = nn.Conv2d(input_channel, hidden_channel, kernel_size=3, padding=1)
        self.fusion_conv = nn.Conv2d(input_channel, hidden_channel, kernel_size=3, padding=1)
        self.activation  = nn.LeakyReLU(0.2)
        self.norm        = nn.InstanceNorm2d(hidden_channel)

    def split_into_branches(self, x):
        b, c, h, w = x.shape
        mh, mw = h // 2, w // 2
        return [x[:, :, :mh, :mw], x[:, :, :mh, mw:],
                x[:, :, mh:, :mw], x[:, :, mh:, mw:]]

    def forward(self, x):
        branches = self.split_into_branches(x)
        processed = []
        for b in branches:
            p = self.activation(self.norm(self.branch_conv(b)))
            processed.append(p)

        min_h = min(b.shape[2] for b in processed)
        min_w = min(b.shape[3] for b in processed)
        resized = []
        for b in processed:
            if b.shape[2] != min_h or b.shape[3] != min_w:
                b = F.interpolate(b, size=(min_h, min_w), mode='bilinear', align_corners=False)
            resized.append(b)

        fused = resized[0]
        for b in resized[1:]:
            fused = fused * b

        output          = self.activation(self.norm(self.fusion_conv(fused)))
        next_level_input = torch.mean(torch.stack(resized), dim=0)
        return output, next_level_input


# ── Configurable FractalCNN ───────────────────────────────────────────────────
class FractalCNN(nn.Module):
    """FractalCNN with configurable num_fractal_levels (2-5)."""

    def __init__(self, num_fractal_levels=3, hidden_channels=32, num_classes=2):
        super().__init__()
        self.num_fractal_levels = num_fractal_levels
        self.hidden_channels    = hidden_channels

        self.spatial_conv1 = nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1)
        self.spatial_conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)

        self.fractal_units = nn.ModuleList([
            FractalUnit(hidden_channels, hidden_channels)
            for _ in range(num_fractal_levels)
        ])

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        classifier_input_size = hidden_channels * num_fractal_levels

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        self.activation = nn.LeakyReLU(0.2)
        self.norm       = nn.InstanceNorm2d(hidden_channels)

    def gaussian_blur_torch(self, x, kernel_size=7, sigma=1.5):
        def get_gaussian_kernel(ks, s):
            coords  = torch.arange(ks).float() - (ks - 1) / 2
            grid    = coords.unsqueeze(0) ** 2 + coords.unsqueeze(1) ** 2
            kernel  = torch.exp(-grid / (2 * s ** 2))
            kernel /= kernel.sum()
            return kernel
        kernel = get_gaussian_kernel(kernel_size, sigma).to(x.device)
        kernel = kernel.expand(x.shape[1], 1, kernel_size, kernel_size)
        return F.conv2d(x, kernel, padding=kernel_size // 2, groups=x.shape[1])

    def extract_noise_residual_torch(self, x):
        blurred = self.gaussian_blur_torch(x, kernel_size=7, sigma=1.5)
        return x - blurred

    def compute_fft_magnitude(self, x):
        fft       = torch.fft.fft2(x)
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
        magnitude = torch.abs(fft_shift)
        for i in range(magnitude.shape[0]):
            mv = torch.max(magnitude[i])
            if mv > 0:
                magnitude[i] = magnitude[i] / mv
        return magnitude

    def forward(self, x):
        batch_size = x.shape[0]
        noise_res  = self.extract_noise_residual_torch(x)
        spectrum   = self.compute_fft_magnitude(noise_res)

        features = self.activation(self.norm(self.spatial_conv1(spectrum)))
        features = self.activation(self.norm(self.spatial_conv2(features)))

        level_features   = []
        current_spectrum = features

        for level, fractal_unit in enumerate(self.fractal_units):
            if current_spectrum.shape[2] < 4 or current_spectrum.shape[3] < 4:
                print(f"  ⚠  Stopping at level {level}: feature map too small "
                      f"{current_spectrum.shape[2]}x{current_spectrum.shape[3]}")
                break

            level_output, next_input = fractal_unit(current_spectrum)
            pooled = self.global_pool(level_output)
            level_features.append(pooled.view(batch_size, -1))
            current_spectrum = F.avg_pool2d(next_input, 2, stride=2)

        actual_levels = len(level_features)

        if level_features:
            combined = torch.cat(level_features, dim=1)
            # Pad if early stopping reduced feature count
            expected = self.hidden_channels * self.num_fractal_levels
            if combined.shape[1] < expected:
                combined = F.pad(combined, (0, expected - combined.shape[1]))
        else:
            combined = self.global_pool(features).view(batch_size, -1)
            expected = self.hidden_channels * self.num_fractal_levels
            combined = F.pad(combined, (0, expected - combined.shape[1]))

        return self.classifier(combined)


# ── Ablation runner ───────────────────────────────────────────────────────────
def run_ablation(train_loader, val_loader, test_loader,
                 levels_to_test=(2, 3, 4, 5),
                 hidden_channels=32,
                 num_epochs=30,
                 lr=0.00005):
    """
    Run ablation over fractal levels. Returns a dict of results.
    """
    device  = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = {}

    for levels in levels_to_test:
        config_name = f"FractalCNN_L{levels}"
        print(f"\n{'='*55}")
        print(f"  Config: {config_name}  (levels={levels}, channels={hidden_channels})")
        print(f"{'='*55}")

        model   = FractalCNN(num_fractal_levels=levels,
                             hidden_channels=hidden_channels,
                             num_classes=2)
        params  = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {params:,}")

        trainer = FractalTrainer(model, device=device, lr=lr)

        t0           = time.time()
        best_val_acc = trainer.train(train_loader, val_loader, num_epochs=num_epochs)
        train_time   = time.time() - t0

        # Final test evaluation
        test_loss, test_acc = trainer.validate(test_loader)

        # Save checkpoint
        ckpt_name = f"best_fractal_level{levels}_model.pth"
        torch.save(model.state_dict(), ckpt_name)

        results[config_name] = {
            "levels":        levels,
            "hidden_ch":     hidden_channels,
            "parameters":    params,
            "best_val_acc":  round(best_val_acc * 100, 2),
            "test_acc":      round(test_acc * 100, 2),
            "train_time_h":  round(train_time / 3600, 2),
            "checkpoint":    ckpt_name,
        }

        print(f"\n  ✅ {config_name}: Val={best_val_acc*100:.2f}%  "
              f"Test={test_acc*100:.2f}%  Time={train_time/3600:.2f}h")

    return results


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import glob, os
    from PIL import Image
    from sklearn.model_selection import train_test_split

    # ── Auto-detect dataset path relative to this script ─────────────────────
    # The script lives inside the project folder, so we search upward for the
    # archive/Dataset/Train structure.
    """def find_train_path():
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Walk up at most 4 levels looking for archive/Dataset/Train
        candidate = script_dir
        for _ in range(5):
            t = os.path.join(candidate, "archive", "Dataset", "Train")
            if os.path.isdir(t):
                return t
            candidate = os.path.dirname(candidate)
        # Fallback: hard"""
    TRAIN_PATH = r"C:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\FractalCNN-ImageDetection\archive\Dataset\Train"
    # ── Load data (reuse your existing helpers) ──────────────────────────────
    def load_images(file_list, tag=""):
        """Load images as grayscale numpy arrays (H, W) — FractalCNN expects 1 channel."""
        imgs = []
        for i, p in enumerate(file_list):
            try:
                img = (Image.open(p)
                            .convert('RGB')
                            .resize((256, 256), Image.Resampling.LANCZOS)
                            .convert('L'))          # <-- grayscale, shape (H, W)
                imgs.append(np.array(img))
                if (i + 1) % 2000 == 0:
                    print(f"  {tag}: {i+1}/{len(file_list)}")
            except Exception:
                pass
        return imgs

    real_files = glob.glob(os.path.join(TRAIN_PATH, "Real", "*"))[:40000]
    fake_files = glob.glob(os.path.join(TRAIN_PATH, "Fake", "*"))[:40000]

    r_tr, r_tmp = train_test_split(real_files, test_size=0.3, random_state=42)
    f_tr, f_tmp = train_test_split(fake_files, test_size=0.3, random_state=42)
    r_val, r_te = train_test_split(r_tmp, test_size=0.5, random_state=42)
    f_val, f_te = train_test_split(f_tmp, test_size=0.5, random_state=42)

    print("Loading images...")
    real_train = load_images(r_tr,  "real_train")
    fake_train = load_images(f_tr,  "fake_train")
    real_val   = load_images(r_val, "real_val")
    fake_val   = load_images(f_val, "fake_val")
    real_test  = load_images(r_te,  "real_test")
    fake_test  = load_images(f_te,  "fake_test")

    # ── Inline dataset — bypasses CustomAIDetectionDataset's RGB assumption ──
    class GrayscaleDetectionDataset(torch.utils.data.Dataset):
        """
        Takes a list of (H, W) uint8 grayscale numpy arrays + labels.
        Returns tensors of shape (1, H, W) normalised to [-1, 1].
        """
        def __init__(self, real_imgs, fake_imgs):
            self.images = real_imgs + fake_imgs
            self.labels = [0] * len(real_imgs) + [1] * len(fake_imgs)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            img = self.images[idx].astype(np.float32) / 255.0  # [0, 1]
            img = (img - 0.5) / 0.5                            # [-1, 1]
            tensor = torch.tensor(img).unsqueeze(0)            # (1, H, W)
            label  = torch.tensor(self.labels[idx], dtype=torch.long)
            return tensor, label

    BATCH = 16 if torch.cuda.is_available() else 8
    train_loader = DataLoader(GrayscaleDetectionDataset(real_train, fake_train),
                              batch_size=BATCH, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(GrayscaleDetectionDataset(real_val,   fake_val),
                              batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(GrayscaleDetectionDataset(real_test,  fake_test),
                              batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

    # ── Run ablation ─────────────────────────────────────────────────────────
    ablation_results = run_ablation(
        train_loader, val_loader, test_loader,
        levels_to_test=(2, 3, 4, 5),
        hidden_channels=32,
        num_epochs=30,
        lr=0.00005
    )

    # ── Save results ─────────────────────────────────────────────────────────
    with open("ablation_results.json", "w") as f:
        json.dump(ablation_results, f, indent=2)

    # ── Print summary table ──────────────────────────────────────────────────
    print("\n\n📊 ABLATION RESULTS SUMMARY")
    print("=" * 65)
    print(f"{'Config':<22} {'Levels':>6} {'Params':>10} {'Val %':>8} {'Test %':>8} {'Time h':>8}")
    print("-" * 65)
    for cfg, r in ablation_results.items():
        print(f"{cfg:<22} {r['levels']:>6} {r['parameters']:>10,} "
              f"{r['best_val_acc']:>8.2f} {r['test_acc']:>8.2f} {r['train_time_h']:>8.2f}")
    print("=" * 65)

    best_cfg = max(ablation_results, key=lambda k: ablation_results[k]['test_acc'])
    print(f"\n🏆 Best config: {best_cfg} ({ablation_results[best_cfg]['test_acc']:.2f}% test acc)")
    print("\nResults saved to ablation_results.json")