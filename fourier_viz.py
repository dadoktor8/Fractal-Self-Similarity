"""
Fourier Residual Visualization — Figure for the paper.

Shows for one real and one fake image:
  Columns: Original | Median residual | Gaussian residual | DnCNN residual
  Rows:    [image pair above]  |  [FFT magnitude of each residual below]

Usage:
    python fourier_viz.py
    python fourier_viz.py --real path/to/real.jpg --fake path/to/fake.jpg
"""

import argparse, glob, os, random
import numpy as np
import torch
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from Fractal_CNN import FractalCNN, DnCNN

DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = 'checkpoint_epoch40_0.9683.pth'
DATASET_REAL = r"D:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\Dataset\Train\Real"
DATASET_FAKE = r"D:\Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum\Dataset\Train\Fake"


# ── Load model ─────────────────────────────────────────────────────────────────
def load_model():
    model = FractalCNN(num_fractal_levels=3, hidden_channels=32,
                       num_classes=2, denoiser_type='dncnn')
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model


# ── Preprocessing ──────────────────────────────────────────────────────────────
def load_image(path):
    """Returns (numpy H×W float32 in [0,1], torch [1,1,H,W] tensor)."""
    img = Image.open(path).convert('L')
    img = img.resize((256, 256), Image.Resampling.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr[16:240, 16:240]          # 224×224 centre crop
    tensor = torch.tensor(arr[np.newaxis, np.newaxis, :, :],
                          dtype=torch.float32).to(DEVICE)
    return arr, tensor


# ── Denoiser functions (all return H×W numpy residual) ────────────────────────
def residual_median(tensor):
    k, pad = 7, 3
    x_pad = F.pad(tensor, [pad, pad, pad, pad], mode='reflect')
    patches = x_pad.unfold(2, k, 1).unfold(3, k, 1)
    blurred = patches.contiguous().view(*patches.shape[:4], -1).median(dim=-1).values
    return (tensor - blurred)[0, 0].cpu().numpy()


def residual_gaussian(tensor):
    blurred = TF.gaussian_blur(tensor, kernel_size=7, sigma=1.5)
    return (tensor - blurred)[0, 0].cpu().numpy()


def residual_dncnn(tensor, model):
    with torch.no_grad():
        clean = model.denoiser(tensor)
        res   = tensor - clean
    return res[0, 0].cpu().numpy()


# ── FFT magnitude (log-scaled, normalised) ─────────────────────────────────────
def fft_log(arr_2d):
    t   = torch.tensor(arr_2d[np.newaxis, np.newaxis, :, :])
    fft = torch.fft.fftshift(torch.fft.fft2(t), dim=(-2, -1))
    mag = torch.abs(fft)[0, 0].numpy()
    return np.log1p(mag)


# ── Plot ───────────────────────────────────────────────────────────────────────
def make_figure(real_path, fake_path, model, out_path='fourier_residual_viz.png'):
    real_arr, real_t = load_image(real_path)
    fake_arr, fake_t = load_image(fake_path)

    rows_data = []
    for label, arr, tensor in [('Real', real_arr, real_t),
                                ('Fake (AI)', fake_arr, fake_t)]:
        r_med   = residual_median(tensor)
        r_gauss = residual_gaussian(tensor)
        r_dncnn = residual_dncnn(tensor, model)

        rows_data.append({
            'label':   label,
            'orig':    arr,
            'residuals': [r_med, r_gauss, r_dncnn],
            'ffts':    [fft_log(r_med), fft_log(r_gauss), fft_log(r_dncnn)],
        })

    # Layout: 4 rows × 4 cols
    #   row 0: Real  — orig | median res | gauss res | DnCNN res
    #   row 1: Real  — FFT  | FFT median | FFT gauss | FFT DnCNN
    #   row 2: Fake  — (same)
    #   row 3: Fake  — (same)
    col_titles = ['Original', 'Median Blur\nResidual',
                  'Gaussian Blur\nResidual', 'DnCNN\nResidual']
    cmaps_res = ['gray', 'RdBu_r', 'RdBu_r', 'RdBu_r']
    cmap_fft  = 'inferno'

    fig, axes = plt.subplots(4, 4, figsize=(14, 8))
    fig.patch.set_facecolor('#111111')
    plt.subplots_adjust(hspace=0.08, wspace=0.06)

    for row_pair, data in enumerate(rows_data):
        r0 = row_pair * 2   # image row
        r1 = r0 + 1         # fft row

        for col in range(4):
            for r in [r0, r1]:
                axes[r][col].set_facecolor('#111111')
                axes[r][col].tick_params(left=False, bottom=False,
                                         labelleft=False, labelbottom=False)
                for spine in axes[r][col].spines.values():
                    spine.set_visible(False)

        # Column 0: original image
        axes[r0][0].imshow(data['orig'], cmap='gray', vmin=0, vmax=1)
        axes[r1][0].imshow(fft_log(data['orig']), cmap=cmap_fft)

        # Columns 1-3: residuals + FFTs
        for i, (res, fft) in enumerate(zip(data['residuals'], data['ffts'])):
            vmax = np.percentile(np.abs(res), 99)
            axes[r0][i+1].imshow(res, cmap=cmaps_res[i+1], vmin=-vmax, vmax=vmax)
            axes[r1][i+1].imshow(fft, cmap=cmap_fft)

        # Row labels
        axes[r0][0].set_ylabel(f"{data['label']}\n(image)",
                                color='white', fontsize=9, labelpad=4)
        axes[r1][0].set_ylabel(f"{data['label']}\n(FFT)",
                                color='white', fontsize=9, labelpad=4)
        axes[r0][0].yaxis.set_tick_params(left=False)
        axes[r1][0].yaxis.set_tick_params(left=False)

    # Column titles (top only)
    for col, title in enumerate(col_titles):
        axes[0][col].set_title(title, color='white', fontsize=10, pad=6)

    fig.suptitle(
        'Noise Residual & FFT Spectrum — DnCNN vs Fixed Denoisers\n'
        'Real vs AI-Generated Image',
        color='white', fontsize=12, fontweight='bold', y=1.01
    )

    plt.savefig(out_path, dpi=200, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {out_path}")


# ── Entry point ────────────────────────────────────────────────────────────────
def pick_random_image(folder):
    files = glob.glob(os.path.join(folder, '*'))
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return random.choice(files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--real', default=None, help='Path to a real image')
    parser.add_argument('--fake', default=None, help='Path to a fake image')
    parser.add_argument('--out',  default='fourier_residual_viz.png')
    args = parser.parse_args()

    real_path = args.real or pick_random_image(DATASET_REAL)
    fake_path = args.fake or pick_random_image(DATASET_FAKE)

    print(f"Real image: {os.path.basename(real_path)}")
    print(f"Fake image: {os.path.basename(fake_path)}")

    model = load_model()
    make_figure(real_path, fake_path, model, out_path=args.out)
