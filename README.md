# FractalCNN + DnCNN — Generalizable AI-Generated Image Detection

![License](https://img.shields.io/badge/license-MIT-green)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![Open Source](https://img.shields.io/badge/open%20source-%E2%9D%A4-red)
![Status](https://img.shields.io/badge/status-active-brightgreen)

> **Open-source** extension of the FractalCNN paper (arXiv:2503.08484) that replaces the fixed median blur denoiser with a **learned DnCNN**, achieving **97% validation accuracy** on 260,000 images with only **77,730 parameters**.

---

## What This Is

AI-generated images (GANs, Diffusion Models) break the natural fractal self-similarity patterns found in real photographs — particularly in the frequency spectrum of their noise residuals. This project builds on the FractalCNN architecture and shows that **the quality of the denoiser is the critical factor**: replacing a fixed blur with a learned DnCNN lifts accuracy by +22 percentage points over the paper's baseline.

---

## Key Results

| Method | Denoiser | Val Accuracy | Parameters |
|---|---|---|---|
| FractalCNN (paper baseline) | Median blur (fixed, k=7) | 74.36% | 55,138 |
| FractalCNN | Gaussian blur (fixed, k=7) | 75.68% | 55,138 |
| **FractalCNN (ours)** | **DnCNN from scratch (learned)** | **97.00%** | **77,730** |
| ResNet-50 (reference) | — (pixel-domain) | 98.54% | 25,557,032 |

FractalCNN + DnCNN achieves ResNet-50-level accuracy with **less than 0.3% of its parameters.**

### Robustness Under Compression

| Corruption | Accuracy | Drop |
|---|---|---|
| None (clean) | 96.78% | — |
| JPEG Q90 | 94.33% | -2.45% |
| JPEG Q70 | 81.25% | -15.54% |
| JPEG Q50 | 77.69% | -19.09% |
| 2× Downsample | 67.81% | -28.98% |

---

## How It Works

```
Input Image (224×224 grayscale)
        │
        ▼
┌───────────────┐
│  DnCNN (17L)  │  ← Learns to predict natural image content
└───────────────┘
        │  subtract
        ▼
  Noise Residual         ← AI fingerprints live here
        │
        ▼
   FFT Magnitude         ← Convert to frequency domain
        │
        ▼
  Spatial Conv × 2
        │
        ▼
┌──────────────────────────────────────┐
│  FractalUnit L1 → L2 → L3           │
│  (splits into 4 quadrants, fuses     │
│   multiplicatively across scales)    │
└──────────────────────────────────────┘
        │
        ▼
  Global Avg Pool → FC(96→128→2)
        │
        ▼
    Real / Fake
```

**Why DnCNN wins:** Fixed blur denoisers (median, Gaussian) leave edges intact in the residual — the FFT then measures edge content, not generation artifacts. DnCNN learns to remove *all* natural image structure including edges, isolating only the statistical fingerprint of the generation process. The difference is visible in the frequency spectrum.

---

## Figures

### Denoiser Comparison
![Denoiser comparison bar chart](dncnn_comparison.png)

### Training Curves — All Variants
![Training curves](training_curve_all.png)

### Fourier Residual Analysis
![Fourier residual visualization](fourier_residual_viz.png)

*Each column shows a different denoiser. DnCNN (rightmost) suppresses structural content and isolates generation-specific noise — visible as localised blotches on fake faces that don't follow edge structure.*

---

## Installation

```bash
git clone https://github.com/dadoktor8/Fractal-Self-Similarity.git
cd Fractal-Self-Similarity

python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy opencv-python pillow scikit-learn matplotlib gradio
```

---

## Dataset Structure

The model expects a dataset organised as:

```
Dataset/
└── Train/
    ├── Real/    ← real photographs
    └── Fake/    ← AI-generated images
```

Update the paths in `main.py`:

```python
TRAIN_PATH = r"path/to/your/Dataset/Train"
```

The dataset used in this project was sourced from Kaggle (real + GAN/diffusion generated face images, 260,002 total).

---

## Usage

### Train from scratch (3-seed reproducibility)
```bash
python main.py --seed 0
python main.py --seed 1
python main.py --seed 2
python aggregate_seeds.py    # prints mean ± std
```

Training auto-resumes if interrupted — just re-run the same command.

### Run the interactive demo
```bash
python demo.py
# Opens a web UI at http://127.0.0.1:7860
# Upload any image → see noise residual, FFT spectrum, and prediction
```

### Evaluate robustness
```bash
python robustness_eval.py
# Tests trained model under JPEG Q90/Q70/Q50 and 2× downsampling
```

### Generate paper figures
```bash
python generate_figures.py   # bar chart + training curves
python fourier_viz.py        # residual/FFT visualization
```

### Test a single image
```python
from model_test import test_image
result = test_image('checkpoint_epoch40_0.9683.pth', 'your_image.jpg')
print(result)  # "Real" or "Fake"
```

---

## Architecture Details

| Component | Detail |
|---|---|
| Denoiser | DnCNN, 17 layers, 1-channel, trained from scratch |
| Denoiser LR | 10× smaller than backbone (5×10⁻⁶ vs 5×10⁻⁵) |
| Fractal levels | 3 |
| Hidden channels | 32 |
| Total parameters | 77,730 |
| Loss | CrossEntropyLoss (label smoothing=0.1) |
| Optimizer | Adam (weight decay=1e-4) |
| Scheduler | CosineAnnealingWarmRestarts (T₀=10, T_mult=2) |
| Early stopping | Patience = 15 epochs |
| Augmentations | JPEG (10%), Gaussian blur (10%), downsample (10%) |
| Input | 256×256 resize → 224×224 centre crop, grayscale |
| Precision | Mixed precision (AMP) |

---

## Project Structure

```
├── Fractal_CNN.py          # FractalCNN + DnCNN architecture
├── FractalTrainer.py       # Training loop with AMP, checkpointing, logging
├── AIDetectionDataset.py   # Lazy-loading dataset with paper augmentations
├── main.py                 # Training entry point (--seed argument)
├── demo.py                 # Gradio web demo
├── robustness_eval.py      # JPEG/downsample robustness evaluation
├── fourier_viz.py          # Fourier residual visualisation figure
├── generate_figures.py     # Paper figures (bar chart, training curves)
├── aggregate_seeds.py      # Compute mean ± std across seed runs
├── model_test.py           # Single-image inference
├── ablation_experiment.py  # Fractal depth ablation
└── training_log_*.csv      # Full epoch logs for all training runs
```

---

## Based On

This project extends:

> **Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum**
> arXiv:2503.08484v1

Our contribution is replacing the paper's fixed median blur denoiser with a jointly-trained DnCNN, demonstrating that learned noise extraction is the critical factor in frequency-domain deepfake detection.

---

## License

This project is **open source** under the [MIT License](LICENSE). You are free to use, modify, and distribute this code for any purpose, including commercial use, with attribution.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{fractalcnn-dncnn-2025,
  title   = {FractalCNN with Learned DnCNN Denoiser for AI-Generated Image Detection},
  author  = {Yuvraj Das},
  year    = {2025},
  url     = {https://github.com/dadoktor8/Fractal-Self-Similarity},
  note    = {Capstone project extending arXiv:2503.08484}
}
```

---

*Built as a capstone research project at IIIT Lucknow (MSA24022). All training runs conducted on a consumer GPU with mixed-precision acceleration.*
