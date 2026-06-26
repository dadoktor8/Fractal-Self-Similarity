"""
Generate publication-quality figures for the FractalCNN capstone report.

Outputs:
  dncnn_comparison.png     — bar chart: median / gaussian / DnCNN-scratch / ResNet-50
  training_curve_all.png   — val-accuracy training curves for all three FractalCNN variants
  training_curve_dncnn.png — standalone DnCNN-scratch curve (for report Figure 4)
"""

import csv
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':   13,
    'axes.labelsize':   12,
    'xtick.labelsize':  10,
    'ytick.labelsize':  10,
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'figure.dpi':       150,
    'savefig.dpi':      300,
    'savefig.bbox':     'tight',
})

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Colours ────────────────────────────────────────────────────────────────────
C_MEDIAN   = '#7393B3'   # muted blue
C_GAUSS    = '#5B8C5A'   # muted green
C_DNCNN    = '#C0392B'   # red
C_RESNET   = '#8E44AD'   # purple


# ─────────────────────────────────────────────────────────────────────────────
# Helper: read training log CSV
# ─────────────────────────────────────────────────────────────────────────────
def read_log(path, has_header=True):
    epochs, train_loss, val_loss, val_acc, best_acc = [], [], [], [], []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        if has_header:
            next(reader)          # skip header
        for row in reader:
            if len(row) < 5:
                continue
            epochs.append(int(row[0]))
            train_loss.append(float(row[1]))
            val_loss.append(float(row[2]))
            val_acc.append(float(row[3]) * 100)    # → %
            best_acc.append(float(row[4]) * 100)
    return epochs, train_loss, val_loss, val_acc, best_acc


# ─────────────────────────────────────────────────────────────────────────────
# Load logs
# ─────────────────────────────────────────────────────────────────────────────
ep_med,  _, _, va_med,  ba_med  = read_log('training_log_median_blur.csv',  has_header=True)
ep_gauss,_, _, va_gauss,ba_gauss= read_log('training_log_gaussian_blur.csv',has_header=False)
ep_dn,   _, _, va_dn,   ba_dn   = read_log('training_log_dncnn_scratch.csv', has_header=True)

best_median = max(ba_med)
best_gauss  = max(ba_gauss)
best_dncnn  = max(ba_dn)
best_resnet = 98.54          # ResNet-50 pretrained baseline (from experiment log)

print(f"Best val acc — Median blur: {best_median:.2f}%")
print(f"Best val acc — Gaussian blur: {best_gauss:.2f}%")
print(f"Best val acc — DnCNN scratch: {best_dncnn:.2f}%")
print(f"Best val acc — ResNet-50: {best_resnet:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Bar chart comparison
# ─────────────────────────────────────────────────────────────────────────────
labels   = ['Median Blur\n(Paper baseline)', 'Gaussian Blur\n(Fixed baseline)',
            'DnCNN Scratch\n(Ours)', 'ResNet-50\n(Pretrained ref.)']
accs     = [best_median, best_gauss, best_dncnn, best_resnet]
colours  = [C_MEDIAN, C_GAUSS, C_DNCNN, C_RESNET]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(labels))
bars = ax.bar(x, accs, width=0.55, color=colours, edgecolor='white', linewidth=0.8,
              zorder=3)

# value labels on top of each bar
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f'{acc:.2f}%',
            ha='center', va='bottom', fontweight='bold', fontsize=10)

ax.set_xticks(x)
ax.set_xticklabels(labels, linespacing=1.4)
ax.set_ylabel('Validation Accuracy (%)')
ax.set_title('Denoiser Comparison — FractalCNN on 260 K Images', pad=12)
ax.set_ylim(60, 103)
ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
ax.set_axisbelow(True)

# highlight the "ours" bar with an annotation arrow
ax.annotate('Our\nnovelty', xy=(2, best_dncnn + 0.5),
            xytext=(2.55, best_dncnn - 4),
            fontsize=9, color=C_DNCNN, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=C_DNCNN, lw=1.2))

plt.tight_layout()
out = os.path.join(SAVE_DIR, 'dncnn_comparison.png')
plt.savefig(out)
plt.close()
print(f"Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Training curves — all three FractalCNN variants
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(ep_med,   va_med,   color=C_MEDIAN, lw=1.5, alpha=0.85, label='Median blur (baseline)')
ax.plot(ep_gauss, va_gauss, color=C_GAUSS,  lw=1.5, alpha=0.85, label='Gaussian blur (baseline)')
ax.plot(ep_dn,    va_dn,    color=C_DNCNN,  lw=2.0, label='DnCNN from scratch (ours)')

# mark best points
ax.scatter([ep_med[ba_med.index(max(ba_med))]],   [max(va_med)],
           color=C_MEDIAN, s=60, zorder=5)
ax.scatter([ep_gauss[ba_gauss.index(max(ba_gauss))]],[max(va_gauss)],
           color=C_GAUSS,  s=60, zorder=5)
ax.scatter([ep_dn[ba_dn.index(max(ba_dn))]],       [max(va_dn)],
           color=C_DNCNN,  s=80, zorder=5,
           label=f'DnCNN best: {max(va_dn):.2f}%')

ax.set_xlabel('Epoch')
ax.set_ylabel('Validation Accuracy (%)')
ax.set_title('Validation Accuracy per Epoch — All Denoiser Variants', pad=12)
ax.legend(loc='lower right', framealpha=0.85)
ax.yaxis.grid(True, linestyle='--', alpha=0.4)
ax.set_axisbelow(True)

plt.tight_layout()
out2 = os.path.join(SAVE_DIR, 'training_curve_all.png')
plt.savefig(out2)
plt.close()
print(f"Saved: {out2}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: DnCNN standalone training curve (loss + accuracy dual-axis)
# ─────────────────────────────────────────────────────────────────────────────
_, tl_dn, vl_dn, _, _ = read_log('training_log_dncnn_scratch.csv', has_header=True)

fig, ax1 = plt.subplots(figsize=(9, 5))
ax2 = ax1.twinx()

lns1 = ax1.plot(ep_dn, tl_dn, color='#2980B9', lw=1.5, linestyle='--', label='Train loss')
lns2 = ax1.plot(ep_dn, vl_dn, color='#E67E22', lw=1.5, linestyle='--', label='Val loss')
lns3 = ax2.plot(ep_dn, va_dn,  color=C_DNCNN,  lw=2.0, label='Val accuracy (%)')

# best epoch marker
best_ep_idx = ba_dn.index(max(ba_dn))
ax2.axvline(ep_dn[best_ep_idx], color='grey', linestyle=':', lw=1.2)
ax2.text(ep_dn[best_ep_idx] + 0.3, 64,
         f'Best: {max(ba_dn):.2f}%\n(epoch {ep_dn[best_ep_idx]})',
         fontsize=8.5, color='grey')

ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color='#555555')
ax2.set_ylabel('Validation Accuracy (%)', color=C_DNCNN)
ax1.set_title('DnCNN Scratch Training — Loss & Validation Accuracy', pad=12)
ax1.tick_params(axis='y', labelcolor='#555555')
ax2.tick_params(axis='y', labelcolor=C_DNCNN)

# combined legend
all_lines = lns1 + lns2 + lns3
ax1.legend(all_lines, [l.get_label() for l in all_lines],
           loc='center right', framealpha=0.85)

ax1.yaxis.grid(True, linestyle='--', alpha=0.35)
ax1.set_axisbelow(True)

plt.tight_layout()
out3 = os.path.join(SAVE_DIR, 'training_curve_dncnn.png')
plt.savefig(out3)
plt.close()
print(f"Saved: {out3}")

print("\nAll figures generated successfully.")
