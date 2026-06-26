"""
Aggregate results from 3-seed re-runs and report mean ± std.

Run AFTER completing training with seeds 0, 1, 2:
    python main.py --seed 0
    python main.py --seed 1
    python main.py --seed 2

Then:
    python aggregate_seeds.py
"""

import csv, os
import numpy as np

SEEDS     = [0, 1, 2]
LOG_FILES = [f'training_log_seed{s}.csv' for s in SEEDS]


def read_best_acc(log_path):
    """Return the best validation accuracy (float, 0-1) from a training log."""
    best = 0.0
    with open(log_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            val = float(row['best_val_accuracy'])
            if val > best:
                best = val
    return best


def read_curve(log_path):
    """Return list of per-epoch val_accuracy values."""
    curve = []
    with open(log_path, newline='') as f:
        for row in csv.DictReader(f):
            curve.append(float(row['val_accuracy']))
    return curve


def main():
    print("FractalCNN — 3-Seed Aggregation")
    print("=" * 45)

    missing = [p for p in LOG_FILES if not os.path.exists(p)]
    if missing:
        print("Missing log files — these seeds have not finished yet:")
        for m in missing:
            print(f"  {m}")
        available = [p for p in LOG_FILES if os.path.exists(p)]
        if not available:
            print("No logs found at all. Run training first.")
            return
        print(f"\nAggregating from {len(available)} available seed(s) only.\n")
        log_files = available
    else:
        log_files = LOG_FILES

    best_accs = []
    for path in log_files:
        acc = read_best_acc(path)
        seed = path.split('seed')[1].split('.')[0]
        print(f"  Seed {seed}: best val acc = {acc*100:.2f}%")
        best_accs.append(acc * 100)

    mean = np.mean(best_accs)
    std  = np.std(best_accs, ddof=1) if len(best_accs) > 1 else 0.0

    print(f"\n  Mean ± Std:  {mean:.2f}% ± {std:.2f}%")
    print(f"  Min / Max:   {min(best_accs):.2f}% / {max(best_accs):.2f}%")

    # Save summary
    out = 'seed_results_summary.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'best_val_acc_pct'])
        for path, acc in zip(log_files, best_accs):
            seed = path.split('seed')[1].split('.')[0]
            w.writerow([seed, f'{acc:.2f}'])
        w.writerow(['mean', f'{mean:.2f}'])
        w.writerow(['std',  f'{std:.2f}'])
    print(f"\n  Summary saved to: {out}")
    print("\n  LaTeX table entry (copy-paste):")
    print(f"  FractalCNN + DnCNN & {mean:.2f} $\\pm$ {std:.2f} \\\\")


if __name__ == '__main__':
    main()
