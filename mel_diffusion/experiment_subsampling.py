"""
Subsampling experiment: test classifier accuracy at different data scarcity levels.
Tests both 336kHz and 56kHz at 25/50/100/200 samples per class.
Uses cached Mel data from previous experiments.
3 seeds per config for statistical significance.
"""
import os, sys, time, json, numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import *
from classifier import AMRClassifier, AMRDataset, train_epoch, eval_epoch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

SEEDS = [42, 123, 777]
SUBSAMPLE_LEVELS = [25, 50, 100, 200]  # samples per class
EXPERIMENTS = [
    ("SR_336k", 336000, "SR_336k_mels.pt", "SR_336k_labels.pt"),
    ("SR_56k",  56000,  "SR_56k_mels.pt",  "SR_56k_labels.pt"),
]

mod_types = MODULATION_TYPES
cache_dir = os.path.join(DATA_DIR, "sr_cache")

results = {}

for name, sr, mel_file, label_file in EXPERIMENTS:
    print(f"\n{'=' * 60}")
    print(f"Experiment: {name} ({sr/1000:.0f} kHz)")
    print(f"{'=' * 60}")

    mels = torch.load(os.path.join(cache_dir, mel_file))
    labels = torch.load(os.path.join(cache_dir, label_file))
    N, C, H, W = mels.shape
    print(f"Loaded {N} samples, shape {mels.shape}")
    print(f"Per class total: {torch.bincount(labels).tolist()}")

    sr_results = {}
    for n_samples in SUBSAMPLE_LEVELS:
        print(f"\n  --- {n_samples} samples/class ---")

        seed_data = []
        for seed in SEEDS:
            np.random.seed(seed)
            torch.manual_seed(seed)

            # Subsample: take n_samples per class
            tr_indices = []
            va_indices = []
            te_indices = []
            for c in range(NUM_MODULATIONS):
                idx_c = torch.where(labels == c)[0]
                perm_c = torch.randperm(len(idx_c))
                # Take n_samples for training; reserve at least 1 for val and test
                if n_samples >= len(idx_c) - 2:
                    # Full dataset mode: 70/15/15 split
                    n_tr = int(0.7 * len(idx_c))
                    n_va = int(0.15 * len(idx_c))
                    n_te = len(idx_c) - n_tr - n_va
                else:
                    n_tr = n_samples
                    n_va = min(n_samples, (len(idx_c) - n_tr) // 2)
                    n_te = len(idx_c) - n_tr - n_va
                tr_c = idx_c[perm_c[:n_tr]]
                va_c = idx_c[perm_c[n_tr:n_tr + n_va]]
                te_c = idx_c[perm_c[n_tr + n_va:]]
                tr_indices.append(tr_c)
                va_indices.append(va_c)
                te_indices.append(te_c)

            tr_idx = torch.cat(tr_indices)
            va_idx = torch.cat(va_indices)
            te_idx = torch.cat(te_indices)

            train_loader = DataLoader(
                AMRDataset(mels[tr_idx], labels[tr_idx]), 64, shuffle=True)
            val_loader = DataLoader(
                AMRDataset(mels[va_idx], labels[va_idx]), 64)
            test_loader = DataLoader(
                AMRDataset(mels[te_idx], labels[te_idx]), 64)

            # Train classifier
            model = AMRClassifier(num_classes=NUM_MODULATIONS).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=CLASSIFIER_LR)
            criterion = torch.nn.CrossEntropyLoss()

            best_val = 0.0
            best_test = 0.0
            for epoch in range(CLASSIFIER_EPOCHS):
                _, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
                _, val_acc = eval_epoch(model, val_loader, criterion, device)
                _, test_acc = eval_epoch(model, test_loader, criterion, device)
                if val_acc > best_val:
                    best_val = val_acc
                    best_test = test_acc
                if (epoch + 1) % 40 == 0:
                    print(f"    [{name} {n_samples}/class seed={seed}] Ep {epoch+1:3d} | Train: {train_acc*100:.2f}% | Val: {val_acc*100:.2f}% | Test: {best_test*100:.2f}%")

            seed_data.append({
                "seed": seed, "val_acc": float(best_val), "test_acc": float(best_test)
            })
            print(f"    -> Seed {seed}: best val {best_val*100:.2f}%, test {best_test*100:.2f}%")

        test_accs = [s["test_acc"] for s in seed_data]
        mean_acc = float(np.mean(test_accs))
        std_acc = float(np.std(test_accs))
        print(f"    >> {name} {n_samples}/class: mean={mean_acc*100:.2f}% std={std_acc*100:.2f}%")

        sr_results[str(n_samples)] = {
            "seeds": seed_data,
            "mean_test_acc": mean_acc,
            "std_test_acc": std_acc,
        }

    results[name] = {
        "sampling_rate": sr,
        "subsamples": sr_results,
    }

# ====== Summary ======
print("\n\n" + "=" * 80)
print("         SUBSAMPLING EXPERIMENT RESULTS (Multi-Seed)")
print("=" * 80)

for name, sr, _, _ in EXPERIMENTS:
    r = results[name]
    print(f"\n--- {name} ({sr/1000:.0f} kHz) ---")
    print(f"{'Samples/class':<16}", end="")
    for s in SEEDS:
        print(f"Seed{s:<10}", end="")
    print(f"{'Mean':<10}{'Std':<10}")
    print("-" * 70)
    for n in SUBSAMPLE_LEVELS:
        d = r["subsamples"][str(n)]
        line = f"{n:<16}"
        for s in d["seeds"]:
            line += f"{s['test_acc']*100:<10.2f}%"
        line += f"{d['mean_test_acc']*100:<10.2f}%{d['std_test_acc']*100:<10.2f}%"
        print(line)
    print("-" * 70)

# Save
with open(f"{RESULTS_DIR}/subsampling_results.json", "w") as f:
    json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x)

# Quick plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 6))
colors = {"SR_336k": "#2196F3", "SR_56k": "#FF5722"}
markers = {"SR_336k": "o-", "SR_56k": "s-"}

for name, sr, _, _ in EXPERIMENTS:
    r = results[name]
    xs = SUBSAMPLE_LEVELS
    means = [r["subsamples"][str(n)]["mean_test_acc"] * 100 for n in xs]
    stds = [r["subsamples"][str(n)]["std_test_acc"] * 100 for n in xs]
    ax.errorbar(xs, means, yerr=stds, fmt=markers[name], color=colors[name],
                label=f"{name} ({sr/1000:.0f} kHz)", linewidth=2, markersize=8, capsize=5)
    for x, m, s in zip(xs, means, stds):
        ax.annotate(f"{m:.1f}%", (x, m), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)

# Add baseline from full dataset (200 samples/class)
full_means = []
for name, sr, _, _ in EXPERIMENTS:
    r = results[name]
    full_means.append(r["subsamples"]["200"]["mean_test_acc"] * 100)
    
ax.set_xlabel("Samples per Class")
ax.set_ylabel("Test Accuracy (%)")
ax.set_title("Classifier Accuracy vs Training Data Size\n(56 kHz vs 336 kHz, 3-seed mean ± std)")
ax.set_xlim(15, 220)
ax.set_ylim(50, 102)
ax.set_xticks(SUBSAMPLE_LEVELS)
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/subsampling_comparison.png", dpi=150)
print(f"\nChart saved to {RESULTS_DIR}/subsampling_comparison.png")
print("Done!")
