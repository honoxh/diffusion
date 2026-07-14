"""
Multi-seed sampling rate experiment.
Runs each sampling rate with 3 seeds for statistical validation.
Caches Mel data per sampling rate to avoid recomputation.
"""
import os, sys, time, json, numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import *
from preprocessing import MelProcessor, pad_to_patch
from classifier import AMRClassifier, AMRDataset, train_epoch, eval_epoch
from scipy import signal as sg

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

SEEDS = [42, 123, 777]

EXPERIMENTS = [
    ("SR_336k", 336000, 3584, 896,  1, 1),
    ("SR_168k", 168000, 1792, 448,  1, 2),
    ("SR_112k", 112000, 1195, 299,  1, 3),
    ("SR_96k",   96000, 1024, 256,  2, 7),
    ("SR_84k",   84000,  896, 224,  1, 4),
    ("SR_56k",   56000,  597, 149,  1, 6),
    ("SR_48k",   48000,  512, 128,  1, 7),
]

mod_types = MODULATION_TYPES

# Load original 336kHz data
print("=" * 60)
print("Loading original Trestle data (336kHz)")
print("=" * 60)
data_path = os.path.join(DATA_DIR, "trestle_336kHz.npz")
if not os.path.exists(data_path):
    data_path = os.path.join(DATA_DIR, "trestle_dataset.npz")
data = np.load(data_path)
signals_336 = data["signals"]
labels = data["labels"]
print(f"Signals: {signals_336.shape}, Labels: {len(labels)}")

results = {}
cache_dir = os.path.join(DATA_DIR, "sr_cache")
os.makedirs(cache_dir, exist_ok=True)

for name, target_sr, n_fft, hop, up, down in EXPERIMENTS:
    print(f"\n{'=' * 60}")
    print(f"Experiment: {name} ({target_sr/1000:.0f} kHz)")
    print(f"{'=' * 60}")

    # Load or compute cached Mel data
    cache_file = os.path.join(cache_dir, f"{name}_mels.pt")
    cache_label_file = os.path.join(cache_dir, f"{name}_labels.pt")

    if os.path.exists(cache_file) and os.path.exists(cache_label_file):
        mels = torch.load(cache_file)
        labels_t = torch.load(cache_label_file)
        print(f"  Loaded cached Mel: {mels.shape}")
    else:
        print(f"  Computing Mel spectrograms...")
        t0 = time.time()

        if up == 1 and down == 1:
            sr_signals = signals_336.copy()
        else:
            target_len = int(np.ceil(signals_336.shape[1] * up / down))
            sr_signals = np.zeros((signals_336.shape[0], target_len), dtype=np.float32)
            for i in range(signals_336.shape[0]):
                sr = sg.resample_poly(signals_336[i], up, down)
                sr_signals[i, :len(sr)] = sr
        print(f"  Downsampled: {sr_signals.shape}")

        processor = MelProcessor(
            sample_rate=target_sr, n_fft=n_fft, hop_length=hop,
            n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX, device="cpu",
        )
        mels_list = []
        for i in range(len(sr_signals)):
            mel = processor.signal_to_mel(sr_signals[i])
            mel = pad_to_patch(mel, PATCH_SIZE_MODEL)
            mels_list.append(mel.cpu())
            if (i + 1) % 500 == 0:
                print(f"    Mel: [{i+1}/{len(sr_signals)}]")
        mels = torch.stack(mels_list)
        labels_t = torch.from_numpy(labels).long()

        torch.save(mels, cache_file)
        torch.save(labels_t, cache_label_file)
        print(f"  Mel: {mels.shape}, time: {time.time()-t0:.0f}s")

    N = len(mels)
    n_tr = int(TRAIN_SPLIT * N)
    n_va = int(VAL_SPLIT * N)

    seed_results = []
    for seed in SEEDS:
        print(f"\n  --- Seed {seed} ---")
        np.random.seed(seed)
        torch.manual_seed(seed)
        perm = np.random.permutation(N)
        tr_idx = perm[:n_tr]
        va_idx = perm[n_tr:n_tr + n_va]
        te_idx = perm[n_tr + n_va:]

        train_loader = DataLoader(AMRDataset(mels[tr_idx], labels_t[tr_idx]), 64, shuffle=True)
        val_loader = DataLoader(AMRDataset(mels[va_idx], labels_t[va_idx]), 64)
        test_loader = DataLoader(AMRDataset(mels[te_idx], labels_t[te_idx]), 64)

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
                print(f"    Ep {epoch+1:3d} | Train: {train_acc*100:.2f}% | Val: {val_acc*100:.2f}% | Test: {test_acc*100:.2f}%")

        # Per-class on test
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                all_preds.append(out.argmax(1).cpu())
                all_true.append(y.cpu())
        all_preds = torch.cat(all_preds)
        all_true = torch.cat(all_true)
        per_class = {}
        for c in range(NUM_MODULATIONS):
            mask = all_true == c
            if mask.sum() > 0:
                per_class[mod_types[c]] = float((all_preds[mask] == all_true[mask]).float().mean().item())

        print(f"    -> Best val: {best_val*100:.2f}% | Test: {best_test*100:.2f}%")
        seed_results.append({
            "seed": seed, "val_acc": float(best_val), "test_acc": float(best_test), "per_class": per_class
        })

    test_accs = [r["test_acc"] for r in seed_results]
    mean_acc = np.mean(test_accs)
    std_acc = np.std(test_accs)
    print(f"\n  >> {name} Summary: mean={mean_acc*100:.2f}% std={std_acc*100:.2f}%")

    results[name] = {
        "sampling_rate": target_sr, "n_fft": n_fft, "hop_length": hop,
        "signal_len": (signals_336.shape[1] * up // down) if up != 1 or down != 1 else signals_336.shape[1],
        "seeds": seed_results,
        "mean_test_acc": float(mean_acc),
        "std_test_acc": float(std_acc),
        "per_class_mean": {},
    }
    # Compute per-class mean across seeds
    for mod in mod_types:
        accs = [r["per_class"][mod] for r in seed_results]
        results[name]["per_class_mean"][mod] = float(np.mean(accs))

# ====== Summary ======
print("\n\n" + "=" * 80)
print("                MULTI-SEED SAMPLING RATE RESULTS")
print("=" * 80)
header = f"{'Name':<12} {'SR':>8} {'Mean':>8} {'Std':>8} | "
for s in SEEDS:
    header += f"Seed{s:<6} "
print(header)
print("-" * 80)

for name, _ in EXPERIMENTS:
    r = results[name]
    line = f"{name:<12} {r['sampling_rate']/1000:>5.0f}kHz {r['mean_test_acc']*100:>6.2f}% {r['std_test_acc']*100:>6.2f}% | "
    for s in SEEDS:
        acc = [x["test_acc"] for x in r["seeds"] if x["seed"] == s][0]
        line += f"  {acc*100:>5.2f}%  "
    print(line)
print("-" * 80)

# Per-class summary
print(f"\n{'Class':<10}", end="")
for name, _ in EXPERIMENTS:
    print(f" {results[name]['sampling_rate']/1000:>6.0f}k", end="")
print()
print("-" * 70)
for mod in mod_types:
    print(f"{mod:<10}", end="")
    for name, _ in EXPERIMENTS:
        acc = results[name]["per_class_mean"][mod] * 100
        print(f" {acc:>6.1f}%", end="")
    print()
print("-" * 70)

# Best overall
best_name = max(EXPERIMENTS, key=lambda e: results[e[0]]["mean_test_acc"])[0]
best = results[best_name]
print(f"\nBest by mean: {best_name} ({best['sampling_rate']/1000:.0f} kHz) - {best['mean_test_acc']*100:.2f}% +/- {best['std_test_acc']*100:.2f}%")

with open(f"{RESULTS_DIR}/sampling_rate_multiseed_results.json", "w") as f:
    json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating,)) else x)
print(f"\nResults saved to {RESULTS_DIR}/sampling_rate_multiseed_results.json")
print("Done!")
