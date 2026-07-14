"""
采样率对比实验：同一管线，不同采样率下分类器基线性能。
在保持频率分辨率（93.75 Hz/bin）不变的前提下，只改变采样率。

实验流程：
  1. 加载原始 336kHz 信号
  2. 降采样到目标采样率
  3. 计算 Mel（N_FFT/HOP 随采样率等比例缩放）
  4. 训练 AMRClassifier（固定随机种子）
  5. 报告测试准确率
"""

import os, sys, numpy as np, time
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import *
from preprocessing import MelProcessor, pad_to_patch
from classifier import AMRClassifier, AMRDataset, train_epoch, eval_epoch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ========== 实验配置 ==========
# (name, target_sr, n_fft, hop_length, up, down)
# 保持频率分辨率 = sample_rate / n_fft = 93.75 Hz/bin
EXPERIMENTS = [
    ("SR_336k", 336000, 3584, 896,  1, 1),
    ("SR_168k", 168000, 1792, 448,  1, 2),
    ("SR_112k", 112000, 1195, 299,  1, 3),
    ("SR_96k",   96000, 1024, 256,  2, 7),
    ("SR_84k",   84000,  896, 224,  1, 4),
    ("SR_56k",   56000,  597, 149,  1, 6),
    ("SR_48k",   48000,  512, 128,  1, 7),
]

# 加载原始 336kHz 信号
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
mod_types = MODULATION_TYPES
print(f"Modulations: {mod_types}")

results = {}

for name, target_sr, n_fft, hop, up, down in EXPERIMENTS:
    print(f"\n{'=' * 60}")
    print(f"Experiment: {name} ({target_sr/1000:.0f} kHz)")
    print(f"Params: N_FFT={n_fft}, HOP={hop}, Downsample={up}/{down}")
    print(f"{'=' * 60}")
    t_start = time.time()

    # 1. Downsample
    if up == 1 and down == 1:
        sr_signals = signals_336.copy()
    else:
        target_len = int(np.ceil(signals_336.shape[1] * up / down))
        sr_signals = np.zeros((signals_336.shape[0], target_len), dtype=np.float32)
        for i in range(signals_336.shape[0]):
            sr = sg.resample_poly(signals_336[i], up, down)
            sr_signals[i, :len(sr)] = sr
    print(f"  After downsample: {sr_signals.shape}")

    # 2. Compute Mel spectrograms
    processor = MelProcessor(
        sample_rate=target_sr,
        n_fft=n_fft,
        hop_length=hop,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX,
        device="cpu",
    )

    mels = []
    for i in range(len(sr_signals)):
        mel = processor.signal_to_mel(sr_signals[i])
        mel = pad_to_patch(mel, PATCH_SIZE_MODEL)
        mels.append(mel.cpu())
        if (i + 1) % 500 == 0:
            print(f"  Mel: [{i+1}/{len(sr_signals)}]")

    mels = torch.stack(mels)
    print(f"  Mel spectrograms: {mels.shape}, range [{mels.min():.3f}, {mels.max():.3f}]")
    labels_t = torch.from_numpy(labels).long()

    # 3. Data split (fixed seed)
    N = len(mels)
    np.random.seed(42)
    torch.manual_seed(42)
    perm = np.random.permutation(N)
    n_tr = int(TRAIN_SPLIT * N)
    n_va = int(VAL_SPLIT * N)
    tr_idx = perm[:n_tr]
    va_idx = perm[n_tr:n_tr + n_va]
    te_idx = perm[n_tr + n_va:]

    # 4. Train classifier
    train_loader = DataLoader(
        AMRDataset(mels[tr_idx], labels_t[tr_idx]),
        64, shuffle=True
    )
    val_loader = DataLoader(
        AMRDataset(mels[va_idx], labels_t[va_idx]),
        64
    )
    test_loader = DataLoader(
        AMRDataset(mels[te_idx], labels_t[te_idx]),
        64
    )

    model = AMRClassifier(num_classes=NUM_MODULATIONS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CLASSIFIER_LR)
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_test_acc = 0.0

    for epoch in range(CLASSIFIER_EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        test_loss, test_acc = eval_epoch(model, test_loader, criterion, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc

        if (epoch + 1) % 20 == 0:
            print(f"  Ep {epoch+1:3d}/{CLASSIFIER_EPOCHS} | Train: {train_acc*100:.2f}% | Val: {val_acc*100:.2f}% | Test: {test_acc*100:.2f}%")

    elapsed = time.time() - t_start
    print(f"\n  * {name} done | Time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  * Best val acc: {best_val_acc*100:.2f}% | Corresponding test acc: {best_test_acc*100:.2f}%")

    # 5. Per-class accuracy
    model.eval()
    all_preds = []
    all_true = []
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
            acc = (all_preds[mask] == all_true[mask]).float().mean().item()
            per_class[mod_types[c]] = acc

    results[name] = {
        "sampling_rate": target_sr,
        "n_fft": n_fft,
        "hop_length": hop,
        "signal_len": sr_signals.shape[1],
        "best_val_acc": float(best_val_acc),
        "best_test_acc": float(best_test_acc),
        "mel_shape": list(mels.shape),
        "time_elapsed_s": elapsed,
        "per_class": per_class,
    }
    print(f"  Per-class acc: {per_class}")

# ========== Summary ==========
print("\n" + "=" * 70)
print("                            RESULT SUMMARY")
print("=" * 70)
print(f"{'Name':<12} {'SR':>8} {'SigLen':>10} {'TestAcc':>12} {'Time':>8}")
print("-" * 70)
for name, _ in EXPERIMENTS:
    r = results[name]
    dur = f"{r['time_elapsed_s']/60:.1f}min"
    print(f"{name:<12} {r['sampling_rate']/1000:>7.0f}kHz {r['signal_len']:>10} {r['best_test_acc']*100:>10.2f}% {dur:>8}")
print("-" * 70)

# Per-class table
print(f"\n{'Class':<12}", end="")
for name, _ in EXPERIMENTS:
    sr_khz = results[name]["sampling_rate"] / 1000
    print(f"{sr_khz:.0f}kHz{'':>10}", end="")
print()
print("-" * 100)
for mod in mod_types:
    print(f"{mod:<12}", end="")
    for name, _ in EXPERIMENTS:
        acc = results[name]["per_class"].get(mod, 0)
        print(f"{acc*100:>10.1f}%  ", end="")
    print()
print("-" * 100)

# Save results
import json
save = {}
for name in results:
    r = results[name]
    save[name] = {
        k: v for k, v in r.items()
    }
    save[name]["per_class"] = {k: float(v) for k, v in r["per_class"].items()}
with open(f"{RESULTS_DIR}/sampling_rate_results.json", "w") as f:
    json.dump(save, f, indent=2)
print(f"\nResults saved to {RESULTS_DIR}/sampling_rate_results.json")

# Plot comparison
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Fig 1: Overall acc vs sampling rate
srs = [results[name]["sampling_rate"] / 1000 for name, _ in EXPERIMENTS]
accs = [results[name]["best_test_acc"] * 100 for name, _ in EXPERIMENTS]
axes[0].plot(srs, accs, "o-", linewidth=2, markersize=8, color="#2196F3")
axes[0].set_xlabel("Sampling Rate (kHz)")
axes[0].set_ylabel("Test Accuracy (%)")
axes[0].set_title("Overall Accuracy vs Sampling Rate")
axes[0].grid(True, alpha=0.3)
for sr, acc in zip(srs, accs):
    axes[0].annotate(f"{acc:.1f}%", (sr, acc), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=9)

# Fig 2: Per-class accuracy
x = np.arange(len(mod_types))
width = 0.12
n_exp = len(EXPERIMENTS)
colors = plt.cm.viridis(np.linspace(0.2, 0.9, n_exp))
for i, (name, _) in enumerate(EXPERIMENTS):
    class_accs = [results[name]["per_class"].get(mod, 0) * 100 for mod in mod_types]
    axes[1].bar(x + i * width - (n_exp-1) * width / 2, class_accs, width,
                label=f"{results[name]['sampling_rate']/1000:.0f}kHz", color=colors[i])
axes[1].set_xlabel("Modulation Type")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_title("Per-Class Accuracy by Sampling Rate")
axes[1].set_xticks(x)
axes[1].set_xticklabels(mod_types)
axes[1].legend(loc="lower left", fontsize=8)
axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/sampling_rate_comparison.png", dpi=150)
print(f"Chart saved to {RESULTS_DIR}/sampling_rate_comparison.png")
print("\nDone!")
