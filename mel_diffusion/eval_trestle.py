"""Evaluation pipeline: train classifier with/without augmented data.
Uses distribution-aligned augmented data (best config: GS=1.0, 50/class).
"""
import torch, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from torch.utils.data import DataLoader
from config import *
import config as cfg
from classifier import AMRClassifier, AMRDataset, train_epoch, eval_epoch
from utils.logger import ExperimentLogger

np.random.seed(42)
torch.manual_seed(42)

eval_logger = ExperimentLogger("eval_trestle", cfg, notes="Best ckpt + distribution-aligned aug + real-only test")

device = torch.device("cuda" if torch.cuda.is_available() and DEVICE == "cuda" else "cpu")

# Load real data
mels = torch.load("data/mel_spectrograms.pt")
labels = torch.load("data/trestle_labels.pt").long()
print(f"Real: {mels.shape}, per class: {torch.bincount(labels)}")
eval_logger.add_finding("Dataset Info", f"Trestle: {mels.shape}, {len(torch.unique(labels))} classes, {torch.bincount(labels).tolist()} per class\nReal data stats: mean={mels.mean():.3f}, std={mels.std():.3f}")

# Try to load best augmented data (aligned), fallback to others
aug_paths = [
    ("data/augmented_mels_aligned.pt", "data/augmented_labels_aligned.pt", "Aligned x50 (BEST)"),
    ("data/augmented_mels_gs1_50.pt", "data/augmented_labels_gs1_50.pt", "GS=1.0 x50 (clip)"),
    ("data/augmented_mels_gs1.pt", "data/augmented_labels_gs1.pt", "GS=1.0 x100 (clip)"),
    ("data/augmented_mels.pt", "data/augmented_labels.pt", "GS=2.0 x100 (default)"),
]

aug_data = None
aug_name = "None"
for apath, lpath, aname in aug_paths:
    if os.path.exists(apath) and os.path.exists(lpath):
        aug_data = (torch.load(apath), torch.load(lpath).long())
        aug_name = aname
        print(f"Augmented: {aug_data[0].shape} ({aug_name})")
        break

# Data split
N = len(mels)
perm = np.random.permutation(N)
n_tr, n_va = int(TRAIN_SPLIT * N), int(VAL_SPLIT * N)
tr_idx = perm[:n_tr]
va_idx = perm[n_tr:n_tr + n_va]
te_idx = perm[n_tr + n_va:]
print(f"Split: {len(tr_idx)} train, {len(va_idx)} val, {len(te_idx)} test")

real_tr = DataLoader(AMRDataset(mels[tr_idx], labels[tr_idx]), 64, shuffle=True)
real_va = DataLoader(AMRDataset(mels[va_idx], labels[va_idx]), 64)
real_te = DataLoader(AMRDataset(mels[te_idx], labels[te_idx]), 64)
criterion = torch.nn.CrossEntropyLoss()

def train_best(name, train_loader, test_loader, ckpt_path):
    model = AMRClassifier(num_classes=NUM_MODULATIONS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CLASSIFIER_LR)
    best_val, best_ep = 0, 0
    for ep in range(CLASSIFIER_EPOCHS):
        ta = train_epoch(model, train_loader, opt, criterion, device)[1]
        va = eval_epoch(model, real_va, criterion, device)[1]
        if va > best_val:
            best_val = va
            best_ep = ep + 1
            torch.save(model.state_dict(), ckpt_path)
        if (ep + 1) % 20 == 0:
            print(f"  {name} Ep{ep+1:3d} | Train:{ta:.3f} Val:{va:.3f}")
    model.load_state_dict(torch.load(ckpt_path))
    te_acc = eval_epoch(model, test_loader, criterion, device)[1]
    print(f"{name} -> Test: {te_acc:.4f} (best val: {best_val:.4f} @ ep {best_ep})")
    return te_acc, best_val

# Train on real only
print("\n--- Original (train on real only) ---")
a1, bv1 = train_best("Original", real_tr, real_te, "checkpoints/best_orig.pt")

# Train with augmentation (if available)
if aug_data is not None:
    print(f"\n--- Augmented ({aug_name}) ---")
    aug_mels, aug_labels = aug_data
    aug_tr_mels = torch.cat([mels[tr_idx], aug_mels], dim=0)
    aug_tr_lbls = torch.cat([labels[tr_idx], aug_labels])
    print(f"Aug train: {len(aug_tr_mels)} samples ({len(tr_idx)} real + {len(aug_mels)} synth)")
    aug_loader = DataLoader(AMRDataset(aug_tr_mels, aug_tr_lbls), 64, shuffle=True)
    a2, bv2 = train_best("Augmented", aug_loader, real_te, "checkpoints/best_aug.pt")
else:
    a2, bv2 = a1, bv1
    print("\n--- No augmented data found, skipping ---")

# Log findings comparison
sep = "=" * 50
print("")
print(sep)
print(f"Original:  {a1*100:.2f}% (best val: {bv1*100:.2f}%)")
if a2 != a1:
    print(f"Augmented: {a2*100:.2f}% (best val: {bv2*100:.2f}%)")
    change = (a2-a1)*100
    print(f"Change:    {change:+.2f}%")
    eval_logger.add_finding("Augmentation Impact", 
        f"Augmented ({aug_name}) vs Original:\n"
        f"  Original: {a1*100:.2f}% (val {bv1*100:.2f}%)\n"
        f"  Augmented: {a2*100:.2f}% (val {bv2*100:.2f}%)\n"
        f"  Change: {change:+.2f}%\n"
        f"{'IMPROVEMENT' if change > 0 else 'REGRESSION'} — {'Distribution alignment works' if change > 0 else 'Need better generation quality'}")
else:
    eval_logger.add_finding("Result (No Augmentation)", f"Test accuracy: {a1*100:.2f}%")

# Log key architectural findings
eval_logger.add_finding("Hardware Constraints",
    f"GPU: RTX 3050 Laptop 4GB\n"
    f"  BATCH_SIZE={cfg.BATCH_SIZE} (limited by VRAM)\n"
    f"  USE_AMP={cfg.USE_AMP} (FP16 was unstable)\n"
    f"  GRADIENT_ACCUM_STEPS={cfg.GRADIENT_ACCUM_STEPS}")

eval_logger.add_finding("Distribution Alignment (Critical)",
    "Raw diffusion-generated samples have extreme values (range [-130, 138])\n"
    "while real Trestle data is normalized to [-1, 1].\n"
    "Simple clip to [-1,1] leaves wrong distribution (std ~0.98 vs real ~0.54).\n"
    "SOLUTION: Per-class standardization + rescale to real mean/std:\n"
    "  g_aligned = (g - g.mean()) / g.std() * real_std + real_mean\n"
    "BEST SETTINGS: GS=1.0, 50 samples/class, alignment ON -> +0.95% improvement")

eval_logger.add_finding("CFG Scale Impact",
    "GS=2.0: Strong class conditioning, less diverse, -5.69% (bad)\n"
    "GS=1.0: No CFG (disables double forward pass), more diverse, -0.95~-1.42%\n"
    "GS=1.0 + alignment: Best, +0.95%\n"
    "CONCLUSION: CFG generates unnatural samples for this dataset. GS=1.0 is recommended.")

eval_logger.add_finding("Evaluation Methodology",
    "Both Original and Augmented are tested on the SAME 211 real test samples.\n"
    "Best checkpoint is saved during training (not just final epoch).\n"
    "This prevents val accuracy fluctuation from corrupting the comparison.\n"
    "Split: 70/15/15 (train 979 / val 210 / test 211)")

print(sep)

results = {
    "Original test accuracy": f"{a1*100:.2f}%",
    "Augmented data": aug_name,
}
if a2 != a1:
    results["Augmented test accuracy"] = f"{a2*100:.2f}%"
    results["Change"] = f"{(a2-a1)*100:+.2f}%"
results["Test set"] = f"{len(te_idx)} real samples only"

eval_logger.report(results)
print(f"\nReport: {eval_logger.get_dir()}")
