import os, sys, numpy as np, torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from classifier import AMRClassifier, AMRDataset, train_epoch, eval_epoch

device = torch.device("cuda" if torch.cuda.is_available() and DEVICE == "cuda" else "cpu")
print(f"Device: {device}")

# Load the 2000 training samples (same subset as diffusion training)
mels = torch.load("data/mel_spectrograms.pt")
labels = torch.load("data/trestle_labels.pt").long()

indices_path = "data/train_indices.npy"
if os.path.exists(indices_path):
    indices = np.load(indices_path)
else:
    np.random.seed(42)
    indices = np.arange(len(mels))
    np.random.seed(42)
    np.random.shuffle(indices)
    np.save(indices_path, indices)

mels = mels[indices]
labels = labels[indices]
print(f"Using {len(mels)} samples")

# Load augmented data
aug_mels = torch.load("data/augmented_mels.pt")
aug_labels = torch.load("data/augmented_labels.pt")
print(f"Augmented: {aug_mels.shape}")

# Split function
def run_eval(name, mel_data, labels):
    N = len(mel_data)
    perm = np.random.permutation(N)
    train_i = perm[:int(TRAIN_SPLIT*N)]
    val_i = perm[int(TRAIN_SPLIT*N):int((TRAIN_SPLIT+VAL_SPLIT)*N)]
    test_i = perm[int((TRAIN_SPLIT+VAL_SPLIT)*N):]
    
    train_l = DataLoader(AMRDataset(mel_data[train_i], labels[train_i]), batch_size=64, shuffle=True)
    val_l = DataLoader(AMRDataset(mel_data[val_i], labels[val_i]), batch_size=64)
    test_l = DataLoader(AMRDataset(mel_data[test_i], labels[test_i]), batch_size=64)
    
    model = AMRClassifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CLASSIFIER_LR)
    crit = torch.nn.CrossEntropyLoss()
    
    best_val = 0
    for epoch in range(100):
        tr_loss, tr_acc = train_epoch(model, train_l, opt, crit, device)
        val_loss, val_acc = eval_epoch(model, val_l, crit, device)
        if val_acc > best_val:
            best_val = val_acc
        if (epoch+1) % 20 == 0:
            print(f"  {name} Epoch {epoch+1:3d} | Train: {tr_acc:.4f} | Val: {val_acc:.4f}")
    
    test_acc = eval_epoch(model, test_l, crit, device)[1]
    print(f"{name} -> Test: {test_acc:.4f} (best val: {best_val:.4f})")
    return test_acc

print("\n--- Original (2000 samples) ---")
acc_orig = run_eval("Original", mels, labels)

print("\n--- Augmented (2000+1799=3799 samples) ---")
combined_mels = torch.cat([mels, aug_mels], dim=0)
combined_labels = torch.cat([labels, aug_labels])
acc_aug = run_eval("Augmented", combined_mels, combined_labels)

print(f"\n{'='*50}")
print(f"Original accuracy:  {acc_orig*100:.2f}%")
print(f"Augmented accuracy: {acc_aug*100:.2f}%")
print(f"Improvement:        {acc_aug*100 - acc_orig*100:+.2f}%")
print(f"{'='*50}")

# Plot
plt.figure(figsize=(6,4))
plt.bar(["Original", "Augmented"], [acc_orig, acc_aug])
plt.ylim(0, 1.0)
plt.ylabel("Accuracy")
for i, v in enumerate([acc_orig, acc_aug]):
    plt.text(i, v+0.01, f"{v*100:.1f}%", ha="center")
plt.savefig("results/classification_results.png", dpi=150)
print("Plot saved to results/classification_results.png")
