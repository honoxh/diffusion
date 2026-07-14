"""Compute FID with a trained classifier as feature extractor."""

import torch
import numpy as np
from scipy import linalg
from torch.utils.data import DataLoader, TensorDataset, random_split
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from classifier import AMRClassifier, train_epoch, eval_epoch

device = torch.device("cuda" if torch.cuda.is_available() and DEVICE == "cuda" else "cpu")
print(f"Device: {device}")

# Load data
mels = torch.load("data/mel_spectrograms.pt")
labels = torch.load("data/trestle_labels.pt").long()

np.random.seed(42)
idx = np.random.choice(len(mels), 2000, replace=False)
real_data = mels[idx]
real_labels = labels[idx]

aug = torch.load("data/augmented_mels.pt")
aug = (aug - aug.mean()) / aug.std() * real_data.std() + real_data.mean()
aug = aug.clamp(real_data.min(), real_data.max())

# --- Step 1: Train classifier on real data ---
print("Step 1: Training classifier on real data...")
dataset = TensorDataset(real_data, real_labels)
train_ds, val_ds = random_split(dataset, [1600, 400])
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

classifier = AMRClassifier().to(device)
optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

best_acc = 0
for epoch in range(80):
    tr_loss, tr_acc = train_epoch(classifier, train_loader, optimizer, criterion, device)
    val_loss, val_acc = eval_epoch(classifier, val_loader, criterion, device)
    if val_acc > best_acc:
        best_acc = val_acc
    if (epoch + 1) % 20 == 0:
        print(f"  Epoch {epoch+1:2d} | Train: {tr_acc:.4f} | Val: {val_acc:.4f}")

print(f"Best validation accuracy: {best_acc:.4f}")

# --- Step 2: Extract features from trained classifier ---
def get_features(model, data):
    model.eval()
    features = []
    loader = DataLoader(TensorDataset(data, torch.zeros(len(data))), batch_size=64)
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            feat = model.features(x).flatten(1)
            features.append(feat.cpu().numpy())
    return np.concatenate(features, axis=0)

print("\nStep 2: Computing FID...")
real_feats = get_features(classifier, real_data)
fake_feats = get_features(classifier, aug)

mu_r, sigma_r = np.mean(real_feats, axis=0), np.cov(real_feats, rowvar=False)
mu_f, sigma_f = np.mean(fake_feats, axis=0), np.cov(fake_feats, rowvar=False)

diff = mu_r - mu_f
covmean, _ = linalg.sqrtm(sigma_r @ sigma_f, disp=False)
if np.iscomplexobj(covmean):
    covmean = covmean.real
fid = diff @ diff + np.trace(sigma_r + sigma_f - 2 * covmean)
fid = max(fid, 0.0)

print(f"\n{'='*50}")
print(f"FID Score: {fid:.4f}")
print(f"{'='*50}")

with open("results/fid_score.txt", "w") as f:
    f.write(f"FID Score: {fid:.4f}\n")
    f.write(f"Real samples: {len(real_data)}, Fake samples: {len(aug)}\n")
    f.write(f"Classifier val acc: {best_acc:.4f}\n")
print("Saved to results/fid_score.txt")
