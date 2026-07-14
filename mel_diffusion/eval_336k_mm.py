import os, sys, json, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE); sys.path.insert(0, BASE)
import config
from config import *
from classifier import AMRClassifier, AMRDataset, train_epoch, eval_epoch
from iq_classifier import IQDualClassifier, IQDataset, train_epoch_iq, eval_epoch_iq, real_to_iq
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load 336k data from cache
mels = torch.load("data/sr_cache/SR_336k_mels.pt")
labels = torch.load("data/sr_cache/SR_336k_labels.pt").long()
print("Mels: %s" % str(mels.shape))
print("Labels: %s" % str(torch.bincount(labels).tolist()))

# Load original 336k signals for IQ
raw = np.load("data/trestle_dataset.npz")
sig336 = raw["signals"]
print("Signals: %s" % str(sig336.shape))
sig_len_336 = sig336.shape[1]

print("Calculating IQ...")
iq336 = real_to_iq(sig336)
print("IQ: %s" % str(iq336.shape))

# Load augmented data (336k)
aug_mels = torch.load("data/augmented_mels_aligned.pt")
aug_labels = torch.load("data/augmented_labels_aligned.pt").long()
aug_iq = torch.load("data/augmented_iq_336.pt", map_location="cpu", weights_only=False)
print("Aug mels: %s, labels: %s" % (str(aug_mels.shape), str(torch.bincount(aug_labels).tolist())))
print("Aug IQ: %s" % str(aug_iq.shape))

# Align IQ lengths
def align_iq(t, l):
    if t.shape[-1] > l: return t[..., :l]
    if t.shape[-1] < l:
        pad = torch.zeros(t.shape[0], t.shape[1], l-t.shape[-1], dtype=t.dtype)
        return torch.cat([t, pad], dim=-1)
    return t

iq336_aligned = align_iq(iq336, sig_len_336)
aug_iq_aligned = align_iq(aug_iq, sig_len_336)
print("IQ aligned: orig=%s, aug=%s" % (str(iq336_aligned.shape), str(aug_iq_aligned.shape)))

# Split C: 70/15/15, seed=42
np.random.seed(42); torch.manual_seed(42)
N = len(mels); perm = np.random.permutation(N)
n_tr = int(0.7*N); n_va = int(0.15*N)
tr_idx = perm[:n_tr]; va_idx = perm[n_tr:n_tr+n_va]; te_idx = perm[n_tr+n_va:]
print("Split: %d/%d/%d" % (len(tr_idx), len(va_idx), len(te_idx)))

real_va_mel = DataLoader(AMRDataset(mels[va_idx], labels[va_idx]), 64)
real_te_mel = DataLoader(AMRDataset(mels[te_idx], labels[te_idx]), 64)
real_va_dual = DataLoader(IQDataset(mels[va_idx], iq336_aligned[va_idx], labels[va_idx]), 64)
real_te_dual = DataLoader(IQDataset(mels[te_idx], iq336_aligned[te_idx], labels[te_idx]), 64)
criterion = nn.CrossEntropyLoss()

def run_mel(name, tr_m, tr_l, cp):
    ld = DataLoader(AMRDataset(tr_m, tr_l), 64, shuffle=True)
    m = AMRClassifier(num_classes=NUM_MODULATIONS).to(device)
    o = torch.optim.Adam(m.parameters(), lr=CLASSIFIER_LR)
    bv = 0
    for ep in range(200):
        ta = train_epoch(m, ld, o, criterion, device)[1]
        va = eval_epoch(m, real_va_mel, criterion, device)[1]
        if va > bv: bv = va; torch.save(m.state_dict(), cp)
        if (ep+1)%40==0: print("  %s Ep%3d | Train:%.3f Val:%.3f" % (name, ep+1, ta, va))
    m.load_state_dict(torch.load(cp))
    te = eval_epoch(m, real_te_mel, criterion, device)[1]
    print("  %s -> Test: %.4f (%.2f%%)" % (name, te, te*100))
    return te

def run_dual(name, tr_m, tr_s, tr_l, cp):
    ld = DataLoader(IQDataset(tr_m, tr_s, tr_l), 64, shuffle=True)
    m = IQDualClassifier(num_classes=NUM_MODULATIONS).to(device)
    o = torch.optim.Adam(m.parameters(), lr=CLASSIFIER_LR)
    bv = 0
    for ep in range(200):
        ta = train_epoch_iq(m, ld, o, criterion, device)[1]
        va = eval_epoch_iq(m, real_va_dual, criterion, device)[1]
        if va > bv: bv = va; torch.save(m.state_dict(), cp)
        if (ep+1)%40==0: print("  %s Ep%3d | Train:%.3f Val:%.3f" % (name, ep+1, ta, va))
    m.load_state_dict(torch.load(cp))
    te = eval_epoch_iq(m, real_te_dual, criterion, device)[1]
    print("  %s -> Test: %.4f (%.2f%%)" % (name, te, te*100))
    return te

os.makedirs("checkpoints_336k", exist_ok=True)

print(); print("--- Mel-only (real) ---")
a1 = run_mel("Mel-only", mels[tr_idx], labels[tr_idx], "checkpoints_336k/mel_orig.pt")

print(); print("--- Mel + Aug ---")
a2 = run_mel("Mel+Aug", torch.cat([mels[tr_idx], aug_mels]), torch.cat([labels[tr_idx], aug_labels]), "checkpoints_336k/mel_aug.pt")

print(); print("--- IQDual (real) ---")
a3 = run_dual("IQDual", mels[tr_idx], iq336_aligned[tr_idx], labels[tr_idx], "checkpoints_336k/dual_orig.pt")

print(); print("--- IQDual + Aug ---")
a4 = run_dual("IQDual+Aug", torch.cat([mels[tr_idx], aug_mels]), torch.cat([iq336_aligned[tr_idx], aug_iq_aligned]), torch.cat([labels[tr_idx], aug_labels]), "checkpoints_336k/dual_aug.pt")

sep = "="*50
print(); print(sep)
print("=== 336 kHz Results (Split C, 70/15/15) ===")
print(sep)
print("Mel-only:      %.2f%%" % (a1*100))
print("Mel+Aug:       %.2f%% (%+.2f%%)" % (a2*100, (a2-a1)*100))
print("IQDual:        %.2f%%" % (a3*100))
print("IQDual+Aug:    %.2f%% (%+.2f%%)" % (a4*100, (a4-a3)*100))
print(sep)

res = {"mel_only": a1, "mel_aug": a2, "mel_imp": a2-a1, "iqdual": a3, "iqdual_aug": a4, "iqdual_imp": a4-a3}
with open("results_336k_mm.json", "w") as f: json.dump(res, f)
print("Saved to results_336k_mm.json")
