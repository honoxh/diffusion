import os, sys, numpy as np
import scipy.io as sio
from scipy import signal as sg

BASE = r"D:\Postgraduate\Underwater\Trestle_dataset-20260611T154803Z-3-001\Trestle_dataset"
OUT_DIR = r"D:\Postgraduate\Underwater\mel_diffusion\data"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    ("2fsk_fb560_5wpoint.mat", "2FSK", 0),
    ("4fsk_fb560_5wpoint.mat", "4FSK", 1),
    ("2psk_fb560_5wpoint.mat", "2PSK", 2),
    ("4psk_fb560_5wpoint.mat", "4PSK", 3),
    ("16qam_fb560_5wpoint.mat", "16QAM", 4),
    ("64qam_fb560_5wpoint.mat", "64QAM", 5),
    ("ofdm_new_5wpoint.mat", "OFDM", 6),
]

TARGET_SR = 336000  # Keep original sampling rate
ORIGINAL_SR = 336000
# Downsample factor = 336000/96000 = 3.5 -> use polyphase: upsample 2, downsample 7

all_signals, all_labels, all_mod_types = [], [], []

print("Loading Trestle dataset...")
for fname, mod, label_id in FILES:
    fpath = os.path.join(BASE, fname)
    mat = sio.loadmat(fpath)
    var_name = [k for k in mat.keys() if not k.startswith("_")][0]
    data = mat[var_name].astype(np.float32)
    
    # Downsample: 336000 -> 96000 = 7.2 downsample -> use resample_poly
    # gcd(336000, 96000) = 48000, so ratio = 336000/48000 : 96000/48000 = 7:2
    # Actually simpler: just take every 3.5th sample -> resample to len * 96/336
    target_len = int(50000 * TARGET_SR / ORIGINAL_SR)
    
    processed = []
    for i in range(data.shape[0]):
        sig = data[i]
        # sig = sg.resample_poly(sig, TARGET_SR, ORIGINAL_SR)  # No downsampling - keep 336kHz
        sig = sig / np.max(np.abs(sig) + 1e-8)
        processed.append(sig)
    
    signals = np.array(processed, dtype=np.float32)
    all_signals.append(signals)
    all_labels.extend([label_id] * len(signals))
    all_mod_types.extend([mod] * len(signals))
    print(f"  {mod}: {signals.shape}, len={signals.shape[1]}")

signals = np.concatenate(all_signals, axis=0)
labels = np.array(all_labels)
mod_types = np.array(all_mod_types)

print(f"\nTotal: {signals.shape}, labels: {len(labels)}")

np.savez(os.path.join(OUT_DIR, "trestle_dataset.npz"),
         signals=signals, labels=labels, mod_types=np.array(mod_types))
print("Saved!")
