"""Convert Trestle signals to Mel spectrograms for diffusion training."""
import os, sys, numpy as np
import torch
sys.path.insert(0, r"D:\Postgraduate\Underwater\mel_diffusion")
os.chdir(r"D:\Postgraduate\Underwater\mel_diffusion")
from config import *
from preprocessing import MelProcessor, pad_to_patch

print("Loading trestle signals...")
data = np.load(TRESTLE_DATA_FILE)
signals = data["signals"]
labels = data["labels"]
print(f"Signals: {signals.shape} @336kHz, Labels: {len(labels)}")

print("Converting to Mel spectrograms...")
processor = MelProcessor(device="cpu")
mels = []
for i, sig in enumerate(signals):
    mel = processor.signal_to_mel(sig)
    mel = pad_to_patch(mel, PATCH_SIZE_MODEL)
    mels.append(mel.cpu())
    if (i + 1) % 200 == 0:
        print(f"  [{i+1}/{len(signals)}]")

mels = torch.stack(mels)
print(f"Mel spectrograms: {mels.shape}")
print(f"Range: [{mels.min():.4f}, {mels.max():.4f}]")

# Save
os.makedirs(DATA_DIR, exist_ok=True)
torch.save(mels, PROCESSED_DATA_FILE)
torch.save(torch.from_numpy(labels).long(), f"{DATA_DIR}/trestle_labels.pt")
print(f"Saved to {PROCESSED_DATA_FILE}")
print(f"Saved labels to data/trestle_labels.pt")
