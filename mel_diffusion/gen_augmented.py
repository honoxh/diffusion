"""Generate augmented Mel spectrograms with distribution alignment.
Usage: python gen_augmented.py [n_per_class] [guidance_scale] [align] [output_tag]
  n_per_class: 50 (default) or 100
  guidance_scale: 1.0 (default) or 2.0
  align: 1 (default, distribution alignment) or 0 (clip only)
  output_tag: custom tag for output filename
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from config import *
import config as cfg
from diffusion_model import MelDiffusion, DDIMSampler
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.logger import ExperimentLogger

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Parse args
n_gen = 50 if len(sys.argv) < 2 else int(sys.argv[1])
gs = 1.0 if len(sys.argv) < 3 else float(sys.argv[2])
do_align = True if len(sys.argv) < 4 else (int(sys.argv[3]) == 1)
tag = sys.argv[4] if len(sys.argv) > 4 else f"gen_n{n_gen}_gs{gs}"

log = ExperimentLogger(f"gen_augmented_{tag}", cfg,
    notes=f"n_gen={n_gen}, GS={gs}, align={do_align}, tag={tag}")

ckpt = torch.load("checkpoints/mel_diffusion.pt", map_location=device, weights_only=False)
print(f"Checkpoint loaded. Final loss: {ckpt['loss_history'][-1]:.4f}")

mels = torch.load("data/mel_spectrograms.pt")
labels = torch.load("data/trestle_labels.pt").long()

# Compute per-class stats for alignment
real_stats = {}
for c in range(NUM_MODULATIONS):
    idx = (labels == c)
    cm = mels[idx]
    real_stats[c] = {"mean": cm.mean().item(), "std": cm.std().item() + 1e-8}

np.random.seed(42)
indices = np.arange(len(mels))
np.random.shuffle(indices)

_, _, H, W = mels.shape
model = MelDiffusion(mel_bins=H, time_steps=W)
state_dict = ckpt["model_state_dict"]
model_state = model.state_dict()
filtered = {k: v for k, v in state_dict.items() if k in model_state and v.shape == model_state[k].shape}
model.load_state_dict(filtered, strict=False)
model = model.to(device)
model.eval()

if gs > 1.0:
    log.add_finding("CFG Performance Impact",
        f"GS={gs} > 1.0: Enables classifier-free guidance (2 forward passes per step).\n"
        f"DDIM steps={DDIM_SAMPLING_STEPS}: Each step runs unconditional + conditional model.\n"
        f"Total forward passes: {DDIM_SAMPLING_STEPS} steps x {n_gen} samples / batch\n"
        f"Generation will be ~2x slower than GS=1.0.\n"
        f"This may cause timeouts with large n_per_class on RTX 3050 4GB.")

print(f"Generating {n_gen} per class, GS={gs}, align={do_align}")
sampler = DDIMSampler(model, ns=DDIM_SAMPLING_STEPS, gs=gs)
gen_batch_size = 8
all_aug, all_lbls = [], []

for label in torch.unique(labels):
    remaining = n_gen
    class_aug = []
    s = real_stats[label.item()]
    label_tensor = torch.full((gen_batch_size,), label, dtype=torch.long, device=device)
    while remaining > 0:
        cur = min(gen_batch_size, remaining)
        shape = (cur, 1, H, W)
        gen = sampler.sample(shape, labels=label_tensor[:cur], device=device)
        gen = gen.cpu()
        if do_align:
            # Distribution alignment: match real per-class mean/std
            g_std = (gen - gen.mean(dim=(1,2,3), keepdim=True)) / (gen.std(dim=(1,2,3), keepdim=True) + 1e-8)
            gen = g_std * s["std"] + s["mean"]
        gen = gen.clamp(-1.0, 1.0)
        class_aug.append(gen)
        remaining -= cur
    class_out = torch.cat(class_aug, dim=0)
    all_aug.append(class_out)
    all_lbls.extend([label.item()] * n_gen)
    print(f"  {MODULATION_TYPES[label]}: {n_gen} samples, range [{class_out.min():.3f}, {class_out.max():.3f}]")

aug_mels = torch.cat(all_aug, dim=0)
aug_labels = torch.tensor(all_lbls)

has_nan = torch.isnan(aug_mels).any().item()
print(f"\nHas NaN: {has_nan}")
print(f"  Range: [{aug_mels.min():.4f}, {aug_mels.max():.4f}]")
print(f"  Mean: {aug_mels.mean():.4f}, Std: {aug_mels.std():.4f}")

# Log generation quality findings
log.add_finding("Generation Quality Stats",
    f"Generated {len(aug_mels)} samples ({len(aug_mels)//NUM_MODULATIONS} per class)\n"
    f"GS={gs}, align={do_align}\n"
    f"Range: [{aug_mels.min():.4f}, {aug_mels.max():.4f}]\n"
    f"Mean: {aug_mels.mean():.4f}, Std: {aug_mels.std():.4f}\n"
    f"Has NaN: {has_nan}\n"
    f"Real data for comparison: mean={mels.mean():.4f}, std={mels.std():.4f}")

if not do_align:
    log.add_finding("IMPORTANT: Distribution Mismatch Without Alignment",
        "Raw diffusion output has extreme values (often [-130, 138]) while real Trestle\n"
        "data is normalized to [-1, 1] via (log10(mel) + 3) / 3.\n"
        "Without distribution alignment, synthetic data does NOT match real data\n"
        "distribution, causing classifier to perform WORSE with augmentation.\n"
        "RECOMMENDATION: Always use align=1")

if not has_nan:
    out_mels = f"data/augmented_mels_{tag}.pt"
    out_lbls = f"data/augmented_labels_{tag}.pt"
    torch.save(aug_mels, out_mels)
    torch.save(aug_labels, out_lbls)
    log.add_finding("Saved", f"{len(aug_mels)} samples to {out_mels}")
    print(f"Saved! {len(aug_mels)} samples to {out_mels}")
else:
    log.add_finding("NaN Detected!", "Generation produced NaN values. Check model or sampling params.")
    print("NaN detected!")
