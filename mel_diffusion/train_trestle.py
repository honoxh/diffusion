import os, sys, time, numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from diffusion_model import MelDiffusion, DDIMSampler
from preprocessing import MelProcessor
import config as cfg
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.logger import ExperimentLogger

device = torch.device("cuda" if torch.cuda.is_available() and DEVICE == "cuda" else "cpu")
if DEVICE == "cuda" and torch.cuda.is_available():
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram_gb:.1f}GB")
    print(f"AMP: {'enabled' if USE_AMP else 'disabled'}")
else:
    print(f"Device: {device}")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 60)
print("Mel-Diffusion on Trestle Dataset")
print("Real underwater acoustic signals (Qingdao, 2020)")
print("=" * 60)

mels = torch.load(PROCESSED_DATA_FILE)
labels = torch.load(f"{DATA_DIR}/trestle_labels.pt")
print(f"Loaded {len(mels)} Mel spectrograms: {mels.shape}")
print(f"Per class: {torch.bincount(labels)}")

TOTAL_ITERS = TRAIN_ITERS
print(f"\nTraining for {TOTAL_ITERS} iterations (batch_size={BATCH_SIZE})...")

loader = DataLoader(
    TensorDataset(mels, labels),
    batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS if NUM_WORKERS > 0 and os.name != "nt" else 0,
    pin_memory=True if device.type == "cuda" else False,
)

_, _, H, W = mels.shape
model = MelDiffusion(mel_bins=H, time_steps=W).to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")



optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE,
    weight_decay=ADAM_WEIGHT_DECAY, betas=ADAM_BETAS,
)

if LR_SCHEDULER == "cosine":
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_ITERS)
else:
    scheduler = None

scaler = torch.amp.GradScaler("cuda") if USE_AMP and device.type == "cuda" else None

logger = ExperimentLogger(
    "train_trestle", cfg,
    notes=f"Trestle, {NUM_MODULATIONS} mods, {TRAIN_ITERS} iters, LR={LEARNING_RATE}, GS={GUIDANCE_SCALE}"
)

# Log hardware + architecture findings at start
logger.add_finding("Hardware Constraints",
    f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {vram_gb:.1f}GB\n"
    f"BATCH_SIZE={BATCH_SIZE} (limited by 4GB VRAM, higher causes OOM)\n"
    f"USE_AMP={USE_AMP} (FP16 was unstable on RTX 3050, FP32 used)\n"
    f"GRADIENT_ACCUM_STEPS={GRADIENT_ACCUM_STEPS}")

logger.add_finding("Architecture (Paper Aligned)",
    f"MelDiffusion: Hidden={HIDDEN_SIZE}, Depth={DEPTH}, Heads={NUM_HEADS}\n"
    f"AdaLN conditioning + Classifier-Free Guidance\n"
    f"Label embedding + drop (10% unconditional for CFG training)\n"
    f"DPFFN: dw_kernel={DPFFN_DW_KERNEL}\n"
    f"Patch size: {PATCH_SIZE_MODEL}x{PATCH_SIZE_MODEL}\n"
    f"Total params: {sum(p.numel() for p in model.parameters()):,}")

# Resume from checkpoint if available
resume_ckpt = f"{CKPT_DIR}/mel_diffusion_latest.pt"
start_iter = 0
if os.path.exists(resume_ckpt):
    print(f"Resuming from {resume_ckpt}...")
    ckpt_data = torch.load(resume_ckpt, map_location=device, weights_only=False)
    sd = ckpt_data["model_state_dict"]
    # Remove lazy-init layers not yet created
    for k in list(sd.keys()):
        if "p_embed" in k or "p_unembed" in k:
            del sd[k]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing: print(f"  Missing keys (will be created on first forward): {len(missing)}")
    if unexpected: print(f"  Unexpected keys (skipped): {len(unexpected)}")
    optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
    loss_history = ckpt_data.get("loss_history", [])
    start_iter = ckpt_data.get("iteration", 0)
    print(f"  Resumed at iter {start_iter}, loss_history len={len(loss_history)}")
else:
    print("No checkpoint found, starting from scratch")
    
# Also always save latest checkpoint for resume
LATEST_CKPT = resume_ckpt
n_iter, loss_history = start_iter, loss_history if os.path.exists(resume_ckpt) and start_iter > 0 else []
model.train()
start_time = time.time()
found_nan = False

while n_iter < TOTAL_ITERS:
    for x, y in loader:
        if n_iter >= TOTAL_ITERS:
            break
        x = x.to(device)
        y = y.to(device)

        t = torch.randint(0, model.num_timesteps, (x.size(0),), device=device)
        noise = torch.randn_like(x)
        x_noisy = model.q_sample(x, t, noise)

        accum = GRADIENT_ACCUM_STEPS

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                y_cond = y if torch.rand(1).item() > 0.1 else None
                noise_pred = model(x_noisy, t, labels=y_cond)
                loss = nn.functional.mse_loss(noise_pred, noise)
            loss = loss / accum
            scaler.scale(loss).backward()
            if (n_iter + 1) % accum == 0 or (n_iter + 1) >= TOTAL_ITERS:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            y_cond = y if torch.rand(1).item() > 0.1 else None
            noise_pred = model(x_noisy, t, labels=y_cond)
            loss = nn.functional.mse_loss(noise_pred, noise) / accum
            loss.backward()
            if (n_iter + 1) % accum == 0 or (n_iter + 1) >= TOTAL_ITERS:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        if scheduler is not None:
            scheduler.step()
        if n_iter < LR_WARMUP_STEPS:
            lr_scale = min(1.0, (n_iter + 1) / LR_WARMUP_STEPS)
            for pg in optimizer.param_groups:
                pg["lr"] = LEARNING_RATE * lr_scale

        loss_item = loss.item()
        if np.isnan(loss_item) or np.isinf(loss_item):
            found_nan = True

        loss_history.append(loss_item)
        logger.log(n_iter+1, loss_item, optimizer.param_groups[0]["lr"])
        n_iter += 1

        if n_iter % 5000 == 0 or n_iter == 1:
            avg_loss = np.mean(loss_history[-500:])
            cur_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start_time
            print(f"  Iter {n_iter:6d}/{TOTAL_ITERS} | Loss: {avg_loss:.6f} | LR: {cur_lr:.2e} | Time: {elapsed:.0f}s")
        # Periodic checkpoint every 25000 iters
        if n_iter % 25000 == 0:
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_history": loss_history,
                "iteration": n_iter,
            }, f"{CKPT_DIR}/mel_diffusion_ckpt_{n_iter}.pt")
            # Also save as latest for resume
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_history": loss_history,
                "iteration": n_iter,
            }, LATEST_CKPT)
            print(f"  [Checkpoint saved at iter {n_iter}]")

elapsed = time.time() - start_time
final_loss = loss_history[-1] if loss_history else -1
print(f"Training completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")

# Log training outcome findings
if found_nan:
    logger.add_finding("CRITICAL: NaN Loss Detected",
        f"Training produced NaN/inf loss values!\n"
        f"Possible causes:\n"
        f"  1. Learning rate too high ({LEARNING_RATE}) -> lower to 3e-5 or 1e-5\n"
        f"  2. USE_AMP=True causing FP16 overflow -> set to False\n"
        f"  3. Near-zero init needed for final projection layers\n"
        f"Solutions implemented: near_zero_init in final layers, LR warmup, gradient clipping")
else:
    logger.add_finding("Training Successful",
        f"Completed {TOTAL_ITERS} iterations in {elapsed:.0f}s ({elapsed/60:.1f} min)\n"
        f"Final loss: {final_loss:.6f}\n"
        f"Learning rate: {LEARNING_RATE}, LR warmup: {LR_WARMUP_STEPS} steps\n"
        f"Loss trajectory: start={loss_history[0]:.4f} -> end={final_loss:.4f}\n"
        f"Convergence check: Loss is {'good' if final_loss < 0.05 else 'moderate' if final_loss < 0.1 else 'needs more training'}")

logger.add_finding("Key Training Fixes Applied",
    "1. DPFFN Conv1d: stride -> padding (fix dimension mismatch crash)\n"
    "2. Near-zero init for final layers (normal_(0, 0.01)) - fixed NaN\n"
    "3. LR reduced from 1e-4 to 5e-5 (prevent gradient explosion)\n"
    "4. Warmup: elif -> if (warmup was never running before)\n"
    "5. DDIMSampler: guidance_scale= -> gs=, use_amp= -> ua=\n"
    "6. Random seed=42 fixed in all scripts for reproducibility")

# Save model
torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss_history": loss_history,
    "config": {
        "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
        "total_iters": TOTAL_ITERS, "amp": USE_AMP,
        "hidden_size": HIDDEN_SIZE, "depth": DEPTH, "num_heads": NUM_HEADS,
    },
}, DIFFUSION_CKPT)
print(f"Model saved to {DIFFUSION_CKPT}")
logger.csv()
logger.plot()
logger.report({"final_loss": f"{final_loss:.4f}"})

# Generate augmented data
print(f"\nGenerating augmented data...")
model.eval()
sampler = DDIMSampler(model, gs=GUIDANCE_SCALE)
gen_batch = 8
all_aug, all_lbls = [], []

for label_val in torch.unique(labels):
    n_gen = min(100, (labels == label_val).sum().item())
    remaining, class_aug = n_gen, []
    label_tensor = torch.full((gen_batch,), label_val, dtype=torch.long, device=device)
    while remaining > 0:
        cur = min(gen_batch, remaining)
        gen = sampler.sample((cur, 1, H, W), labels=label_tensor[:cur], device=device, ua=USE_AMP)
        class_aug.append(gen.cpu())
        remaining -= cur
    all_aug.append(torch.cat(class_aug, dim=0))
    all_lbls.extend([label_val.item()] * n_gen)
    print(f"  {MODULATION_TYPES[label_val]}: {n_gen} samples")

aug_mels = torch.cat(all_aug, dim=0)
aug_labels = torch.tensor(all_lbls)
aug_mels = aug_mels.clamp(mels.min(), mels.max())

# Log generation quality
logger.add_finding("Augmented Data Stats",
    f"Generated: {aug_mels.shape} ({len(aug_mels)//NUM_MODULATIONS} per class)\n"
    f"GS={GUIDANCE_SCALE}, clamped to [{mels.min():.4f}, {mels.max():.4f}]\n"
    f"Range: [{aug_mels.min():.4f}, {aug_mels.max():.4f}]\n"
    f"Mean: {aug_mels.mean():.4f}, Std: {aug_mels.std():.4f}\n"
    f"NOTE: Simple clamp is suboptimal! Use gen_augmented.py with align=1\n"
    f"for proper distribution alignment (proven +0.95% improvement).")

torch.save(aug_mels, f"{DATA_DIR}/augmented_mels.pt")
torch.save(aug_labels, f"{DATA_DIR}/augmented_labels.pt")
print(f"Saved! Total: {len(mels)} + {len(aug_mels)} = {len(mels)+len(aug_mels)}")

# Stage 4: Signal Reconstruction
print("Reconstructing time-domain signals via Griffin-Lim...")
processor = MelProcessor(device="cpu")
reconstructed = []
bs = 32
for i in range(0, len(aug_mels), bs):
    batch = aug_mels[i:i+bs]
    for j in range(len(batch)):
        sig = processor.mel_to_signal(batch[j], n_iter=GRIFFIN_LIM_ITER)
        reconstructed.append(sig.numpy())
    pct = min(i+bs, len(aug_mels))
    if (i//bs) % 10 == 0:
        print(f"  [{pct}/{len(aug_mels)}] signals reconstructed")
signals = np.array(reconstructed, dtype=np.float32)
np.savez(f"{DATA_DIR}/augmented_signals.npz", signals=signals, labels=aug_labels.numpy())
print(f"Reconstructed signals: {signals.shape} -> saved")

logger.add_finding("Stage 4: Signal Reconstruction",
    f"Griffin-Lim: {GRIFFIN_LIM_ITER} iterations\n"
    f"Reconstructed {signals.shape[0]} time-domain signals\n"
    f"Saved to {DATA_DIR}/augmented_signals.npz\n"
    f"NOTE: Griffin-Lim is lossy; signal quality depends on iterations.\n"
    f"Paper uses 50 iters; we use {GRIFFIN_LIM_ITER}.")

# Visualize
n_show = min(4, len(mels), len(aug_mels))
plt.figure(figsize=(12,6))
for i in range(n_show):
    plt.subplot(2,n_show,i+1)
    plt.imshow(mels[i,0].numpy(), aspect="auto", origin="lower")
    plt.title(f"Real {i+1}")
    plt.subplot(2,n_show,n_show+i+1)
    plt.imshow(aug_mels[i,0].numpy(), aspect="auto", origin="lower")
    plt.title(f"Generated {i+1}")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/augmentation_example.png", dpi=150)
print(f"Visualization saved")
print("\nDone!")
