"""
Parameter Sweep for Mel-Diffusion on Trestle Dataset.
Since Trestle (7 types, 200/class) differs from paper datasets (9 types, 400-500/class),
optimal parameters need to be found empirically.

Usage:
    python sweep_params.py              # Run full sweep
    python sweep_params.py --quick      # Quick sweep (fewer combos)
"""

import os, sys, time, json, itertools, argparse
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from diffusion_model import MelDiffusion, DDIMSampler

device = torch.device("cuda" if torch.cuda.is_available() and DEVICE == "cuda" else "cpu")
print(f"Device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

# Load data
mels = torch.load(PROCESSED_DATA_FILE)
labels = torch.load(f"{DATA_DIR}/trestle_labels.pt")
print(f"Data: {mels.shape}, {len(labels)} samples, {NUM_MODULATIONS} classes")
print(f"Per class: {torch.bincount(labels).tolist()}")

os.makedirs(f"{RESULTS_DIR}/sweep", exist_ok=True)

def train_and_eval(config_name, hidden_size, depth, num_heads, lr, iters):
    """Train a diffusion model with given params and return final loss."""
    _, _, H, W = mels.shape
    
    model = MelDiffusion(mel_bins=H, time_steps=W,
                         hidden_size=hidden_size, depth=depth,
                         num_heads=num_heads).to(device)
    params = sum(p.numel() for p in model.parameters())
    
    dataset = TensorDataset(mels, labels)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=ADAM_WEIGHT_DECAY, betas=ADAM_BETAS)
    scaler = torch.amp.GradScaler("cuda") if USE_AMP and device.type == "cuda" else None
    
    model.train()
    n_iter, losses = 0, []
    start = time.time()
    
    while n_iter < iters:
        for x, y in loader:
            if n_iter >= iters: break
            x, y = x.to(device), y.to(device)
            t = torch.randint(0, model.num_timesteps, (x.size(0),), device=device)
            noise = torch.randn_like(x)
            x_noisy = model.q_sample(x, t, noise)
            y_cond = y if torch.rand(1).item() > 0.1 else None
            
            if scaler:
                with torch.amp.autocast("cuda"):
                    noise_pred = model(x_noisy, t, labels=y_cond)
                    loss = nn.functional.mse_loss(noise_pred, noise)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                noise_pred = model(x_noisy, t, labels=y_cond)
                loss = nn.functional.mse_loss(noise_pred, noise)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            losses.append(loss.item())
            n_iter += 1
            if n_iter % 5000 == 0 or n_iter == 1:
                avg = np.mean(losses[-500:])
                print(f"  [{config_name}] iter {n_iter:5d}/{iters} loss={avg:.6f}")
    
    final_loss = np.mean(losses[-500:])
    elapsed = time.time() - start
    return final_loss, params, elapsed


# ===== Sweep Configurations =====
# Each config varies ONE parameter from baseline while keeping others fixed
BASELINE = {"hidden_size": 192, "depth": 8, "num_heads": 8, "lr": 1e-4, "iters": 30000}

SWEEPS = {
    "hidden_size": [96, 192, 384],
    "depth": [4, 6, 8, 12],
    "lr": [5e-5, 1e-4, 2e-4],
    "ddim_steps": [50, 100, 200],
}

def run_sweep(quick=False):
    results = []
    
    # 1. Baseline
    print("\n" + "="*60)
    print("Baseline: h=192, d=8, heads=8, lr=1e-4, 30K iters")
    print("="*60)
    loss, params, elapsed = train_and_eval("baseline", 192, 8, 8, 1e-4, 30000)
    results.append({
        "config": "baseline",
        "hidden_size": 192, "depth": 8, "heads": 8,
        "lr": 1e-4, "params_M": params/1e6,
        "final_loss": loss, "time_min": elapsed/60,
    })
    
    # 2. Sweep hidden_size
    for hs in SWEEPS["hidden_size"]:
        if quick and hs in [384]: continue
        print(f"\n{'='*60}")
        print(f"Sweep: hidden_size={hs}")
        print("="*60)
        loss, params, elapsed = train_and_eval(f"h{hs}", hs, 8, 8, 1e-4, 30000)
        results.append({
            "config": f"h{hs}", "hidden_size": hs, "depth": 8, "heads": 8,
            "lr": 1e-4, "params_M": params/1e6,
            "final_loss": loss, "time_min": elapsed/60,
        })
    
    # 3. Sweep depth
    for d in SWEEPS["depth"]:
        if quick and d in [12]: continue
        print(f"\n{'='*60}")
        print(f"Sweep: depth={d}")
        print("="*60)
        loss, params, elapsed = train_and_eval(f"d{d}", 192, d, 8, 1e-4, 30000)
        results.append({
            "config": f"d{d}", "hidden_size": 192, "depth": d, "heads": 8,
            "lr": 1e-4, "params_M": params/1e6,
            "final_loss": loss, "time_min": elapsed/60,
        })
    
    # 4. Sweep learning rate
    for lr in SWEEPS["lr"]:
        if quick and lr in [5e-5]: continue
        print(f"\n{'='*60}")
        print(f"Sweep: lr={lr}")
        print("="*60)
        loss, params, elapsed = train_and_eval(f"lr{lr}", 192, 8, 8, lr, 30000)
        results.append({
            "config": f"lr{lr}", "hidden_size": 192, "depth": 8, "heads": 8,
            "lr": lr, "params_M": params/1e6,
            "final_loss": loss, "time_min": elapsed/60,
        })
    
    # Save results
    path = f"{RESULTS_DIR}/sweep/sweep_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("SWEEP RESULTS")
    print("="*60)
    print(f"{'Config':<12} {'Loss':<10} {'Params(M)':<10} {'Time(min)':<10}")
    print("-"*42)
    best = min(results, key=lambda r: r["final_loss"])
    for r in sorted(results, key=lambda r: r["final_loss"]):
        flag = " <<< BEST" if r == best else ""
        print(f"{r['config']:<12} {r['final_loss']:<10.6f} {r['params_M']:<10.2f} {r['time_min']:<10.1f}{flag}")
    
    print(f"\nBest config: {best['config']}")
    print(f"  hidden_size={best['hidden_size']}, depth={best['depth']}, lr={best['lr']}")
    print(f"  final_loss={best['final_loss']:.6f}")
    print(f"Saved to {path}")


def run_ddim_sweep():
    """Sweep DDIM sampling steps using a trained model checkpoint."""
    ckpt_path = DIFFUSION_CKPT
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint {ckpt_path} not found. Train a model first.")
        return
    
    _, _, H, W = mels.shape
    model = MelDiffusion(mel_bins=H, time_steps=W).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    filtered = {k: v for k, v in sd.items() if k in model.state_dict() and v.shape == model.state_dict()[k].shape}
    model.load_state_dict(filtered, strict=False)
    model.eval()
    
    print("\n" + "="*60)
    print("DDIM Step Sweep (using trained checkpoint)")
    print("="*60)
    
    results = []
    for steps in SWEEPS["ddim_steps"]:
        sampler = DDIMSampler(model, num_steps=steps, guidance_scale=GUIDANCE_SCALE)
        generated = []
        for label_val in range(NUM_MODULATIONS):
            lt = torch.full((8,), label_val, dtype=torch.long, device=device)
            gen = sampler.sample((8, 1, H, W), labels=lt, device=device)
            generated.append(gen.cpu())
        gen_mels = torch.cat(generated, dim=0)
        
        # Compute FID-like proxy: MSE between generated and real statistics
        gen_mean = gen_mels.mean().item()
        gen_std = gen_mels.std().item()
        real_mean = mels.mean().item()
        real_std = mels.std().item()
        stat_dist = (gen_mean - real_mean)**2 + (gen_std - real_std)**2
        
        results.append({"steps": steps, "stat_dist": stat_dist, "gen_mean": gen_mean, "gen_std": gen_std})
        print(f"  DDIM {steps:3d} steps | stat_dist={stat_dist:.6f} | gen: mean={gen_mean:.4f} std={gen_std:.4f}")
    
    path = f"{RESULTS_DIR}/sweep/ddim_sweep.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {path}")
    
    best = min(results, key=lambda r: r["stat_dist"])
    print(f"\nBest: DDIM {best['steps']} steps (stat_dist={best['stat_dist']:.6f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Quick sweep (fewer combos)")
    parser.add_argument("--ddim-only", action="store_true", help="Only sweep DDIM steps")
    args = parser.parse_args()
    
    if args.ddim_only:
        run_ddim_sweep()
    else:
        run_sweep(quick=args.quick)
        run_ddim_sweep()
