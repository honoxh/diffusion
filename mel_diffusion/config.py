# ============================================================
# Mel-Diffusion: Configuration
# Dataset: Trestle underwater acoustic dataset (Qingdao, 2020)
# Reference: Huang et al., IEEE IoT J. 2026
# ============================================================
# NOTE: Values marked [Paper] are optimal for Danjiangkou/Yellow Sea
# datasets (9 types, 400-500 samples/class). Trestle has different
# characteristics (7 types, 200 samples/class) - tune accordingly.
# ============================================================

import os

# ----- Signal Parameters -----
SAMPLE_RATE = 336000         # Original sampling rate (no downsampling)
BANDWIDTH = (10000, 18000)   # Around 14kHz carrier
CARRIER_FREQ = 14000         # Trestle dataset: 14kHz
SYMBOL_RATE = 560            # Trestle dataset: 560 sps
NUM_SYMBOLS = 256
SNR_DB = -5                  # Not used for real data
SNR_STEP = 2
SNR_RANGE = range(-5, 14, 2)

# ----- Modulation Types (Trestle: 7 types) -----
MODULATION_TYPES = [
    "2FSK", "4FSK", "2PSK", "4PSK", "16QAM", "64QAM", "OFDM"
]
NUM_MODULATIONS = len(MODULATION_TYPES)  # 7

# ----- Dataset (Trestle: 1400 real signals) -----
SAMPLES_PER_SNR_PER_MOD = 200  # 200 per class
TOTAL_SIM_SAMPLES = 1400       # Real dataset size

# ----- Mel Spectrogram Parameters -----
N_FFT = 3584               # 336kHz: 3584 → 93.75Hz/bin (同96kHz分辨率)
HOP_LENGTH = 896               # 336kHz: 896 hop -> 52 frames @N_FFT=3584
N_MELS = 128                   # Mel filterbank channels
F_MIN = 8000                   # Min freq (below 14kHz carrier)
F_MAX = 20000                  # Max freq (above 14kHz carrier)
PATCH_SIZE = 4
MEL_TIME_STEPS = None          # auto-computed

# ----- Diffusion Model Architecture -----
DIFFUSION_TIMESTEPS = 1000
PATCH_SIZE_MODEL = 4           # [Paper] 4x4 optimal; try 2x2, 8x8
HIDDEN_SIZE = 192              # [Paper] 192; try 96, 384
DEPTH = 8                      # [Paper] 8; try 4, 6, 12
NUM_HEADS = 8                  # [Paper] 8
MLP_RATIO = 4
DROPOUT = 0.0

# ----- DPFFN -----
DPFFN_DW_KERNEL = 3

# ----- DDIM Sampling -----
DDIM_SAMPLING_STEPS = 200      # More steps = better quality
DDIM_ETA = 0.0

# ----- Classifier-Free Guidance -----
GUIDANCE_SCALE = 2.0           # CFG: stronger class conditioning

# ----- Griffin-Lim -----
GRIFFIN_LIM_ITER = 60          # [Paper] 50; try 30, 60, 100

# ----- Training -----
BATCH_SIZE = 8                 # Limited by 4GB VRAM
LEARNING_RATE = 5e-5           # With proper warmup, can go higher
TRAIN_ITERS = 150000   # [Paper] 150K iters
ADAM_WEIGHT_DECAY = 0.01
ADAM_BETAS = (0.9, 0.999)

# ----- Mixed Precision (RTX 3050 4GB optimization) -----
USE_AMP = False                 # FP16: -40% VRAM, +1.5x speed
GRADIENT_ACCUM_STEPS = 1       # Gradient accumulation (1=disabled)

# ----- Learning Rate Schedule -----
LR_SCHEDULER = "cosine"        # cosine / none
LR_WARMUP_STEPS = 2000         # Gentler warmup for deeper model

# ----- Data Split (Trestle: only 1400 samples) -----
# [Paper] used 2:1:2 (40%:20%:40%) on their larger datasets
# For Trestle's 1400 samples: 60%:20%:20% gives more training data
TRAIN_SPLIT = 0.7              # 980 samples for training (was 0.6/840)
VAL_SPLIT = 0.15               # 210 samples for validation
TEST_SPLIT = 0.15              # 210 samples for testing

# ----- AMR Classifier -----
CLASSIFIER_LR = 0.001
CLASSIFIER_EPOCHS = 200
CLASSIFIER_BATCH = 64

# ----- Paths -----
DATA_DIR = "data"
CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
TRESTLE_DATA_FILE = f"{DATA_DIR}/trestle_dataset.npz"
PROCESSED_DATA_FILE = f"{DATA_DIR}/mel_spectrograms.pt"
SIMULATED_DATA_FILE = f"{DATA_DIR}/simulated_dataset.npz"
DIFFUSION_CKPT = f"{CKPT_DIR}/mel_diffusion.pt"
CLASSIFIER_CKPT = f"{CKPT_DIR}/amr_classifier.pt"

# ----- Environment -----
DEVICE = "cuda"
NUM_WORKERS = 4
SEED = 42


