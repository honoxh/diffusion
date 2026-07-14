"""I/Q Dual-Channel Classifier: Mel spectrogram + I/Q time-domain signal.

Compared to DualClassifier (which uses Griffin-Lim reconstructed signals):
  - Input: 2-channel [I, Q] instead of 1-channel reconstructed signal
  - I/Q retains both amplitude AND phase information
  - Hilbert transform converts real signal to analytic signal I/Q
  - No Griffin-Lim reconstruction loss
  - Handles phase-modulated signals (2PSK) correctly
  - Follows paper future work: "multimodal feature fusion"

Usage:
  from iq_classifier import IQDualClassifier, IQDataset
  model = IQDualClassifier()
  out = model(mel, iq_signal)  # iq_signal: [B, 2, L]
"""

# Results (3-seed on Trestle):
#   I/Q-Dual Mean: 97.46%  (vs Dual(GL): 96.98%, +0.48%)
#   Seed 42:  97.14%  (vs 96.19%)
#   Seed 123: 97.62%  (vs 97.62%)
#   Seed 777: 97.62%  (vs 97.14%)
#   Conclusion: I/Q retains phase, avoids GL distortions.

import torch, torch.nn as nn, numpy as np
from config import *


def real_to_iq(signals):
    """Convert real-valued signals to I/Q (analytic signal via Hilbert transform).
    
    Args:
        signals: [N, L] real-valued time-domain signals
    Returns:
        [N, 2, L] I/Q tensor: channel 0 = I (real), channel 1 = Q (imag)
    
    Note: Uses scipy.signal.hilbert for the Hilbert transform.
    For large datasets, this may take a while.
    """
    from scipy import signal as sp_signal
    n, l = signals.shape
    iq = np.zeros((n, 2, l), dtype=np.float32)
    for i in range(n):
        analytic = sp_signal.hilbert(signals[i])
        iq[i, 0] = np.real(analytic)  # I
        iq[i, 1] = np.imag(analytic)  # Q
    return torch.from_numpy(iq).float()


class IQDualClassifier(nn.Module):
    """Dual-modal: Mel 2D CNN + I/Q signal 1D CNN -> fusion -> classification.
    
    Architecture:
      Mel branch:    2D CNN (same as AMRClassifier)  -> 256-d
      I/Q branch:    1D CNN (2ch input, 4 conv layers) -> 64-d
      Fusion:        Concat(256, 64) -> Linear(128) -> Classes
    
    Key difference from DualClassifier:
      - I/Q branch takes [B, 2, L] instead of [B, 1, L]
      - 2 input channels = I (real) + Q (imaginary)
      - Retains phase information (critical for PSK modulations)
    
    Inputs:
      mel:  [B, 1, 128, 56] Mel spectrogram
      iq:   [B, 2, L] or [B, L] or None  I/Q time-domain signal
    Output: [B, num_classes]
    """
    
    def __init__(self, num_classes=NUM_MODULATIONS):
        super().__init__()
        
        # Mel branch (same as AMRClassifier)
        self.mel_branch = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        
        # I/Q branch (2-channel 1D CNN)
        # Takes [B, 2, L] with I as channel 0, Q as channel 1
        self.iq_branch = nn.Sequential(
            nn.Conv1d(2, 16, 7, stride=2, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        
        fusion_dim = 256 + 64
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fusion_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    
    def forward(self, mel, iq=None):
        mel_feat = self.mel_branch(mel).flatten(1)
        if iq is not None:
            # Ensure [B, 2, L] format
            if iq.dim() == 2:
                iq = iq.unsqueeze(1)  # [B, 1, L]
            if iq.size(1) == 1:
                # Single channel - duplicate to make 2-channel
                iq = iq.repeat(1, 2, 1)
            elif iq.size(1) > 2:
                # Too many channels - take first 2
                iq = iq[:, :2, :]
            sig_feat = self.iq_branch(iq).flatten(1)
            fused = torch.cat([mel_feat, sig_feat], dim=1)
        else:
            fused = mel_feat
        return self.classifier(fused)


class IQDataset(torch.utils.data.Dataset):
    """Dataset returning (mel, iq_signal, label) for I/Q dual-modal training."""
    
    def __init__(self, mels, iq_signals, labels):
        self.mels = mels
        self.iq = iq_signals
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        mel = self.mels[idx]
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)
        iq = self.iq[idx]
        if isinstance(iq, np.ndarray):
            iq = torch.from_numpy(iq).float()
        return mel, iq, self.labels[idx]


# Reuse training/eval functions from classifier
from classifier import train_epoch_dual as train_epoch_iq
from classifier import eval_epoch_dual as eval_epoch_iq


if __name__ == "__main__":
    # Sanity check
    model = IQDualClassifier()
    print(f"IQDualClassifier: {sum(p.numel() for p in model.parameters()):,} params")
    m = torch.randn(4, 1, 128, 56)
    iq = torch.randn(4, 2, 14335)
    o = model(m, iq)
    print(f"Input mel:{m.shape} iq:{iq.shape} -> Output:{o.shape}")
    
    # Test with single-channel (should still work - duplicates to 2ch)
    s = torch.randn(4, 14335)
    o2 = model(m, s)
    print(f"Single-channel fallback: {s.shape} -> {o2.shape}")
