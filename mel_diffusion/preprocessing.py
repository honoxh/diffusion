"""
Signal <-> Mel spectrogram conversion pipeline.

Paper: "time-domain signals -> STFT -> Mel filterbanks -> Mel spectrogram"
"""

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
from config import *


class MelProcessor:
    """Signal <-> Mel spectrogram conversion pipeline."""
    
    def __init__(self, sample_rate=None, n_fft=None, hop_length=None, 
                 n_mels=None, f_min=None, f_max=None, device="cpu"):
        self.sample_rate = sample_rate or SAMPLE_RATE
        self.n_fft = n_fft or N_FFT
        self.hop_length = hop_length or HOP_LENGTH
        self.n_mels = n_mels or N_MELS
        self.f_min = f_min or F_MIN
        self.f_max = f_max or F_MAX
        self.device = device
        self.mel_fb = None  # will be created on first use (lazy)
    
    def _ensure_fb(self, device="cpu"):
        if self.mel_fb is not None and self.mel_fb.device == torch.device(device):
            return
        self.mel_fb = AF.melscale_fbanks(
            n_freqs=self.n_fft // 2 + 1,
            f_min=self.f_min,
            f_max=self.f_max,
            n_mels=self.n_mels,
            sample_rate=self.sample_rate,
        )  # [n_freqs, n_mels]
        self.mel_fb = self.mel_fb.to(device)
    
    def signal_to_mel(self, signal):
        """Convert time-domain signal to Mel spectrogram (log scale).
        
        Returns: [1, n_mels, time] tensor
        """
        if isinstance(signal, np.ndarray):
            signal = torch.from_numpy(signal).float()
        if signal.dim() == 1:
            signal = signal.unsqueeze(0)
        
        dev = signal.device
        self._ensure_fb(dev)
        
        # STFT
        spec = torch.stft(
            signal,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=torch.hann_window(self.n_fft).to(dev),
            return_complex=True,
        )  # [1, n_freqs, time]
        
        # Power spectrogram
        power_spec = spec.abs() ** 2  # [1, n_freqs, time]
        
        # Apply Mel filterbank: mel = fb^T @ power
        fb = self.mel_fb  # [n_freqs, n_mels]
        mel_spec = torch.matmul(fb.transpose(0, 1), power_spec.squeeze(0))  # [n_mels, time]
        mel_spec = mel_spec.unsqueeze(0)  # [1, n_mels, time]
        
        # Log scale
        mel_spec = torch.log10(torch.clamp(mel_spec, min=1e-10))
        
        # Normalize to roughly [-1, 1] using fixed reference levels
        # (log10 power spectra typically range from -5 to 0)
        mel_spec = (mel_spec + 3.0) / 3.0  # maps [-5, 1] to roughly [-0.67, 1.33]
        mel_spec = mel_spec.clamp(-1.0, 1.0)
        
        return mel_spec  # [1, n_mels, time]
    
    def mel_to_signal(self, mel_spec, n_iter=None):
        """Convert Mel spectrogram back to time-domain signal via Griffin-Lim."""
        if isinstance(mel_spec, np.ndarray):
            mel_spec = torch.from_numpy(mel_spec).float()
        if mel_spec.dim() == 2:
            mel_spec = mel_spec.unsqueeze(0)
        
        n_iter = n_iter or GRIFFIN_LIM_ITER
        dev = mel_spec.device
        self._ensure_fb(dev)
        
        # Denormalize (approximate inverse of [-1,1] normalization)
        # Denormalize: inverse of (mel + 3.0) / 3.0 normalization
        mel_lin = 10 ** (mel_spec * 3.0 - 3.0)
        
        # Invert Mel: power_spec = fb @ mel  (simple projection)
        # fb: [n_freqs, n_mels], mel: [n_mels, time]
        fb = self.mel_fb  # [n_freqs, n_mels]
        power_spec = torch.matmul(fb, mel_lin.squeeze(0))  # [n_freqs, time]
        power_spec = power_spec.unsqueeze(0)  # [1, n_freqs, time]
        power_spec = torch.clamp(power_spec, min=0)
        
        # Griffin-Lim
        spec_amplitude = torch.sqrt(power_spec)
        # Signal length for reconstruction (from actual data or conservative estimate)
        n_length = mel_spec.shape[-1] * HOP_LENGTH - 1
        signal = AF.griffinlim(
            spec_amplitude,
            window=torch.hann_window(self.n_fft).to(dev),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            power=1,
            n_iter=n_iter,
            momentum=0.99,
            length=n_length,
            rand_init=False,
        )  # [1, T] or [T]
        
        return signal.squeeze(0)


def pad_to_patch(mel_spec, patch_size=None):
    """Pad Mel spectrogram so dimensions are divisible by patch_size."""
    if patch_size is None:
        patch_size = PATCH_SIZE
    _, n_mels, n_time = mel_spec.shape
    pad_mel = (patch_size - n_mels % patch_size) % patch_size
    pad_time = (patch_size - n_time % patch_size) % patch_size
    if pad_mel > 0 or pad_time > 0:
        mel_spec = torch.nn.functional.pad(mel_spec, (0, pad_time, 0, pad_mel))
    return mel_spec


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from signal_generator import generate_modulation_signal
    
    processor = MelProcessor()
    sig = generate_modulation_signal("4PSK")
    mel = processor.signal_to_mel(sig)
    print(f"Mel spectrogram shape: {mel.shape}")
    
    sig_recon = processor.mel_to_signal(mel)
    print(f"Reconstructed signal shape: {sig_recon.shape}")
    
    plt.figure(figsize=(12, 4))
    plt.subplot(131)
    plt.specgram(sig[:8192], NFFT=256, Fs=SAMPLE_RATE)
    plt.title("Original")
    plt.subplot(132)
    plt.imshow(mel.squeeze(0).numpy(), aspect="auto", origin="lower")
    plt.title("Mel Spectrogram")
    plt.colorbar()
    plt.subplot(133)
    plt.specgram(sig_recon[:8192].numpy(), NFFT=256, Fs=SAMPLE_RATE)
    plt.title("Reconstructed (Griffin-Lim)")
    plt.tight_layout()
    plt.savefig("results/mel_example.png", dpi=150)
    plt.close()
    print("Preprocessing OK. Saved mel_example.png")
