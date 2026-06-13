import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import *


class AMRClassifier(nn.Module):
    """Automatic Modulation Recognition classifier.
    
    Based on paper description:
    "Feature extraction capability, combined with Batch Normalization
     to accelerate convergence... reduced via global average pooling,
     softmax function."
    """
    
    def __init__(self, num_classes=NUM_MODULATIONS, in_channels=1):
        super().__init__()
        
        # CNN feature extractor
        self.features = nn.Sequential(
            # Conv1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Conv2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Conv3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Conv4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling (paper)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    
    def forward(self, x):
        x = self.features(x)  # [B, 256, 1, 1]
        x = self.classifier(x)  # [B, num_classes]
        return x


class AMRDataset(torch.utils.data.Dataset):
    """Dataset for Mel spectrograms with labels."""
    
    def __init__(self, mel_data, labels, snrs=None):
        self.mel_data = mel_data  # [N, 1, H, W] or [N, H, W]
        self.labels = labels
        self.snrs = snrs
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        mel = self.mel_data[idx]
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)  # add channel dim
        label = self.labels[idx]
        return mel, label


def train_epoch_amp(model, loader, optimizer, criterion, device, scaler):
    """Train one epoch with Automatic Mixed Precision (FP16)."""
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def train_classifier(model, train_loader, val_loader, device, epochs=None, lr=None):
    """Train AMR classifier."""
    if epochs is None: epochs = CLASSIFIER_EPOCHS
    if lr is None: lr = CLASSIFIER_LR
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()
        
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f'Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), CLASSIFIER_CKPT)
    
    print(f'Best validation accuracy: {best_acc:.4f}')
    return best_acc


if __name__ == '__main__':
    model = AMRClassifier()
    total_params = sum(p.numel() for p in model.parameters())
    print(f'AMR Classifier: {total_params:,} parameters')
    x = torch.randn(4, 1, 128, 64)
    out = model(x)
    print(f'Input: {x.shape} -> Output: {out.shape}')
