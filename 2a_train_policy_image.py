"""
2a_train_policy1_image.py
--------------------------
Train Policy 1: IMAGE-based Diffusion Policy
Input  : image (96x96x3) -> CNN -> features
Output : predicted noise for action diffusion
Saves  : policy1_image.pt
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import math

# =========================
# CONFIG
# =========================
DATASET_PATH   = "dataset.npz"
SAVE_PATH      = "policy1_image.pt"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# training
NUM_EPOCHS     = 150
BATCH_SIZE     = 256
LR             = 1e-4

# diffusion
T              = 100       # number of diffusion timesteps
ACTION_DIM     = 2         # (x, y) action
FEATURE_DIM    = 256       # CNN output feature size

print(f"Device: {DEVICE}")

# =========================
# DATASET
# =========================
class PushTImageDataset(Dataset):
    def __init__(self, path):
        data = np.load(path)
        # image: (N, 96, 96, 3) uint8 -> float32 normalized
        self.images  = torch.from_numpy(
            data["image_obs"].astype(np.float32) / 255.0
        ).permute(0, 3, 1, 2)   # (N, 3, 96, 96)

        # actions: (N, 2) normalize to [-1, 1]
        actions = data["actions"].astype(np.float32)
        self.action_min = actions.min(axis=0)
        self.action_max = actions.max(axis=0)
        self.actions = torch.from_numpy(
            2.0 * (actions - self.action_min) /
            (self.action_max - self.action_min + 1e-8) - 1.0
        )

        print(f"Dataset loaded: {len(self.images)} samples")
        print(f"Image shape : {self.images.shape}")
        print(f"Action shape: {self.actions.shape}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.actions[idx]

# =========================
# CNN ENCODER (image -> features)
# =========================
class CNNEncoder(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            # (3, 96, 96)
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # (32, 48, 48)
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # (64, 24, 24)
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # (128, 12, 12)
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),# (256, 6, 6)
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                     # (256, 1, 1)
            nn.Flatten(),                                # (256,)
            nn.Linear(256, feature_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)

# =========================
# NOISE PREDICTOR MLP
# input: [features, noisy_action, timestep_embedding]
# output: predicted noise (ACTION_DIM)
# =========================
class NoisePredictorMLP(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM, t_dim=64):
        super().__init__()

        # timestep embedding
        self.t_embed = nn.Sequential(
            nn.Linear(1, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )

        # main MLP
        in_dim = feature_dim + action_dim + t_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, features, noisy_action, t):
        # t: (B,) -> normalize to [0,1]
        t_norm = (t.float() / 100.0).unsqueeze(-1)  # (B, 1)
        t_emb  = self.t_embed(t_norm)               # (B, t_dim)

        x = torch.cat([features, noisy_action, t_emb], dim=-1)
        return self.mlp(x)

# =========================
# FULL POLICY 1 (IMAGE)
# =========================
class ImagePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder       = CNNEncoder(FEATURE_DIM)
        self.noise_pred    = NoisePredictorMLP(FEATURE_DIM, ACTION_DIM)

    def forward(self, image, noisy_action, t):
        features = self.encoder(image)               # (B, feature_dim)
        noise    = self.noise_pred(features, noisy_action, t)
        return noise

# =========================
# DIFFUSION TRAINING STEP
# =========================
def diffusion_train_step(policy, image, action, T=100):
    B = action.shape[0]

    # sample random timestep
    t = torch.randint(0, T, (B,), device=DEVICE)

    # sample noise
    noise = torch.randn_like(action)

    # noise schedule (linear beta)
    betas      = torch.linspace(1e-4, 0.02, T, device=DEVICE)
    alphas     = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    # get alpha_bar for each t
    ab = alpha_bars[t].unsqueeze(-1)   # (B, 1)

    # forward diffusion: add noise to action
    noisy_action = torch.sqrt(ab) * action + torch.sqrt(1 - ab) * noise

    # predict noise
    pred_noise = policy(image, noisy_action, t)

    # loss = MSE between predicted and actual noise
    loss = nn.functional.mse_loss(pred_noise, noise)
    return loss

# =========================
# MAIN TRAINING LOOP
# =========================
def main():
    print("=" * 50)
    print("Training Policy 1: IMAGE-based")
    print("=" * 50)
    print(f"Device    : {DEVICE}")
    print(f"Epochs    : {NUM_EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"LR        : {LR}")
    print()

    # dataset
    dataset    = PushTImageDataset(DATASET_PATH)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )

    # model
    policy    = ImagePolicy().to(DEVICE)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS
    )

    total_params = sum(p.numel() for p in policy.parameters())
    print(f"Model parameters: {total_params:,}")
    print()

    best_loss = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        policy.train()
        epoch_loss = 0.0

        for image, action in dataloader:
            image  = image.to(DEVICE)
            action = action.to(DEVICE)

            loss = diffusion_train_step(policy, image, action, T)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(dataloader)

        if avg_loss < best_loss:
            best_loss = avg_loss

        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
                  f"Loss: {avg_loss:.6f} | "
                  f"Best: {best_loss:.6f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f}")

    # save
    torch.save({
        "model_state_dict" : policy.state_dict(),
        "action_min"       : dataset.action_min,
        "action_max"       : dataset.action_max,
        "config": {
            "feature_dim"  : FEATURE_DIM,
            "action_dim"   : ACTION_DIM,
            "T"            : T,
        }
    }, SAVE_PATH)

    print()
    print("=" * 50)
    print(f"Policy 1 (IMAGE) saved to: {SAVE_PATH}")
    print(f"Best loss: {best_loss:.6f}")
    print("=" * 50)

if __name__ == "__main__":
    main()