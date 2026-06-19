"""
2b_train_policy2_state.py
--------------------------
Train Policy 2: STATE-based Diffusion Policy
Input  : state (agent_x, agent_y) -> MLP -> features
Output : predicted noise for action diffusion
Saves  : policy2_state.pt

KEY DIFFERENCE from Policy 1:
- No CNN, no image
- Only sees 2 numbers (x, y position)
- Simpler network
- Different errors than Policy 1
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

# =========================
# CONFIG
# =========================
DATASET_PATH   = "dataset.npz"
SAVE_PATH      = "policy2_state.pt"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# training
NUM_EPOCHS     = 150
BATCH_SIZE     = 256
LR             = 1e-4

# diffusion
T              = 100
ACTION_DIM     = 2
STATE_DIM      = 2
FEATURE_DIM    = 256

print(f"Device: {DEVICE}")

# =========================
# DATASET
# =========================
class PushTStateDataset(Dataset):
    def __init__(self, path):
        data = np.load(path)

        # state: (N, 2) normalize to [-1, 1]
        states = data["state_obs"].astype(np.float32)
        self.state_min = states.min(axis=0)
        self.state_max = states.max(axis=0)
        self.states = torch.from_numpy(
            2.0 * (states - self.state_min) /
            (self.state_max - self.state_min + 1e-8) - 1.0
        )

        # actions: (N, 2) normalize to [-1, 1]
        actions = data["actions"].astype(np.float32)
        self.action_min = actions.min(axis=0)
        self.action_max = actions.max(axis=0)
        self.actions = torch.from_numpy(
            2.0 * (actions - self.action_min) /
            (self.action_max - self.action_min + 1e-8) - 1.0
        )

        print(f"Dataset loaded: {len(self.states)} samples")
        print(f"State shape : {self.states.shape}")
        print(f"Action shape: {self.actions.shape}")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]

# =========================
# STATE ENCODER
# simple MLP, no CNN needed
# =========================
class StateEncoder(nn.Module):
    def __init__(self, state_dim=STATE_DIM, feature_dim=FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)

# =========================
# NOISE PREDICTOR MLP
# same structure as Policy 1
# =========================
class NoisePredictorMLP(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM, t_dim=64):
        super().__init__()

        self.t_embed = nn.Sequential(
            nn.Linear(1, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )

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
        t_norm = (t.float() / 100.0).unsqueeze(-1)
        t_emb  = self.t_embed(t_norm)
        x = torch.cat([features, noisy_action, t_emb], dim=-1)
        return self.mlp(x)

# =========================
# FULL POLICY 2 (STATE)
# =========================
class StatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = StateEncoder(STATE_DIM, FEATURE_DIM)
        self.noise_pred = NoisePredictorMLP(FEATURE_DIM, ACTION_DIM)

    def forward(self, state, noisy_action, t):
        features = self.encoder(state)
        noise    = self.noise_pred(features, noisy_action, t)
        return noise

# =========================
# DIFFUSION TRAINING STEP
# =========================
def diffusion_train_step(policy, state, action, T=100):
    B = action.shape[0]

    t = torch.randint(0, T, (B,), device=DEVICE)
    noise = torch.randn_like(action)

    betas      = torch.linspace(1e-4, 0.02, T, device=DEVICE)
    alphas     = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    ab = alpha_bars[t].unsqueeze(-1)

    noisy_action = torch.sqrt(ab) * action + torch.sqrt(1 - ab) * noise
    pred_noise   = policy(state, noisy_action, t)

    loss = nn.functional.mse_loss(pred_noise, noise)
    return loss

# =========================
# MAIN TRAINING LOOP
# =========================
def main():
    print("=" * 50)
    print("Training Policy 2: STATE-based")
    print("=" * 50)
    print(f"Device    : {DEVICE}")
    print(f"Epochs    : {NUM_EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"LR        : {LR}")
    print()

    dataset    = PushTStateDataset(DATASET_PATH)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )

    policy    = StatePolicy().to(DEVICE)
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

        for state, action in dataloader:
            state  = state.to(DEVICE)
            action = action.to(DEVICE)

            loss = diffusion_train_step(policy, state, action, T)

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

    torch.save({
        "model_state_dict" : policy.state_dict(),
        "state_min"        : dataset.state_min,
        "state_max"        : dataset.state_max,
        "action_min"       : dataset.action_min,
        "action_max"       : dataset.action_max,
        "config": {
            "feature_dim"  : FEATURE_DIM,
            "action_dim"   : ACTION_DIM,
            "state_dim"    : STATE_DIM,
            "T"            : T,
        }
    }, SAVE_PATH)

    print()
    print("=" * 50)
    print(f"Policy 2 (STATE) saved to: {SAVE_PATH}")
    print(f"Best loss: {best_loss:.6f}")
    print("=" * 50)

if __name__ == "__main__":
    main()