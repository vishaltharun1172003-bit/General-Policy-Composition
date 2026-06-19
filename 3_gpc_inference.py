"""
3_gpc_inference.py
------------------
GPC Inference: combines Policy 1 (image) + Policy 2 (state)
at each DDPM denoising step:

    noise = w * noise_from_policy1(image) + (1-w) * noise_from_policy2(state)

Sweeps w from 0.0 to 1.0 in steps of 0.1
Saves success rate for each w to results.json
"""

import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import gym_pusht
import cv2
import json
from pathlib import Path

# =========================
# CONFIG
# =========================
POLICY1_PATH   = "policy1_image.pt"
POLICY2_PATH   = "policy2_state.pt"
RESULTS_PATH   = "results.json"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

NUM_EPISODES   = 50          # episodes per weight value
MAX_STEPS      = 300
IMAGE_SIZE     = 96
SUCCESS_THRESH = 0.5         # same as collect_data.py

T              = 100         # diffusion timesteps (must match training)
ACTION_DIM     = 2
FEATURE_DIM    = 256
STATE_DIM      = 2

WEIGHTS        = [round(w, 1) for w in np.arange(0.0, 1.1, 0.1)]  # [0.0, 0.1, ..., 1.0]

# =========================
# COPY MODEL DEFINITIONS
# (must match training files exactly)
# =========================

# --- Policy 1: IMAGE ---
class CNNEncoder(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, feature_dim),
            nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class NoisePredictorMLP_Image(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM, t_dim=64):
        super().__init__()
        self.t_embed = nn.Sequential(
            nn.Linear(1, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        in_dim = feature_dim + action_dim + t_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Linear(512, 512),   nn.ReLU(),
            nn.Linear(512, 256),   nn.ReLU(),
            nn.Linear(256, action_dim),
        )
    def forward(self, features, noisy_action, t):
        t_norm = (t.float() / 100.0).unsqueeze(-1)
        t_emb  = self.t_embed(t_norm)
        x = torch.cat([features, noisy_action, t_emb], dim=-1)
        return self.mlp(x)

class ImagePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = CNNEncoder(FEATURE_DIM)
        self.noise_pred = NoisePredictorMLP_Image(FEATURE_DIM, ACTION_DIM)
    def forward(self, image, noisy_action, t):
        features = self.encoder(image)
        return self.noise_pred(features, noisy_action, t)

# --- Policy 2: STATE ---
class StateEncoder(nn.Module):
    def __init__(self, state_dim=STATE_DIM, feature_dim=FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),  nn.ReLU(),
            nn.Linear(64, 128),        nn.ReLU(),
            nn.Linear(128, feature_dim), nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class NoisePredictorMLP_State(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM, t_dim=64):
        super().__init__()
        self.t_embed = nn.Sequential(
            nn.Linear(1, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        in_dim = feature_dim + action_dim + t_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Linear(512, 512),   nn.ReLU(),
            nn.Linear(512, 256),   nn.ReLU(),
            nn.Linear(256, action_dim),
        )
    def forward(self, features, noisy_action, t):
        t_norm = (t.float() / 100.0).unsqueeze(-1)
        t_emb  = self.t_embed(t_norm)
        x = torch.cat([features, noisy_action, t_emb], dim=-1)
        return self.mlp(x)

class StatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = StateEncoder(STATE_DIM, FEATURE_DIM)
        self.noise_pred = NoisePredictorMLP_State(FEATURE_DIM, ACTION_DIM)
    def forward(self, state, noisy_action, t):
        features = self.encoder(state)
        return self.noise_pred(features, noisy_action, t)

# =========================
# LOAD MODELS
# =========================
def load_models():
    print(f"Loading Policy 1 from: {POLICY1_PATH}")
    ckpt1 = torch.load(POLICY1_PATH, map_location=DEVICE)
    policy1 = ImagePolicy().to(DEVICE)
    policy1.load_state_dict(ckpt1["model_state_dict"])
    policy1.eval()

    # action normalization stats from policy1
    action_min = ckpt1["action_min"]   # numpy (2,)
    action_max = ckpt1["action_max"]   # numpy (2,)

    print(f"Loading Policy 2 from: {POLICY2_PATH}")
    ckpt2 = torch.load(POLICY2_PATH, map_location=DEVICE)
    policy2 = StatePolicy().to(DEVICE)
    policy2.load_state_dict(ckpt2["model_state_dict"])
    policy2.eval()

    # state normalization stats from policy2
    state_min = ckpt2["state_min"]     # numpy (2,)
    state_max = ckpt2["state_max"]     # numpy (2,)

    print("Both policies loaded.\n")
    return policy1, policy2, action_min, action_max, state_min, state_max

# =========================
# PREPROCESSING HELPERS
# =========================
def preprocess_image(img_uint8):
    """(96,96,3) uint8 -> (1,3,96,96) float32 tensor on DEVICE"""
    if img_uint8.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img_uint8 = cv2.resize(img_uint8, (IMAGE_SIZE, IMAGE_SIZE))
    img = img_uint8.astype(np.float32) / 255.0          # [0,1]
    img = np.transpose(img, (2, 0, 1))                   # (3,96,96)
    return torch.from_numpy(img).unsqueeze(0).to(DEVICE) # (1,3,96,96)

def preprocess_state(agent_pos, state_min, state_max):
    """(2,) numpy -> (1,2) normalized tensor on DEVICE"""
    s = agent_pos.astype(np.float32)
    s_norm = 2.0 * (s - state_min) / (state_max - state_min + 1e-8) - 1.0
    return torch.from_numpy(s_norm).unsqueeze(0).to(DEVICE)  # (1,2)

def denormalize_action(action_norm, action_min, action_max):
    """(1,2) tensor [-1,1] -> numpy (2,) in [0,512]"""
    a = action_norm.squeeze(0).cpu().numpy()
    a = (a + 1.0) / 2.0 * (action_max - action_min + 1e-8) + action_min
    return np.clip(a, 0, 512)

# =========================
# DDPM SCHEDULE (same as training)
# =========================
def make_ddpm_schedule(T=100, device=DEVICE):
    betas      = torch.linspace(1e-4, 0.02, T, device=device)
    alphas     = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars

# =========================
# GPC DENOISING LOOP
# =========================
@torch.no_grad()
def gpc_sample_action(policy1, policy2,
                      image_tensor, state_tensor,
                      betas, alphas, alpha_bars,
                      w, T=100):
    """
    Run reverse diffusion with GPC blending.

    At each step t (T-1 -> 0):
        noise_pred = w * policy1(image, x_t, t)
                   + (1-w) * policy2(state, x_t, t)

    Returns denoised action as (1, 2) tensor in normalized space.
    """
    # start from pure noise
    x_t = torch.randn(1, ACTION_DIM, device=DEVICE)

    for t_val in reversed(range(T)):
        t_tensor = torch.tensor([t_val], device=DEVICE)

        # each expert predicts noise
        noise1 = policy1(image_tensor, x_t, t_tensor)  # (1,2)
        noise2 = policy2(state_tensor, x_t, t_tensor)  # (1,2)

        # GPC blend
        noise_pred = w * noise1 + (1.0 - w) * noise2   # (1,2)

        # DDPM reverse step
        beta_t      = betas[t_val]
        alpha_t     = alphas[t_val]
        alpha_bar_t = alpha_bars[t_val]

        # x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * noise_pred)
        #         + sqrt(beta_t) * z   (z=0 at t=0)
        coef = beta_t / torch.sqrt(1.0 - alpha_bar_t)
        x_prev = (1.0 / torch.sqrt(alpha_t)) * (x_t - coef * noise_pred)

        if t_val > 0:
            z      = torch.randn_like(x_t)
            x_prev = x_prev + torch.sqrt(beta_t) * z

        x_t = x_prev

    return x_t  # (1,2) in normalized action space

# =========================
# EVALUATE ONE WEIGHT
# =========================
def evaluate_weight(w, policy1, policy2,
                    action_min, action_max,
                    state_min, state_max,
                    betas, alphas, alpha_bars):

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    success_count = 0

    for ep in range(NUM_EPISODES):
        obs, info = env.reset()
        episode_max_reward = 0.0

        for step in range(MAX_STEPS):
            # preprocess observations
            image_tensor = preprocess_image(obs["pixels"])
            state_tensor = preprocess_state(
                np.array(obs["agent_pos"], dtype=np.float32),
                state_min, state_max
            )

            # GPC denoising -> normalized action
            action_norm = gpc_sample_action(
                policy1, policy2,
                image_tensor, state_tensor,
                betas, alphas, alpha_bars,
                w, T
            )

            # denormalize -> env action [0,512]
            action = denormalize_action(action_norm, action_min, action_max)

            obs, reward, done, truncated, info = env.step(action)

            if float(reward) > episode_max_reward:
                episode_max_reward = float(reward)

            if done or truncated:
                break

        if episode_max_reward >= SUCCESS_THRESH:
            success_count += 1

    env.close()

    success_rate = success_count / NUM_EPISODES
    return success_rate

# =========================
# MAIN
# =========================
def main():
    print("=" * 50)
    print("GPC Inference")
    print("=" * 50)
    print(f"Device      : {DEVICE}")
    print(f"Episodes/w  : {NUM_EPISODES}")
    print(f"Max steps   : {MAX_STEPS}")
    print(f"Weights     : {WEIGHTS}")
    print(f"T (diffusion): {T}")
    print()

    # load models + normalization stats
    policy1, policy2, action_min, action_max, state_min, state_max = load_models()

    # build DDPM schedule once (reused for all weights)
    betas, alphas, alpha_bars = make_ddpm_schedule(T, DEVICE)

    results = {}

    for w in WEIGHTS:
        print(f"[w={w:.1f}] Evaluating {NUM_EPISODES} episodes...", end=" ", flush=True)

        success_rate = evaluate_weight(
            w, policy1, policy2,
            action_min, action_max,
            state_min, state_max,
            betas, alphas, alpha_bars
        )

        results[str(w)] = success_rate
        print(f"Success rate: {success_rate*100:.1f}%")

    # save
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # summary
    print()
    print("=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(f"w=0.0  (state only) : {results['0.0']*100:.1f}%")
    print(f"w=1.0  (image only) : {results['1.0']*100:.1f}%")
    best_w = max(results, key=results.get)
    print(f"Best w={best_w}         : {results[best_w]*100:.1f}%")
    print(f"Saved to: {RESULTS_PATH}")
    print("=" * 50)

if __name__ == "__main__":
    main()