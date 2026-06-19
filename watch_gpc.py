"""
watch_gpc.py
------------
Visually watch the GPC policy controlling the PushT robot.
Opens a pygame window so you can see the agent move in real time.

Runs 3 episodes each for:
  w=0.0  → state only  (Expert B)
  w=0.5  → GPC blend   (both experts)
  w=1.0  → image only  (Expert A)
"""

import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import gym_pusht
import cv2
import time

# =========================
# CONFIG
# =========================
POLICY1_PATH   = "policy1_image.pt"
POLICY2_PATH   = "policy2_state.pt"
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

NUM_EPISODES   = 3
MAX_STEPS      = 300
IMAGE_SIZE     = 96
SUCCESS_THRESH = 0.5

T              = 100
ACTION_DIM     = 2
FEATURE_DIM    = 256
STATE_DIM      = 2

WEIGHTS        = [0.0, 0.5, 1.0]
WEIGHT_LABELS  = {
    0.0: "STATE ONLY  (Expert B)",
    0.5: "GPC BLEND   (w=0.5)",
    1.0: "IMAGE ONLY  (Expert A)",
}

# slow down rendering so you can actually see what's happening
# 0.0 = as fast as possible, 0.05 = slight pause each step
STEP_DELAY     = 0.02   # seconds between steps

# =========================
# MODEL DEFINITIONS (same as training)
# =========================
class CNNEncoder(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, feature_dim), nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class NoisePredictorMLP_Image(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM, t_dim=64):
        super().__init__()
        self.t_embed = nn.Sequential(
            nn.Linear(1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim),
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
        return self.mlp(torch.cat([features, noisy_action, t_emb], dim=-1))

class ImagePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = CNNEncoder(FEATURE_DIM)
        self.noise_pred = NoisePredictorMLP_Image(FEATURE_DIM, ACTION_DIM)
    def forward(self, image, noisy_action, t):
        return self.noise_pred(self.encoder(image), noisy_action, t)

class StateEncoder(nn.Module):
    def __init__(self, state_dim=STATE_DIM, feature_dim=FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),    nn.ReLU(),
            nn.Linear(64, 128),          nn.ReLU(),
            nn.Linear(128, feature_dim), nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class NoisePredictorMLP_State(nn.Module):
    def __init__(self, feature_dim=FEATURE_DIM, action_dim=ACTION_DIM, t_dim=64):
        super().__init__()
        self.t_embed = nn.Sequential(
            nn.Linear(1, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim),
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
        return self.mlp(torch.cat([features, noisy_action, t_emb], dim=-1))

class StatePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = StateEncoder(STATE_DIM, FEATURE_DIM)
        self.noise_pred = NoisePredictorMLP_State(FEATURE_DIM, ACTION_DIM)
    def forward(self, state, noisy_action, t):
        return self.noise_pred(self.encoder(state), noisy_action, t)

# =========================
# LOAD MODELS
# =========================
def load_models():
    print(f"Loading Policy 1 (image) from: {POLICY1_PATH}")
    ckpt1    = torch.load(POLICY1_PATH, map_location=DEVICE, weights_only=False)
    policy1  = ImagePolicy().to(DEVICE)
    policy1.load_state_dict(ckpt1["model_state_dict"])
    policy1.eval()
    action_min = ckpt1["action_min"]
    action_max = ckpt1["action_max"]

    print(f"Loading Policy 2 (state) from: {POLICY2_PATH}")
    ckpt2    = torch.load(POLICY2_PATH, map_location=DEVICE, weights_only=False)
    policy2  = StatePolicy().to(DEVICE)
    policy2.load_state_dict(ckpt2["model_state_dict"])
    policy2.eval()
    state_min = ckpt2["state_min"]
    state_max = ckpt2["state_max"]

    print("Both policies loaded.\n")
    return policy1, policy2, action_min, action_max, state_min, state_max

# =========================
# HELPERS
# =========================
def preprocess_image(img_uint8):
    if img_uint8.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img_uint8 = cv2.resize(img_uint8, (IMAGE_SIZE, IMAGE_SIZE))
    img = img_uint8.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0).to(DEVICE)

def preprocess_state(agent_pos, state_min, state_max):
    s = agent_pos.astype(np.float32)
    s_norm = 2.0 * (s - state_min) / (state_max - state_min + 1e-8) - 1.0
    return torch.from_numpy(s_norm).unsqueeze(0).to(DEVICE)

def denormalize_action(action_norm, action_min, action_max):
    a = action_norm.squeeze(0).cpu().numpy()
    a = (a + 1.0) / 2.0 * (action_max - action_min + 1e-8) + action_min
    return np.clip(a, 0, 512)

def make_ddpm_schedule(T=100, device=DEVICE):
    betas      = torch.linspace(1e-4, 0.02, T, device=device)
    alphas     = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars

@torch.no_grad()
def gpc_sample_action(policy1, policy2,
                      image_tensor, state_tensor,
                      betas, alphas, alpha_bars,
                      w, T=100):
    x_t = torch.randn(1, ACTION_DIM, device=DEVICE)

    for t_val in reversed(range(T)):
        t_tensor   = torch.tensor([t_val], device=DEVICE)
        noise1     = policy1(image_tensor, x_t, t_tensor)
        noise2     = policy2(state_tensor, x_t, t_tensor)
        noise_pred = w * noise1 + (1.0 - w) * noise2

        beta_t      = betas[t_val]
        alpha_t     = alphas[t_val]
        alpha_bar_t = alpha_bars[t_val]

        coef   = beta_t / torch.sqrt(1.0 - alpha_bar_t)
        x_prev = (1.0 / torch.sqrt(alpha_t)) * (x_t - coef * noise_pred)

        if t_val > 0:
            x_prev = x_prev + torch.sqrt(beta_t) * torch.randn_like(x_t)

        x_t = x_prev

    return x_t

# =========================
# MAIN
# =========================
def main():
    print("=" * 50)
    print("GPC Visual Watch")
    print("=" * 50)
    print(f"Episodes per weight : {NUM_EPISODES}")
    print(f"Weights to watch    : {WEIGHTS}")
    print()
    print("A pygame window will open.")
    print("Watch how the agent behaves differently for each weight.")
    print("Close the window or Ctrl+C to stop early.")
    print("=" * 50)
    print()

    policy1, policy2, action_min, action_max, state_min, state_max = load_models()
    betas, alphas, alpha_bars = make_ddpm_schedule(T, DEVICE)

    for w in WEIGHTS:
        label = WEIGHT_LABELS[w]
        print(f"\n{'='*50}")
        print(f"NOW WATCHING: {label}")
        print(f"{'='*50}")

        # open env with rendering
        env = gym.make(
            "gym_pusht/PushT-v0",
            obs_type="pixels_agent_pos",
            render_mode="rgb_array",
        )

        for ep in range(NUM_EPISODES):
            obs, info = env.reset()
            episode_max_reward = 0.0
            step_count = 0

            print(f"  Episode {ep+1}/{NUM_EPISODES} | w={w} | {label}")

        for step in range(MAX_STEPS):
               # render the frame
            frame = env.render()
            if frame is not None:
                cv2.imshow(f"GPC Watch | {label}", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

                image_tensor = preprocess_image(obs["pixels"])
                state_tensor = preprocess_state(
                    np.array(obs["agent_pos"], dtype=np.float32),
                    state_min, state_max
                )

                action_norm = gpc_sample_action(
                    policy1, policy2,
                    image_tensor, state_tensor,
                    betas, alphas, alpha_bars,
                    w, T
                )
                action = denormalize_action(action_norm, action_min, action_max)

                obs, reward, done, truncated, info = env.step(action)
                step_count += 1

                if float(reward) > episode_max_reward:
                    episode_max_reward = float(reward)

                # small delay so you can actually see it
                time.sleep(STEP_DELAY)

                if done or truncated:
                    break

            result = "SUCCESS ✓" if episode_max_reward >= SUCCESS_THRESH else "FAIL ✗"
            print(f"  → Steps: {step_count} | Max reward: {episode_max_reward:.3f} | {result}")

        cv2.destroyAllWindows()
        env.close()
        print(f"\nDone watching w={w}. Next weight starting in 2 seconds...")
        time.sleep(2)

    print()
    print("=" * 50)
    print("All done watching!")
    print("=" * 50)

if __name__ == "__main__":
    main()