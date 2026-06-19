"""
Evaluate all three configurations on PushT:
  1. Policy 1 alone (image)
  2. Policy 2 alone (state)
  3. GPC (best w from search)

Produces the comparison table:
  Method          | Success Rate
  Policy 1 (img)  | X%
  Policy 2 (state)| Y%
  GPC (w*)        | Z%
"""

import torch
import numpy as np
import gymnasium as gym
import gym_pusht
from pathlib import Path
from tqdm import tqdm
from gpc_inference import GPCInference, load_policy, search_best_weight

# ── Config ────────────────────────────────────────────────────────────────────
POLICY1_PATH  = "outputs/policy1_image/policy1_image_final.pt"
POLICY2_PATH  = "outputs/policy2_state/policy2_state_final.pt"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
N_EVAL_ROLLOUTS = 50      # rollouts per evaluation (paper used 200)
N_SEARCH_ROLLOUTS = 20    # rollouts during weight search (faster)
MAX_STEPS     = 300       # max steps per episode
WEIGHTS       = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# ──────────────────────────────────────────────────────────────────────────────


def prepare_obs_image(obs_img, obs_state, device, n_obs_steps=2):
    """Prepare observation dict for Policy 1 (image policy)."""
    # obs_img: (H, W, C) numpy → (1, n_obs_steps, C, H, W) tensor
    img_tensor = torch.from_numpy(obs_img).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1)          # (C, H, W)
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, C, H, W)
    img_tensor = img_tensor.expand(-1, n_obs_steps, -1, -1, -1)  # repeat for n_obs_steps

    state_tensor = torch.from_numpy(obs_state).float()
    state_tensor = state_tensor.unsqueeze(0).unsqueeze(0)         # (1, 1, 2)
    state_tensor = state_tensor.expand(-1, n_obs_steps, -1)

    return {
        "observation.image": img_tensor.to(device),
        "observation.state": state_tensor.to(device),
    }


def prepare_obs_state(obs_state, device, n_obs_steps=2):
    """Prepare observation dict for Policy 2 (state policy)."""
    state_tensor = torch.from_numpy(obs_state).float()
    state_tensor = state_tensor.unsqueeze(0).unsqueeze(0)         # (1, 1, 2)
    state_tensor = state_tensor.expand(-1, n_obs_steps, -1)

    return {
        "observation.environment_state": state_tensor.to(device),
    }


def run_episode_policy1(policy, env_pixels, env_state, max_steps=MAX_STEPS):
    """Run one episode with Policy 1 (image-only)."""
    obs_img, _ = env_pixels.reset()
    obs_state, _ = env_state.reset()

    policy.eval()
    action_queue = []
    total_reward = 0.0
    success = False

    for step in range(max_steps):
        if len(action_queue) == 0:
            obs_dict = prepare_obs_image(obs_img, obs_state, DEVICE)
            with torch.no_grad():
                actions = policy.select_action(obs_dict)
            action_queue = list(actions.cpu().numpy())

        action = action_queue.pop(0)
        obs_img, reward, done, truncated, info = env_pixels.step(action)
        obs_state, _, _, _, _ = env_state.step(action)

        total_reward += reward
        if info.get("success", False) or done:
            success = info.get("success", False)
            break

    return success, total_reward


def run_episode_policy2(policy, env_state, max_steps=MAX_STEPS):
    """Run one episode with Policy 2 (state-only)."""
    obs_state, _ = env_state.reset()

    policy.eval()
    action_queue = []
    total_reward = 0.0
    success = False

    for step in range(max_steps):
        if len(action_queue) == 0:
            obs_dict = prepare_obs_state(obs_state, DEVICE)
            with torch.no_grad():
                actions = policy.select_action(obs_dict)
            action_queue = list(actions.cpu().numpy())

        action = action_queue.pop(0)
        obs_state, reward, done, truncated, info = env_state.step(action)

        total_reward += reward
        if info.get("success", False) or done:
            success = info.get("success", False)
            break

    return success, total_reward


def run_episode_gpc(gpc: GPCInference, env_pixels, env_state, max_steps=MAX_STEPS):
    """Run one episode with GPC (combined policy)."""
    obs_img, _ = env_pixels.reset()
    obs_state, _ = env_state.reset()

    action_queue = []
    total_reward = 0.0
    success = False

    for step in range(max_steps):
        if len(action_queue) == 0:
            obs_img_dict   = prepare_obs_image(obs_img, obs_state, DEVICE)
            obs_state_dict = prepare_obs_state(obs_state, DEVICE)

            with torch.no_grad():
                actions = gpc.predict_action(obs_img_dict, obs_state_dict)
            action_queue = list(actions[0])  # (n_action_steps, 2)

        action = action_queue.pop(0)
        obs_img, reward, done, truncated, info = env_pixels.step(action)
        obs_state, _, _, _, _ = env_state.step(action)

        total_reward += reward
        if info.get("success", False) or done:
            success = info.get("success", False)
            break

    return success, total_reward


def evaluate_policy1(policy, n_rollouts=N_EVAL_ROLLOUTS):
    """Evaluate Policy 1 alone."""
    env_pixels = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    env_state  = gym.make("gym_pusht/PushT-v0", obs_type="state")

    successes = []
    for _ in tqdm(range(n_rollouts), desc="Eval Policy1 (image)"):
        success, _ = run_episode_policy1(policy, env_pixels, env_state)
        successes.append(float(success))

    env_pixels.close()
    env_state.close()
    return np.mean(successes)


def evaluate_policy2(policy, n_rollouts=N_EVAL_ROLLOUTS):
    """Evaluate Policy 2 alone."""
    env_state = gym.make("gym_pusht/PushT-v0", obs_type="state")

    successes = []
    for _ in tqdm(range(n_rollouts), desc="Eval Policy2 (state)"):
        success, _ = run_episode_policy2(policy, env_state)
        successes.append(float(success))

    env_state.close()
    return np.mean(successes)


def evaluate_gpc(gpc: GPCInference, n_rollouts=N_EVAL_ROLLOUTS):
    """Evaluate GPC."""
    env_pixels = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    env_state  = gym.make("gym_pusht/PushT-v0", obs_type="state")

    successes = []
    for _ in tqdm(range(n_rollouts), desc=f"Eval GPC (w={gpc.w:.1f})"):
        success, _ = run_episode_gpc(gpc, env_pixels, env_state)
        successes.append(float(success))

    env_pixels.close()
    env_state.close()
    return np.mean(successes)


def main():
    print("=" * 50)
    print("GPC Evaluation on PushT")
    print("=" * 50)

    # ── Load policies ─────────────────────────────────────────────────────────
    print("\nLoading policies...")
    policy1 = load_policy(POLICY1_PATH, DEVICE)
    policy2 = load_policy(POLICY2_PATH, DEVICE)
    print("Policies loaded.")

    # ── Evaluate Policy 1 alone ───────────────────────────────────────────────
    sr1 = evaluate_policy1(policy1, N_EVAL_ROLLOUTS)
    print(f"\nPolicy 1 (image) success rate: {sr1*100:.1f}%")

    # ── Evaluate Policy 2 alone ───────────────────────────────────────────────
    sr2 = evaluate_policy2(policy2, N_EVAL_ROLLOUTS)
    print(f"Policy 2 (state) success rate: {sr2*100:.1f}%")

    # ── Weight search for GPC ─────────────────────────────────────────────────
    print("\nSearching best composition weight w...")
    best_w, search_results = search_best_weight(
        POLICY1_PATH, POLICY2_PATH,
        eval_fn=lambda gpc: evaluate_gpc(gpc, N_SEARCH_ROLLOUTS),
        device=DEVICE,
        weights=WEIGHTS,
    )

    # ── Evaluate GPC with best w (full rollouts) ──────────────────────────────
    gpc = GPCInference(policy1, policy2, w=best_w, device=DEVICE)
    sr_gpc = evaluate_gpc(gpc, N_EVAL_ROLLOUTS)
    print(f"GPC (w*={best_w:.1f}) success rate: {sr_gpc*100:.1f}%")

    # ── Results Table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"{'Method':<25} {'Success Rate':>12}")
    print("-" * 38)
    print(f"{'Policy 1 (image)':<25} {sr1*100:>11.1f}%")
    print(f"{'Policy 2 (state)':<25} {sr2*100:>11.1f}%")
    print(f"{'GPC (w*=' + str(best_w) + ')':<25} {sr_gpc*100:>11.1f}%")
    print("=" * 50)

    # Save results
    results = {
        "policy1_image": sr1,
        "policy2_state": sr2,
        "gpc_best_w": best_w,
        "gpc_success_rate": sr_gpc,
        "weight_search": search_results,
        "n_eval_rollouts": N_EVAL_ROLLOUTS,
    }
    torch.save(results, "outputs/eval_results.pt")
    print("\nResults saved to outputs/eval_results.pt")


if __name__ == "__main__":
    main()