"""
GPC Inference: General Policy Composition
Combines diffusion scores from Policy 1 (image) and Policy 2 (state)
via convex combination: score = w * score1 + (1-w) * score2
"""

import torch
import numpy as np
from pathlib import Path
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy


def load_policy(checkpoint_path: str, device: str) -> DiffusionPolicy:
    """Load a saved policy from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    policy = DiffusionPolicy(cfg, dataset_stats=ckpt["dataset_stats"])
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.to(device)
    policy.eval()
    return policy


class GPCInference:
    """
    General Policy Composition at inference time.

    Combines the diffusion noise predictions (scores) of two policies:
        noise_gpc = w * noise1 + (1-w) * noise2

    This is the core GPC operation — a convex combination of distributional
    scores, as described in the paper. The combined score is then used for
    the full DDPM/DDIM denoising trajectory.
    """

    def __init__(self, policy1: DiffusionPolicy, policy2: DiffusionPolicy,
                 w: float = 0.5, device: str = "cpu"):
        """
        Args:
            policy1: Image-based diffusion policy
            policy2: State-based diffusion policy
            w: Weight for policy1. (1-w) is weight for policy2.
               w=1.0 → pure policy1, w=0.0 → pure policy2
               w=0.5 → equal mix (default)
        """
        assert 0.0 <= w <= 1.0, "w must be in [0, 1]"
        self.policy1 = policy1
        self.policy2 = policy2
        self.w = w
        self.device = device

        # Use policy1's noise scheduler (both should be identical)
        self.noise_scheduler = policy1.diffusion.noise_scheduler
        self.num_inference_steps = policy1.config.num_inference_steps or 10
        self.horizon = policy1.config.horizon
        self.n_action_steps = policy1.config.n_action_steps

    @torch.no_grad()
    def predict_action(self, obs_image: dict, obs_state: dict) -> np.ndarray:
        """
        Run GPC inference for one timestep.

        Args:
            obs_image: dict with keys expected by policy1
                       e.g. {'observation.image': tensor, 'observation.state': tensor}
            obs_state: dict with keys expected by policy2
                       e.g. {'observation.environment_state': tensor}

        Returns:
            actions: numpy array of shape (n_action_steps, 2)
        """
        # ── Encode observations through each policy's encoder ─────────────────
        # Get global conditioning features from each policy
        global_cond1 = self.policy1.diffusion._encode_obs(obs_image)
        global_cond2 = self.policy2.diffusion._encode_obs(obs_state)

        batch_size = global_cond1.shape[0]
        action_dim = self.policy1.config.output_features["action"].shape[0]

        # ── Start from pure noise ─────────────────────────────────────────────
        noisy_action = torch.randn(
            (batch_size, self.horizon, action_dim),
            device=self.device
        )

        # ── Set up scheduler ──────────────────────────────────────────────────
        self.noise_scheduler.set_timesteps(self.num_inference_steps)

        # ── GPC Denoising Loop ────────────────────────────────────────────────
        for t in self.noise_scheduler.timesteps:
            timestep = t.unsqueeze(0).expand(batch_size).to(self.device)

            # Predict noise from Policy 1 (image-conditioned)
            noise_pred1 = self.policy1.diffusion.unet(
                noisy_action, timestep, global_cond=global_cond1
            )

            # Predict noise from Policy 2 (state-conditioned)
            noise_pred2 = self.policy2.diffusion.unet(
                noisy_action, timestep, global_cond=global_cond2
            )

            # ── Core GPC operation: convex combination of scores ──────────────
            noise_pred_gpc = self.w * noise_pred1 + (1.0 - self.w) * noise_pred2

            # Denoise one step using combined score
            noisy_action = self.noise_scheduler.step(
                noise_pred_gpc, t, noisy_action
            ).prev_sample

        # ── Extract action steps ──────────────────────────────────────────────
        # Take only n_action_steps from the predicted horizon
        action = noisy_action[:, :self.n_action_steps, :]

        return action.cpu().numpy()


def search_best_weight(policy1_path: str, policy2_path: str,
                       eval_fn, device: str = "cpu",
                       weights: list = None) -> tuple:
    """
    Test-time weight search over w ∈ weights.
    Returns (best_w, results_dict)

    Args:
        eval_fn: function(gpc_inference) → success_rate (float)
        weights: list of w values to try
    """
    if weights is None:
        weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    policy1 = load_policy(policy1_path, device)
    policy2 = load_policy(policy2_path, device)

    results = {}
    print(f"\nSearching best weight w over {weights}")
    print("-" * 40)

    for w in weights:
        gpc = GPCInference(policy1, policy2, w=w, device=device)
        success_rate = eval_fn(gpc)
        results[w] = success_rate
        print(f"  w={w:.1f} | Success Rate: {success_rate:.3f}")

    best_w = max(results, key=results.get)
    print(f"\nBest w = {best_w:.1f} | Success Rate = {results[best_w]:.3f}")
    return best_w, results


if __name__ == "__main__":
    # Quick sanity check — verifies GPC can be instantiated
    print("GPC module loaded successfully.")
    print("Use GPCInference(policy1, policy2, w=0.5) to compose two policies.")
    print("Use search_best_weight() to find optimal w via test-time search.")