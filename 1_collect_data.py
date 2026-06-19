"""
1_collect_data.py
-----------------
Collect PushT dataset for GPC training.
Action space: absolute position [0-512, 0-512]
Success: max episode reward > 0.5
"""

import gymnasium as gym
import gym_pusht
import numpy as np
import cv2

# =========================
# CONFIG
# =========================
NUM_EPISODES     = 500
MAX_STEPS        = 300
IMAGE_SIZE       = 96
SAVE_PATH        = "dataset.npz"
NOISE_SCALE      = 15.0
SUCCESS_THRESH   = 0.5

# =========================
# IMAGE PROCESSING
# =========================
def process_image(img):
    if img is None:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)
    return img

# =========================
# GUIDED ACTION
# action = absolute target position [0-512]
# =========================
def guided_action(info, env):
    try:
        agent = np.array(info['pos_agent'],      dtype=np.float32)
        block = np.array(info['block_pose'][:2], dtype=np.float32)
        goal  = np.array(info['goal_pose'][:2],  dtype=np.float32)

        dist_to_block = np.linalg.norm(block - agent)

        if dist_to_block > 30:
            # phase 1: move toward block
            target = block
        else:
            # phase 2: get behind block, push toward goal
            block_to_goal = goal - block
            norm = np.linalg.norm(block_to_goal) + 1e-6
            push_dir = block_to_goal / norm
            target = block - push_dir * 25.0

        # add exploration noise
        action = target + np.random.randn(2) * NOISE_SCALE
        action = np.clip(action, 0, 512)
        return action.astype(np.float32)

    except Exception:
        return env.action_space.sample()

# =========================
# MAIN
# =========================
def main():
    print("=" * 50)
    print("PushT Data Collection")
    print("=" * 50)
    print(f"Episodes  : {NUM_EPISODES}")
    print(f"Max steps : {MAX_STEPS}")
    print(f"Save to   : {SAVE_PATH}")
    print()

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")

    images  = []
    states  = []
    actions = []

    success_count = 0
    total_steps   = 0

    for ep in range(NUM_EPISODES):
        obs, info = env.reset()
        episode_max_reward = 0.0

        for step in range(MAX_STEPS):

            img   = process_image(obs["pixels"])
            state = np.array(obs["agent_pos"], dtype=np.float32)
            action = guided_action(info, env)

            obs, reward, done, truncated, info = env.step(action)
            total_steps += 1

            if float(reward) > episode_max_reward:
                episode_max_reward = float(reward)

            images.append(img)
            states.append(state)
            actions.append(action)

            if done or truncated:
                break

        if episode_max_reward >= SUCCESS_THRESH:
            success_count += 1

        if (ep + 1) % 20 == 0:
            sr = success_count / (ep + 1) * 100
            print(f"Episode {ep+1:03d}/{NUM_EPISODES} | "
                  f"Max reward: {episode_max_reward:.3f} | "
                  f"Success: {success_count}/{ep+1} ({sr:.1f}%)")

    env.close()

    image_arr  = np.array(images,  dtype=np.uint8)
    state_arr  = np.array(states,  dtype=np.float32)
    action_arr = np.array(actions, dtype=np.float32)

    np.savez_compressed(
        SAVE_PATH,
        image_obs=image_arr,
        state_obs=state_arr,
        actions=action_arr,
    )

    print()
    print("=" * 50)
    print("DATA COLLECTION COMPLETE")
    print("=" * 50)
    print(f"Total steps    : {total_steps}")
    print(f"Success count  : {success_count}/{NUM_EPISODES} ({success_count/NUM_EPISODES*100:.1f}%)")
    print(f"image_obs shape: {image_arr.shape}")
    print(f"state_obs shape: {state_arr.shape}")
    print(f"actions shape  : {action_arr.shape}")
    print(f"Saved to       : {SAVE_PATH}")
    print("=" * 50)

if __name__ == "__main__":
    main()