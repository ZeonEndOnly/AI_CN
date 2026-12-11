"""
train_rl.py — Train the Phase 3 PPO Response Agent

This script trains a Proximal Policy Optimization (PPO) agent using 
Stable-Baselines3 on the custom NetworkDefenseEnv.

The agent learns to interact with the CIPHER model alerts, aggressively
blocking threats while heavily penalizing false-positive network disruptions.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import logging
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from src.rl_env import NetworkDefenseEnv

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

from src.config import MODELS_DIR

# Save next to the other checkpoints (was scripts/models/, which the demo never read)
os.makedirs(MODELS_DIR, exist_ok=True)
RL_MODEL_PATH = os.path.join(MODELS_DIR, "ppo_cipher_agent")

def train():
    logger.info("Initializing NetworkDefenseEnv...")
    # Wrap in dummy vec env for SB3
    env = make_vec_env(lambda: NetworkDefenseEnv(), n_envs=4)
    eval_env = make_vec_env(lambda: NetworkDefenseEnv(), n_envs=1)
    
    # Callback to evaluate agent periodically and save best model
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=MODELS_DIR,
        log_path=MODELS_DIR, 
        eval_freq=2000,
        deterministic=True, 
        render=False
    )
    
    logger.info("Building PPO Agent (MlpPolicy)...")
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=0,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        clip_range=0.2,
        ent_coef=0.01  # Encourage exploration early on
    )
    
    logger.info("Starting training for 50,000 timesteps...")
    model.learn(total_timesteps=50000, callback=eval_callback, progress_bar=True)
    
    logger.info(f"Training complete. Saving final model to {RL_MODEL_PATH}")
    model.save(RL_MODEL_PATH)
    
def test():
    logger.info(f"Loading trained agent from {RL_MODEL_PATH}")
    try:
        model = PPO.load(RL_MODEL_PATH)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return
        
    env = NetworkDefenseEnv()
    obs, info = env.reset()
    
    actions_map = {0: "MONITOR", 1: "RATE_LIMIT", 2: "BLOCK_IP", 3: "QUARANTINE"}
    correct_actions = 0
    total = 50
    
    print("\n" + "="*60)
    print("[AI] RL AGENT TEST RUN (50 ALERTS)")
    print("="*60)
    
    for i in range(total):
        action, _states = model.predict(obs, deterministic=True)
        is_attack = info["is_attack"]
        
        # Determine if action was "correct" (simplified metric)
        if is_attack and action in [2, 3]:
            correct = True
        elif not is_attack and action == 0:
            correct = True
        else:
            correct = False
            
        if correct: correct_actions += 1
            
        mark = "[PASS]" if correct else "[FAIL]"
        print(f"Alert {i+1:02d} | True Attack: {bool(is_attack):<5} | Agent Action: {actions_map[int(action)]:<12} | {mark}")
        
        obs, reward, done, truncated, info = env.step(action)
        if done:
            break
            
    print("="*60)
    print(f"Agent Accuracy: {correct_actions}/{total} ({(correct_actions/total)*100:.1f}%)")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run testing instead of training")
    args = parser.parse_args()
    
    if args.test:
        test()
    else:
        train()
