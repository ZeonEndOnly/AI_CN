"""
rl_env.py — OpenAI Gym Environment for CIPHER RL Response Agent

This environment simulates a SOC analyst responding to network alerts.
The RL Agent (PPO) observes the CIPHER Neural Network outputs and chooses
mitigation actions. It learns to aggressively block real threats while 
severely avoiding false-positive disruptions of benign traffic.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import logging

logger = logging.getLogger(__name__)

class NetworkDefenseEnv(gym.Env):
    """
    Custom Environment for Network Defense RL Agent.
    
    Observation Space (6 features):
    1. Anomaly Score (float)
    2. CIPHER Predicted Class ID (int mapped to float)
    3. Model Confidence (0.0 - 1.0)
    4. Normalized IN_BYTES (float)
    5. Normalized OUT_BYTES (float)
    6. Repeated Offender Flag (0 = No, 1 = Yes)
    
    Action Space (4 discrete actions):
    0: Monitor (Do nothing)
    1: Rate Limit Port/Host
    2: Block IP (Drop connection)
    3: Quarantine / Isolate Subnet
    """
    
    def __init__(self, data=None):
        super(NetworkDefenseEnv, self).__init__()
        
        # Action space: 4 discrete actions
        self.action_space = spaces.Discrete(4)
        
        # Observation space: 6 continuous/normalized features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        
        # Simulated or actual dataset of CIPHER alerts
        self.data = data if data is not None else self._generate_dummy_episodes(1000)
        self.current_step = 0
        self.max_steps = len(self.data)
        
    def _generate_dummy_episodes(self, n=1000):
        """Generates dummy network state data if real CIPHER inferences aren't provided."""
        rng = np.random.default_rng(42)
        episodes = []
        for _ in range(n):
            # 80% benign, 20% attack
            is_attack = rng.random() > 0.8
            
            if is_attack:
                obs = [
                    rng.uniform(5.0, 20.0),      # High anomaly score
                    rng.integers(1, 14),         # Attack class ID
                    rng.uniform(0.8, 1.0),       # High confidence
                    rng.uniform(2.0, 10.0),      # High bytes in
                    rng.uniform(0.1, 5.0),       # Bytes out
                    rng.choice([0.0, 1.0])       # Repeated offender
                ]
                label = 1
            else:
                obs = [
                    rng.uniform(0.1, 1.5),       # Low anomaly score
                    0,                           # Benign class
                    rng.uniform(0.9, 1.0),       # High confidence benign
                    rng.uniform(0.1, 1.0),       # Normal bytes in
                    rng.uniform(0.1, 1.0),       # Normal bytes out
                    0.0                          # Not a repeated offender
                ]
                label = 0
                
            episodes.append({"obs": np.array(obs, dtype=np.float32), "is_attack": label})
        return episodes

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Return first observation
        obs = self.data[self.current_step]["obs"]
        info = {"is_attack": self.data[self.current_step]["is_attack"]}
        return obs, info

    def step(self, action):
        state = self.data[self.current_step]
        is_attack = state["is_attack"]
        
        reward = 0
        
        # ── REWARD FUNCTION ────────────────────────────────────────────────
        if is_attack:
            if action == 0:   # Monitor (Missed attack)
                reward = -10.0
            elif action == 1: # Rate Limit (Partial mitigation)
                reward = 2.0
            elif action == 2: # Block (Good mitigation)
                reward = 10.0
            elif action == 3: # Quarantine (Aggressive but safe)
                reward = 8.0
        else:
            # Benign traffic (DO NO HARM)
            if action == 0:   # Monitor (Correct behavior)
                reward = 1.0
            elif action == 1: # Rate Limit (Mild disruption)
                reward = -2.0
            elif action == 2: # Block (False Positive!)
                reward = -20.0
            elif action == 3: # Quarantine (Severe False Positive!)
                reward = -50.0
                
        self.current_step += 1
        
        done = self.current_step >= self.max_steps
        truncated = False
        
        next_obs = self.data[self.current_step]["obs"] if not done else np.zeros(6, dtype=np.float32)
        info = {"is_attack": is_attack, "action_taken": action}
        
        return next_obs, reward, done, truncated, info

    def render(self):
        pass

if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    env = NetworkDefenseEnv()
    check_env(env, warn=True)
    print("Environment passed Stable-Baselines3 checks!")
