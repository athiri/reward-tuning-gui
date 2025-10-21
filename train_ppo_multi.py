"""
Train multiple PPO agents in parallel on Hopper-v4
Visualize multiple hoppers side-by-side with different reward weights
"""
import argparse
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import os
from typing import List, Dict
import time
import warnings

# Suppress gymnasium deprecation warnings
warnings.filterwarnings('ignore', category=DeprecationWarning, module='gymnasium')


class MultiHopperCallback(BaseCallback):
    """Callback to save trajectories from multiple agents"""
    
    def __init__(self, agent_id: int, save_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.agent_id = agent_id
        self.save_freq = save_freq
        self.episode_rewards = []
        self.episode_lengths = []
        
    def _on_step(self) -> bool:
        # Save episode info
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])
                
                if self.verbose > 0:
                    print(f"Agent {self.agent_id} - Episode reward: {info['episode']['r']:.2f}, length: {info['episode']['l']}")
        
        return True


def create_custom_hopper_env(reward_weights: Dict[str, float]):
    """Create Hopper environment with custom reward weights"""
    
    class CustomHopperEnv(gym.Wrapper):
        def __init__(self, env, weights):
            super().__init__(env)
            self.weights = weights
            
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Extract reward components (Hopper-v4 specific)
            # reward = reward_forward - reward_ctrl + reward_survive
            # We need to recompute with custom weights
            
            # Get state before and after
            x_position_before = self.env.unwrapped.data.qpos[0]
            
            # Reward components
            reward_forward = info.get('x_velocity', 0) * self.weights.get('forward', 1.0)
            reward_ctrl = -np.sum(np.square(action)) * self.weights.get('ctrl', 0.001)
            reward_survive = self.weights.get('survive', 1.0)
            
            # Custom total reward
            custom_reward = reward_forward + reward_ctrl + reward_survive
            
            # Store components in info
            info['reward_forward'] = reward_forward
            info['reward_ctrl'] = reward_ctrl
            info['reward_survive'] = reward_survive
            
            return obs, custom_reward, terminated, truncated, info
    
    env = gym.make('Hopper-v5')
    return CustomHopperEnv(env, reward_weights)


def train_multiple_agents(
    num_agents: int = 3,
    timesteps_per_agent: int = 100000,
    output_dir: str = "multi_hopper_models"
):
    """Train multiple PPO agents with different reward configurations"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Define different reward weight configurations
    reward_configs = [
        {"name": "balanced", "forward": 1.0, "ctrl": 0.001, "survive": 1.0},
        {"name": "speed_demon", "forward": 3.0, "ctrl": 0.0001, "survive": 0.3},
        {"name": "efficient", "forward": 1.0, "ctrl": 0.002, "survive": 1.5},
        {"name": "conservative", "forward": 0.5, "ctrl": 0.003, "survive": 2.0},
        {"name": "aggressive", "forward": 2.5, "ctrl": 0.0005, "survive": 0.8},
    ]
    
    # Limit to requested number of agents
    reward_configs = reward_configs[:num_agents]
    
    models = []
    
    for i, config in enumerate(reward_configs):
        print(f"\n{'='*60}")
        print(f"Training Agent {i}: {config['name']}")
        print(f"Weights - Forward: {config['forward']}, Ctrl: {config['ctrl']}, Survive: {config['survive']}")
        print(f"{'='*60}\n")
        
        # Create environment with custom weights
        env = DummyVecEnv([lambda c=config: create_custom_hopper_env(c)])
        
        # Create PPO model
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1
        )
        
        # Train
        callback = MultiHopperCallback(agent_id=i, verbose=1)
        model.learn(
            total_timesteps=timesteps_per_agent,
            callback=callback,
            progress_bar=True
        )
        
        # Save model
        model_path = f"{output_dir}/agent_{i}_{config['name']}"
        model.save(model_path)
        print(f"✅ Saved model to {model_path}")
        
        models.append({
            'model': model,
            'config': config,
            'path': model_path
        })
        
        env.close()
    
    return models


def generate_multi_trajectories(
    models: List[Dict],
    num_episodes: int = 1,
    max_steps: int = 1000,
    output_dir: str = "multi_hopper_trajectories"
):
    """Generate trajectories from multiple trained agents"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_trajectories = []
    
    for i, model_info in enumerate(models):
        print(f"\nGenerating trajectory for Agent {i}: {model_info['config']['name']}")
        
        model = model_info['model']
        config = model_info['config']
        
        # Create environment
        env = create_custom_hopper_env(config)
        
        # Collect trajectory
        obs, _ = env.reset()
        
        trajectory = {
            'observations': [],
            'actions': [],
            'rewards': [],
            'reward_components': {
                'reward_forward': [],
                'reward_ctrl': [],
                'reward_survive': []
            },
            'qpos': [],
            'qvel': [],
            'config': config
        }
        
        for step in range(max_steps):
            # Get action from model
            action, _ = model.predict(obs, deterministic=True)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Store data
            trajectory['observations'].append(obs)
            trajectory['actions'].append(action)
            trajectory['rewards'].append(reward)
            trajectory['reward_components']['reward_forward'].append(info.get('reward_forward', 0))
            trajectory['reward_components']['reward_ctrl'].append(info.get('reward_ctrl', 0))
            trajectory['reward_components']['reward_survive'].append(info.get('reward_survive', 0))
            trajectory['qpos'].append(env.unwrapped.data.qpos.copy())
            trajectory['qvel'].append(env.unwrapped.data.qvel.copy())
            
            if terminated or truncated:
                print(f"  Episode ended at step {step}, total reward: {sum(trajectory['rewards']):.2f}")
                break
        
        # Convert to numpy arrays
        for key in trajectory:
            if key != 'config' and key != 'reward_components':
                trajectory[key] = np.array(trajectory[key])
        
        for key in trajectory['reward_components']:
            trajectory['reward_components'][key] = np.array(trajectory['reward_components'][key])
        
        all_trajectories.append(trajectory)
        
        # Save individual trajectory with proper format for viewer
        traj_path = f"{output_dir}/agent_{i}_{config['name']}_rollout.npz"
        
        # Create term_names and term_values for viewer compatibility
        term_names = ['reward_forward', 'reward_ctrl', 'reward_survive']
        term_values = np.column_stack([
            trajectory['reward_components']['reward_forward'],
            trajectory['reward_components']['reward_ctrl'],
            trajectory['reward_components']['reward_survive']
        ])
        
        np.savez(
            traj_path,
            observations=trajectory['observations'],
            actions=trajectory['actions'],
            rewards=trajectory['rewards'],
            qpos=trajectory['qpos'],
            qvel=trajectory['qvel'],
            term_names=np.array(term_names, dtype=object),
            term_values=term_values,
            **trajectory['reward_components']
        )
        print(f"  ✅ Saved trajectory to {traj_path}")
        
        env.close()
    
    return all_trajectories


def main():
    parser = argparse.ArgumentParser(description='Train multiple PPO agents on Hopper')
    parser.add_argument('--num-agents', type=int, default=5, help='Number of agents to train')
    parser.add_argument('--timesteps', type=int, default=100000, help='Training timesteps per agent')
    parser.add_argument('--output-dir', type=str, default='multi_hopper_models', help='Output directory')
    parser.add_argument('--skip-training', action='store_true', help='Skip training, only generate trajectories')
    
    args = parser.parse_args()
    
    if not args.skip_training:
        print("🚀 Training multiple PPO agents...")
        models = train_multiple_agents(
            num_agents=args.num_agents,
            timesteps_per_agent=args.timesteps,
            output_dir=args.output_dir
        )
    else:
        print("⏭️  Skipping training, loading existing models...")
        # Load existing models
        models = []
        reward_configs = [
            {"name": "balanced", "forward": 1.0, "ctrl": 0.001, "survive": 1.0},
            {"name": "speed_demon", "forward": 3.0, "ctrl": 0.0001, "survive": 0.3},
            {"name": "efficient", "forward": 1.0, "ctrl": 0.002, "survive": 1.5},
            {"name": "conservative", "forward": 0.5, "ctrl": 0.003, "survive": 2.0},
            {"name": "aggressive", "forward": 2.5, "ctrl": 0.0005, "survive": 0.8},
        ][:args.num_agents]
        
        for i, config in enumerate(reward_configs):
            model_path = f"{args.output_dir}/agent_{i}_{config['name']}"
            if os.path.exists(f"{model_path}.zip"):
                env = DummyVecEnv([lambda c=config: create_custom_hopper_env(c)])
                model = PPO.load(model_path, env=env)
                models.append({'model': model, 'config': config, 'path': model_path})
                print(f"✅ Loaded model from {model_path}")
            else:
                print(f"❌ Model not found: {model_path}")
    
    print("\n🎬 Generating trajectories...")
    trajectories = generate_multi_trajectories(
        models,
        output_dir=f"{args.output_dir}/trajectories"
    )
    
    print(f"\n✅ Training complete! {len(models)} agents trained.")
    print(f"📁 Models saved in: {args.output_dir}")
    print(f"📁 Trajectories saved in: {args.output_dir}/trajectories")
    print(f"\n🎮 To visualize, run:")
    print(f"   python viewer_viser_mujoco_multi.py --traj-dir {args.output_dir}/trajectories")


if __name__ == "__main__":
    main()
