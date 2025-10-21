# Quick Start Guide

## 🚀 Get Started in 3 Minutes

### 1. Clone & Setup (1 minute)

```bash
git clone https://github.com/YOUR_USERNAME/reward-tuning-gui.git
cd reward-tuning-gui
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch Viewer (30 seconds)

```bash
# Multi-agent race (recommended)
python viewer_viser_mujoco_multi.py --traj-dir multi_hopper_models/trajectories

# OR single agent
python viewer_viser_mujoco.py --traj trajectories/hopper_rollout.npz
```

### 3. Open Browser

Go to **http://localhost:8080** 🎉

## 🎮 What You Can Do

### In the Viewer:
- ▶️ **Play/Pause** - Watch agents in action
- 👁️ **Toggle Agents** - Show/hide specific agents
- 🎚️ **Adjust Weights** - Change reward priorities in real-time
- 📊 **Compare Plots** - See cumulative vs per-timestep rewards
- ⏩ **Speed Control** - Slow down or speed up playback

### Pre-Loaded Agents:
- 🟢 **Balanced** - Standard PPO weights
- 🔵 **Speed Demon** - Optimized for forward speed
- 🟡 **Efficient** - Balanced with survival focus
- 🟣 **Conservative** - Careful, high survival rate
- 🟠 **Aggressive** - Fast but risky

## 🏋️ Train Your Own (Optional)

```bash
# Train 5 agents (~20 minutes)
python train_ppo_multi.py --num-agents 5 --timesteps 1000000

# Train 1 agent (~5 minutes)
python train_ppo_multi.py --num-agents 1 --timesteps 500000
```

## 🆘 Troubleshooting

**"No module named X"**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

**"Python version not supported"**
- Need Python 3.11-3.13
- Install: `brew install python@3.11` (macOS)

**"Port already in use"**
```bash
python viewer_viser_mujoco_multi.py --port 8081
```

## 📚 Full Documentation

See [README.md](README.md) for complete documentation.
