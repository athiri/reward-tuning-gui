# Hopper PPO Training & Multi-Agent Race Viewer

Interactive 3D visualization and reward tuning for Hopper-v5 reinforcement learning agents.

## Features

### 🏃 Single Agent Viewer (`viewer_viser_mujoco.py`)
- **3D MuJoCo visualization** - Real-time Hopper robot rendering
- **Interactive reward tuning** - Adjust reward weights with sliders
- **Live plot updates** - See how weight changes affect total reward
- **Playback controls** - Play/pause, speed control, timeline scrubbing
- **60 FPS animation** - Smooth, high-quality motion

### 🏁 Multi-Agent Race Viewer (`viewer_viser_mujoco_multi.py`)
- **5 hoppers racing side-by-side** - Compare different training strategies
- **Distinct reward configurations**:
  - 🟢 Balanced - Standard weights
  - 🔵 Speed Demon - Maximum forward speed
  - 🟡 Efficient - Balanced with survival emphasis
  - 🟣 Conservative - Careful movement, high survival
  - 🟠 Aggressive - High speed with some control
- **Comparison plots** - All reward curves overlaid
- **Interactive weight sliders** - Recompute rewards with custom weights
- **Race positioning** - All agents start at same line, run in parallel lanes
- **Finished indicators** - Shows which agents completed their run

## Quick Start

### Prerequisites

- **Python 3.11** (MuJoCo requires Python 3.11-3.13, not 3.14+)
- **Git** (to clone the repository)
- **4GB+ RAM** (for training)
- **macOS, Linux, or Windows** (with WSL recommended for Windows)

### Complete Setup from Scratch

#### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/reward-tuning-gui.git
cd reward-tuning-gui
```

**Note:** This repository includes pre-trained trajectories so you can start visualizing immediately without training! See "Quick Demo" section below.

#### 2. Set Up Python Environment

**Option A: If you have Python 3.11-3.13 installed**

```bash
# Create virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate  # On macOS/Linux
# OR
.venv\Scripts\activate     # On Windows
```

**Option B: If you need to install Python 3.11 (using pyenv)**

```bash
# Install pyenv (macOS/Linux)
curl https://pyenv.run | bash

# Add to shell (add these to ~/.bashrc or ~/.zshrc)
export PATH="$HOME/.pyenv/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"

# Restart shell or run: source ~/.bashrc

# Install Python 3.11
pyenv install 3.11.9

# Create virtual environment with Python 3.11
~/.pyenv/versions/3.11.9/bin/python3 -m venv .venv
source .venv/bin/activate
```

**Option C: Using Conda/Miniconda**

```bash
# Create conda environment with Python 3.11
conda create -n hopper python=3.11
conda activate hopper
```

#### 3. Install Dependencies

```bash
# Make sure virtual environment is activated
pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt

# Verify installation
python -c "import gymnasium; import mujoco; import viser; print('✅ All packages installed!')"
```

**Manual installation (if requirements.txt fails):**

```bash
pip install numpy gymnasium stable-baselines3 viser mujoco
```

### Quick Demo (Using Pre-Trained Trajectories)

**Skip training and start visualizing immediately!**

```bash
# View the multi-agent race (5 agents with different strategies)
python viewer_viser_mujoco_multi.py --traj-dir multi_hopper_models/trajectories

# Or view a single agent
python viewer_viser_mujoco.py --traj trajectories/hopper_rollout.npz --port 8080
```

Open http://localhost:8080 in your browser and explore:
- ✅ Toggle agent visibility with checkboxes
- ✅ Adjust reward weights with sliders
- ✅ Compare cumulative vs per-timestep rewards
- ✅ Play/pause and scrub through timeline

### Training Your Own Agents

**Want to train from scratch or experiment with different configurations?**

#### Single Agent Training & Viewing

```bash
# 1. Train a PPO agent (uses train_ppo_multi.py with 1 agent)
python train_ppo_multi.py --num-agents 1 --timesteps 500000

# 2. View the trained agent
python viewer_viser_mujoco.py --traj trajectories/hopper_rollout.npz --port 8080
```

Open http://localhost:8080 to see:
- 3D Hopper robot
- Reward weight sliders (forward, control, survive)
- Real-time reward plots
- Playback controls

### Multi-Agent Training & Racing

```bash
# 1. Train 5 agents with different reward configurations
python train_ppo_multi.py --num-agents 5 --timesteps 1000000

# 2. View the race
python viewer_viser_mujoco_multi.py --traj-dir multi_hopper_models/trajectories
```

Open http://localhost:8080 to see:
- 5 hoppers racing in parallel lanes
- Comparison plot showing all reward curves
- Individual reward weight controls for each agent
- Real-time recomputation of rewards

## Reward Components

Hopper-v5 reward is decomposed into 3 terms:

1. **Forward Reward** - Encourages forward velocity
   - Formula: `x_velocity`
   - Default weight: 1.0

2. **Control Cost** - Penalizes large actions
   - Formula: `-0.001 * sum(action²)`
   - Default weight: 0.001

3. **Survive Reward** - Bonus for staying upright
   - Formula: `1.0` per step while healthy
   - Default weight: 1.0

**Total Reward** = `forward_weight * reward_forward + ctrl_weight * reward_ctrl + survive_weight * reward_survive`

## File Structure

```
gui_tuner/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
│
├── train_ppo_multi.py                  # Training script (single or multi-agent)
│
├── viewer_viser_mujoco.py              # Single agent 3D viewer
├── viewer_viser_mujoco_multi.py        # Multi-agent race viewer
│
├── trajectories/                       # Single agent trajectories
│   └── hopper_rollout.npz
│
├── multi_hopper_models/                # Multi-agent models & trajectories
│   ├── agent_0_balanced/
│   ├── agent_1_speed_demon/
│   ├── agent_2_efficient/
│   ├── agent_3_conservative/
│   ├── agent_4_aggressive/
│   └── trajectories/
│       ├── agent_0_balanced_rollout.npz
│       ├── agent_1_speed_demon_rollout.npz
│       ├── agent_2_efficient_rollout.npz
│       ├── agent_3_conservative_rollout.npz
│       └── agent_4_aggressive_rollout.npz
│
└── trash_viewers/                      # Archived development files
```

## Training Options

### `train_ppo_multi.py` (Single or Multi-Agent)

```bash
python train_ppo_multi.py \
  --num-agents 5 \
  --timesteps 1000000 \
  --output-dir multi_hopper_models
```

Trains 5 agents with different reward configurations:
- **Balanced**: forward=1.0, ctrl=0.001, survive=1.0
- **Speed Demon**: forward=3.0, ctrl=0.0001, survive=0.3
- **Efficient**: forward=1.0, ctrl=0.002, survive=1.5
- **Conservative**: forward=0.5, ctrl=0.003, survive=2.0
- **Aggressive**: forward=2.5, ctrl=0.0005, survive=0.8

## Viewer Controls

### Single Agent Viewer

**Playback**:
- ▶ Play/Pause button
- Speed slider (0.1x to 5.0x)
- Step slider (scrub through timeline)
- High Quality checkbox (60 FPS vs 30 FPS)

**Reward Tuning**:
- Forward Weight slider (0.0 to 5.0)
- Control Weight slider (0.0 to 0.01)
- Survive Weight slider (0.0 to 3.0)
- Real-time plot updates as you adjust

**Display**:
- Progress bar with percentage
- Current step / total steps
- Total reward value
- Individual weighted term values

### Multi-Agent Viewer

**Playback**: Same as single agent

**Reward Weights**: Separate sliders for each of the 5 agents
- Adjust any agent's weights to see "what if" scenarios
- Plots update in real-time
- Cumulative rewards recalculated

**Agent Info**:
- Color-coded agent names
- Current cumulative reward
- "(FINISHED)" indicator for completed runs

**Comparison Plot**:
- All 5 reward curves overlaid
- Color-matched to agent colors
- X-axis: Steps (0 to max trajectory length)
- Y-axis: Cumulative reward

## Performance Tips

1. **High Quality Mode**: Enable "High Quality (60 FPS)" for smoother animation
2. **Disable if laggy**: Uncheck for 30 FPS on slower machines
3. **Reduce agents**: Train fewer agents if visualization is slow
4. **Shorter trajectories**: Use `--timesteps` to limit trajectory length

## Technical Details

### Trajectory Format (.npz)

Each trajectory file contains:
- `qpos`: Joint positions at each timestep
- `qvel`: Joint velocities at each timestep
- `observations`: Full state observations
- `actions`: Actions taken
- `rewards`: Total rewards
- `reward_forward`: Forward velocity rewards
- `reward_ctrl`: Control cost penalties
- `reward_survive`: Survival bonuses

### 3D Rendering

- Uses MuJoCo for physics simulation
- Viser for web-based 3D visualization
- Geometry approximations (boxes) for compatibility
- Real-time mesh updates at 60 FPS

### Reward Recomputation

When you adjust sliders, the viewer:
1. Retrieves stored reward components from trajectory
2. Applies new weights: `total = w1*r1 + w2*r2 + w3*r3`
3. Updates plots and cumulative values
4. Does NOT re-run the simulation (instant update)

## Troubleshooting

### Environment Setup Issues

**"No module named 'mujoco'" or "No module named 'gymnasium'"**
```bash
# Make sure virtual environment is activated
source .venv/bin/activate  # macOS/Linux
.venv\Scripts\activate     # Windows

# Reinstall dependencies
pip install -r requirements.txt
```

**"Python version not supported"**
- MuJoCo requires Python 3.11-3.13
- Check version: `python --version`
- Use pyenv or conda to install Python 3.11 (see setup section)

**"Command not found: python3"**
```bash
# Try 'python' instead of 'python3'
python -m venv .venv

# Or install Python 3
# macOS: brew install python@3.11
# Ubuntu: sudo apt install python3.11
```

### Training Issues

**"Out of memory" during training**
- Reduce `--num-envs` (default is 4)
- Reduce `--timesteps`
- Close other applications

**Training is very slow**
- Normal: 500k timesteps takes ~10-20 minutes
- Use fewer agents: `--num-agents 1`
- Reduce timesteps for testing: `--timesteps 100000`

### Viewer Issues

**"Address already in use" error**
```bash
# Use a different port
python viewer_viser_mujoco.py --port 8081
```

**Viewer crashes or segfaults**
- Use the multi-agent viewer (more stable)
- Single viewer has known threading issues with rapid playback
- Avoid rapid scrubbing through timeline

**"No trajectories found"**
```bash
# Make sure you've trained first
python train_ppo_multi.py --num-agents 5 --timesteps 1000000

# Check that files exist
ls multi_hopper_models/trajectories/
```

**Browser shows "Connection refused"**
- Wait 2-3 seconds after starting viewer
- Check terminal for correct URL
- Try http://127.0.0.1:8080 instead of localhost

### Plot Issues

**Plots don't update when scrubbing
- Fixed: Removed debouncing for real-time updates
- Should update immediately on slider change

**Plots are not full size by default - harder to view while tuning**
- Pending fix:

### Agent disappears after finishing
- Fixed: Agents now freeze at last frame with "(FINISHED)" indicator

## RL Terminology

Understanding the correct terms helps with clarity and debugging:

| Term | Definition | Example |
|------|------------|---------|
| **Agent** | The learning entity (PPO model) | "Train a PPO agent" |
| **Policy (π)** | Agent's decision function mapping states to actions | `MlpPolicy` neural network |
| **Trajectory (τ)** | Recorded sequence of (state, action, reward, next_state) | `.npz` files with qpos, rewards |
| **Rollout** | Process of executing agent to generate trajectory | "Rollout trained agent" |
| **Episode** | Single run from start to terminal state | "Episode ended at step 909" |
| **Timestep** | Single (s, a, r, s') transition | "1000 timesteps" |

**Key Distinction:**
- **Policy** = The function that decides actions (lives inside the agent)
- **Trajectory** = The recorded data from executing that policy

When you "select a trajectory" in the viewer, you're choosing which **recorded execution** to visualize, not which **decision function** to use.

## Future Enhancements

- [ ] Add more reward terms (energy efficiency, smoothness)
- [ ] Export custom weight configurations
- [ ] Save reweighted trajectories
- [ ] Multi-trajectory comparison in single viewer
- [ ] Heatmap visualization of reward contributions
- [ ] Real-time training visualization

## Credits

Built with:
- **Gymnasium** - RL environments
- **Stable-Baselines3** - PPO implementation
- **MuJoCo** - Physics simulation
- **Viser** - 3D web visualization
- **NumPy** - Numerical computing

---

**Status**: ✅ Fully functional with Python 3.11 + MuJoCo
**Version**: Hopper-v5
**Last Updated**: 2025-01-21
