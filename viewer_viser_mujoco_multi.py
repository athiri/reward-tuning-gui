"""
Viser viewer for multiple Hopper agents side-by-side
Shows different training configurations running simultaneously
"""
import argparse
import os
import time
import threading
import numpy as np
import viser
import viser.uplot as uplot
import gymnasium as gym
from typing import List, Dict
import mujoco
import glob
import warnings

# Suppress gymnasium deprecation warnings
warnings.filterwarnings('ignore', category=DeprecationWarning, module='gymnasium')


class MultiHopperViewer:
    def __init__(self, traj_dir: str, port: int = 8080):
        self.traj_dir = traj_dir
        self.port = port
        
        # Load all trajectories
        self.trajectories = self.load_trajectories()
        self.num_agents = len(self.trajectories)
        
        if self.num_agents == 0:
            raise ValueError(f"No trajectories found in {traj_dir}")
        
        print(f"Loaded {self.num_agents} agent trajectories")
        
        # Use the longest trajectory for timeline
        self.T = max(len(traj['qpos']) for traj in self.trajectories)
        
        # Setup viser server with dark mode
        self.server = viser.ViserServer(port=port)
        self.server.gui.configure_theme(dark_mode=True)
        
        # Create MuJoCo models for each agent
        self.envs = []
        self.models = []
        self.datas = []
        
        for i in range(self.num_agents):
            env = gym.make('Hopper-v5')
            self.envs.append(env)
            self.models.append(env.unwrapped.model)
            self.datas.append(env.unwrapped.data)
        
        # Playback state
        self.idx = 0
        self.play = False
        self.interpolation_enabled = True  # Smooth interpolation between frames
        
        # Setup scene and GUI
        self._setup_scene()
        self._setup_gui()
        
    def load_trajectories(self) -> List[Dict]:
        """Load all trajectory files from directory"""
        traj_files = sorted(glob.glob(os.path.join(self.traj_dir, "*_rollout.npz")))
        
        trajectories = []
        for traj_file in traj_files:
            print(f"Loading {os.path.basename(traj_file)}...")
            data = np.load(traj_file)
            
            # Extract agent name from filename
            basename = os.path.basename(traj_file)
            agent_name = basename.replace('_rollout.npz', '').replace('agent_', '')
            
            trajectories.append({
                'name': agent_name,
                'qpos': data['qpos'],
                'qvel': data['qvel'],
                'rewards': data['rewards'],
                'reward_forward': data['reward_forward'],
                'reward_ctrl': data['reward_ctrl'],
                'reward_survive': data['reward_survive'],
            })
        
        return trajectories
    
    def _setup_scene(self):
        """Setup 3D scene with checkered floor and multiple hoppers"""
        # Floor
        tile_size = 2.0
        num_tiles = 15
        
        for i in range(-num_tiles, num_tiles):
            for j in range(-num_tiles, num_tiles):
                if (i + j) % 2 == 0:
                    color = (40, 60, 80)
                else:
                    color = (30, 45, 60)
                
                self.server.scene.add_box(
                    name=f"/floor/tile_{i}_{j}",
                    dimensions=(tile_size, tile_size, 0.02),
                    color=color,
                    position=(i * tile_size, j * tile_size, -0.01),
                )
        
        # Add coordinate frame
        self.server.scene.add_frame(
            name="/world",
            axes_length=1.0,
            axes_radius=0.02
        )
        
        # Create mesh handles for each agent (will be updated in update_display)
        self.agent_meshes = [[] for _ in range(self.num_agents)]
        
    def _setup_gui(self):
        """Setup GUI controls"""
        with self.server.gui.add_folder("Playback Controls"):
            self.play_pause_button = self.server.gui.add_button("▶ Play")
            self.step_slider = self.server.gui.add_slider(
                "Step",
                min=0,
                max=self.T-1,
                step=1,
                initial_value=0
            )
            self.speed_slider = self.server.gui.add_slider(
                "Speed",
                min=0.1,
                max=5.0,
                step=0.1,
                initial_value=1.0
            )
            
            self.step_text = self.server.gui.add_text("Progress", initial_value="0 / 0")
            self.progress_text = self.server.gui.add_text("Bar", initial_value="")
            
            # Quality settings
            self.quality_checkbox = self.server.gui.add_checkbox(
                "High Quality (60 FPS)",
                initial_value=True
            )
        
        # Agent visibility controls
        with self.server.gui.add_folder("👁️ Agent Visibility", expand_by_default=True):
            self.agent_checkboxes = []
            self.agent_texts = []
            colors = ['🟢', '🔵', '🟡', '🟣', '🟠', '🔴', '⚪', '🟤']
            
            for i, traj in enumerate(self.trajectories):
                color = colors[i % len(colors)]
                
                # Checkbox to show/hide agent
                checkbox = self.server.gui.add_checkbox(
                    f"{color} {traj['name']}",
                    initial_value=True,
                    hint="Toggle visibility in plots and 3D view"
                )
                self.agent_checkboxes.append(checkbox)
                
                # Reward display
                text = self.server.gui.add_text(
                    "Current Reward",
                    initial_value="0.00"
                )
                self.agent_texts.append(text)
                
                # Setup callback for visibility toggle
                @checkbox.on_update
                def _(_):
                    self.update_plots()
                    self.update_display()
        
        
        # Comparison plots
        with self.server.gui.add_folder("📊 Comparison Plots", expand_by_default=True):
            self._setup_plots()
        
        # Reward weight controls - interactive sliders to recompute rewards
        with self.server.gui.add_folder("🎛️ Reward Weights (Adjust to Recompute)", expand_by_default=True):
            self.weight_sliders = {}
            colors = ['🟢', '🔵', '🟡', '🟣', '🟠', '🔴', '⚪', '🟤']  # Extended color list
            
            # Initialize current weights for each agent
            self.current_weights = []
            
            for i, traj in enumerate(self.trajectories):
                with self.server.gui.add_folder(f"{colors[i % len(colors)]} {traj['name']}", expand_by_default=False):
                    # Set initial values based on trajectory name
                    initial_forward = 1.0
                    initial_ctrl = 0.001
                    initial_survive = 1.0
                    
                    forward_slider = self.server.gui.add_slider(
                        "Forward Weight",
                        min=0.0,
                        max=5.0,
                        step=0.1,
                        initial_value=initial_forward
                    )
                    ctrl_slider = self.server.gui.add_slider(
                        "Control Weight",
                        min=0.0,
                        max=0.01,
                        step=0.0001,
                        initial_value=initial_ctrl
                    )
                    survive_slider = self.server.gui.add_slider(
                        "Survive Weight",
                        min=0.0,
                        max=3.0,
                        step=0.1,
                        initial_value=initial_survive
                    )
                    
                    self.weight_sliders[i] = {
                        'forward': forward_slider,
                        'ctrl': ctrl_slider,
                        'survive': survive_slider
                    }
                    
                    self.current_weights.append({
                        'forward': initial_forward,
                        'ctrl': initial_ctrl,
                        'survive': initial_survive
                    })
                    
                    # Add callbacks to update rewards when sliders change
                    def make_update_callback(agent_idx, weight_type):
                        def callback(_):
                            self.current_weights[agent_idx][weight_type] = self.weight_sliders[agent_idx][weight_type].value
                            self.update_plots()
                        return callback
                    
                    forward_slider.on_update(make_update_callback(i, 'forward'))
                    ctrl_slider.on_update(make_update_callback(i, 'ctrl'))
                    survive_slider.on_update(make_update_callback(i, 'survive'))
        
        # Setup callbacks
        @self.play_pause_button.on_click
        def _(_):
            self.play = not self.play
            self.play_pause_button.name = "⏸ Pause" if self.play else "▶ Play"
        
        @self.step_slider.on_update
        def _(_):
            self.idx = self.step_slider.value
            self.update_display()
    
    def _setup_plots(self):
        """Setup comparison plots for all agents"""
        steps_init = np.arange(self.T)
        
        # Colors for different agents (extended list)
        colors = ['#00ff00', '#0088ff', '#ffff00', '#ff00ff', '#ff8800', '#ff0000', '#ffffff', '#8b4513']
        
        # CUMULATIVE rewards comparison
        data_arrays_cum = [steps_init]
        series_list_cum = [uplot.Series()]
        
        for i, traj in enumerate(self.trajectories):
            # Pad trajectory if shorter than max
            rewards = np.pad(
                traj['rewards'],
                (0, self.T - len(traj['rewards'])),
                constant_values=np.nan
            )
            cumulative = np.nancumsum(rewards)  # Cumulative sum ignoring NaN
            data_arrays_cum.append(cumulative)
            series_list_cum.append(uplot.Series(
                label=traj['name'],
                stroke=colors[i % len(colors)],
                width=2.5,
                points={"show": False}
            ))
        
        self.plot_cumulative = self.server.gui.add_uplot(
            data=tuple(data_arrays_cum),
            series=tuple(series_list_cum),
            title="Cumulative Reward Comparison (Episode Return)",
            scales={"x": {"time": False}},
            axes=(
                uplot.Axis(label="Steps"),
                uplot.Axis(label="Cumulative Reward"),
            ),
            aspect=2.0
        )
        
        # PER-TIMESTEP rewards comparison
        data_arrays_step = [steps_init]
        series_list_step = [uplot.Series()]
        
        for i, traj in enumerate(self.trajectories):
            rewards = np.pad(
                traj['rewards'],
                (0, self.T - len(traj['rewards'])),
                constant_values=np.nan
            )
            data_arrays_step.append(rewards)
            series_list_step.append(uplot.Series(
                label=traj['name'],
                stroke=colors[i % len(colors)],
                width=2,
                points={"show": False}
            ))
        
        self.plot_timestep = self.server.gui.add_uplot(
            data=tuple(data_arrays_step),
            series=tuple(series_list_step),
            title="Per-Timestep Reward Comparison",
            scales={"x": {"time": False}},
            axes=(
                uplot.Axis(label="Steps"),
                uplot.Axis(label="Reward per Step"),
            ),
            aspect=2.0
        )
    
    def update_plots(self):
        """Update plots with recomputed rewards based on current weights and visibility"""
        if not hasattr(self, 'plot_cumulative') or not hasattr(self, 'plot_timestep'):
            return
        
        steps = np.arange(self.T)
        data_arrays_cum = [steps]
        data_arrays_step = [steps]
        series_list_cum = [uplot.Series()]  # x-axis
        series_list_step = [uplot.Series()]  # x-axis
        
        # Colors for different agents
        colors = ['#00ff00', '#0088ff', '#ffff00', '#ff00ff', '#ff8800', '#ff0000', '#ffffff', '#8b4513']
        
        for i, traj in enumerate(self.trajectories):
            # Recompute rewards with current weights
            weights = self.current_weights[i]
            recomputed_rewards = (
                traj['reward_forward'] * weights['forward'] +
                traj['reward_ctrl'] * weights['ctrl'] +
                traj['reward_survive'] * weights['survive']
            )
            
            # Pad if shorter than max
            padded_rewards = np.pad(
                recomputed_rewards,
                (0, self.T - len(recomputed_rewards)),
                constant_values=np.nan
            )
            
            # Check if agent is visible
            is_visible = self.agent_checkboxes[i].value
            
            if is_visible:
                # Add normal data
                data_arrays_step.append(padded_rewards)
                cumulative = np.nancumsum(padded_rewards)
                data_arrays_cum.append(cumulative)
                
                # Add visible series
                series_list_cum.append(uplot.Series(
                    label=traj['name'],
                    stroke=colors[i % len(colors)],
                    width=2.5,
                    points={"show": False}
                ))
                series_list_step.append(uplot.Series(
                    label=traj['name'],
                    stroke=colors[i % len(colors)],
                    width=2,
                    points={"show": False}
                ))
            else:
                # Add NaN data to maintain array structure
                data_arrays_cum.append(np.full(self.T, np.nan))
                data_arrays_step.append(np.full(self.T, np.nan))
                
                # Add invisible series (stroke with alpha=0 or width=0)
                series_list_cum.append(uplot.Series(
                    label=traj['name'],
                    stroke=colors[i % len(colors)],
                    width=0,  # Hide by setting width to 0
                    points={"show": False}
                ))
                series_list_step.append(uplot.Series(
                    label=traj['name'],
                    stroke=colors[i % len(colors)],
                    width=0,  # Hide by setting width to 0
                    points={"show": False}
                ))
        
        # Update both plots with new data AND series
        self.plot_cumulative.data = tuple(data_arrays_cum)
        self.plot_cumulative.series = tuple(series_list_cum)
        self.plot_timestep.data = tuple(data_arrays_step)
        self.plot_timestep.series = tuple(series_list_step)
    
    def update_display(self):
        """Update 3D visualization for all agents"""
        # Update progress
        self.step_text.value = f"{self.idx} / {self.T-1}"
        progress = self.idx / max(1, self.T - 1)
        filled = int(progress * 10)
        bar = "█" * filled + "░" * (10 - filled)
        self.progress_text.value = f"{bar} {int(progress * 100)}%"
        
        # Spacing between agents (reduced by half)
        agent_spacing = 2.5
        
        for agent_idx, traj in enumerate(self.trajectories):
            # Check if agent is visible
            is_visible = self.agent_checkboxes[agent_idx].value
            
            # If trajectory ended, show last frame (frozen)
            if self.idx >= len(traj['qpos']):
                # Use last available frame
                frame_idx = len(traj['qpos']) - 1
            else:
                frame_idx = self.idx
            
            # Get state using frame_idx
            qpos = np.array(traj['qpos'][frame_idx], dtype=np.float64)
            qvel = np.array(traj['qvel'][frame_idx], dtype=np.float64)
            
            # Normalize X position - subtract starting X to align all at same starting line
            if not hasattr(self, 'start_x_positions'):
                self.start_x_positions = [traj['qpos'][0][0] for traj in self.trajectories]
            
            # Set MuJoCo state (without offset - we'll offset during rendering)
            env = self.envs[agent_idx]
            env.unwrapped.set_state(qpos, qvel)
            mujoco.mj_forward(self.models[agent_idx], self.datas[agent_idx])
            
            # Render meshes with Y offset and X normalization (only if visible)
            y_offset = agent_idx * agent_spacing
            x_offset = -self.start_x_positions[agent_idx]  # Align to same starting line
            self._render_agent_meshes(agent_idx, y_offset, x_offset, visible=is_visible)
            
            # Update agent info with recomputed reward
            weights = self.current_weights[agent_idx]
            # Use frame_idx for reward calculation
            end_idx = min(frame_idx + 1, len(traj['reward_forward']))
            recomputed_rewards = (
                traj['reward_forward'][:end_idx] * weights['forward'] +
                traj['reward_ctrl'][:end_idx] * weights['ctrl'] +
                traj['reward_survive'][:end_idx] * weights['survive']
            )
            cumulative_reward = np.sum(recomputed_rewards)
            status = " (FINISHED)" if self.idx >= len(traj['qpos']) else ""
            self.agent_texts[agent_idx].value = f"Reward: {cumulative_reward:.2f}{status}"
    
    def _render_agent_meshes(self, agent_idx: int, y_offset: float, x_offset: float = 0, visible: bool = True):
        """Render MuJoCo meshes for one agent with Y offset for side-by-side display"""
        data = self.datas[agent_idx]
        model = self.models[agent_idx]
        
        # Clear old meshes safely
        for mesh_handle in self.agent_meshes[agent_idx]:
            try:
                mesh_handle.remove()
            except (KeyError, ValueError):
                pass  # Already removed
        self.agent_meshes[agent_idx].clear()
        
        # If not visible, don't render anything
        if not visible:
            return
        
        # Agent colors (extended list for any number of agents)
        colors_rgb = [
            (0, 255, 0),      # Green
            (0, 136, 255),    # Blue
            (255, 255, 0),    # Yellow
            (255, 0, 255),    # Magenta
            (255, 136, 0),    # Orange
            (255, 0, 0),      # Red
            (255, 255, 255),  # White
            (139, 69, 19),    # Brown
        ]
        agent_color = colors_rgb[agent_idx % len(colors_rgb)]
        
        # Render each geom
        for geom_id in range(model.ngeom):
            geom_type = model.geom_type[geom_id]
            geom_size = model.geom_size[geom_id]
            geom_pos = data.geom_xpos[geom_id].copy()
            geom_mat = data.geom_xmat[geom_id].reshape(3, 3)
            
            # Skip floor geoms (only skip if significantly below ground)
            if geom_pos[2] < -0.1:
                continue
            
            # Skip if geom has zero size (invalid)
            if np.all(geom_size == 0):
                continue
            
            # Apply offsets for race positioning
            geom_pos[0] += x_offset  # Align to same starting line
            geom_pos[1] += y_offset  # Side-by-side lanes
            
            # Create mesh based on type with better approximations
            if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                # Approximate capsule with elongated box (better proportions)
                length = geom_size[1] * 2
                radius = geom_size[0]
                mesh = self.server.scene.add_box(
                    name=f"/agent_{agent_idx}/geom_{geom_id}",
                    dimensions=(radius * 1.8, radius * 1.8, length + radius),  # Slightly rounded appearance
                    color=agent_color,
                    position=geom_pos,
                    wxyz=self._mat_to_quat(geom_mat)
                )
                self.agent_meshes[agent_idx].append(mesh)
            elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                # Sphere - use cube with equal dimensions
                radius = geom_size[0]
                mesh = self.server.scene.add_box(
                    name=f"/agent_{agent_idx}/geom_{geom_id}",
                    dimensions=(radius * 2, radius * 2, radius * 2),
                    color=agent_color,
                    position=geom_pos
                )
                self.agent_meshes[agent_idx].append(mesh)
            elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                # Box geometry
                mesh = self.server.scene.add_box(
                    name=f"/agent_{agent_idx}/geom_{geom_id}",
                    dimensions=(geom_size[0] * 2, geom_size[1] * 2, geom_size[2] * 2),
                    color=agent_color,
                    position=geom_pos,
                    wxyz=self._mat_to_quat(geom_mat)
                )
                self.agent_meshes[agent_idx].append(mesh)
    
    def _mat_to_quat(self, mat):
        """Convert rotation matrix to quaternion (w, x, y, z)"""
        trace = np.trace(mat)
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (mat[2, 1] - mat[1, 2]) * s
            y = (mat[0, 2] - mat[2, 0]) * s
            z = (mat[1, 0] - mat[0, 1]) * s
        elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
            s = 2.0 * np.sqrt(1.0 + mat[0, 0] - mat[1, 1] - mat[2, 2])
            w = (mat[2, 1] - mat[1, 2]) / s
            x = 0.25 * s
            y = (mat[0, 1] + mat[1, 0]) / s
            z = (mat[0, 2] + mat[2, 0]) / s
        elif mat[1, 1] > mat[2, 2]:
            s = 2.0 * np.sqrt(1.0 + mat[1, 1] - mat[0, 0] - mat[2, 2])
            w = (mat[0, 2] - mat[2, 0]) / s
            x = (mat[0, 1] + mat[1, 0]) / s
            y = 0.25 * s
            z = (mat[1, 2] + mat[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + mat[2, 2] - mat[0, 0] - mat[1, 1])
            w = (mat[1, 0] - mat[0, 1]) / s
            x = (mat[0, 2] + mat[2, 0]) / s
            y = (mat[1, 2] + mat[2, 1]) / s
            z = 0.25 * s
        
        return np.array([w, x, y, z])
    
    def run(self):
        """Main loop"""
        time.sleep(0.5)
        self.update_display()
        
        def animation_loop():
            while True:
                speed = self.speed_slider.value
                # Adjust FPS based on quality setting
                fps = 60 if self.quality_checkbox.value else 30
                time.sleep((1/fps) / speed)
                if self.play:
                    self.idx = (self.idx + 1) % self.T
                    self.step_slider.value = self.idx
                    self.update_display()
        
        thread = threading.Thread(target=animation_loop, daemon=True)
        thread.start()
        
        print(f"✅ Multi-Hopper viewer running at http://localhost:{self.port}")
        print(f"   Displaying {self.num_agents} agents side-by-side")
        
        while True:
            time.sleep(1.0)


def main():
    parser = argparse.ArgumentParser(description='Multi-Hopper Viser Viewer')
    parser.add_argument('--traj-dir', type=str, required=True, help='Directory containing trajectory files')
    parser.add_argument('--port', type=int, default=8080, help='Viser server port')
    
    args = parser.parse_args()
    
    viewer = MultiHopperViewer(traj_dir=args.traj_dir, port=args.port)
    viewer.run()


if __name__ == "__main__":
    main()
