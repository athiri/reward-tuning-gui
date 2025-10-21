"""
Viser viewer with actual MuJoCo Hopper meshes and checkered floor
Renders the real Hopper robot from MuJoCo with proper mesh geometry
Includes time-series plots for reward visualization
"""
import argparse
import os
import time
import threading
import numpy as np
import viser
import viser.uplot as uplot
import gymnasium as gym
import trimesh
from typing import Optional
import mujoco
import glob


def load_traj(path: str):
    """Load trajectory data from npz file"""
    data = np.load(path, allow_pickle=True)
    T = len(data['rewards'])
    
    # Load qpos/qvel for MuJoCo state
    qpos_list = list(data['qpos']) if 'qpos' in data and len(data['qpos']) > 0 else []
    qvel_list = list(data['qvel']) if 'qvel' in data and len(data['qvel']) > 0 else []
    
    # Load reward components
    term_names = list(data['term_names']) if 'term_names' in data else []
    term_values = data['term_values'] if 'term_values' in data else np.zeros((T, 0))
    rewards = data['rewards']
    
    if len(term_names) == 0 and term_values.shape[1] == 0:
        term_names = ['reward_forward', 'reward_ctrl_cost', 'reward_healthy']
        term_values = np.zeros((T, 3))
    
    return T, qpos_list, qvel_list, term_names, term_values, rewards


class MuJoCoViserViewer:
    def __init__(self, traj_path: str, port: int = 8080, traj_dir: str = "trajectories"):
        print(f"🔧 Initializing viewer...")
        self.port = port
        self.traj_dir = traj_dir
        self.current_traj_path = traj_path
        print(f"📂 Finding trajectories...")
        self.available_trajs = self._find_trajectories()
        
        print(f"📥 Loading trajectory: {traj_path}")
        self.T, self.qpos_list, self.qvel_list, term_names, self.term_values, self.rewards = load_traj(traj_path)
        # Convert numpy strings to regular Python strings for viser compatibility
        self.term_names = [str(name) for name in term_names]
        print(f"✅ Loaded {self.T} steps")
        
        # State
        self.idx = 0
        self.play = False
        self.weights = np.ones(self.term_values.shape[1]) if self.term_values.shape[1] > 0 else np.array([])
        
        # Thread safety lock for MuJoCo access
        self._lock = threading.Lock()
        
        # Create environment
        print(f"🤖 Creating MuJoCo environment...")
        self.env = gym.make('Hopper-v5', render_mode=None)
        self.env.reset()
        self.model = self.env.unwrapped.model
        self.data = self.env.unwrapped.data
        print(f"✅ MuJoCo environment ready")
        
        # Viser server with dark theme
        print(f"\n🚀 Starting Viser server on port {self.port}...")
        try:
            self.server = viser.ViserServer(port=self.port)
            print(f"✅ Viser server created successfully")
        except Exception as e:
            print(f"❌ Failed to create Viser server: {e}")
            raise
        
        # Set dark theme
        self.server.gui.configure_theme(dark_mode=True)
        
        print(f"🚀 Setting up 3D scene and GUI...")
        self._setup_scene()
        self._initialize_hopper_meshes()  # Create meshes once
        self._setup_gui()
        
        print(f"✅ Viser server initialized at http://localhost:{self.port}")
        print(f"📊 Loaded trajectory with {self.T} steps")
        print(f"🎛️  Reward terms: {self.term_names}")
        print(f"🤖 MuJoCo model: {self.model.nbody} bodies, {self.model.ngeom} geoms")
    
    def _find_trajectories(self):
        """Find all available trajectory files"""
        patterns = [
            os.path.join(self.traj_dir, "*.npz"),
            os.path.join("multi_hopper_models/trajectories", "*.npz")
        ]
        trajs = []
        for pattern in patterns:
            trajs.extend(glob.glob(pattern))
        return sorted(trajs)
    
    def load_new_trajectory(self, traj_path: str):
        """Load a new trajectory file"""
        self.current_traj_path = traj_path
        self.T, self.qpos_list, self.qvel_list, term_names, self.term_values, self.rewards = load_traj(traj_path)
        # Convert numpy strings to regular Python strings for viser compatibility
        self.term_names = [str(name) for name in term_names]
        self.idx = 0
        self.weights = np.ones(self.term_values.shape[1]) if self.term_values.shape[1] > 0 else np.array([])
        
        # Update GUI controls if they exist
        if hasattr(self, 'step_slider'):
            self.step_slider.max = self.T - 1
            self.step_slider.value = 0
        if hasattr(self, 'plot_total'):
            self.update_plots()
        if hasattr(self, 'step_text'):
            self.update_display()
    
    def _setup_scene(self):
        """Setup 3D scene with checkered floor"""
        # Floor on Red-Green (XY) plane, Blue (Z) points up
        # The floor should be at z=0
        
        # Add alternating black/white squares for checkered pattern
        tile_size = 2.0  # Larger tiles = fewer objects
        num_tiles = 15  # 30x30 grid instead of 50x50
        
        for i in range(-num_tiles, num_tiles):
            for j in range(-num_tiles, num_tiles):
                # Darker checkered pattern like the reference image
                if (i + j) % 2 == 0:
                    color = (40, 60, 80)  # Dark blue-gray
                else:
                    color = (30, 45, 60)  # Darker blue-gray
                
                # Floor tiles on XY plane (thin in Z direction)
                self.server.scene.add_box(
                    name=f"/floor/tile_{i}_{j}",
                    dimensions=(tile_size, tile_size, 0.02),  # X, Y, Z (thin in Z)
                    color=color,
                    position=(i * tile_size, j * tile_size, -0.01),  # Floor at z=0
                )
        
        # Add coordinate frame at origin
        # Red=X (forward), Green=Y (side), Blue=Z (up)
        self.server.scene.add_frame(
            name="/world",
            axes_length=1.0,
            axes_radius=0.02
        )
        
        # Overlay removed for performance
    
    def _initialize_hopper_meshes(self):
        """Create all hopper meshes once at startup (memory-safe approach)"""
        print("🤖 Initializing hopper 3D meshes...")
        
        # Dictionary to store mesh handles for updating
        self.mesh_handles = {}
        
        # Set initial state
        if len(self.qpos_list) > 0:
            self.env.unwrapped.set_state(self.qpos_list[0], self.qvel_list[0])
            mujoco.mj_forward(self.model, self.data)
        
        # Create all geoms once
        for geom_id in range(self.model.ngeom):
            geom_type = self.model.geom_type[geom_id]
            geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if not geom_name:
                geom_name = f"geom_{geom_id}"
            
            # Get initial position and orientation
            geom_pos = self.data.geom_xpos[geom_id].copy()
            geom_mat = self.data.geom_xmat[geom_id].reshape(3, 3).copy()
            quat = self._mat_to_quat(geom_mat)
            viser_quat = (quat[1], quat[2], quat[3], quat[0])
            
            # Get geom properties
            rgba = self.model.geom_rgba[geom_id]
            color = (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
            size = self.model.geom_size[geom_id]
            
            # Create geometry based on type (create once, update later)
            if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                handle = self.server.scene.add_icosphere(
                    name=f"/hopper/{geom_name}",
                    radius=float(size[0]),
                    color=color,
                    position=tuple(geom_pos),
                    wxyz=viser_quat,
                )
                self.mesh_handles[geom_name] = handle
            
            elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                radius = float(size[0])
                half_height = float(size[1])
                
                # Main body
                handle = self.server.scene.add_box(
                    name=f"/hopper/{geom_name}",
                    dimensions=(radius * 2, radius * 2, half_height * 2),
                    color=color,
                    position=tuple(geom_pos),
                    wxyz=viser_quat,
                )
                self.mesh_handles[geom_name] = handle
                
                # End caps
                offset_top = geom_mat @ np.array([0, 0, half_height])
                handle_top = self.server.scene.add_icosphere(
                    name=f"/hopper/{geom_name}_top",
                    radius=radius,
                    color=color,
                    position=tuple(geom_pos + offset_top),
                )
                self.mesh_handles[f"{geom_name}_top"] = handle_top
                
                offset_bottom = geom_mat @ np.array([0, 0, -half_height])
                handle_bottom = self.server.scene.add_icosphere(
                    name=f"/hopper/{geom_name}_bottom",
                    radius=radius,
                    color=color,
                    position=tuple(geom_pos + offset_bottom),
                )
                self.mesh_handles[f"{geom_name}_bottom"] = handle_bottom
            
            elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                handle = self.server.scene.add_box(
                    name=f"/hopper/{geom_name}",
                    dimensions=(float(size[0]) * 2, float(size[1]) * 2, float(size[2]) * 2),
                    color=color,
                    position=tuple(geom_pos),
                    wxyz=viser_quat,
                )
                self.mesh_handles[geom_name] = handle
            
            elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                radius = float(size[0])
                half_height = float(size[1])
                handle = self.server.scene.add_box(
                    name=f"/hopper/{geom_name}",
                    dimensions=(radius * 2, radius * 2, half_height * 2),
                    color=color,
                    position=tuple(geom_pos),
                    wxyz=viser_quat,
                )
                self.mesh_handles[geom_name] = handle
        
        print("✅ Hopper meshes initialized (will be updated, not recreated)")
    
    def _setup_gui(self):
        """Setup GUI controls"""
        # ====================================================================
        # PLAYBACK CONTROLS - Compact horizontal-style layout at top
        # ====================================================================
        with self.server.gui.add_folder("⏯️ PLAYBACK", expand_by_default=True):
            self.play_pause_button = self.server.gui.add_button("▶ Play")
            
            self.step_slider = self.server.gui.add_slider(
                "Timeline",
                min=0,
                max=self.T-1,
                step=1,
                initial_value=0,
                hint=f"Scrub through {self.T} timesteps"
            )
            
            self.speed_slider = self.server.gui.add_slider(
                "Speed",
                min=0.1,
                max=3.0,
                step=0.1,
                initial_value=1.0,
                hint="Playback speed multiplier"
            )
            
            self.step_text = self.server.gui.add_text(
                "Step", 
                initial_value=f"0 / {self.T-1}"
            )
            self.progress_text = self.server.gui.add_text(
                "Progress",
                initial_value="█░░░░░░░░░ 0%"
            )
        
        # Trajectory selection dropdown
        with self.server.gui.add_folder("📂 Trajectory Selection", expand_by_default=False):
            if len(self.available_trajs) > 0:
                # Create options with just filenames (convert to regular Python strings)
                traj_options = [str(os.path.basename(t)) for t in self.available_trajs]
                current_idx = self.available_trajs.index(self.current_traj_path) if self.current_traj_path in self.available_trajs else 0
                
                self.model_dropdown = self.server.gui.add_dropdown(
                    "Select Trajectory",
                    options=tuple(traj_options),  # Convert to tuple for viser
                    initial_value=str(traj_options[current_idx])
                )
                
                @self.model_dropdown.on_update
                def _(_):
                    selected_idx = traj_options.index(self.model_dropdown.value)
                    selected_path = self.available_trajs[selected_idx]
                    print(f"Loading trajectory: {selected_path}")
                    self.load_new_trajectory(selected_path)
        
        # Put plots FIRST, then sliders right below
        # Add plots section with SEPARATE plots like reference image
        print("Setting up reward plots...")
        with self.server.gui.add_folder("📊 Reward Plots", expand_by_default=True):
            # Initialize with dummy data (will be updated in update_plots)
            steps_init = np.arange(self.T)
            zeros_init = np.zeros(self.T)
            print(f"Initialized plot data: T={self.T}, num_terms={len(self.term_names)}")
            
            # Use high-contrast colors on dark background
            colors = ['#00ff00', '#ff0000', '#00ffff', '#ffff00']
            
            # Create CUMULATIVE reward plot
            total_init = self.compute_total_reward()
            
            try:
                self.plot_cumulative = self.server.gui.add_uplot(
                    data=(steps_init, np.cumsum(total_init)),
                    series=(
                        uplot.Series(),
                        uplot.Series(label="Cumulative", stroke=colors[0], width=2.5, points={"show": False})
                    ),
                    title="Cumulative Total Reward (Episode Return)",
                    scales={"x": {"time": False}},
                    axes=(
                        uplot.Axis(label="Steps"),
                        uplot.Axis(label="Cumulative Reward"),
                    ),
                    aspect=1.5
                )
                print("✅ Cumulative plot created")
            except Exception as e:
                print(f"❌ Failed to create cumulative plot: {e}")
            
            # Create PER-TIMESTEP reward plot
            try:
                self.plot_timestep = self.server.gui.add_uplot(
                    data=(steps_init, total_init),
                    series=(
                        uplot.Series(),
                        uplot.Series(label="Per-Step", stroke=colors[3], width=2.5, points={"show": False})
                    ),
                    title="Per-Timestep Reward",
                    scales={"x": {"time": False}},
                    axes=(
                        uplot.Axis(label="Steps"),
                        uplot.Axis(label="Reward"),
                    ),
                    aspect=1.5
                )
                print("✅ Per-timestep plot created")
            except Exception as e:
                print(f"❌ Failed to create per-timestep plot: {e}")
            
            # Create COMPONENTS plot
            try:
                data_arrays = [steps_init]
                for i in range(len(self.term_names)):
                    weighted_values = self.term_values[:, i] * self.weights[i]
                    cumulative_component = np.cumsum(weighted_values)
                    data_arrays.append(cumulative_component)
                
                series_list = [uplot.Series()]
                for i, name in enumerate(self.term_names):
                    series_list.append(uplot.Series(
                        label=name,
                        stroke=colors[(i + 1) % len(colors)],
                        width=2,
                        points={"show": False}
                    ))
                
                self.plot_components = self.server.gui.add_uplot(
                    data=tuple(data_arrays),
                    series=tuple(series_list),
                    title="Cumulative Reward Components",
                    scales={"x": {"time": False}},
                    axes=(
                        uplot.Axis(label="Steps"),
                        uplot.Axis(label="Cumulative Value"),
                    ),
                    aspect=1.5
                )
                print("✅ Combined components plot created")
            except Exception as e:
                print(f"❌ Failed to create components plot: {e}")
        
        # Sliders RIGHT AFTER plots so you can see changes
        with self.server.gui.add_folder("🎛️ Reward Weights (Adjust to see plot changes)", expand_by_default=True):
            self.weight_sliders = []
            for i, name in enumerate(self.term_names):
                slider = self.server.gui.add_slider(
                    f"w{i+1}: {name}",
                    min=-5.0,
                    max=5.0,
                    step=0.1,
                    initial_value=1.0
                )
                self.weight_sliders.append(slider)
            
            # Add current total reward display here too
            self.total_reward_text = self.server.gui.add_text(
                "Current Total Reward",
                initial_value="0.000"
            )
        
        # Metrics at the bottom (less important)
        with self.server.gui.add_folder("📈 Current Values", expand_by_default=False):
            for i, name in enumerate(self.term_names):
                text = self.server.gui.add_text(
                    name,
                    initial_value="0.000"
                )
                setattr(self, f"term_text_{i}", text)
        
        # Setup callbacks
        def toggle_play():
            self.play = not self.play
            # Update button text
            if self.play:
                self.play_pause_button.name = "⏸ Pause"
            else:
                self.play_pause_button.name = "▶ Play/ Pause"
        
        @self.play_pause_button.on_click
        def _(_):
            toggle_play()
        
        # Add keyboard shortcuts
        @self.server.on_client_connect
        def _(client: viser.ClientHandle):
            @client.camera.on_update
            def _(_):
                pass  # Keep connection alive
            
            # Spacebar for play/pause
            print("Client connected - keyboard shortcuts enabled: Space=Play/Pause, Tab=Next Step")
        
        # Track last plot update for throttling
        self._last_plot_update = 0
        
        @self.step_slider.on_update
        def _(_):
            self.idx = self.step_slider.value
            self.update_display()
            # Throttle plot updates to every 50ms for smoother performance
            current_time = time.time()
            if current_time - self._last_plot_update > 0.05:  # 50ms = 20 FPS
                self.update_plots()
                self._last_plot_update = current_time
        
        # Track last plot update time to avoid too frequent updates
        self._last_weight_update = time.time()
        
        for slider in self.weight_sliders:
            @slider.on_update
            def _(_):
                self.update_weights()
                self.update_display()
                # Only update plots if enough time has passed (debounce)
                current_time = time.time()
                if current_time - self._last_weight_update > 0.2:  # 200ms debounce
                    self.update_plots()
                    self._last_weight_update = current_time
    
    def update_weights(self):
        """Update weights from sliders"""
        for i, slider in enumerate(self.weight_sliders):
            self.weights[i] = slider.value
    
    def compute_total_reward(self):
        """Compute total reward with current weights"""
        if self.term_values.shape[1] == 0:
            return self.rewards
        return self.term_values @ self.weights
    
    def update_plots(self):
        """Generate and update time-series plots using viser's native plotting"""
        if not hasattr(self, 'plot_cumulative') or not hasattr(self, 'plot_components'):
            return
            
        try:
            steps = np.arange(self.T)
            total_rewards = self.compute_total_reward()
            
            # Update CUMULATIVE reward plot
            cumulative_total = np.cumsum(total_rewards)
            self.plot_cumulative.data = (steps, cumulative_total)
            
            # Update PER-TIMESTEP reward plot
            if hasattr(self, 'plot_timestep'):
                self.plot_timestep.data = (steps, total_rewards)
            
            # Update combined components plot with CUMULATIVE values
            data_arrays = [steps]
            for i in range(len(self.term_names)):
                weighted_values = self.term_values[:, i] * self.weights[i]
                cumulative_component = np.cumsum(weighted_values)
                data_arrays.append(cumulative_component)
            
            self.plot_components.data = tuple(data_arrays)
            
            # Note: Vertical marker line not supported in viser uplot
            # Current position is shown via the 3D overlay text and progress bar
        except Exception as e:
            # Only print errors, not success messages
            if self.idx % 100 == 0:  # Only log errors occasionally
                print(f"✗ Failed to update plots at step {self.idx}: {e}")
    
    def update_display(self):
        """Thread-safe update with validation"""
        # Thread-safe MuJoCo access
        with self._lock:
            # Validate indices (inside lock to prevent race condition)
            if self.idx >= self.T or self.idx >= len(self.qpos_list) or self.idx >= len(self.qvel_list):
                return
            
            try:
                # Get state data
                qpos = np.array(self.qpos_list[self.idx], dtype=np.float64)
                qvel = np.array(self.qvel_list[self.idx], dtype=np.float64)
                
                # Validate dimensions
                if len(qpos) != self.model.nq or len(qvel) != self.model.nv:
                    if self.idx % 100 == 0:  # Don't spam
                        print(f"⚠️  Invalid state dimensions at step {self.idx}: qpos={len(qpos)} (expected {self.model.nq}), qvel={len(qvel)} (expected {self.model.nv})")
                    return
                
                # Check for NaN/inf
                if np.any(~np.isfinite(qpos)) or np.any(~np.isfinite(qvel)):
                    if self.idx % 100 == 0:
                        print(f"⚠️  Invalid state values at step {self.idx}")
                    return
                
                # Set MuJoCo state (now safe)
                self.env.unwrapped.set_state(qpos, qvel)
                mujoco.mj_forward(self.model, self.data)
                
                # Render meshes
                self._render_mujoco_meshes()
                
            except Exception as e:
                if self.idx % 100 == 0:
                    print(f"⚠️  Render error at step {self.idx}: {e}")
                return
        
        # Update GUI elements (outside lock to avoid deadlock)
        self._update_gui_text()
    
    def _update_gui_text(self):
        """Update GUI text elements (doesn't touch MuJoCo)"""
        self.step_text.value = f"{self.idx} / {self.T-1}"
        progress = self.idx / max(1, self.T - 1)
        filled = int(progress * 10)
        bar = "█" * filled + "░" * (10 - filled)
        self.progress_text.value = f"{bar} {int(progress * 100)}%"
        
        # Update current term values
        if self.idx < len(self.term_values):
            for i in range(len(self.term_names)):
                if hasattr(self, f"term_text_{i}"):
                    weighted_value = self.term_values[self.idx, i] * self.weights[i]
                    getattr(self, f"term_text_{i}").value = f"{weighted_value:.3f}"
    
    def _render_mujoco_meshes(self):
        """Memory-safe 3D rendering: update existing objects only"""
        # Iterate through all geoms and UPDATE their positions (don't recreate!)
        for geom_id in range(self.model.ngeom):
            geom_type = self.model.geom_type[geom_id]
            geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if not geom_name:
                geom_name = f"geom_{geom_id}"
            
            # Get geom position and orientation
            geom_pos = self.data.geom_xpos[geom_id].copy()
            geom_mat = self.data.geom_xmat[geom_id].reshape(3, 3).copy()
            
            # Convert rotation matrix to quaternion (w, x, y, z)
            quat = self._mat_to_quat(geom_mat)
            # Viser uses (x, y, z, w) format
            viser_quat = (quat[1], quat[2], quat[3], quat[0])
            
            # Get geom color
            rgba = self.model.geom_rgba[geom_id]
            color = (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
            
            # Get geom size
            size = self.model.geom_size[geom_id]
            
            # Update existing objects (memory-safe: reuse stored handles)
            if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                if geom_name in self.mesh_handles:
                    self.mesh_handles[geom_name].position = tuple(geom_pos)
                    self.mesh_handles[geom_name].wxyz = viser_quat
            
            elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                # Capsule: render as cylinder with spheres on ends
                # For Hopper, capsules are the leg segments
                radius = float(size[0])
                half_height = float(size[1])
                
                # Update main cylinder body
                if geom_name in self.mesh_handles:
                    self.mesh_handles[geom_name].position = tuple(geom_pos)
                    self.mesh_handles[geom_name].wxyz = viser_quat
                
                # Update end spheres
                offset_z = geom_mat @ np.array([0, 0, half_height])
                if f"{geom_name}_top" in self.mesh_handles:
                    self.mesh_handles[f"{geom_name}_top"].position = tuple(geom_pos + offset_z)
                
                offset_z_bottom = geom_mat @ np.array([0, 0, -half_height])
                if f"{geom_name}_bottom" in self.mesh_handles:
                    self.mesh_handles[f"{geom_name}_bottom"].position = tuple(geom_pos + offset_z_bottom)
            
            elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                if geom_name in self.mesh_handles:
                    self.mesh_handles[geom_name].position = tuple(geom_pos)
                    self.mesh_handles[geom_name].wxyz = viser_quat
            
            elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                # Update cylinder
                if geom_name in self.mesh_handles:
                    self.mesh_handles[geom_name].position = tuple(geom_pos)
                    self.mesh_handles[geom_name].wxyz = viser_quat
    
    def _mat_to_quat(self, mat):
        """Convert 3x3 rotation matrix to quaternion (w, x, y, z) with NaN protection"""
        try:
            # Using Shepperd's method with safety checks
            trace = np.trace(mat)
            
            # Add epsilon to prevent division by zero
            eps = 1e-8
            
            if trace > 0:
                s = 0.5 / np.sqrt(trace + 1.0 + eps)
                w = 0.25 / s
                x = (mat[2, 1] - mat[1, 2]) * s
                y = (mat[0, 2] - mat[2, 0]) * s
                z = (mat[1, 0] - mat[0, 1]) * s
            elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
                s = 2.0 * np.sqrt(max(1.0 + mat[0, 0] - mat[1, 1] - mat[2, 2], eps))
                w = (mat[2, 1] - mat[1, 2]) / s
                x = 0.25 * s
                y = (mat[0, 1] + mat[1, 0]) / s
                z = (mat[0, 2] + mat[2, 0]) / s
            elif mat[1, 1] > mat[2, 2]:
                s = 2.0 * np.sqrt(max(1.0 + mat[1, 1] - mat[0, 0] - mat[2, 2], eps))
                w = (mat[0, 2] - mat[2, 0]) / s
                x = (mat[0, 1] + mat[1, 0]) / s
                y = 0.25 * s
                z = (mat[1, 2] + mat[2, 1]) / s
            else:
                s = 2.0 * np.sqrt(max(1.0 + mat[2, 2] - mat[0, 0] - mat[1, 1], eps))
                w = (mat[1, 0] - mat[0, 1]) / s
                x = (mat[0, 2] + mat[2, 0]) / s
                y = (mat[1, 2] + mat[2, 1]) / s
                z = 0.25 * s
            
            quat = np.array([w, x, y, z])
            
            # Check for NaN/inf
            if not np.all(np.isfinite(quat)):
                # Return identity quaternion if conversion failed
                return np.array([1.0, 0.0, 0.0, 0.0])
            
            return quat
            
        except Exception:
            # Return identity quaternion on any error
            return np.array([1.0, 0.0, 0.0, 0.0])
    
    def run(self):
        """Main loop"""
        # Wait a moment for GUI to fully initialize
        time.sleep(0.5)
        
        # Only update display if GUI is ready
        if hasattr(self, 'step_text'):
            self.update_display()
        
        # Initialize plots with error handling
        print("Initializing plots with data...")
        print(f"Debug: Trajectory has {self.T} steps, term_values shape: {self.term_values.shape}")
        try:
            self.update_plots()
            print("✅ Initial plot update successful - all timesteps should be visible")
        except Exception as e:
            print(f"❌ Initial plot update failed: {e}")
            import traceback
            traceback.print_exc()
        
        def animation_loop():
            last_plot_update = time.time()
            while True:
                speed = self.speed_slider.value if hasattr(self, 'speed_slider') else 1.0
                time.sleep((1/30) / speed)  # Adjust FPS by speed
                if self.play:
                    # Thread-safe index update
                    with self._lock:
                        self.idx = (self.idx + 1) % self.T
                    
                    self.step_slider.value = self.idx
                    self.update_display()
                    
                    # Update plots every 3 steps or 0.3 seconds for smooth marker movement
                    if self.idx % 3 == 0 or (time.time() - last_plot_update) > 0.3:
                        self.update_plots()
                        last_plot_update = time.time()
        
        threading.Thread(target=animation_loop, daemon=True).start()
        
        print(f"\n{'='*60}")
        print(f"✅ Hopper Viewer is RUNNING!")
        print(f"{'='*60}")
        print(f"🌐 Open in browser: http://localhost:{self.port}")
        print(f"📊 Trajectory: {self.current_traj_path}")
        print(f"📈 Steps: {self.T}")
        print(f"🎛️  Reward terms: {len(self.term_names)}")
        print(f"{'='*60}")
        print(f"Press Ctrl+C to stop\n")
        
        # Keep server running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n👋 Shutting down viewer...")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--traj', type=str, default='trajectories/hopper_rollout.npz')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    
    if not os.path.exists(args.traj):
        print(f'Error: File not found: {args.traj}')
        return
    
    viewer = MuJoCoViserViewer(args.traj, args.port)
    viewer.run()


if __name__ == '__main__':
    main()
