"""
Multi-robot demo replay with visualization and trajectory comparison.

Features:
1. Fixed upside-down rendering
2. Run all 5 robots and create combined video comparison
3. Record EE trajectories (both commanded and actual) with proper extraction
4. Relative pose tracking for fair comparison across different robot starting poses
"""

import os
import sys
import argparse
import numpy as np
import h5py
import cv2
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import copy

cwd = os.getcwd()
sys.path.append(cwd)

from simulator import *
from simulator.wrapper import SimEnvWrapper, SimRobotEnvWrapper
from simulator.wrapper import unwrap_delta_action, unwrap_delta_obs


class CV2RendererFixed:
    """CV2 Renderer with fixed orientation (no upside-down issue)."""
    
    def __init__(
        self,
        device_id,
        sim,
        cam_name,
        width=480,
        height=360,
        depth=False,
        rgb=True,
        gray_3ch=False,
        segmentation=False,
        save_path=None,
        gui=True,
    ) -> None:
        from robosuite.utils.binding_utils import MjRenderContextOffscreen
        self._render_context = MjRenderContextOffscreen(sim, device_id=device_id)
        sim.add_render_context(self._render_context)

        self._width = width
        self._height = height
        self._depth = depth
        self._segmentation = segmentation
        self._cam_id = sim.model.camera_name2id(cam_name)
        self._gui = gui
        self._rgb = rgb
        self._gray_3ch = gray_3ch

        if save_path is not None:
            self._save_file = cv2.VideoWriter(
                save_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height)
            )
        else:
            self._save_file = None

    def render(self):
        self._render_context.render(
            width=self._width,
            height=self._height,
            camera_id=self._cam_id,
            segmentation=self._segmentation,
        )
        img = self._render_context.read_pixels(
            self._width,
            self._height,
            depth=self._depth,
            segmentation=self._segmentation,
        )

        if not self._rgb:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img = np.expand_dims(img, axis=-1)
            if self._gray_3ch:
                img = np.repeat(img, 3, axis=-1)

        # FIX: Flip vertically (MuJoCo returns images with origin at bottom-left)
        img_display = img[::-1, :, ::-1]
        
        if self._save_file is not None:
            self._save_file.write(img_display)
        
        if self._gui:
            cv2.imshow("test", img_display)
            cv2.waitKey(1)
        
        return img

    def get_frame_for_video(self):
        """Get frame suitable for video recording (BGR, correctly oriented)."""
        self._render_context.render(
            width=self._width,
            height=self._height,
            camera_id=self._cam_id,
            segmentation=self._segmentation,
        )
        img = self._render_context.read_pixels(
            self._width,
            self._height,
            depth=self._depth,
            segmentation=self._segmentation,
        )
        return img[::-1, :, ::-1]

    def close(self):
        if self._save_file is not None:
            self._save_file.release()


class TrajectoryRecorder:
    """Records end-effector trajectory during replay with relative pose tracking."""
    
    def __init__(self):
        # Commanded (goal) trajectory
        self.commanded_positions = []
        self.commanded_orientations = []
        
        # Actual (achieved) trajectory
        self.actual_positions = []
        self.actual_orientations = []
        
        # Relative trajectories (for fair comparison)
        self.commanded_relative_positions = []
        self.actual_relative_positions = []
        
        self.gripper_states = []
        
        # Initial poses as reference
        self.initial_commanded_pos = None
        self.initial_commanded_quat = None
        self.initial_actual_pos = None
        self.initial_actual_quat = None
    
    def set_initial_pose(self, commanded_pos: np.ndarray, commanded_quat: np.ndarray,
                         actual_pos: np.ndarray, actual_quat: np.ndarray):
        """Set the initial poses as reference for relative tracking."""
        self.initial_commanded_pos = commanded_pos.copy()
        self.initial_commanded_quat = commanded_quat.copy()
        self.initial_actual_pos = actual_pos.copy()
        self.initial_actual_quat = actual_quat.copy()
    
    def record(self, commanded_pos: np.ndarray, commanded_quat: np.ndarray,
               actual_pos: np.ndarray, actual_quat: np.ndarray, 
               gripper: float = 0.0):
        """Record commanded and actual poses."""
        self.commanded_positions.append(commanded_pos.copy())
        self.commanded_orientations.append(commanded_quat.copy())
        self.actual_positions.append(actual_pos.copy())
        self.actual_orientations.append(actual_quat.copy())
        self.gripper_states.append(gripper)
        
        # Compute relative positions
        if self.initial_commanded_pos is not None:
            self.commanded_relative_positions.append(
                commanded_pos - self.initial_commanded_pos
            )
        else:
            self.commanded_relative_positions.append(commanded_pos.copy())
            
        if self.initial_actual_pos is not None:
            self.actual_relative_positions.append(
                actual_pos - self.initial_actual_pos
            )
        else:
            self.actual_relative_positions.append(actual_pos.copy())
    
    def get_trajectory(self) -> Dict[str, np.ndarray]:
        """Return recorded trajectory as numpy arrays."""
        return {
            'commanded_positions': np.array(self.commanded_positions),
            'commanded_orientations': np.array(self.commanded_orientations),
            'actual_positions': np.array(self.actual_positions),
            'actual_orientations': np.array(self.actual_orientations),
            'commanded_relative_positions': np.array(self.commanded_relative_positions),
            'actual_relative_positions': np.array(self.actual_relative_positions),
            'gripper_states': np.array(self.gripper_states),
            'initial_commanded_pos': self.initial_commanded_pos,
            'initial_actual_pos': self.initial_actual_pos,
        }


def get_ee_pose_from_env(env, robot_name: str, setup: dict, gripper_tool: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract current EE pose from environment based on robot type.
    
    Returns:
        commanded_pos, commanded_quat, actual_pos, actual_quat
    """
    if robot_name == 'abstract':
        # For abstract robot (SimEnvWrapper):
        # - Commanded: from _cur_action["demo_link"]["joint_right_hand"]
        # - Actual: from raw env observation
        
        # Commanded pose
        commanded_pos = np.array(env._cur_action["demo_link"]["joint_right_hand"]["pos"])
        commanded_quat = np.array(env._cur_action["demo_link"]["joint_right_hand"]["quat"])
        
        # Actual pose from raw environment observation
        raw_obs = env._env._get_obs()
        link_name = "right_tool_point" if gripper_tool else "right_eef_point"
        actual_pos = np.array(raw_obs["hand_link"]["link_pose"][link_name]["pos"])
        actual_quat = np.array(raw_obs["hand_link"]["link_pose"][link_name]["quat"])
        
    else:
        # For real robots (SimRobotEnvWrapper):
        # - Commanded: from _goal_hand_pose
        # - Actual: from _cur_hand_pose (updated in _get_action)
        
        commanded_pos = np.array(env._goal_hand_pose["pos"])
        commanded_quat = np.array(env._goal_hand_pose["quat"])
        
        # _cur_hand_pose is updated inside _get_action() from raw obs
        # But we can also read directly from raw obs to be safe
        raw_obs = env._env._get_obs()
        link_name = env._link_name  # This is set correctly based on gripper_tool
        actual_pos = np.array(raw_obs["hand_link"]["link_pose"][link_name]["pos"])
        actual_quat = np.array(raw_obs["hand_link"]["link_pose"][link_name]["quat"])
    
    return commanded_pos, commanded_quat, actual_pos, actual_quat


def replay_single_robot(
    dataset_path: str,
    demo_idx: int,
    task: str,
    robot_name: str,
    gripper_tool: bool = True,
    gui: bool = False,
    cam_name: str = 'frontview',
    width: int = 400,
    height: int = 300
) -> Tuple[List[np.ndarray], TrajectoryRecorder]:
    """
    Replay demo for a single robot and return frames + trajectory.
    """
    # Load demo trajectory
    f = h5py.File(dataset_path, "r")
    demos = list(f["data"].keys())
    demo_name = demos[demo_idx]
    demo = f[f"data/{demo_name}"]
    actions = demo["actions"][()]
    
    print(f"\n=== Replaying Demo for {robot_name.upper()} ===")
    print(f"Demo: {demo_name}, Steps: {actions.shape[0]}")
    
    # Build environment
    env_class = ENVS[task]
    setup = copy.deepcopy(SETUPS[robot_name])  # Don't modify original
    robot_type = setup['robot_type']
    env_config = setup['env_config']

    if gripper_tool:
        env_config = tool_env_config_wrapper(env_config, gripper_name="right_gripper")
        setup['hand'] = setup['hand'].replace("eef", "tool")

    env = env_class(env_config=env_config)
    
    # Setup renderer with fixed orientation
    renderer = CV2RendererFixed(
        device_id=-1, 
        sim=env.sim, 
        gui=gui, 
        width=width, 
        height=height,
        cam_name=cam_name
    )

    if gripper_tool:
        renderer_right = CV2RendererFixed(
            device_id=-1, sim=env.sim, width=128, height=128, 
            cam_name=env.robots["right_gripper"].naming_prefix+'stereo_r_right_hand', 
            rgb=False, gui=False
        )
        renderer_left = CV2RendererFixed(
            device_id=-1, sim=env.sim, width=128, height=128, 
            cam_name=env.robots["right_gripper"].naming_prefix+'stereo_l_right_hand', 
            rgb=False, gui=False
        )
    else:
        renderer_right = CV2RendererFixed(
            device_id=-1, sim=env.sim, width=128, height=128, 
            cam_name=env.robots[robot_type].naming_prefix+'stereo_r_right_hand', 
            rgb=False, gui=False
        )
        renderer_left = CV2RendererFixed(
            device_id=-1, sim=env.sim, width=128, height=128, 
            cam_name=env.robots[robot_type].naming_prefix+'stereo_l_right_hand', 
            rgb=False, gui=False
        )

    # Wrap environment
    if robot_name == 'abstract':
        env_wrapper = SimEnvWrapper
    else:
        env_wrapper = SimRobotEnvWrapper

    env = env_wrapper(
        env, setup, angle_mode='rpy', img_mode='gray',
        unwrap_action_fn=unwrap_delta_action,
        unwrap_obs_fn=unwrap_delta_obs
    )

    env.set_renderer(renderer)
    env.set_stereo_renderer(renderer_right=renderer_right, renderer_left=renderer_left)

    # Initialize trajectory recorder
    traj_recorder = TrajectoryRecorder()
    
    # Reset and record initial pose
    obs = env.reset()
    
    # Get initial poses
    cmd_pos, cmd_quat, act_pos, act_quat = get_ee_pose_from_env(env, robot_name, setup, gripper_tool)
    traj_recorder.set_initial_pose(cmd_pos, cmd_quat, act_pos, act_quat)
    traj_recorder.record(cmd_pos, cmd_quat, act_pos, act_quat, 0.0)
    
    print(f"  Initial commanded pose: {cmd_pos}")
    print(f"  Initial actual pose:    {act_pos}")
    
    # Collect frames
    frames = []
    frame = renderer.get_frame_for_video()
    frames.append(frame)
    
    print("  Starting replay...")

    for step_idx in range(len(actions)):
        action = actions[step_idx]
        obs, reward, done, info = env.step(action)
        
        # Record EE poses
        cmd_pos, cmd_quat, act_pos, act_quat = get_ee_pose_from_env(env, robot_name, setup, gripper_tool)
        gripper = float(action[-1] > 0.5)
        traj_recorder.record(cmd_pos, cmd_quat, act_pos, act_quat, gripper)
        
        # Collect frame
        frame = renderer.get_frame_for_video()
        frames.append(frame)
        
        if step_idx % 100 == 0:
            print(f"    Step {step_idx}/{len(actions)}")
        
        if done:
            print(f"    Episode terminated at step {step_idx}")
            break

    print(f"  Replay finished! Recorded {len(traj_recorder.commanded_positions)} poses")
    
    f.close()
    renderer.close()
    
    return frames, traj_recorder


def extract_demo_trajectory(dataset_path: str, demo_idx: int) -> TrajectoryRecorder:
    """
    Extract the demo trajectory from the dataset as ground truth.
    Since demo actions are deltas, we reconstruct the cumulative trajectory.
    The GT trajectory represents the "intended" relative motion starting from origin.
    """
    f = h5py.File(dataset_path, "r")
    demos = list(f["data"].keys())
    demo_name = demos[demo_idx]
    demo_data = f[f"data/{demo_name}"]
    actions = demo_data["actions"][()]
    
    print(f"\n=== Extracting GT Demo Trajectory ===")
    print(f"Demo: {demo_name}, Steps: {actions.shape[0]}")
    
    traj_recorder = TrajectoryRecorder()
    
    # Start from origin (relative frame)
    current_pos = np.zeros(3)
    identity_quat = np.array([0, 0, 0, 1])  # xyzw
    
    # Set initial as reference (both commanded and actual are same for GT)
    traj_recorder.set_initial_pose(
        current_pos.copy(), identity_quat.copy(),
        current_pos.copy(), identity_quat.copy()
    )
    traj_recorder.record(
        current_pos.copy(), identity_quat.copy(),
        current_pos.copy(), identity_quat.copy(), 
        0.0
    )
    
    # Reconstruct trajectory from delta actions
    # Action format: [delta_pos (3), delta_rot (3 for rpy), gripper (1)]
    for step_idx, action in enumerate(actions):
        delta_pos = action[:3]
        gripper = action[6]
        
        # Accumulate position
        current_pos = current_pos + delta_pos
        
        # For GT, commanded = actual
        traj_recorder.record(
            current_pos.copy(), identity_quat.copy(),
            current_pos.copy(), identity_quat.copy(),
            gripper
        )
    
    f.close()
    print(f"  Extracted {len(traj_recorder.commanded_positions)} poses")
    
    return traj_recorder


def create_combined_video(
    all_frames: Dict[str, List[np.ndarray]],
    output_path: str,
    fps: int = 30,
    grid_cols: int = 3
):
    """Create a combined video with all robots in a grid layout."""
    robot_names = list(all_frames.keys())
    n_robots = len(robot_names)
    
    if n_robots == 0:
        print("No frames to save!")
        return
    
    grid_cols = min(grid_cols, n_robots)
    grid_rows = (n_robots + grid_cols - 1) // grid_cols
    
    sample_frame = all_frames[robot_names[0]][0]
    frame_h, frame_w = sample_frame.shape[:2]
    
    combined_w = frame_w * grid_cols
    combined_h = frame_h * grid_rows
    
    max_frames = max(len(frames) for frames in all_frames.values())
    
    print(f"\n=== Creating Combined Video ===")
    print(f"Grid: {grid_rows}x{grid_cols}, Frame size: {combined_w}x{combined_h}")
    print(f"Total frames: {max_frames}")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (combined_w, combined_h))
    
    for frame_idx in range(max_frames):
        combined_frame = np.zeros((combined_h, combined_w, 3), dtype=np.uint8)
        
        for robot_idx, robot_name in enumerate(robot_names):
            row = robot_idx // grid_cols
            col = robot_idx % grid_cols
            
            frames = all_frames[robot_name]
            if frame_idx < len(frames):
                frame = frames[frame_idx].copy()
            else:
                frame = frames[-1].copy()
            
            # Add robot label
            cv2.putText(frame, robot_name.upper(), (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, robot_name.upper(), (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
            
            y_start = row * frame_h
            y_end = y_start + frame_h
            x_start = col * frame_w
            x_end = x_start + frame_w
            combined_frame[y_start:y_end, x_start:x_end] = frame
        
        video_writer.write(combined_frame)
        
        if frame_idx % 100 == 0:
            print(f"  Writing frame {frame_idx}/{max_frames}")
    
    video_writer.release()
    print(f"  Saved combined video to: {output_path}")


def save_individual_videos(
    all_frames: Dict[str, List[np.ndarray]],
    output_dir: str,
    fps: int = 30
):
    """Save individual robot videos."""
    os.makedirs(output_dir, exist_ok=True)
    
    for robot_name, frames in all_frames.items():
        if len(frames) == 0:
            continue
        
        frame_h, frame_w = frames[0].shape[:2]
        output_path = os.path.join(output_dir, f"{robot_name}_replay.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
        
        for frame in frames:
            video_writer.write(frame)
        
        video_writer.release()
        print(f"  Saved {robot_name} video to: {output_path}")


def plot_3d_trajectories(
    trajectories: Dict[str, TrajectoryRecorder],
    output_path: str,
    use_actual: bool = True
):
    """
    Plot all EE trajectories in 3D space using relative positions.
    
    Args:
        trajectories: Dict mapping robot name to trajectory recorder
        output_path: Path to save the figure
        use_actual: If True, plot actual achieved poses; if False, plot commanded poses
    """
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = {
        'demo_gt': 'black',
        'abstract': 'blue',
        'panda': 'green',
        'spot': 'red',
        'google': 'orange',
        'gr1': 'purple'
    }
    
    linestyles = {
        'demo_gt': '-',
        'abstract': '--',
        'panda': '--',
        'spot': '--',
        'google': '--',
        'gr1': '--'
    }
    
    for robot_name, traj_recorder in trajectories.items():
        traj = traj_recorder.get_trajectory()
        
        if use_actual:
            positions = traj['actual_relative_positions']
        else:
            positions = traj['commanded_relative_positions']
        
        if len(positions) == 0:
            continue
        
        color = colors.get(robot_name, 'gray')
        ls = linestyles.get(robot_name, '--')
        lw = 3 if robot_name == 'demo_gt' else 1.5
        
        ax.plot(
            positions[:, 0], positions[:, 1], positions[:, 2],
            label=robot_name.upper(), color=color, linestyle=ls, linewidth=lw
        )
        
        # Mark start and end
        ax.scatter(*positions[0], color=color, marker='o', s=100, edgecolors='black')
        ax.scatter(*positions[-1], color=color, marker='s', s=100, edgecolors='black')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    pose_type = "Actual" if use_actual else "Commanded"
    ax.set_title(f'End-Effector Trajectories ({pose_type}, Relative to Initial Pose)')
    ax.legend(loc='upper left')
    
    # Equal aspect ratio
    all_positions = []
    for traj_recorder in trajectories.values():
        traj = traj_recorder.get_trajectory()
        pos = traj['actual_relative_positions'] if use_actual else traj['commanded_relative_positions']
        if len(pos) > 0:
            all_positions.append(pos)
    
    if all_positions:
        all_positions = np.vstack(all_positions)
        max_range = np.max(np.ptp(all_positions, axis=0)) / 2
        mid = np.mean(all_positions, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved 3D trajectory plot to: {output_path}")


def plot_trajectory_errors(
    trajectories: Dict[str, TrajectoryRecorder],
    gt_trajectory: TrajectoryRecorder,
    output_path: str
):
    """
    Plot position tracking error over time for each robot vs demo ground truth.
    Uses relative positions for fair comparison.
    """
    gt_traj = gt_trajectory.get_trajectory()
    gt_rel_pos = gt_traj['actual_relative_positions']  # For GT, actual == commanded
    gt_len = len(gt_rel_pos)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {
        'abstract': 'blue',
        'panda': 'green',
        'spot': 'red',
        'google': 'orange',
        'gr1': 'purple'
    }
    
    robot_names = [name for name in trajectories.keys() if name != 'demo_gt']
    
    # Plot 1: Actual vs GT position error over time
    ax1 = axes[0, 0]
    for robot_name in robot_names:
        if robot_name not in trajectories:
            continue
        traj = trajectories[robot_name].get_trajectory()
        rel_pos = traj['actual_relative_positions']
        
        min_len = min(len(rel_pos), gt_len)
        pos_error = np.linalg.norm(rel_pos[:min_len] - gt_rel_pos[:min_len], axis=1)
        
        color = colors.get(robot_name, 'gray')
        ax1.plot(pos_error * 1000, label=robot_name.upper(), color=color, linewidth=1.5)
    
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Position Error (mm)')
    ax1.set_title('Actual EE Position Error vs GT')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Per-axis RMS error
    ax2 = axes[0, 1]
    x_positions = np.arange(len(robot_names))
    width = 0.25
    
    for i, robot_name in enumerate(robot_names):
        if robot_name not in trajectories:
            continue
        traj = trajectories[robot_name].get_trajectory()
        rel_pos = traj['actual_relative_positions']
        
        min_len = min(len(rel_pos), gt_len)
        axis_errors = rel_pos[:min_len] - gt_rel_pos[:min_len]
        
        rms_x = np.sqrt(np.mean(axis_errors[:, 0]**2)) * 1000
        rms_y = np.sqrt(np.mean(axis_errors[:, 1]**2)) * 1000
        rms_z = np.sqrt(np.mean(axis_errors[:, 2]**2)) * 1000
        
        ax2.bar(i - width, rms_x, width, color='red', alpha=0.7, label='X' if i == 0 else '')
        ax2.bar(i, rms_y, width, color='green', alpha=0.7, label='Y' if i == 0 else '')
        ax2.bar(i + width, rms_z, width, color='blue', alpha=0.7, label='Z' if i == 0 else '')
    
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels([name.upper() for name in robot_names])
    ax2.set_ylabel('RMS Error (mm)')
    ax2.set_title('Per-Axis RMS Position Error')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: CDF of errors
    ax3 = axes[1, 0]
    for robot_name in robot_names:
        if robot_name not in trajectories:
            continue
        traj = trajectories[robot_name].get_trajectory()
        rel_pos = traj['actual_relative_positions']
        
        min_len = min(len(rel_pos), gt_len)
        pos_error = np.linalg.norm(rel_pos[:min_len] - gt_rel_pos[:min_len], axis=1) * 1000
        
        sorted_error = np.sort(pos_error)
        cdf = np.arange(1, len(sorted_error) + 1) / len(sorted_error)
        
        color = colors.get(robot_name, 'gray')
        ax3.plot(sorted_error, cdf, label=robot_name.upper(), color=color, linewidth=2)
    
    ax3.set_xlabel('Position Error (mm)')
    ax3.set_ylabel('Cumulative Probability')
    ax3.set_title('Position Error CDF')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Summary statistics table
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    table_data = []
    headers = ['Robot', 'Mean (mm)', 'Max (mm)', 'RMS (mm)', 'Final (mm)']
    
    for robot_name in robot_names:
        if robot_name not in trajectories:
            continue
        traj = trajectories[robot_name].get_trajectory()
        rel_pos = traj['actual_relative_positions']
        
        min_len = min(len(rel_pos), gt_len)
        pos_error = np.linalg.norm(rel_pos[:min_len] - gt_rel_pos[:min_len], axis=1) * 1000
        
        mean_err = np.mean(pos_error)
        max_err = np.max(pos_error)
        rms_err = np.sqrt(np.mean(pos_error**2))
        final_err = pos_error[-1] if len(pos_error) > 0 else 0
        
        table_data.append([
            robot_name.upper(),
            f'{mean_err:.2f}',
            f'{max_err:.2f}',
            f'{rms_err:.2f}',
            f'{final_err:.2f}'
        ])
    
    table = ax4.table(
        cellText=table_data,
        colLabels=headers,
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax4.set_title('Error Summary (Actual vs GT)', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved error analysis plot to: {output_path}")


def plot_trajectory_components(
    trajectories: Dict[str, TrajectoryRecorder],
    output_path: str,
    use_actual: bool = True
):
    """Plot X, Y, Z components of trajectories separately."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    colors = {
        'demo_gt': 'black',
        'abstract': 'blue',
        'panda': 'green',
        'spot': 'red',
        'google': 'orange',
        'gr1': 'purple'
    }
    
    linestyles = {
        'demo_gt': '-',
        'abstract': '--',
        'panda': '--',
        'spot': '--',
        'google': '--',
        'gr1': '--'
    }
    
    labels = ['X Position (m)', 'Y Position (m)', 'Z Position (m)']
    
    for ax_idx, (ax, label) in enumerate(zip(axes, labels)):
        for robot_name, traj_recorder in trajectories.items():
            traj = traj_recorder.get_trajectory()
            
            if use_actual:
                rel_pos = traj['actual_relative_positions']
            else:
                rel_pos = traj['commanded_relative_positions']
            
            if len(rel_pos) == 0:
                continue
            
            color = colors.get(robot_name, 'gray')
            ls = linestyles.get(robot_name, '--')
            lw = 2 if robot_name == 'demo_gt' else 1.2
            
            ax.plot(rel_pos[:, ax_idx], label=robot_name.upper(), 
                   color=color, linestyle=ls, linewidth=lw)
        
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        if ax_idx == 0:
            ax.legend(loc='upper right', ncol=3)
    
    axes[-1].set_xlabel('Step')
    pose_type = "Actual" if use_actual else "Commanded"
    axes[0].set_title(f'Trajectory Components ({pose_type}, Relative to Initial Pose)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved trajectory components plot to: {output_path}")


def plot_commanded_vs_actual(
    trajectories: Dict[str, TrajectoryRecorder],
    output_path: str
):
    """Plot commanded vs actual trajectory for each robot to show tracking quality."""
    robot_names = [name for name in trajectories.keys() if name != 'demo_gt']
    n_robots = len(robot_names)
    
    fig, axes = plt.subplots(n_robots, 3, figsize=(15, 4 * n_robots))
    if n_robots == 1:
        axes = axes.reshape(1, -1)
    
    axis_labels = ['X', 'Y', 'Z']
    
    for robot_idx, robot_name in enumerate(robot_names):
        traj = trajectories[robot_name].get_trajectory()
        cmd_pos = traj['commanded_relative_positions']
        act_pos = traj['actual_relative_positions']
        
        for ax_idx in range(3):
            ax = axes[robot_idx, ax_idx]
            
            ax.plot(cmd_pos[:, ax_idx] * 1000, 'b-', label='Commanded', linewidth=1.5)
            ax.plot(act_pos[:, ax_idx] * 1000, 'r--', label='Actual', linewidth=1.5)
            
            ax.set_ylabel(f'{axis_labels[ax_idx]} (mm)')
            ax.grid(True, alpha=0.3)
            
            if robot_idx == 0:
                ax.set_title(f'{axis_labels[ax_idx]} Position')
            if robot_idx == n_robots - 1:
                ax.set_xlabel('Step')
            if ax_idx == 0:
                ax.set_ylabel(f'{robot_name.upper()}\n{axis_labels[ax_idx]} (mm)')
            if robot_idx == 0 and ax_idx == 2:
                ax.legend(loc='upper right')
    
    plt.suptitle('Commanded vs Actual Trajectory (Relative Positions)', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved commanded vs actual plot to: {output_path}")


def main(
    dataset_path: str,
    demo_idx: int = 0,
    task: str = 'cup',
    gripper_tool: bool = True,
    gui: bool = False,
    cam_name: str = 'frontview',
    output_dir: str = 'output',
    robots: Optional[List[str]] = None
):
    """Main function to run multi-robot replay and analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    if robots is None:
        robots = ['abstract', 'panda', 'spot', 'google', 'gr1']
    
    print("=" * 60)
    print("Multi-Robot Demo Replay and Trajectory Analysis")
    print("=" * 60)
    print(f"Dataset: {dataset_path}")
    print(f"Demo index: {demo_idx}")
    print(f"Task: {task}")
    print(f"Robots: {robots}")
    print(f"Output dir: {output_dir}")
    print("=" * 60)
    
    # Extract ground truth trajectory from demo
    gt_trajectory = extract_demo_trajectory(dataset_path, demo_idx)
    
    # Run replay for each robot
    all_frames = {}
    all_trajectories = {'demo_gt': gt_trajectory}
    
    for robot_name in robots:
        try:
            frames, trajectory = replay_single_robot(
                dataset_path=dataset_path,
                demo_idx=demo_idx,
                task=task,
                robot_name=robot_name,
                gripper_tool=gripper_tool,
                gui=gui,
                cam_name=cam_name,
                width=400,
                height=300
            )
            all_frames[robot_name] = frames
            all_trajectories[robot_name] = trajectory
        except Exception as e:
            print(f"  ERROR: Failed to replay {robot_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save visualizations
    print("\n" + "=" * 60)
    print("Saving Outputs")
    print("=" * 60)
    
    # Combined video
    if len(all_frames) > 0:
        combined_video_path = os.path.join(output_dir, "combined_replay.mp4")
        create_combined_video(all_frames, combined_video_path, fps=30, grid_cols=3)
    
    # Individual videos
    save_individual_videos(all_frames, output_dir, fps=30)
    
    # 3D trajectory plots (actual poses)
    traj_3d_actual_path = os.path.join(output_dir, "trajectories_3d_actual.png")
    plot_3d_trajectories(all_trajectories, traj_3d_actual_path, use_actual=True)
    
    # 3D trajectory plots (commanded poses)
    traj_3d_cmd_path = os.path.join(output_dir, "trajectories_3d_commanded.png")
    plot_3d_trajectories(all_trajectories, traj_3d_cmd_path, use_actual=False)
    
    # Trajectory components plot (actual)
    traj_components_path = os.path.join(output_dir, "trajectory_components_actual.png")
    plot_trajectory_components(all_trajectories, traj_components_path, use_actual=True)
    
    # Error analysis plot
    error_plot_path = os.path.join(output_dir, "trajectory_errors.png")
    plot_trajectory_errors(all_trajectories, gt_trajectory, error_plot_path)
    
    # Commanded vs Actual comparison
    cmd_vs_actual_path = os.path.join(output_dir, "commanded_vs_actual.png")
    plot_commanded_vs_actual(all_trajectories, cmd_vs_actual_path)
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-robot demo replay with trajectory analysis")
    parser.add_argument("--dataset", type=str, default="demo/cup_shelving.hdf5")
    parser.add_argument("--demo_idx", type=int, default=7)
    parser.add_argument("--task", type=str, default="cup")
    parser.add_argument("--gripper_tool", type=int, default=1)
    parser.add_argument("--gui", type=int, default=0)
    parser.add_argument("--cam", type=str, default="frontview")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--robots", type=str, nargs='+',
                        default=['abstract', 'panda', 'spot', 'google', 'gr1'])
    args = parser.parse_args()

    main(
        dataset_path=args.dataset,
        demo_idx=args.demo_idx,
        task=args.task,
        gripper_tool=bool(args.gripper_tool),
        gui=bool(args.gui),
        cam_name=args.cam,
        output_dir=args.output_dir,
        robots=args.robots
    )