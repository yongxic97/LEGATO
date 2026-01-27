import os
import sys
import argparse
import numpy as np
import h5py

cwd = os.getcwd()
sys.path.append(cwd)

from simulator import *
from simulator.wrapper import SimEnvWrapper, SimRobotEnvWrapper
from simulator.wrapper import unwrap_delta_action, unwrap_delta_obs
from simulator.render import CV2Renderer


def replay_demo(dataset_path, demo_idx=3,
                task='cup', robot_name='abstract',
                gripper_tool=True, gui=True, cam_name='frontview'):
    
    # Load demo trajectory
    f = h5py.File(dataset_path, "r")
    demos = list(f["data"].keys())
    demo_name = demos[demo_idx]
    demo = f[f"data/{demo_name}"]
    
    actions = demo["actions"][()]
    print(f"=== Replaying Demo: {demo_name} ===")
    print(f"Trajectory length: {actions.shape[0]} steps")
    print(f"Action shape: {actions.shape}")
    
    # Build environment (same as sim_evaluate.py)
    env_class = ENVS[task]
    setup = SETUPS[robot_name]
    robot_type = setup['robot_type']
    env_config = setup['env_config']

    if gripper_tool:
        env_config = tool_env_config_wrapper(env_config, gripper_name="right_gripper")
        setup['hand'] = setup['hand'].replace("eef", "tool")

    env = env_class(env_config=env_config)
    
    # Setup renderers
    renderer = CV2Renderer(device_id=-1, 
                           sim=env.sim, gui=gui, width=400, height=300,
                           cam_name=cam_name)

    if gripper_tool:
        renderer_right = CV2Renderer(device_id=-1, sim=env.sim, width=128, height=128, 
                                    cam_name=env.robots["right_gripper"].naming_prefix+'stereo_r_right_hand', 
                                    rgb=False, gui=False)
        renderer_left = CV2Renderer(device_id=-1, sim=env.sim, width=128, height=128, 
                                    cam_name=env.robots["right_gripper"].naming_prefix+'stereo_l_right_hand', 
                                    rgb=False, gui=False)
    else:
        renderer_right = CV2Renderer(device_id=-1, sim=env.sim, width=128, height=128, 
                                    cam_name=env.robots[robot_type].naming_prefix+'stereo_r_right_hand', 
                                    rgb=False, gui=False)
        renderer_left = CV2Renderer(device_id=-1, sim=env.sim, width=128, height=128, 
                                    cam_name=env.robots[robot_type].naming_prefix+'stereo_l_right_hand', 
                                    rgb=False, gui=False)

    # Wrap environment
    if robot_name == 'abstract':
        env_wrapper = SimEnvWrapper
    else:
        env_wrapper = SimRobotEnvWrapper

    env = env_wrapper(env, setup, angle_mode='rpy', img_mode='gray',
                      unwrap_action_fn=unwrap_delta_action,
                      unwrap_obs_fn=unwrap_delta_obs)

    env.set_renderer(renderer)
    env.set_stereo_renderer(renderer_right=renderer_right, renderer_left=renderer_left)

    # Reset and replay
    obs = env.reset()
    print("Environment reset. Starting replay...")

    for step_idx in range(len(actions)):
        action = actions[step_idx]
        
        obs, reward, done, info = env.step(action)
        
        if step_idx % 50 == 0:
            print(f"Step {step_idx}/{len(actions)}, Action: {action[:3].round(4)} (pos), {action[6]:.2f} (gripper)")
        
        if done:
            print(f"Episode terminated at step {step_idx}")
            break

    print("Replay finished!")
    f.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="demo/cup_shelving.hdf5")
    parser.add_argument("--demo_idx", type=int, default=0, help="Which demo to replay")
    parser.add_argument("--task", type=str, default="cup")
    parser.add_argument("--robot", type=str, default="google") # abstract, panda, spot, google, gr1.
    parser.add_argument("--gripper_tool", type=int, default=1)
    parser.add_argument("--gui", type=int, default=1)
    parser.add_argument("--cam", type=str, default="frontview")
    args = parser.parse_args()

    replay_demo(
        dataset_path=args.dataset,
        demo_idx=args.demo_idx,
        task=args.task,
        robot_name=args.robot,
        gripper_tool=bool(args.gripper_tool),
        gui=bool(args.gui),
        cam_name=args.cam
    )