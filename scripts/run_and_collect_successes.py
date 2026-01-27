"""
Run a saved checkpoint repeatedly until a target number of successful episodes
are collected. For each successful episode, save the actions to a CSV file whose
filename ends with '_tp_<idx>.csv'.

Usage:
    python scripts/run_and_collect_successes.py --agent ./checkpoints/close_the_lid.pth --n_success 150

Notes:
 - This script uses the same utilities as `run_trained_agent.py` to restore the policy
   and environment from a checkpoint. It performs rollouts without rendering.
 - It writes one CSV per successful episode into --out_dir (default ./csv_actions_tp).
"""
import os
import argparse
import json
from copy import deepcopy

import numpy as np
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.algo.algo import algo_factory, RolloutPolicy


def run_episode(policy, env, horizon):
    """Run a single episode and return (success_flag, actions_numpy_array)"""
    policy.start_episode()
    obs = env.reset()
    # robosuite-specific deterministic reset hack
    try:
        state_dict = env.get_state()
        obs = env.reset_to(state_dict)
    except Exception:
        state_dict = None

    actions = []
    success = False
    for step in range(horizon):
        act = policy(ob=obs)
        next_obs, r, done, _ = env.step(act)
        actions.append(np.array(act, dtype=float))
        try:
            success = env.is_success()["task"]
        except Exception:
            success = False
        if done or success:
            break
        obs = deepcopy(next_obs)

    if len(actions) == 0:
        actions_arr = np.zeros((0,))
    else:
        actions_arr = np.vstack(actions)
    return bool(success), actions_arr


def main(agent_path, n_success=150, out_dir="./csv_actions_tp", max_trials=10000, horizon=None, seed=None):
    os.makedirs(out_dir, exist_ok=True)

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    # Try to load policy using the provided utility. If loading fails due to
    # strict state-dict mismatches (e.g., code/config drift), fall back to a
    # permissive load with strict=False so we can still evaluate the policy.
    try:
        policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=agent_path, device=device, verbose=True)
    except Exception as e:
        print("policy_from_checkpoint failed with:", e)
        print("Attempting permissive fallback load (load_state_dict strict=False)...")
        # load checkpoint dict
        ckpt_dict = FileUtils.maybe_dict_from_checkpoint(ckpt_path=agent_path, ckpt_dict=None)
        algo_name, _ = FileUtils.algo_name_from_checkpoint(ckpt_dict=ckpt_dict)
        config, _ = FileUtils.config_from_checkpoint(algo_name=algo_name, ckpt_dict=ckpt_dict, verbose=True)

        # initialize obs utils
        ObsUtils.initialize_obs_utils_with_config(config)

        shape_meta = ckpt_dict.get("shape_metadata", {})
        obs_shapes = shape_meta.get("all_shapes", {})
        ac_dim = shape_meta.get("ac_dim", None)

        # create model via algo factory
        model = algo_factory(algo_name, config, obs_key_shapes=obs_shapes, ac_dim=ac_dim, device=device)

        # attempt permissive load
        model_dict = ckpt_dict.get("model", {})
        nets_dict = model_dict.get("nets", model_dict)
        try:
            model.nets.load_state_dict(nets_dict, strict=False)
            print("Loaded model state_dict with strict=False (some keys may be missing/ignored)")
        except Exception as e2:
            print("Permissive load also failed:", e2)
            raise

        model.set_eval()
        policy = RolloutPolicy(model)

    # horizon default from checkpoint
    if horizon is None:
        try:
            config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
            horizon = config.experiment.rollout.horizon
        except Exception:
            horizon = 400

    # restore env from checkpoint metadata
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt_dict, env_name=None, render=False, render_offscreen=False, verbose=False)

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    success_count = 0
    trial = 0
    while success_count < n_success and trial < max_trials:
        trial += 1
        print(f"Starting trial {trial}...")
        success, actions = run_episode(policy, env, horizon)
        print(f"Trial {trial} success={success}, steps={actions.shape[0]}")
        if success:
            success_count += 1
            fname = os.path.splitext(os.path.basename(agent_path))[0]
            out_path = os.path.join(out_dir, f"{fname}__tp_{success_count:04d}.csv")
            # actions might be 1D (scalar) or 2D
            if actions.ndim == 1:
                actions = actions.reshape(-1, 1)
            D = actions.shape[1] if actions.size else 0
            header = ','.join([f"action_{i}" for i in range(D)])
            try:
                if actions.size:
                    np.savetxt(out_path, actions, delimiter=',', header=header, comments='')
                else:
                    # write empty file with header
                    with open(out_path, 'w') as fh:
                        fh.write(header + '\n')
                print(f"Wrote actions CSV for success #{success_count}: {out_path}")
            except Exception as e:
                print(f"Failed to write CSV for trial {trial}: {e}")

    print(f"Finished: collected {success_count} successes after {trial} trials")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent', required=True, help='Path to checkpoint .pth file')
    parser.add_argument('--n_success', type=int, default=150, help='Number of successful episodes to collect')
    parser.add_argument('--out_dir', type=str, default='./csv_actions_tp', help='Output directory for CSVs')
    parser.add_argument('--max_trials', type=int, default=10000, help='Max number of trial episodes to attempt')
    parser.add_argument('--horizon', type=int, default=None, help='Override rollout horizon')
    parser.add_argument('--seed', type=int, default=None, help='Optional seed')
    args = parser.parse_args()
    main(agent_path=args.agent, n_success=args.n_success, out_dir=args.out_dir, max_trials=args.max_trials, horizon=args.horizon, seed=args.seed)
