"""
Extract action data from a robomimic-style HDF5 dataset and write CSV files.

By default this script writes one CSV per demo under --out_dir with filename
`<dataset_basename>__<demo>.csv` and also writes a combined CSV `all_actions.csv`
containing columns: demo, step, action_0, action_1, ...

Usage:
    python scripts/hdf5_actions_to_csv.py --dataset ./datasets/closing_the_lid.hdf5

Options:
    --out_dir : output directory (default ./csv_actions)
    --per_demo : write per-demo CSVs (default True)
    --combined : write single combined CSV (default True)

The script avoids external dependencies (no pandas) and writes with numpy.savetxt.
"""
import os
import argparse
import h5py
import numpy as np
import copy

# Optional: convert abstract demo actions into robot-specific joint/command vectors
try:
    from simulator import ENVS, SETUPS, tool_env_config_wrapper
    from simulator.wrapper import SimEnvWrapper, SimRobotEnvWrapper, unwrap_delta_action, unwrap_delta_obs
except Exception:
    ENVS = None
    SETUPS = None
    tool_env_config_wrapper = None
    SimEnvWrapper = None
    SimRobotEnvWrapper = None
    unwrap_delta_action = None
    unwrap_delta_obs = None


def _flatten_action_dict(action_dict):
    """
    Recursively flatten a nested action dict into a (header, values) pair.
    Non-numeric leaves are ignored. The header entries are stable when
    traversal order and dict key sorting are used.
    """
    rows = []

    def rec(prefix, v):
        if isinstance(v, dict):
            for k in sorted(v.keys()):
                rec(f"{prefix}.{k}" if prefix else k, v[k])
        elif isinstance(v, (list, tuple)):
            for i, item in enumerate(v):
                rec(f"{prefix}[{i}]", item)
        else:
            try:
                arr = np.array(v)
                if arr.size == 1:
                    rows.append((prefix, [float(arr.item())]))
                else:
                    rows.append((prefix, arr.flatten().astype(float).tolist()))
            except Exception:
                # skip non-numeric leaves
                pass

    rec('', action_dict)

    header = []
    values = []
    for key, vals in rows:
        keyname = key if key else 'value'
        # ensure deterministic header names for array entries
        for i in range(len(vals)):
            header.append(f"{keyname}_{i}")
            values.append(vals[i])
    return header, values


def actions_to_csv(dataset_path, out_dir="./csv_actions", per_demo=True, combined=True, max_demos=None, robots=None, task=None, gripper_tool=True):
    os.makedirs(out_dir, exist_ok=True)

    with h5py.File(dataset_path, 'r') as f:
        if 'data' not in f:
            raise RuntimeError("HDF5 dataset does not contain 'data' group")
        demos = sorted(list(f['data'].keys()))
        if max_demos is not None:
            demos = demos[:max_demos]

        combined_rows = []
        # Prepare per-robot combined storage
        robot_combined = {r: [] for r in (robots or [])}

        for demo in demos:
            grp = f[f'data/{demo}']
            if 'actions' not in grp:
                print(f"Skipping {demo}: no 'actions' dataset")
                continue
            actions = np.array(grp['actions'][()])
            # Ensure actions are 2D: (T, D)
            if actions.ndim == 1:
                actions = actions.reshape(-1, 1)

            T, D = actions.shape
            # per-demo CSV
            if per_demo:
                demo_base = os.path.splitext(os.path.basename(dataset_path))[0]
                out_path = os.path.join(out_dir, f"{demo_base}__{demo}.csv")
                header = ','.join([f"action_{i}" for i in range(D)])
                try:
                    np.savetxt(out_path, actions, delimiter=',', header=header, comments='')
                    print(f"Wrote per-demo CSV: {out_path} (T={T}, D={D})")
                except Exception as e:
                    print(f"Failed to write {out_path}: {e}")

            # If robots specified, compute embodiment-specific commands
            if robots is not None and len(robots) > 0 and ENVS is not None and SETUPS is not None:
                for robot_name in robots:
                    try:
                        # Build env and wrapper for this robot once per demo
                        setup = copy.deepcopy(SETUPS[robot_name])
                        env_class = ENVS[task] if task in ENVS else None
                        if env_class is None:
                            print(f"Unknown task '{task}' for robot '{robot_name}'; skipping")
                            continue

                        env_config = setup['env_config']
                        # If requested, create a temporary env_config subclass that disables cameras
                        if getattr(actions_to_csv, '_NO_RENDER_ENV', False):
                            try:
                                env_config = type(getattr(env_config, '__name__', 'TmpConfig') + "_NoCam", (env_config,), {"DISABLE_CAMERAS": True})
                            except Exception:
                                # fallback: set attribute on the class (best-effort)
                                try:
                                    setattr(env_config, 'DISABLE_CAMERAS', True)
                                except Exception:
                                    pass
                        if gripper_tool and tool_env_config_wrapper is not None:
                            env_config = tool_env_config_wrapper(env_config, gripper_name='right_gripper')
                            setup['hand'] = setup['hand'].replace('eef', 'tool')

                        env = env_class(env_config=env_config)

                        if robot_name == 'abstract':
                            wrapper = SimEnvWrapper(env, setup, angle_mode='rpy', img_mode='gray', unwrap_action_fn=unwrap_delta_action, unwrap_obs_fn=unwrap_delta_obs)
                        else:
                            wrapper = SimRobotEnvWrapper(env, setup, angle_mode='rpy', img_mode='gray', unwrap_action_fn=unwrap_delta_action, unwrap_obs_fn=unwrap_delta_obs)

                        # initialize wrapper so buffers are populated
                        wrapper.reset()

                        # prepare per-demo per-robot CSV path and header from first action
                        robot_demo_base = os.path.splitext(os.path.basename(dataset_path))[0]
                        robot_out_path = os.path.join(out_dir, f"{robot_demo_base}__{demo}__{robot_name}.csv")
                        robot_rows = []

                        header_keys = None
                        for t in range(T):
                            a = actions[t]
                            try:
                                wrapper._update_action(a)
                                action_struct = wrapper._get_action()
                                header, vals = _flatten_action_dict(action_struct)
                                if header_keys is None:
                                    header_keys = header
                                # pad/truncate if header length mismatch
                                if len(vals) < len(header_keys):
                                    vals = vals + [float('nan')] * (len(header_keys) - len(vals))
                                elif len(vals) > len(header_keys):
                                    vals = vals[:len(header_keys)]
                                robot_rows.append([demo, t] + vals)
                            except Exception as e:
                                print(f"  Warning: failed to convert action at demo={demo} t={t} for robot={robot_name}: {e}")
                                import traceback
                                traceback.print_exc()
                                robot_rows.append([demo, t] + [float('nan')] * (len(header_keys) if header_keys else 1))

                        # write per-demo per-robot CSV
                        if len(robot_rows) > 0:
                            try:
                                with open(robot_out_path, 'w') as fh:
                                    col_header = 'demo,step,' + ','.join(header_keys if header_keys else ['val'])
                                    fh.write(col_header + '\n')
                                    for r in robot_rows:
                                        demo_str = r[0]
                                        step_int = int(r[1])
                                        vals_str = ','.join([f"{float(x):.6g}" if (x == x and x is not None) else 'nan' for x in r[2:]])
                                        fh.write(f"{demo_str},{step_int},{vals_str}\n")
                                print(f"Wrote per-demo-per-robot CSV: {robot_out_path} rows={len(robot_rows)}")
                            except Exception as e:
                                print(f"Failed to write robot CSV {robot_out_path}: {e}")

                        # append to robot combined
                        robot_combined[robot_name].extend(robot_rows)
                        # close/destroy env if it has close
                        try:
                            env.close()
                        except Exception:
                            pass
                    except Exception as e:
                        print(f"Failed to prepare robot '{robot_name}' for demo '{demo}': {e}")
                        import traceback
                        traceback.print_exc()

            # append to combined rows
            if combined:
                for t in range(T):
                    row = [demo, t] + actions[t].astype(float).tolist()
                    combined_rows.append(row)

        # write combined CSV for original actions
        if combined and len(combined_rows) > 0:
            demo_base = os.path.splitext(os.path.basename(dataset_path))[0]
            out_comb = os.path.join(out_dir, f"{demo_base}__all_actions.csv")
            D = len(combined_rows[0]) - 2
            header = 'demo,step,' + ','.join([f"action_{i}" for i in range(D)])
            try:
                arr = np.array(combined_rows, dtype=object)
                with open(out_comb, 'w') as fh:
                    fh.write(header + '\n')
                    for r in arr:
                        demo = r[0]
                        step = int(r[1])
                        vals = ','.join([f"{float(x):.6g}" for x in r[2:]])
                        fh.write(f"{demo},{step},{vals}\n")
                print(f"Wrote combined CSV: {out_comb} (rows={len(arr)})")
            except Exception as e:
                print(f"Failed to write combined CSV: {e}")

        # write combined CSVs for each robot
        if robots is not None and len(robots) > 0:
            for robot_name, rows in robot_combined.items():
                if not rows:
                    continue
                out_comb_robot = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(dataset_path))[0]}__all_actions__{robot_name}.csv")
                # header already included when writing per-demo; construct header from first row length
                D = len(rows[0]) - 2
                # We don't have header column names here; keep generic names
                header = 'demo,step,' + ','.join([f"action_{i}" for i in range(D)])
                try:
                    with open(out_comb_robot, 'w') as fh:
                        fh.write(header + '\n')
                        for r in rows:
                            demo = r[0]
                            step = int(r[1])
                            vals = ','.join([f"{float(x):.6g}" if (x == x and x is not None) else 'nan' for x in r[2:]])
                            fh.write(f"{demo},{step},{vals}\n")
                    print(f"Wrote combined robot CSV: {out_comb_robot} (rows={len(rows)})")
                except Exception as e:
                    print(f"Failed to write combined robot CSV {out_comb_robot}: {e}")


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help='Path to dataset hdf5')
    parser.add_argument('--out_dir', default='./csv_actions')
    parser.add_argument('--no_per_demo', action='store_true', help="Disable per-demo CSV output")
    parser.add_argument('--no_combined', action='store_true', help="Disable combined CSV output")
    parser.add_argument('--max_demos', type=int, default=None, help='Limit number of demos to convert')
    parser.add_argument('--robots', type=str, nargs='+', default=None, help='List of robot names to convert actions for (e.g. abstract panda spot)')
    parser.add_argument('--task', type=str, default='cup', help='Task name used to build environment (default: cup)')
    parser.add_argument('--gripper_tool', type=int, default=1, help='Whether to use gripper_tool env wrapper (1/0)')
    parser.add_argument('--no_render_env', action='store_true', help='Attempt to create envs without camera/render elements (headless)')
    args = parser.parse_args()

    per_demo = not args.no_per_demo
    combined = not args.no_combined

    # Pass the no_render flag to the function via attribute (simple way to avoid changing many call sites)
    actions_to_csv._NO_RENDER_ENV = args.no_render_env

    actions_to_csv(
        args.dataset,
        out_dir=args.out_dir,
        per_demo=per_demo,
        combined=combined,
        max_demos=args.max_demos,
        robots=args.robots,
        task=args.task,
        gripper_tool=bool(args.gripper_tool),
    )


if __name__ == '__main__':
    cli()
