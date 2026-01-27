"""Plot joint trajectories from CSV actions for closing_the_lid.

Example:
    python scripts/plot_csv_trajectory.py --robot panda --demo-index 1
    python scripts/plot_csv_trajectory.py --robot google --demo-index 1 --save /tmp/google_demo1.png --no-show
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot all joint trajectories for a demo CSV.")
    parser.add_argument(
        "--robot",
        choices=("panda", "google"),
        required=True,
        help="Robot type for the trajectory CSV.",
    )
    parser.add_argument(
        "--demo-index",
        type=int,
        default=1,
        help="Demo index to load (e.g., 1 for demo_1).",
    )
    parser.add_argument(
        "--use-all-actions",
        action="store_true",
        help="Load the *_all_actions_* CSV instead of a demo index.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save the plot image.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the plot window.",
    )
    return parser.parse_args()


def resolve_csv_path(root: Path, robot: str, demo_index: int, use_all_actions: bool) -> Path:
    if use_all_actions:
        filename = f"closing_the_lid__all_actions__{robot}.csv"
    else:
        filename = f"closing_the_lid__demo_{demo_index}__{robot}.csv"
    csv_path = root / filename
    if csv_path.exists():
        return csv_path

    available = sorted(p.name for p in root.glob(f"*__{robot}.csv"))
    available_preview = ", ".join(available[:10]) + ("..." if len(available) > 10 else "")
    raise FileNotFoundError(
        f"CSV not found: {csv_path}. Available files: {available_preview}"
    )


def load_csv_trajectory(csv_path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        steps: List[int] = []
        values: Dict[str, List[float]] = {}
        for row in reader:
            if "step" in row:
                steps.append(int(float(row["step"])))
            for key, value in row.items():
                if key in ("demo", "step"):
                    continue
                if key not in values:
                    values[key] = []
                values[key].append(float(value))

    if not steps:
        raise ValueError(f"No data rows found in {csv_path}.")

    return np.asarray(steps), {k: np.asarray(v) for k, v in values.items()}


def plot_trajectory(steps: np.ndarray, joint_series: Dict[str, np.ndarray], title: str, save: str | None, show: bool) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    for joint_name, series in joint_series.items():
        plt.plot(steps, series, label=joint_name, linewidth=1.2)

    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel("Joint value")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=7, ncol=2, frameon=False)
    plt.tight_layout()

    if save:
        plt.savefig(save, dpi=150)
    if show:
        plt.show()
    plt.close()


def main() -> None:
    args = parse_args()
    csv_root = (
        Path(__file__).resolve().parents[1]
        / "csv_actions"
        / "closing_the_lid"
        / args.robot
    )
    csv_path = resolve_csv_path(csv_root, args.robot, args.demo_index, args.use_all_actions)
    steps, joint_series = load_csv_trajectory(csv_path)

    title_suffix = "all_actions" if args.use_all_actions else f"demo_{args.demo_index}"
    title = f"closing_the_lid {args.robot} {title_suffix} joint trajectories"
    plot_trajectory(steps, joint_series, title, args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
