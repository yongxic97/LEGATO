#!/usr/bin/env python3
"""
Organize CSVs under csv_actions/closing_the_lid by suffix.

Rules:
 - filenames ending with '__abstract.csv' -> move to 'abstract/'
 - filenames ending with '__google.csv'   -> move to 'google/'
 - filenames ending with '__panda.csv'    -> move to 'panda/'
 - filenames with no '__<suffix>.csv' (i.e., plain CSVs) -> move to 'actions/'

This script ignores existing directories and only moves files in the top-level of
the provided directory. It supports --dry-run and --verbose flags.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Tuple


def target_folder_for_filename(fname: str) -> Tuple[str, str]:
    """Return (subfolder, reason) for a given filename."""
    name = fname
    if name.endswith("__abstract.csv"):
        return "abstract", "__abstract suffix"
    if name.endswith("__google.csv"):
        return "google", "__google suffix"
    if name.endswith("__panda.csv"):
        return "panda", "__panda suffix"
    # plain csv (no robot suffix)
    if name.endswith(".csv"):
        # treat files that already look like aggregated 'all_actions' with suffix as their own
        # but if they have no double-suffix, put into actions
        if "__" in name and any(name.endswith(s) for s in ["__abstract.csv", "__google.csv", "__panda.csv"]):
            # handled above
            pass
        return "actions", "no robot suffix"
    return "", "not a csv"


def organize(root: Path, dry_run: bool = False, verbose: bool = False) -> None:
    root = root.expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Directory does not exist: {root}")

    entries = list(root.iterdir())
    moved_count = 0
    skipped = 0

    # Ensure target folders exist (create if necessary)
    for sub in ["abstract", "google", "panda", "actions"]:
        d = root / sub
        if not d.exists():
            if dry_run:
                if verbose:
                    print(f"[DRY] Would create directory: {d}")
            else:
                if verbose:
                    print(f"Creating directory: {d}")
                d.mkdir(parents=True, exist_ok=True)

    for p in entries:
        # skip directories
        if p.is_dir():
            if verbose:
                print(f"Skipping directory: {p.name}")
            continue
        if not p.name.lower().endswith(".csv"):
            if verbose:
                print(f"Skipping non-csv file: {p.name}")
            skipped += 1
            continue

        subfolder, reason = target_folder_for_filename(p.name)
        if not subfolder:
            if verbose:
                print(f"Skipping (unknown): {p.name}")
            skipped += 1
            continue

        dest_dir = root / subfolder
        dest = dest_dir / p.name

        if dry_run:
            print(f"[DRY] Would move {p.name} -> {dest_dir}  ({reason})")
            moved_count += 1
            continue

        # If destination exists, replace it
        if dest.exists():
            if verbose:
                print(f"Overwriting existing file: {dest}")
            # remove destination first
            dest.unlink()

        if verbose:
            print(f"Moving {p.name} -> {dest_dir}  ({reason})")
        shutil.move(str(p), str(dest))
        moved_count += 1

    print(f"Done. Moved {moved_count} files. Skipped {skipped} non-csv/dirs.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="organize_closing_csvs",
        description="Organize CSV files in csv_actions/closing_the_lid by suffix into subfolders",
    )
    parser.add_argument("--root", "-r", default="./csv_actions/closing_the_lid", help="Root folder containing CSVs")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be moved without changing files")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()
    organize(Path(args.root), dry_run=args.dry_run, verbose=args.verbose)


if __name__ == "__main__":
    main()
