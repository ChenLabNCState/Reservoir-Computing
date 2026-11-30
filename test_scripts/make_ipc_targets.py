"""
Build the saved IPC target file used by RC.evaluate_ipc_from_saved.

Usage (from the repo root):
    python test_scripts/make_ipc_targets.py
    python test_scripts/make_ipc_targets.py --tau-max 20 --d-max 4 --data-size 5000

The file holds the input sequence u and the recipe for every target function (degree split + delays),
not the target values themselves, see RC.save_ipc_targets. Every reservoir evaluated against the same
file is driven by the same u, so their capacities are directly comparable.
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import time

from classes.RC import RC

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    parser = argparse.ArgumentParser(description="Precompute IPC target function recipes.")
    parser.add_argument("--data-size", type=int, default=5000, help="Length of the random input sequence u")
    parser.add_argument("--tau-max", type=int, default=100, help="Largest delay a target can depend on")
    parser.add_argument("--d-max", type=int, default=5, help="Largest total polynomial degree")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the input sequence u")
    parser.add_argument("--out", type=str, default=None,
                        help="Output .npz path (default: ipc_targets/ipc_targets_T{data_size}_tau{tau_max}_d{d_max}_seed{seed}.npz)")
    args = parser.parse_args()

    out = args.out or os.path.join(
        REPO_ROOT, "ipc_targets",
        f"ipc_targets_T{args.data_size}_tau{args.tau_max}_d{args.d_max}_seed{args.seed}.npz",
    )

    t0 = time.perf_counter()
    path = RC.save_ipc_targets(
        file_path=out,
        data_size=args.data_size,
        d_max=args.d_max,
        tau_max=args.tau_max,
        seed=args.seed,
    )
    size_mb = os.path.getsize(path) / 1e6
    print(f"Done in {time.perf_counter() - t0:.1f} s, file size {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
