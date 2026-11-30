"""
IPC of 5-qubit chain vs star reservoirs, scored against the precomputed target file
(build it once with: python test_scripts/make_ipc_targets.py).

Defaults reproduce the settings behind test_plots/star_vs_chain/decay-2.7:
    decay_list = 2.7 * exp(-i), d_max = 5, tau_max = 20, data_size = 5000, washout = 100, 3K/T noise floor.

Run it from the editor after changing SETTINGS below, or from the repo root with flags:
    python test_scripts/test_QRC_IPC_saved.py
    python test_scripts/test_QRC_IPC_saved.py --compare-old          # also run evaluate_IPC and print both
    python test_scripts/test_QRC_IPC_saved.py --decay uniform        # every qubit decays at --decay-scale
    python test_scripts/test_QRC_IPC_saved.py --shuffle                 # per-target exact shuffle floor
    python test_scripts/test_QRC_IPC_saved.py --shuffle --n-shuffles 200 --save-floors
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")

import argparse
import time

import numpy as np
import qutip as qt

from classes.QRC import QRCTimeSeries
from classes.RC import plot_ipc_by_degree

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_TARGETS = os.path.join(REPO_ROOT, "ipc_targets", "ipc_targets_T5000_tau100_d5_seed0.npz")

# ---------------------------------------------------------------------------------------------
# SETTINGS: edit these and press Run. Command-line flags (see --help) override them.
# ---------------------------------------------------------------------------------------------
SETTINGS = dict(
    targets=DEFAULT_TARGETS,   # file from make_ipc_targets.py
    d_max=5,                   # largest total degree to score (<= the file's d_max)
    tau_max=20,                # largest delay to score (<= the file's tau_max, <= washout + window_size - 1)
    washout=100,
    decay="exponential",       # "exponential": kappa_i = decay_scale * exp(-i)   "uniform": kappa_i = decay_scale
    decay_scale=2.7,
    threshold=0.0,             # without shuffle, the floor is max(threshold, 3K/T)
    shuffle=False,             # True: each target's own average shuffled capacity is its noise floor
    shuffle_mode="threshold",  # "threshold": keep c if c >= floor   "subtract": keep c - floor if it is > threshold
    n_shuffles=None,           # None = exact average over all shuffles, or an int for that many random shuffles
    save_floors=False,         # save the per-target shuffle floors next to the plots
    compare_old=False,         # also run the original evaluate_IPC (fresh random input) for comparison
    out_dir=None,              # None = test_plots/star_vs_chain_saved/decay-{scale}[_uniformkappa]
    n_jobs=16,                 # worker processes for the reservoir simulation: -1 = all CPU cores, 1 = serial
    correlators = False,       # True: include <Z_i Z_j> on coupled pairs in the features, False: only <Z_i>
    input_range=(0.0, 1.0),    # drive amplitude range [lo, hi]; the saved u in [-1, 1] is mapped onto it
)

N_QUBITS = 5
CHAIN = [[0, 1, 0, 0, 0],
         [1, 0, 1, 0, 0],
         [0, 1, 0, 1, 0],
         [0, 0, 1, 0, 1],
         [0, 0, 0, 1, 0]]
# All-to-all, as in test_QRC_IPC.py
STAR = [[0, 1, 1, 1, 1],
        [1, 0, 1, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 1, 0, 1],
        [1, 1, 1, 1, 0]]


def create_multiqubit(coupling_matrix,
                      decay_list,
                      delay=1,
                      washout=0,
                      window_size=20,
                      h=0.5,
                      pulse_duration=.1,
                      pulse_time_steps=2,
                      correlators=False,
                      input_scaling=1,
                      input_offset=0.0,
                      n_jobs=1):
    """Same reservoir as create_multiqubit in test_QRC_IPC.py."""

    def op_at(op, i, n):
        """Embed a single-qubit op at site i of an n-qubit register."""
        ops = [qt.qeye(2)] * n
        ops[i] = op
        return qt.tensor(ops)

    J = np.asarray(coupling_matrix, dtype=float)
    kappa_list = np.asarray(decay_list, dtype=float)

    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError(f"coupling_matrix must be square, got shape {J.shape}")
    if not np.allclose(J, J.T):
        raise ValueError("coupling_matrix must be symmetric (J[i][j] == J[j][i])")
    if len(kappa_list) != J.shape[0]:
        raise ValueError("decay_list needs one entry per qubit")
    n = J.shape[0]

    X = [op_at(qt.sigmax(), i, n) for i in range(n)]
    Y = [op_at(qt.sigmay(), i, n) for i in range(n)]
    Z = [op_at(qt.sigmaz(), i, n) for i in range(n)]
    a = [op_at(qt.destroy(2), i, n) for i in range(n)]

    # Exchange coupling on the upper triangle: no self-coupling, each edge counted once
    edges = list(zip(*np.nonzero(np.triu(J, 1))))
    H_base = qt.qzero([2] * n)
    for i, j in edges:
        H_base += J[i, j] * (X[i] * X[j])
    H_base += h * sum(Z)

    # Input only drives the first qubit: drive = input_scaling * u + input_offset.
    # The offset is a constant drive, so it goes in H_base; IPC targets stay Legendre polynomials of u
    # (an affine map of the drive), so capacities keep their meaning.
    H_int = input_scaling * X[0]
    H_base += input_offset * X[0]

    c_ops = [np.sqrt(kappa_list[i]) * a[i] for i in range(n)]

    # Features: local <Z_i> plus optional <Z_i Z_j> on coupled pairs
    measurement_ops = X + Y + Z
    if correlators:
        measurement_ops += [Z[i] * Z[j] for i, j in edges]

    return QRCTimeSeries(
        H_base=H_base,
        N=2**n,
        collapse_ops=c_ops,
        H_interaction=H_int,
        measurement_ops=measurement_ops,
        initial_state=qt.tensor([qt.basis(2, 0)] * n),
        washout=washout,
        window_size=window_size,
        delay=delay,
        pulse_duration=pulse_duration,
        pulse_time_steps=pulse_time_steps,
        n_jobs=n_jobs,
    )


def summarize(name, total, capacity_dict):
    per_degree = ", ".join(f"D{D}: {float(np.sum(v[0])):.3f} ({v[3]}/{v[2]})" for D, v in capacity_dict.items())
    print(f"  {name:28s} total {total:8.3f} | {per_degree}")


def main():
    parser = argparse.ArgumentParser(description="Chain vs star IPC using the saved target file.")
    parser.add_argument("--targets", help="Target file from make_ipc_targets.py")
    parser.add_argument("--d-max", type=int)
    parser.add_argument("--tau-max", type=int)
    parser.add_argument("--washout", type=int)
    parser.add_argument("--decay", choices=["exponential", "uniform"],
                        help="Decay rate per qubit: exponential (kappa_i = scale * exp(-i)) or uniform (kappa_i = scale)")
    parser.add_argument("--decay-scale", type=float, help="Scale of the decay rates")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction,
                        help="Use each target's own average shuffled capacity as its noise floor instead of 3K/T")
    parser.add_argument("--shuffle-mode", choices=["threshold", "subtract"],
                        help="threshold: keep c if c >= its floor; subtract: keep c - floor if positive")
    parser.add_argument("--n-shuffles", type=int,
                        help="Random shuffles per target (default: exact average over all shuffles)")
    parser.add_argument("--save-floors", action=argparse.BooleanOptionalAction,
                        help="Save each reservoir's per-target shuffle floors to <out-dir>/<name>_shuffle_floors.npz")
    parser.add_argument("--compare-old", action=argparse.BooleanOptionalAction,
                        help="Also run evaluate_IPC (fresh random input, same settings) for comparison")
    parser.add_argument("--correlators", action=argparse.BooleanOptionalAction,
                        help="Include <Z_i Z_j> on coupled pairs in the features")
    parser.add_argument("--input-range", type=float, nargs=2, metavar=("LO", "HI"),
                        help="Drive amplitude range; the saved u in [-1, 1] is mapped onto [LO, HI]")
    parser.add_argument("--n-jobs", type=int, help="Worker processes for the simulation (-1 = all cores, 1 = serial)")
    parser.add_argument("--out-dir",
                        help="Plot directory (default: test_plots/star_vs_chain_saved/decay-{scale}[_uniformkappa])")
    # Anything not given on the command line comes from SETTINGS at the top of this file
    parser.set_defaults(**SETTINGS)
    args = parser.parse_args()
    print("Settings: " + ", ".join(f"{k}={v}" for k, v in vars(args).items() if k != "targets"))

    if not os.path.exists(args.targets):
        raise FileNotFoundError(f"{args.targets} not found, build it with: python test_scripts/make_ipc_targets.py")

    if args.decay == "uniform":
        decay_list = args.decay_scale * np.ones(N_QUBITS)
    else:
        decay_list = args.decay_scale * np.exp(-np.arange(N_QUBITS))

    tag = f"decay-{args.decay_scale:g}" + ("_uniformkappa" if args.decay == "uniform" else "")
    tag += "_Zcorr" if args.correlators else "_Zonly"
    lo, hi = args.input_range
    if (lo, hi) != (-1.0, 1.0):
        tag += f"_u{lo:g}to{hi:g}"
    print(f"drive amplitude u' in [{lo:g}, {hi:g}] (saved u in [-1, 1] mapped affinely)")
    out_dir = args.out_dir or os.path.join(REPO_ROOT, "test_plots", "star_vs_chain_saved", tag)
    os.makedirs(out_dir, exist_ok=True)
    suffix = ""
    if args.shuffle:
        suffix = "_shuffle-exact" if args.n_shuffles is None else f"_shuffle-{args.n_shuffles}"
        if args.shuffle_mode == "subtract":
            suffix += "-subtract"

    print(f"{args.decay} decay_list = {np.round(decay_list, 4).tolist()}, d_max = {args.d_max}, tau_max = {args.tau_max}")

    results = {}
    unbiased = {}
    for name, coupling in (("chain", CHAIN), ("star", STAR)):
        reservoir = create_multiqubit(coupling_matrix=coupling, decay_list=decay_list, washout=args.washout,
                                      correlators=args.correlators, input_scaling=(hi - lo) / 2,
                                      input_offset=(hi + lo) / 2, n_jobs=args.n_jobs)

        t0 = time.perf_counter()
        total, caps = reservoir.evaluate_ipc_from_saved(
            args.targets,
            d_max=args.d_max,
            tau_max=args.tau_max,
            threshold=args.threshold,
            shuffle_threshold=args.shuffle,
            n_shuffles=args.n_shuffles,
            shuffle_mode=args.shuffle_mode,
            floors_path=os.path.join(out_dir, f"{name}_shuffle_floors{suffix}.npz") if args.save_floors else None,
        )
        results[f"{name} (saved)"] = (total, caps, time.perf_counter() - t0)
        if args.shuffle:
            unbiased[name] = {D: v["unbiased_sum"] for D, v in reservoir.ipc_noise_floor.items()}
        plot_ipc_by_degree(caps, total_capacity=total,
                           save_path=os.path.join(out_dir, f"{name}_capacities{suffix}.png"))

        if args.compare_old:
            t0 = time.perf_counter()
            old_total, old_caps = reservoir.evaluate_IPC(
                data_size=5000, d_max=args.d_max, tau_max=args.tau_max, threshold=args.threshold,
            )
            results[f"{name} (evaluate_IPC)"] = (old_total, old_caps, time.perf_counter() - t0)
            plot_ipc_by_degree(old_caps, total_capacity=old_total,
                               save_path=os.path.join(out_dir, f"{name}_capacities_old.png"))

    print("\nCapacity per degree: sum (kept/total targets)")
    for name, (total, caps, seconds) in results.items():
        summarize(f"{name} [{seconds:.0f}s]", total, caps)
    if unbiased:
        print("\nsum(c - floor) over every target, negatives included (chance capacity removed on average):")
        for name, per_degree in unbiased.items():
            print(f"  {name:28s} total {sum(per_degree.values()):8.3f} | "
                  + ", ".join(f"D{D}: {v:.3f}" for D, v in per_degree.items()))
    print(f"\nPlots saved to {out_dir}")


if __name__ == "__main__":
    main()
