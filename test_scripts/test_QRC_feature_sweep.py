"""
Feature-set x dissipation sweep for the 5-qubit chain and star reservoirs (test_QRC_IPC_saved.create_multiqubit).

Sweeps
    topology       : chain, star (all-to-all)
    decay profile  : uniform (kappa_i = s) and exponential (kappa_i = s * exp(-i))
    decay scale s  : DECAY_SCALES
    feature set    : Z | Z + ZZ | XYZ | XYZ + ZZ   (ZZ = <Z_i Z_j> on coupled pairs; bias always included)

For every (topology, profile, s), the reservoir is simulated ONCE with every observable measured, and each
feature set reads its own rows from that. The dynamics don't depend on what is measured, so this gives the
same result as four separate runs at a quarter of the cost.

Each point runs
    * Mackey-Glass one-step prediction (train on the first 3/4, test on the rest) -> NRMSE
    * IPC against the saved target file (3K/T floor only, no shuffle floor)

Outputs (test_plots/qrc_feature_sweep/):
    <topology>_<profile>/<features>/decay-<s>/{mackey_glass_prediction.png, ipc.png, ipc_per_target.png}
    summary_nrmse.png   NRMSE vs decay scale, one panel per (topology, profile), one line per feature set
    summary_ipc.png     same layout for total IPC
    results.json
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib

matplotlib.use("Agg")

import json
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from classes.QRC import QRCTimeSeries
from classes.RC import plot_ipc_by_degree
from utilities.generate import generate_mackey_glass
from test_QRC_IPC_saved import CHAIN, STAR, N_QUBITS, create_multiqubit

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TARGETS = os.path.join(REPO_ROOT, "ipc_targets", "ipc_targets_T5000_tau100_d5_seed0.npz")
OUT_DIR = os.path.join(REPO_ROOT, "test_plots", "qrc_feature_sweep")

# ---------------------------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------------------------
TOPOLOGIES = {"chain": CHAIN, "star": STAR}
PROFILES = ["uniform", "exponential"]
DECAY_SCALES = [0.1, 0.5, 1.0, 2.7, 5.0]
FEATURE_SETS = ["Z", "Z+ZZ", "XYZ", "XYZ+ZZ"]

INPUT_RANGE = (0.0, 1.0)   # drive amplitude range; inputs in [-1, 1] are mapped onto it (same as test_QRC_IPC_saved)
WASHOUT = 100
WINDOW_SIZE = 20
D_MAX = 5
TAU_MAX = 20
MG_LENGTH = 1000
MG_DELAY = 1
N_JOBS = 16

# Full feature matrix rows (row 0 = bias): X_0..X_{n-1}, Y_..., Z_..., then ZZ on each edge
_FEATURE_CACHE = {}


@dataclass(kw_only=True)
class SubsetQRC(QRCTimeSeries):
    """QRCTimeSeries that measures every observable once and returns only `rows` of the feature matrix.

    Instances built from the same physical reservoir share `cache_key`, so a given input sequence is
    simulated once no matter how many feature sets are evaluated on it.
    """
    rows: list
    cache_key: str

    def simulate_data(self, time_series, is_train: bool, plot_dynamics: bool = True) -> np.ndarray:
        time_series = np.asarray(time_series, dtype=float)
        key = (self.cache_key, len(time_series), hash(time_series.tobytes()))
        if key not in _FEATURE_CACHE:
            _FEATURE_CACHE[key] = self._simulate_windows(time_series)
        return _FEATURE_CACHE[key][self.rows]


def feature_rows(feature_set, n, n_edges):
    X = list(range(1, n + 1))
    Y = list(range(n + 1, 2 * n + 1))
    Z = list(range(2 * n + 1, 3 * n + 1))
    ZZ = list(range(3 * n + 1, 3 * n + 1 + n_edges))
    groups = {"Z": Z, "Z+ZZ": Z + ZZ, "XYZ": X + Y + Z, "XYZ+ZZ": X + Y + Z + ZZ}
    return [0] + groups[feature_set]


def decay_list(profile, scale):
    if profile == "uniform":
        return scale * np.ones(N_QUBITS)
    return scale * np.exp(-np.arange(N_QUBITS))


def build(coupling, profile, scale, feature_set, cache_key):
    lo, hi = INPUT_RANGE
    base = create_multiqubit(coupling_matrix=coupling, decay_list=decay_list(profile, scale), delay=MG_DELAY,
                             washout=WASHOUT, window_size=WINDOW_SIZE, correlators=True,
                             input_scaling=(hi - lo) / 2, input_offset=(hi + lo) / 2, n_jobs=N_JOBS)
    n_edges = len(base.measurement_ops) - 3 * N_QUBITS
    return SubsetQRC(
        H_base=base.H_base, N=base.N, collapse_ops=base.collapse_ops, H_interaction=base.H_interaction,
        measurement_ops=base.measurement_ops, initial_state=base.initial_state, washout=base.washout,
        window_size=base.window_size, delay=base.delay, pulse_duration=base.pulse_duration,
        pulse_time_steps=base.pulse_time_steps, n_jobs=base.n_jobs,
        rows=feature_rows(feature_set, N_QUBITS, n_edges), cache_key=cache_key,
    )


def mackey_glass_input():
    """Mackey-Glass rescaled to [-1, 1], the same range as the IPC input u."""
    data = generate_mackey_glass(MG_LENGTH, tau=17, dt=1)
    return -1 + 2 * (data - data.min()) / (data.max() - data.min())


def degree_capacity(D):
    """Value getter for the capacity of degree D (keys are ints in memory, strings after a JSON round trip)."""
    return lambda p: p["ipc_by_degree"].get(D, p["ipc_by_degree"].get(str(D), 0.0))


def plot_all_summaries(results):
    plot_summary(results, "nrmse", "Mackey-Glass NRMSE", os.path.join(OUT_DIR, "summary_nrmse.png"), log_y=True)
    plot_summary(results, "ipc_total", "total IPC", os.path.join(OUT_DIR, "summary_ipc.png"))
    plot_summary(results, degree_capacity(2), "degree-2 IPC", os.path.join(OUT_DIR, "summary_ipc_degree2.png"))


def plot_summary(results, key, ylabel, save_path, log_y=False):
    """key: a results field name, or a function p -> value."""
    get = key if callable(key) else (lambda p: p[key])
    fig, axes = plt.subplots(len(PROFILES), len(TOPOLOGIES), figsize=(11, 8), sharex=True, sharey=True)
    markers = dict(zip(FEATURE_SETS, ["o", "s", "^", "D"]))
    for r, profile in enumerate(PROFILES):
        for c, topo in enumerate(TOPOLOGIES):
            ax = axes[r, c]
            for fs in FEATURE_SETS:
                pts = [p for p in results if p["topology"] == topo and p["profile"] == profile and p["features"] == fs]
                ax.plot([p["decay_scale"] for p in pts], [get(p) for p in pts], marker=markers[fs], label=fs)
            ax.set_xscale("log")
            if log_y:
                ax.set_yscale("log")
            ax.set_title(f"{topo}, {profile} decay")
            ax.grid(alpha=0.3, which="both")
            if r == len(PROFILES) - 1:
                ax.set_xlabel(r"decay scale $s$  (uniform: $\kappa_i = s$,  exponential: $\kappa_i = s\,e^{-i}$)")
            if c == 0:
                ax.set_ylabel(ylabel)
    axes[0, -1].legend(title="features", loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    mg = mackey_glass_input()
    split = (3 * len(mg)) // 4
    results = []
    t_start = time.perf_counter()

    for topo, coupling in TOPOLOGIES.items():
        for profile in PROFILES:
            for scale in DECAY_SCALES:
                cache_key = f"{topo}_{profile}_{scale:g}"
                print(f"\n=== {topo}, {profile}, s = {scale:g}  "
                      f"kappa = {np.round(decay_list(profile, scale), 3).tolist()}  "
                      f"[{time.perf_counter() - t_start:.0f}s elapsed]")
                for fs in FEATURE_SETS:
                    reservoir = build(coupling, profile, scale, fs, cache_key)
                    save_dir = os.path.join(OUT_DIR, f"{topo}_{profile}", fs, f"decay-{scale:g}")
                    os.makedirs(save_dir, exist_ok=True)

                    reservoir.train(data=mg[:split])
                    _, nrmse = reservoir.test(test_data=mg[split:])
                    reservoir.plot(error=nrmse, save_dir=save_dir, save_fig=True,
                                   filename="mackey_glass_prediction.png")

                    total, caps = reservoir.evaluate_ipc_from_saved(TARGETS, d_max=D_MAX, tau_max=TAU_MAX,
                                                                    threshold=0.0)
                    plot_ipc_by_degree(caps, total_capacity=total, save_path=os.path.join(save_dir, "ipc.png"))
                    plt.close("all")

                    per_degree = {int(D): float(np.sum(v[0])) for D, v in caps.items()}
                    results.append(dict(topology=topo, profile=profile, decay_scale=scale, features=fs,
                                        n_features=len(reservoir.rows), nrmse=float(nrmse),
                                        ipc_total=float(total), ipc_by_degree=per_degree))
                    print(f"  {fs:7s} ({len(reservoir.rows):2d} feats)  NRMSE {nrmse:.3f}  IPC {total:.2f}  | "
                          + ", ".join(f"D{D} {v:.2f}" for D, v in per_degree.items()))

                # Drop this reservoir's cached features before moving on
                for k in [k for k in _FEATURE_CACHE if k[0] == cache_key]:
                    del _FEATURE_CACHE[k]

                with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
                    json.dump(dict(settings=dict(DECAY_SCALES=DECAY_SCALES, FEATURE_SETS=FEATURE_SETS,
                                                 INPUT_RANGE=list(INPUT_RANGE), WASHOUT=WASHOUT,
                                                 WINDOW_SIZE=WINDOW_SIZE, D_MAX=D_MAX, TAU_MAX=TAU_MAX,
                                                 MG_LENGTH=MG_LENGTH, MG_DELAY=MG_DELAY, h=0.5,
                                                 pulse_duration=0.1, pulse_time_steps=2),
                                   results=results), f, indent=2)

    plot_all_summaries(results)
    print(f"\nDone in {time.perf_counter() - t_start:.0f}s. Plots in {OUT_DIR}")


if __name__ == "__main__":
    if "--replot" in sys.argv:   # rebuild the summary plots from results.json without re-simulating
        with open(os.path.join(OUT_DIR, "results.json")) as f:
            plot_all_summaries(json.load(f)["results"])
        print(f"Summary plots rebuilt in {OUT_DIR}")
    else:
        main()
