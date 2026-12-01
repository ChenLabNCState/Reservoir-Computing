"""
Single-qubit QRC with post-selection, swept across the exceptional point (EP).

Physical model (transmon e-f manifold, as in Naghiloo et al., Nat. Phys. 15, 1232 (2019)):
    Three-level transmon {|g>, |e>, |f>}. The qubit is the e-f manifold, Rabi driven at Omega on the e<->f
    transition. |e> decays to |g> at rate gamma, which leaves the qubit; |g> is the absorbing sink.
    Post-selecting on "never decayed to |g>" (project onto e/f and renormalize) gives no-jump qubit dynamics under
        H_eff = (Omega/2) sigma_x + (Delta(u)/2) sigma_z - i (gamma/2) |e><e|
    with the EP at gamma = 2 Omega (for Delta = 0). Qubit Paulis: sigma_z = |f><f| - |e><e| (+1 = |f>).
    The qubit starts in |f>, the level without loss.

    Optional GAMMA_FE: the |f> -> |e> decay of a real transmon. That jump stays INSIDE the qubit, so
    post-selection cannot remove it; it adds a Lindblad term on top of H_eff and blurs the EP. With
    GAMMA_FE = 0 the model is the ideal passive-PT qubit (and gives the same results as the old g/e version,
    which was this model with the levels relabelled).

Input encoding (ENCODING setting), input u in [-1, 1] held for one pulse:
    "amplitude": Rabi drive Omega(u) = Omega * (1 + INPUT_SCALE * u). Stays PT-symmetric for every u, but the
                 EP moves with the input (gamma_EP(u) = 2 Omega(u)). Starting in |f>, H_eff only rotates about x
                 and weights z, so <sigma_x> stays 0: the post-selected state lives on the y-z great circle and
                 the features are cos/sin of a single angle (only for GAMMA_FE = 0).
    "detuning":  Delta = INPUT_SCALE * Omega * u on sigma_z. Lifts the state off that circle (two degrees of
                 freedom), but the EP is exact only at u = 0.

Post-selection:
    After every pulse the state is projected onto e/f and renormalized. |g> is absorbing (nothing re-excites
    it), so the conditional evolution of the e/f block is linear, even with GAMMA_FE > 0. Renormalizing every
    pulse therefore gives the same state as renormalizing once at the end of the window, but avoids underflow:
    the success probability can fall to ~e^{-gamma T/2} over a window of length T.

For each gamma: one-step-ahead Mackey-Glass prediction (NRMSE) and IPC (d_max = 4, tau_max = 20) against the
saved target file, 3K/T noise floor. Results go to test_plots/single_qubit_qrc/.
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
import qutip as qt

from classes.QRC import QRCTimeSeries
from classes.RC import plot_ipc_by_degree
from utilities.generate import generate_mackey_glass

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TARGETS = os.path.join(REPO_ROOT, "ipc_targets", "ipc_targets_T5000_tau100_d5_seed0.npz")

# ---------------------------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------------------------
POSTSELECT = True                             # True: renormalize onto e/f after every pulse. False: raw (unconditional)
                                                # mesolve state, features from the unnormalized e/f block
OMEGA = 1.0                                     # Rabi frequency (sets the time unit)
GAMMA_EP = 2 * OMEGA
GAMMA_FE = 0.0                                  # |f> -> |e> decay inside the qubit (0 = ideal non-Hermitian qubit)
GAMMA_RATIOS = [0.5, 0.75, 1.0, 1.25, 1.5]      # gamma / gamma_EP: two below, EP, two above
ENCODING = "amplitude"                          # "amplitude" (input modulates the Rabi drive) or "detuning"
INPUT_SCALE = 0.5                               # amplitude: Omega(u) = Omega (1 + INPUT_SCALE u); detuning: Delta = INPUT_SCALE Omega u
PULSE_DURATION = 0.4 / OMEGA                   # time each input is applied for (window lasts WINDOW_SIZE * this)
PULSE_TIME_STEPS = 2                            # mesolve output points per pulse (only the last is used)
WINDOW_SIZE = 20
WASHOUT = 20                                    # dropped feature columns (needs washout + window_size - 1 >= tau_max)
D_MAX = 4
TAU_MAX = 20
MG_LENGTH = 1000
MG_DELAY = 1                                    # predict u[t + 1]
MG_RANGE = (-1.0, 1.0)                          # Mackey-Glass rescaled to [lo, hi]; centred on 0 so the mean drive is
                                                # Omega and gamma_EP = 2 Omega holds, matching the IPC input u in [-1, 1]
N_JOBS = 8                                      # worker processes (-1 = all cores; 32 workers crashed the pool on Windows)
SURVIVAL_WINDOWS = 100                          # windows used to estimate the post-selection success probability

OUT_DIR = os.path.join(REPO_ROOT, "test_plots",
                       ("single_qubit_qrc" if POSTSELECT else "single_qubit_qrc_raw")
                       + ("" if PULSE_DURATION * OMEGA == 1.0 else f"_tau{PULSE_DURATION * OMEGA:g}")
                       + ("" if GAMMA_FE == 0 else f"_gammaFE{GAMMA_FE:g}"))


# ---------------------------------------------------------------------------------------------
# Reservoir
# ---------------------------------------------------------------------------------------------
@dataclass(kw_only=True)
class PostSelectedQRC(QRCTimeSeries):
    """QRCTimeSeries that (if postselect) projects onto the qubit subspace and renormalizes after every pulse."""

    postselect_projector: qt.Qobj
    postselect: bool = True

    def _postselect(self, rho: qt.Qobj) -> tuple[qt.Qobj, float]:
        P = self.postselect_projector
        p_keep = float(np.real((P * rho).tr()))
        return P * rho * P / p_keep, p_keep

    def _simulate_window(self, window_data):
        state = qt.ket2dm(self.initial_state)
        tlist = np.linspace(0, self.pulse_duration, self.pulse_time_steps)
        for u in window_data:
            result = qt.mesolve(self.H_base + self.H_interaction * u, state, tlist, self.collapse_ops)
            state = self._postselect(result.states[-1])[0] if self.postselect else result.states[-1]
        # Bias + <sigma_x>, <sigma_y>, <sigma_z> of the qubit (post-selected, or raw/unnormalized)
        return np.array([1.0] + [np.real(qt.expect(op, state)) for op in self.measurement_ops])

    def window_success_probability(self, window_data) -> float:
        """Probability that a whole window survives post-selection (product of per-pulse keep probabilities)."""
        state = qt.ket2dm(self.initial_state)
        tlist = np.linspace(0, self.pulse_duration, self.pulse_time_steps)
        log_p = 0.0
        for u in window_data:
            result = qt.mesolve(self.H_base + self.H_interaction * u, state, tlist, self.collapse_ops)
            state, p_keep = self._postselect(result.states[-1])
            log_p += np.log(p_keep)
        return float(np.exp(log_p))


def create_postselected_qubit(gamma, delay=0):
    g, e, f = (qt.basis(3, i) for i in range(3))
    # Pauli operators of the e-f qubit, |e> playing the role of the qubit's "0" and |f> of its "1"
    sx = e * f.dag() + f * e.dag()
    sy = -1j * e * f.dag() + 1j * f * e.dag()
    sz = f * f.dag() - e * e.dag()          # +1 = |f>

    if ENCODING == "amplitude":
        H_int = 0.5 * INPUT_SCALE * OMEGA * sx      # Omega(u) = Omega (1 + INPUT_SCALE u)
    elif ENCODING == "detuning":
        H_int = 0.5 * INPUT_SCALE * OMEGA * sz      # Delta = INPUT_SCALE Omega u
    else:
        raise ValueError(f"ENCODING must be 'amplitude' or 'detuning', got {ENCODING!r}")

    return PostSelectedQRC(
        N=3,
        H_base=0.5 * OMEGA * sx,
        H_interaction=H_int,
        collapse_ops=[np.sqrt(gamma) * g * e.dag()]       # |e> -> |g>: leaves the qubit (removed by post-selection)
                     + ([np.sqrt(GAMMA_FE) * e * f.dag()] if GAMMA_FE > 0 else []),  # |f> -> |e>: stays in the qubit
        measurement_ops=[sx, sy, sz],
        initial_state=f,                                 # the qubit level without loss
        postselect_projector=e * e.dag() + f * f.dag(),
        postselect=POSTSELECT,
        washout=WASHOUT,
        window_size=WINDOW_SIZE,
        delay=delay,
        pulse_duration=PULSE_DURATION,
        pulse_time_steps=PULSE_TIME_STEPS,
        n_jobs=N_JOBS,
    )


# ---------------------------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------------------------
def mackey_glass_input():
    """Mackey-Glass rescaled to MG_RANGE. Note the IPC still drives with u in [-1, 1]."""
    data = generate_mackey_glass(MG_LENGTH, tau=17, dt=1)
    lo, hi = MG_RANGE
    return lo + (hi - lo) * (data - data.min()) / (data.max() - data.min())


def run_mackey_glass(reservoir, data, save_dir):
    split = (3 * len(data)) // 4
    reservoir.train(data=data[:split])
    _, error = reservoir.test(test_data=data[split:])
    reservoir.plot(error=error, save_dir=save_dir, save_fig=True, filename="mackey_glass_prediction.png")
    return float(error)


def regime_label(ratio):
    if np.isclose(ratio, 1.0):
        return "EP"
    return "below EP" if ratio < 1 else "above EP"


def plot_summary(results, save_path):
    ratios = np.array([r["gamma_ratio"] for r in results])
    nrmse = np.array([r["nrmse"] for r in results])
    per_degree = np.array([[r["ipc_per_degree"][str(D)] for D in range(1, D_MAX + 1)] for r in results])
    survival = np.array([r["mean_window_success_probability"] for r in results])

    fig, (ax_mg, ax_ipc, ax_ps) = plt.subplots(1, 3, figsize=(16, 4.5))
    xlabels = [f"{x:g}\n({regime_label(x)})" for x in ratios]
    x = np.arange(len(ratios))

    ax_mg.plot(x, nrmse, "o-", c="k")
    ax_mg.set_ylabel("NRMSE (test)")
    ax_mg.set_title(f"Mackey-Glass, {MG_DELAY}-step-ahead prediction")

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, D_MAX))
    bottom = np.zeros(len(ratios))
    for D in range(D_MAX):
        ax_ipc.bar(x, per_degree[:, D], bottom=bottom, color=colors[D], edgecolor="black", label=f"Deg {D + 1}")
        bottom += per_degree[:, D]
    for xi, tot in zip(x, bottom):
        ax_ipc.text(xi, tot, f"{tot:.2f}", ha="center", va="bottom", fontsize=9)
    ax_ipc.set_ylabel("Capacity")
    ax_ipc.set_title(f"IPC (d_max={D_MAX}, tau_max={TAU_MAX}, 3K/T floor)")
    ax_ipc.legend(fontsize=8)

    ax_ps.semilogy(x, survival, "o-", c="tab:red")
    ax_ps.set_ylabel("mean P(window survives post-selection)")
    ax_ps.set_title(f"Post-selection cost per {WINDOW_SIZE}-step window")

    for ax in (ax_mg, ax_ipc, ax_ps):
        ax.set_xticks(x, xlabels)
        ax.set_xlabel(r"$\gamma / \gamma_{\rm EP}$")
        ax.grid(alpha=0.3)

    fig.suptitle(("Post-selected" if POSTSELECT else "Raw (no post-selection)")
                 + rf" e-f qubit QRC: $\Omega={OMEGA:g}$, $\gamma_{{fe}}={GAMMA_FE:g}$, $\tau_{{pulse}}={PULSE_DURATION:g}$, "
                 rf"{ENCODING} encoding (scale {INPUT_SCALE:g}), window {WINDOW_SIZE}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    if not os.path.exists(TARGETS):
        raise FileNotFoundError(f"{TARGETS} not found, build it with: python test_scripts/make_ipc_targets.py")
    os.makedirs(OUT_DIR, exist_ok=True)

    mg = mackey_glass_input()
    survival_windows = [mg[i:i + WINDOW_SIZE] for i in range(SURVIVAL_WINDOWS)]

    results = []
    for ratio in GAMMA_RATIOS:
        gamma = ratio * GAMMA_EP
        tag = f"gamma_{ratio:g}xEP"
        save_dir = os.path.join(OUT_DIR, tag)
        os.makedirs(save_dir, exist_ok=True)
        print(f"\n=== gamma = {gamma:g} ({ratio:g} x gamma_EP, {regime_label(ratio)}) ===")
        t0 = time.perf_counter()

        nrmse = run_mackey_glass(create_postselected_qubit(gamma, delay=MG_DELAY), mg, save_dir)
        print(f"Mackey-Glass NRMSE: {nrmse:.4f}")

        reservoir = create_postselected_qubit(gamma)
        total, caps = reservoir.evaluate_ipc_from_saved(TARGETS, d_max=D_MAX, tau_max=TAU_MAX, threshold=0.0)
        plot_ipc_by_degree(caps, total_capacity=total, save_path=os.path.join(save_dir, "ipc.png"))
        plt.close("all")
        per_degree = {str(D): float(np.sum(v[0])) for D, v in caps.items()}
        print(f"IPC total {total:.3f} | " + ", ".join(f"D{D}: {c:.3f}" for D, c in per_degree.items()))

        survival = float(np.mean([reservoir.window_success_probability(w) for w in survival_windows]))
        print(f"Mean window post-selection success probability: {survival:.3e}  [{time.perf_counter() - t0:.0f}s]")

        results.append(dict(gamma_ratio=ratio, gamma=gamma, regime=regime_label(ratio), nrmse=nrmse,
                            ipc_total=total, ipc_per_degree=per_degree,
                            mean_window_success_probability=survival))

    settings = dict(POSTSELECT=POSTSELECT, OMEGA=OMEGA, GAMMA_EP=GAMMA_EP, GAMMA_FE=GAMMA_FE, ENCODING=ENCODING, INPUT_SCALE=INPUT_SCALE, PULSE_DURATION=PULSE_DURATION,
                    WINDOW_SIZE=WINDOW_SIZE, WASHOUT=WASHOUT, D_MAX=D_MAX, TAU_MAX=TAU_MAX, MG_LENGTH=MG_LENGTH,
                    MG_DELAY=MG_DELAY, MG_RANGE=list(MG_RANGE))
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(dict(settings=settings, results=results), f, indent=4)
    plot_summary(results, os.path.join(OUT_DIR, "summary.png"))

    print("\n gamma/gamma_EP | regime   | NRMSE  | IPC total | P(survive window)")
    for r in results:
        print(f" {r['gamma_ratio']:14g} | {r['regime']:8s} | {r['nrmse']:.4f} | {r['ipc_total']:9.3f} | "
              f"{r['mean_window_success_probability']:.2e}")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
