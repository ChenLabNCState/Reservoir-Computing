"""
Single-qubit exceptional point (EP) demo with QuTiP.

Model (passive PT-symmetric qubit, cf. Naghiloo et al., Nat. Phys. 15, 1232 (2019)):
    A three-level transmon {|g>, |e>, |f>}. The qubit is the e-f manifold, Rabi
    driven on |e> <-> |f> with Rabi frequency Omega, and |e> decays at rate gamma
    to |g>, which is *outside* the qubit subspace. Conditioned on no decay
    (post-selecting on the e-f subspace), the qubit evolves under the non-Hermitian Hamiltonian

        H_eff = (Omega/2) sigma_x - i (gamma/2) |e><e|

    with eigenvalues

        lambda_pm = -i gamma/4  +/-  (1/2) sqrt(Omega^2 - (gamma/2)^2)

    The EP sits at gamma_EP = 2 Omega, where both eigenvalues AND eigenvectors coalesce.
      * gamma < 2 Omega (PT-unbroken): Re(lambda) split, Im equal -> oscillations at sqrt(Omega^2 - gamma^2/4)
      * gamma = 2 Omega (EP):          fully degenerate          -> algebraic (t^2 e^{-gamma t/2}) behaviour
      * gamma > 2 Omega (PT-broken):   Im(lambda) split, Re equal -> overdamped, no oscillation
    For gamma = 0 this reduces to ordinary Rabi oscillations at Omega.

Figure 1: eigenvalue spectrum of H_eff vs gamma/Omega + eigenvector overlap.
Figure 2: Lindblad (mesolve) dynamics of the full 3-level system in the three
          regimes, starting in |f> (the qubit level without loss). Row 1 is the raw
          (unconditional) populations; rows 2-3 are post-selected by hand:
          rho_ps = P rho P / Tr(P rho), P = |e><e| + |f><f|.
          Qubit Paulis act on e-f with sigma_z = |f><f| - |e><e| (+1 = |f>), as in single_qubit_qrc.py.
          mesolve itself never post-selects -- it returns the trajectory average.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt

SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "test_plots", "exceptional_point")
os.makedirs(SAVE_DIR, exist_ok=True)

OMEGA = 1.0  # Rabi frequency
GAMMA_EP = 2 * OMEGA
REGIMES = {
    r"Below EP (PT-unbroken), $\gamma = \Omega$": 1.0 * OMEGA,
    r"At EP, $\gamma = 2\Omega$": GAMMA_EP,
    r"Above EP (PT-broken), $\gamma = 3\Omega$": 3.0 * OMEGA,
}
COLORS = ["tab:blue", "tab:purple", "tab:red"]


# ---------------------------------------------------------------------------
# Effective non-Hermitian qubit Hamiltonian
# ---------------------------------------------------------------------------
def H_eff(gamma, Omega=OMEGA):
    e_proj = qt.basis(2, 1) * qt.basis(2, 1).dag()  # |e><e|, the lossy qubit level (basis(2,0)=|f>, basis(2,1)=|e>)
    return 0.5 * Omega * qt.sigmax() - 0.5j * gamma * e_proj

# def H_eff(gamma, Omega=OMEGA):
#     return 0.5 * Omega * qt.sigmax() - 0.5j * gamma * qt.sigmaz()



def sorted_eig(H):
    """Eigenvalues/eigenvectors of a non-Hermitian Qobj, sorted (Re, then Im) for smooth branches."""
    vals, vecs = H.eigenstates()
    order = np.lexsort((np.round(vals.imag, 9), np.round(vals.real, 9)))
    return vals[order], [vecs[i] for i in order]


# ---------------------------------------------------------------------------
# Figure 1: spectrum
# ---------------------------------------------------------------------------
gammas = np.linspace(0, 4 * OMEGA, 801)
eigs = np.zeros((len(gammas), 2), dtype=complex)
overlap = np.zeros(len(gammas))
for k, g in enumerate(gammas):
    vals, vecs = sorted_eig(H_eff(g))
    eigs[k] = vals
    overlap[k] = abs(vecs[0].overlap(vecs[1]))  # eigenstates are normalized -> |<v1|v2>| -> 1 at EP

fig1, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax_re, ax_im, ax_ov = axes
for b, ls in zip(range(2), ["-", "--"]):
    ax_re.plot(gammas / OMEGA, eigs[:, b].real / OMEGA, "k", ls=ls, lw=2, label=rf"$\lambda_{b + 1}$")
    ax_im.plot(gammas / OMEGA, eigs[:, b].imag / OMEGA, "k", ls=ls, lw=2, label=rf"$\lambda_{b + 1}$")
ax_ov.plot(gammas / OMEGA, overlap, "k", lw=2)

for ax in axes:
    ax.axvline(GAMMA_EP / OMEGA, c="gray", lw=1)
    ax.set_xlabel(r"$\gamma / \Omega$")
    ax.grid(alpha=0.3)
ax_re.set_ylabel(r"Re$(\lambda)/\Omega$  (oscillation frequency)")
ax_im.set_ylabel(r"Im$(\lambda)/\Omega$  (decay rate)")
ax_ov.set_ylabel(r"$|\langle v_1 | v_2 \rangle|$")
ax_re.set_title("Real parts coalesce at EP")
ax_im.set_title("Imaginary parts bifurcate at EP")
ax_ov.set_title("Eigenvectors coalesce at EP")
ax_re.legend()
ax_im.legend()
ax_re.text(GAMMA_EP / OMEGA, ax_re.get_ylim()[1] * 0.85, "  EP", c="gray")
fig1.suptitle(r"Single-qubit EP: $H_{\rm eff} = \frac{\Omega}{2}\sigma_x - i\frac{\gamma}{2}|e\rangle\langle e|$,"
              r"  $\lambda_\pm = -i\gamma/4 \pm \frac{1}{2}\sqrt{\Omega^2 - (\gamma/2)^2}$")
fig1.tight_layout()
fig1.savefig(os.path.join(SAVE_DIR, "ep_spectrum.png"), dpi=150)


# ---------------------------------------------------------------------------
# Figure 2: dynamics from full Lindblad evolution of the 3-level system
# ---------------------------------------------------------------------------
g3, e3, f3 = (qt.basis(3, i) for i in range(3))
P_e, P_f = e3 * e3.dag(), f3 * f3.dag()
P_q = P_e + P_f  # projector onto the e-f qubit subspace
sx_q = e3 * f3.dag() + f3 * e3.dag()
sy_q = -1j * e3 * f3.dag() + 1j * f3 * e3.dag()
sz_q = f3 * f3.dag() - e3 * e3.dag()  # +1 = |f>

times = np.linspace(0, 20 / OMEGA, 1000)
psi0 = f3  # start in |f>, the qubit level without loss

fig2, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
for col, ((label, gamma), c) in enumerate(zip(REGIMES.items(), COLORS)):
    H = 0.5 * OMEGA * sx_q
    c_ops = [np.sqrt(gamma) * g3 * e3.dag()]  # |e> -> |g> leaks out of the qubit subspace
    res = qt.mesolve(H, psi0, times, c_ops=c_ops)  # unconditional (trajectory-averaged) rho(t)
    pf = qt.expect(P_f, res.states)
    pe = qt.expect(P_e, res.states)

    # Post-selection: keep only runs that never leaked to |f>, i.e. project onto the
    # qubit subspace and renormalize:  rho_ps = P rho P / Tr(P rho)
    rho_ps = [P_q * rho * P_q / (P_q * rho).tr() for rho in res.states]
    pe_ps, sx, sy, sz = (np.real(qt.expect(op, rho_ps)) for op in (P_e, sx_q, sy_q, sz_q))

    # Row 0: raw populations (unnormalized)
    ax = axes[0, col]
    ax.plot(times * OMEGA, pf, label=r"$P_f$")
    ax.plot(times * OMEGA, pe, label=r"$P_e$")
    ax.set_title(label, color=c)
    ax.set_ylabel("population (raw)")
    ax.set_ylim(-0.02, 1.02)

    # Row 1: post-selected (qubit-subspace-normalized) excited population
    ax = axes[1, col]
    ax.plot(times * OMEGA, pe_ps, c=c, lw=2, label="post-selected")
    ax.set_ylabel(r"$P_e$ (post-selected)")
    ax.set_ylim(-0.02, 1.02)

    # Row 2: post-selected Bloch vector
    ax = axes[2, col]
    ax.plot(times * OMEGA, sx, label=r"$\langle\sigma_x\rangle$")
    ax.plot(times * OMEGA, sy, label=r"$\langle\sigma_y\rangle$")
    ax.plot(times * OMEGA, sz, label=r"$\langle\sigma_z\rangle$")
    ax.set_ylabel("post-selected Bloch")
    ax.set_xlabel(r"$\Omega t$")
    ax.set_ylim(-1.05, 1.05)

    # Regime-specific annotation from the eigenvalues
    vals, _ = sorted_eig(H_eff(gamma))
    w_osc = abs(vals[0].real - vals[1].real)  # = sqrt(Omega^2 - gamma^2/4); -> Omega when gamma = 0
    d_gamma = abs(vals[0].imag - vals[1].imag)
    txt = (rf"$\omega_{{\rm osc}} = {w_osc:.3f}\Omega$ (oscillation)" + "\n"
           + rf"$\Delta\Gamma = {d_gamma:.3f}\Omega$ (decay split)")
    axes[1, col].text(0.97, 0.95, txt, transform=axes[1, col].transAxes, ha="right", va="top",
                      fontsize=9, bbox=dict(fc="white", alpha=0.8, ec="none"))

for ax in axes.flat:
    ax.grid(alpha=0.3)
for r in range(3):
    axes[r, 0].legend(fontsize=8, loc="center right")

fig2.suptitle(r"e-f qubit dynamics across the EP ($|e\rangle \to |g\rangle$ loss, start in $|f\rangle$, $\Omega=1$)" "\n"
              "Below: oscillations at Re($\\lambda$).  At EP: no oscillation, algebraic approach.  "
              "Above: overdamped relaxation to the slow eigenmode.")
fig2.tight_layout()
fig2.savefig(os.path.join(SAVE_DIR, "ep_dynamics.png"), dpi=150)

print(f"Saved figures to {os.path.abspath(SAVE_DIR)}")
plt.show()
