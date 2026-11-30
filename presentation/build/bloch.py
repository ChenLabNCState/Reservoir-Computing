"""Bloch-sphere figure: a sigma_x drive keeps the post-selected qubit on the y-z great circle (<sigma_x> = 0)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "mathtext.fontset": "cm"})
GRAY, INK = "#6B6B6B", "#1A1A1A"

# Basis (g, e), operators as in test_scripts/single_qubit_qrc.py
g, e = np.array([1, 0], complex), np.array([0, 1], complex)
sx = np.outer(g, e) + np.outer(e, g)
sy = -1j * np.outer(g, e) + 1j * np.outer(e, g)
sz = np.outer(e, e) - np.outer(g, g)
P_e = np.outer(e, e)
OMEGA = 1.0


def bloch_path(gamma, t_max=20.0, n=600):
    H = 0.5 * OMEGA * sx - 0.5j * gamma * P_e
    pts = []
    for t in np.linspace(0, t_max, n):
        psi = expm(-1j * H * t) @ g
        psi /= np.linalg.norm(psi)                        # post-select: renormalize the no-jump state
        pts.append([np.real(np.vdot(psi, op @ psi)) for op in (sx, sy, sz)])
    return np.array(pts)


cases = [(1.0, r"below EP, $\gamma=\Omega$", "#1F77B4"),
         (2.0, r"at EP, $\gamma=2\Omega$", "#9467BD"),
         (3.0, r"above EP, $\gamma=3\Omega$", "#D62728")]
paths = [(bloch_path(gm), lab, c) for gm, lab, c in cases]
assert all(np.max(np.abs(p[:, 0])) < 1e-9 for p, _, _ in paths)   # <sigma_x> stays exactly 0

fig = plt.figure(figsize=(7.6, 3.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#E3E3E3", lw=0.35)
th = np.linspace(0, 2 * np.pi, 200)
yy, zz = np.meshgrid(np.linspace(-1, 1, 2), np.linspace(-1, 1, 2))
disk_r = np.linspace(0, 1, 2)
R, T = np.meshgrid(disk_r, th)
ax.plot_surface(0 * R, R * np.cos(T), R * np.sin(T), color="#CC0000", alpha=0.10, linewidth=0)
ax.plot(0 * th, np.cos(th), np.sin(th), c="#CC0000", lw=1, ls="--")
for vec, lab in [((1.35, 0, 0), "$x$ (drive)"), ((0, 1.35, 0), "$y$"), ((0, 0, 1.35), "$z$")]:
    ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], c=GRAY, lw=1)
    ax.text(*[1.08 * c for c in vec], lab, color=INK, fontsize=13)
for p, lab, c in paths:
    ax.plot(p[:, 0], p[:, 1], p[:, 2], c=c, lw=2.2)
ax.scatter([0], [0], [-1], c=INK, s=18)
ax.text(0.1, 0.05, -1.3, r"$|g\rangle$", fontsize=11)
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=20, azim=-35)
ax.set_axis_off()
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)

ax2 = fig.add_subplot(1, 2, 2)
ax2.plot(np.cos(th), np.sin(th), c="#CC0000", lw=1, ls="--")
for p, lab, c in paths:
    ax2.plot(p[:, 1], p[:, 2], c=c, lw=2.2, label=lab)
    ax2.scatter([p[-1, 1]], [p[-1, 2]], c=c, s=25, zorder=3)
ax2.scatter([0], [-1], c=INK, s=18, zorder=3)
ax2.set_aspect("equal")
ax2.set_xlim(-1.25, 1.25); ax2.set_ylim(-1.25, 1.25)
ax2.set_xlabel(r"$\langle\sigma_y\rangle$"); ax2.set_ylabel(r"$\langle\sigma_z\rangle$")
ax2.set_title(r"y–z plane: $\langle\sigma_x\rangle = 0$ always", fontsize=11, color=INK)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.subplots_adjust(wspace=0.35)
fig.savefig(os.path.join(OUT, "bloch_yz.png"), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
print("written", os.path.join(OUT, "bloch_yz.png"))
