"""Graphics for the template slides that asked for images (key properties, windowing, EP, reservoir topologies)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
os.makedirs(OUT, exist_ok=True)

RED, BLUE, GREEN, ORANGE = "#CC0000", "#427E93", "#6F7D1C", "#D14905"
INK, GRAY, LIGHT = "#1A1A1A", "#6B6B6B", "#D9D9D9"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "mathtext.fontset": "cm",
                     "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def quiet(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------------------------
# Slide 3: the four key properties, shown on a small toy reservoir (tanh echo state network)
# ---------------------------------------------------------------------------------------------
rng = np.random.default_rng(3)
N = 30
W = rng.normal(size=(N, N))
W *= 0.95 / np.max(np.abs(np.linalg.eigvals(W)))
w_in = rng.uniform(-1, 1, N)
T = 120
u = np.sin(np.arange(T) * 0.18) * 0.6 + 0.3 * np.sin(np.arange(T) * 0.47)


def run(x0, u_seq):
    xs, x = [], x0
    for uk in u_seq:
        x = np.tanh(W @ x + w_in * uk)
        xs.append(x)
    return np.array(xs)


fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.0))
fig.subplots_adjust(hspace=0.55, wspace=0.28)

# Reproducibility: two different initial states, same input -> same trajectory
ax = axes[0, 0]
x_init = rng.uniform(-1, 1, N)
xa, xb = run(x_init, u)[:, 1], run(-x_init, u)[:, 1]
ax.plot(np.r_[x_init[1], xa[:45]], c=RED, lw=2)
ax.plot(np.r_[-x_init[1], xb[:45]], c=BLUE, lw=2, ls="--")
ax.text(44, max(xa[:45]) * 1.05, "2 initial states, same input $\Rightarrow$ same output", color=GRAY, fontsize=8.5, ha="right")
ax.set_title("Reproducibility", fontweight="bold", color=INK, fontsize=12)
ax.set_xlabel("time")
ax.set_ylabel("feature $x_1$")
quiet(ax)

# Fading memory: how much the state still remembers an input k steps back
ax = axes[0, 1]
k = np.arange(1, 16)
u_long = rng.uniform(-1, 1, 4000)
X = run(np.zeros(N), u_long)[100:]
mem = []
for lag in k:
    A = np.c_[X[lag:], np.ones(len(X) - lag)]
    y = u_long[100:len(u_long) - lag]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    mem.append(max(0.0, 1 - np.var(y - A @ w) / np.var(y)))
ax.bar(k, mem, color=RED, width=0.7)
ax.set_title("Fading memory", fontweight="bold", color=INK, fontsize=12)
ax.set_xlabel("delay $k$")
ax.set_ylabel("recall of $u(t-k)$")
quiet(ax)

# Nonlinear mixing: features are nonlinear functions of the input
ax = axes[1, 0]
uu = np.linspace(-1, 1, 200)
for i, c in zip((0, 3, 7), (RED, BLUE, GREEN)):
    ax.plot(uu, np.tanh(3 * w_in[i] * uu + 0.8 * np.sin(2.5 * uu + i)), c=c, lw=2)
ax.plot(uu, uu, c=GRAY, lw=1, ls=":")
ax.set_title("Nonlinear mixing", fontweight="bold", color=INK, fontsize=12)
ax.set_xlabel("input $u$")
ax.set_ylabel("features $x_i$")
quiet(ax)

# High-dimensional state: one input drives many distinct features
ax = axes[1, 1]
Xs = run(np.zeros(N), u)[20:80]
for i in range(8):
    ax.plot(Xs[:, i] + 2.2 * i, lw=1.4, c=[RED, BLUE, GREEN, ORANGE][i % 4])
ax.set_title("High-dimensional state", fontweight="bold", color=INK, fontsize=12)
ax.set_xlabel("time")
ax.set_ylabel("$x_1 \\ldots x_K$")
quiet(ax)
save(fig, "key_properties.png")


# ---------------------------------------------------------------------------------------------
# Slide 7: sliding window -> reset reservoir -> measure -> one column of X
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.3))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6.7)
ax.axis("off")

t = np.arange(26)
sig = 4.85 + 0.55 * np.sin(t * 0.45) + 0.2 * np.sin(t * 1.3)
xs = 0.5 + t * 0.35
ax.plot(xs, sig, c=INK, lw=1.2, zorder=3)
ax.scatter(xs, sig, s=10, c=INK, zorder=4)
ax.text(9.4, 6.25, "input series $u_1, u_2, \\ldots$", fontsize=12, color=INK, va="center", ha="right")
W_SZ = 8
for j, (c, dy) in enumerate([(RED, 0.0), (BLUE, 0.12), (GREEN, 0.24)]):
    x0 = xs[j] - 0.15
    ax.add_patch(Rectangle((x0, 3.95 - dy), W_SZ * 0.35, 1.85 + 2 * dy, fill=False, ec=c, lw=2, zorder=2))
ax.text(xs[0] + W_SZ * 0.175 - 0.15, 3.55, "window $i$: $u_i \\ldots u_{i+W-1}$", fontsize=10.5, color=RED,
        ha="center", va="center")
ax.annotate("", xy=(xs[2] + W_SZ * 0.35, 6.05), xytext=(xs[0] + W_SZ * 0.35, 6.05),
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.3))
ax.text(xs[1] + W_SZ * 0.35, 6.25, "slide by 1", fontsize=9.5, color=GRAY, ha="center")

# reservoir box
bx, by, bw, bh = 0.4, 0.55, 4.6, 2.25
ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.05,rounding_size=0.25", fc="#F2F2F2", ec=LIGHT))
ax.text(bx + 0.2, by + bh - 0.3, "reservoir", fontsize=11, color=GRAY, fontweight="bold")
ax.text(bx + 0.55, by + 1.05, "$\\rho_0$", fontsize=16, color=INK, ha="center", va="center")
ax.text(bx + 0.55, by + 0.5, "reset", fontsize=9, color=GRAY, ha="center")
for p in range(4):
    px = bx + 1.2 + p * 0.85
    ax.add_patch(Rectangle((px, by + 0.8), 0.55, 0.5, fc=RED if p < 3 else "white", ec=RED, lw=1.5))
    lab = ["$u_i$", "$u_{i+1}$", "$\\cdots$", "$u_{i+W-1}$"][p]
    ax.text(px + 0.275, by + 1.55, lab, fontsize=10, color=INK, ha="center")
ax.text(bx + 2.6, by + 0.45, "$W$ pulses, each of length $\\tau$", fontsize=10, color=GRAY, ha="center")
ax.annotate("", xy=(bx + 1.15, by + 1.05), xytext=(bx + 0.8, by + 1.05),
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
ax.annotate("", xy=(bx + bw * 0.5, by + bh + 0.08), xytext=(xs[0] + W_SZ * 0.175 - 0.15, 3.3),
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.6))

# measurement -> column of X
ax.annotate("", xy=(6.15, by + 1.1), xytext=(bx + bw + 0.1, by + 1.1),
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.6))
ax.text((bx + bw + 6.15) / 2 + 0.05, by + 1.35, "measure", fontsize=10, color=GRAY, ha="center")
ax.text((bx + bw + 6.15) / 2 + 0.05, by + 0.75, "$\\langle O_k\\rangle$", fontsize=12, color=INK, ha="center")
cols = 6
for c in range(cols):
    for r in range(5):
        fc = RED if c == 2 else ("#F2F2F2" if c < 2 else "white")
        ax.add_patch(Rectangle((6.25 + c * 0.55, 0.45 + r * 0.42), 0.5, 0.38, fc=fc, ec=LIGHT if c != 2 else RED, lw=1))
ax.text(6.25 + 2.5 * 0.55 + 0.025 - 0.25, 2.75, "column $i$ of $X$", fontsize=10.5, color=RED, ha="center")
ax.text(6.25 + cols * 0.55 / 2, 0.12, "$K$ features $\\times$ windows", fontsize=9.5, color=GRAY, ha="center")
save(fig, "windowing.png")


# ---------------------------------------------------------------------------------------------
# Slide 10: eigenvalues of H_eff = (Omega/2) sigma_x - i (gamma/2)|e><e| across the EP
# ---------------------------------------------------------------------------------------------
g = np.linspace(0, 4, 801)                       # gamma / Omega
root = np.sqrt((1 - g ** 2 / 4).astype(complex)) / 2
lam_p, lam_m = -1j * g / 4 + root, -1j * g / 4 - root
fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.2, 3.4), sharex=True)
fig.subplots_adjust(hspace=0.12)
a1.plot(g, lam_p.real, c=RED, lw=2)
a1.plot(g, lam_m.real, c=BLUE, lw=2)
a1.set_ylabel("Re $\\lambda$ / $\\Omega$\n(oscillation)")
a2.plot(g, lam_p.imag, c=RED, lw=2)
a2.plot(g, lam_m.imag, c=BLUE, lw=2, ls="--")
a2.set_ylabel("Im $\\lambda$ / $\\Omega$\n(decay)")
a2.set_xlabel("loss $\\gamma\\,/\\,\\Omega$")
for a in (a1, a2):
    a.axvline(2, c=GRAY, ls=":", lw=1.2)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
a1.text(2.05, 0.38, "EP", color=INK, fontsize=11, fontweight="bold")
a1.text(0.55, 0.03, "under-damped", color=GRAY, fontsize=9.5)
a1.text(2.5, 0.12, "over-damped", color=GRAY, fontsize=9.5)
save(fig, "ep_eigenvalues.png")


# ---------------------------------------------------------------------------------------------
# Slide 14: reservoir topologies (input on qubit 1, every qubit decays)
# ---------------------------------------------------------------------------------------------
def topology(name, pos, edges, size=(2.7, 1.05)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, j in edges:
        ax.plot(*zip(pos[i], pos[j]), c=GRAY, lw=1.6, zorder=1)
    for n, (x, y) in enumerate(pos):
        ax.scatter([x], [y], s=330, c=RED if n == 0 else BLUE, zorder=2, edgecolors="white", linewidths=1.5)
        ax.text(x, y, str(n + 1), color="white", ha="center", va="center", fontsize=9, fontweight="bold", zorder=3)
    x0, y0 = pos[0]
    ax.annotate("$u_k$", xy=(x0 - 0.25, y0), xytext=(x0 - 1.0, y0), fontsize=12, color=RED, va="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
    xs_, ys_ = zip(*pos)
    ax.set_xlim(min(xs_) - 1.1, max(xs_) + 0.35)
    ax.set_ylim(min(ys_) - 0.4, max(ys_) + 0.4)
    save(fig, name)


topology("topo_single.png", [(0, 0)], [])
chain = [(i * 0.6, 0) for i in range(5)]
topology("topo_chain.png", chain, [(i, i + 1) for i in range(4)])
ang = np.pi + np.arange(5) * 2 * np.pi / 5
full = [(0.95 * np.cos(a), 0.95 * np.sin(a)) for a in ang]
topology("topo_full.png", full, [(i, j) for i in range(5) for j in range(i + 1, 5)], size=(1.9, 1.6))
print("figures written to", OUT)
