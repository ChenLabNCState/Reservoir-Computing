"""
What do the <Z_i Z_j> correlators add? Reads test_plots/qrc_feature_sweep/results.json (written by
test_QRC_feature_sweep.py, works on a partial sweep) and pairs every run with ZZ against the same reservoir
without it: Z -> Z+ZZ and XYZ -> XYZ+ZZ.

    Left  : NRMSE without ZZ vs with ZZ (points below the diagonal = ZZ helped)
    Middle: change in NRMSE from adding ZZ vs decay scale
    Right : change in capacity per degree from adding ZZ (bars = mean over all paired runs, dots = each run)

Note: D5 has tens of thousands of targets, so its capacity carries a lot of chance capacity that passes
the 3K/T floor; read changes in D5 with care.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SWEEP_DIR = os.path.join(REPO_ROOT, "test_plots", "qrc_feature_sweep")
PAIRS = [("Z", "Z+ZZ"), ("XYZ", "XYZ+ZZ")]
PAIR_COLORS = {"Z": "tab:blue", "XYZ": "tab:red"}
GROUP_MARKERS = {("chain", "uniform"): "o", ("chain", "exponential"): "s",
                 ("star", "uniform"): "^", ("star", "exponential"): "D"}

with open(os.path.join(SWEEP_DIR, "results.json")) as f:
    results = json.load(f)["results"]
index = {(r["topology"], r["profile"], r["decay_scale"], r["features"]): r for r in results}

# Every complete (without ZZ, with ZZ) pair
pairs = []
for (topo, profile, scale, fs), r in index.items():
    for base, plus in PAIRS:
        if fs == base and (topo, profile, scale, plus) in index:
            pairs.append((base, (topo, profile), scale, r, index[(topo, profile, scale, plus)]))
if not pairs:
    raise SystemExit("No complete pairs in results.json yet")
degrees = sorted({int(D) for _, _, _, r, _ in pairs for D in r["ipc_by_degree"]})

fig, (ax_sc, ax_dn, ax_cap) = plt.subplots(1, 3, figsize=(17, 5))

# Left: NRMSE scatter
for base, group, scale, r0, r1 in pairs:
    ax_sc.scatter(r0["nrmse"], r1["nrmse"], c=PAIR_COLORS[base], marker=GROUP_MARKERS[group], s=45,
                  edgecolor="k", lw=0.5)
lim = [0, 1.05 * max(max(r0["nrmse"], r1["nrmse"]) for *_, r0, r1 in pairs)]
ax_sc.plot(lim, lim, "k--", lw=1)
ax_sc.set_xlim(lim)
ax_sc.set_ylim(lim)
ax_sc.set_xlabel("NRMSE without ZZ")
ax_sc.set_ylabel("NRMSE with ZZ")
ax_sc.set_title("Mackey-Glass NRMSE (below diagonal = ZZ helps)")

# Middle: delta NRMSE vs decay scale
for base, group, scale, r0, r1 in pairs:
    ax_dn.scatter(scale, r1["nrmse"] - r0["nrmse"], c=PAIR_COLORS[base], marker=GROUP_MARKERS[group], s=45,
                  edgecolor="k", lw=0.5)
ax_dn.axhline(0, c="k", lw=1)
ax_dn.set_xscale("log")
ax_dn.set_xlabel("decay scale $s$")
ax_dn.set_ylabel(r"$\Delta$NRMSE  (with ZZ $-$ without)")
ax_dn.set_title("Change in NRMSE from adding ZZ")

# Right: delta capacity per degree
width = 0.38
for k, (base, plus) in enumerate(PAIRS):
    deltas = np.array([[r1["ipc_by_degree"].get(str(D), 0) - r0["ipc_by_degree"].get(str(D), 0) for D in degrees]
                       for b, _, _, r0, r1 in pairs if b == base])
    if len(deltas) == 0:
        continue
    x = np.arange(len(degrees)) + (k - 0.5) * width
    ax_cap.bar(x, deltas.mean(axis=0), width, color=PAIR_COLORS[base], alpha=0.6,
               label=f"{base} $\\to$ {plus}  (n={len(deltas)})")
    for j in range(len(degrees)):
        ax_cap.scatter(np.full(len(deltas), x[j]) + np.random.default_rng(j).uniform(-0.1, 0.1, len(deltas)),
                       deltas[:, j], c="k", s=8, zorder=3)
total_gain = np.mean([r1["ipc_total"] - r0["ipc_total"] for *_, r0, r1 in pairs])
ax_cap.axhline(0, c="k", lw=1)
ax_cap.set_xticks(np.arange(len(degrees)), [f"D{D}" for D in degrees])
ax_cap.set_ylabel(r"$\Delta$capacity  (with ZZ $-$ without)")
ax_cap.set_title(f"Change in IPC per degree (mean total gain {total_gain:.2f})")
ax_cap.legend(fontsize=8)

# Shared legend for colour (feature base) and marker (topology/profile)
handles = [plt.Line2D([], [], ls="", marker="o", c=c, mec="k", label=f"{b} $\\to$ {b}+ZZ")
           for b, c in PAIR_COLORS.items()]
handles += [plt.Line2D([], [], ls="", marker=m, c="w", mec="k", label=f"{t}, {p}")
            for (t, p), m in GROUP_MARKERS.items()]
ax_dn.legend(handles=handles, fontsize=8)

for ax in (ax_sc, ax_dn, ax_cap):
    ax.grid(alpha=0.3)
fig.suptitle(f"Effect of adding $\\langle Z_iZ_j\\rangle$ correlators ({len(pairs)} paired runs)")
fig.tight_layout()
out = os.path.join(SWEEP_DIR, "zz_effect.png")
fig.savefig(out, dpi=150)
print(f"{len(pairs)} pairs. Saved {out}")
for base, plus in PAIRS:
    sub = [(r0, r1) for b, _, _, r0, r1 in pairs if b == base]
    if sub:
        dn = np.array([r1["nrmse"] - r0["nrmse"] for r0, r1 in sub])
        dc = {D: np.mean([r1["ipc_by_degree"].get(str(D), 0) - r0["ipc_by_degree"].get(str(D), 0) for r0, r1 in sub])
              for D in degrees}
        print(f"  {base:3s} -> {plus:6s}: dNRMSE mean {dn.mean():+.3f} (helped {np.sum(dn < 0)}/{len(dn)}) | "
              + ", ".join(f"dD{D} {v:+.2f}" for D, v in dc.items()))
