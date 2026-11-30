"""
Plot an example of the sine-vs-square classification task.

Input:  a sequence of back-to-back segments, each either a sine pulse (label 0)
        or a "square" pulse (label 1, a constant-amplitude block).
Target: the class label of the segment each time step belongs to.

Uses utilities.generate.generate_mixed_amplitude_sequence. The old QRC
classification scripts trimmed the targets by window_size - 1 so that each
target lines up with the last input of a full reservoir window; the bottom
panel shows that alignment.
"""

import os
import random
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np

from utilities.generate import generate_mixed_amplitude_sequence

SEED = 0
WINDOW_SIZE = 20  # reservoir window used by the old classification tests
NOISE_LEVEL = 0.0

SAVE_DIR = os.path.join(os.path.dirname(__file__), "..", "test_plots", "sine_square_classification")
os.makedirs(SAVE_DIR, exist_ok=True)

random.seed(SEED)  # segment types are drawn with `random`
np.random.seed(SEED)  # noise is drawn with `np.random`
data, labels = generate_mixed_amplitude_sequence(noise_level=NOISE_LEVEL)
t = np.arange(len(data))

# Targets as the classifier sees them: one per full window, aligned to the window's last input
aligned_targets = labels[WINDOW_SIZE - 1:]
t_aligned = t[WINDOW_SIZE - 1:]

fig, (ax_in, ax_lab) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})

# Shade each segment by its class
class_colors = {0: "tab:blue", 1: "tab:orange"}
class_names = {0: "sine (0)", 1: "square (1)"}
starts = np.flatnonzero(np.r_[True, np.diff(labels) != 0])
ends = np.r_[starts[1:], len(labels)]
for s, e in zip(starts, ends):
    ax_in.axvspan(s - 0.5, e - 0.5, color=class_colors[labels[s]], alpha=0.15, lw=0)

ax_in.plot(t, data, "k.-", lw=1, ms=4)
ax_in.set_ylabel("input $u(t)$")
ax_in.set_title(f"Sine vs. square classification: example input (seed={SEED}, noise={NOISE_LEVEL})")
for k, name in class_names.items():
    ax_in.axvspan(np.nan, np.nan, color=class_colors[k], alpha=0.3, label=name)
ax_in.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
ax_in.grid(alpha=0.3)

ax_lab.step(t, labels, where="mid", c="gray", lw=1, label="label per time step")
ax_lab.step(t_aligned, aligned_targets, where="mid", c="tab:red", lw=2,
            label=f"training target\n(first {WINDOW_SIZE - 1} trimmed)")
ax_lab.axvline(WINDOW_SIZE - 1, c="tab:red", ls=":", lw=1)
ax_lab.set_yticks([0, 1], ["sine", "square"])
ax_lab.set_ylim(-0.2, 1.2)
ax_lab.set_xlabel("time step")
ax_lab.set_ylabel("target")
ax_lab.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
ax_lab.grid(alpha=0.3)

fig.tight_layout()
out = os.path.join(SAVE_DIR, "sine_square_example.png")
fig.savefig(out, dpi=150)
print(f"{len(data)} points, {len(starts)} segments, {labels.mean():.0%} square. Saved to {os.path.abspath(out)}")
plt.show()
