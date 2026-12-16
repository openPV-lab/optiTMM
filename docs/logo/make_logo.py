"""Draw the optiTMM logo: light entering a thin-film stack, reflected and refracted.

uv run python docs/logo/make_logo.py  ->  docs/logo/optiTMM_logo.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

fig, ax = plt.subplots(figsize=(4, 4.6))
ax.set(xlim=(0, 10), ylim=(-1.6, 10), aspect="equal")
ax.axis("off")
# Layers (top to bottom): glass, TCO, absorber, transport layer, metal.
layers = [(1.6, "#d9ecf7"), (0.6, "#9cc8e6"), (1.4, "#2f6fb0"), (0.5, "#7fb3dd"), (0.8, "#8c8c8c")]
y = 6.0
tops = []
for h, c in layers:
    y -= h
    ax.add_patch(Rectangle((0.6, y), 8.8, h, facecolor=c, edgecolor="white", lw=2))
    tops.append(y + h)
# Incoming ray, reflection, and a refracted ray bending at each interface.
ray = "#f47230"
ax.add_patch(FancyArrowPatch((1.4, 9.6), (4.0, 6.0), arrowstyle="-|>", mutation_scale=18, lw=3, color=ray))
ax.add_patch(FancyArrowPatch((4.0, 6.0), (6.6, 9.6), arrowstyle="-|>", mutation_scale=18, lw=2, color=ray,
                             alpha=0.55))
xs, ys = [4.0], [6.0]
slopes = [0.45, 0.35, 0.22, 0.3]
for (top, s) in zip(tops[1:], slopes):
    xs.append(xs[-1] + s * (ys[-1] - top))
    ys.append(top)
ax.plot(xs, ys, color=ray, lw=3, solid_capstyle="round")
# Standing-wave hint in the absorber.
import numpy as np  # noqa: E402

t = np.linspace(0.9, 9.1, 200)
ax.plot(t, tops[2] - 0.7 + 0.35 * np.sin(2.4 * t), color="white", lw=1.5, alpha=0.8)
ax.text(5.0, -1.1, "optiTMM", ha="center", va="center", fontsize=34, fontweight="bold", color="#1d3f66")
out = Path(__file__).with_name("optiTMM_logo.png")
fig.savefig(out, dpi=200, bbox_inches="tight", transparent=True)
print("wrote", out)
