"""Plot the saved vector CI runs for Task 5. No simulation is repeated."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from run_ci_tests import CASES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "CI comparison"
STYLES = [(0, "#184b85", "-", 2.1), (0.5, "#13a478", "--", 1.4), (1, "#c85218", "-", 1)]


def compare(name, labels):
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.3), layout="constrained")
    for ax, label, index in zip(axes, labels, [0, 0] if name == "stationary" else [1, 2]):
        filename, skip, initial = CASES[index]
        pose = "_".join(f"{x:g}" for x in initial)
        reference = Rotation.from_euler("xyz", initial, degrees=True).inv().apply([0, 0, 1])

        for alpha, color, style, width in STYLES:
            folder = f"CI_vector_M5_alpha{alpha}_init_{pose}_skip{skip}"
            path = ROOT / "fusion experiments" / folder / (Path(filename).stem + "_samples.csv")
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            if name == "stationary":
                angle = data[:, 6 if label == "Roll" else 7]
            else:
                # Tilt relative to the starting vertical avoids Euler angle wrapping.
                rotations = Rotation.from_euler("xyz", data[:, 6:9], degrees=True)
                up = rotations.inv().apply([0, 0, 1])
                angle = np.degrees(np.arccos(np.clip(up @ reference, -1, 1)))

            ax.plot(data[:, 0], angle, style, color=color, lw=width, zorder=4 if alpha == .5 else 3, label=rf"$\alpha={alpha}$")

        ax.set_ylabel(label + (" (deg)" if name == "stationary" else "\ntilt (deg)"))
        ax.set_xlim(0, data[-1, 0])
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].legend( ncol=3, loc="lower center",
                   bbox_to_anchor=(0.5, 1), frameon=False)
    axes[1].set_xlabel("Time (s)")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"alpha_{name}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    compare("stationary", ["Roll", "Pitch"])
    compare("dynamic", ["Waving", "Punching"])
    print("Figures saved in", OUT)
