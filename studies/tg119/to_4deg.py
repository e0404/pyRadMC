"""Interpolate a saved 8 deg arc to the 4 deg control points; each weight splits with its arc.

Usage (from studies/tg119): to_4deg.py <name> <out>. The arc is open (first and last control
points are not coupled), so the outer control points clamp. Half the 8 deg travel per step keeps
the leaf limit satisfied; pair order is preserved because the interpolation is convex.
"""

import json
import sys

import numpy as np
from case import RESULTS


def to_4deg(
    angles: np.ndarray, tips: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the 4 deg angles, tips and weights of an 8 deg arc; the total weight stays."""
    assert np.allclose(np.diff(angles), 8.0), angles
    fine = np.arange(0.0, 360.0, 4.0) + 2.0
    position = np.interp(fine, angles, np.arange(len(angles)))
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, len(angles) - 1)
    frac = position - low
    new_tips = (1.0 - frac[:, None, None]) * tips[low] + frac[:, None, None] * tips[high]
    new_weights = 0.5 * ((1.0 - frac) * weights[low] + frac * weights[high])
    new_weights *= weights.sum() / new_weights.sum()
    assert np.all(new_tips[..., 0] <= new_tips[..., 1] + 1e-9)
    return fine, new_tips, new_weights


def interpolate(name: str, out: str) -> None:
    """Interpolate the saved plan ``name`` and save it as ``out``."""
    with np.load(RESULTS / f"{name}.npz") as saved:
        angles, tips, weights = saved["angles"], saved["final_tips"], saved["final_weights"]
    fine, new_tips, new_weights = to_4deg(angles, tips, weights)
    np.savez_compressed(RESULTS / f"{out}.npz", angles=fine, start_tips=new_tips,
                        start_weights=new_weights, final_tips=new_tips,
                        final_weights=new_weights)  # fmt: skip
    with open(RESULTS / f"{name}.json") as f:
        info = json.load(f)
    info = {k: v for k, v in info.items() if not k.endswith("_rescored")}
    info["interpolated_from"] = name
    with open(RESULTS / f"{out}.json", "w") as f:
        json.dump(info, f, indent=1)
    print(out, new_tips.shape, new_weights.sum())


if __name__ == "__main__":
    interpolate(*sys.argv[1:3])
