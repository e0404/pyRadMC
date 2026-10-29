"""Draw the TG119 study: doses, DVHs and convergence of the three settings.

Reads ``results/<setting>.npz|json`` written by ``run.py`` and renders
``tg119_study.png`` beside this script; prints the summary table::

    python studies/tg119/report.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from case import HERE, PRESCRIPTION, RESULTS, load_case

SETTINGS = {
    "imrt": "IMRT (9 beams)",
    "vmat": "VMAT (FMO every 12°, 90 CPs)",
    "arc": "Arc end-to-end (90 CPs)",
}
HALF_VIEW = (8.0, 5.5)  # cm around the isocentre shown in the dose maps (x, y)
STRUCTURES = (("OuterTarget", "target", "#2a78d6"), ("Core", "core", "#eb6834"),
              ("BODY", "body", "#1baf7a"))  # fmt: skip
INK, MUTED = "#1f1f1e", "#76756e"


def dvh(dose: np.ndarray, mask: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Return the cumulative DVH (% volume at or above each level)."""
    values = np.sort(dose[mask])
    return 100.0 * (1.0 - np.searchsorted(values, levels, side="left") / len(values))


def axial(ax, case, dose: np.ndarray, title: str) -> plt.cm.ScalarMappable:
    """Draw the axial slice through the isocentre, with target and core contours."""
    k = round(case.iso[2] / case.grid.spacing[2] - 0.5)
    patient = np.any(list(case.structures.values()), axis=0)[:, :, k]
    shown = np.where(patient, dose[:, :, k], np.nan).T
    sx, sy = case.grid.spacing[:2]
    extent = (0, dose.shape[0] * sx, dose.shape[1] * sy, 0)
    ax.imshow(np.where(patient, 1.0, np.nan).T, cmap="gray", vmin=0, vmax=4, extent=extent)
    im = ax.imshow(shown, cmap="inferno", vmin=0, vmax=1.3 * PRESCRIPTION, extent=extent)
    xc, yc = (np.arange(dose.shape[0]) + 0.5) * sx, (np.arange(dose.shape[1]) + 0.5) * sy
    for name, _, colour in STRUCTURES[:2]:
        ax.contour(xc, yc, case.structures[name][:, :, k].T.astype(float), levels=[0.5],
                   colors=colour, linewidths=1.0)  # fmt: skip
    ax.set_xlim(case.iso[0] - HALF_VIEW[0], case.iso[0] + HALF_VIEW[0])
    ax.set_ylim(case.iso[1] + HALF_VIEW[1], case.iso[1] - HALF_VIEW[1])
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    return im


def main() -> None:
    """Draw the figure and print the stage table."""
    case = load_case()
    names = [n for n in SETTINGS if (RESULTS / f"{n}.npz").exists()]
    fig, axes = plt.subplots(len(names), 5, figsize=(21, 3.9 * len(names)), squeeze=False,
                             layout="constrained",
                             gridspec_kw={"width_ratios": [1.3, 1.3, 1.3, 1, 1]})  # fmt: skip
    levels = np.linspace(0, 1.4 * PRESCRIPTION, 300)
    rows = []
    for r, name in enumerate(names):
        data = np.load(RESULTS / f"{name}.npz")
        with open(RESULTS / f"{name}.json") as f:
            info = json.load(f)
        ax = axes[r]
        rescored = "final_rescored" in info  # rescore.py: noise extrapolated, doses at 8M
        start_key, final_key = ("start_dose_8M", "final_dose_8M") if rescored else (
            "start_dose", "final_dose")  # fmt: skip
        start_m = info["start_rescored"] if rescored else info["start"]
        final_m = info["final_rescored"] if rescored else info["final"]
        scored = "noise-extrapolated" if rescored else "1M/segment"
        if data["fmo_dose"].size:
            axial(ax[0], case, data["fmo_dose"],
                  f"{SETTINGS[name]}\nFMO fluence on beamlets (independent Dij)")  # fmt: skip
        else:
            ax[0].axis("off")
            ax[0].text(0.5, 0.5, "no FMO: beam's-eye-view start\n(target minus core)",
                       ha="center", va="center", color=MUTED,
                       transform=ax[0].transAxes)  # fmt: skip
            ax[0].set_title(f"{SETTINGS[name]}\n", fontsize=9, color=INK, loc="left")
        start = "start" if name == "arc" else "sequenced"
        axial(ax[1], case, data[start_key], f"\n{start}, MC segment weights")
        im = axial(ax[2], case, data[final_key], f"\nafter MC DAO ({info['dao_wall']:.0f} s)")
        fig.colorbar(im, ax=ax[2], shrink=0.8, label="dose (Gy)")
        for name_s, label, colour in STRUCTURES:
            mask = case.structures[name_s]
            ax[3].plot(levels, dvh(data[start_key], mask, levels), color=colour, lw=1.2, ls="--")
            ax[3].plot(levels, dvh(data[final_key], mask, levels), color=colour, lw=2,
                       label=label)  # fmt: skip
        ax[3].axvline(PRESCRIPTION, color=MUTED, lw=0.8)
        ax[3].set_xlabel("dose (Gy)"), ax[3].set_ylabel("volume (%)")
        ax[3].set_title("\nDVH: start dashed, after DAO solid", fontsize=9, color=INK, loc="left")
        ax[3].legend(frameon=False, fontsize=8)
        log = data["log"]
        t = np.cumsum(log[:, 3:].sum(axis=1))
        ax[4].semilogy(t, log[:, 0], color=INK, lw=1.2, label="in-loop (own sample)")
        ax[4].axhline(start_m["loss"], color=MUTED, lw=0.8, ls="--", label=f"start ({scored})")
        ax[4].axhline(final_m["loss"], color=MUTED, lw=0.8, label=f"final ({scored})")
        ax[4].set_xlabel("DAO wall time (s)"), ax[4].set_ylabel("objective")
        med = np.median(log[:, 3:], axis=0)
        ax[4].set_title(f"{len(log)} iterations; median s: forward {med[0]:.2f}, gradient "
                        f"{med[1]:.2f},\nprojection {med[2]:.2f}", fontsize=9, color=INK,
                        loc="left")  # fmt: skip
        ax[4].legend(frameon=False, fontsize=8)
        for a in ax[3:]:
            a.spines[["top", "right"]].set_visible(False)
            a.grid(alpha=0.25, lw=0.5)
        rows.append((name, info, start_m, final_m))
    out = HERE / "tg119_study.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")

    keys = ("loss", "target_D95", "target_D10", "core_D10", "body_mean")
    print(f"{'':6s} {'stage':22s} " + " ".join(f"{k:>11s}" for k in keys))
    for name, info, start_m, final_m in rows:
        stages = []
        if "fmo" in info:
            stages.append(("FMO (beamlets, 20k)", info["fmo"]["out_of_sample"]))
            stages.append(("sequenced (beamlets)", info["sequenced_beamlets"]))  # 20k too
        stages += [
            ("recalculated (MC, 1M)", info["recalculated"]),
            ("MC segment weights", start_m),
            ("after MC DAO", final_m),
        ]
        for label, m in stages:
            print(f"{name:6s} {label:22s} " + " ".join(f"{m[k]:11.2f}" for k in keys))


if __name__ == "__main__":
    main()
