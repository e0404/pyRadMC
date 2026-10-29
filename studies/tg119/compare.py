"""Compare the conventional baseline (beamlet-Dij DAO) with the MC DAO on TG119.

Both arms start from the same plan (``results/<setting>_start.npz``). Reads
``results/<setting>.npz|json`` (MC DAO) and ``results/<setting>_beamlet.npz|json``
(conventional, ideal leaves) or ``results/<setting>_beamlet_dlg.*`` (``--baseline
beamlet_dlg``: commissioned leaf gap and transmission), re-scored by ``rescore.py --arm
all`` when available; renders ``tg119_compare_<baseline>.png`` beside this script and
prints the stage table::

    python studies/tg119/compare.py [--baseline beamlet|beamlet_dlg]
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from case import PRESCRIPTION, load_case
from report import HERE, INK, MUTED, RESULTS, SETTINGS, STRUCTURES, axial, dvh


def _load(name: str):
    with open(RESULTS / f"{name}.json") as f:
        return np.load(RESULTS / f"{name}.npz"), json.load(f)


def _scored(data, info, stage: str):
    """Dose and metrics of a stage: noise-extrapolated at 8M if re-scored, else at 1M."""
    if f"{stage}_rescored" in info:
        return data[f"{stage}_dose_8M"], info[f"{stage}_rescored"]
    key = "start" if stage == "start" else stage
    return data[f"{stage}_dose"], info[key]


def main() -> None:
    """Draw the comparison and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", choices=("beamlet", "beamlet_dlg"), default="beamlet_dlg")
    baseline = parser.parse_args().baseline
    case = load_case()
    names = [n for n in SETTINGS if (RESULTS / f"{n}_{baseline}.npz").exists()
             and (RESULTS / f"{n}.npz").exists()]  # fmt: skip
    fig, axes = plt.subplots(len(names), 5, figsize=(21, 3.9 * len(names)), squeeze=False,
                             layout="constrained",
                             gridspec_kw={"width_ratios": [1.3, 1.3, 1.3, 1.3, 1]})  # fmt: skip
    levels = np.linspace(0, 1.4 * PRESCRIPTION, 300)
    rows = []
    for r, name in enumerate(names):
        conv, conv_info = _load(f"{name}_{baseline}")
        mc, mc_info = _load(name)
        recalc_dose, recalc = _scored(conv, conv_info, "final")
        swo_dose, swo = _scored(conv, conv_info, "swo")
        mc_dose, mc_final = _scored(mc, mc_info, "final")
        _, mc_start = _scored(mc, mc_info, "start")
        beamlet = conv_info["final_out_of_sample"]
        ax = axes[r]
        model = "leaf gap + transmission" if "dlg" in baseline else "ideal leaves"
        panels = (
            (conv["beamlet_dose"], f"{SETTINGS[name]}\nconventional DAO ({model}),\n"
             f"on its beamlet model (loss {beamlet['loss']:,.0f})"),
            (recalc_dose, f"\n\nthe same plan in MC (loss {recalc['loss']:,.0f})"),
            (swo_dose, f"\n\n+ MC segment weights (loss {swo['loss']:,.0f})"),
            (mc_dose, f"\n\nMC DAO (loss {mc_final['loss']:,.0f})"),
        )  # fmt: skip
        for a, (dose, title) in zip(ax[:4], panels, strict=True):
            im = axial(a, case, dose, title)
        fig.colorbar(im, ax=ax[3], shrink=0.8, label="dose (Gy)")
        for name_s, label, colour in STRUCTURES:
            mask = case.structures[name_s]
            ax[4].plot(levels, dvh(conv["beamlet_dose"], mask, levels), color=colour, lw=1.0,
                       ls=":")  # fmt: skip
            ax[4].plot(levels, dvh(swo_dose, mask, levels), color=colour, lw=1.2, ls="--")
            ax[4].plot(levels, dvh(mc_dose, mask, levels), color=colour, lw=2, label=label)
        ax[4].axvline(PRESCRIPTION, color=MUTED, lw=0.8)
        ax[4].set_xlabel("dose (Gy)"), ax[4].set_ylabel("volume (%)")
        ax[4].set_title("DVH: MC DAO solid, conventional + MC weights dashed,\n"
                        "conventional as its beamlet model predicts dotted", fontsize=9,
                        color=INK, loc="left")  # fmt: skip
        ax[4].legend(frameon=False, fontsize=8)
        ax[4].spines[["top", "right"]].set_visible(False)
        ax[4].grid(alpha=0.25, lw=0.5)
        rows.append((name, conv_info, mc_info, beamlet, recalc, swo, mc_start, mc_final))
    out = HERE / f"tg119_compare_{baseline}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")

    keys = ("loss", "target_D95", "target_D10", "core_D10", "body_mean")
    print(f"{'':6s} {'stage':36s} " + " ".join(f"{k:>11s}" for k in keys))
    for name, conv_info, mc_info, beamlet, recalc, swo, mc_start, mc_final in rows:
        stages = (
            ("conventional: start (beamlet model)", conv_info["start_beamlets"]),
            ("conventional: DAO (beamlet, in-sample)", conv_info["final_in_sample"]),
            ("conventional: DAO (beamlet, out-of-s.)", beamlet),
            ("conventional: MC recalculation", recalc),
            ("conventional: + MC segment weights", swo),
            ("MC: segment weights (DAO start)", mc_start),
            ("MC: after MC DAO", mc_final),
        )
        for label, m in stages:
            print(f"{name:6s} {label:39s} " + " ".join(f"{m[k]:11.2f}" for k in keys))
        conv_wall = conv_info["dij"] + conv_info["dao_wall"] + conv_info["segment_weights"]
        mc_wall = mc_info["segment_weights"] + mc_info["dao_wall"]
        print(f"{name:6s} wall: conventional {conv_wall:.0f} s (Dij {conv_info['dij']:.0f}, "
              f"DAO {conv_info['dao_wall']:.0f} in {conv_info['iterations']} it, MC weights "
              f"{conv_info['segment_weights']:.0f});  MC {mc_wall:.0f} s (weights "
              f"{mc_info['segment_weights']:.0f}, DAO {mc_info['dao_wall']:.0f} in "
              f"{mc_info['iterations']} it)")  # fmt: skip


if __name__ == "__main__":
    main()
