"""The fast MC DAO in one process: an 8 deg arc, interpolated, finished at 4 deg.

Both stages carry their doses by edge steps and run the loop on the device. Nothing is scored
here; ``rescore.py`` scores the saved ``results/arc_<tag>.*`` on fresh histories. Options it does
not know go to both stages::

    python studies/tg119/pipeline.py --tag fast --seed 2 --machine y --field 1.5 --air-margin 3
"""

from __future__ import annotations

import argparse
import sys

from run import arc, make_parser, run_dao, run_hybrid, setup
from to_4deg import interpolate

SHARED = ("--budget", "20000", "--aperture-sampling", "0.1", "--aperture-margin", "0.25",
          "--evaluate", "0", "--device-loop")  # fmt: skip
HISTORIES_PER_EDGE = 1000


def stages(argv: list[str]) -> tuple[argparse.Namespace, argparse.Namespace]:
    """Return ``run.py``'s arguments for the 8 deg stage and the 4 deg finish."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True, help="results/arc_<tag>.*")
    parser.add_argument("--coarse-base", type=int, default=2_000_000, help="8 deg full run")
    parser.add_argument("--coarse-iterations", type=int, default=150)
    parser.add_argument("--fine-base", type=int, default=8_000_000, help="4 deg full run")
    parser.add_argument("--fine-iterations", type=int, default=30)
    parser.add_argument("--steps", type=int, default=30_000, help="histories per step column")
    own, shared = parser.parse_known_args(argv)

    def stage(base: int, iterations: int, *extra: str) -> argparse.Namespace:
        return make_parser().parse_args(
            ["arc", *SHARED, "--forward", str(base), "--forward-max", str(base),
             "--edge-divisor", str(base // HISTORIES_PER_EDGE), "--iterations", str(iterations),
             "--dose-steps", str(own.steps), *extra, *shared]
        )  # fmt: skip

    coarse = stage(own.coarse_base, own.coarse_iterations, "--cp-spacing", "8",
                   "--tag", f"_{own.tag}_c")  # fmt: skip
    fine = stage(own.fine_base, own.fine_iterations, "--refine-from", f"arc_{own.tag}_i",
                 "--tag", f"_{own.tag}")  # fmt: skip
    return coarse, fine


def main() -> None:
    """Run both stages on one engine."""
    coarse, fine = stages(sys.argv[1:])
    ctx = setup(coarse)
    angles, tips, weights, projection, extra = arc(ctx, coarse)
    run_dao(ctx, coarse, "arc", angles, tips, weights, projection, extra, out=f"arc{coarse.tag}")
    interpolate(f"arc{coarse.tag}", fine.refine_from)
    run_hybrid(ctx, fine, "arc")


if __name__ == "__main__":
    main()
