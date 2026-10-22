"""Monte Carlo direct aperture optimization on a divergent 6 MV fan, fully on the GPU.

Each iteration computes a Monte Carlo forward dose for every segment and the
objective's gradient with respect to every leaf tip, both on the device, then takes
one projected Adam step on all tips and the segment MU weights:

- **forward** — per segment, the device head pre-solve in attenuation mode
  (:func:`pyradmc.backends.warp.presolve.presolve_head_device`: the narrow-beam MLC
  transmission the gradient differentiates) handed to transport without a copy back;
- **gradient** — every leaf edge of every segment is a beamlet of one
  :meth:`~pyradmc.backends.warp.engine.WarpEngine.run_beamlet_contraction` over a
  :class:`~pyradmc.geometry.segment_edges.SegmentedEdgeSource` (the segments' tips
  as arrays, no Python object per edge): rays generated in-kernel from device-built
  proposal tables, each weighted by its exact ``dT/dx``, and contracted with
  ``dL/dD`` on the device. One number per edge, no Dij.

Setup: water 12 x 10 x 12 cm on 2.5 x 2.5 x 5 mm voxels; Varian 6 MV Ali-Rogers
spectrum from a point focal spot 100 cm above the surface; a tungsten MLC (6 cm
leaves, 8 cm tip radius, focused sides, 5 mm leaves at the surface) with 10
step-and-shoot segments, i.e. 400 leaf edges; a C-shaped PTV around a cylindrical
OAR, 3-9 cm deep; electrons transported. The quadratic objective pulls the PTV to the
prescription and penalizes OAR and normal-tissue dose above 40 and 60 percent of it.

Renders ``aperture_gradient_fan_dao.png`` (loss, time per iteration, the
beam's-eye-view fluence with one segment's leaves at three iterations, DVHs) and
``aperture_gradient_fan_dao.gif`` (the leaf setup per iteration) beside this script.
Needs a CUDA device and the EPICS libraries (cached or downloadable)::

    python examples/aperture_gradient_fan_dao.py

About a minute on an RTX 4070 laptop GPU.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from pyradmc.data.materials import TUNGSTEN
from pyradmc.geometry.collimation import MLC, BeamFrame, BeamLimitingStack
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.segment_edges import SegmentedEdgeSource
from pyradmc.geometry.segments import SegmentedFanSource
from pyradmc.geometry.source import SpectralBeamSource
from pyradmc.geometry.spectrum import ali_rogers_mv

SAD = 100.0  # focal spot to phantom surface (cm)
CENTRE = (6.0, 5.0)  # beam axis and OAR axis at the surface (engine x, y)
FIELD = 10.0  # cm square at the surface
N_PAIRS = 20
N_SEGMENTS = 10
MLC_Z = (50.0, 56.0)
TO_MID = 0.5 * sum(MLC_Z) / SAD  # surface -> MLC mid-plane scaling
SEGMENT_SHOWN = 3


def make_grid() -> VoxelGrid:
    """Water, 12 x 10 x 12 cm, 2.5 x 2.5 x 5 mm voxels; surface at z = 0."""
    return VoxelGrid.uniform_water(shape=(48, 40, 24), spacing=(0.25, 0.25, 0.5))


def make_structures(grid: VoxelGrid) -> dict[str, np.ndarray]:
    """C-shaped PTV around a cylindrical OAR, 3-9 cm deep (coordinates at the voxel)."""
    axes = [(np.arange(n) + 0.5) * d for n, d in zip(grid.shape, grid.spacing, strict=True)]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    # Structures are defined in the beam's-eye view, projected along the fan.
    magnification = SAD / (SAD + zz)
    u = (xx - CENTRE[0]) * magnification
    v = (yy - CENTRE[1]) * magnification
    r = np.hypot(u, v)
    theta = np.arctan2(v, u)
    depth = (zz >= 3.0) & (zz < 9.0)
    oar = (r < 1.5) & depth
    ptv = (r >= 2.0) & (r < 3.5) & (np.abs(theta) > np.pi / 4) & depth
    return {"ptv": ptv, "oar": oar, "normal": ~(ptv | oar)}


class SharedPrimariesBeam(SpectralBeamSource):
    """The fan with a memoized batch: one primary sample shared by every segment.

    The segments of one iteration differ only in their collimation, and the host
    sampling of the spectral fan was two thirds of each segment's forward cost.
    Sharing one sample across the segments of an iteration correlates their doses
    (noise only, no bias); each iteration draws fresh primaries (a new seed).
    """

    def sample_batch(self, seed: int, history_offset: int, n: int):
        """Return the cached batch for these arguments, sampling it once."""
        key = (seed, history_offset, n)
        cache = self.__dict__.setdefault("_batch_cache", {})
        if key not in cache:
            cache.clear()
            cache[key] = super().sample_batch(seed, history_offset, n)
        return cache[key]


def make_beam(spectrum) -> SpectralBeamSource:
    """Build the 6 MV fan through the 10 x 10 cm field at the surface."""
    return SharedPrimariesBeam(
        spectrum,
        focal_point=(CENTRE[0], CENTRE[1], -SAD),
        center=(CENTRE[0], CENTRE[1], 0.0),
        width_u=FIELD,
        width_v=FIELD,
    )


LEAF_EDGES = tuple(float(e) for e in (np.linspace(-0.5, 0.5, N_PAIRS + 1) * FIELD * TO_MID))


def initial_tips(rng: np.random.Generator) -> np.ndarray:
    """Random sub-openings of each row's PTV chord at the mid-plane; others closed."""
    tips = np.empty((N_SEGMENTS, N_PAIRS, 2))
    for s in range(N_SEGMENTS):
        for i in range(N_PAIRS):
            y_surface = 0.5 * (LEAF_EDGES[i] + LEAF_EDGES[i + 1]) / TO_MID
            half = np.sqrt(max(3.5**2 - y_surface**2, 0.0))
            if half > 0.3:
                a, b = np.sort(rng.uniform(-half, half, 2))
                b = max(b, a + 0.3)
            else:
                a = b = rng.uniform(-0.5, 0.5)
            tips[s, i] = (a * TO_MID, b * TO_MID)
    return tips


def segment_stack(tips: np.ndarray) -> BeamLimitingStack:
    """One segment's tungsten MLC in the fan's frame (local = surface-centred)."""
    return BeamLimitingStack(
        frame=BeamFrame(origin=(CENTRE[0], CENTRE[1], -SAD)),
        devices=(
            MLC(
                z_top=MLC_Z[0],
                z_bottom=MLC_Z[1],
                leaf_edges_v=LEAF_EDGES,
                tips_neg=tuple(float(t) for t in tips[:, 0]),
                tips_pos=tuple(float(t) for t in tips[:, 1]),
                tip_radius=8.0,
                material=TUNGSTEN,
                density=19.3,
                focused_sides=True,
            ),
        ),
    )


def project(tips: np.ndarray) -> np.ndarray:
    """Keep tips inside the field and each pair uncrossed (mid-plane coordinates)."""
    limit = 0.5 * FIELD * TO_MID
    tips = np.clip(tips, -limit, limit)
    crossed = tips[..., 0] > tips[..., 1]
    middle = 0.5 * (tips[..., 0] + tips[..., 1])
    tips[..., 0] = np.where(crossed, middle, tips[..., 0])
    tips[..., 1] = np.where(crossed, middle, tips[..., 1])
    return tips


class FanPlan:
    """Forward doses, objective and edge gradients for one fan, all on the device."""

    def __init__(self, engine, xs, beam, structures) -> None:
        self.engine = engine
        self.xs = xs
        self.beam = beam
        self.structures = structures
        self.prescription = 1.0
        self.seed = 1
        self.segments: SegmentedFanSource | None = None

    def _seed(self) -> int:
        self.seed += 1
        return self.seed

    def segment_doses(self, tips: np.ndarray, n_per_segment: int) -> np.ndarray:
        """Per-segment dose per fan history (MeV/g), via the device pre-solve."""
        from pyradmc.backends.warp.presolve import presolve_head_device

        doses = []
        primaries = self._seed()  # one primary sample for every segment of this call
        for s in range(N_SEGMENTS):
            stack = segment_stack(tips[s])
            phsp = presolve_head_device(
                self.beam,
                cross_sections=self.xs,
                n_histories=n_per_segment,
                seed=primaries,
                exit_z=MLC_Z[1] + 1.0,
                stack=stack,
                mode="attenuation",
                device=self.engine.device,
                return_device_source=True,
            )
            result = self.engine.run(
                phsp, n_histories=n_per_segment, n_batches=2, seed=self._seed()
            )
            doses.append(result.dose)
        return np.array(doses)

    def objective(self, dose: np.ndarray) -> tuple[float, np.ndarray]:
        """Loss and dL/dD: PTV to prescription, one-sided OAR and normal-tissue limits."""
        ptv, oar, normal = (self.structures[k] for k in ("ptv", "oar", "normal"))
        rx = self.prescription
        grad = np.zeros_like(dose)
        r_ptv = dose[ptv] - rx
        r_oar = np.maximum(0.0, dose[oar] - 0.4 * rx)
        r_nt = np.maximum(0.0, dose[normal] - 0.6 * rx)
        grad[ptv] = 2.0 * r_ptv / ptv.sum()
        grad[oar] = 2.0 * 2.0 * r_oar / oar.sum()
        grad[normal] = 2.0 * 0.5 * r_nt / normal.sum()
        loss = (r_ptv**2).mean() + 2.0 * (r_oar**2).mean() + 0.5 * (r_nt**2).mean()
        return float(loss) / rx**2, grad

    def tip_gradient(
        self, tips: np.ndarray, weights: np.ndarray, grad_dose: np.ndarray, n_per_edge: int
    ) -> np.ndarray:
        """dL/d(tip) for all 400 edges from one in-kernel contraction, (S, pairs, 2).

        The edges are segment-major, then leaf pair, then side (neg, pos): the
        ``(S, pairs, 2)`` layout of ``tips``. Each iteration re-targets the same fan
        and template through ``with_settings``, so only the tips are new.
        """
        if self.segments is None:
            self.segments = SegmentedFanSource(
                self.beam, segment_stack(tips[0]), self.xs,
                tips_neg=tips[..., 0], tips_pos=tips[..., 1],
            )  # fmt: skip
        self.segments = self.segments.with_settings(tips_neg=tips[..., 0], tips_pos=tips[..., 1])
        result = self.engine.run_beamlet_contraction(
            SegmentedEdgeSource(self.segments),
            grad_dose,
            n_histories_per_beamlet=n_per_edge,
            n_batches=2,
            seed=self._seed(),
        )
        g = result.values * np.repeat(weights, 2 * N_PAIRS)
        return g.reshape(N_SEGMENTS, N_PAIRS, 2)


def optimize(plan: FanPlan, tips, weights, iterations: int, n_fwd: int, n_edge: int, lr: float):
    """Projected Adam on tips (mid-plane cm) and MU weights, step decaying as 1/sqrt(k)."""
    m_t, v_t = np.zeros_like(tips), np.zeros_like(tips)
    m_w, v_w = np.zeros_like(weights), np.zeros_like(weights)
    beta1, beta2, eps = 0.9, 0.999, 1e-12
    history, timing = [], []
    for k in range(1, iterations + 1):
        t0 = time.perf_counter()
        doses = plan.segment_doses(tips, n_fwd)
        t1 = time.perf_counter()
        dose = np.tensordot(weights, doses, axes=1)
        loss, grad_dose = plan.objective(dose)
        history.append((tips.copy(), weights.copy(), loss, dose))
        g_tips = plan.tip_gradient(tips, weights, grad_dose, n_edge)
        g_w = np.array([np.sum(grad_dose * d) for d in doses])
        t2 = time.perf_counter()
        for m, v, g in ((m_t, v_t, g_tips), (m_w, v_w, g_w)):
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
        decay = 1.0 / np.sqrt(k)
        step_t = lr * decay * (m_t / (1 - beta1**k)) / (np.sqrt(v_t / (1 - beta2**k)) + eps)
        step_w = 0.05 * decay * (m_w / (1 - beta1**k)) / (np.sqrt(v_w / (1 - beta2**k)) + eps)
        tips = project(tips - step_t)
        weights = np.maximum(weights * (1.0 - step_w), 0.0)
        timing.append((t1 - t0, t2 - t1))
        print(
            f"  iteration {k:3d}: loss {loss:.4e}   forward {t1 - t0:5.2f} s"
            f"   gradient {t2 - t1:5.2f} s",
            flush=True,
        )
    doses = plan.segment_doses(tips, n_fwd)
    dose = np.tensordot(weights, doses, axes=1)
    history.append((tips.copy(), weights.copy(), plan.objective(dose)[0], dose))
    return history, np.array(timing)


def bev_fluence(tips: np.ndarray, weights: np.ndarray, xs, us: np.ndarray, vs: np.ndarray):
    """MU-weighted narrow-beam transmission at the surface, summed over segments."""
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    directions = np.stack([uu.ravel(), vv.ravel(), np.full(uu.size, SAD)], axis=1)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origins = np.tile([CENTRE[0], CENTRE[1], -SAD], (uu.size, 1))
    mu = xs.mu_over_rho_total(2.0, TUNGSTEN) * 19.3  # display only: mid-spectrum
    total = np.zeros(uu.size)
    for s in range(N_SEGMENTS):
        lengths = segment_stack(tips[s]).path_lengths(origins, directions)[:, 0]
        total += weights[s] * np.exp(-mu * lengths)
    return total.reshape(uu.shape)


def draw_bev(ax, structures, tips, weights, xs, title: str) -> None:
    """Fluence, structure outlines and one segment's leaves at the surface."""
    us = np.linspace(-0.5 * FIELD, 0.5 * FIELD, 200)
    vs = np.linspace(-0.5 * FIELD + 0.01, 0.5 * FIELD - 0.01, 160)
    extent = (-0.5 * FIELD, 0.5 * FIELD, -0.5 * FIELD, 0.5 * FIELD)
    ax.imshow(
        bev_fluence(tips, weights, xs, us, vs).T, origin="lower", extent=extent, cmap="viridis"
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(1.5 * np.cos(theta), 1.5 * np.sin(theta), color="white", lw=1.2)
    for radius in (2.0, 3.5):
        arc = theta[np.abs(np.arctan2(np.sin(theta), np.cos(theta))) > np.pi / 4]
        ax.plot(radius * np.cos(arc), radius * np.sin(arc), color="tab:red", lw=1.2)
    for i in range(N_PAIRS):
        y0, y1 = LEAF_EDGES[i] / TO_MID, LEAF_EDGES[i + 1] / TO_MID
        a, b = tips[SEGMENT_SHOWN, i] / TO_MID
        ax.fill_between([-0.5 * FIELD, a], y0, y1, color="0.75", alpha=0.55, lw=0)
        ax.fill_between([b, 0.5 * FIELD], y0, y1, color="0.75", alpha=0.55, lw=0)
    ax.set(title=title, xlabel="u at the surface (cm)", ylabel="v at the surface (cm)")


def dvh(dose: np.ndarray, mask: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Cumulative dose-volume histogram of ``mask`` at ``levels``."""
    values = dose[mask]
    return np.array([(values >= level).mean() for level in levels])


def render(plan, structures, history, timing, xs, out: Path) -> None:
    """Summary figure and per-iteration GIF."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(range(len(history)), [h[2] for h in history], "o-")
    ax.set(title="(a) objective", xlabel="iteration", ylabel="loss / Rx^2", yscale="log")

    ax = axes[0, 1]
    it = np.arange(1, len(timing) + 1)
    ax.bar(it, timing[:, 0], label="forward (10 segments)")
    ax.bar(it, timing[:, 1], bottom=timing[:, 0], label="gradient (400 edges)")
    ax.set(title="(b) wall time per iteration", xlabel="iteration", ylabel="seconds")
    ax.legend(fontsize=8)

    picks = (0, len(history) // 2, len(history) - 1)
    for ax, k, label in zip((axes[0, 2], axes[1, 0], axes[1, 1]), picks, "cde", strict=True):
        draw_bev(ax, structures, history[k][0], history[k][1], xs, f"({label}) iteration {k}")

    ax = axes[1, 2]
    levels = np.linspace(0.0, 1.4, 141)
    for k, style in ((0, "--"), (len(history) - 1, "-")):
        dose = history[k][3] / plan.prescription
        for name, color in (("ptv", "tab:red"), ("oar", "tab:blue")):
            ax.plot(
                levels,
                dvh(dose, structures[name], levels),
                style,
                color=color,
                label=f"{name.upper()} it {k}",
            )
    ax.set(
        title="(f) DVH, initial (dashed) and final", xlabel="dose / Rx", ylabel="volume fraction"
    )
    ax.legend(fontsize=8)
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print(f"saved {out.with_suffix('.png')}")

    anim_fig, anim_ax = plt.subplots(figsize=(6, 5))

    def frame(k: int) -> None:
        anim_ax.clear()
        tips, weights, loss, _ = history[k]
        draw_bev(anim_ax, structures, tips, weights, xs, f"iteration {k}, loss {loss:.3e}")

    FuncAnimation(anim_fig, frame, frames=len(history)).save(
        out.with_suffix(".gif"), writer=PillowWriter(fps=4)
    )
    print(f"saved {out.with_suffix('.gif')}")


def main() -> None:
    """Check the forward normalization, optimize, and render."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--forward", type=int, default=400_000, help="histories per segment")
    parser.add_argument("--per-edge", type=int, default=2_000, help="gradient histories per edge")
    parser.add_argument("--lr", type=float, default=0.03, help="Adam step on tips (mid-plane cm)")
    args = parser.parse_args()

    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections

    grid = make_grid()
    structures = make_structures(grid)
    print("compiling the tabulated table (EPICS cache/download) ...")
    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=7.0,
    )
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
    beam = make_beam(ali_rogers_mv("varian-6mv"))
    plan = FanPlan(engine, xs, beam, structures)
    rng = np.random.default_rng(7)
    tips = project(initial_tips(rng))
    weights = rng.uniform(0.5, 1.5, N_SEGMENTS)

    doses = plan.segment_doses(tips, 2_000_000)
    plan.prescription = 1.1 * float(np.tensordot(weights, doses, axes=1)[structures["ptv"]].mean())
    print(f"-- Monte Carlo direct aperture optimization: {2 * N_PAIRS * N_SEGMENTS} leaf edges --")
    history, timing = optimize(
        plan, tips, weights, args.iterations, args.forward, args.per_edge, args.lr
    )
    print(
        f"median per iteration: forward {np.median(timing[:, 0]):.2f} s, "
        f"gradient {np.median(timing[:, 1]):.2f} s"
    )
    render(plan, structures, history, timing, xs, Path(__file__).with_suffix(""))


if __name__ == "__main__":
    main()
