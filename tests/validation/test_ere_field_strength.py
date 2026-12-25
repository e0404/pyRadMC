"""Exit-side electron return effect against Raaijmakers et al. 2008: the first literature gate.

Raaijmakers, Raaymakers & Lagendijk (2008, PMB 53, 909, doi:10.1088/0031-9155/53/4/006,
sec. 3.1) irradiated a 20 x 20 x 8 cm3 water phantom with a non-divergent 10 x 10 cm2
6 MV beam in a transverse field of 0.2, 0.75, 1.5 and 3 T (Geant4 8.2, 0.5 mm scoring)
and reported, relative to the field-free dose maximum:

- the maximum ERE dose increase at the exit: **40, 52, 42 and 25 %** — largest at 0.75 T
  and *falling* above it, because the compressed in-water kernel feeds the exit face
  from a smaller volume; and as large at low field as at 1.5 T for a broad field,
  because every exiting electron below a few MeV returns whatever the radius;
- the lateral "ERE shift" of the 20 % point of the exit profile toward the Lorentz
  side: **17.5, 9.5 and 4 mm** at 0.75, 1.5 and 3 T (beyond 5 cm at 0.2 T);
- the build-up depth: 17, 17, 15, 12 and 7 mm at 0, 0.2, 0.75, 1.5 and 3 T.

Measured here 2026-10-18 with the Ali-Rogers Varian 6 MV spectrum (theirs: an Elekta SL
head simulation) on the same phantom with air below it inside the grid: central-axis
excess in the last 0.5 mm of 0.42 / 0.63 / 0.50 / 0.29 at 0.2 / 0.75 / 1.5 / 3 T, i.e.
within 5-20 % of theirs with the same field-strength ratios (0.79 and 0.58 for
1.5 / 0.75 T and 3 / 1.5 T against their 0.81 and 0.60); shifts of 15 / 7.5 / 2.5 mm
(2.5 mm lateral bins); build-up 15.8 / 14.8 / 12.2 / 12.2 mm at 0 / 0.75 / 1.5 / 3 T.
In that historical measurement, the 3 T build-up (theirs 7 mm) was off by more than the gate; it is
outside the MR-linac range and recorded as a caveat in docs/validation.md.

Gates are deliberately loose — a different spectrum, code and scoring — but tight
enough that a lost factor in the gyroradius, the returned energy or its lateral
displacement fails them: the excess within 30 % of the paper at 0.75, 1.5 and 3 T, the
ordering 0.75 > 1.5 > 3 T, the shifts within 4 mm, and the 1.5 T build-up within 2 mm.
CUDA only. Exit-dose and lateral-shift gates use four fields of 4e7 histories.
The calibrated build-up gate uses two separate 4e7-history fields per attempt,
with at most two predeclared attempts; it does not pool histories across attempts.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import pytest

from pyradmc import AIR, WATER, MagneticField
from pyradmc.geometry.exterior import EXTERIOR_AUTO
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import SpectralBeamSource
from pyradmc.geometry.spectrum import ali_rogers_mv
from tests.buildup import buildup_batch_seeds, buildup_boundary_slopes, buildup_peak_difference
from tests.conftest import SEED, calibrated_retry

if TYPE_CHECKING:
    from pyradmc.backends.warp.engine import WarpEngine

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.validation, pytest.mark.warp, pytest.mark.gpu]

PAPER_EXCESS = {0.75: 0.52, 1.5: 0.42, 3.0: 0.25}  # (D_B - D_0) / dmax_0, last 0.5 mm
PAPER_SHIFT_MM = {0.75: 17.5, 1.5: 9.5, 3.0: 4.0}
PAPER_BUILDUP_MM = {1.5: 12.0}
EXCESS_TOLERANCE = 0.30  # relative
SHIFT_TOLERANCE_MM = 4.0
BUILDUP_TOLERANCE_MM = 2.0
N_HISTORIES = 40_000_000

DXY, DZ = 0.25, 0.05
NXY, NZ = 80, 280  # 20 cm lateral; 8 cm water over 6 cm of air, all inside the field
WATER_CM = 8.0


def _phantom() -> VoxelGrid:
    shape = (NXY, NXY, NZ)
    zc = (np.arange(NZ) + 0.5) * DZ
    density = np.ones(shape)
    material = np.full(shape, WATER, dtype=np.int32)
    density[:, :, zc >= WATER_CM] = 1.205e-3
    material[:, :, zc >= WATER_CM] = AIR
    return VoxelGrid(shape=shape, spacing=(DXY, DXY, DZ), density=density, material=material)


@pytest.fixture(scope="module", params=[None, EXTERIOR_AUTO], ids=["current", "default"])
def exit_curves(request):
    """Central-axis depth dose and exit-face lateral profile per field strength, per path.

    The air behind the water reaches the grid boundary, so the shipped default steps through
    it on the long-step path. The paper's numbers are held on both paths, unchanged.
    """
    if not wp.is_cuda_available():
        pytest.skip("four 4e7-history fields; CUDA only")
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated import build
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections

    try:
        epdl = build.download_library("epdl", None)
        eedl = build.download_library("eedl", None)
    except Exception as exc:  # pragma: no cover - network / cache dependent
        pytest.skip(f"EPICS libraries unavailable: {exc}")
    data = compile_materials(
        epdl.read_text(encoding="latin-1"), eedl.read_text(encoding="latin-1"), e_max=8.0
    )
    grid = _phantom()
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    half = 0.5 * NXY * DXY
    # A 1000 cm focal distance: 0.4 % divergence over the phantom (the paper's beam is
    # non-divergent); a farther focal point is a float32 hazard for the aperture.
    source = SpectralBeamSource(
        ali_rogers_mv("varian-6mv"),
        focal_point=(half, half, -1000.0),
        center=(half, half, 0.0),
        width_u=10.0,
        width_v=10.0,
    )
    zc = (np.arange(NZ) + 0.5) * DZ
    yc = (np.arange(NXY) + 0.5) * DXY - half
    water = zc < WATER_CM
    exit_band = water & (zc >= WATER_CM - 0.2)
    core = slice(NXY // 2 - 2, NXY // 2 + 2)  # central 1 cm
    curves = {}
    for b in (0.0, 0.75, 1.5, 3.0):
        field = None if b == 0.0 else MagneticField.uniform((b, 0.0, 0.0))
        air = request.param
        if field is None or air is None:
            engine = WarpEngine(
                grid=grid,
                cross_sections=xs,
                device="cuda:0",
                magnetic_field=field,
                exterior_air=air,
            )
        else:
            with pytest.warns(UserWarning, match="exterior-air"):
                engine = WarpEngine(
                    grid=grid,
                    cross_sections=xs,
                    device="cuda:0",
                    magnetic_field=field,
                    exterior_air=air,
                )
        result = engine.run(source, n_histories=N_HISTORIES, n_batches=10, seed=SEED)
        axis = result.dose[core, core, :].mean(axis=(0, 1))
        exit_profile = result.dose[core, :, exit_band].mean(axis=(0, 2))
        curves[b] = (axis, exit_profile)
    return zc, yc, water, curves


def _excess_last_half_mm(curves, water, b: float) -> float:
    axis0 = curves[0.0][0]
    dmax0 = axis0[water].max()
    return float((curves[b][0][water][-1] - axis0[water][-1]) / dmax0)


def test_exit_ere_excess_matches_raaijmakers_2008(exit_curves) -> None:
    _zc, _yc, water, curves = exit_curves
    excess = {b: _excess_last_half_mm(curves, water, b) for b in PAPER_EXCESS}
    for b, paper in PAPER_EXCESS.items():
        assert abs(excess[b] / paper - 1.0) < EXCESS_TOLERANCE, (
            f"B={b} T: exit ERE excess {excess[b]:.3f} dmax0 vs paper {paper:.2f}"
        )
    assert excess[0.75] > excess[1.5] > excess[3.0], f"ordering: {excess}"


def test_exit_ere_lateral_shift_matches_raaijmakers_2008(exit_curves) -> None:
    _zc, yc, _water, curves = exit_curves
    exit0 = curves[0.0][1]
    level = 0.2 * exit0.max()
    y20_0 = yc[np.flatnonzero(exit0 >= level)[0]]
    for b, paper in PAPER_SHIFT_MM.items():
        y20 = yc[np.flatnonzero(curves[b][1] >= level)[0]]
        shift = 10.0 * (y20_0 - y20)  # toward -y, the Lorentz side
        assert abs(shift - paper) < SHIFT_TOLERANCE_MM, (
            f"B={b} T: ERE 20 % shift {shift:.1f} mm vs paper {paper:.1f} mm"
        )


@pytest.fixture(scope="module", params=[None, EXTERIOR_AUTO], ids=["current", "default"])
def buildup_engines(request: pytest.FixtureRequest) -> Iterator[tuple[WarpEngine, WarpEngine]]:
    """Same phantom and histories, with independent batches for spatial covariance.

    The exit-dose and lateral-shift fixtures above retain their original streams.
    This fixture changes only the build-up measurement; it does not pool its
    histories with those used by the other gates.
    """
    if not wp.is_cuda_available():
        pytest.skip("CUDA required for the fixed build-up calibration")
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated import build
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections

    epdl, eedl = build.library_path("epdl", None), build.library_path("eedl", None)
    if not (epdl.is_file() and eedl.is_file()):
        pytest.skip("EPICS libraries not cached")
    data = compile_materials(
        epdl.read_text(encoding="latin-1"), eedl.read_text(encoding="latin-1"), e_max=8.0
    )
    grid = _phantom()
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    zero = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0", exterior_air=request.param)
    field = MagneticField.uniform((1.5, 0.0, 0.0))
    if request.param is None:
        magnetic = WarpEngine(
            grid=grid, cross_sections=xs, device="cuda:0", magnetic_field=field, exterior_air=None
        )
    else:
        with pytest.warns(UserWarning, match="exterior-air"):
            magnetic = WarpEngine(
                grid=grid,
                cross_sections=xs,
                device="cuda:0",
                magnetic_field=field,
                exterior_air=request.param,
            )
    yield zero, magnetic
    zero.release_device_memory()
    magnetic.release_device_memory()


@calibrated_retry(per_run_rate=0.08, retries=1)
def test_build_up_depth_shrinks_as_in_raaijmakers_2008(
    buildup_engines: tuple[WarpEngine, WarpEngine], *, attempt_seed: int
) -> None:
    """Calibrated derivative bracket, unchanged 2 mm physical bounds.

    The old central-1-cm argmax crossed the absolute gate in 51/100 baseline
    and 54/100 A+B runs. A fixed-window peak fit was rejected for hiding
    injected shifts. The replacement averages the central 6 cm, checks rising
    dose at 10 mm and falling dose at 14 mm with a local cubic (2 mm bandwidth),
    and retains the original smoothed-argmax ordering against zero field.
    It assumes the locally unimodal curve of this water benchmark.

    Calibration 2026-12-11: 100 independent 40M-history replicates per path,
    each ten 4M-history batches. The slope sigma / seed-scan comparison agrees
    within 4%; Student intervals about the empirical means cover 95-98%.
    Independent batch regrouping to this test's streams gives 2/100 joint
    rejections on each path. Resampling 1000 measured batches 10000 times gives
    joint rejection rates 0.0235 on the unchanged profile and 0.0733 on the
    development waveform centered at 12 mm. Register 0.08 conservatively:
    two independent attempts give an estimated effective rate of 0.0064.

    Injection labels are nominal translations of the development waveform;
    its sampled noiseless peak is 0.25 mm shallower on the 0.5 mm grid.
    Measured per-attempt power for nominal -5/+5 mm peak shifts is
    0.9965/1.0 (two attempts: 0.993/1.0); for -4/+4 mm it is 0.975/1.0
    (0.951/1.0). Smaller shifts are harder: -3 mm falls from 0.807 to
    0.652, and -2.5 mm from 0.590 to 0.349. These are conditional waveform
    calibrations, not a uniform false-alarm guarantee throughout the allowed
    interval or a claim of 2 mm detection resolution. The 13 mm in-bound
    injected waveform rejects about 0.306 per attempt. Recalibrate when the
    mean curve or geometry changes; do not extend retries to hide a bias.

    Each attempt keeps 40M histories per field. Adjacent retry seeds differ
    by 104729, while batches differ by 100*104729, so attempts share no stream.
    No uncertainty allowance is added to either physical depth boundary.
    See docs/decisions.md, "Magnetic build-up gate calibration, 2026-12-11".
    """
    from scipy import stats

    half = 0.5 * NXY * DXY
    source = SpectralBeamSource(
        ali_rogers_mv("varian-6mv"),
        focal_point=(half, half, -1000.0),
        center=(half, half, 0.0),
        width_u=10.0,
        width_v=10.0,
    )
    core = slice(NXY // 2 - 12, NXY // 2 + 12)  # central 6 cm, 2 cm field margin
    profiles = []
    seeds = buildup_batch_seeds(attempt_seed)
    for engine in buildup_engines:
        batches = []
        for seed in seeds:
            result = engine.run(
                source, n_histories=N_HISTORIES // len(seeds), n_batches=1, seed=seed
            )
            batches.append(result.dose[core, core, :].mean(axis=(0, 1)))
        profiles.append(np.asarray(batches))
    z_mm = 10.0 * (np.arange(NZ) + 0.5) * DZ
    target = PAPER_BUILDUP_MM[1.5]
    limits = (target - BUILDUP_TOLERANCE_MM, target + BUILDUP_TOLERANCE_MM)
    slopes = buildup_boundary_slopes(z_mm, profiles[1], limits)
    ordering = buildup_peak_difference(z_mm, profiles[0], profiles[1])
    standardized = np.divide(
        slopes.mean,
        slopes.sigma,
        out=np.copysign(np.full(2, np.inf), slopes.mean),
        where=slopes.sigma > 0.0,
    )
    p_rising = float(stats.t.sf(standardized[0], len(seeds) - 1))
    p_falling = float(stats.t.cdf(standardized[1], len(seeds) - 1))
    dmax = float(profiles[1].mean(axis=0).max())
    mean, sigma = 100.0 * slopes.mean / dmax, 100.0 * slopes.sigma / dmax
    detail = (
        f"slopes at {limits} mm: {mean} +/- {sigma} %Dmax/mm; "
        f"one-sided flat-slope p-values rising={p_rising:.4g}, falling={p_falling:.4g}; "
        f"smoothed peaks {ordering.first_mm:.2f} -> {ordering.second_mm:.2f} mm, "
        f"paired bootstrap SD of difference {ordering.sigma_mm:.3f} mm"
    )
    print(detail)
    assert ordering.difference_mm > 0.0, detail
    assert slopes.mean[0] > 0.0 > slopes.mean[1], detail
