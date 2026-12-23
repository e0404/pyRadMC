"""Photon transport with Woodcock tracking.

One photon at a time: this loop serves the reference backend and is the behavioural
specification the Warp kernels mirror. Sampling lives in :mod:`pyradmc.physics`;
data access goes through :class:`pyradmc.data.interface.CrossSectionSource`; this
module only sequences them.

Tracking is Woodcock (delta) tracking: free paths are sampled with the majorant
cross-section and interactions are accepted with probability mu_real / mu_majorant,
so voxel boundaries never need to be ray-traced. Woodcock et al. (1965), ANL-7050.

Interactions hand their charged secondaries to the caller through ``spawn`` when
electron transport is on; with it off, the electron energy is deposited at
the interaction voxel — the KERMA approximation, kept as an explicit option
for photon-only physics tests (docs/decisions.md).

Stated approximations, named here because this is where they are implemented:

- **No fluorescence**: the photoelectric event hands the full photon energy to the
  photoelectron (or the voxel); characteristic x-rays (< 1 keV in water) are not
  emitted. The photoelectron is emitted **forward** (maintainer-approved; the Sauter
  distribution is strongly forward at these energies anyway).
- **Pair production**, in one of two models (:mod:`pyradmc.physics_options`),
  both on the same pair cross-section:

  - ``"uniform-split"``: the kinetic energy is **split uniformly** between the
    electron and the positron (maintainer-approved), both emitted **forward**.
    An explicit choice since 2026-12-23.
  - ``"bethe-heitler"``, what ``"auto"`` selects
    (see :mod:`pyradmc.physics.pair`): the split follows the
    screened Bethe-Heitler sharing (uniform below 2 MeV; EGS4 effective-Z mixture
    rule; Coulomb correction at and above 50 MeV only), and each lepton takes the
    leading-order polar angle for its own energy. Approximate, and named here:
    the two polar angles and the two azimuths are **independent** (the nucleus
    takes the recoil, which is not modelled, so the pair conserves energy but
    not the photon's momentum), and **triplet production is not distinguished**
    (the source's pair channel is the sum; an event in the field of an electron
    is sampled as one in the field of the nucleus).

  A lepton born at or below ECUT deposits where the pair is made, and such a
  positron annihilates there at rest
  (see :mod:`pyradmc.transport.particles`), under either model.
- **No photonuclear absorption**: a photon interacts only with the atom's electrons
  and its Coulomb field. The neglected share of the dose is estimated below 0.1 % in a
  VHEE beam in tissue (AGENTS.md section 8, where the estimate is derived).
- **No Rayleigh by default** is a property of the *data*, not of this loop: the loop
  is channel-complete (AGENTS.md 2.10) and samples the coherent channel whenever the
  data source reports it nonzero (see :mod:`pyradmc.physics.rayleigh` for the angular
  model). The analytic source keeps the coherent column at zero.

Photons at or below ``pcut`` deposit their energy locally and terminate.

**Air outside the grid** (``air_gap="transport"``, :mod:`pyradmc.physics_options`):
with an :class:`~pyradmc.geometry.air_gap.AirGap` a photon is tracked through the
air box with the same interactions as in a voxel, in a homogeneous medium of the
air's material and density. The air is one region, not voxels, so it is tracked
*analogically*: a free path sampled from the air's own total cross-section is set
against the distance to the end of the region
(:func:`~pyradmc.geometry.air_gap.air_region_distance`), and a photon that reaches
it is carried across the face by
:data:`~pyradmc.transport.electron.BOUNDARY_NUDGE_CM` along the face normal, into
the grid or out of the world. A Woodcock flight that leaves the grid restarts from
the grid's surface: the free path is memoryless, so dropping its part beyond the
surface is exact. Energy left in the air (a charged secondary at or below ECUT, a
photon at or below PCUT) is booked as escaped, like a photon leaving the box.
Under ``"vacuum"`` and ``"analytic"`` the air is vacuum to a photon.

**Variance reduction** (one configuration, AGENTS.md 2.10):

- *Russian roulette, always on.* A Compton-scattered photon dropping
  below ``PHOTON_ROULETTE_MEV`` plays Russian roulette
  (:mod:`pyradmc.physics.roulette`) while its weight's magnitude is under
  ``PHOTON_ROULETTE_WEIGHT_CAP``. The game is exactly fair, and its
  weight-energy change is booked through the escaped-energy ledger, so the
  per-run energy balance stays exact. Instrument: zero the threshold constant.
- *Compton splitting, shipped off.* The mechanism is here but
  ``PHOTON_SPLIT_N`` ships at 1 (analog: a primary Comptons into one full-weight
  copy) — the efficiency measurement found it does not earn its keep for
  the analytic-water Dij and does not help the low-dose tail (see the constant's
  docstring). For ``N > 1`` a **primary** photon's first Compton samples the
  final state N times, each copy weighted ``1/N`` and energy-conserving per
  realization; only the primary splits, so the population is bounded and the
  roulette culls the degraded copies. The FOM was re-measured on a
  phase-space source and it is still < 1 (see the constant's docstring), so it
  stays off; the N > 1 path remains test-pinned with N = 2 as the instrument.
"""

from __future__ import annotations

import math

from pyradmc import (
    ELECTRON_MASS_MEV,
    PHOTON_ROULETTE_MEV,
    PHOTON_ROULETTE_SURVIVAL,
    PHOTON_ROULETTE_WEIGHT_CAP,
    PHOTON_SPLIT_N,
)
from pyradmc.data.interface import CrossSectionSource, PhotonProcess
from pyradmc.geometry.air_gap import AirGap, box_exit_axis, box_exit_distance
from pyradmc.geometry.grid import VoxelGrid, nudge_across_face, slab_entry_distance
from pyradmc.physics.channel import select_photon_process
from pyradmc.physics.compton import (
    compton_cos_theta,
    compton_electron_cos_theta,
    sample_compton_energy_ratio,
)
from pyradmc.physics.direction import rotate_direction, rotate_direction_one_minus_cos
from pyradmc.physics.pair import (
    sample_pair_electron_energy,
    sample_pair_one_minus_cos_theta,
)
from pyradmc.physics.path import sample_path_length
from pyradmc.physics.roulette import roulette_weight
from pyradmc.physics_options import CLINICAL_PHYSICS, ResolvedPhysics, require_implemented
from pyradmc.rng import RNGState, uniform
from pyradmc.transport.air import AirLedger
from pyradmc.transport.electron import AIR_GAP_MODELS, BOUNDARY_NUDGE_CM
from pyradmc.transport.particles import (
    ELECTRON,
    PHOTON,
    POSITRON,
    DepositFn,
    DepositWeightFn,
    SpawnFn,
    StackEntry,
    annihilate_at_rest,
    unit_weight,
)

__all__ = ["PAIR_MODELS", "DepositFn", "photon_steps", "transport_photon"]

# Nudge past the grid surface after the vacuum flight, so the entry position is
# strictly inside under the half-open convention. 1e-9 cm is float-noise relative to
# any voxel this engine will see, and vastly below a photon mean free path.
_ENTRY_NUDGE_CM = 1.0e-9

# Relative headroom for the majorant sanity check. The majorant must bound the real
# cross-section exactly; the epsilon only forgives float evaluation-order noise.
_MAJORANT_TOLERANCE = 1.0e-9

PAIR_MODELS: tuple[str, ...] = ("uniform-split", "bethe-heitler")
"""The pair models :func:`photon_steps` implements.

Must equal the registered set (``PHYSICS_MODELS["pair"].models``; test-pinned). A
model is implemented at the pair branch of :func:`photon_steps`, the site marked
"pair model dispatch", where the energy split and the lepton directions are
sampled, and named here.
"""


def photon_steps(
    energy: float,
    weight: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    grid: VoxelGrid,
    cross_sections: CrossSectionSource,
    rng_state: RNGState,
    deposit: DepositFn,
    spawn: SpawnFn,
    pcut: float,
    ecut: float,
    transport_electrons: bool,
    is_primary: bool,
    deposit_weight: DepositWeightFn = unit_weight,
    physics: ResolvedPhysics = CLINICAL_PHYSICS,
    air_gap: AirGap | None = None,
) -> float:
    """Transport one photon; secondaries go to ``spawn``. Returns removed energy.

    With ``transport_electrons`` false, charged secondaries deposit locally (KERMA);
    annihilation photons are spawned in either mode. Charged secondaries at or below
    ``ecut`` deposit locally in either mode (production threshold).

    ``is_primary`` marks a source photon, the only one that splits at its first
    Compton scatter (module docstring). Every spawned photon — scattered copy,
    bremsstrahlung, annihilation — is non-primary, so the caller passes True only
    for the source photon of a history and False for everything popped from the
    stack. A scattered copy that survives to keep travelling is spawned as a
    non-primary track rather than continued in-loop, so this call returns after a
    Compton scatter; for the unsplit case (``PHOTON_SPLIT_N`` == 1 or a
    non-primary photon) that is bit-for-bit the same transport as continuing the
    single scattered photon here, only reordered onto the stack.

    ``weight`` scales every deposit and every ledger entry. The return value is the
    weight-energy removed from the transported population without being deposited:
    physical escape plus the net effect of Russian roulette (a killed photon's
    weight-energy enters positively, a survivor's boost negatively, so the game
    leaves the per-run balance exact and the expectation unchanged).

    ``deposit_weight`` is the scoring-output weight (dose-to-water SPR; the
    default books dose-to-medium): every local deposit passes both the physical
    amount and ``deposit_weight(E, material) * amount`` to the scorer, evaluated
    at the deposited particle's energy in the interaction voxel's material.

    ``physics`` carries the run's resolved models
    (:class:`~pyradmc.physics_options.ResolvedPhysics`). This loop reads
    ``physics.pair``, at the pair branch; see :data:`PAIR_MODELS`; and
    ``physics.air_gap``: under ``"transport"`` the photon is tracked through the
    air of ``air_gap`` too (module docstring), and every local deposit made there
    is booked as escaped. Under the other models ``air_gap`` is not read.
    """
    where = "the reference photon loop"
    require_implemented("pair", physics.pair, PAIR_MODELS, where)
    require_implemented("air_gap", physics.air_gap, AIR_GAP_MODELS, where)
    bethe_heitler_pair = physics.pair == "bethe-heitler"
    # The air the photon is tracked through, or None: vacuum outside the grid (the
    # "analytic" crossing moves charged particles only).
    air: AirGap | None = None
    if physics.air_gap == "transport":
        if air_gap is None:
            raise ValueError('air_gap="transport" needs the engine\'s AirGap')
        air = air_gap
    escaped = 0.0
    # Local deposits of an interaction in the air: escaped, returned with ``escaped``.
    air_lost = AirLedger()
    e = energy
    w = weight

    if air is None:
        # Fly through the vacuum outside the grid, if born there.
        if not grid.contains(x, y, z):
            t = grid.distance_to_entry(x, y, z, ux, uy, uz)
            if math.isinf(t):
                return w * e
            t += _ENTRY_NUDGE_CM
            x += t * ux
            y += t * uy
            z += t * uz
            if not grid.contains(x, y, z):  # grazing-corner numerics
                return w * e
    elif not air.contains(x, y, z):
        # Fly through the vacuum outside the air box, if born there.
        t = slab_entry_distance(x, y, z, ux, uy, uz, *air.lower, *air.upper)
        if math.isinf(t):
            return w * e
        t += _ENTRY_NUDGE_CM
        x += t * ux
        y += t * uy
        z += t * uz
        if not air.contains(x, y, z):  # grazing-corner numerics
            return w * e

    while True:
        if air is not None and not grid.contains(x, y, z):
            # In the air: analog tracking in the one homogeneous region. The free
            # path competes with the end of the region; reaching it first, the photon
            # is carried across the face (into the grid, or out of the world) and
            # its next flight is sampled afresh there: memoryless.
            rho = air.density
            material = air.material
            mu_compton = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.COMPTON)
            mu_photo = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.PHOTOELECTRIC)
            mu_pair = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.PAIR)
            mu_rayleigh = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.RAYLEIGH)
            mu_real = mu_compton + mu_photo + mu_pair + mu_rayleigh
            step = sample_path_length(mu_real, rng_state) if mu_real > 0.0 else math.inf
            t_region, axis = air.region_step(grid, x, y, z, ux, uy, uz)
            if step >= t_region:
                dx, dy, dz = nudge_across_face(axis, ux, uy, uz, BOUNDARY_NUDGE_CM)
                x += t_region * ux + dx
                y += t_region * uy + dy
                z += t_region * uz + dz
                if not air.contains(x, y, z):
                    return escaped + w * e
                continue
            x += step * ux
            y += step * uy
            z += step * uz
            sink: DepositFn = air_lost
        else:
            mu_majorant = cross_sections.majorant(e)
            step = sample_path_length(mu_majorant, rng_state)
            x_start, y_start, z_start = x, y, z
            x += step * ux
            y += step * uy
            z += step * uz
            if not grid.contains(x, y, z):
                if air is None:
                    return escaped + w * e
                # Out of the grid into the air: restart from the grid's surface (the
                # flight beyond it was never taken; the free path is memoryless).
                lo, hi = grid.origin, grid.upper_corner
                t_exit = box_exit_distance(x_start, y_start, z_start, ux, uy, uz, *lo, *hi)
                axis = box_exit_axis(x_start, y_start, z_start, ux, uy, uz, *lo, *hi)
                dx, dy, dz = nudge_across_face(axis, ux, uy, uz, BOUNDARY_NUDGE_CM)
                x = x_start + t_exit * ux + dx
                y = y_start + t_exit * uy + dy
                z = z_start + t_exit * uz + dz
                if not air.contains(x, y, z):
                    return escaped + w * e
                continue

            ix, iy, iz = grid.voxel_index(x, y, z)
            rho = float(grid.density[ix, iy, iz])
            material = int(grid.material[ix, iy, iz])
            mu_compton = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.COMPTON)
            mu_photo = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.PHOTOELECTRIC)
            mu_pair = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.PAIR)
            mu_rayleigh = rho * cross_sections.mu_over_rho(e, material, PhotonProcess.RAYLEIGH)
            mu_real = mu_compton + mu_photo + mu_pair + mu_rayleigh
            if mu_real > mu_majorant * (1.0 + _MAJORANT_TOLERANCE):
                raise RuntimeError(
                    f"Woodcock majorant violated: mu_real={mu_real:.6e} > "
                    f"majorant={mu_majorant:.6e} 1/cm at E={e:.4f} MeV, "
                    f"voxel ({ix}, {iy}, {iz}). The geometry contains material or "
                    "density the majorant declaration did not cover."
                )

            # Delta (fictitious) scattering: no interaction, keep flying.
            if uniform(rng_state) * mu_majorant >= mu_real:
                continue
            sink = deposit

        process = select_photon_process(mu_compton, mu_photo, mu_pair, mu_rayleigh, rng_state)

        if process == PhotonProcess.RAYLEIGH:
            # Coherent: direction changes, energy does not. The source picks the angular
            # model — Thomson for the analytic (zero-coherent) source, atomic form
            # factors for the tabulated one; see CrossSectionSource.sample_coherent_cos_theta.
            cos_coherent = cross_sections.sample_coherent_cos_theta(e, material, rng_state)
            phi = 2.0 * math.pi * uniform(rng_state)
            ux, uy, uz = rotate_direction(ux, uy, uz, cos_coherent, phi)
        elif process == PhotonProcess.COMPTON:
            # Compton splitting: a primary samples N independent final states,
            # each copy weighted w/N; a non-primary photon takes one. Every
            # surviving scattered copy is spawned as a non-primary track and the
            # loop returns — the primary's job ends at its first Compton. Each
            # copy conserves energy exactly (scattered + recoil = e), so the
            # split leaves the per-run balance exact (module docstring).
            n_split = PHOTON_SPLIT_N if is_primary else 1
            split_w = w / float(n_split)
            for _ in range(n_split):
                ratio = sample_compton_energy_ratio(e, rng_state)
                recoil = e * (1.0 - ratio)
                phi = 2.0 * math.pi * uniform(rng_state)
                if transport_electrons and recoil > ecut:
                    cos_electron = compton_electron_cos_theta(e, ratio)
                    edir = rotate_direction(ux, uy, uz, cos_electron, phi + math.pi)
                    spawn((ELECTRON, recoil, split_w, x, y, z, *edir))
                else:
                    amount = split_w * recoil
                    sink(x, y, z, amount, deposit_weight(recoil, material) * amount)
                cos_gamma = compton_cos_theta(e, ratio)
                gx, gy, gz = rotate_direction(ux, uy, uz, cos_gamma, phi)
                e_scatter = e * ratio
                if e_scatter <= pcut:
                    amount = split_w * e_scatter
                    sink(x, y, z, amount, deposit_weight(e_scatter, material) * amount)
                    continue
                copy_w = split_w
                if e_scatter < PHOTON_ROULETTE_MEV and abs(copy_w) < PHOTON_ROULETTE_WEIGHT_CAP:
                    # Roulette the softened copy; the ledger entry keeps the
                    # run's energy balance exact (module docstring).
                    new_w = roulette_weight(copy_w, PHOTON_ROULETTE_SURVIVAL, rng_state)
                    escaped += (copy_w - new_w) * e_scatter
                    if new_w == 0.0:
                        continue
                    copy_w = new_w
                spawn((PHOTON, e_scatter, copy_w, x, y, z, gx, gy, gz))
            return escaped + air_lost.energy
        elif process == PhotonProcess.PHOTOELECTRIC:
            if transport_electrons and e > ecut:
                spawn((ELECTRON, e, w, x, y, z, ux, uy, uz))  # forward, no fluorescence
            else:
                sink(x, y, z, w * e, deposit_weight(e, material) * w * e)
            return escaped + air_lost.energy
        else:  # pair production
            kinetic = e - 2.0 * ELECTRON_MASS_MEV
            if transport_electrons:
                # Pair model dispatch (physics.pair): the electron's share of the
                # kinetic energy and the two directions. The positron takes the
                # rest, so the pair carries exactly ``kinetic`` under either model.
                if bethe_heitler_pair:
                    # "bethe-heitler": screened Bethe-Heitler sharing for this
                    # voxel's material; each transported lepton then draws its own
                    # polar angle at its own energy and its own azimuth (the
                    # leptons are independent: a stated approximation, see the
                    # module docstring). A lepton that will not be transported
                    # draws no direction.
                    share_electron = sample_pair_electron_energy(
                        e, *cross_sections.pair_screening(material), rng_state
                    )
                    share_positron = kinetic - share_electron
                else:
                    # "uniform-split": one uniform for the share, both forward.
                    fraction = uniform(rng_state)  # uniform split, stated approximation
                    share_electron = fraction * kinetic
                    share_positron = (1.0 - fraction) * kinetic
                for kind, share in (
                    (ELECTRON, share_electron),
                    (POSITRON, share_positron),
                ):
                    if share > ecut:
                        if bethe_heitler_pair:
                            # The angle travels as 1 - cos(theta): a single-
                            # precision cosine cannot hold an angle of order
                            # 1/gamma, and the kernels mirror this statement.
                            one_minus_cos = sample_pair_one_minus_cos_theta(share, rng_state)
                            phi = 2.0 * math.pi * uniform(rng_state)
                            lepton_dir = rotate_direction_one_minus_cos(
                                ux, uy, uz, one_minus_cos, phi
                            )
                            spawn((kind, share, w, x, y, z, *lepton_dir))
                        else:
                            spawn((kind, share, w, x, y, z, ux, uy, uz))  # forward
                    else:
                        sink(x, y, z, w * share, deposit_weight(share, material) * w * share)
                        if kind == POSITRON:
                            annihilate_at_rest(
                                x,
                                y,
                                z,
                                rng_state,
                                sink,
                                spawn,
                                pcut,
                                w,
                                deposit_weight(ELECTRON_MASS_MEV, material),
                            )
            else:
                sink(x, y, z, w * kinetic, deposit_weight(kinetic, material) * w * kinetic)
                annihilate_at_rest(
                    x,
                    y,
                    z,
                    rng_state,
                    sink,
                    spawn,
                    pcut,
                    w,
                    deposit_weight(ELECTRON_MASS_MEV, material),
                )
            return escaped + air_lost.energy


def transport_photon(
    energy: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    grid: VoxelGrid,
    cross_sections: CrossSectionSource,
    rng_state: RNGState,
    deposit: DepositFn,
    pcut: float,
) -> float:
    """Transport one photon history in KERMA mode.

    Electron energy deposits at the interaction voxel; annihilation photons are
    followed. Kept as the photon-only entry point for attenuation and scatter tests,
    where local deposition *is* the observable being tested. Full histories with
    electron transport go through :func:`pyradmc.transport.history.transport_history`.
    """
    stack: list[StackEntry] = []
    escaped = photon_steps(
        energy,
        1.0,
        x,
        y,
        z,
        ux,
        uy,
        uz,
        grid,
        cross_sections,
        rng_state,
        deposit,
        stack.append,
        pcut,
        ecut=math.inf,  # unused in KERMA mode: every charged secondary deposits
        transport_electrons=False,
        is_primary=True,  # the source photon, the only one that may split
    )
    while stack:
        kind, e, w, px, py, pz, dx, dy, dz = stack.pop()
        assert kind == PHOTON  # KERMA mode spawns nothing else
        escaped += photon_steps(
            e,
            w,
            px,
            py,
            pz,
            dx,
            dy,
            dz,
            grid,
            cross_sections,
            rng_state,
            deposit,
            stack.append,
            pcut,
            ecut=math.inf,
            transport_electrons=False,
            is_primary=False,  # scattered copies off the stack never re-split
        )
    return escaped
