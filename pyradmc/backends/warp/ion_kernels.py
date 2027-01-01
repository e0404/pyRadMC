"""Ion transport kernel: the compiled mirror of :mod:`pyradmc.transport.ion`.

The loop is the reference loop, statement for statement, on the same physics functions.
Three things differ, as in :mod:`pyradmc.backends.warp.kernels`: arithmetic is float32,
descendants go to a queue with their own random stream instead of a stack, and deposits
are int64 quanta, so that a run is bit-reproducible on one device. A module of its own:
nothing here is compiled for, or read by, photon and electron runs.

**What a thread keeps to itself.** The random state and the energy books live in
stack arrays of the thread, which the compiler can keep in registers, and the books
are added to the global ones once, at the end of the particle. Kept in global memory they
cost a load and a store per random number, and one atomic per deposit on an address every
thread shares. Integer sums do not depend on the order, so no result changes.

**What is scored** beside dose is a number of table columns (:mod:`pyradmc.scoring.ions`); the
kernel does not know what they mean. Their count is fixed when it is compiled
(:func:`make_ion_kernel`): the functions below take it as ``n``, a constant the
compiler propagates. So is ``spectrum``, whether the energy spectrum is filed.

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5).
"""

from __future__ import annotations

import math

import warp as wp

from pyradmc.backends.warp.ion_scoring import IonTally, file_dose, file_spectrum
from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV, GridInfo, _scoring_index
from pyradmc.backends.warp.physics import warp_physics
from pyradmc.data.ions.species import PROTON_MASS_MEV
from pyradmc.data.ions.tables import COLUMNS, NEUTRON_CUT_MEV
from pyradmc.rng.warp_shim import WarpRNGState, init_slot, spawn_stream, uniform

__all__ = [
    "BOOK_DEPOSITED",
    "BOOK_ESCAPED",
    "BOOK_LOST",
    "BOOK_NEUTRAL",
    "BOOK_STALLED",
    "BOOK_UNSCORED",
    "N_BOOKS",
    "IonData",
    "IonQueue",
    "IonTally",
    "generate_spots",
    "generate_upload",
    "make_ion_kernel",
]

wp.set_module_options({"enable_backward": False, "fast_math": True})

_p = warp_physics()
distance_to_voxel_boundary = _p.distance_to_voxel_boundary
ion_grid_node = _p.ion_grid_node
nucleus_elastic = _p.nucleus_elastic
nudge_across_face = _p.nudge_across_face
point_axis_index = _p.point_axis_index
point_inside = _p.point_inside
proton_proton_elastic = _p.proton_proton_elastic
rotate_direction_one_minus_cos = _p.rotate_direction_one_minus_cos
sample_emission = _p.sample_emission
sample_emission_count = _p.sample_emission_count
sample_energy_loss = _p.sample_energy_loss
sample_hard_deflection = _p.sample_hard_deflection
sample_ion_spot = _p.sample_ion_spot
sample_soft_deflection = _p.sample_soft_deflection
slab_entry_distance = _p.slab_entry_distance
spectrum_node = _p.spectrum_node
voxel_face_axis = _p.voxel_face_axis

BOOK_DEPOSITED, BOOK_UNSCORED, BOOK_ESCAPED, BOOK_NEUTRAL, BOOK_STALLED, BOOK_LOST = range(6)
N_BOOKS = 6

_INV_QUANTUM = 1.0 / ENERGY_QUANTUM_MEV
_NUDGE = 1.0e-4
_TWO_PI = 2.0 * math.pi
_MAX_STEPS = 200_000

(_STOP, _RANGE, _STRAG2, _STRAG3, _SOFT, _SIG_HARD, _SIG_H, _SIG_EL, _SIG_IN, _HARD_LO,
 _HARD_HI, _CHI_A2) = range(len(COLUMNS))  # fmt: skip


@wp.struct
class IonData:
    """Device copy of :class:`pyradmc.data.ions.tables.IonTables`, and the run's options."""

    values: wp.array3d(dtype=float)
    mass_ratio: wp.array(dtype=float)
    n_materials: int
    n_nodes: int
    n_species: int
    log_eps_min: float
    inv_dlog: float
    eps_floor: float
    emit_species: wp.array(dtype=int)
    emit_yield: wp.array2d(dtype=float)
    emit_x: wp.array3d(dtype=float)
    emit_slope: wp.array3d(dtype=float)
    emit_local: wp.array2d(dtype=float)
    emit_log_min: float
    emit_inv_dlog: float
    n_channels: int
    n_emit_nodes: int
    n_quantiles: int
    elastic_shape: wp.array2d(dtype=float)
    recoil_mass: wp.array(dtype=float)
    neutron_majorant: wp.array(dtype=float)
    neutron_sigma: wp.array3d(dtype=float)
    neutron_log_min: float
    neutron_inv_dlog: float
    n_neutron_nodes: int
    proton: int
    follow_neutrons: int
    score: wp.array3d(dtype=float)
    """:meth:`pyradmc.scoring.ions.ScoreTable.scaled`."""
    medium: wp.array3d(dtype=wp.uint16)
    """``tissue * n_materials + material`` per voxel; not read with a single tissue."""
    n_tissues: int
    step_fraction: float
    range_cut: float


@wp.struct
class IonQueue:
    """One generation of ions, structure of arrays."""

    energy: wp.array(dtype=float)
    x: wp.array(dtype=float)
    y: wp.array(dtype=float)
    z: wp.array(dtype=float)
    ux: wp.array(dtype=float)
    uy: wp.array(dtype=float)
    uz: wp.array(dtype=float)
    species: wp.array(dtype=int)
    column: wp.array(dtype=int)
    rng: wp.array(dtype=wp.uint32)
    capacity: int


@wp.func
def _store(
    q: IonQueue, slot: int, species: int, column: int, energy: float, x: float, y: float,
    z: float, ux: float, uy: float, uz: float, stream: wp.uint32,
):  # fmt: skip
    q.energy[slot] = energy
    q.x[slot] = x
    q.y[slot] = y
    q.z[slot] = z
    q.ux[slot] = ux
    q.uy[slot] = uy
    q.uz[slot] = uz
    q.species[slot] = species
    q.column[slot] = column
    q.rng[slot] = stream


@wp.func
def _push(
    q: IonQueue, count: wp.array(dtype=int), species: int, column: int, energy: float, x: float,
    y: float, z: float, ux: float, uy: float, uz: float, stream: wp.uint32,
):  # fmt: skip
    """Append a descendant. The count keeps running past a full queue: the engine raises."""
    slot = wp.atomic_add(count, 0, 1)
    if slot < q.capacity:
        _store(q, slot, species, column, energy, x, y, z, ux, uy, uz, stream)


@wp.func
def _quanta(energy: float) -> wp.int64:
    return wp.int64(wp.rint(wp.float64(energy) * wp.float64(_INV_QUANTUM)))


@wp.func
def _book(books: wp.array(dtype=wp.int64), slot: int, energy: float):
    """Add to the thread's own books; the kernel hands them in once, at the end."""
    books[slot] = books[slot] + _quanta(energy)


@wp.func
def _own_stream(slot: wp.array(dtype=wp.uint32)) -> WarpRNGState:
    """Random state in a thread's stack array; a struct field takes one only by argument."""
    state = WarpRNGState()
    state.slots = slot
    state.idx = 0
    return state


@wp.func
def _file(
    tally: IonTally, books: wp.array(dtype=wp.int64), si: GridInfo, column: int,
    x: float, y: float, z: float, energy: float, tab: IonData, row: int, i: int, w: float,
    end: int, n: int, spectrum: int,
):  # fmt: skip
    """Route one deposit to its scoring voxel, in dose and in ``n`` channels.

    ``row``, ``i`` and ``w`` locate it in ``tab.score``; ``end`` is 1 for a track that stops here.
    """
    index = _scoring_index(si, x, y, z)
    if index < 0:
        _book(books, BOOK_UNSCORED, energy)
        return
    _book(books, BOOK_DEPOSITED, energy)
    dose = _quanta(energy)
    if dose == wp.int64(0):
        return
    k = column * tally.stride + index
    file_dose(tally, k, dose)
    for c in range(n):
        low = tab.score[row, i, 2 * c + end]
        # In this form a constant column interpolates to itself, and a zero to zero.
        value = low + (tab.score[row, i + 1, 2 * c + end] - low) * w
        if value != 0.0:
            wp.atomic_add(tally.extra, k, c, _quanta(energy * value))
    if spectrum != 0:
        pages = tally.spectrum
        particle = row % (tab.n_species + 1)
        node, share = spectrum_node(float(i) + w, pages.first, pages.per_node, pages.nodes)
        lost = file_spectrum(pages, index, 2 * particle + end, node, share, dose)
        books[BOOK_LOST] = books[BOOK_LOST] + lost


@wp.func
def _value(tab: IonData, row: int, i: int, w: float, column: int) -> float:
    return tab.values[row, i, column] * (1.0 - w) + tab.values[row, i + 1, column] * w


@wp.func
def _medium(tab: IonData, mat: int, ix: int, iy: int, iz: int) -> int:
    """First index of a voxel's rows in ``tab.score``."""
    if tab.n_tissues > 1:
        return int(tab.medium[ix, iy, iz]) * (tab.n_species + 1)
    return mat * (tab.n_species + 1)


@wp.func
def _file_end(
    tab: IonData, tally: IonTally, books: wp.array(dtype=wp.int64),
    si: GridInfo, column: int, sp: int, medium: int, x: float, y: float, z: float, energy: float,
    n: int, spectrum: int,
):  # fmt: skip
    """Mirror of the reference loop's ``_file_end``."""
    i, w = ion_grid_node(
        wp.max(energy / tab.mass_ratio[sp], 1.0e-6), tab.log_eps_min, tab.inv_dlog, tab.n_nodes
    )
    _file(tally, books, si, column, x, y, z, energy, tab, medium + sp, i, w, 1, n, spectrum)


@wp.func
def _file_recoil(
    tab: IonData, tally: IonTally, books: wp.array(dtype=wp.int64),
    si: GridInfo, column: int, medium: int, x: float, y: float, z: float, energy: float, n: int,
    spectrum: int,
):  # fmt: skip
    """Mirror of the reference loop's ``_file_recoil``."""
    _file_end(tab, tally, books, si, column, tab.n_species, medium, x, y, z, energy, n, spectrum)


@wp.func
def _react(
    tab: IonData, tally: IonTally, books: wp.array(dtype=wp.int64),
    si: GridInfo, out: IonQueue, out_count: wp.array(dtype=int), rng: WarpRNGState,
    projectile: int, mat: int, medium: int, column: int, t: float, x: float, y: float, z: float,
    ux: float, uy: float, uz: float, n: int, spectrum: int,
):  # fmt: skip
    """Mirror of the reference loop's ``_react``."""
    j, v = ion_grid_node(t, tab.emit_log_min, tab.emit_inv_dlog, tab.n_emit_nodes)
    target = projectile * tab.n_materials + mat
    local = t * (tab.emit_local[target, j] * (1.0 - v) + tab.emit_local[target, j + 1] * v)
    _file_recoil(tab, tally, books, si, column, medium, x, y, z, local, n, spectrum)
    spent = float(local)
    for channel in range(tab.n_channels):
        kind = tab.emit_species[channel]
        if kind == tab.n_species and tab.follow_neutrons == 0:
            continue
        r = target * tab.n_channels + channel
        mean = tab.emit_yield[r, j] * (1.0 - v) + tab.emit_yield[r, j + 1] * v
        for _product in range(sample_emission_count(mean, rng)):
            share, bend = sample_emission(tab.emit_x, tab.emit_slope, r, j, v, tab.n_quantiles, rng)
            ox, oy, oz = rotate_direction_one_minus_cos(ux, uy, uz, bend, _TWO_PI * uniform(rng))
            _push(out, out_count, kind, column, share * t, x, y, z, ox, oy, oz,
                  spawn_stream(rng))  # fmt: skip
            spent += share * t
    _book(books, BOOK_NEUTRAL, t - spent)


@wp.func
def _neutron_value(tab: IonData, mat: int, i: int, w: float, k: int) -> float:
    return tab.neutron_sigma[mat, i, k] * (1.0 - w) + tab.neutron_sigma[mat, i + 1, k] * w


@wp.func
def _flights(
    tab: IonData, tally: IonTally, books: wp.array(dtype=wp.int64),
    gi: GridInfo, si: GridInfo, density: wp.array3d(dtype=float),
    material: wp.array3d(dtype=wp.uint8), out: IonQueue, out_count: wp.array(dtype=int),
    rng: WarpRNGState, column: int, t0: float, x0: float, y0: float, z0: float,
    ux0: float, uy0: float, uz0: float, n: int, spectrum: int,
):  # fmt: skip
    """Mirror of the reference loop's ``_flights``; the neutron is inside the grid."""
    t = float(t0)
    x = float(x0)
    y = float(y0)
    z = float(z0)
    ux = float(ux0)
    uy = float(uy0)
    uz = float(uz0)
    for _flight in range(_MAX_STEPS):
        if t < NEUTRON_CUT_MEV:
            ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
            iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
            iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
            medium = _medium(tab, int(material[ix, iy, iz]), ix, iy, iz)
            _file_end(tab, tally, books, si, column, tab.proton, medium, x, y, z, t, n, spectrum)
            return
        i, w = ion_grid_node(t, tab.neutron_log_min, tab.neutron_inv_dlog, tab.n_neutron_nodes)
        top = tab.neutron_majorant[i] * (1.0 - w) + tab.neutron_majorant[i + 1] * w
        if top <= 0.0:
            _book(books, BOOK_ESCAPED, t)
            return
        flight = -wp.log(1.0 - uniform(rng)) / top
        x += flight * ux
        y += flight * uy
        z += flight * uz
        if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
            _book(books, BOOK_ESCAPED, t)
            return
        ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
        iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
        iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
        rho = density[ix, iy, iz]
        mat = int(material[ix, iy, iz])
        sig_h = rho * _neutron_value(tab, mat, i, w, 0)
        sig_el = rho * _neutron_value(tab, mat, i, w, 1)
        sig_in = rho * _neutron_value(tab, mat, i, w, 2)
        pick = uniform(rng) * top
        if pick >= sig_h + sig_el + sig_in:
            continue
        medium = _medium(tab, mat, ix, iy, iz)
        phi = _TWO_PI * uniform(rng)
        turn = 0.0
        if pick < sig_h:
            t1, b1, t2, b2 = proton_proton_elastic(t, PROTON_MASS_MEV, rng)
            ox, oy, oz = rotate_direction_one_minus_cos(ux, uy, uz, b2, phi + math.pi)
            _push(out, out_count, tab.proton, column, t2, x, y, z, ox, oy, oz,
                  spawn_stream(rng))  # fmt: skip
            t = t1
            turn = b1
        elif pick < sig_h + sig_el:
            t1, b1, recoil = nucleus_elastic(
                t, tab.elastic_shape[mat, 0], tab.elastic_shape[mat, 1], tab.elastic_shape[mat, 2],
                tab.recoil_mass[mat], PROTON_MASS_MEV, rng,
            )  # fmt: skip
            _file_recoil(tab, tally, books, si, column, medium, x, y, z, recoil, n, spectrum)
            t = t1
            turn = b1
        else:
            _react(tab, tally, books, si, out, out_count, rng, 1, mat, medium, column, t, x, y, z,
                   ux, uy, uz, n, spectrum)  # fmt: skip
            return
        vx, vy, vz = rotate_direction_one_minus_cos(ux, uy, uz, turn, phi)
        ux = vx
        uy = vy
        uz = vz
    books[BOOK_STALLED] = books[BOOK_STALLED] + wp.int64(1)


@wp.func
def _follow(
    tab: IonData, tally: IonTally, books: wp.array(dtype=wp.int64), gi: GridInfo, si: GridInfo,
    density: wp.array3d(dtype=float), material: wp.array3d(dtype=wp.uint8), out: IonQueue,
    out_count: wp.array(dtype=int), rng: WarpRNGState, sp: int, column: int, t0: float,
    x0: float, y0: float, z0: float, ux0: float, uy0: float, uz0: float, n: int, spectrum: int,
):  # fmt: skip
    """Transport one particle to its end; the reference loop's ``_steps``."""
    t = float(t0)
    x = float(x0)
    y = float(y0)
    z = float(z0)
    ux = float(ux0)
    uy = float(uy0)
    uz = float(uz0)

    if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
        d = slab_entry_distance(
            x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
        )
        if d > 1.0e30:
            _book(books, BOOK_ESCAPED, t)
            return
        x += (d + _NUDGE) * ux
        y += (d + _NUDGE) * uy
        z += (d + _NUDGE) * uz

    if sp == tab.n_species:
        _flights(tab, tally, books, gi, si, density, material, out, out_count, rng, column,
                 t, x, y, z, ux, uy, uz, n, spectrum)  # fmt: skip
        return
    ratio = tab.mass_ratio[sp]
    flight = float(-wp.log(1.0 - uniform(rng)))
    for _step in range(_MAX_STEPS):
        if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
            _book(books, BOOK_ESCAPED, t)
            return
        ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
        iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
        iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
        rho = density[ix, iy, iz]
        mat = int(material[ix, iy, iz])
        row = sp * tab.n_materials + mat
        medium = _medium(tab, mat, ix, iy, iz)
        i0, w0 = ion_grid_node(t / ratio, tab.log_eps_min, tab.inv_dlog, tab.n_nodes)
        if (
            _value(tab, row, i0, w0, _RANGE) < tab.range_cut * wp.min(1.0, rho)
            or t <= tab.eps_floor * ratio
        ):
            _file(tally, books, si, column, x, y, z, t, tab, medium + sp, i0, w0, 1, n, spectrum)
            return
        stop = _value(tab, row, i0, w0, _STOP)
        to_face = distance_to_voxel_boundary(
            x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
            gi.nx, gi.ny, gi.nz,
        )  # fmt: skip
        by_energy = tab.step_fraction * t / (stop * rho)
        plan = wp.min(to_face, by_energy)
        i, w = ion_grid_node(
            (t - 0.5 * stop * rho * plan) / ratio, tab.log_eps_min, tab.inv_dlog, tab.n_nodes
        )
        sig_hard = _value(tab, row, i, w, _SIG_HARD)
        sig_h = _value(tab, row, i, w, _SIG_H)
        sig_el = _value(tab, row, i, w, _SIG_EL)
        sigma = sig_hard + sig_h + sig_el + _value(tab, row, i, w, _SIG_IN)
        fires = flight < sigma * rho * plan
        step = wp.where(fires, flight / wp.max(sigma * rho, 1.0e-30), plan)
        aims_at_face = (not fires) and to_face <= by_energy

        first = uniform(rng) * step
        x += first * ux
        y += first * uy
        z += first * uz
        hx = x + 0.0
        hy = y + 0.0
        hz = z + 0.0
        bend = sample_soft_deflection(_value(tab, row, i, w, _SOFT) * rho * step, rng)
        vx, vy, vz = rotate_direction_one_minus_cos(ux, uy, uz, bend, _TWO_PI * uniform(rng))
        ux = vx
        uy = vy
        uz = vz
        rest = step - first
        face = distance_to_voxel_boundary(
            x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
            gi.nx, gi.ny, gi.nz,
        )  # fmt: skip
        crosses = face <= rest or (aims_at_face and face <= 1.05 * rest + _NUDGE)
        chord = wp.where(crosses, face, rest)
        nx = 0.0
        ny = 0.0
        nz = 0.0
        if crosses:
            axis = voxel_face_axis(
                x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
                gi.nx, gi.ny, gi.nz,
            )  # fmt: skip
            ax, ay, az = nudge_across_face(axis, ux, uy, uz, _NUDGE)
            nx = ax
            ny = ay
            nz = az
        x += chord * ux + nx
        y += chord * uy + ny
        z += chord * uz + nz
        walked = first + chord + wp.abs(nx * ux + ny * uy + nz * uz)

        mid = stop + (_value(tab, row, i, w, _STOP) - stop) * walked / wp.max(plan, 1.0e-30)
        path = rho * walked
        loss = sample_energy_loss(
            mid * path, _value(tab, row, i, w, _STRAG2) * path,
            _value(tab, row, i, w, _STRAG3) * path, t, rng,
        )  # fmt: skip
        _file(tally, books, si, column, hx, hy, hz, loss, tab, medium + sp, i, w, 0, n, spectrum)
        t -= loss
        if t <= 0.0:
            return
        if (not fires) or crosses:
            flight = wp.max(0.0, flight - sigma * path)
            continue

        flight = -wp.log(1.0 - uniform(rng))
        pick = uniform(rng) * sigma
        phi = _TWO_PI * uniform(rng)
        turn = 0.0
        if pick < sig_hard:
            turn = sample_hard_deflection(
                _value(tab, row, i, w, _HARD_LO), _value(tab, row, i, w, _HARD_HI),
                _value(tab, row, i, w, _CHI_A2), rng,
            )  # fmt: skip
        elif pick < sig_hard + sig_h:
            t1, b1, t2, b2 = proton_proton_elastic(t, PROTON_MASS_MEV, rng)
            ox, oy, oz = rotate_direction_one_minus_cos(ux, uy, uz, b2, phi + math.pi)
            _push(out, out_count, sp, column, t2, x, y, z, ox, oy, oz, spawn_stream(rng))
            t = t1
            turn = b1
        elif pick < sig_hard + sig_h + sig_el:
            t1, b1, recoil = nucleus_elastic(
                t, tab.elastic_shape[mat, 0], tab.elastic_shape[mat, 1], tab.elastic_shape[mat, 2],
                tab.recoil_mass[mat], PROTON_MASS_MEV, rng,
            )  # fmt: skip
            _file_recoil(tab, tally, books, si, column, medium, x, y, z, recoil, n, spectrum)
            t = t1
            turn = b1
        else:
            _react(tab, tally, books, si, out, out_count, rng, 0, mat, medium, column, t, x, y, z,
                   ux, uy, uz, n, spectrum)  # fmt: skip
            return
        vx, vy, vz = rotate_direction_one_minus_cos(ux, uy, uz, turn, phi)
        ux = vx
        uy = vy
        uz = vz
    books[BOOK_STALLED] = books[BOOK_STALLED] + wp.int64(1)


_KERNELS: dict[tuple[int, bool], wp.Kernel] = {}


def make_ion_kernel(n_channels: int, spectrum: bool = False) -> wp.Kernel:
    """Return the transport kernel that scores ``n_channels`` beside dose, compiled on first use.

    With ``spectrum`` it files the tally's spectrum too.

    The channels' meaning is data, so any scorers with the same number of them share a kernel.
    None changes a random number: the dose is the same, to the bit, with all of them.
    """
    key = (n_channels, spectrum)
    if key in _KERNELS:
        return _KERNELS[key]

    def ion_kernel(  # Warp kernel body: compiled from its AST, never run as Python
        q: IonQueue,
        out: IonQueue,
        out_count: wp.array(dtype=int),
        gi: GridInfo,
        si: GridInfo,
        density: wp.array3d(dtype=float),
        material: wp.array3d(dtype=wp.uint8),
        tab: IonData,
        tally: IonTally,
        books: wp.array(dtype=wp.int64),
    ):
        p = wp.tid()
        state = wp.zeros(shape=(1,), dtype=wp.uint32)
        state[0] = q.rng[p]
        own_books = wp.zeros(shape=(N_BOOKS,), dtype=wp.int64)
        _follow(tab, tally, own_books, gi, si, density, material, out, out_count,
                _own_stream(state), q.species[p], q.column[p], q.energy[p],
                q.x[p], q.y[p], q.z[p], q.ux[p], q.uy[p], q.uz[p],
                wp.static(n_channels), wp.static(int(spectrum)))  # fmt: skip
        for slot in range(N_BOOKS):
            if own_books[slot] != wp.int64(0):
                wp.atomic_add(books, slot, own_books[slot])

    options = {"enable_backward": False, "fast_math": True}
    _KERNELS[key] = wp.kernel(module="unique", module_options=options)(ion_kernel)
    return _KERNELS[key]


@wp.kernel
def generate_spots(
    q: IonQueue,
    seed: int,
    first_history: int,
    per_column: int,
    independent: int,
    first_beamlet: int,
    field_cdf: wp.array2d(dtype=float),
    n_field: int,
    species: int,
    spots: wp.array2d(dtype=float),
    edges: wp.array2d(dtype=float),
    cdf: wp.array2d(dtype=float),
    n_bins: int,
    emitted: wp.array(dtype=wp.int64),
):
    """Sample source ions: ``per_column`` of each beamlet, or of a field's drawn spots.

    ``independent`` is the stride between beamlets in history numbers: 0 gives every
    beamlet the same streams (correlated sampling).
    """
    tid = wp.tid()
    column = tid // per_column
    history = first_history + (tid - column * per_column) + (first_beamlet + column) * independent
    q.rng[tid] = init_slot(seed, history)
    rng = WarpRNGState()
    rng.slots = q.rng
    rng.idx = tid
    spot = int(first_beamlet + column)
    if n_field > 0:
        spot = _p._spectrum_bin(field_cdf, 0, n_field, uniform(rng))
    e, x, y, z, ux, uy, uz = sample_ion_spot(spots, edges, cdf, n_bins, spot, rng)
    _store(q, tid, species, column, e, x, y, z, ux, uy, uz, q.rng[tid])
    wp.atomic_add(emitted, 0, _quanta(e))


@wp.kernel
def generate_upload(
    q: IonQueue,
    seed: int,
    first_history: int,
    independent_base: int,
    column: int,
    species: int,
    phase_space: wp.array2d(dtype=float),
    offset: int,
    emitted: wp.array(dtype=wp.int64),
):
    """Queue host-sampled ions, columns ``(energy, x, y, z, ux, uy, uz)``."""
    tid = wp.tid()
    e = phase_space[tid, 0]
    _store(q, offset + tid, species, column, e, phase_space[tid, 1], phase_space[tid, 2],
           phase_space[tid, 3], phase_space[tid, 4], phase_space[tid, 5], phase_space[tid, 6],
           init_slot(seed, first_history + independent_base + tid))  # fmt: skip
    wp.atomic_add(emitted, 0, _quanta(e))
