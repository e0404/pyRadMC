"""In-kernel fan edge-gradient rays: the device route of ``EdgeGradientBeamletSource``.

The host pre-sampling route seeds and drains the transport queues once per beamlet;
for an edge set (one beamlet per leaf edge, hundreds to thousands of them) that
per-edge overhead dominated the gradient's wall clock (~1.4 ms per edge on the
RTX 4070, measured 2026-10-21). This module uploads a whole set of
:class:`~pyradmc.geometry.aperture_gradient.FanEdgeDerivativeSource` edges once and
generates their rays in-kernel, mirroring the host ``_rays`` arithmetic in float32:

- energy by spectrum CDF inversion (the spectral beamlet route's draws), then the
  position along the edge, then the proposal draw ``q = q0 + sign s^2`` from the
  edge's tabulated CDF (a jump edge sits on ``q = x``);
- the focal ray through ``(q, r)`` on the parameter device's mid-plane;
- the weight ``scale * (-mu T_block dl/dx) / p(q) * T_rest`` from the compiled chord
  twins and their edge derivatives, or ``scale * sign (1 - T_full) * T_rest`` on a
  jump, where ``T_rest = exp(-(tau_stack - mu l_block))``: the parameter block's
  optical depth enters the stack's additively, so no retracted stack is needed.

Every segment's stack (one per control point, each with its own frame) is
concatenated into one device table, addressed per segment by a device range and
per edge by its segment; the MLC leaf arrays are offset-addressed already, so the
pre-solve's chord dispatcher works on the combined table unchanged. mu(E) rows use
the host transmission tables' log grid (``geomspace(0.010, e_max, 512)``,
clamped log-linear interpolation), so host and device attenuate alike.

This module is Warp kernel plumbing: exempt from ``mypy --strict`` (AGENTS.md 5).
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from pyradmc.backends.warp.kernels import PHOTON, Queue, _escape
from pyradmc.backends.warp.physics import warp_physics
from pyradmc.backends.warp.presolve import StackArrays, device_path_length, upload_stack
from pyradmc.geometry.aperture_gradient import (
    EdgeGradientBeamletSource,
    FanEdgeDerivativeSource,
    FanEdgeRecord,
)
from pyradmc.geometry.collimation import MLC, CompiledStack
from pyradmc.rng.warp_shim import WarpRNGState, init_slot, uniform

__all__ = ["EdgeSet", "generate_fan_edges", "is_device_edge_set", "upload_edge_set"]

wp.set_module_options({"enable_backward": False})

_p = warp_physics()
jaw_path_length = _p.jaw_path_length
jaw_edge_derivative = _p.jaw_edge_derivative
mlc_leaf_path_length = _p.mlc_leaf_path_length
mlc_tip_edge_derivative = _p.mlc_tip_edge_derivative

# The host transmission tables' grid (collimation._StackTransmission via the
# aperture-gradient sources): same nodes, same interpolation.
_E_MIN = 0.010
_N_MU = 512
# Below this s^2 (cm) a rounded tip's chord takes the closed-form near-tangent path:
# the bare disc chord, whose half-length (< 0.2 cm here) keeps it inside the slab
# and clear of the leaf body; above it the twins' float32 error is below 3e-4.
_NEAR_TANGENT_S2 = wp.constant(2.0e-3)


@wp.struct
class EdgeSet:
    """A set of fan edges, their segments' stacks and mu tables, on one device."""

    n_table: int
    kind: wp.array(dtype=wp.int32)
    segment: wp.array(dtype=wp.int32)
    device: wp.array(dtype=wp.int32)
    q_axis: wp.array(dtype=wp.int32)
    table: wp.array(dtype=wp.int32)
    sign: wp.array(dtype=float)
    x: wp.array(dtype=float)
    q0: wp.array(dtype=float)
    z_mid: wp.array(dtype=float)
    r_lo: wp.array(dtype=float)
    r_hi: wp.array(dtype=float)
    u_lo: wp.array(dtype=float)
    u_hi: wp.array(dtype=float)
    v_lo: wp.array(dtype=float)
    v_hi: wp.array(dtype=float)
    scale: wp.array(dtype=float)
    r_c: wp.array(dtype=float)
    e_ref: wp.array(dtype=float)
    defensive: wp.array(dtype=float)
    b_z_top: wp.array(dtype=float)
    b_z_bottom: wp.array(dtype=float)
    b_radius: wp.array(dtype=float)
    b_lo: wp.array(dtype=float)
    b_hi: wp.array(dtype=float)
    b_focused: wp.array(dtype=wp.int32)
    s: wp.array(dtype=float)
    cdf: wp.array(dtype=float)
    cell: wp.array(dtype=float)
    seg_origin: wp.array(dtype=float)
    seg_rot: wp.array(dtype=float)
    seg_lo: wp.array(dtype=wp.int32)
    seg_hi: wp.array(dtype=wp.int32)
    stack: StackArrays
    log_e_min: float
    inv_dlog: float
    n_mu: int
    log_mu: wp.array2d(dtype=float)


def is_device_edge_set(source) -> bool:
    """Report whether ``source`` is exactly an ``EdgeGradientBeamletSource`` of fan edges."""
    return type(source) is EdgeGradientBeamletSource and all(
        type(edge) is FanEdgeDerivativeSource for edge in source.edges
    )


def _concatenate(stacks: list[CompiledStack]) -> tuple[CompiledStack, list[int]]:
    """One CompiledStack holding every segment's devices; per-segment first device."""
    firsts = []
    total = 0
    edges_shift = 0
    tips_shift = 0
    parts: dict[str, list[np.ndarray]] = {}
    per_device = (
        "kind", "z_top", "z_bottom", "material", "density", "jaw_axis", "jaw_edge_neg",
        "jaw_edge_pos", "jaw_focused", "mlc_tip_radius", "mlc_focused_sides", "mlc_n_pairs",
    )  # fmt: skip
    for c in stacks:
        firsts.append(total)
        total += c.n_devices
        for name in per_device:
            parts.setdefault(name, []).append(np.asarray(getattr(c, name)))
        parts.setdefault("mlc_edges_off", []).append(np.asarray(c.mlc_edges_off) + edges_shift)
        parts.setdefault("mlc_tips_off", []).append(np.asarray(c.mlc_tips_off) + tips_shift)
        parts.setdefault("leaf_edges_v", []).append(np.asarray(c.leaf_edges_v))
        parts.setdefault("tips_neg", []).append(np.asarray(c.tips_neg))
        parts.setdefault("tips_pos", []).append(np.asarray(c.tips_pos))
        edges_shift += len(c.leaf_edges_v)
        tips_shift += len(c.tips_pos)
    combined = CompiledStack(
        n_devices=total,
        origin=stacks[0].origin,
        rotation=stacks[0].rotation,
        **{name: np.concatenate(values) for name, values in parts.items()},
    )
    return combined, firsts


def upload_edge_set(source: EdgeGradientBeamletSource, device: str) -> tuple[EdgeSet, tuple]:
    """Upload a fan edge set; return it and the shared spectrum's ``(edges, cdf)``.

    All edges must share one spectrum and one cross-section source (one beam
    quality per run); segments are told apart by their stack objects.
    """
    records: list[FanEdgeRecord] = [edge.device_record() for edge in source.edges]
    first = records[0]
    for rec in records:
        if not np.array_equal(rec.spectrum.edges, first.spectrum.edges) or not np.array_equal(
            rec.spectrum.cdf, first.spectrum.cdf
        ):
            raise ValueError("an in-kernel edge set needs one shared spectrum")
        if rec.cross_sections is not first.cross_sections or rec.e_max != first.e_max:
            raise ValueError("an in-kernel edge set needs one cross-section source and e_max")

    stack_ids: dict[int, int] = {}
    compiled: list[CompiledStack] = []
    for rec in records:
        if id(rec.stack) not in stack_ids:
            stack_ids[id(rec.stack)] = len(compiled)
            compiled.append(rec.stack.flatten())
    combined, firsts = _concatenate(compiled)

    n_edges = len(records)
    smooth = [k for k, rec in enumerate(records) if rec.kind != 2]
    n_table = records[smooth[0]].n_table if smooth else 2
    if any(records[k].n_table != n_table for k in smooth):
        raise ValueError("every smooth edge of a set needs the same n_table")
    table_index = np.full(n_edges, -1, dtype=np.int32)
    table_index[smooth] = np.arange(len(smooth), dtype=np.int32)
    # The s grids are host linspaces; the cumulative proposal on them is
    # tabulated on the device (build_proposals) once the set is complete.
    s_rows = [np.linspace(0.0, math.sqrt(records[k].span), n_table) for k in smooth]

    def farr(values) -> wp.array:
        return wp.array(np.asarray(values, dtype=np.float32), dtype=float, device=device)

    def iarr(values) -> wp.array:
        return wp.array(np.asarray(values, dtype=np.int32), dtype=wp.int32, device=device)

    def column(get) -> np.ndarray:
        return np.array([get(rec) for rec in records], dtype=np.float64)

    es = EdgeSet()
    es.n_table = int(n_table)
    es.kind = iarr([rec.kind for rec in records])
    seg_of = [stack_ids[id(rec.stack)] for rec in records]
    es.segment = iarr(seg_of)
    es.device = iarr([firsts[seg] + rec.device for seg, rec in zip(seg_of, records, strict=True)])
    es.q_axis = iarr([rec.q_axis for rec in records])
    es.table = iarr(table_index)
    es.sign = farr(column(lambda r: r.sign))
    es.x = farr(column(lambda r: r.x))
    es.q0 = farr(column(lambda r: r.q0))
    es.z_mid = farr(column(lambda r: r.z_mid))
    es.r_lo = farr(column(lambda r: r.r_range[0]))
    es.r_hi = farr(column(lambda r: r.r_range[1]))
    es.u_lo = farr(column(lambda r: r.field[0][0]))
    es.u_hi = farr(column(lambda r: r.field[0][1]))
    es.v_lo = farr(column(lambda r: r.field[1][0]))
    es.v_hi = farr(column(lambda r: r.field[1][1]))
    es.scale = farr(column(lambda r: r.scale))
    es.r_c = farr(column(lambda r: r.r_c))
    es.e_ref = farr(column(lambda r: r.e_ref))
    es.defensive = farr(column(lambda r: r.defensive))
    es.b_z_top = farr(column(lambda r: r.block.z_top))
    es.b_z_bottom = farr(column(lambda r: r.block.z_bottom))
    es.b_radius = farr(column(lambda r: r.block.tip_radius if isinstance(r.block, MLC) else 0.0))
    es.b_lo = farr(
        column(lambda r: r.block.leaf_edges_v[0] if isinstance(r.block, MLC) else r.block.edge_neg)
    )
    es.b_hi = farr(
        column(lambda r: r.block.leaf_edges_v[1] if isinstance(r.block, MLC) else r.block.edge_pos)
    )
    es.b_focused = iarr(
        [0 if isinstance(rec.block, MLC) else int(rec.block.focused) for rec in records]
    )
    empty = np.zeros(1)
    es.s = farr(np.concatenate(s_rows) if s_rows else empty)
    cells = max(1, len(smooth) * (n_table - 1))
    es.cdf = wp.zeros(cells, dtype=float, device=device)
    es.cell = wp.zeros(cells, dtype=float, device=device)
    es.seg_origin = farr(np.concatenate([c.origin for c in compiled]))
    es.seg_rot = farr(np.concatenate([c.rotation for c in compiled]))
    es.seg_lo = iarr(firsts)
    es.seg_hi = iarr([f + c.n_devices for f, c in zip(firsts, compiled, strict=True)])
    es.stack = upload_stack(combined, device)

    energies = np.geomspace(_E_MIN, first.e_max, _N_MU)
    xs = first.cross_sections
    rows = {
        int(material): np.log([xs.mu_over_rho_total(float(e), int(material)) for e in energies])
        for material in np.unique(combined.material)
    }
    log_mu = np.array([rows[int(material)] for material in combined.material])
    es.log_e_min = float(math.log(_E_MIN))
    es.inv_dlog = float((_N_MU - 1) / (math.log(first.e_max) - math.log(_E_MIN)))
    es.n_mu = _N_MU
    es.log_mu = wp.array(log_mu.astype(np.float32), dtype=float, device=device)
    if smooth:
        wp.launch(
            build_proposals,
            dim=len(smooth),
            inputs=[es, iarr(smooth)],
            device=device,
        )
    spectrum = (farr(first.spectrum.edges), farr(first.spectrum.cdf))
    return es, spectrum


@wp.func
def _mu(es: EdgeSet, row: int, energy: float) -> float:
    """Macroscopic mu (1/cm) of global device ``row``: the host np.interp in log E."""
    t = (wp.log(energy) - es.log_e_min) * es.inv_dlog
    t = wp.min(wp.max(t, 0.0), float(es.n_mu - 1))
    i = wp.min(int(t), es.n_mu - 2)
    f = t - float(i)
    return wp.exp(es.log_mu[row, i] * (1.0 - f) + es.log_mu[row, i + 1] * f) * es.stack.density[row]


@wp.func
def _block_terms(es: EdgeSet, j: int, qq: float, s: float, du: float, dv: float, dw: float):
    """Return ``(l_block, rate, l_rest)`` of edge ``j``'s block along one focal ray.

    ``l_block``/``rate`` are the chord and its edge derivative that the weight uses;
    ``l_rest`` is the twin's chord, which the stack's optical depth also contains,
    so ``tau_stack - mu l_rest`` is the rest of the stack exactly. Near a rounded
    tip's tangent ray (``s^2 < _NEAR_TANGENT_S2``) the twin's float32 circle test
    cancels (``|p - c|^2 - R^2 ~ 1e-5`` against an ulp of 8e-6 at ``R = 8`` cm) and
    loses the rays carrying the largest weights; there the gap between ray and
    circle factorizes without cancellation,

        g = s^2 (z + sign R (q + q0) / (A + A0)) / A,   A = sqrt(q^2 + z^2),

    and the chord is the bare disc chord (half a millimetre long, inside a 6 cm
    slab, a tip radius from the leaf body), so chord and rate are closed-form:
    exact, not an expansion.
    """
    kind = es.kind[j]
    sign = es.sign[j]
    zm = es.z_mid[j]
    above = int(0)  # noqa: UP018, RUF046 -- Warp needs the constructor to declare a mutated var
    if sign > 0.0:
        above = 1
    l_block = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    rate = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    l_rest = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    if kind == 0:
        l_block = mlc_leaf_path_length(
            0.0, 0.0, 0.0, du, dv, dw, es.b_z_top[j], es.b_z_bottom[j], es.b_radius[j],
            es.b_lo[j], es.b_hi[j], es.x[j], 1, above,
        )  # fmt: skip
        # The stack's optical depth below holds the twin's chord of this very leaf:
        # subtracting the same float32 value keeps T_rest exact either way.
        l_rest = l_block
        if s * s < _NEAR_TANGENT_S2:
            # The closed-form near-tangent chord (see the docstring).
            radius = es.b_radius[j]
            a_q = wp.sqrt(qq * qq + zm * zm)
            a_0 = wp.sqrt(es.q0[j] * es.q0[j] + zm * zm)
            gap = s * s * (zm + sign * radius * (qq + es.q0[j]) / (a_q + a_0)) / a_q
            gap = wp.max(gap, 0.0)
            half = wp.sqrt(gap * (2.0 * radius - gap))
            to_3d = 1.0 / wp.sqrt(du * du + dw * dw)
            l_block = 2.0 * half * to_3d
            rate = 0.0
            if half > 0.0:
                rate = to_3d * 2.0 * (radius - gap) / half * (-sign * zm / a_q)
        else:
            rate = mlc_tip_edge_derivative(
                0.0, 0.0, 0.0, du, dv, dw, es.b_z_top[j], es.b_z_bottom[j], es.b_radius[j],
                es.b_lo[j], es.b_hi[j], es.x[j], 1, above,
            )  # fmt: skip
    else:
        d_q = du
        if es.q_axis[j] == 1:
            d_q = dv
        l_block = jaw_path_length(
            0.0, d_q, 0.0, dw, es.b_z_top[j], es.b_z_bottom[j], es.b_lo[j], es.b_hi[j],
            es.b_focused[j], 0,
        )  # fmt: skip
        l_rest = l_block
        rate = jaw_edge_derivative(
            0.0, d_q, 0.0, dw, es.b_z_top[j], es.b_z_bottom[j], es.b_lo[j], es.b_hi[j],
            es.b_focused[j], above,
        )  # fmt: skip

    return l_block, rate, l_rest


@wp.kernel
def build_proposals(es: EdgeSet, smooth: wp.array(dtype=wp.int32)):
    """Tabulate one smooth edge's proposal: the host ``_proposal``, on the device.

    The derivative density ``|dT/dx|`` along the edge's central ray ``r_c`` at the
    reference energy on the s grid (``q = q0 + sign s^2``), turned into cell masses
    ``(f_k + f_k+1) ds / 2`` with ``f = 2 s rho`` (the density in ``s``, finite at a
    tip's tangent ray), mixed with the defensive uniform share and normalized into
    the cumulative ``cdf`` and the per-cell density ``cell``. One thread per edge,
    sequential over its nodes; any consistent proposal is unbiased, and the
    generator reads exactly these tables.
    """
    t = wp.tid()
    j = smooth[t]
    n = es.n_table
    soff = es.table[j] * n
    coff = es.table[j] * (n - 1)
    sign = es.sign[j]
    zm = es.z_mid[j]
    s_max = es.s[soff + n - 1]
    energy = es.e_ref[j]
    mu_block = _mu(es, es.device[j], energy)
    rr = es.r_c[j]
    # First pass: the derivative mass per cell, and its total.
    total = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    f_prev = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    for k in range(n):
        sk = es.s[soff + k]
        qq = es.q0[j] + sign * sk * sk
        lu = qq
        lv = rr
        if es.q_axis[j] == 1:
            lu = rr
            lv = qq
        inv = 1.0 / wp.sqrt(lu * lu + lv * lv + zm * zm)
        l_block, rate, _l_rest = _block_terms(es, j, qq, sk, lu * inv, lv * inv, zm * inv)
        f_k = 2.0 * sk * wp.abs(mu_block * wp.exp(-mu_block * l_block) * rate)
        if sk == 0.0:
            f_k = 0.0
        if k > 0:
            mass = 0.5 * (f_prev + f_k) * (sk - es.s[soff + k - 1])
            es.cell[coff + k - 1] = mass
            total += mass
        f_prev = f_k
    # Second pass: mix with the defensive share, normalize, accumulate.
    share = es.defensive[j]
    running = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    for c in range(n - 1):
        width = es.s[soff + c + 1] - es.s[soff + c]
        mass = width / s_max
        if total > 0.0:
            mass = (1.0 - share) * es.cell[coff + c] / total + share * width / s_max
        running += mass
        es.cdf[coff + c] = running
        es.cell[coff + c] = mass / width
    # The cumulative sum ends at 1 up to rounding; pin the last cell exactly.
    es.cdf[coff + n - 2] = 1.0


@wp.kernel
def generate_fan_edges(
    seed: int,
    group_start: int,
    n_per: int,
    per_batch: int,
    batch: int,
    t_offset: int,
    correlated: int,
    sp_edges: wp.array(dtype=float),
    sp_cdf: wp.array(dtype=float),
    n_bins: int,
    es: EdgeSet,
    slots: wp.array(dtype=wp.uint32),
    emitted: wp.array(dtype=wp.int64),
    q: Queue,
):
    """Edge-gradient primaries for one batch's block of a beamlet group.

    The spectral beamlet route's thread-to-history mapping and RNG keying, then
    the host ``FanEdgeDerivativeSource._rays`` arithmetic in float32. Four uniforms
    per primary, in the host order: two for the energy, one along the edge, one
    across it. Emitted ``weight * energy`` is booked signed (closing edges are
    negative), like the wrapped-sampler route.
    """
    tid = wp.tid()
    t = t_offset + tid
    local = t // per_batch
    i = t - local * per_batch
    r = batch * per_batch + i
    h = (group_start + local) * n_per + r
    key = h
    if correlated != 0:
        key = r
    slots[tid] = init_slot(seed, key)
    state = WarpRNGState()
    state.slots = slots
    state.idx = tid
    u_bin = uniform(state)
    u_within = uniform(state)
    u_r = uniform(state)
    u_q = uniform(state)
    kb = wp.min(wp.lower_bound(sp_cdf, u_bin), n_bins - 1)
    e_lo = sp_edges[kb]
    energy = e_lo + (sp_edges[kb + 1] - e_lo) * u_within

    j = group_start + local
    kind = es.kind[j]
    sign = es.sign[j]
    seg = es.segment[j]
    rr = es.r_lo[j] + (es.r_hi[j] - es.r_lo[j]) * u_r
    qq = es.x[j]
    dens = float(1.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    s = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    if kind != 2:
        cells = es.n_table - 1
        coff = es.table[j] * cells
        # The first cell whose cumulative mass exceeds u_q (searchsorted 'right').
        lo_c = int(0)  # noqa: UP018, RUF046 -- Warp needs the constructor to declare a mutated var
        hi_c = cells - 1
        while lo_c < hi_c:
            mid = (lo_c + hi_c) // 2
            if es.cdf[coff + mid] > u_q:
                hi_c = mid
            else:
                lo_c = mid + 1
        lower = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
        if lo_c > 0:
            lower = es.cdf[coff + lo_c - 1]
        width = es.cdf[coff + lo_c] - lower
        resid = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
        if width > 0.0:
            resid = wp.min(wp.max((u_q - lower) / width, 0.0), 1.0)
        soff = es.table[j] * es.n_table
        s = es.s[soff + lo_c] + (es.s[soff + lo_c + 1] - es.s[soff + lo_c]) * resid
        qq = es.q0[j] + sign * s * s
        dens = es.cell[coff + lo_c] / wp.max(2.0 * s, 1.0e-30)

    lu = qq
    lv = rr
    if es.q_axis[j] == 1:
        lu = rr
        lv = qq
    zm = es.z_mid[j]
    inv = 1.0 / wp.sqrt(lu * lu + lv * lv + zm * zm)
    du = lu * inv
    dv = lv * inv
    dw = zm * inv
    inside = lu >= es.u_lo[j] and lu <= es.u_hi[j] and lv >= es.v_lo[j] and lv <= es.v_hi[j]

    row = es.device[j]
    mu_block = _mu(es, row, energy)
    l_block, rate, l_rest = _block_terms(es, j, qq, s, du, dv, dw)
    tau = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    for dev in range(es.seg_lo[seg], es.seg_hi[seg]):
        tau += _mu(es, dev, energy) * device_path_length(
            es.stack, dev, 0.0, 0.0, 0.0, du, dv, dw, 0
        )
    t_rest = wp.exp(-(tau - mu_block * l_rest))

    core = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    if kind == 2:
        # On a focused face every ray sees the full slant thickness of the slab.
        l_full = (es.b_z_bottom[j] - es.b_z_top[j]) / wp.abs(dw)
        core = sign * (1.0 - wp.exp(-mu_block * l_full))
    elif s > 0.0:
        core = -mu_block * wp.exp(-mu_block * l_block) * rate / dens
    weight = float(0.0)  # noqa: UP018 -- Warp needs the constructor to declare a mutated var
    if inside:
        weight = es.scale[j] * core * t_rest

    ro = seg * 9
    ex = du * es.seg_rot[ro + 0] + dv * es.seg_rot[ro + 3] + dw * es.seg_rot[ro + 6]
    ey = du * es.seg_rot[ro + 1] + dv * es.seg_rot[ro + 4] + dw * es.seg_rot[ro + 7]
    ez = du * es.seg_rot[ro + 2] + dv * es.seg_rot[ro + 5] + dw * es.seg_rot[ro + 8]
    q.kind[tid] = PHOTON
    q.beamlet[tid] = local
    q.primary[tid] = 1
    q.energy[tid] = energy
    q.weight[tid] = weight
    q.x[tid] = es.seg_origin[seg * 3 + 0]
    q.y[tid] = es.seg_origin[seg * 3 + 1]
    q.z[tid] = es.seg_origin[seg * 3 + 2]
    q.ux[tid] = ex
    q.uy[tid] = ey
    q.uz[tid] = ez
    q.rng[tid] = slots[tid]
    _escape(emitted, weight * energy)
