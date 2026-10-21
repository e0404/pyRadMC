"""Aperture gradients: derivatives of the dose with respect to a leaf tip or jaw edge.

**Prototype** (branch ``aperture-gradient-prototype``): parallel beams, unfocused
parameter devices, monoenergetic sources. It exists to measure whether a Monte
Carlo leaf-position gradient differs from the bixel-Dij chain rule that direct
aperture optimization uses, before anything is built on it.

**The identity.** Under attenuation-only collimation (:class:`CollimatedSource`) an
edge coordinate ``x`` — one MLC leaf tip, one jaw edge — enters a history only
through its primary's weight ``T(ray; x)``, the narrow-beam stack transmission; the
transport that follows never sees ``x``. The forward dose is linear in the weights,
so with ``K(ray)`` the dose response per unit primary weight,

    D(x)     = E_phi[ T(ray; x) K(ray) ]
    dD/dx    = E_phi[ dT/dx (ray; x) K(ray) ],

where ``phi`` is the source's ray density. Every estimator below is therefore an
ordinary :class:`~pyradmc.geometry.source.Source` — one engine run, one dose map,
with batch sigma — that differs only in how it samples rays for ``dT/dx`` and
weights them. No engine, kernel or transport change is involved, and the gradient
tally can never become a sampling routine inside a backend.

**Why sampling, not differentiation.** ``dT/dx`` is a measure, not always a
function: a straight edge face makes ``T`` jump, and the derivative there is a
point mass on the edge line. Pathwise differentiation of the simulation (autodiff
of a taped run, :class:`PathwiseDerivativeSource`) sees only the smooth part — zero
everywhere for a straight jaw — the boundary-term failure known from
differentiable rendering (Li et al., ACM TOG 37, 222 (2018),
doi:10.1145/3272127.3275109). At a rounded tip the smooth part is complete but
behaves like ``1/sqrt(delta)`` at the apex, so the pathwise estimator's variance
diverges logarithmically. :class:`EdgeDerivativeSource` removes both problems by
**sampling rays from** ``|dT/dx|`` itself: for a translated edge
``T(q; x) = T0(q - x)`` along the leaf-travel coordinate ``q``, so ``|dT/dx|`` is the
total-variation measure of ``T0``, of finite mass ``1 - T_min``, sampled exactly by
inverting the monotone ``T0``. A jump inverts to the edge line; a smooth tip to its
penumbra. The weight is then a constant times the transmission through the rest
of the stack.

Stated prototype approximations, each refused at construction where it bites:

- **Parallel beam along the frame ``w`` axis, identity frame axes.** Translating
  the edge is then exactly a translation of the rays. A divergent fan breaks the
  equality (an off-axis ray crosses the slab obliquely); a fan version needs
  ``dT/dx`` per ray direction, not one profile.
- **Unfocused parameter device** (straight jaw faces, parallel-sided leaves): a
  focused face rotates about the focal spot when its edge moves.
- **Monoenergetic beam**: one transmission profile; a spectrum needs one per energy.
- The inverse profile is tabulated (``n_table`` nodes, linear in the cumulative
  fraction); a jump is represented exactly, a smooth tip to interpolation accuracy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyradmc.data.interface import CrossSectionSource
from pyradmc.geometry.collimation import (
    MLC,
    BeamLimitingStack,
    JawPair,
    _StackTransmission,
)
from pyradmc.geometry.source import ParallelBeamSource, Primary, Source
from pyradmc.rng import RNGState, uniform

__all__ = [
    "BixelChainRuleSource",
    "EdgeDerivativeSource",
    "EdgeParameter",
    "PathwiseDerivativeSource",
    "ProfileChainRuleSource",
    "RayFiniteDifferenceSource",
    "clear_caches",
    "edge_value",
    "isolated_block",
    "isolated_parameter",
    "with_edge",
]

_F64 = NDArray[np.float64]

# Where a block is moved to take it out of the field (cm, mid-plane): far beyond any
# grid, yet small enough that path lengths stay well-conditioned in float64.
_RETRACT_CM = 1.0e4
_BISECTION_STEPS = 64
_AXIS_TOLERANCE = 1.0e-12
# The transmission tables match CollimatedSource's defaults, so a gradient source and
# the forward source it differentiates evaluate the same mu(E).
_E_MIN = 0.010
_N_MU_TABLE = 512


@dataclass(frozen=True)
class EdgeParameter:
    """One edge coordinate of a stack: an MLC leaf tip or a jaw edge.

    ``device`` indexes :attr:`BeamLimitingStack.devices`. ``side`` is ``"pos"`` (the
    ``+axis`` block: a jaw's ``edge_pos``, a pair's ``tips_pos``) or ``"neg"``.
    ``pair`` is the MLC leaf pair and must be ``None`` for a jaw. The coordinate is
    the device mid-plane position stored on the device (cm).
    """

    device: int
    side: str
    pair: int | None = None


def _resolve(stack: BeamLimitingStack, parameter: EdgeParameter) -> JawPair | MLC:
    """Return the parameter's device, refusing indices and sides that do not exist."""
    if not 0 <= parameter.device < len(stack.devices):
        raise ValueError(f"device {parameter.device} not in a {len(stack.devices)}-device stack")
    if parameter.side not in ("pos", "neg"):
        raise ValueError(f"side must be 'pos' or 'neg', got {parameter.side!r}")
    device = stack.devices[parameter.device]
    if isinstance(device, MLC):
        if parameter.pair is None or not 0 <= parameter.pair < device.n_pairs:
            raise ValueError(f"an MLC edge needs a pair in [0, {device.n_pairs})")
    elif parameter.pair is not None:
        raise ValueError("a jaw edge takes no leaf pair")
    return device


def edge_value(stack: BeamLimitingStack, parameter: EdgeParameter) -> float:
    """Return the parameter's current mid-plane coordinate (cm)."""
    device = _resolve(stack, parameter)
    if isinstance(device, MLC):
        assert parameter.pair is not None
        tips = device.tips_pos if parameter.side == "pos" else device.tips_neg
        return float(tips[parameter.pair])
    return device.edge_pos if parameter.side == "pos" else device.edge_neg


def _set(values: tuple[float, ...], index: int, value: float) -> tuple[float, ...]:
    return (*values[:index], float(value), *values[index + 1 :])


def with_edge(
    stack: BeamLimitingStack, parameter: EdgeParameter, value: float
) -> BeamLimitingStack:
    """Return a copy of ``stack`` with the parameter's coordinate set to ``value`` (cm).

    The device re-validates, so a move that crosses the opposing block is refused.
    """
    device = _resolve(stack, parameter)
    moved: JawPair | MLC
    if isinstance(device, MLC):
        assert parameter.pair is not None
        i = parameter.pair
        if parameter.side == "pos":
            moved = replace(device, tips_pos=_set(device.tips_pos, i, value))
        else:
            moved = replace(device, tips_neg=_set(device.tips_neg, i, value))
    elif parameter.side == "pos":
        moved = replace(device, edge_pos=float(value))
    else:
        moved = replace(device, edge_neg=float(value))
    devices = list(stack.devices)
    devices[parameter.device] = moved
    return replace(stack, devices=tuple(devices))


# Tables that never depend on an edge's position, shared across sources: an optimizer
# re-targets hundreds of edges per iteration. Keyed on the cross-section source's id;
# the entry holds the source itself, so a recycled id cannot alias a dead one.
_TABLES: dict[tuple[Any, ...], tuple[CrossSectionSource, _StackTransmission]] = {}
_PROFILES: dict[tuple[Any, ...], tuple[CrossSectionSource, _F64]] = {}


def clear_caches() -> None:
    """Drop the shared mu(E) tables and inverse edge profiles (tests, memory)."""
    _TABLES.clear()
    _PROFILES.clear()


def _transmission_for(
    stack: BeamLimitingStack, cross_sections: CrossSectionSource, e_max: float
) -> _StackTransmission:
    """Build a stack transmission whose mu(E) rows come from the shared table cache."""
    key = (id(cross_sections), stack.materials, stack.densities, e_max)
    entry = _TABLES.get(key)
    if entry is None or entry[0] is not cross_sections:
        entry = (
            cross_sections,
            _StackTransmission(stack, cross_sections, e_max, _E_MIN, _N_MU_TABLE),
        )
        _TABLES[key] = entry
    return entry[1].for_stack(stack)


def _block_shape(device: JawPair | MLC) -> tuple[Any, ...]:
    """Everything the edge profile depends on under a parallel beam, but the position."""
    if isinstance(device, MLC):
        return (
            "mlc",
            device.z_top,
            device.z_bottom,
            device.tip_radius,
            device.material,
            device.density,
        )
    return ("jaw", device.z_top, device.z_bottom, device.material, device.density)


def _retracted(stack: BeamLimitingStack, parameter: EdgeParameter) -> BeamLimitingStack:
    """Return the stack with the parameter's block moved out of the field."""
    far = _RETRACT_CM if parameter.side == "pos" else -_RETRACT_CM
    return with_edge(stack, parameter, far)


def _strip_restricted(stack: BeamLimitingStack, parameter: EdgeParameter) -> BeamLimitingStack:
    """Return ``stack`` with the parameter's MLC cut down to the parameter's leaf pair.

    Only for the edge-sampled sources: their rays are parallel to ``w`` inside the
    pair's strip, and a parallel-sided leaf of another pair has an empty slab
    interval along such a ray, so every dropped pair contributes an exact ``+0.0``
    to the chord sum (pinned bit-identical in the unit tier). The host cost of the
    rest-of-stack transmission then no longer scales with the number of pairs.
    """
    device = stack.devices[parameter.device]
    if not isinstance(device, MLC):
        return stack
    assert parameter.pair is not None
    i = parameter.pair
    single = replace(
        device,
        leaf_edges_v=(device.leaf_edges_v[i], device.leaf_edges_v[i + 1]),
        tips_neg=(device.tips_neg[i],),
        tips_pos=(device.tips_pos[i],),
    )
    devices = list(stack.devices)
    devices[parameter.device] = single
    return replace(stack, devices=tuple(devices))


def isolated_block(stack: BeamLimitingStack, parameter: EdgeParameter) -> BeamLimitingStack:
    """Return a one-device stack holding only the parameter's block (or leaf).

    The opposing block is retracted and, for an MLC, only the parameter's pair
    kept, so the block's chord is exactly the part of the stack's chords that
    depends on the parameter. :func:`isolated_parameter` addresses it.
    """
    device = _resolve(stack, parameter)
    x = edge_value(stack, parameter)
    pos = parameter.side == "pos"
    alone: JawPair | MLC
    if isinstance(device, MLC):
        assert parameter.pair is not None
        i = parameter.pair
        alone = replace(
            device,
            leaf_edges_v=(device.leaf_edges_v[i], device.leaf_edges_v[i + 1]),
            tips_neg=(-_RETRACT_CM,) if pos else (x,),
            tips_pos=(x,) if pos else (_RETRACT_CM,),
        )
    else:
        alone = replace(
            device,
            edge_neg=-_RETRACT_CM if pos else x,
            edge_pos=x if pos else _RETRACT_CM,
        )
    return replace(stack, devices=(alone,))


def isolated_parameter(parameter: EdgeParameter) -> EdgeParameter:
    """Return the parameter's address inside :func:`isolated_block`'s stack."""
    return replace(parameter, device=0, pair=None if parameter.pair is None else 0)


def _require_parallel_geometry(
    beam: Source, stack: BeamLimitingStack, parameter: EdgeParameter
) -> JawPair | MLC:
    """Refuse configurations where edge translation is not ray translation."""
    if not isinstance(beam, ParallelBeamSource):
        raise ValueError("the prototype supports ParallelBeamSource beams only")
    frame = stack.frame
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    axes = (frame.u_axis, frame.v_axis, frame.w_axis)
    if not np.allclose(axes, identity, atol=_AXIS_TOLERANCE):
        raise ValueError("the prototype needs identity beam-frame axes (w along +z)")
    device = _resolve(stack, parameter)
    if isinstance(device, JawPair) and device.focused:
        raise ValueError("a focused jaw face rotates when its edge moves; use focused=False")
    if isinstance(device, MLC) and device.focused_sides:
        raise ValueError(
            "focused leaf sides make T depend on v in the strip; use focused_sides=False"
        )
    return device


class _EdgeSampledSource(Source):
    """Shared body of the estimators that place their rays along the edge.

    Rays are vertical, at a coordinate ``r`` along the edge drawn uniformly over the
    edge's extent inside the field (the leaf strip for an MLC tip) and a coordinate
    ``q`` across it drawn by :meth:`_draw_q`. The weight is the constant
    :attr:`weight_scale` times the transmission through the stack with the
    parameter's block retracted, and zero for a ray outside the beam's field. Two
    uniforms per history, always.
    """

    def __init__(
        self,
        beam: ParallelBeamSource,
        stack: BeamLimitingStack,
        cross_sections: CrossSectionSource,
        parameter: EdgeParameter,
    ) -> None:
        device = _require_parallel_geometry(beam, stack, parameter)
        self._beam = beam
        self._x = edge_value(stack, parameter)
        self._sign = 1.0 if parameter.side == "pos" else -1.0
        self._q_axis = 0 if isinstance(device, MLC) or device.axis == "u" else 1
        self._origin = (stack.frame.origin[0], stack.frame.origin[1])
        local_x = (beam.x_range[0] - self._origin[0], beam.x_range[1] - self._origin[0])
        local_y = (beam.y_range[0] - self._origin[1], beam.y_range[1] - self._origin[1])
        r_field = local_y if self._q_axis == 0 else local_x
        if isinstance(device, MLC):
            assert parameter.pair is not None
            strip = (device.leaf_edges_v[parameter.pair], device.leaf_edges_v[parameter.pair + 1])
            self._r_range = (max(strip[0], r_field[0]), min(strip[1], r_field[1]))
            span = device.tip_radius
        else:
            self._r_range = r_field
            span = 0.0
        r_length = self._r_range[1] - self._r_range[0]
        if r_length <= 0.0:
            raise ValueError("the parameter's edge lies outside the beam's field")
        # Beyond this distance into the block every vertical ray sees the full slab.
        self._span = span + (device.z_bottom - device.z_top) + 1.0
        # The isolated block is evaluated with its edge at q = 0 (a canonical,
        # position-free profile), so a source rebuilt after the edge moved reuses
        # the cached profile and is bit-identical to one built from scratch.
        canonical = with_edge(isolated_block(stack, parameter), isolated_parameter(parameter), 0.0)
        self._isolated = _transmission_for(canonical, cross_sections, beam.max_energy)
        self._other = _transmission_for(
            _strip_restricted(_retracted(stack, parameter), parameter),
            cross_sections,
            beam.max_energy,
        )
        self._profile_key = (
            _block_shape(device),
            parameter.side,
            beam.energy,
            id(cross_sections),
        )
        self._t_min = float(self._isolated_transmission(np.array([self._span]))[0])
        area = (beam.x_range[1] - beam.x_range[0]) * (beam.y_range[1] - beam.y_range[0])
        self._weight_scale = self._sign * (1.0 - self._t_min) * r_length / area

    @property
    def max_energy(self) -> float:
        """The beam energy."""
        return self._beam.max_energy

    @property
    def weight_scale(self) -> float:
        """``sign * (1 - T_min) * L_edge / A``: the derivative measure per history."""
        return self._weight_scale

    @property
    def t_min(self) -> float:
        """Transmission of a vertical ray through the full thickness of the block."""
        return self._t_min

    def _engine_points(self, q: _F64, r: _F64) -> _F64:
        """Engine-frame points on the beam's emission plane for local ``(q, r)``."""
        u, v = (q, r) if self._q_axis == 0 else (r, q)
        z = np.full_like(u, self._beam.z)
        return np.stack([self._origin[0] + u, self._origin[1] + v, z], axis=1)

    def _isolated_transmission(self, depth: _F64) -> _F64:
        """Isolated-block transmission at ``depth`` cm into the block from its edge."""
        q = self._sign * depth  # canonical frame: the edge at q = 0
        r = np.full_like(q, 0.5 * (self._r_range[0] + self._r_range[1]))
        points = self._engine_points(q, r)
        directions = np.tile([0.0, 0.0, 1.0], (q.size, 1))
        return self._isolated.factors(np.full(q.size, self._beam.energy), points, directions)

    def _q_for(self, fractions: _F64) -> _F64:
        """Map uniform fractions to across-edge coordinates (vectorized)."""
        raise NotImplementedError

    def _rays(self, u_r: _F64, u_q: _F64) -> tuple[_F64, _F64]:
        """Engine-frame points and weights for the uniforms ``(u_r, u_q)``.

        The single arithmetic behind both :meth:`emit` and :meth:`sample_batch`, so
        the two engine routes cannot acquire a route-relative weight difference.
        """
        r = self._r_range[0] + (self._r_range[1] - self._r_range[0]) * u_r
        points = self._engine_points(self._q_for(u_q), r)
        directions = np.tile([0.0, 0.0, 1.0], (r.size, 1))
        other = self._other.factors(np.full(r.size, self._beam.energy), points, directions)
        inside = (
            (points[:, 0] >= self._beam.x_range[0])
            & (points[:, 0] <= self._beam.x_range[1])
            & (points[:, 1] >= self._beam.y_range[0])
            & (points[:, 1] <= self._beam.y_range[1])
        )
        return points, np.where(inside, self._weight_scale * other, 0.0)

    def emit(self, rng_state: RNGState) -> Primary:
        """Emit one vertical ray along the edge; consumes exactly two uniforms."""
        u_r = uniform(rng_state)
        u_q = uniform(rng_state)
        points, weights = self._rays(np.array([u_r]), np.array([u_q]))
        x, y, z = points[0]
        return Primary(self._beam.energy, x, y, z, 0.0, 0.0, 1.0, weight=float(weights[0]))

    def sample_batch(self, seed: int, history_offset: int, n: int) -> dict[str, NDArray[Any]]:
        """Vectorized pre-sampling of ``n`` rays through the shared :meth:`_rays` arithmetic.

        The phase-space / divergent-fan precedent (``_DivergentFan.sample_through_batch``):
        the two per-history uniforms come from one ``PCG64(seed)`` stream advanced to
        ``2 * history_offset``, so history ``h`` always consumes draws ``2h, 2h + 1``
        (chunk-invariant). That is a different stream from :meth:`emit`'s per-history
        spawn: the routes draw independent rays, compared statistically, never bit-wise.
        """
        bitgen = np.random.PCG64(seed)
        bitgen.advance(2 * history_offset)
        draws = np.random.Generator(bitgen).random((n, 2))
        points, weights = self._rays(draws[:, 0], draws[:, 1])
        f32 = np.float32
        return {
            "particle_type": np.ones(n, dtype=np.int32),
            "energy": np.full(n, self._beam.energy, dtype=f32),
            "x": points[:, 0].astype(f32),
            "y": points[:, 1].astype(f32),
            "z": points[:, 2].astype(f32),
            "ux": np.zeros(n, dtype=f32),
            "uy": np.zeros(n, dtype=f32),
            "uz": np.ones(n, dtype=f32),
            "weight": weights.astype(f32),
        }


class EdgeDerivativeSource(_EdgeSampledSource):
    """The exact estimator: rays sampled from ``|dT/dx|`` across the edge.

    With ``t`` uniform, the ray sits at the depth into the block where the isolated
    block transmits ``T_min + t (1 - T_min)`` — the inverse of the monotone
    edge profile, so the rays follow the total-variation measure of ``T0``. A
    straight face (a jump) maps every ``t`` onto the edge line: that is the
    boundary term pathwise differentiation omits. The profile is inverted once at
    construction by bisection on the exact chord geometry and tabulated on
    ``n_table`` nodes in ``t``. Module docstring: the identity and the stated
    prototype restrictions.
    """

    def __init__(
        self,
        beam: ParallelBeamSource,
        stack: BeamLimitingStack,
        cross_sections: CrossSectionSource,
        parameter: EdgeParameter,
        *,
        n_table: int = 4097,
    ) -> None:
        """Tabulate the inverse edge profile of ``parameter`` for this beam."""
        super().__init__(beam, stack, cross_sections, parameter)
        if n_table < 2:
            raise ValueError(f"n_table must be at least 2, got {n_table}")
        self._fractions = np.linspace(0.0, 1.0, n_table)
        key = (*self._profile_key, n_table)
        cached = _PROFILES.get(key)
        if cached is not None and cached[0] is cross_sections:
            self._depths = cached[1]
            return
        targets = self._t_min + self._fractions * (1.0 - self._t_min)
        # Smallest depth whose transmission is <= target: T0 decreases with depth,
        # so this is the inverse at a smooth point and the jump location at a jump.
        lo = np.zeros(n_table)
        hi = np.full(n_table, self._span)
        for _ in range(_BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            above = self._isolated_transmission(mid) > targets
            lo = np.where(above, mid, lo)
            hi = np.where(above, hi, mid)
        self._depths = hi
        _PROFILES[key] = (cross_sections, hi)

    def edge_coordinate(self, fraction: float) -> float:
        """Map a uniform ``fraction`` to its across-edge coordinate ``q`` (cm)."""
        return float(self._q_for(np.array([fraction]))[0])

    def _q_for(self, fractions: _F64) -> _F64:
        depths = np.interp(fractions, self._fractions, self._depths)
        return np.asarray(self._x + self._sign * depths, dtype=np.float64)


class BixelChainRuleSource(_EdgeSampledSource):
    """What direct aperture optimization computes from a bixel Dij.

    DAO (Shepard et al., Med. Phys. 29, 1007 (2002), doi:10.1118/1.1477415) maps a
    leaf tip to bixel weights by the open fraction of the bixel it sits in,
    ``w_k = f_k + (1 - f_k) T_min``, so ``dw_k/dx = (1 - T_min) / pitch`` and the
    gradient is that bixel's Dij column times it. As a source: the same derivative
    measure as :class:`EdgeDerivativeSource`, spread uniformly over the bixel
    instead of over the tip's true penumbra. ``bixel_origin`` (local ``q``, cm) and
    ``bixel_pitch`` define the bixel lattice; an edge exactly on a bixel boundary
    belongs to the bixel above it.
    """

    def __init__(
        self,
        beam: ParallelBeamSource,
        stack: BeamLimitingStack,
        cross_sections: CrossSectionSource,
        parameter: EdgeParameter,
        *,
        bixel_pitch: float,
        bixel_origin: float = 0.0,
    ) -> None:
        """Locate the bixel holding the edge on the given lattice."""
        super().__init__(beam, stack, cross_sections, parameter)
        if bixel_pitch <= 0.0:
            raise ValueError(f"bixel_pitch must be positive, got {bixel_pitch}")
        index = math.floor((self._x - bixel_origin) / bixel_pitch)
        self._bixel = (bixel_origin + index * bixel_pitch, bixel_origin + (index + 1) * bixel_pitch)

    @property
    def bixel(self) -> tuple[float, float]:
        """The ``[lo, hi)`` across-edge extent of the bixel holding the edge (cm)."""
        return self._bixel

    def _q_for(self, fractions: _F64) -> _F64:
        return self._bixel[0] + (self._bixel[1] - self._bixel[0]) * fractions


class ProfileChainRuleSource(_EdgeSampledSource):
    """The bixel chain rule with bixel weights taken from the edge's own profile.

    DAO's open-fraction model treats the leaf end as sharp. Here bixel ``k`` carries
    its mean transmission instead, ``w_k(x) = (1/pitch) int_k T(q; x) dq``, so

        dw_k/dx = sign * m_k / pitch,    m_k = int_k |dT/dx| dq
                                             = the drop of T0 across bixel k,

    and the gradient ``sum_k Dij_k dw_k/dx`` needs nothing beyond the bixel Dij
    DAO already uses — only a different ``dw/dx``. As a source: bixel ``k`` is drawn
    with probability ``m_k / (1 - T_min)`` and the ray placed uniformly inside it
    (one uniform: the bixel from the cumulative masses, the in-bixel position from
    the residual). The masses come from the exact chord geometry at the bixel
    boundaries, not from the inverse table. As ``bixel_pitch -> 0`` this is
    :class:`EdgeDerivativeSource`. The lattice convention is that of
    :class:`BixelChainRuleSource`.
    """

    def __init__(
        self,
        beam: ParallelBeamSource,
        stack: BeamLimitingStack,
        cross_sections: CrossSectionSource,
        parameter: EdgeParameter,
        *,
        bixel_pitch: float,
        bixel_origin: float = 0.0,
    ) -> None:
        """Integrate the edge profile over each bixel of the lattice it crosses."""
        super().__init__(beam, stack, cross_sections, parameter)
        if bixel_pitch <= 0.0:
            raise ValueError(f"bixel_pitch must be positive, got {bixel_pitch}")
        relative = (self._x - bixel_origin) / bixel_pitch
        n_bixels = math.ceil(self._span / bixel_pitch) + 1
        steps = np.arange(n_bixels)
        if self._sign > 0.0:
            index = math.floor(relative) + steps
            far_edge = bixel_origin + (index + 1) * bixel_pitch
        else:
            index = math.ceil(relative) - 1 - steps
            far_edge = bixel_origin + index * bixel_pitch
        depths = np.minimum(np.abs(far_edge - self._x), self._span)
        # Transmission just outside the block is 1 (a straight face's own plane
        # counts as inside, so start from the limit rather than from depth 0).
        profile = np.concatenate([[1.0], self._isolated_transmission(depths)])
        masses = np.maximum(-np.diff(profile), 0.0)
        keep = masses > 0.0
        self._lows = bixel_origin + index[keep] * bixel_pitch
        self._cdf = np.cumsum(masses[keep]) / masses[keep].sum()
        self._pitch = bixel_pitch

    @property
    def bixel_masses(self) -> tuple[_F64, _F64]:
        """``(bixel lower edges, normalized masses m_k / (1 - T_min))`` with m_k > 0."""
        masses = np.diff(np.concatenate([[0.0], self._cdf]))
        return np.asarray(self._lows, dtype=np.float64), np.asarray(masses, dtype=np.float64)

    def _q_for(self, fractions: _F64) -> _F64:
        k = np.minimum(np.searchsorted(self._cdf, fractions, side="right"), self._cdf.size - 1)
        lower = np.where(k > 0, self._cdf[np.maximum(k - 1, 0)], 0.0)
        mass = self._cdf[k] - lower
        residual = np.clip((fractions - lower) / mass, 0.0, 1.0)
        return np.asarray(self._lows[k] + self._pitch * residual, dtype=np.float64)


class RayFiniteDifferenceSource(Source):
    """The common-random-number central difference, as one reweighted run.

    Emits the forward beam's rays with weight ``(T(x + h) - T(x - h)) / 2h``: the
    two finite-difference runs share every history, so their difference is one run
    with a combined weight, and its batch sigma is the difference's sigma. Unbiased
    for the finite difference at step ``h`` (not for the derivative: ``O(h^2)``),
    for any beam. It spends most histories on rays the edge never touches — the
    reason it is the oracle here and not the estimator. As ``h -> 0`` its mean stays
    the finite difference (a jump is still caught) while its variance grows as
    ``1/h``; it does not become the pathwise derivative.
    """

    def __init__(
        self,
        beam: Source,
        stack: BeamLimitingStack,
        cross_sections: CrossSectionSource,
        parameter: EdgeParameter,
        *,
        step: float,
    ) -> None:
        """Build the transmission tables of the two displaced stacks."""
        if step <= 0.0:
            raise ValueError(f"step must be positive, got {step}")
        x = edge_value(stack, parameter)
        self._beam = beam
        self._step = step
        self._plus = _StackTransmission(
            with_edge(stack, parameter, x + step),
            cross_sections,
            beam.max_energy,
            _E_MIN,
            _N_MU_TABLE,
        )
        self._minus = _StackTransmission(
            with_edge(stack, parameter, x - step),
            cross_sections,
            beam.max_energy,
            _E_MIN,
            _N_MU_TABLE,
        )

    @property
    def max_energy(self) -> float:
        """The wrapped beam's maximum energy."""
        return self._beam.max_energy

    def _factors(self, energies: _F64, origins: _F64, directions: _F64) -> _F64:
        """Give the finite-difference weight factor per ray (one arithmetic, both routes)."""
        plus = self._plus.factors(energies, origins, directions)
        minus = self._minus.factors(energies, origins, directions)
        return np.asarray((plus - minus) / (2.0 * self._step), dtype=np.float64)

    def emit(self, rng_state: RNGState) -> Primary:
        """Emit the beam's primary with the finite-difference weight; no extra draws."""
        primary = self._beam.emit(rng_state)
        factor = self._factors(
            np.array([primary.energy]),
            np.array([[primary.x, primary.y, primary.z]]),
            np.array([[primary.ux, primary.uy, primary.uz]]),
        )
        return primary._replace(weight=primary.weight * float(factor[0]))

    def sample_batch(self, seed: int, history_offset: int, n: int) -> dict[str, NDArray[Any]]:
        """Return the beam's batch with the weight column reweighted (vectorized)."""
        columns = self._beam.sample_batch(seed, history_offset, n)
        origins = np.stack([columns["x"], columns["y"], columns["z"]], axis=1).astype(np.float64)
        directions = np.stack([columns["ux"], columns["uy"], columns["uz"]], axis=1).astype(
            np.float64
        )
        factors = self._factors(columns["energy"].astype(np.float64), origins, directions)
        out = dict(columns)
        out["weight"] = (columns["weight"].astype(np.float64) * factors).astype(np.float32)
        return out


class PathwiseDerivativeSource(Source):
    """What autodiff of the whole simulation returns: ``dT/dx`` at each fixed ray.

    Emits the forward beam's rays with weight

        w_beam * dT/dx = w_beam * T(ray) * (-(mu/rho) rho) * d(chord_block)/dx,

    the chord derivative of the parameter's block taken by Warp's tape
    (:func:`pyradmc.backends.warp.aperture_ad.edge_chord_gradients`). Because the
    transport after the stack is independent of ``x``, this is exactly the
    gradient a fully taped run would produce, if the transport kernels could be
    taped at all. Valid for any beam, divergent included: the derivative is per
    ray, at that ray's direction.

    It is unbiased only where ``T`` is continuous in ``x`` along every ray — a
    rounded tip, or a straight face crossed obliquely — and there its variance
    diverges (logarithmically) at a tip's apex, where the chord grows like
    ``sqrt(delta)``. Where the beam hits a straight face end-on, ``T`` jumps, the
    tape returns zero and the whole derivative (the boundary term) is lost. Needs
    the ``warp`` extra; the energy uses ``cross_sections`` directly, which agrees
    with the stack tables at a monoenergetic beam's energy (a table node).
    """

    def __init__(
        self,
        beam: Source,
        stack: BeamLimitingStack,
        cross_sections: CrossSectionSource,
        parameter: EdgeParameter,
        *,
        device: str = "cpu",
    ) -> None:
        """Bind the forward transmission and the parameter's isolated block."""
        from pyradmc.backends.warp.aperture_ad import edge_chord_gradients

        self._chord_gradients = edge_chord_gradients
        self._beam = beam
        self._frame = stack.frame
        self._block = isolated_block(stack, parameter).devices[0]
        self._side = parameter.side
        self._device = device
        self._cross_sections = cross_sections
        self._forward = _StackTransmission(
            stack, cross_sections, beam.max_energy, _E_MIN, _N_MU_TABLE
        )

    @property
    def max_energy(self) -> float:
        """The wrapped beam's maximum energy."""
        return self._beam.max_energy

    def _factors(self, energies: _F64, origins: _F64, directions: _F64) -> _F64:
        """``dT/dx`` per ray: one arithmetic for both engine routes."""
        p_local, d_local = self._frame.to_local(origins, directions)
        _, d_chord = self._chord_gradients(
            self._block, self._side, p_local, d_local, device=self._device
        )
        unique, inverse = np.unique(energies, return_inverse=True)
        mu = (
            np.array(
                [
                    self._cross_sections.mu_over_rho_total(float(e), self._block.material)
                    for e in unique
                ]
            )[inverse]
            * self._block.density
        )
        transmission = self._forward.factors(energies, origins, directions)
        return np.asarray(-mu * transmission * d_chord, dtype=np.float64)

    def emit(self, rng_state: RNGState) -> Primary:
        """Emit the beam's primary with the pathwise weight; no extra draws."""
        primary = self._beam.emit(rng_state)
        factor = self._factors(
            np.array([primary.energy]),
            np.array([[primary.x, primary.y, primary.z]]),
            np.array([[primary.ux, primary.uy, primary.uz]]),
        )
        return primary._replace(weight=primary.weight * float(factor[0]))

    def sample_batch(self, seed: int, history_offset: int, n: int) -> dict[str, NDArray[Any]]:
        """Return the beam's batch reweighted by one taped launch over all its rays."""
        columns = self._beam.sample_batch(seed, history_offset, n)
        origins = np.stack([columns["x"], columns["y"], columns["z"]], axis=1).astype(np.float64)
        directions = np.stack([columns["ux"], columns["uy"], columns["uz"]], axis=1).astype(
            np.float64
        )
        factors = self._factors(columns["energy"].astype(np.float64), origins, directions)
        out = dict(columns)
        out["weight"] = (columns["weight"].astype(np.float64) * factors).astype(np.float32)
        return out
