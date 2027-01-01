r"""Ion energy loss, scattering and nuclear kinematics.

Pure scalar functions (AGENTS.md 2.5), shared by the reference loop
(:mod:`pyradmc.transport.ion`) and the Warp kernel. Deflections are returned as
:math:`1 - \cos\theta`, which single precision can hold at milliradians.
"""

from __future__ import annotations

import math

from pyradmc.data.handles import Table2D, Table3D
from pyradmc.rng import RNGState, uniform

__all__ = [
    "ion_grid_node",
    "ion_grid_value",
    "nucleus_elastic",
    "proton_proton_elastic",
    "sample_emission",
    "sample_emission_count",
    "sample_energy_loss",
    "sample_exponential_cosine",
    "sample_hard_deflection",
    "sample_ion_spot",
    "sample_soft_deflection",
    "spectrum_node",
]


def ion_grid_node(eps: float, log_min: float, inv_dlog: float, n: int) -> tuple[int, float]:
    """Lower node and weight of ``eps`` on a logarithmic grid, clamped to its ends."""
    t = (math.log(eps) - log_min) * inv_dlog
    t = min(max(t, 0.0), float(n - 1))
    i = min(int(t), n - 2)
    return i, t - float(i)


def ion_grid_value(values: Table3D, row: int, i: int, w: float, column: int) -> float:
    """One quantity of an :class:`~pyradmc.data.ions.tables.IonTables` row at a node."""
    return float(values[row, i, column]) * (1.0 - w) + float(values[row, i + 1, column]) * w


def spectrum_node(at: float, first: float, per_node: float, n: int) -> tuple[int, float]:
    """Lower node and weight of a spectrum for position ``at`` on the ion tables' energy grid.

    ``at`` is a node of :func:`ion_grid_node` plus its weight. The ``n`` nodes start at position
    ``first`` and lie ``1 / per_node`` apart; energies outside go to the nearest one.
    """
    t = min(max((at - first) * per_node, 0.0), float(n - 1))
    j = min(int(t), n - 2)
    return j, t - float(j)


def sample_energy_loss(
    mean: float, variance: float, third: float, energy: float, rng_state: RNGState
) -> float:
    r"""Sample a step's energy loss from its first three cumulants; two uniforms.

    A shifted log-normal, the shape Chibani used for Vavilov's distribution (Med. Phys.
    29 (2002) 2374, doi:10.1118/1.1507780), here fixed by the cumulants: with skewness
    :math:`g = k_3 / k_2^{3/2}` and :math:`w` the root of :math:`(w + 2)^2 (w - 1) = g^2`,

    .. math::

        \Delta = k_1 + \sqrt{\frac{k_2}{w - 1}}
            \left(e^{\sqrt{\ln w}\,z - \ln w / 2} - 1\right).

    Cumulants add over independent steps, so a track's loss distribution does not depend
    on how it was cut, to third order. Below ``g = 0.03`` it is a Gaussian. Stated
    approximation: the fourth and higher cumulants are the log-normal's. The result is
    clamped to ``[0, energy]``.
    """
    r = math.sqrt(-2.0 * math.log(1.0 - uniform(rng_state)))
    z = r * math.cos(2.0 * math.pi * uniform(rng_state))
    sd = math.sqrt(variance)
    loss = mean + sd * z
    if third > 0.03 * variance * sd:
        g2 = third / (variance * sd)
        g2 = g2 * g2
        q = math.pow(1.0 + 0.5 * g2 + math.sqrt(g2 + 0.25 * g2 * g2), 1.0 / 3.0)
        w = q + 1.0 / q - 1.0
        log_w = math.log(w)
        loss = mean + sd / math.sqrt(w - 1.0) * (math.exp(math.sqrt(log_w) * z - 0.5 * log_w) - 1.0)
    return min(max(loss, 0.0), energy)


def sample_soft_deflection(mean_square_angle: float, rng_state: RNGState) -> float:
    r"""Condensed Gaussian deflection: :math:`\theta^2` exponential; one uniform.

    Returns :math:`\theta^2/2`, i.e. ``1 - cos`` in the small-angle limit the model is
    stated for (Eyges, Phys. Rev. 74 (1948) 1534, doi:10.1103/PhysRev.74.1534).
    """
    return min(2.0, -0.5 * mean_square_angle * math.log(1.0 - uniform(rng_state)))


def sample_hard_deflection(lower: float, upper: float, chi_a2: float, rng_state: RNGState) -> float:
    r"""One discrete Coulomb event; one uniform.

    :math:`dN/d\theta^2 \propto (\theta^2 + \chi_a^2)^{-2}` between ``lower`` and
    ``upper``, both given as :math:`\theta^2 + \chi_a^2`, inverted in its reciprocal.
    Returns :math:`\theta^2 / 2` as ``1 - cos``.
    """
    u = uniform(rng_state)
    theta2 = 1.0 / (u / lower + (1.0 - u) / upper) - chi_a2
    return min(2.0, max(0.0, 0.5 * theta2))


def _one_minus_cos_from_tan2(tan2: float) -> float:
    """``1 - cos`` of a forward angle from its squared tangent, without cancellation."""
    root = math.sqrt(1.0 + tan2)
    return tan2 / (root * (1.0 + root))


def proton_proton_elastic(
    energy: float, mass: float, rng_state: RNGState
) -> tuple[float, float, float, float]:
    r"""Elastic scattering on a free proton, isotropic in the centre of mass.

    With :math:`u = \sin^2(\theta^*/2)` uniform, equal masses give exactly
    :math:`T_2 = u T`, :math:`T_1 = (1 - u) T` and
    :math:`\tan^2\theta_1 = u / ((1 - u)\gamma^2)`,
    :math:`\tan^2\theta_2 = (1 - u) / (u \gamma^2)`, :math:`\gamma^2 = 1 + T / 2m`.
    Stated approximation: isotropy (the measured distribution is flat within a few
    percent outside the Coulomb peak below 300 MeV). Returns ``(T1, 1 - cos1, T2, 1 -
    cos2)``; the azimuths are opposite. One uniform.
    """
    u = min(max(uniform(rng_state), 1.0e-6), 1.0 - 1.0e-6)
    gamma2 = 1.0 + 0.5 * energy / mass
    first = _one_minus_cos_from_tan2(u / ((1.0 - u) * gamma2))
    second = _one_minus_cos_from_tan2((1.0 - u) / (u * gamma2))
    return energy * (1.0 - u), first, energy * u, second


def nucleus_elastic(
    energy: float,
    slope: float,
    wide_share: float,
    wide_slope: float,
    target_mass: float,
    mass: float,
    rng_state: RNGState,
) -> tuple[float, float, float]:
    r"""Nuclear elastic scattering, ``|t|`` drawn from one of two exponentials.

    A share ``wide_share`` of the events has :math:`p \propto e^{-c|t|}` with ``c =
    wide_slope``, the rest :math:`e^{-b|t|}` with ``b = slope``
    (:func:`pyradmc.data.ions.nuclear.elastic_shape`). :math:`|t| = 2 M T_r` fixes the
    recoil energy and, with :math:`q^2 = |t| + T_r^2`, the angle. ``|t|`` is truncated at
    backscattering. Returns ``(T', 1 - cos, T_r)``; two uniforms.
    """
    p2 = energy * (energy + 2.0 * mass)
    s = mass * mass + target_mass * target_mass + 2.0 * (energy + mass) * target_mass
    t_max = 4.0 * p2 * target_mass * target_mass / s
    b = slope
    if uniform(rng_state) < wide_share:
        b = wide_slope
    u = uniform(rng_state)
    t = -math.log(1.0 - u * (1.0 - math.exp(-b * t_max))) / b
    recoil = 0.5 * t / target_mass
    out = energy - recoil
    p_in = math.sqrt(p2)
    p_out = math.sqrt(out * (out + 2.0 * mass))
    # p_in - p_out without cancellation.
    drop = recoil * (energy + out + 2.0 * mass) / (p_in + p_out)
    x = (t + recoil * recoil - drop * drop) / (2.0 * p_in * p_out)
    return out, min(2.0, max(0.0, x)), recoil


def sample_exponential_cosine(slope: float, rng_state: RNGState) -> float:
    r"""``1 - cos`` from :math:`p(\mu) \propto e^{a \mu}`; one uniform."""
    a = max(slope, 1.0e-2)
    u = uniform(rng_state)
    return min(2.0, max(0.0, -math.log(1.0 - u * (1.0 - math.exp(-2.0 * a))) / a))


def sample_emission_count(mean: float, rng_state: RNGState) -> int:
    """Integer multiplicity with the given mean: its floor, or one more. One uniform."""
    return int(mean + uniform(rng_state))


def sample_emission(
    quantiles: Table3D, slopes: Table3D, row: int, i: int, w: float, n: int, rng_state: RNGState
) -> tuple[float, float]:
    """Energy share and ``1 - cos`` of one inelastic product; three uniforms.

    ``quantiles[row, node]`` is an inverse CDF on ``n`` equal steps. The energy node is
    chosen at random with the interpolation weight, so a spectrum keeps its edge.
    """
    node = i
    if w > uniform(rng_state):
        node = i + 1
    t = uniform(rng_state) * float(n)
    k = min(int(t), n - 1)
    f = t - float(k)
    x = float(quantiles[row, node, k]) * (1.0 - f) + float(quantiles[row, node, k + 1]) * f
    a = float(slopes[row, node, k]) * (1.0 - f) + float(slopes[row, node, k + 1]) * f
    return x, sample_exponential_cosine(a, rng_state)


def _spectrum_bin(cdf: Table2D, row: int, n: int, u: float) -> int:
    """First bin whose cumulative probability reaches ``u``."""
    lo = int(0)  # noqa: UP018, RUF046 - a dynamic loop variable for Warp
    hi = int(n - 1)
    while lo < hi:
        mid = (lo + hi) // 2
        if float(cdf[row, mid]) < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def sample_ion_spot(
    spots: Table2D, edges: Table2D, cdf: Table2D, n_bins: int, spot: int, rng_state: RNGState
) -> tuple[float, float, float, float, float, float, float]:
    """Phase-space sample of one spot: ``(T, x, y, z, ux, uy, uz)``; six uniforms.

    The bi-Gaussian emittance of :mod:`pyradmc.geometry.ion_spot`, whose module
    docstring has the model and the column layout of ``spots``.
    """
    r1 = math.sqrt(-2.0 * math.log(1.0 - uniform(rng_state)))
    a1 = 2.0 * math.pi * uniform(rng_state)
    r2 = math.sqrt(-2.0 * math.log(1.0 - uniform(rng_state)))
    a2 = 2.0 * math.pi * uniform(rng_state)
    u1 = uniform(rng_state)
    u2 = uniform(rng_state)
    z1u = r1 * math.cos(a1)
    z1v = r1 * math.sin(a1)
    cu = float(spots[spot, 18])
    cv = float(spots[spot, 19])
    off_u = float(spots[spot, 14]) * z1u
    off_v = float(spots[spot, 15]) * z1v
    tilt_u = float(spots[spot, 16]) * (
        cu * z1u + math.sqrt(max(0.0, 1.0 - cu * cu)) * r2 * math.cos(a2)
    )
    tilt_v = float(spots[spot, 17]) * (
        cv * z1v + math.sqrt(max(0.0, 1.0 - cv * cv)) * r2 * math.sin(a2)
    )
    x = float(spots[spot, 2]) + off_u * float(spots[spot, 8]) + off_v * float(spots[spot, 11])
    y = float(spots[spot, 3]) + off_u * float(spots[spot, 9]) + off_v * float(spots[spot, 12])
    z = float(spots[spot, 4]) + off_u * float(spots[spot, 10]) + off_v * float(spots[spot, 13])
    dx = float(spots[spot, 5]) + tilt_u * float(spots[spot, 8]) + tilt_v * float(spots[spot, 11])
    dy = float(spots[spot, 6]) + tilt_u * float(spots[spot, 9]) + tilt_v * float(spots[spot, 12])
    dz = float(spots[spot, 7]) + tilt_u * float(spots[spot, 10]) + tilt_v * float(spots[spot, 13])
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    row = int(float(spots[spot, 20]))
    if row >= 0:
        k = _spectrum_bin(cdf, row, n_bins, u1)
        low = float(edges[row, k])
        return (low + (float(edges[row, k + 1]) - low) * u2, x, y, z,
                dx / norm, dy / norm, dz / norm)  # fmt: skip
    gauss = math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)
    energy = float(spots[spot, 0]) + float(spots[spot, 1]) * min(max(gauss, -5.0), 5.0)
    return energy, x, y, z, dx / norm, dy / norm, dz / norm
