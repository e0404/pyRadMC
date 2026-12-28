r"""The analytic air passage: one sampled crossing of a homogeneous air slab.

Pure scalar functions (AGENTS.md section 2.5), the physics of the ``"analytic"``
air-gap model (:mod:`pyradmc.physics_options`). A charged particle that starts in
the air outside the transport grid, upstream of it, is not transported through the
air step by step. It is moved to the grid surface in one crossing, with its
position and direction perturbed by multiple scattering in the Fermi-Eyges
solution for a homogeneous slab. The linear scattering power :math:`T` is the
growth of the mean square of the *polar* angle, :math:`d\langle\theta^2\rangle/ds`,
as :meth:`~pyradmc.data.interface.CrossSectionSource.scattering_power` defines it
and the transport loop's hinge samples it; each projected plane carries half of
it. Per projected plane, over a path :math:`L`,

.. math::

    \langle \theta_x^2 \rangle = \tfrac12 T L, \qquad
    \langle x \theta_x \rangle = \tfrac14 T L^2, \qquad
    \langle x^2 \rangle = \tfrac16 T L^3,

a bivariate normal with correlation :math:`\sqrt3/2` whatever :math:`T` and
:math:`L` (Eyges, Phys. Rev. 74, 1534 (1948), doi:10.1103/PhysRev.74.1534; the
projected moments :math:`A_0, A_1, A_2` of ICRU Report 35). It is sampled as
:math:`\theta_x = \sqrt{TL/2}\, z_a` and
:math:`x = \tfrac12 L \theta_x + \sqrt{T L^3 / 24}\, z_b` from two standard
normals.

Stated approximations of the model, named here where its physics is: **Gaussian
small-angle scattering** (no single-scattering tail), with ``T`` held at one
energy over the path and the slope taken as the tangent of the angle; **no
secondaries** in the air (delta rays and bremsstrahlung made there are not
transported; their energy is the particle's mean loss, booked as escaped by the
caller); and **mean energy loss** without straggling. The caller evaluates ``T``
and the loss; the transport loops say where.
"""

from __future__ import annotations

import math

from pyradmc.physics.direction import perpendicular_frame
from pyradmc.rng import RNGState, uniform

__all__ = ["air_passage", "sample_fermi_eyges_plane"]

_BOX_MULLER_FLOOR = 1.0e-30  # keeps the logarithm finite at a zero uniform (float32 too)


def sample_fermi_eyges_plane(
    scattering_power: float, length: float, rng_state: RNGState
) -> tuple[float, float]:
    """Sample one plane's ``(offset, slope)`` after a homogeneous slab; two uniforms.

    The plane takes half of the polar mean square (module docstring), so two
    planes together give the polar mean square ``<theta^2> = T L``.

    Parameters
    ----------
    scattering_power
        Linear scattering power :math:`T` in rad^2/cm: the mass scattering power
        times the air density: the polar angle's ``d<theta^2>/ds``.
    length
        Path length :math:`L` through the air, cm.
    rng_state
        Per-history RNG state; consumes exactly two uniforms, whatever the inputs.
    """
    r = math.sqrt(-2.0 * math.log(max(uniform(rng_state), _BOX_MULLER_FLOOR)))
    phi = 2.0 * math.pi * uniform(rng_state)
    slope = 0.0
    offset = 0.0
    if scattering_power > 0.0 and length > 0.0:
        slope = math.sqrt(0.5 * scattering_power * length) * r * math.cos(phi)
        offset = 0.5 * length * slope + math.sqrt(
            scattering_power * length * length * length / 24.0
        ) * (r * math.sin(phi))
    return offset, slope


def air_passage(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    length: float,
    offset_1: float,
    slope_1: float,
    offset_2: float,
    slope_2: float,
) -> tuple[float, float, float, float, float, float]:
    """Move a particle ``length`` along ``u`` and apply the sampled plane offsets.

    The planes are those of :func:`~pyradmc.physics.direction.perpendicular_frame`
    of the incoming direction ``u``: the end point is
    ``p + length u + offset_1 e1 + offset_2 e2`` and the direction is
    ``u + slope_1 e1 + slope_2 e2``, normalized. Returns ``(x, y, z, ux, uy, uz)``.
    """
    e1x, e1y, e1z, e2x, e2y, e2z = perpendicular_frame(ux, uy, uz)
    px = x + length * ux + offset_1 * e1x + offset_2 * e2x
    py = y + length * uy + offset_1 * e1y + offset_2 * e2y
    pz = z + length * uz + offset_1 * e1z + offset_2 * e2z
    dx = ux + slope_1 * e1x + slope_2 * e2x
    dy = uy + slope_1 * e1y + slope_2 * e2y
    dz = uz + slope_1 * e1z + slope_2 * e2z
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    return px, py, pz, dx / norm, dy / norm, dz / norm
