r"""Goudsmit-Saunderson multiple-scattering deflection: angular sampling.

Pure scalar functions (AGENTS.md section 2.5). The target distribution is the
Goudsmit-Saunderson law for arbitrary path lengths; its finite-bin tables and
their planar or legacy construction carry the approximations named in the
data module. Unlike the Gaussian instrument in :mod:`pyradmc.physics.msc`,
it represents the single-scattering tail.
The construction of the table lives in
:mod:`pyradmc.data.goudsmit_saunderson`; the data that selects it is reached
through :meth:`~pyradmc.data.interface.CrossSectionSource.sample_gs_cos_theta`,
the same split the coherent form-factor sampler uses (AGENTS.md section 2.6).

**The table is in a scaled deflection** ``w = (1 - mu) / <1 - mu>``, held as bin
averages over equal-probability bins and normalized so that ``<w> = 1``. That is
not a storage convenience, it is what keeps the model anchored: the table is
looked up at a *binned* screening parameter and step length, and rescaling by the
caller's exact ``<1 - cos theta> = 1 - e^{-<theta^2>/2}`` makes the first moment
come out exact regardless of how coarse the binning is. ``<1 - cos>`` is the
anchor rather than ``<theta^2>`` because it is the moment Goudsmit-Saunderson
theory pins exactly (``<cos> = e^{-Lambda G_1}``) and the one the mass scattering
power encodes; ``<theta^2>`` is tail-dominated for a heavy-tailed law. Table
resolution therefore perturbs only the *shape* of the deflection — never its
strength — so a transport-level comparison against the Gaussian hinge measures
the large-angle tail that Goudsmit-Saunderson adds, and not a residual
mis-scaling of the table.

Goudsmit & Saunderson, Phys. Rev. 57, 24 (1940), doi:10.1103/PhysRev.57.24.
"""

from __future__ import annotations

import math

from pyradmc.data.handles import Table1D, Table3D
from pyradmc.rng import RNGState, uniform

__all__ = ["sample_gs_cos_theta_bilinear", "sample_gs_cos_theta_grid"]


def sample_gs_cos_theta_bilinear(
    row_00: Table1D,
    row_10: Table1D,
    row_01: Table1D,
    row_11: Table1D,
    tx: float,
    ty: float,
    n_u: int,
    mean_square_angle: float,
    rng_state: RNGState,
) -> float:
    r"""Sample a deflection cosine, interpolating between four neighbouring tables.

    The table is irreducibly two-dimensional in ``(eta, <theta^2>)`` — measured,
    the shape varies by 0.11 to 1.04 in probability-weighted relative terms
    across the ranges real transport spans, and it does not collapse onto a
    single parameter. Resolving that by *refining* the grid is quadratic in cost:
    the resolution the shape test demands under nearest-bin lookup runs to tens
    of megabytes, against the kilobyte-scale L1 residency that makes this
    engine's other tables fast.

    Interpolating between coarse tables attacks the same error for four loads and
    a blend, and is what texture hardware would do natively if the tables later
    move to the GPU. Only the *sampled node* is blended, never a whole table, so
    the cost is per-sample constant.

    Safe for the anchoring by construction: each row is normalized to unit mean,
    and the bilinear weights sum to one, so the blend also has unit mean. The
    deflection's strength therefore stays exactly the caller's
    ``<1 - cos theta>`` regardless of where between the grid nodes this lands —
    interpolation moves the distribution's *shape* only.

    **The widest bin is continuous where its row says so.** Each row ends in a
    parameter ``t`` (:func:`pyradmc.data.goudsmit_saunderson.gs_widest_bin_tail`),
    blended like the entries. For ``t > 0`` the widest bin (index 0) is drawn from
    the truncated Rutherford law ``p(w) proportional to w^-2`` spanning a factor
    ``e^t``, with the blended entry as its mean,

    .. math::

        w = w_0 \, \frac{e^t - 1}{t\,(1 + f\,(e^t - 1))},

    ``f`` the uniform's position inside the bin (``f = 0`` the widest). That law
    has unit mean for every ``t``, so the anchoring above still holds exactly,
    and it reuses the bin's uniform, so the one-uniform contract holds too. The
    approximation it states is named at ``gs_widest_bin_tail``: the bin is the
    single-scattering tail, which an atom cannot represent under repeated short
    steps. Both planar and legacy nodes now fit that law where their tail edge
    is positive; t = 0 retains the atom when no positive-edge fit is possible.

    Parameters
    ----------
    row_00, row_10, row_01, row_11
        Grid rows at the four bracketing corners, ordered
        ``(eta_lo, theta2_lo)``, ``(eta_hi, theta2_lo)``, ``(eta_lo, theta2_hi)``,
        ``(eta_hi, theta2_hi)``: ``n_u`` scaled-deflection entries, then ``t``.
    tx, ty
        Fractional position between the bracketing nodes in ``eta`` and
        ``<theta^2>`` respectively, each in ``[0, 1]``.
    n_u
        Equal-probability bins per row (the row holds ``n_u + 1`` entries).
    mean_square_angle
        The substep's ``<theta^2> = T rho s`` in rad^2.
    rng_state
        Per-history RNG state; one uniform, as the Gaussian hinge takes.
    """
    if mean_square_angle <= 0.0:
        return 1.0
    u = uniform(rng_state) * float(n_u)
    index = int(u)
    if index > n_u - 1:
        index = n_u - 1

    w_lo = float(row_00[index]) * (1.0 - tx) + float(row_10[index]) * tx
    w_hi = float(row_01[index]) * (1.0 - tx) + float(row_11[index]) * tx
    w = w_lo * (1.0 - ty) + w_hi * ty

    if index == 0:
        t_lo = float(row_00[n_u]) * (1.0 - tx) + float(row_10[n_u]) * tx
        t_hi = float(row_01[n_u]) * (1.0 - tx) + float(row_11[n_u]) * tx
        t = t_lo * (1.0 - ty) + t_hi * ty
        if t > 0.0:
            spread = math.expm1(t)
            w = w * spread / (t * (1.0 + u * spread))

    one_minus_cos = -math.expm1(-0.5 * mean_square_angle)
    return max(-1.0, 1.0 - w * one_minus_cos)


def sample_gs_cos_theta_grid(
    grid: Table3D,
    ix0: int,
    iy0: int,
    n_eta: int,
    n_theta2: int,
    n_u: int,
    fx: float,
    fy: float,
    mean_square_angle: float,
    rng_state: RNGState,
) -> float:
    r"""Sample a deflection cosine from an eagerly built rectangle of tables.

    The flat-grid face of :func:`sample_gs_cos_theta_bilinear`, for backends
    that upload the whole node window at once
    (:func:`pyradmc.data.goudsmit_saunderson.build_gs_grid`) instead of
    memoizing rows lazily: it selects the four bracketing rows by the same
    integer-node keying the reference sampler uses —
    ``floor(log(key) * bins_per_log)``, offset into the window — and delegates
    the blend, so the two lookups are one code path, not two implementations.

    Keys outside the window clamp to the edge node pair. A correctly derived
    window is never exceeded (the coverage is test-pinned from the flattened
    transport tables), so the clamp only guards float dust at the edges; and
    because every row is unit-mean, clamping perturbs only the deflection's
    shape — the strength stays the caller's exact ``<1 - cos theta>``.

    Parameters
    ----------
    grid
        The row rectangle, ``(n_eta, n_theta2, n_u + 1)``; ``grid[i, j]`` is the
        row at integer node ``(ix0 + i, iy0 + j)``: its scaled-deflection table,
        then its widest-bin parameter.
    ix0, iy0
        Integer node indices of the window origin.
    n_eta, n_theta2
        Window extent in nodes along each axis.
    n_u
        Equal-probability bins per row.
    fx, fy
        Fractional grid coordinates of the query,
        ``log(eta) * bins_per_log`` and ``log(<theta^2>) * bins_per_log``
        (the caller applies the theta2 floor before taking the log).
    mean_square_angle
        The substep's ``<theta^2> = T rho s`` in rad^2.
    rng_state
        Per-history RNG state; one uniform, as the Gaussian hinge takes.
    """
    ix = int(math.floor(fx)) - ix0  # noqa: RUF046  (floor returns float under Warp)
    iy = int(math.floor(fy)) - iy0  # noqa: RUF046  (floor returns float under Warp)
    ix = min(max(ix, 0), n_eta - 2)
    iy = min(max(iy, 0), n_theta2 - 2)
    tx = min(max(fx - float(ix0 + ix), 0.0), 1.0)
    ty = min(max(fy - float(iy0 + iy), 0.0), 1.0)
    return sample_gs_cos_theta_bilinear(
        grid[ix, iy],
        grid[ix + 1, iy],
        grid[ix, iy + 1],
        grid[ix + 1, iy + 1],
        tx,
        ty,
        n_u,
        mean_square_angle,
        rng_state,
    )
