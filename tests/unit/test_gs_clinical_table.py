"""Clinical GS construction and step invariance against spherical moments.

Deterministic quadrature, not a Monte Carlo gate. The clinical study measured
the composed P2/P10 deficits within 0.87/0.53%; the predeclared bound is 1%.
See docs/decisions.md, "Clinical-screening GS nodes, 2026-12-10".
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import eval_legendre

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc.data.materials import CORTICAL_BONE, MATERIALS, WATER
from tests.unit.test_gs_vhee_table import closed_form_moments

_Q, _W = np.polynomial.legendre.leggauss(128)


def deficits(row: np.ndarray, theta2: float, ells: tuple[int, ...] = (1, 2, 10)) -> np.ndarray:
    """Integrate 1-P_l of the actual bin law, including its tail (default l = 1, 2, 10)."""
    anchor = -math.expm1(-theta2 / 2.0)
    y = row[:-1] * anchor
    t = float(row[-1])
    v = (_Q + 1.0) / 2.0
    if t > 0.0:
        em = math.expm1(t)
        tail = np.minimum(2.0, y[0] * em * np.exp(-v * t) / t)
        weight = _W * 0.5 * t * np.exp(v * t) / em
    else:
        tail, weight = np.array([y[0]]), np.ones(1)
    return np.array(
        [
            (
                (y[1:] if ell == 1 else 1.0 - eval_legendre(ell, 1.0 - y[1:])).sum()
                + np.dot(tail if ell == 1 else 1.0 - eval_legendre(ell, 1.0 - tail), weight)
            )
            / y.size
            for ell in ells
        ]
    )


def test_clinical_composition_preserves_the_angular_moments() -> None:
    """20 MeV water, Lambda 100: legacy P10 deficit was 24.6% high."""
    eta = gs.moliere_screening(MATERIALS[WATER].composition, 20.0)
    theta2 = 200.0 * gs.first_transport_moment(eta)
    exact = -np.expm1(-100.0 * closed_form_moments(eta, 10)[[1, 2, 10]])
    ratio = deficits(gs.gs_node_row(eta, theta2), theta2) / exact
    assert ratio[0] == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(ratio[1:], 1.0, atol=0.02, rtol=0.0)


def test_planar_selection_stops_at_both_clinical_boundaries() -> None:
    """The angular limit is inclusive; the composition/series limit is strict."""
    eta = gs.moliere_screening(MATERIALS[WATER].composition, 1.0)
    assert gs.uses_planar_construction(eta, 0.03)
    assert not gs.uses_planar_construction(eta, np.nextafter(0.03, math.inf))
    eta = gs.moliere_screening(MATERIALS[WATER].composition, 6.0)
    g1 = gs.first_transport_moment(eta)
    assert gs.uses_planar_construction(eta, 2.0 * 299.0 * g1)
    assert not gs.uses_planar_construction(eta, 2.0 * 301.0 * g1)


@pytest.mark.parametrize(("energy", "lam"), [(1.0, 299.0), (6.0, 520.0)])
def test_remaining_legacy_nodes_keep_body_bins_but_spread_the_tail(
    energy: float, lam: float
) -> None:
    eta = gs.moliere_screening(MATERIALS[WATER].composition, energy)
    theta2 = 2.0 * lam * gs.first_transport_moment(eta)
    assert not gs.uses_planar_construction(eta, theta2)
    raw = 1.0 - gs._gs_raw_cosines(eta, theta2, gs._GS_TABLE_MU_BINS)
    means = raw.reshape(512, -1).mean(axis=1)
    row = gs.gs_node_row(eta, theta2)
    np.testing.assert_array_equal(row[:-1], means / means.mean())
    t = float(row[-1])
    assert t > 0.0
    anchor = -math.expm1(-theta2 / 2.0)
    assert row[0] * anchor * math.expm1(t) / t <= 2.0 * (1.0 + 1e-12)
    assert deficits(row, theta2)[0] == pytest.approx(anchor, rel=1e-12)


def _blended_row(eta: float, theta2: float) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """The sampler's bilinear blend of the four bracketing rows, and their nodes."""
    fx, fy = math.log(eta) * 4.0, math.log(theta2) * 4.0
    ix, iy = math.floor(fx), math.floor(fy)
    tx, ty = fx - ix, fy - iy
    corners = [
        (ix, iy, (1.0 - tx) * (1.0 - ty)),
        (ix + 1, iy, tx * (1.0 - ty)),
        (ix, iy + 1, (1.0 - tx) * ty),
        (ix + 1, iy + 1, tx * ty),
    ]
    row = sum(
        weight * gs.gs_node_row(math.exp(i / 4.0), math.exp(j / 4.0)) for i, j, weight in corners
    )
    return row, [(math.exp(i / 4.0), math.exp(j / 4.0)) for i, j, _ in corners]


@pytest.mark.parametrize("material", [WATER, CORTICAL_BONE])
@pytest.mark.parametrize("energy", [6.0, 20.0])
def test_clinical_step_composition_matches_the_spherical_law(material: int, energy: float) -> None:
    """Bilinear rows; <P_l> after n steps is the nth power of one-step <P_l>."""
    eta = gs.moliere_screening(MATERIALS[material].composition, energy)
    total = 2000.0 * gs.first_transport_moment(eta)
    exact = -np.expm1(-1000.0 * closed_form_moments(eta, 10)[[1, 2, 10]])
    for steps in (1, 4, 10, 100):
        theta2 = total / steps
        row, _ = _blended_row(eta, theta2)
        got = -np.expm1(steps * np.log1p(-deficits(row, theta2)))
        assert got[0] / exact[0] == pytest.approx(1.0, abs=1e-6)
        np.testing.assert_allclose(got[1:] / exact[1:], 1.0, atol=0.01, rtol=0.0)


@pytest.mark.parametrize("material", [WATER, CORTICAL_BONE])
@pytest.mark.parametrize("energy", [12.0, 20.0])
def test_series_node_steps_compose_to_the_spherical_law(material: int, energy: float) -> None:
    """Short steps on converged-series nodes (Lambda >= 300) compose correctly.

    Most clinical substeps key series nodes, where the 2026-12-10 change only
    replaced the widest-bin atom by the fitted tail. Lambda 3e4 split into
    3/10/30 steps, every bracketing node a series node: the atom composed into
    extra wide-angle scattering, up to +5.2% in 1-P_l (l = 2, 3, 5, 10) at 30
    steps and above 1% at 30 steps in every case here; the fitted tail
    measured at most 0.33%. The bound is the 1% of the composition test above.
    See docs/decisions.md, "Series-node tail check, 2026-12-14".
    """
    eta = gs.moliere_screening(MATERIALS[material].composition, energy)
    lam_total = 3.0e4
    ells = (2, 3, 5, 10)
    moments = closed_form_moments(eta, max(ells))
    total = 2.0 * lam_total * moments[1]
    exact = -np.expm1(-lam_total * moments[list(ells)])
    for steps in (3, 10, 30):
        theta2 = total / steps
        row, nodes = _blended_row(eta, theta2)
        for eta_node, theta2_node in nodes:
            lam_node = 0.5 * theta2_node / gs.first_transport_moment(eta_node)
            assert lam_node >= gs._SERIES_MIN_LAMBDA, (steps, lam_node)
            assert not gs.uses_planar_construction(eta_node, theta2_node), (steps, theta2_node)
        got = -np.expm1(steps * np.log1p(-deficits(row, theta2, ells)))
        np.testing.assert_allclose(got / exact, 1.0, atol=0.01, rtol=0.0, err_msg=f"{steps}")


def test_version_two_grids_cannot_supply_clinical_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same 513-entry layout does not make the old clinical physics reusable."""
    key = gs._grid_cache_key()
    # Version 2's complete construction identity, before the clinical criterion.
    old = (2, *key[1:15])
    path = tmp_path / f"gs-grid-{hashlib.sha256(repr(old).encode()).hexdigest()[:16]}.npz"
    np.savez(path, values=np.ones((2, 2, 513)), ix0=-46, iy0=-111, key=repr(old))
    monkeypatch.setattr(gs, "_GS_GRID_CACHE_DIR", tmp_path)
    assert gs._grid_cache_file(tmp_path) != path
    assert gs._load_grid_cache(gs._grid_cache_file(tmp_path)) is None


@pytest.mark.parametrize("material", [WATER, CORTICAL_BONE])
@pytest.mark.parametrize("energy", [0.2, 1.0, 6.0, 20.0])
def test_planar_boundary_quantiles_match_the_converged_spherical_series(
    material: int, energy: float
) -> None:
    """At theta2 0.03 the continuous normalized quantiles are within 0.5%.

    The measured maximum was 0.474% across the clinical study. This checks
    the construction approximation before bin discretization, using independent
    closed-form spherical moments and integration of the spherical CDF.
    """
    from tests.unit.test_gs_vhee_table import conditional_means

    eta = gs.moliere_screening(MATERIALS[material].composition, energy)
    theta2 = 0.03
    lam = 0.5 * theta2 / gs.first_transport_moment(eta)
    lmax = 512
    moments = closed_form_moments(eta, lmax)
    while math.exp(-lam * moments[-1]) - math.exp(-lam) >= 1e-12:
        lmax *= 2
        assert lmax <= 131072, "spherical oracle did not converge"
        moments = closed_form_moments(eta, lmax)
    y = np.concatenate(([0.0], np.geomspace(1e-14, 2.0, 12000)))
    cdf = 1.0 - gs.gs_cumulative(lam, moments, (1.0 - y)[::-1])[::-1]
    cdf[0], cdf[-1] = math.exp(-lam), 1.0
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
    y, cdf = np.concatenate(([0.0], y)), np.concatenate(([0.0], cdf))
    mean = float(conditional_means(y, cdf, 512).mean())
    py, pf = gs._planar_cumulative(eta, lam)
    pmean = float(np.sum(np.diff(pf) * 0.5 * (py[1:] + py[:-1])))
    q = np.array([0.5, 0.9, 0.99])
    ratio = (np.interp(q, pf, py) / pmean) / (np.interp(q, cdf, y) / mean)
    np.testing.assert_allclose(ratio, 1.0, atol=0.005, rtol=0.0)


def test_single_legacy_bin_has_no_positive_tail_edge() -> None:
    """A single bin begins at zero; it cannot fit a Rutherford tail."""
    eta = gs.moliere_screening(MATERIALS[WATER].composition, 1.0)
    theta2 = 598.0 * gs.first_transport_moment(eta)
    row = gs.gs_node_row(eta, theta2, n_u=1)
    np.testing.assert_array_equal(row, [1.0, 0.0])


def test_planar_boundary_is_part_of_the_cache_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    key = gs._grid_cache_key()
    monkeypatch.setattr(gs, "_CLINICAL_PLANAR_THETA2_MAX", 0.01)
    assert gs._grid_cache_key() != key
