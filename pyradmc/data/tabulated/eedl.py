"""EEDL (Evaluated Electron Data Library) -> radiative stopping power.

The electron counterpart of :mod:`pyradmc.data.tabulated.epdl`. It builds the mass
radiative (bremsstrahlung) stopping power from two EEDL reactions: the bremsstrahlung
cross section ``sigma`` (MF=23/MT=527, barns) and the average energy the electron loses
per bremsstrahlung event ``<E_loss>`` (the LAW=8 energy-transfer subsection of
MF=26/MT=527, eV). Their product, per atom and per gram, is the radiative stopping
power::

    S_rad/rho (E) = (N_A / M(Z)) * sigma(E) * <E_loss>(E)   [MeV cm^2/g]

which is the definition ``S_rad = N * integral k (d(sigma)/dk) dk`` written with the
tabulated mean loss instead of the spectrum integral.

This is the ``eedl`` electron-stopping strategy's radiative source. The default
``berger-seltzer`` strategy takes radiative stopping from the analytic ESTAR fit
instead (exact against NIST ESTAR / ICRU-37, which EEDL's bremsstrahlung evaluation
departs from by a few percent in the MeV range); the choice is the precompiler's, and
recorded in the compiled provenance. Units out: energies in MeV, stopping power in
MeV cm^2/g.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np

from pyradmc.data.goudsmit_saunderson import moliere_screening, nuclear_scattering_power
from pyradmc.data.materials import AVOGADRO
from pyradmc.data.tabulated.endf import (
    read_mf26_angular_distributions,
    read_mf26_energy_transfer,
    read_mf26_spectra,
    read_tab1_by_mf,
)
from pyradmc.data.tabulated.epdl import STANDARD_ATOMIC_WEIGHT

__all__ = [
    "element_collision_stopping",
    "element_radiative_stopping",
    "element_scattering_power",
    "material_collision_stopping",
    "material_radiative_stopping",
    "material_scattering_power",
]

_MT_BREMSSTRAHLUNG = 527
_MT_ELASTIC_LARGE_ANGLE = 525
_MT_ELASTIC_TOTAL = 526
# EEDL's large-angle elastic reaction (MT=525) covers mu <= 0.999999; the total (MT=526)
# adds the small-angle part beyond it.
_LARGE_ANGLE_ONE_MINUS_MU = 1.0e-6
_MT_EXCITATION = 528
_IONIZATION_MT_LO = 534
_IONIZATION_MT_HI = 572


def element_radiative_stopping(
    text: str, elements: Iterable[int] | None = None
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per-element mass radiative stopping power from EEDL bremsstrahlung.

    Returns ``{Z: (energy_MeV, S_rad_MeV_cm2_g)}`` on the cross section's energy grid,
    with ``<E_loss>`` interpolated onto it (log-log). ``elements`` restricts extraction
    the way :func:`pyradmc.data.tabulated.epdl.element_photon_channels` does: a
    requested element absent from the file or unweighted is an error; ``None`` returns
    every element with a tabulated atomic weight, skipping the rest.
    """
    want = None if elements is None else set(elements)
    cross_sections = read_tab1_by_mf(text, 23)
    energy_loss = read_mf26_energy_transfer(text, _MT_BREMSSTRAHLUNG)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for (mat, mt), (energy_ev, sigma_barns) in cross_sections.items():
        if mt != _MT_BREMSSTRAHLUNG or mat not in energy_loss:
            continue
        z = mat // 100
        if want is not None and z not in want:
            continue
        molar_mass = STANDARD_ATOMIC_WEIGHT.get(z)
        if molar_mass is None:
            if want is None:
                continue
            raise KeyError(f"no atomic weight for Z={z}; extend STANDARD_ATOMIC_WEIGHT")
        loss_energy_ev, loss_ev = energy_loss[mat]
        mean_loss_mev = _interp_loglog(energy_ev, loss_energy_ev, loss_ev) * 1.0e-6
        s_rad = sigma_barns * 1.0e-24 * AVOGADRO / molar_mass * mean_loss_mev
        out[z] = (np.asarray(energy_ev, dtype=np.float64) * 1.0e-6, s_rad)
    if want is not None and want - set(out):
        raise KeyError(f"elements {sorted(want - set(out))} not found in the EEDL text")
    return out


def material_radiative_stopping(
    elements: Mapping[int, tuple[np.ndarray, np.ndarray]],
    mass_fractions: Mapping[int, float],
    grid_mev: np.ndarray,
) -> np.ndarray:
    """Mix per-element radiative stopping into a material on ``grid_mev`` by mass.

    ``S_rad_material(E) = sum_i w_i S_rad_i(E)`` (Bragg additivity), each element
    resampled onto ``grid_mev`` by log-log interpolation.
    """
    grid = np.asarray(grid_mev, dtype=np.float64)
    total = np.zeros_like(grid)
    for z, weight in mass_fractions.items():
        energy_mev, s_rad = elements[z]
        total += weight * _interp_loglog(grid, energy_mev, s_rad)
    return total


def element_collision_stopping(
    text: str, delta_cut: float, elements: Iterable[int] | None = None
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    r"""Per-element restricted collision stopping power from EEDL, at ``delta_cut`` (MeV).

    Returns ``{Z: (energy_MeV, S_restricted_MeV_cm2_g)}`` on the excitation cross section's
    energy grid. Two inelastic channels contribute:

    - **excitation** (MF=23/26 MT=528): its transfers are far below any delta-ray cut, so
      all of ``sigma_528 * <E_loss>_528`` is restricted (the LAW=8 average loss);
    - **ionization** (MT=534-572, per subshell): only transfers producing a sub-cut
      secondary are continuous loss, so each subshell contributes
      ``sigma_ss * integral_0^delta_cut (B_ss + W) f_ss(W|E) dW`` with ``B_ss`` the
      subshell binding (the cross section threshold), ``W`` the ejected-electron energy,
      and ``f_ss`` its normalized spectrum (MF=26 LAW=1). Above the cut the transfer is an
      explicit delta ray, handled by the (analytic) Moller channel.

    This is the ``eedl`` electron-stopping strategy's collision source; EEDL's evaluation
    departs from ESTAR/ICRU-37 by a few percent (like its radiative one), which is why the
    default ``berger-seltzer`` strategy keeps the analytic Berger-Seltzer form.
    ``elements`` behaves as in :func:`element_radiative_stopping`.
    """
    want = None if elements is None else set(elements)
    cross_sections = read_tab1_by_mf(text, 23)
    excitation_loss = read_mf26_energy_transfer(text, _MT_EXCITATION)
    subshell_mts = sorted(
        {
            mt
            for (mat, mt) in cross_sections
            if _IONIZATION_MT_LO <= mt <= _IONIZATION_MT_HI and (want is None or mat // 100 in want)
        }
    )
    spectra = {mt: read_mf26_spectra(text, mt) for mt in subshell_mts}
    delta_ev = delta_cut * 1.0e6

    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for mat in {m for (m, _) in cross_sections}:
        z = mat // 100
        if want is not None and z not in want:
            continue
        if (mat, _MT_EXCITATION) not in cross_sections or mat not in excitation_loss:
            continue
        molar_mass = STANDARD_ATOMIC_WEIGHT.get(z)
        if molar_mass is None:
            if want is None:
                continue
            raise KeyError(f"no atomic weight for Z={z}; extend STANDARD_ATOMIC_WEIGHT")
        atoms_per_gram = AVOGADRO / molar_mass

        grid_ev, sigma_exc = cross_sections[(mat, _MT_EXCITATION)]
        loss_energy_ev, loss_ev = excitation_loss[mat]
        exc_loss_on = _interp_loglog(grid_ev, loss_energy_ev, loss_ev)
        stopping = atoms_per_gram * sigma_exc * 1.0e-24 * exc_loss_on * 1.0e-6

        for mt in subshell_mts:
            if (mat, mt) not in cross_sections or mat not in spectra[mt]:
                continue
            shell_energy_ev, shell_sigma = cross_sections[(mat, mt)]
            binding_ev = float(shell_energy_ev[0])  # cross-section threshold = binding
            mean_loss = _restricted_ionization_loss(spectra[mt][mat], binding_ev, delta_ev)
            loss_on = _interp_loglog(grid_ev, mean_loss[0], mean_loss[1])
            sigma_on = _resample_threshold(grid_ev, shell_energy_ev, shell_sigma)
            stopping += atoms_per_gram * sigma_on * 1.0e-24 * loss_on * 1.0e-6

        out[z] = (np.asarray(grid_ev, dtype=np.float64) * 1.0e-6, stopping)
    if want is not None and want - set(out):
        raise KeyError(f"elements {sorted(want - set(out))} not found in the EEDL text")
    return out


def material_collision_stopping(
    elements: Mapping[int, tuple[np.ndarray, np.ndarray]],
    mass_fractions: Mapping[int, float],
    grid_mev: np.ndarray,
) -> np.ndarray:
    """Mix per-element restricted collision stopping into a material by mass fraction."""
    grid = np.asarray(grid_mev, dtype=np.float64)
    total = np.zeros_like(grid)
    for z, weight in mass_fractions.items():
        energy_mev, stopping = elements[z]
        total += weight * _interp_loglog(grid, energy_mev, stopping)
    return total


def _restricted_ionization_loss(
    spectrum: list[tuple[float, np.ndarray, np.ndarray]], binding_ev: float, delta_ev: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mean restricted energy loss per ionization vs incident energy, in eV.

    For each incident energy the spectrum tabulates the ejected-electron energy density
    ``f(W)`` (normalized). The restricted mean loss is ``integral_0^delta (B + W) f dW``
    over sub-cut secondaries; near threshold the secondary energy is ~0 and the loss is
    just the binding ``B``.
    """
    energies = np.array([e for e, _, _ in spectrum])
    losses = np.empty(energies.shape[0])
    for i, (_energy, w, f) in enumerate(spectrum):
        below = w <= delta_ev
        if int(below.sum()) < 2:
            losses[i] = binding_ev
        else:
            losses[i] = float(np.trapezoid((binding_ev + w[below]) * f[below], w[below]))
    return energies, losses


def _resample_threshold(
    energy_dst: np.ndarray, energy_src: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Log-log resample of a threshold quantity: zero below its first positive value."""
    positive = values > 0.0
    out = np.zeros_like(energy_dst, dtype=np.float64)
    if int(positive.sum()) < 2:
        return out
    log_values = np.interp(
        np.log(energy_dst), np.log(energy_src[positive]), np.log(values[positive])
    )
    out = np.asarray(np.exp(log_values), dtype=np.float64)
    out[energy_dst < energy_src[positive][0]] = 0.0
    return out


def element_scattering_power(
    text: str, elements: Iterable[int] | None = None
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    r"""Per-element mass angular scattering power from EEDL elastic scattering.

    Returns ``{Z: (energy_MeV, T_rad2_cm2_g)}`` on the (dense) large-angle elastic cross
    section's energy grid. The scattering power is the mean-square-angle rate

    .. math:: T/\rho = (N_A / M)\, \sigma_{525}(E)\, \langle \theta^2 \rangle,
        \qquad \langle \theta^2 \rangle = 2\,\langle 1 - \mu \rangle,

    i.e. twice the first transport moment of the tabulated large-angle distribution
    (MF=26/MT=525) times the large-angle elastic cross section (MF=23/MT=525), **plus
    the forward tail** beyond the large-angle cutoff ``1 - mu = 1e-6``.

    That moment is EEDL's only where EEDL tabulates the angular shape, at sparse
    energies with a gap from 0.256 to 10 MeV. Between those nodes it is the
    screened-Rutherford nuclear moment (:func:`nuclear_scattering_power`, the element
    alone) times EEDL's ratio to it, the ratio interpolated log-log between the
    nodes; at a node the result is EEDL's own moment. Interpolating ``<1-mu>``
    itself (until 2026-12-17) assumed a power law that does not hold across the
    non-relativistic to relativistic transition: water read 1.1 to 1.27 times the
    analytic moment at 1 to 6 MeV, while EEDL is 0.94 to 0.95 of it at both nodes.

    **Stated approximation:** between angular nodes, the energy dependence of the
    nuclear transport moment is screened Rutherford's with Moliere's ``eta``; only its
    normalization at the nodes is EEDL's. For oxygen the ratio is 0.951 at 0.256 MeV
    and 0.939 at 10 MeV, so the gap's values rest on a 1.3 % change in the ratio.

    The forward tail is EEDL's small-angle cross section ``sigma_526 - sigma_525`` (the
    total less the large-angle elastic cross section, both on the dense grid) times the
    ``<1-mu>`` of the screened-Rutherford shape on ``[0, 1e-6]`` with the element's
    Moliere screening parameter (:func:`_forward_tail_mean_one_minus_mu`). Its share of
    the transport moment grows as the screening angle narrows with energy: for water
    ~4 % at 10 MeV, ~10 % at 20 MeV, ~24 % at 100 MeV and ~29 % at 200 MeV. Neglecting
    it (until 2026-12-15) made VHEE pencil beams ~15 % too narrow against TOPAS.

    **Stated approximation:** the shape inside the tail is screened Rutherford with
    Moliere's ``eta``; only its normalization is EEDL's. Checked against EEDL itself:
    the screened-Rutherford integral continuous with the tabulated ``P(mu)`` at the
    cutoff reproduces ``sigma_526 - sigma_525`` within 1-3 % for H and O at 10-44 MeV,
    and the screening angle that would make it exact is Moliere's within 1-4 %.

    ``elements`` behaves as in :func:`element_radiative_stopping`.
    """
    want = None if elements is None else set(elements)
    cross_sections = read_tab1_by_mf(text, 23)
    distributions = read_mf26_angular_distributions(text, _MT_ELASTIC_LARGE_ANGLE)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for (mat, mt), (energy_ev, sigma_barns) in cross_sections.items():
        if mt != _MT_ELASTIC_LARGE_ANGLE or mat not in distributions:
            continue
        z = mat // 100
        if want is not None and z not in want:
            continue
        molar_mass = STANDARD_ATOMIC_WEIGHT.get(z)
        if molar_mass is None:
            if want is None:
                continue
            raise KeyError(f"no atomic weight for Z={z}; extend STANDARD_ATOMIC_WEIGHT")
        total = cross_sections.get((mat, _MT_ELASTIC_TOTAL))
        if total is None:
            raise KeyError(
                f"Z={z}: EEDL total elastic cross section (MF=23/MT={_MT_ELASTIC_TOTAL}) "
                "missing; the forward tail beyond the large-angle cutoff cannot be added"
            )
        # EEDL's moment where its angular shape is tabulated (the nodes) ...
        node_ev = np.array([e for e, _, _ in distributions[mat]], dtype=np.float64)
        node_mev = node_ev * 1.0e-6
        mean_1mu = np.array([_mean_one_minus_mu(mu, p) for _, mu, p in distributions[mat]])
        large_angle = _interp_loglog(node_ev, energy_ev, sigma_barns)
        small_angle = np.maximum(_interp_loglog(node_ev, total[0], total[1]) - large_angle, 0.0)
        tail_1mu = np.array(
            [
                _forward_tail_mean_one_minus_mu(moliere_screening(((z, 1.0),), float(e)))
                for e in node_mev
            ]
        )
        moment = large_angle * mean_1mu + small_angle * tail_1mu
        node_scattering = 2.0 * AVOGADRO / molar_mass * moment * 1.0e-24
        # ... carried between them by screened Rutherford's energy dependence.
        composition = ((z, 1.0),)
        node_ratio = node_scattering / np.array(
            [nuclear_scattering_power(composition, float(e)) for e in node_mev]
        )
        energy_mev = np.asarray(energy_ev, dtype=np.float64) * 1.0e-6
        analytic = np.array([nuclear_scattering_power(composition, float(e)) for e in energy_mev])
        scattering = _interp_loglog(energy_ev, node_ev, node_ratio) * analytic
        out[z] = (energy_mev, scattering)
    if want is not None and want - set(out):
        raise KeyError(f"elements {sorted(want - set(out))} not found in the EEDL text")
    return out


def material_scattering_power(
    elements: Mapping[int, tuple[np.ndarray, np.ndarray]],
    mass_fractions: Mapping[int, float],
    grid_mev: np.ndarray,
) -> np.ndarray:
    """Mix per-element scattering power into a material on ``grid_mev`` by mass.

    ``T_material(E) = sum_i w_i T_i(E)`` (Bragg additivity), each element resampled
    onto ``grid_mev`` by log-log interpolation.
    """
    grid = np.asarray(grid_mev, dtype=np.float64)
    total = np.zeros_like(grid)
    for z, weight in mass_fractions.items():
        energy_mev, scattering = elements[z]
        total += weight * _interp_loglog(grid, energy_mev, scattering)
    return total


def _forward_tail_mean_one_minus_mu(eta: float) -> float:
    r"""``<1-mu>`` of screened Rutherford restricted to ``x = 1 - mu`` in ``[0, x_c]``.

    With ``d sigma / dx ~ (x + a)^-2``, ``a = 2 eta`` and ``u = x_c / a``:

    .. math::

        \langle x \rangle = a\,\frac{\ln(1 + u) - u/(1 + u)}{u/(1 + u)}
        = a\left[\frac{1 + u}{u}\ln(1 + u) - 1\right].

    Where the screening angle is wide (``u`` small, low energy) the bracket cancels
    to ``u/2 - u^2/6 + ...`` and is taken from that series, giving ``~x_c/2``; where it
    is narrow (VHEE) it grows as ``a ln u``.
    """
    x_c = _LARGE_ANGLE_ONE_MINUS_MU
    a = 2.0 * eta
    u = x_c / a
    if u < 1.0e-3:
        bracket = u / 2.0 - u * u / 6.0 + u**3 / 12.0 - u**4 / 20.0
    else:
        bracket = (1.0 + u) / u * math.log1p(u) - 1.0
    return a * bracket


def _mean_one_minus_mu(mu: np.ndarray, probability: np.ndarray) -> float:
    """First transport moment ``<1 - mu>`` of a tabulated angular distribution."""
    weight = np.trapezoid(probability, mu)
    return float(np.trapezoid((1.0 - mu) * probability, mu) / weight)


def _interp_loglog(
    energy_dst: np.ndarray, energy_src: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Interpolate a mostly-positive quantity, linear in log-log; flat outside.

    Radiative stopping and scattering power are positive throughout, so the log-log form
    is exact at the shared grid points a unit test pins. Collision quantities can carry a
    single zero at a sub-transport threshold node; the floor keeps ``log`` finite there
    (a no-op for the strictly-positive inputs) without affecting the transport range.
    """
    floored = np.maximum(np.asarray(values, dtype=np.float64), 1.0e-300)
    log_values = np.interp(np.log(energy_dst), np.log(energy_src), np.log(floored))
    return np.asarray(np.exp(log_values), dtype=np.float64)
