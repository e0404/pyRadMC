"""The tabulated cross-section source: a :class:`CrossSectionSource` over compiled data.

Wraps a provenance-agnostic :class:`~pyradmc.data.tabulated.model.TabulatedData` and
answers the host query API by log-linear interpolation on its grids (the same basis
:mod:`pyradmc.data.tables` uses, so the flattened runtime tables are consistent).
Both energy grids must be geometric (uniform in log energy); the precompiler emits
them that way.

The lookup's inverse log spacing is taken over the grid's **reference span** when the
table carries a build recipe: the first ``recipe.n_points`` nodes, which end at the
30 MeV reference top whatever the table's ``e_max``
(:func:`~pyradmc.data.tabulated.precompile.compiled_grids`). A wider table repeats
those nodes, so it then repeats every lookup below the narrower table's top bit for
bit, which a spacing over the full span (different in the last bits) does not. A
table without a recipe keeps the full-span spacing it was always read with.

The electron quantities that depend on the delta-ray cut (restricted stopping,
Moller, and Class-II scattering power) are tabulated at one ``delta_cut``: a query
at a different cut raises rather than returning a silently wrong restriction, so
tables must be compiled at the run's ECUT.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from pyradmc.data.goudsmit_saunderson import McKinleyFeshbachLaw
from pyradmc.data.interface import CrossSectionSource, PhotonProcess
from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.materials import WATER
from pyradmc.data.tables import lookup_loglinear_2d
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.physics.rayleigh import sample_coherent_cos_theta_form_factor

__all__ = ["SPIN_FACTOR_MAX_Z", "TabulatedCrossSections"]

SPIN_FACTOR_MAX_Z = 26.0
"""Largest mean nuclear charge the McKinley-Feshbach shape is used at without a warning.

Iron: to 90 degrees EEDL at 10 MeV lies within 9 % of the shape there, 11 % at nickel,
95 % at tungsten (``tests/validation/test_gs_spin_eedl.py``). The mean is the law's own
``Zbar`` (:meth:`~pyradmc.data.goudsmit_saunderson.McKinleyFeshbachLaw.strength`), so a
trace of a heavy element in tissue does not trip it.
"""

_PHOTON_PROCESSES = (
    PhotonProcess.COMPTON,
    PhotonProcess.PHOTOELECTRIC,
    PhotonProcess.PAIR,
    PhotonProcess.RAYLEIGH,
)

# Electron quantity name -> TabulatedData attribute, for integrate_product and queries.
_ELECTRON_TABLES = (
    "restricted_stopping",
    "radiative_stopping",
    "moller",
    "csda_range",
    "scattering_power",
)


def _grid_metadata(
    energies: np.ndarray, n_reference: int | None = None
) -> tuple[float, float, int]:
    """``(log_e_min, inv_dlog, n_points)`` for a geometric grid; validates uniformity.

    ``inv_dlog`` is taken over the first ``n_reference`` nodes (the reference span
    of an append-only grid), or over the whole grid when ``None``.
    """
    n = int(energies.shape[0])
    if n < 2:
        raise ValueError("energy grid needs at least two nodes")
    log_e = np.log(energies)
    dlog = np.diff(log_e)
    if not np.allclose(dlog, dlog[0], rtol=1e-6):
        raise ValueError("energy grid is not geometric (uniform in log energy)")
    top = n - 1 if n_reference is None else n_reference - 1
    if not 1 <= top <= n - 1:
        raise ValueError(f"reference span of {n_reference} nodes outside a {n}-node grid")
    return float(log_e[0]), float(top / (log_e[top] - log_e[0])), n


def _compiled_materials(data: TabulatedData) -> MaterialTable:
    """Return the materials of a compiled table's rows.

    Its own ``material_table``, or the registry prefix its names must then spell.
    """
    if data.material_table is not None:
        if data.material_table.names != data.materials:
            raise ValueError(
                f"compiled materials {data.materials} do not match the table's own rows "
                f"{data.material_table.names}"
            )
        return data.material_table
    count = len(data.materials)
    registry = DEFAULT_MATERIAL_TABLE.names
    if count == 0 or data.materials != registry[:count]:
        raise ValueError(
            f"compiled materials {data.materials} do not match the registry {registry}"
        )
    return MaterialTable(DEFAULT_MATERIAL_TABLE.rows[:count])


class TabulatedCrossSections(CrossSectionSource):
    """Interpolating source over compiled :class:`TabulatedData`.

    ``geometry_densities`` are the ``(material, maximum mass density)`` pairs present
    in the geometry, exactly as for the analytic source; the Woodcock majorant is
    taken over them.
    """

    def __init__(
        self,
        data: TabulatedData,
        geometry_densities: tuple[tuple[int, float], ...] = ((WATER, 1.0),),
    ) -> None:
        self._material_table = _compiled_materials(data)
        for material, density in geometry_densities:
            if not 0 <= material < len(data.materials):
                raise ValueError(f"material index {material} not in the compiled table")
            if density <= 0.0:
                raise ValueError(f"non-positive density {density} for material {material}")

        self._data = data
        self._spin_laws: tuple[McKinleyFeshbachLaw, ...] | None = None
        # Materials the law does not describe, until each has been warned about.
        self._unwarned_high_z: set[int] = set()
        self._geometry_densities = tuple(geometry_densities)
        self._photon_energies = np.asarray(data.photon_energies, dtype=np.float64)
        self._electron_energies = np.asarray(data.electron_energies, dtype=np.float64)
        self._log_electron = np.log(self._electron_energies)
        # The recipe's n_points is the reference span of both energy grids (module
        # docstring); without a recipe the spacing is the full span, as always.
        n_reference = None if data.recipe is None else data.recipe.n_points
        self._p_log_min, self._p_inv_dlog, self._p_n = _grid_metadata(
            self._photon_energies, n_reference
        )
        self._e_log_min, self._e_inv_dlog, self._e_n = _grid_metadata(
            self._electron_energies, n_reference
        )
        # float64 views for the scalar lookups (which index float arrays).
        self._mu = {p: np.asarray(a, dtype=np.float64) for p, a in data.mu_over_rho.items()}
        self._electron = {
            name: np.asarray(getattr(data, name), dtype=np.float64) for name in _ELECTRON_TABLES
        }
        # Coherent form-factor sampling data (None -> Thomson fallback).
        self._coherent_x: np.ndarray | None = None
        self._coherent_cumulative: np.ndarray | None = None
        self._n_coherent = 0
        if data.coherent_x is not None and data.coherent_cumulative is not None:
            self._coherent_x = np.asarray(data.coherent_x, dtype=np.float64)
            self._coherent_cumulative = np.asarray(data.coherent_cumulative, dtype=np.float64)
            self._n_coherent = int(self._coherent_x.shape[0])

    @property
    def data(self) -> TabulatedData:
        """The compiled table this source answers from (read-only by contract)."""
        return self._data

    @property
    def geometry_densities(self) -> tuple[tuple[int, float], ...]:
        """The ``(material, maximum mass density)`` pairs the majorant covers."""
        return self._geometry_densities

    @property
    def material_table(self) -> MaterialTable:
        """The materials the table was compiled for, one per row."""
        return self._material_table

    @property
    def n_materials(self) -> int:
        """The compiled table's row count; queries beyond it raise on lookup."""
        return len(self._data.materials)

    @property
    def energy_max(self) -> float:
        """The compiled grids' top node (the lower of the two), in MeV.

        Above it every lookup would clamp flat to the top-node value, so the
        declared domain ends exactly there. An engine widens a table that carries a
        build recipe at launch when a run needs more
        (:mod:`~pyradmc.data.tabulated.extension`); without one, recompile with a
        higher ``--e-max`` to go further.
        """
        return float(min(self._photon_energies[-1], self._electron_energies[-1]))

    @property
    def provenance(self) -> str:
        """The compiled table's own citation: libraries, stopping strategy, cuts."""
        return self._data.provenance

    # -- photons ------------------------------------------------------------

    def sample_coherent_cos_theta(self, energy: float, material: int, rng_state: object) -> float:
        """Sample the coherent cosine from the compiled atomic form factor.

        Falls back to the base Thomson sampler if the table carries no form-factor data
        (``coherent_x``/``coherent_cumulative`` unset).
        """
        if self._coherent_cumulative is None or self._coherent_x is None:
            return super().sample_coherent_cos_theta(energy, material, rng_state)
        return sample_coherent_cos_theta_form_factor(
            self._coherent_cumulative[material],
            self._coherent_x,
            self._n_coherent,
            energy,
            rng_state,
        )

    def coherent_cumulative(self, x_grid: np.ndarray, material: int) -> np.ndarray:
        """Resample the compiled coherent cumulative onto ``x_grid`` for the kernel tables.

        Falls back to the base flat (Thomson) cumulative if no form-factor data. The
        cumulative is a monotone function of ``x``, so linear resampling onto a grid
        within its range is faithful; the sampler only uses cumulative ratios.
        """
        if self._coherent_cumulative is None or self._coherent_x is None:
            return super().coherent_cumulative(x_grid, material)
        resampled = np.interp(
            np.asarray(x_grid, dtype=np.float64),
            self._coherent_x,
            self._coherent_cumulative[material],
        )
        return np.asarray(resampled, dtype=np.float64)

    def mu_over_rho(self, energy: float, material: int, process: int) -> float:
        """Mass attenuation coefficient for one channel, in cm^2/g."""
        if energy <= 0.0:
            raise ValueError(f"non-positive photon energy {energy} MeV")
        table = self._mu.get(process)
        if table is None:
            return 0.0  # a channel absent from the compiled data is disabled
        return lookup_loglinear_2d(
            table, material, self._p_log_min, self._p_inv_dlog, self._p_n, energy
        )

    def mu_over_rho_total(self, energy: float, material: int) -> float:
        """Total mass attenuation coefficient: the sum over compiled channels."""
        return sum(self.mu_over_rho(energy, material, p) for p in self._mu)

    def majorant(self, energy: float) -> float:
        """Woodcock majorant over the declared geometry contents, in 1/cm."""
        return max(
            density * self.mu_over_rho_total(energy, material)
            for material, density in self._geometry_densities
        )

    # -- electrons ----------------------------------------------------------

    def restricted_stopping_power(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted collision stopping power at the compiled cut, in MeV cm^2/g."""
        self._check_delta_cut(delta_cut)
        return self._electron_lookup("restricted_stopping", energy, material)

    def radiative_stopping_power(self, energy: float, material: int) -> float:
        """Radiative (bremsstrahlung) mass stopping power, in MeV cm^2/g."""
        return self._electron_lookup("radiative_stopping", energy, material)

    def moller_cross_section(self, energy: float, material: int, delta_cut: float) -> float:
        """Moller cross section for delta rays above the compiled cut, in cm^2/g."""
        self._check_delta_cut(delta_cut)
        return self._electron_lookup("moller", energy, material)

    def csda_range(self, energy: float, material: int) -> float:
        """Continuous-slowing-down range, in g/cm^2."""
        return self._electron_lookup("csda_range", energy, material)

    def scattering_power(self, energy: float, material: int, delta_cut: float) -> float:
        """Class-II multiple-scattering power at the compiled cut, rad^2 cm^2/g."""
        self._check_delta_cut(delta_cut)
        return self._electron_lookup("scattering_power", energy, material)

    def elastic_spin_factor(self, material: int) -> McKinleyFeshbachLaw:
        """Return the McKinley-Feshbach factor of EEDL's elastic shape, every material.

        EEDL's elastic angular distribution is screened Rutherford times the spin
        factor (within 0.8 % to 90 degrees, 3.8 % at 150, for H, C and O at 10 and
        21 MeV; ``tests/validation/test_gs_spin_eedl.py``), and the compiled
        :meth:`scattering_power` is that distribution's transport moment. Shaping
        the Goudsmit-Saunderson tables with the same factor keeps shape and moment
        from one source: scaling a spin-free shape to the spin-reduced moment
        narrowed the core by about 3 % (``docs/decisions.md``, "Spin factor in the
        tabulated GS shape"). Between EEDL's angular grids (0.256 to 10 MeV) the
        factor is what carries the shape.

        Above :data:`SPIN_FACTOR_MAX_Z` the factor does not describe EEDL. The law is
        still returned, with a warning once per source and material: the first moment
        stays EEDL's, only the shape is wrong.
        """
        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        laws = self._spin_laws
        if laws is None:
            laws = tuple(McKinleyFeshbachLaw(row.composition) for row in self._material_table)
            self._unwarned_high_z = {
                m for m, law in enumerate(laws) if law.strength()[1] > SPIN_FACTOR_MAX_Z
            }
            self._spin_laws = laws
        if material in self._unwarned_high_z:
            self._unwarned_high_z.discard(material)
            warnings.warn(
                f"electrons scatter in {self._material_table[material].name} with an angular "
                "shape that does not hold for elements heavier than iron: against EEDL, single "
                "deflections by 45 degrees in tungsten at 10 MeV are about 20 % too rare and "
                "by 90 degrees half as frequent. The mean scattering strength is right. Do "
                "not rely on electron dose in or next to this material",
                stacklevel=2,
            )
        return laws[material]

    # -- sub-grid product integration (AGENTS.md 2.7) -----------------------

    def integrate_product(
        self,
        quantity_a: str,
        quantity_b: str,
        material: int,
        e_lo: float,
        e_hi: float,
        *,
        n_sub: int = 64,
    ) -> float:
        r"""Integrate the product of two tabulated electron quantities over energy.

        Returns ``\int_{e_lo}^{e_hi} a(E) b(E) dE`` where ``a`` and ``b`` are the
        log-linear interpolants of the named quantities — capturing their intra-bin
        covariance, which multiplying separately averaged bin quantities discards
        (AGENTS.md 2.7). The interval is sampled on a fine geometric sub-grid and
        the product integrated by the trapezoidal rule; ``n_sub`` sets the resolution.
        """
        if e_hi <= e_lo:
            raise ValueError(f"empty interval [{e_lo}, {e_hi}]")
        energies = np.geomspace(e_lo, e_hi, n_sub + 1)
        a = self._interp_electron(quantity_a, material, energies)
        b = self._interp_electron(quantity_b, material, energies)
        return float(np.trapezoid(a * b, energies))

    # -- internals ----------------------------------------------------------

    def _check_delta_cut(self, delta_cut: float) -> None:
        if not math.isclose(delta_cut, self._data.delta_cut, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"tables were compiled at delta_cut={self._data.delta_cut} MeV but the "
                f"transport requested {delta_cut} MeV; recompile at the run's ECUT"
            )

    def _electron_lookup(self, name: str, energy: float, material: int) -> float:
        if energy <= 0.0:
            raise ValueError(f"non-positive electron energy {energy} MeV")
        return lookup_loglinear_2d(
            self._electron[name], material, self._e_log_min, self._e_inv_dlog, self._e_n, energy
        )

    def _interp_electron(self, name: str, material: int, energies: np.ndarray) -> np.ndarray:
        if name not in self._electron:
            raise ValueError(f"unknown electron quantity {name!r}")
        interp = np.interp(np.log(energies), self._log_electron, self._electron[name][material])
        return np.asarray(interp, dtype=np.float64)
