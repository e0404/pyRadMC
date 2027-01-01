"""Cross-section and stopping-power access interface.

This module defines the *only* permitted access path to interaction data. No physics
routine may hardcode a cross-section formula; see AGENTS.md section 2.6.

Two implementations are planned:

``analytic``
    Closed-form parameterizations. Fast to stand up, adequate for development and
    for the low-Z media, insufficient for final accuracy.

``tabulated``
    Interpolated tables (e.g. EPDL/EEDL-derived, or NIST XCOM/ESTAR-derived). Must
    integrate *products* over sub-grid intervals rather than evaluating separately
    averaged bin quantities at bin centers; see AGENTS.md section 2.7 and
    ``tests/unit/test_interface_contracts.py``.

All energies are in MeV. All macroscopic cross-sections are in 1/cm. All mass
attenuation and mass stopping-power quantities are per unit mass density, i.e. in
cm^2/g and MeV cm^2/g respectively.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable

if TYPE_CHECKING:
    import numpy.typing as npt

    from pyradmc.data.bethe_heitler import BremsScreening
    from pyradmc.data.goudsmit_saunderson import McKinleyFeshbachLaw
    from pyradmc.data.pair import PairScreening
    from pyradmc.data.tables import CrossSectionTables

__all__ = ["DOMAIN_EDGE_RTOL", "CrossSectionSource", "PhotonProcess", "require_energy_domain"]

DOMAIN_EDGE_RTOL: float = 1.0e-5
"""Relative slack admitted above a source's :attr:`CrossSectionSource.energy_max`.

Covers the engines' practice of building tables a hair above the primary energy
(the Warp engine's ``1 + 1e-6`` table margin) and float noise on a compiled grid's
top node. It is a rounding allowance, not an extrapolation licence: five orders of
magnitude below any cross-section variation over the same span."""

_RANGE_GRID_E_REF: float = 64.0
"""Reference top (MeV) of the restricted-range grid: with :data:`_RANGE_GRID_POINTS`
it fixes the node spacing (:func:`~pyradmc.data.grids.extendable_log_grid`). A
source whose domain reaches higher gets nodes *appended* at the same spacing, so
every range below 64 MeV is bit-identical whatever the domain."""

_GS_BINS_PER_LOG: float = 4.0
"""Goudsmit-Saunderson grid nodes per natural log of ``eta`` and ``<theta^2>``.

Coarse on purpose, and affordable because the lookup **interpolates bilinearly**
between the four bracketing nodes rather than snapping to the nearest. The
tables are normalized in a scaled deflection, so binning cannot move
``<1 - cos theta>`` — only the shape around it — and refining this
two-dimensional grid instead costs quadratically (measured: 16 per log ran to
~10k tables and ~20 MB, against ~1.1 MB for the full grid at 4). The residual
shape error is pinned by a validation-tier test against exactly-built tables,
not chosen by eye.
"""

_GS_TABLE_NODES: int = 512
"""Equal-probability bins per Goudsmit-Saunderson deflection table."""

_GS_THETA2_MIN: float = 1.0e-12
"""Floor on the binned ``<theta^2>``; below this a substep deflects immeasurably
and the table would be built for a distribution indistinguishable from forward."""

_RANGE_GRID_POINTS: int = 4096
"""Nodes of the cached range grid; trapezoid error at this log spacing sits far
below the 1e-4 pins of the derivative and round-trip tests."""

_BREMS_GRID_POINTS: int = 1024
"""Nodes of the cached bremsstrahlung grid of
:meth:`CrossSectionSource.bremsstrahlung_step_coefficients`: a third of a second
of quadrature per ``(material, k_cut)``, for an interpolation error of a few
parts per million (measured values in that method's docstring)."""


class PhotonProcess:
    """Enumeration of photon interaction channels.

    Integer-valued rather than a ``enum.Enum`` so that the values can cross into
    Warp kernels and the reference backend unchanged.
    """

    COMPTON = 0
    PHOTOELECTRIC = 1
    PAIR = 2
    RAYLEIGH = 3


class CrossSectionSource(ABC):
    """Abstract source of interaction data for photons and electrons.

    Implementations are constructed once, on the host, and then expose flat array
    handles to the kernels. The abstract methods below are the *host-side* query
    API used for construction, validation, and the reference backend. Kernel-side
    access goes through the flattened tables that ``build_tables`` returns.

    **Immutability contract.** A source must not change its answers after
    construction: the engine and the head pre-solve memoise results of the query
    API per source object (:mod:`pyradmc.geometry.mucache`). If a source is
    modified in place anyway, call :func:`pyradmc.geometry.mucache.clear` before
    the next run.
    """

    @property
    def material_table(self) -> MaterialTable:
        """The table this source's material indices point into.

        The registry by default. An engine refuses a grid whose table names another
        material at any index the two share
        (:func:`~pyradmc.geometry.grid.check_grid_materials`), so a source over other
        materials must override this. The quantities derived from a material's
        composition below are computed from its rows.
        """
        return DEFAULT_MATERIAL_TABLE

    @property
    def n_materials(self) -> int:
        """How many rows of :attr:`material_table` this source can answer for.

        Tables are flattened for material indices ``0 .. n_materials - 1``
        (:func:`~pyradmc.data.tables.build_cross_section_tables` sizes its rows by
        this), and a query beyond it must raise rather than approximate: a source
        silently answering for a material it has no data for is a silent transport
        bias. The default — the full table — is for material-*independent*
        sources (test instruments); a calibrated source overrides it with its real
        coverage (the analytic source: the low-Z registry media; the tabulated source: the
        compiled row count).
        """
        return len(self.material_table)

    @property
    def energy_max(self) -> float:
        """Highest particle energy, in MeV, this source's data is valid for.

        The energy counterpart of :attr:`n_materials`, enforced the same way: fail
        closed. Tables are refused above it
        (:func:`~pyradmc.data.tables.build_cross_section_tables`), the engines refuse
        a source whose ``max_energy`` exceeds it (:func:`require_energy_domain`),
        and the restricted-range lookup raises above it instead of clamping. Every
        secondary is born below its primary's energy, so one bound covers photons
        and electrons alike.

        The default — unbounded — is for material- and energy-independent test
        instruments. A calibrated source overrides it with what its data actually
        covers: the analytic source its 1 GeV calibration range, the tabulated
        source its compiled grid top.
        """
        return math.inf

    @property
    def provenance(self) -> str:
        """Human-readable citation for the data this source answers from.

        Carried into every result's
        :class:`~pyradmc.backends.results.RunProvenance` so an archived dose says
        which cross-sections produced it — the single most consequential thing about
        a run and the one least recoverable from the dose array. The default names
        the class, which is honest but uninformative; a source built from compiled
        data overrides it with that data's own provenance string.
        """
        return type(self).__name__

    # -- photons ------------------------------------------------------------

    @abstractmethod
    def mu_over_rho(self, energy: float, material: int, process: int) -> float:
        """Mass attenuation coefficient for one process, in cm^2/g.

        Parameters
        ----------
        energy
            Photon energy in MeV.
        material
            Material index into the material table.
        process
            One of the :class:`PhotonProcess` constants.
        """

    @abstractmethod
    def mu_over_rho_total(self, energy: float, material: int) -> float:
        """Total mass attenuation coefficient, in cm^2/g.

        Must equal the sum over enabled processes. This redundancy is deliberate:
        it is a contract test (``tests/unit/test_xs_contract.py``).
        """

    @abstractmethod
    def majorant(self, energy: float) -> float:
        """Woodcock majorant: the maximum macroscopic total cross-section, in 1/cm.

        Taken over all materials and densities present in the geometry, at the given
        energy. Delta (fictitious) scattering makes up the difference. The majorant
        must never be exceeded by any real macroscopic cross-section in the geometry;
        this is a contract test, and violating it silently biases the transport.

        See Woodcock et al. (1965), ANL-7050.
        """

    def sample_coherent_cos_theta(self, energy: float, material: int, rng_state: object) -> float:
        """Sample the coherent (Rayleigh) polar scattering cosine.

        The default is the Thomson distribution (zero-momentum-transfer, flat form
        factor); a source with real atomic form-factor data (the tabulated backend)
        overrides this to sample the forward-peaked coherent distribution. Kept on the
        source, not as a free function, because the angular shape *is* cross-section data
        (AGENTS.md 2.6): the sampling math lives in :mod:`pyradmc.physics.rayleigh`, the
        data that selects it lives here.
        """
        from pyradmc.physics.rayleigh import sample_rayleigh_cos_theta

        return sample_rayleigh_cos_theta(rng_state)

    def coherent_cumulative(
        self, x_grid: npt.NDArray[np.float64], material: int
    ) -> npt.NDArray[np.float64]:
        r"""Return the coherent form-factor cumulative ``A(x)=\int_0^x F^2 x' dx'`` on ``x_grid``.

        This is the flattened, kernel-consumable face of :meth:`sample_coherent_cos_theta`:
        :func:`~pyradmc.data.tables.build_cross_section_tables` calls it per material to
        fill the table the Warp kernel inverts. The default is the flat form factor,
        ``A(x) = x^2/2``, which the sampler inverts to the Thomson distribution — so an
        analytic (zero-coherent) source needs no override, and a form-factor source
        (tabulated) resamples its compiled cumulative onto ``x_grid``.
        """
        return 0.5 * np.asarray(x_grid, dtype=np.float64) ** 2

    # -- electrons ----------------------------------------------------------

    @abstractmethod
    def restricted_stopping_power(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted collision stopping power, in MeV cm^2/g.

        Energy losses above ``delta_cut`` are excluded, being handled explicitly as
        discrete Moller (or Bhabha) events in the Class II scheme.

        Berger-Seltzer formulation; see ICRU Report 37 (1984).
        """

    @abstractmethod
    def radiative_stopping_power(self, energy: float, material: int) -> float:
        """Radiative (bremsstrahlung) stopping power, in MeV cm^2/g."""

    @abstractmethod
    def moller_cross_section(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted Moller cross-section per unit mass, in cm^2/g.

        Total cross-section for a discrete knock-on collision transferring more than
        ``delta_cut`` (MeV, kinetic) to a delta ray. Zero when ``energy`` is at or
        below ``2 * delta_cut``: by indistinguishability the delta is the *lower*
        energy outgoing electron, so it can carry at most half the kinetic energy.

        Consistency contract (tested): the energy moment of the Moller differential
        cross-section above ``delta_cut`` equals the difference between the
        unrestricted and restricted collision stopping powers. Moller (1932),
        doi:10.1002/andp.19324060506.
        """

    @abstractmethod
    def csda_range(self, energy: float, material: int) -> float:
        """Continuous-slowing-down-approximation range, in g/cm^2.

        Used for range rejection. An overestimate is safe (it rejects less); an
        underestimate biases the dose. Implementations must document which side they
        err on.
        """

    @abstractmethod
    def scattering_power(self, energy: float, material: int, delta_cut: float) -> float:
        """Mass angular scattering power, in rad^2 cm^2/g.

        Drives the multiple-elastic-scattering hinge deflection: ``T rho s`` is
        the small-step ``<theta^2>`` handed to the sampler. Because
        Goudsmit-Saunderson pins ``<cos theta> = exp(-s N sigma_tr)`` exactly,
        this must be the *first transport moment* ``2 (N_A/A) sigma_el G_1`` of
        the screened scattering law — a core-width fit such as Highland's is not the same
        quantity and under-scatters at high energy (the analytic source's
        docstring records the approximation). ``delta_cut`` partitions the
        electron-electron moment: transfers below it remain condensed here,
        while the moment of above-cutoff Moller events is excluded because those
        deflections are transported explicitly by the Class-II loop.
        """

    def elastic_screening(self, energy: float, material: int) -> float:
        r"""Moliere screening parameter of the elastic scattering law, dimensionless.

        Where :meth:`scattering_power` fixes the *strength* of multiple
        scattering, this fixes the *shape*: it is the parameter of the
        screened-Rutherford single-scattering law whose Legendre moments drive
        the Goudsmit-Saunderson angular distribution
        (:mod:`pyradmc.data.goudsmit_saunderson`). The two are consistent by
        construction — the elastic cross-section is back-derived from
        ``T = 2 (N_A/M) sigma_el G_1(eta)`` — so the GS mean-square deflection
        over a short step reproduces the Fermi-Eyges ``T rho s`` exactly. That
        anchoring is a contract test
        (``tests/unit/test_elastic_screening.py``): it is what makes GS a
        refinement of the shipped hinge rather than a rescaling of it.

        Concrete on the interface, computed from the material's elemental
        composition, so no implementation can silently omit it and the analytic
        and tabulated backends cannot drift apart on the angular shape. A source
        carrying real elastic differential data may override it.
        """
        from pyradmc.data.goudsmit_saunderson import moliere_screening

        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        return moliere_screening(self.material_table[material].composition, energy)

    def elastic_spin_factor(self, material: int) -> McKinleyFeshbachLaw | None:
        r"""Return the spin factor of the elastic single-scattering shape, or ``None``.

        :meth:`elastic_screening` gives the screened-Rutherford shape; a source
        whose elastic data carries the Mott (spin) reduction of large angles
        returns the :class:`~pyradmc.data.goudsmit_saunderson.McKinleyFeshbachLaw`
        that multiplies it. The Goudsmit-Saunderson tables are then built with
        that law, and :meth:`scattering_power` stays the transport moment they are
        anchored to: the law sets only the shape at a given moment, so a source's
        shape and moment must come from the same data (``docs/decisions.md``,
        "Spin factor in the tabulated GS shape").

        ``None`` here: screened Rutherford, the shape whose moment the analytic
        source computes. A source carrying elastic data with spin overrides it.
        """
        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        return None

    def sample_gs_cos_theta(
        self, mean_square_angle: float, energy: float, material: int, rng_state: object
    ) -> float:
        """Sample the Goudsmit-Saunderson multiple-scattering deflection cosine.

        The exact multiple-scattering angle for the substep, in place of the
        small-angle Gaussian of :func:`pyradmc.physics.msc.sample_hinge_cos_theta`.
        Takes the *same* ``mean_square_angle = T rho s`` the Gaussian hinge takes
        and consumes the same single uniform, so the two are drop-in
        alternatives that do not shift the random stream relative to each other —
        which is what lets a transport comparison isolate the angular model.

        Kept on the source rather than as a free function for the reason the
        coherent sampler is (see :meth:`sample_coherent_cos_theta`): the angular
        shape *is* cross-section data. The sampling math lives in
        :mod:`pyradmc.physics.gs`; the table that selects it lives here.

        Tables are memoized on a log-spaced ``(eta, <theta^2>)`` grid. Binning is
        safe because the table is normalized in a scaled deflection: the
        rescaling by this call's exact ``<1 - cos theta>`` restores the first
        moment exactly, so the grid resolution perturbs only the shape.
        Missing rows consult the persistent GS grid shared with Warp; a cold
        cache grows to the rectangle of requested nodes without eagerly
        constructing the full transport window. A material with a spin law
        (:meth:`elastic_spin_factor`) reads its own law's grid.
        """
        from pyradmc.data.goudsmit_saunderson import gs_grid_nodes
        from pyradmc.physics.gs import sample_gs_cos_theta_bilinear

        if mean_square_angle <= 0.0:
            return 1.0
        eta = self.elastic_screening(energy, material)
        law = self.elastic_spin_factor(material)
        # Screened-Rutherford rows are shared by every material; a law's rows are
        # the material's own (keyed by material: cheaper to hash than the law).
        prefix: tuple[int, ...] = () if law is None else (material,)

        cache: dict[tuple[int, ...], npt.NDArray[np.float64]] | None = getattr(
            self, "_gs_table_cache", None
        )
        if cache is None:
            cache = {}
            self._gs_table_cache = cache

        # Grid in log space: both parameters span decades over the transported
        # range (eta ~ 3, <theta^2> ~ 2), and the distribution varies smoothly
        # in their logarithms. The lookup interpolates between the four
        # bracketing nodes rather than snapping to the nearest, because the
        # shape is irreducibly two-dimensional and refining a nearest-bin grid
        # to the same fidelity costs quadratically more table.
        fx = math.log(eta) * _GS_BINS_PER_LOG
        fy = math.log(max(mean_square_angle, _GS_THETA2_MIN)) * _GS_BINS_PER_LOG
        ix, iy = math.floor(fx), math.floor(fy)

        def row(i: int, j: int) -> npt.NDArray[np.float64]:
            table = cache.get((*prefix, i, j))
            if table is None:
                rows = gs_grid_nodes(ix, iy, law)
                (
                    cache[(*prefix, ix, iy)],
                    cache[(*prefix, ix + 1, iy)],
                    cache[(*prefix, ix, iy + 1)],
                    cache[(*prefix, ix + 1, iy + 1)],
                ) = rows
                table = cache[(*prefix, i, j)]
            return table

        return sample_gs_cos_theta_bilinear(
            row(ix, iy),
            row(ix + 1, iy),
            row(ix, iy + 1),
            row(ix + 1, iy + 1),
            fx - ix,
            fy - iy,
            _GS_TABLE_NODES,
            mean_square_angle,
            rng_state,
        )

    # -- restricted-collision range (concrete: derived from the queries above) --

    def restricted_range(self, energy: float, material: int, delta_cut: float) -> float:
        r"""Restricted-collision range down to ``delta_cut``, in g/cm^2.

        .. math::

            r(E) = \int_{\Delta}^{E} \frac{dE'}{S_{col}(E', \Delta)}

        with the *restricted collision* stopping power of
        :meth:`restricted_stopping_power` — radiative and discrete-Moller losses
        are booked separately by the Class II scheme, so this is exactly the mass
        path over which the transport loop's continuous loss takes ``E`` to the
        cutoff. Together with :meth:`energy_after_mass_path` it defines the
        exact-energy-loss substep (DPM; Sempau et al. 2000,
        doi:10.1088/0031-9155/45/8/315), replacing the first-order
        ``S(E_start) * rho * s`` linearization.

        Concrete on the interface: implementations answer through
        :meth:`restricted_stopping_power`, so the range can never disagree with
        the stopping power it integrates (trapezoid on a dense log grid, cached
        per ``(material, delta_cut)``; node count pinned by the derivative and
        round-trip tests).
        """
        log_e, cumulative = self._range_grid(material, delta_cut)
        e = max(energy, delta_cut)
        if e > self.energy_max * (1.0 + DOMAIN_EDGE_RTOL) or math.log(e) > log_e[-1]:
            raise ValueError(
                f"restricted range queried at {energy} MeV, outside the energy domain of "
                f"{type(self).__name__} (energy_max={self.energy_max} MeV)"
            )
        return float(np.interp(np.log(e), log_e, cumulative))

    def energy_after_mass_path(
        self, energy: float, material: int, delta_cut: float, mass_path: float
    ) -> float:
        """Energy after a continuous-loss mass path, ``r^-1(r(E) - mass_path)``.

        Clamped to ``[delta_cut, energy]``: a path at or beyond the remaining
        range returns exactly ``delta_cut`` (the loop's range-out branch), and
        interpolation wiggle can never *gain* energy.
        """
        log_e, cumulative = self._range_grid(material, delta_cut)
        remaining = self.restricted_range(energy, material, delta_cut) - mass_path
        if remaining <= 0.0:
            return delta_cut
        e_end = float(np.exp(np.interp(remaining, cumulative, log_e)))
        return min(max(e_end, delta_cut), energy)

    def _range_grid(
        self, material: int, delta_cut: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the cached ``(log E nodes, cumulative range)`` grid for one key."""
        cache: (
            dict[tuple[int, float], tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None
        ) = getattr(self, "_restricted_range_cache", None)
        if cache is None:
            cache = {}
            self._restricted_range_cache = cache
        key = (material, delta_cut)
        grids = cache.get(key)
        if grids is None:
            from pyradmc.data.grids import extendable_log_grid

            top = self.energy_max * (1.0 + DOMAIN_EDGE_RTOL)
            energies = extendable_log_grid(
                delta_cut,
                _RANGE_GRID_E_REF,
                _RANGE_GRID_POINTS,
                e_top=top if math.isfinite(top) else _RANGE_GRID_E_REF,
            )
            inv_s = np.array(
                [
                    1.0 / self.restricted_stopping_power(float(e), material, delta_cut)
                    for e in energies
                ]
            )
            cumulative = np.concatenate(
                ([0.0], np.cumsum(np.diff(energies) * 0.5 * (inv_s[1:] + inv_s[:-1])))
            )
            grids = (np.log(energies), cumulative)
            cache[key] = grids
        return grids

    # -- screened Bethe-Heitler bremsstrahlung (concrete: derived from the above) --

    def bremsstrahlung_screening(self, material: int) -> BremsScreening:
        """Screening parameters of the screened Bethe-Heitler photon spectrum.

        The per-material numbers that select the *shape* the sampler in
        :mod:`pyradmc.physics.brems_bh` draws from; computed from the material's
        elemental composition by
        :func:`pyradmc.data.bethe_heitler.screening_parameters` (compound rule and
        its measured error there). Concrete on the interface for the reason
        :meth:`elastic_screening` is: no implementation can silently omit it, and
        the analytic and tabulated backends cannot drift apart on the shape. A
        source carrying real differential bremsstrahlung data would override the
        three methods of this block together.
        """
        from pyradmc.data.bethe_heitler import screening_parameters

        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        cache: dict[int, BremsScreening] | None = getattr(self, "_brems_screening_cache", None)
        if cache is None:
            cache = {}
            self._brems_screening_cache = cache
        screening = cache.get(material)
        if screening is None:
            screening = screening_parameters(self.material_table[material].composition)
            cache[material] = screening
        return screening

    def bremsstrahlung_cross_section(self, energy: float, material: int, k_cut: float) -> float:
        r"""Cross-section for emitting a photon above ``k_cut``, per unit mass, in cm^2/g.

        The discrete channel of the screened Bethe-Heitler model,

        .. math::

            \frac{\sigma}{\rho} = \frac{S_{rad}}{\rho}\,
                \frac{\int_{k_{cut}}^{T} G(k)/k\, dk}{\int_0^{T} G(k)\, dk},

        i.e. the model's spectral shape ``G`` normalized so that its radiated
        energy is exactly :meth:`radiative_stopping_power` (see
        :mod:`pyradmc.data.bethe_heitler`). Zero for ``energy <= k_cut``.

        Consistency contract (tested): this times the mean photon energy of the
        shape on ``[k_cut, T]``, plus
        :meth:`restricted_radiative_stopping_power`, equals
        :meth:`radiative_stopping_power`. A transport loop using this channel must
        therefore charge the electron the *restricted* radiative stopping power
        continuously, never the total — the total would double-count every
        photon above ``k_cut``.

        Evaluated by quadrature on every call (no cache): exact. The reference
        loop reads :meth:`bremsstrahlung_step_coefficients`, which interpolates
        these values; kernels read the flattened
        :class:`~pyradmc.data.bethe_heitler.BetheHeitlerTables`.
        """
        return self._bremsstrahlung_split(energy, material, k_cut)[0]

    def restricted_radiative_stopping_power(
        self, energy: float, material: int, k_cut: float
    ) -> float:
        r"""Radiative stopping power from photons below ``k_cut``, in MeV cm^2/g.

        .. math::

            \frac{S_{rad}^{<}}{\rho} = \frac{S_{rad}}{\rho}\,
                \frac{\int_0^{k_{cut}} G(k)\, dk}{\int_0^{T} G(k)\, dk},

        the part of the radiative loss that stays continuous (and, the photons
        being below the transport cutoff, local) when photons above ``k_cut`` are
        sampled as discrete events with :meth:`bremsstrahlung_cross_section`.
        Equals :meth:`radiative_stopping_power` for ``energy <= k_cut``.
        """
        return self._bremsstrahlung_split(energy, material, k_cut)[1]

    def _bremsstrahlung_split(
        self, energy: float, material: int, k_cut: float
    ) -> tuple[float, float]:
        """``(discrete cross-section, restricted stopping power)`` for one query.

        The last answer is remembered: a transport step asks for both halves at the
        same ``(energy, material, k_cut)``, and they share one quadrature.
        """
        from pyradmc.data.bethe_heitler import shape_integrals

        if energy <= 0.0:
            raise ValueError(f"non-positive electron kinetic energy {energy} MeV")
        if k_cut <= 0.0:
            raise ValueError(f"non-positive photon threshold {k_cut} MeV")
        key = (energy, material, k_cut)
        last: tuple[tuple[float, int, float], tuple[float, float]] | None = getattr(
            self, "_brems_split_last", None
        )
        if last is not None and last[0] == key:
            return last[1]
        screening = self.bremsstrahlung_screening(material)
        total = self.radiative_stopping_power(energy, material)
        if energy <= k_cut:
            split = (0.0, total)
        else:
            below, above, count = shape_integrals(energy, k_cut, screening)
            norm = total / (below + above)
            split = (norm * count, norm * below)
        self._brems_split_last = (key, split)
        return split

    def bremsstrahlung_step_coefficients(
        self, energy: float, material: int, k_cut: float
    ) -> tuple[float, float]:
        """``(discrete cross-section, restricted radiative stopping power)``, interpolated.

        The pair a transport substep needs — :meth:`bremsstrahlung_cross_section`
        in cm^2/g and :meth:`restricted_radiative_stopping_power` in MeV cm^2/g at
        one ``(energy, material, k_cut)`` — read from a grid instead of integrated.
        The two exact methods cost a quadrature per call (about 0.3 ms), which a
        per-substep caller cannot afford; this is to them what
        :meth:`restricted_range` is to :meth:`restricted_stopping_power`.

        Both are interpolated linearly in ``log E`` on
        :data:`_BREMS_GRID_POINTS` log-spaced nodes from ``k_cut`` to
        :data:`_RANGE_GRID_E_REF`, each node an exact evaluation, cached per
        ``(material, k_cut)``. A source whose declared domain
        (:attr:`energy_max`) reaches higher gets nodes appended at the same spacing
        up to that domain (:func:`~pyradmc.data.grids.extendable_log_grid`, as for
        the restricted range), so every value below 64 MeV is the same whatever
        the domain (test-pinned). The grid starts *at* the threshold, where the
        cross-section leaves zero as ``ln(E / k_cut)`` — linear in the
        interpolation variable, so the onset is not smeared. Measured against the
        exact methods in water at ``k_cut`` = 50 keV: at most 5.3e-6 relative on
        the cross-section and 1.7e-6 on the stopping power for ``E`` >= 0.2 MeV;
        within the first node spacing above the threshold, where the
        cross-section itself vanishes, at most 1.1e-3 of it (test-pinned).

        Outside the grid the exact methods answer: at or below ``k_cut`` there is
        no discrete channel, and above the grid's upper edge nothing is clamped
        or extrapolated. This method does not police the energy domain: the
        restricted-range lookup the same substep makes is what raises above it.
        """
        if energy <= k_cut:
            return self._bremsstrahlung_split(energy, material, k_cut)
        cache: (
            dict[
                tuple[int, float],
                tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
            ]
            | None
        ) = getattr(self, "_brems_step_cache", None)
        if cache is None:
            cache = {}
            self._brems_step_cache = cache
        key = (material, k_cut)
        grids = cache.get(key)
        if grids is None:
            from pyradmc.data.grids import extendable_log_grid

            top = self.energy_max * (1.0 + DOMAIN_EDGE_RTOL)
            energies = extendable_log_grid(
                k_cut,
                _RANGE_GRID_E_REF,
                _BREMS_GRID_POINTS,
                e_top=top if math.isfinite(top) else _RANGE_GRID_E_REF,
            )
            split = np.array(
                [self._bremsstrahlung_split(float(e), material, k_cut) for e in energies]
            )
            grids = (np.log(energies), split[:, 0].copy(), split[:, 1].copy())
            cache[key] = grids
        log_e, cross_section, restricted = grids
        x = math.log(energy)
        if x > log_e[-1]:
            return self._bremsstrahlung_split(energy, material, k_cut)
        return (
            float(np.interp(x, log_e, cross_section)),
            float(np.interp(x, log_e, restricted)),
        )

    # -- positrons (concrete: closed forms over the material registry) ----------

    def positron_restricted_stopping_power(
        self, energy: float, material: int, delta_cut: float
    ) -> float:
        """Restricted *positron* collision stopping power, in MeV cm^2/g.

        The positron twin of :meth:`restricted_stopping_power`: energy losses
        above ``delta_cut`` are excluded, being handled as discrete Bhabha events
        (:meth:`bhabha_cross_section`). Saturates at ``delta_cut >= energy`` (the
        unrestricted value), where the electron's saturates at ``energy / 2``.
        Berger-Seltzer positron formula, ICRU Report 37 (1984):
        :func:`pyradmc.data.positron.positron_restricted_collision_stopping`
        (governing equation and stated approximations there).

        Concrete on the interface, evaluated from the material's
        I-value, density effect and electron density — the same inputs every
        implementation's electron stopping power is built from — so the analytic
        and tabulated backends answer identically. A source carrying positron
        stopping data of its own may override it, and must then override
        :meth:`bhabha_cross_section` consistently (tested identity: restricted
        plus the Bhabha energy moment above the cut equals the unrestricted
        value).

        **Radiative stopping of positrons is the electron's**
        (:meth:`radiative_stopping_power`) — a stated approximation, see
        :mod:`pyradmc.data.positron`.
        """
        from pyradmc.data.positron import positron_restricted_collision_stopping

        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        return positron_restricted_collision_stopping(
            energy, self.material_table[material], delta_cut
        )

    def bhabha_cross_section(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted Bhabha cross-section per unit mass, in cm^2/g.

        Total cross-section for a discrete positron-electron collision
        transferring more than ``delta_cut`` (MeV, kinetic) to a delta electron.
        Zero when ``energy`` is at or below ``delta_cut`` — *not* ``2 * delta_cut``
        as for :meth:`moller_cross_section`: the particles are distinguishable and
        the positron may transfer its whole kinetic energy. Bhabha (1936),
        doi:10.1098/rspa.1936.0046;
        :func:`pyradmc.data.positron.restricted_bhabha_cross_section`.
        """
        from pyradmc.data.positron import restricted_bhabha_cross_section

        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        return restricted_bhabha_cross_section(energy, self.material_table[material], delta_cut)

    def annihilation_cross_section(self, energy: float, material: int) -> float:
        """Two-photon annihilation-in-flight cross-section per unit mass, in cm^2/g.

        The Heitler cross-section per electron at positron kinetic energy
        ``energy`` (MeV) times the material's electron density per gram:
        :func:`pyradmc.data.positron.annihilation_cross_section_per_electron`.
        Target electrons free and at rest; one- and three-photon annihilation
        neglected. It diverges as ``1/v`` towards zero energy, which the
        transport never sees: a positron at or below the cutoff annihilates at
        rest.
        """
        from pyradmc.data.positron import annihilation_cross_section_per_electron

        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        per_gram = self.material_table[material].electrons_per_gram
        return per_gram * annihilation_cross_section_per_electron(energy)

    def positron_restricted_range(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted-collision range of a *positron* down to ``delta_cut``, in g/cm^2.

        :meth:`restricted_range` with :meth:`positron_restricted_stopping_power`
        in the integrand: the same nodes (reference span to 64 MeV, appended
        above it up to :attr:`energy_max`), the same trapezoid, and the same
        energy domain, enforced the same way — a query above ``energy_max``
        raises instead of clamping (test-pinned against the electron lookup).
        The two ranges differ at the percent level (water, 200 keV cut: the
        positron's is 1.6 % shorter just above the cut and 1.3 % longer near
        1 MeV), so a positron must not be stepped with the electron map once
        its stopping power is its own.
        """
        log_e, cumulative = self._positron_range_grid(material, delta_cut)
        e = max(energy, delta_cut)
        if e > self.energy_max * (1.0 + DOMAIN_EDGE_RTOL) or math.log(e) > log_e[-1]:
            raise ValueError(
                f"positron restricted range queried at {energy} MeV, outside the energy "
                f"domain of {type(self).__name__} (energy_max={self.energy_max} MeV)"
            )
        return float(np.interp(np.log(e), log_e, cumulative))

    def positron_energy_after_mass_path(
        self, energy: float, material: int, delta_cut: float, mass_path: float
    ) -> float:
        """Positron energy after a continuous-loss mass path; see :meth:`energy_after_mass_path`.

        Clamped to ``[delta_cut, energy]`` in the same way, and raising above the
        source's energy domain as :meth:`positron_restricted_range` does.
        """
        log_e, cumulative = self._positron_range_grid(material, delta_cut)
        remaining = self.positron_restricted_range(energy, material, delta_cut) - mass_path
        if remaining <= 0.0:
            return delta_cut
        e_end = float(np.exp(np.interp(remaining, cumulative, log_e)))
        return min(max(e_end, delta_cut), energy)

    def _positron_range_grid(
        self, material: int, delta_cut: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return the cached positron ``(log E nodes, cumulative range)`` grid for one key."""
        cache: (
            dict[tuple[int, float], tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None
        ) = getattr(self, "_positron_restricted_range_cache", None)
        if cache is None:
            cache = {}
            self._positron_restricted_range_cache = cache
        key = (material, delta_cut)
        grids = cache.get(key)
        if grids is None:
            from pyradmc.data.grids import extendable_log_grid

            # The electron grid's nodes exactly (:meth:`_range_grid`), so the two
            # maps share one rule and a wider domain only ever appends.
            top = self.energy_max * (1.0 + DOMAIN_EDGE_RTOL)
            energies = extendable_log_grid(
                delta_cut,
                _RANGE_GRID_E_REF,
                _RANGE_GRID_POINTS,
                e_top=top if math.isfinite(top) else _RANGE_GRID_E_REF,
            )
            inv_s = np.array(
                [
                    1.0 / self.positron_restricted_stopping_power(float(e), material, delta_cut)
                    for e in energies
                ]
            )
            cumulative = np.concatenate(
                ([0.0], np.cumsum(np.diff(energies) * 0.5 * (inv_s[1:] + inv_s[:-1])))
            )
            grids = (np.log(energies), cumulative)
            cache[key] = grids
        return grids

    # -- pair-production kinematics (concrete: derived from the composition) ----

    def pair_screening(self, material: int) -> PairScreening:
        """Screening scalars of the pair energy-sharing distribution, dimensionless.

        The three per-material inputs of
        :func:`pyradmc.physics.pair.sample_pair_electron_energy`
        (``screening_constant``, ``coulomb_low``, ``coulomb_high``; see
        :class:`pyradmc.data.pair.PairScreening`). They fix only the *shape* of the
        electron/positron energy sharing; the pair cross-section itself stays
        :meth:`mu_over_rho` with ``PhotonProcess.PAIR``.

        Concrete on the interface for the reason :meth:`elastic_screening` is:
        computed from the material's elemental composition
        (:func:`pyradmc.data.pair.pair_screening_parameters`, EGS4 mixture rule),
        so no implementation can omit it and no backend can drift on the shape. A
        source with differential pair data of its own may override it.
        """
        from pyradmc.data.pair import pair_screening_parameters

        if not 0 <= material < self.n_materials:
            raise ValueError(f"material index {material} beyond this source")
        return pair_screening_parameters(self.material_table[material].composition)

    # -- construction -------------------------------------------------------

    def build_tables(
        self, ecut: float, pcut: float, e_max: float, n_points: int | None = None
    ) -> CrossSectionTables:
        """Flatten host-side data into kernel-consumable array handles.

        Generic over implementations: everything flows through the abstract query
        methods above, so a source never flattens itself differently from how it
        answers the host API (that equality is what the table parity tests pin).
        The result is host NumPy; kernel backends upload and cast it. Its contents
        are frozen after construction.

        Parameters
        ----------
        ecut, pcut
            Electron and photon cutoffs in MeV the tables are built at
            (accuracy-defining, AGENTS.md section 2.8).
        e_max
            Upper grid edge in MeV; must cover the highest primary energy.
        n_points
            Grid nodes; defaults to :data:`pyradmc.data.tables.TABLE_POINTS`.
        """
        from pyradmc.data.tables import TABLE_POINTS, build_cross_section_tables

        return build_cross_section_tables(
            self,
            ecut=ecut,
            pcut=pcut,
            e_max=e_max,
            n_points=TABLE_POINTS if n_points is None else n_points,
        )


def require_energy_domain(cross_sections: CrossSectionSource, energy: float) -> None:
    """Raise unless ``energy`` (MeV) lies inside the source's declared domain.

    The single check every entry point uses — the table build on the source's
    behalf, and the engines on a primary source's ``max_energy`` before anything
    is transported — so that data never answers outside the range it was built or
    calibrated for. :data:`DOMAIN_EDGE_RTOL` absorbs rounding at the edge.
    """
    limit = cross_sections.energy_max
    if energy > limit * (1.0 + DOMAIN_EDGE_RTOL):
        raise ValueError(
            f"{energy} MeV lies outside the energy domain of {type(cross_sections).__name__} "
            f"(energy_max={limit} MeV): its data would be extrapolated or clamped there. "
            "Use a source compiled or calibrated to cover this energy."
        )
