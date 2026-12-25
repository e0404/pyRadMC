"""The ``Tables`` struct every transport kernel takes keeps its measured layout.

``Tables`` is passed by value into the helper functions, so every field on it is
paid for by every kernel that takes it, read or not. Three unread model arrays cost
the default path 2.0 to 2.7 % on CUDA; one unread int, ``air_gap_model``, cost it
1.6 to 2.0 % (12 MeV / 20 MeV electron and 6 MeV photon fields in water, three
processes per version, interleaved, 2026-12-04; docs/decisions.md). A model code the
kernels never read therefore travels on the host, next to the resident struct, and
a field is added here only with a CUDA timing of the default path beside it
(AGENTS.md section 8).
"""

from __future__ import annotations

import pytest

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

from pyradmc.backends.warp import kernels  # noqa: E402

# The struct's fields at f1d853e, before the VHEE work: the layout the default
# path was last timed against without a regression.
TABLES_FIELDS = (
    "mu_compton",
    "mu_photo",
    "mu_pair",
    "mu_rayleigh",
    "majorant",
    "stopping_restricted",
    "stopping_radiative",
    "moller",
    "csda_range",
    "scattering_power",
    "log_eta",
    "restricted_range",
    "energy_of_restricted_range",
    "coherent_x",
    "coherent_cumulative",
    "gs_values",
    "p_log_e_min",
    "p_inv_dlog",
    "e_log_e_min",
    "e_inv_dlog",
    "r_log_min",
    "r_inv_dlog",
    "n_points",
    "n_coherent",
    "gs_ix0",
    "gs_iy0",
    "gs_n_eta",
    "gs_n_theta2",
    "gs_n_u",
    "brems_model",
    "pair_model",
    "positron_model",
)


def test_tables_struct_keeps_its_timed_layout() -> None:
    assert tuple(kernels.Tables.vars) == TABLES_FIELDS


@pytest.mark.parametrize(
    "air_gap", [kernels.AIR_GAP_VACUUM, kernels.AIR_GAP_ANALYTIC, kernels.AIR_GAP_TRANSPORT]
)
def test_kernel_selection_takes_the_air_gap_model_from_the_host(air_gap: int) -> None:
    """The air-gap code is an argument of the selectors, not a struct field."""
    tab = kernels.Tables()
    tab.brems_model = kernels.BREMS_THIN_TARGET
    tab.pair_model = kernels.PAIR_UNIFORM_SPLIT
    tab.positron_model = kernels.POSITRON_MOLLER_AT_REST
    assert kernels.electron_kernel_for(tab, air_gap) is kernels.make_electron_kernel(
        kernels.BREMS_THIN_TARGET, kernels.POSITRON_MOLLER_AT_REST, air_gap
    )
    assert kernels.photon_kernel_for(tab, air_gap) is kernels.make_photon_kernel(
        kernels.PAIR_UNIFORM_SPLIT, air_gap
    )
