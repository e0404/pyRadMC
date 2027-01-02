"""Materials derived from a composition, and named materials with changed values.

The oracle is NIST ESTAR (Berger, Coursey, Zucker & Chang, doi:10.18434/T4NC7P), retrieved
2027-01-01: its tables for materials with a published mean excitation energy, and its
"unique material" calculation, which knows a composition and a density only, for the rest.
ESTAR evaluates the density effect with the oscillator model itself, not with a fit, and
mixes radiative stopping powers from the elements' as :mod:`pyradmc.data.derive` does.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pyradmc import ELECTRON_MASS_MEV
from pyradmc.data import berger_seltzer
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.derive import (
    OscillatorDensityEffect,
    additive_mean_excitation_ev,
    additive_radiative_anchors,
    derive_material,
    fitted_density_effect,
    read_estar_radiative,
    shifted_density_effect,
)
from pyradmc.data.elements import ELEMENTS
from pyradmc.data.material_table import (
    NAMED_MATERIALS,
    MaterialTable,
    read_material_table,
    read_named_materials,
    write_material_table,
)
from pyradmc.data.materials import MATERIALS, STANDARD_ATOMIC_WEIGHT, WATER, MaterialData

Composition = tuple[tuple[int, float], ...]

SBS = ("a", "m", "x0", "x1", "cbar", "delta0")
ENERGIES = (0.1, 0.5, 1.0, 2.0, 6.0, 10.0, 20.0, 50.0, 200.0)

COLLISION_TOLERANCE = 0.0035
"""Collision stopping power against ESTAR; the registry's published rows reach 0.51 %."""

DELTA_TOLERANCE = 0.06
"""Density effect, absolute; the published coefficients of water differ by 0.097."""


def _by_mass(**atoms: int) -> Composition:
    """Return the mass fractions of a formula, ``_by_mass(C=2, F=4)``."""
    number = {data.symbol: z for z, data in ELEMENTS.items()}
    mass = {number[s]: n * STANDARD_ATOMIC_WEIGHT[number[s]] for s, n in atoms.items()}
    return tuple(sorted((z, m / sum(mass.values())) for z, m in mass.items()))


PTFE = _by_mass(C=2, F=4)
PMMA = _by_mass(C=5, H=8, O=2)
LUNG_LIKE: Composition = (
    (1, 0.103),
    (6, 0.105),
    (7, 0.031),
    (8, 0.749),
    (11, 0.002),
    (15, 0.002),
    (16, 0.003),
    (17, 0.003),
    (19, 0.002),
)

# ESTAR "unique material": composition, density, the I-value it derives (eV), collision
# stopping power (MeV cm^2/g) at ENERGIES.
ESTAR_DERIVED = {
    "ptfe": (PTFE, 2.2, 103.3, (3.401, 1.692, 1.539, 1.523, 1.605, 1.656, 1.723, 1.803, 1.909)),
    "pvc": (
        _by_mass(C=2, H=3, Cl=1),
        1.3,
        108.2,
        (3.604, 1.793, 1.633, 1.623, 1.73, 1.791, 1.866, 1.953, 2.072),
    ),
    "ti_al": (
        ((13, 0.06), (22, 0.94)),
        4.5,
        228.1,
        (2.893, 1.461, 1.346, 1.352, 1.459, 1.518, 1.591, 1.674, 1.784),
    ),
    "lung_at_0.26": (
        LUNG_LIKE,
        0.26,
        75.1,
        (4.08, 2.017, 1.857, 1.869, 1.981, 2.042, 2.124, 2.227, 2.357),
    ),
    "pmma": (PMMA, 1.19, 70.9, (4.03, 1.982, 1.792, 1.764, 1.853, 1.909, 1.983, 2.069, 2.187)),
}

# ESTAR "unique material": the I-value (eV) it derives for a compound at 2 g/cm^3, and for
# a gas at 0.002 g/cm^3.
ESTAR_EXCITATION = {
    (("N", 1), ("H", 3)): 53.0,
    (("Na", 1), ("F", 1)): 140.2,
    (("P", 1), ("H", 3)): 132.8,
    (("H", 2), ("S", 1)): 156.5,
    (("K", 1), ("F", 1)): 174.2,
    (("Mg", 1), ("O", 1)): 143.8,
    (("Ca", 1), ("O", 1)): 176.1,
    (("H", 1), ("Cl", 1)): 159.0,
    (("Ti", 1), ("O", 2)): 179.5,
    (("Zn", 1), ("O", 1)): 286.1,
    (("W", 1), ("O", 3)): 497.5,
    (("Fe", 2), ("O", 3)): 227.3,
    (("Cu", 1), ("O", 1)): 278.7,
    (("Ni", 1), ("O", 1)): 269.3,
    (("Al", 2), ("O", 3)): 142.6,
    (("C", 1), ("Ar", 1), ("H", 1)): 153.1,
}
ESTAR_GAS_EXCITATION = {
    (("H", 1), ("F", 1)): 96.2,
    (("H", 1), ("Cl", 1)): 159.0,
    (("C", 1), ("O", 2)): 88.7,
    (("N", 1), ("H", 3)): 53.0,
    (("S", 1), ("F", 6)): 131.0,
}

# ESTAR's tables: composition, density, published I (eV), density effect at ENERGIES.
ESTAR_DELTA = {
    "carbon": (
        ((6, 1.0),),
        2.0,
        81.0,
        (0.04015, 0.3479, 0.7364, 1.331, 2.602, 3.312, 4.433, 6.141, 8.878),
    ),
    "aluminium": (
        ((13, 1.0),),
        2.6989,
        166.0,
        (0.01513, 0.1569, 0.3339, 0.6349, 1.661, 2.384, 3.484, 5.068, 7.716),
    ),
    "titanium": (
        ((22, 1.0),),
        4.54,
        233.0,
        (0.02987, 0.208, 0.427, 0.8184, 1.806, 2.402, 3.388, 4.939, 7.529),
    ),
    "copper": (
        ((29, 1.0),),
        8.96,
        322.0,
        (0.02404, 0.2958, 0.5799, 1.011, 2.052, 2.664, 3.597, 5.054, 7.59),
    ),
    "tungsten": (
        ((74, 1.0),),
        19.3,
        727.0,
        (0.01577, 0.1515, 0.3575, 0.7015, 1.544, 2.07, 2.91, 4.252, 6.67),
    ),
    "ptfe": (PTFE, 2.2, 99.1, (0.0, 0.04753, 0.3541, 0.9383, 2.294, 3.039, 4.155, 5.814, 8.531)),
    "pmma": (PMMA, 1.19, 74.0, (0.0, 0.04112, 0.3679, 0.9689, 2.327, 3.073, 4.202, 5.889, 8.617)),
    "calcium_fluoride": (
        _by_mass(Ca=1, F=2),
        3.18,
        166.0,
        (0.0, 0.07004, 0.3167, 0.7981, 1.953, 2.615, 3.656, 5.253, 7.898),
    ),
    "water": (
        _by_mass(H=2, O=1),
        1.0,
        75.0,
        (0.0, 0.0, 0.2428, 0.8218, 2.227, 2.992, 4.107, 5.741, 8.447),
    ),
}


def _collision(energy: float, material: MaterialData) -> float:
    return berger_seltzer.restricted_collision_stopping(energy, material, energy / 2.0)


class TestElements:
    """The per-element data are complete and consistent."""

    def test_every_weighted_element_has_data(self) -> None:
        """A composition the package can weigh can also be derived from."""
        assert set(ELEMENTS) == set(STANDARD_ATOMIC_WEIGHT)
        assert {"F", "Ti"} <= {data.symbol for data in ELEMENTS.values()}

    @pytest.mark.parametrize("z", sorted(ELEMENTS))
    def test_shells_hold_every_electron(self, z: int) -> None:
        """Occupancies sum to Z, tightest first, with the conduction electrons outermost."""
        data = ELEMENTS[z]
        assert sum(n for n, _ in data.shells) == z
        bindings = [energy for _, energy in data.shells]
        assert bindings == sorted(bindings, reverse=True)
        assert 0 <= data.conduction_electrons < z


class TestRules:
    """Each derived quantity against ESTAR."""

    @pytest.mark.parametrize("name", ["water", "air", "lung", "adipose", "cortical_bone"])
    def test_element_sums_give_the_published_radiative_anchors(self, name: str) -> None:
        """Mass-weighted element values reproduce ESTAR's compound tables to rounding."""
        material = NAMED_MATERIALS[name]
        low, high = additive_radiative_anchors(material.composition)
        published = (*material.radiative_anchors, *material.radiative_high_anchors)
        assert [e for e, _ in (*low, *high)] == [e for e, _ in published]
        np.testing.assert_allclose(
            [s for _, s in (*low, *high)], [s for _, s in published], rtol=1.0e-3
        )

    @pytest.mark.parametrize("name", sorted(ESTAR_DERIVED))
    def test_mean_excitation_is_estars(self, name: str) -> None:
        """Additivity with ICRU 37's constituent values gives ESTAR's own I-value.

        The lung was entered there element by element, which ESTAR takes for a mixture of
        unbound elements: 0.07 eV less.
        """
        composition, density, excitation, _ = ESTAR_DERIVED[name]
        assert additive_mean_excitation_ev(composition, density) == pytest.approx(
            excitation, abs=0.11 if name == "lung_at_0.26" else 0.01
        )

    def test_constituent_values_are_estars(self) -> None:
        """Compounds and gases that together hold every element, to the printed digit."""
        seen: set[str] = set()
        for cases, density in ((ESTAR_EXCITATION, 2.0), (ESTAR_GAS_EXCITATION, 0.002)):
            for formula, excitation in cases.items():
                seen.update(symbol for symbol, _ in formula)
                ours = additive_mean_excitation_ev(_by_mass(**dict(formula)), density)
                assert ours == pytest.approx(excitation, abs=0.01), formula
        assert seen == {data.symbol for data in ELEMENTS.values()}

    def test_mean_excitation_rules_for_gases_metals_and_elements(self) -> None:
        """Gases, alloys and pure elements take other constituent values than compounds."""
        air, alloy = NAMED_MATERIALS["air"], NAMED_MATERIALS["tungsten_alloy"]
        assert additive_mean_excitation_ev(air.composition, air.density) == pytest.approx(
            85.7, abs=0.5
        )
        assert additive_mean_excitation_ev(alloy.composition, alloy.density) == pytest.approx(
            692.5, abs=0.1
        )
        for z, density in ((6, 2.0), (16, 2.0), (22, 4.54)):
            assert additive_mean_excitation_ev(((z, 1.0),), density) == pytest.approx(
                ELEMENTS[z].mean_excitation_ev
            )

    @pytest.mark.parametrize("name", sorted(ESTAR_DELTA))
    def test_oscillator_density_effect_is_estars(self, name: str) -> None:
        """The model itself agrees to 0.002, its fitted coefficients to 0.06."""
        composition, density, excitation, expected = ESTAR_DELTA[name]
        model = OscillatorDensityEffect(composition, density, excitation)
        params = fitted_density_effect(composition, density, excitation)
        tau = np.array(ENERGIES) / ELECTRON_MASS_MEV
        exact = model(0.5 * np.log10(tau * (tau + 2.0)))
        np.testing.assert_allclose(exact, expected, atol=0.002)
        fitted = [berger_seltzer.density_effect(float(t), params) for t in tau]
        np.testing.assert_allclose(fitted, expected, atol=DELTA_TOLERANCE)

    def test_fit_has_the_exact_high_energy_limit(self) -> None:
        """``Cbar`` is ``2 ln(I / hbar omega_p) + 1``, which the published rows obey too."""
        water = NAMED_MATERIALS["water"]
        params = fitted_density_effect(water.composition, water.density, 75.0)
        assert params.cbar == pytest.approx(water.sternheimer.cbar, abs=3.0e-4)

    def test_fit_is_the_same_on_every_platform(self) -> None:
        """Pinned in full: the coefficients enter a table's identity."""
        params = fitted_density_effect(PTFE, 2.2, 99.1)
        assert tuple(params) == PTFE_COEFFICIENTS

    @pytest.mark.parametrize("name", sorted(ESTAR_DERIVED))
    def test_a_bare_composition_has_estars_stopping_power(self, name: str) -> None:
        """Composition and density alone give ESTAR's collision stopping power."""
        composition, density, _, expected = ESTAR_DERIVED[name]
        material = derive_material(name, density, composition)
        ours = [_collision(energy, material) for energy in ENERGIES]
        np.testing.assert_allclose(ours, expected, rtol=COLLISION_TOLERANCE)
        assert "derived" in material.source


PTFE_COEFFICIENTS = (0.018045, 4.2482, 0.2209, 3.3824, 3.4161, 0.0)


class TestShift:
    """Published density-effect coefficients under another density or I-value."""

    def test_no_change_is_no_change(self) -> None:
        """A row that repeats the published values keeps the coefficients bit for bit."""
        for material in MATERIALS:
            assert shifted_density_effect(material.sternheimer, 1.0, 1.0) == material.sternheimer

    def test_density_follows_the_published_relation(self) -> None:
        """Groom et al. (2001), eq. A.8: Cbar - ln r, and x0 and x1 less log10(r)/2."""
        params = NAMED_MATERIALS["lung"].sternheimer
        moved = shifted_density_effect(params, 0.26 / 1.05, 1.0)
        log_r = math.log(0.26 / 1.05)
        assert moved.cbar == pytest.approx(params.cbar - log_r, abs=2.0e-4)
        assert moved.x0 == pytest.approx(params.x0 - log_r / math.log(10.0) / 2.0, abs=1.0e-6)
        assert (moved.a, moved.m, moved.delta0) == (params.a, params.m, params.delta0)

    @pytest.mark.parametrize(
        ("name", "density", "excitation", "tolerance"),
        [
            ("water", 1.0, 78.0, 1.0e-3),
            ("cortical_bone", 1.85, 112.0, 1.0e-3),
            ("cortical_bone", 1.4, 106.4, 1.5e-3),
            ("tungsten", 17.5, 727.0, 1.0e-3),
            ("lung", 0.26, 75.3, 7.0e-3),
        ],
    )
    def test_the_change_is_the_oscillator_models(
        self, name: str, density: float, excitation: float, tolerance: float
    ) -> None:
        """The stopping power changes by what the full model says, without a jump."""
        before = NAMED_MATERIALS[name]
        old = before.mean_excitation_mev * 1.0e6
        after = dataclasses.replace(
            before,
            mean_excitation_mev=excitation * 1.0e-6,
            sternheimer=shifted_density_effect(
                before.sternheimer, density / before.density, excitation / old
            ),
        )
        models = [
            OscillatorDensityEffect(before.composition, rho, value)
            for rho, value in ((before.density, old), (density, excitation))
        ]
        for energy in np.geomspace(0.1, 250.0, 25):
            tau = energy / ELECTRON_MASS_MEV
            x = 0.5 * math.log10(tau * (tau + 2.0))
            per_delta = (
                berger_seltzer.TWO_PI_RE2_MC2
                * before.electrons_per_gram
                * (tau + 1.0) ** 2
                / (tau * (tau + 2.0))
            )
            exact = []
            for model, material in zip(models, (before, after), strict=True):
                own = berger_seltzer.density_effect(tau, material.sternheimer)
                exact.append(
                    _collision(energy, material)
                    + per_delta * (own - float(model(np.array([x]))[0]))
                )
            ours = _collision(energy, after) / _collision(energy, before)
            assert ours == pytest.approx(exact[1] / exact[0], abs=tolerance)


def _ascii(tmp_path: Path, text: str) -> MaterialTable:
    path = tmp_path / "table.txt"
    path.write_text(text, encoding="utf-8")
    return read_material_table(path)


ESTAR_FILE = """\
ESTAR: Stopping Powers and Range Tables for Electrons

WATER, LIQUID

Kinetic   Collision Radiative Total     CSDA      Radiation D. Effect
Energy    Stp. Pow. Stp. Pow. Stp. Pow. Range     Yield     Parameter
MeV       MeV cm2/g MeV cm2/g MeV cm2/g g/cm2

"""


def _estar_text(separator: str = " ", energies: tuple[float, ...] | None = None) -> str:
    """Write water's anchors, doubled, in the form of an ESTAR download."""
    water = MATERIALS[WATER]
    rows = (*water.radiative_anchors, *water.radiative_high_anchors)
    head = ESTAR_FILE if separator == " " else ESTAR_FILE.replace("Radiative", "Radiative|")
    return head + "".join(
        separator.join(f"{v:.3E}" for v in (e, 9.9, 2.0 * s, 9.9, 9.9, 9.9, 9.9)) + separator + "\n"
        for e, s in ((0.01, 3.9e-3), *rows)
        if energies is None or e in energies
    )


class TestFiles:
    """Rows that change a named material or give a composition."""

    def test_a_row_can_change_values_of_a_named_material(self, tmp_path: Path) -> None:
        """Filled fields replace the published ones; empty ones keep them."""
        table = _ascii(
            tmp_path,
            "name       material  density  I_eV\n"
            "water      -         -        78\n"
            "lung_bulk  lung      0.26     -\n"
            "air        -         -        -\n",
        )
        water, lung, air = table
        assert water.mean_excitation_mev == pytest.approx(78.0e-6)
        assert water.radiative_anchors == MATERIALS[WATER].radiative_anchors
        assert water.electrons_per_gram == MATERIALS[WATER].electrons_per_gram
        assert water.sternheimer.cbar > MATERIALS[WATER].sternheimer.cbar
        assert _collision(300.0, water) / _collision(300.0, MATERIALS[WATER]) == pytest.approx(
            1.0, abs=1.0e-4
        )  # the density effect has taken over: I no longer matters
        assert _collision(0.2, water) < 0.997 * _collision(0.2, MATERIALS[WATER])
        assert lung.density == 0.26
        assert _collision(10.0, lung) > 1.04 * _collision(10.0, NAMED_MATERIALS["lung"])
        assert air is NAMED_MATERIALS["air"]
        assert "I 78 eV" in water.source
        assert "0.26 g/cm^3" in lung.source

    def test_repeating_the_published_values_changes_nothing(self, tmp_path: Path) -> None:
        """A row that spells out water's own density and I-value is water."""
        table = _ascii(tmp_path, "name density I_eV\nwater 1.0 75\n")
        assert table[0] == MATERIALS[WATER]

    def test_a_row_can_give_a_composition(self, tmp_path: Path) -> None:
        """Element columns hold mass fractions or per cent; the rest is derived."""
        fractions = _ascii(
            tmp_path,
            "name   density I_eV  H        C        O        F        Ti\n"
            "ptfe   2.2     99.1  -        0.240183 -        0.759817 -\n"
            "pmma   1.19    -     0.080538 0.599848 0.319614 0        -\n"
            "insert 4.54    -     -        -        -        -        1\n"
            "water  -       -     -        -        -        -        -\n",
        )
        ptfe, pmma, insert, water = fractions
        assert ptfe.mean_excitation_mev == pytest.approx(99.1e-6)
        assert ptfe.composition == ((6, 0.240183), (9, 0.759817))
        assert pmma.mean_excitation_mev == pytest.approx(70.9e-6, abs=0.06e-6)
        assert insert == derive_material("insert", 4.54, ((22, 1.0),))
        assert water is MATERIALS[WATER]
        percent = _ascii(tmp_path, "name,density,I_eV,C,F\nptfe,2.2,99.1,24.0183,75.9817\n")
        np.testing.assert_allclose(percent[0].composition, ptfe.composition, rtol=1.0e-12)

    def test_json_rows_take_the_same_fields(self, tmp_path: Path) -> None:
        """JSON names the fields as ``MaterialData`` does; any of them can be changed."""
        path = tmp_path / "table.json"
        rows = [
            {"name": "water", "mean_excitation_mev": 78.0e-6},
            {"name": "ptfe", "density": 2.2, "composition": {"C": 0.240183, "F": 0.759817}},
            {"name": "gel", "material": "water", "sternheimer": dict.fromkeys(SBS, 1.0)},
        ]
        path.write_text(json.dumps({"materials": rows}), encoding="utf-8")
        water, ptfe, gel = read_material_table(path)
        assert water == _ascii(tmp_path, "name I_eV\nwater 78\n")[0]
        assert ptfe == derive_material("ptfe", 2.2, ((6, 0.240183), (9, 0.759817)))
        assert tuple(gel.sternheimer) == (1.0,) * 6

    def test_derived_rows_survive_a_written_file(self, tmp_path: Path) -> None:
        """A written table holds the derived values, so a later rule cannot change them."""
        table = _ascii(tmp_path, "name density C F\nptfe 2.2 24.0183 75.9817\n")
        again = read_material_table(write_material_table(table, tmp_path / "out.json"), named={})
        assert again == table
        assert again.digest() == table.digest()
        assert again[0].source == table[0].source

    def test_a_database_can_hold_derived_materials(self, tmp_path: Path) -> None:
        """Entries may give a composition or change an earlier entry of the database."""
        path = tmp_path / "mine.json"
        rows = [
            {"name": "ptfe", "density": 2.2, "composition": {"C": 0.240183, "F": 0.759817}},
            {"name": "ptfe_published", "material": "ptfe", "mean_excitation_mev": 99.1e-6},
        ]
        path.write_text(json.dumps({"materials": rows}), encoding="utf-8")
        named = read_named_materials(path)
        table = MaterialTable.from_names(["ptfe", "ptfe_published"], named)
        assert table[0].mean_excitation_mev > table[1].mean_excitation_mev

    @pytest.mark.parametrize("separator", [" ", "|", "\t"])
    def test_an_estar_file_gives_the_radiative_stopping(
        self, tmp_path: Path, separator: str
    ) -> None:
        """A download from the ESTAR site, whatever its delimiter, beside the table file."""
        (tmp_path / "water.estar").write_text(_estar_text(separator), encoding="utf-8")
        table = _ascii(tmp_path, "name material estar\nmine water water.estar\n")
        for ours, published in (
            (table[0].radiative_anchors, MATERIALS[WATER].radiative_anchors),
            (table[0].radiative_high_anchors, MATERIALS[WATER].radiative_high_anchors),
        ):
            np.testing.assert_allclose(ours, [(e, 2.0 * s) for e, s in published], rtol=1e-3)
        assert table[0].sternheimer == MATERIALS[WATER].sternheimer

    def test_an_incomplete_estar_file_is_refused(self, tmp_path: Path) -> None:
        """Without the energies the model is anchored at, or the column, there is no answer."""
        path = tmp_path / "water.estar"
        path.write_text(_estar_text(energies=(1.0, 10.0, 20.0)), encoding="utf-8")
        with pytest.raises(ValueError, match="30 MeV"):
            read_estar_radiative(path)
        path.write_text(_estar_text().replace("Radiative", "Something"), encoding="utf-8")
        with pytest.raises(ValueError, match="Radiative"):
            read_estar_radiative(path)

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("name C F\nptfe 24 76\n", "line 2.*density"),
            ("name material density H O\ngel water 1 11.19 88.81\n", "line 2.*not both"),
            ("name density H O\ngel 1 11.19 80\n", "line 2.*sum to 91.19"),
            ("name density\nwater heavy\n", "line 2.*density.*'heavy'"),
            ("name density\nwater -1\n", "line 2.*density must be positive"),
            ("name I_eV\nwater 75e-6\n", "line 2.*I_eV.*eV"),
            ("name Xx\nwater 1\n", "column 'Xx'"),
            ("name estar\nwater none.txt\n", "line 2.*none.txt"),
            ("name I_eV\nmuscle 75\n", "line 2.*'muscle'"),
        ],
    )
    def test_bad_rows_are_refused(self, tmp_path: Path, text: str, message: str) -> None:
        """What cannot be meant raises, and names the line."""
        with pytest.raises(ValueError, match=message):
            _ascii(tmp_path, text)

    @pytest.mark.parametrize(
        ("entry", "message"),
        [
            ({"electrons_per_gram": 3.0e23}, "electrons_per_gram"),
            ({"mean_excitation_mev": 75.0}, "mean_excitation_mev.*MeV"),
            (
                {
                    "composition": {"H": 1.0},
                    "density": 1.0,
                    "sternheimer": dict.fromkeys(SBS, 1.0),
                },
                "mean_excitation_mev",
            ),
            ({"radiative_anchors": [[1.0, 0.01]]}, "radiative_anchors"),
        ],
    )
    def test_bad_json_rows_are_refused(
        self, tmp_path: Path, entry: dict[str, object], message: str
    ) -> None:
        """Half-given values that would not belong together raise."""
        path = tmp_path / "table.json"
        path.write_text(json.dumps({"materials": [{"name": "water", **entry}]}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_material_table(path)


class TestSources:
    """Who answers for a derived material."""

    def test_analytic_source_answers_for_changed_values_only(self) -> None:
        """Water with another I-value keeps its photon data; a composition has none."""
        water = MATERIALS[WATER]
        changed = dataclasses.replace(water, mean_excitation_mev=78.0e-6)
        source = AnalyticCrossSections(material_table=MaterialTable((changed,)))
        assert source.mu_over_rho_total(6.0, 0) == AnalyticCrossSections().mu_over_rho_total(6.0, 0)
        gel = derive_material("gel", 1.0, water.composition)
        with pytest.raises(ValueError, match="tabulated source"):
            AnalyticCrossSections(material_table=MaterialTable((gel,))).mu_over_rho_total(6.0, 0)
