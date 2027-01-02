"""Ion energy spectra: the node grid, and scorers applied to a stored spectrum."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_array

from pyradmc.data.ions import PROTON, AnalyticIonData, IonTables, WedenbergModel, build_ion_tables
from pyradmc.data.materials import CORTICAL_BONE, WATER
from pyradmc.physics.ion import ion_grid_node, spectrum_node
from pyradmc.scoring.ion_spectrum import EnergySpectrum, IonSpectrum
from pyradmc.scoring.ions import (
    Channel,
    LETd,
    LETt,
    LinearQuadratic,
    Quantity,
    build_score_table,
)

WEDENBERG = WedenbergModel(0.1, 0.05)
NODES = EnergySpectrum(24)


@pytest.fixture(scope="module")
def tables() -> IonTables:
    return build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER, CORTICAL_BONE])


def filed(tables: IonTables, deposits, n_voxels: int = 1, **kwargs) -> IonSpectrum:
    """Spectrum of ``(voxel, species, eps, end, energy per gram)`` deposits."""
    first, per_node = NODES.grid(tables)
    cells = np.zeros((n_voxels, NODES.columns(tables)))
    for voxel, sp, eps, end, energy in deposits:
        i, w = ion_grid_node(eps, tables.log_eps_min, tables.inv_dlog, tables.n_nodes)
        j, f = spectrum_node(i + w, first, per_node, NODES.nodes)
        column = (2 * sp + end) * NODES.nodes + j
        cells[voxel, column] += energy * (1.0 - f)
        cells[voxel, column + 1] += energy * f
    return IonSpectrum(axis=NODES, matrix=csr_array(cells), shape=(n_voxels, 1, 1), tables=tables,
                       source=PROTON, **kwargs)  # fmt: skip


def test_a_deposit_is_shared_by_the_two_nodes_around_it() -> None:
    assert spectrum_node(10.0, 10.0, 0.5, 8) == (0, 0.0)
    assert spectrum_node(13.0, 10.0, 0.5, 8) == (1, 0.5)
    assert spectrum_node(2.0, 10.0, 0.5, 8) == (0, 0.0)  # below the first node
    assert spectrum_node(99.0, 10.0, 0.5, 8) == (6, 1.0)  # above the last


def test_nodes_cover_the_tables(tables: IonTables) -> None:
    eps = NODES.energies(tables)
    assert eps.size == 24
    assert eps[0] == pytest.approx(np.exp(tables.log_eps_min))
    assert eps[-1] == pytest.approx(tables.track_eps[-1])


@pytest.mark.parametrize("n", [1, 1000])
def test_useless_node_counts_are_refused(n: int, tables: IonTables) -> None:
    with pytest.raises(ValueError, match="nodes"):
        EnergySpectrum(n).grid(tables)


def test_scorers_after_the_run_give_what_they_give_in_it(tables: IonTables) -> None:
    """Deposits of a spread of energies: each quantity against its table, read directly."""
    alpha = tables.species.index(next(s for s in tables.species if s.name == "alpha"))
    gen = np.random.default_rng(1)
    deposits = [(0, 0, e, 0, 1.0) for e in gen.uniform(5.0, 60.0, 400)]
    deposits += [(0, 0, 1.5, 1, 1.0)] * 9 + [(0, alpha, e, 1, 1.0) for e in (0.5, 2.0, 6.0)]
    scorers = (LETd(), LETt(), LinearQuadratic(WEDENBERG))
    table = build_score_table(scorers, tables, PROTON)
    per_material = len(tables.species) + 1
    got = filed(tables, deposits, material=np.array([WATER])).apply(*scorers)
    sums = sum(
        e * table.at(WATER * per_material + sp, eps, bool(end)) for _, sp, eps, end, e in deposits
    )
    total = sum(d[-1] for d in deposits)
    names = [q.name for q in table.quantities]
    assert list(got) == names
    for name, up, down in zip(names, table.numerator, table.denominator, strict=True):
        want = sums[up] / (total if down == table.DOSE else sums[down])
        assert got[name].item() == pytest.approx(want, rel=5e-3), name


def test_a_constant_and_a_line_in_log_energy_are_exact(tables: IonTables) -> None:
    class Line:
        def channels(self):
            return (Channel("one", lambda p: 1.0), Channel("log", lambda p: float(np.log(p.eps))))

        def quantities(self):
            return (Quantity("n", "one"), Quantity("l", "log"))

    got = filed(tables, [(0, 0, 7.3, 0, 2.0)]).apply(Line())
    assert got["n"].item() == pytest.approx(1.0, abs=1e-12)
    assert got["l"].item() == pytest.approx(np.log(7.3), abs=1e-9)


def test_tissue_and_material_are_read_by_voxel(tables: IonTables) -> None:
    deposits = [(v, 0, 20.0, 0, 1.0) for v in range(3)]
    other = WedenbergModel(0.3, 0.02)
    spectrum = filed(tables, deposits, 4, material=np.array([WATER, WATER, CORTICAL_BONE, WATER]),
                     tissue=np.array([0, 1, 0, 0]))  # fmt: skip
    models = LinearQuadratic((WEDENBERG, other))
    alpha = spectrum.apply(models)["alpha"].ravel()
    each = [spectrum.apply(LinearQuadratic(m), tissue=None)["alpha"][0, 0, 0]
            for m in (WEDENBERG, other)]  # fmt: skip
    np.testing.assert_allclose(alpha, [*each, each[0], 0.0], rtol=1e-12)  # no dose, no alpha
    swapped = spectrum.apply(models, tissue=np.array([1, 0, 1, 1]).reshape(4, 1, 1))["alpha"]
    np.testing.assert_allclose(swapped.ravel()[:2], alpha[:2][::-1], rtol=1e-12)

    class Path:
        def channels(self):
            return (Channel("path", lambda p: 1.0, "path"),)

        def quantities(self):
            return (Quantity("fluence", "path", None),)

    path = spectrum.apply(Path())["fluence"].ravel()
    k = int(np.abs(tables.track_eps - 20.0).argmin())
    stop = tables.track_stop[0, [WATER, CORTICAL_BONE], k]
    assert path[2] / path[0] == pytest.approx(stop[0] / stop[1], rel=2e-3)


def test_what_the_dose_grid_does_not_know_is_asked_for(tables: IonTables) -> None:
    """On a dose grid of its own a voxel has no one material, and maybe no tissue."""
    spectrum = filed(tables, [(0, 0, 20.0, 0, 1.0)], wants_tissue=True)
    with pytest.raises(ValueError, match="tissue"):
        spectrum.apply(LETd())
    tissue = np.zeros((1, 1, 1), dtype=int)
    assert spectrum.apply(LETd(), tissue=tissue)["let_d"].item() > 0.0
    with pytest.raises(ValueError, match="material"):
        spectrum.apply(LETt(), tissue=tissue)
    with pytest.raises(ValueError, match="shape"):
        spectrum.apply(LETd(), tissue=np.zeros((2, 1, 1), dtype=int))


class Lineal:
    """The recipe of docs/proton-prototype.md: one channel per bin of a dose spectrum d(y)."""

    def __init__(self, edges, share) -> None:
        self.edges, self.share = edges, share

    def channels(self):
        return [Channel(f"y{b}", lambda p, b=b: float(self.share(p)[b]))
                for b in range(len(self.edges) - 1)]  # fmt: skip

    def quantities(self):
        return [Quantity(f"d{b}", f"y{b}") for b in range(len(self.edges) - 1)]


def test_a_model_on_lineal_energy_is_the_same_before_and_after_the_mixture(
    tables: IonTables,
) -> None:
    """Alpha from a voxel's own d(y), against the mean of each ion's alpha: one linear step.

    With a log-normal d(y) around the LET, a stand-in for a tabulated one, and the saturation
    of the modified MKM, (1 - exp(-y^2 / y0^2)) y0^2 / y.
    """
    edges = np.geomspace(0.05, 2000.0, 41)
    y = np.sqrt(edges[1:] * edges[:-1])

    def share(p) -> np.ndarray:
        d = np.exp(-0.5 * (np.log(y / p.let) / 0.6) ** 2)
        return d / d.sum()

    star = (1.0 - np.exp(-((y / 150.0) ** 2))) * 150.0**2 / y

    class Star:
        def channels(self):
            return (Channel("star_sum", lambda p: float(share(p) @ star)),)

        def quantities(self):
            return (Quantity("star", "star_sum"),)

    spectrum = filed(tables, [(0, 0, 60.0, 0, 3.0), (0, 0, 2.0, 1, 2.0), (0, 2, 4.0, 1, 1.0)])
    local = np.array([m.item() for m in spectrum.apply(Lineal(edges, share)).values()])
    assert local.sum() == pytest.approx(1.0, abs=1e-12)
    assert local @ star == pytest.approx(spectrum.apply(Star())["star"].item(), rel=1e-12)


def test_the_spectrum_of_a_region(tables: IonTables) -> None:
    spectrum = filed(tables, [(0, 0, 20.0, 0, 1.0), (1, 2, 3.0, 1, 4.0)], 2)
    mean = spectrum.mean(np.ones((2, 1, 1), dtype=bool))
    assert mean.shape == (len(spectrum.particles), 2, 24)
    assert mean[0, 0].sum() == pytest.approx(0.5)
    assert mean[2, 1].sum() == pytest.approx(2.0)
    peak = spectrum.energies[mean[0, 0].argmax()]
    assert peak == pytest.approx(20.0, rel=0.25)
