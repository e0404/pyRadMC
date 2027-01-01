r"""Ion energy spectra per voxel, and scorers applied to them after the run.

Every scorer of :mod:`pyradmc.scoring.ions` is a mean over the deposits of a function of the
ion and its energy. A run that keeps the deposited energy by particle and energy can therefore
form any of them afterwards, for any parameters: alpha and beta of a model on lineal-energy
spectra, a dose-mean specific energy, or the lineal-energy spectrum itself, one channel per bin.

**Layout.** Per voxel: the particle (the tables' species and the recoil), whether the track was
passing or stopped there, and :attr:`EnergySpectrum.nodes` nodes evenly spaced in the logarithm of
the energy. A deposit is shared by the two nodes around it, in linear proportion, so its cost does
not depend on their number. Passing and stopping deposits are kept apart because a scorer takes the
value at an energy for the one and the mean over the rest of the track for the other.

**Stated approximation.** A scorer's table is replaced by its least-squares fit that is linear
between nodes. Sampling the table at the nodes instead biases every convex function upwards, LETd
by 1.4 % with 16 nodes. Measured errors: docs/proton-prototype.md. A feature of a model that is
narrower than the node distance is not resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from pyradmc.data.ions.species import IonSpecies
from pyradmc.data.ions.tables import IonTables
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.physics.ion import spectrum_node
from pyradmc.scoring.ions import RECOIL, IonScorer, ScoreTable, build_score_table, tissue_rows

__all__ = ["EnergySpectrum", "IonSpectrum", "VoxelMedia", "voxel_media"]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class EnergySpectrum:
    """Ask a forward run for the energy spectrum in every voxel.

    Parameters
    ----------
    nodes
        Energies per particle and state, over the whole range of the ion tables. Time and memory
        depend on them weakly: a deposit meets two, and only nodes that were met take memory.
    """

    nodes: int = 32

    def grid(self, tables: IonTables) -> tuple[float, float]:
        """Return the first node and the nodes per step, in units of the ion tables' energy grid."""
        if not 2 <= self.nodes <= tables.n_nodes // 4:
            raise ValueError(
                f"a spectrum takes 2 to {tables.n_nodes // 4} nodes on these tables, "
                f"got {self.nodes}"
            )
        return 0.0, (self.nodes - 1) / (tables.n_nodes - 1)

    def energies(self, tables: IonTables) -> FloatArray:
        """Return the nodes, as equivalent proton energy in MeV."""
        first, per_node = self.grid(tables)
        at = first + np.arange(self.nodes) / per_node
        return np.asarray(np.exp(tables.log_eps_min + at / tables.inv_dlog))

    def columns(self, tables: IonTables) -> int:
        """Count the entries per voxel: particles, passing or stopped, and nodes."""
        return 2 * (len(tables.species) + 1) * self.nodes

    def project(self, values: FloatArray, tables: IonTables) -> FloatArray:
        """Fit ``(row, table node, column)`` values by ``(row, node, column)``, linear between."""
        first, per_node = self.grid(tables)
        shares = np.zeros((tables.n_nodes, self.nodes))
        for k in range(tables.n_nodes):
            j, f = spectrum_node(float(k), first, per_node, self.nodes)
            shares[k, j : j + 2] = 1.0 - f, f
        return np.asarray(np.einsum("nk,rkc->rnc", np.linalg.pinv(shares), values))


@dataclass(frozen=True, eq=False)
class IonSpectrum:
    """Deposited energy per voxel, particle, state and energy node, of a forward run."""

    axis: EnergySpectrum
    matrix: csr_array
    """Voxels x entries, MeV/g per source ion. Entry ``(2 * particle + stopped) * nodes + node``;
    a voxel's entries sum to its dose."""
    shape: tuple[int, ...]
    """Shape of the dose grid."""
    tables: IonTables
    source: IonSpecies
    """Species of the source, which scorers refer to as ``"source"``."""
    material: npt.NDArray[np.int64] | None = None
    """Material per voxel, flat; ``None`` where the dose grid does not tell."""
    tissue: npt.NDArray[np.int64] | None = None
    """Tissue per voxel, flat; ``None`` without a tissue map."""
    wants_tissue: bool = False
    """The run had a tissue map, but on another grid than the dose."""

    @property
    def particles(self) -> tuple[str, ...]:
        """Names along the particle axis; the last stands for what is not transported."""
        return (*(ion.name for ion in self.tables.species), RECOIL)

    @property
    def energies(self) -> FloatArray:
        """The nodes, as equivalent proton energy in MeV."""
        return self.axis.energies(self.tables)

    def mean(self, region: npt.ArrayLike) -> FloatArray:
        """Mean over the voxels of a boolean mask: ``(particle, passing or stopped, node)``."""
        inside = np.asarray(region, dtype=bool)
        if inside.shape != self.shape:
            raise ValueError(f"the region must have the dose grid's shape {self.shape}")
        rows = self.matrix[np.flatnonzero(inside)]
        mean = np.asarray(rows.sum(axis=0)) / max(1, rows.shape[0])
        return np.asarray(mean.reshape(len(self.particles), 2, self.axis.nodes))

    def apply(
        self, *scorers: IonScorer, tissue: npt.ArrayLike | None = None
    ) -> dict[str, FloatArray]:
        """Return the scorers' quantities by name, as a run with them would, without errors.

        ``tissue`` holds a tissue index per voxel of the dose grid; by default the run's own.
        """
        index, n_tissues = self._tissue(tissue)
        table = build_score_table(scorers, self.tables, self.source, n_tissues)
        if self.material is None and any(c.weight == "path" for c in table.channels):
            raise ValueError(
                "a path-weighted channel needs the material of each voxel, which a dose grid "
                "other than the transport grid does not tell"
            )
        sums = self._sums(table, index)
        maps = {}
        for q, up, down in zip(table.quantities, table.numerator, table.denominator, strict=True):
            value = sums[up]
            if down != ScoreTable.NOTHING:
                below = sums[down]  # ScoreTable.DOSE is -1, and the dose is the last row
                value = np.divide(value, below, out=np.zeros_like(value), where=below > 0.0)
            maps[q.name] = value.reshape(self.shape)
        return maps

    def _tissue(self, given: npt.ArrayLike | None) -> tuple[npt.NDArray[np.int64], int]:
        """Tissue per voxel, flat, and the number of tissues."""
        if given is not None:
            index, n = tissue_rows(given, self.shape)
            return np.asarray(index, dtype=np.int64).reshape(-1), n
        if self.wants_tissue:
            raise ValueError("the run's tissue map is not on the dose grid: pass tissue=")
        if self.tissue is None:
            return np.zeros(self.matrix.shape[0], dtype=np.int64), 1
        return self.tissue, int(self.tissue.max()) + 1

    def _sums(self, table: ScoreTable, tissue: npt.NDArray[np.int64]) -> FloatArray:
        """Sum of each channel in each voxel, and the dose below them."""
        tab, n_channels = self.tables, len(table.channels)
        sums = np.zeros((n_channels + 1, self.matrix.shape[0]))
        sums[-1] = self.matrix.sum(axis=1)
        fitted = self.axis.project(table.values, tab)
        # (row, node, channel, state) to (medium, entry, channel).
        fitted = fitted.reshape(-1, len(self.particles), self.axis.nodes, n_channels, 2)
        fitted = fitted.transpose(0, 1, 4, 2, 3).reshape(
            fitted.shape[0], self.axis.columns(tab), n_channels
        )
        material = tab.materials[0] if self.material is None else self.material
        media = tissue * tab.n_materials + material
        for medium in np.unique(media[sums[-1] > 0.0]):
            rows = np.flatnonzero(media == medium)
            sums[:-1, rows] = (self.matrix[rows] @ fitted[medium]).T
        return sums


class VoxelMedia(NamedTuple):
    """What an :class:`IonSpectrum` may know of its voxels; its fields of the same names."""

    material: npt.NDArray[np.int64] | None
    tissue: npt.NDArray[np.int64] | None
    wants_tissue: bool


def voxel_media(
    grid: VoxelGrid, same_grid: bool, tissue: npt.NDArray[np.int32] | None
) -> VoxelMedia:
    """Look up material and tissue per voxel of the dose grid, where it tells.

    All of it where the dose grid is the transport grid. On another one a voxel can hold
    several materials, so only a phantom of a single one tells.
    """
    if same_grid:
        flat = None if tissue is None else tissue.reshape(-1).astype(np.int64)
        return VoxelMedia(grid.material.reshape(-1).astype(np.int64), flat, False)
    only = np.unique(grid.material).astype(np.int64)
    return VoxelMedia(only if only.size == 1 else None, None, tissue is not None)
