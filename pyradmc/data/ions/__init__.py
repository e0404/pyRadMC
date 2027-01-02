"""Ion interaction data (proton prototype; docs/proton-prototype.md).

Research code: in scope, not certified, not public API (AGENTS.md sections 1 and 8).
"""

from pyradmc.data.ions.biology import (
    BiologicalModel,
    ElementTable,
    TabulatedModel,
    WedenbergModel,
)
from pyradmc.data.ions.geant4 import Geant4IonData
from pyradmc.data.ions.lineal import (
    LinealEnergyTable,
    read_lineal_energy,
    write_lineal_energy,
)
from pyradmc.data.ions.nuclear import ExponentialCascade, HistogramModel, InelasticModel
from pyradmc.data.ions.source import AnalyticIonData, IonDataSource
from pyradmc.data.ions.species import ALPHA, CARBON12, DEUTERON, NEUTRON, PROTON, IonSpecies
from pyradmc.data.ions.tables import COLUMNS, IonTables, build_ion_tables

__all__ = [
    "ALPHA",
    "CARBON12",
    "COLUMNS",
    "DEUTERON",
    "NEUTRON",
    "PROTON",
    "AnalyticIonData",
    "BiologicalModel",
    "ElementTable",
    "ExponentialCascade",
    "Geant4IonData",
    "HistogramModel",
    "InelasticModel",
    "IonDataSource",
    "IonSpecies",
    "IonTables",
    "LinealEnergyTable",
    "TabulatedModel",
    "WedenbergModel",
    "build_ion_tables",
    "read_lineal_energy",
    "write_lineal_energy",
]
