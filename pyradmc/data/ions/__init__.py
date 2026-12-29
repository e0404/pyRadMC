"""Ion interaction data (proton prototype; docs/proton-prototype.md).

Research code outside the package's certified scope (AGENTS.md section 6).
"""

from pyradmc.data.ions.nuclear import ExponentialCascade, HistogramModel, InelasticModel
from pyradmc.data.ions.source import AnalyticIonData, IonDataSource
from pyradmc.data.ions.species import ALPHA, CARBON12, DEUTERON, NEUTRON, PROTON, IonSpecies
from pyradmc.data.ions.tables import (
    COLUMNS,
    BiologicalModel,
    IonTables,
    WedenbergModel,
    build_ion_tables,
)

__all__ = [
    "ALPHA",
    "CARBON12",
    "COLUMNS",
    "DEUTERON",
    "NEUTRON",
    "PROTON",
    "AnalyticIonData",
    "BiologicalModel",
    "ExponentialCascade",
    "HistogramModel",
    "InelasticModel",
    "IonDataSource",
    "IonSpecies",
    "IonTables",
    "WedenbergModel",
    "build_ion_tables",
]
