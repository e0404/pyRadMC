"""Write the TOPAS inputs the proton prototype is compared with.

A zero-width monoenergetic pencil enters a 20 x 20 cm phantom; scoring is cylindrical in
1 mm bins. Four groups:

- ``cases``: energy deposit, deposit by the primary, and LETd, for the five cases of
  ``docs/proton-prototype.md``, and one run with electromagnetic physics alone.
- ``origins``: the 150 MeV water case split by where the dose comes from. One thread per run:
  TOPAS's process filters recognise only one thread's processes, so parallel runs lose
  most of the split. Sixteen seeds instead.
- ``neutrons``: the deposit by neutrons and everything they set free, for the five cases.
- ``let``: LETd by TOPAS's default (step) scorer and by its stopping-power look-up, for all
  protons and for primaries, at several step limits, in one wide ring.

Usage: ``python make_inputs.py OUTPUT_DIR [cases] [origins] [neutrons] [let]``, then ``run.sh``.
"""

from __future__ import annotations

import sys
from pathlib import Path

Slab = tuple[str, float, float, float]
"""NIST material, density in g/cm^3, start and end depth in cm."""

BONE: Slab = ("G4_BONE_CORTICAL_ICRP", 1.85, 3.0, 6.0)
LUNG: Slab = ("G4_LUNG_ICRP", 0.26, 3.0, 9.0)

CASES: dict[str, tuple[float, float, int, Slab | None]] = {
    # energy in MeV, phantom depth in cm, histories, slab
    "p100_water": (100.0, 12.0, 100_000, None),
    "p150_water": (150.0, 20.0, 200_000, None),
    "p200_water": (200.0, 32.0, 100_000, None),
    "p150_bone": (150.0, 20.0, 100_000, BONE),
    "p150_lung": (150.0, 24.0, 100_000, LUNG),
}

FULL_PHYSICS = (
    "g4em-standard_opt4",
    "g4h-phy_QGSP_BIC_HP",
    "g4decay",
    "g4h-elastic_HP",
    "g4stopping",
    "g4ion-binarycascade",
)

# Written out because a NIST default would bring its own density and I value.
SLAB_MATERIAL = {
    "G4_LUNG_ICRP": """\
sv:Ma/Slab/Components = 6 "Hydrogen" "Carbon" "Nitrogen" "Oxygen" "Sulfur" "Chlorine"
uv:Ma/Slab/Fractions = 6 0.101278 0.10231 0.02865 0.763452 0.00225 0.00206
d:Ma/Slab/MeanExcitationEnergy = 75.3 eV
""",
    "G4_BONE_CORTICAL_ICRP": """\
sv:Ma/Slab/Components = 9 "Hydrogen" "Carbon" "Nitrogen" "Oxygen" "Magnesium" "Phosphorus" \
"Sulfur" "Calcium" "Zinc"
uv:Ma/Slab/Fractions = 9 0.047234 0.14433 0.04199 0.446096 0.0022 0.10497 0.00315 0.20993 0.0001
d:Ma/Slab/MeanExcitationEnergy = 106.4 eV
""",
}


def base(
    energy: float,
    depth: float,
    histories: int,
    slab: Slab | None = None,
    *,
    physics: tuple[str, ...] = FULL_PHYSICS,
    rings: int = 95,
    seed: int = 1228,
    threads: int = 16,
    max_step_mm: float | None = None,
) -> str:
    """Geometry, beam and physics; no scorers."""
    modules = " ".join(f'"{name}"' for name in physics)
    text = f"""\
s:Ge/World/Material = "G4_Galactic"
d:Ge/World/HLX = 1.0 m
d:Ge/World/HLY = 1.0 m
d:Ge/World/HLZ = 1.0 m
b:Ge/World/Invisible = "TRUE"
s:Ge/Phantom/Type = "TsBox"
s:Ge/Phantom/Parent = "World"
s:Ge/Phantom/Material = "G4_WATER"
d:Ge/Phantom/HLX = 10.0 cm
d:Ge/Phantom/HLY = 10.0 cm
d:Ge/Phantom/HLZ = {depth / 2} cm
s:Ge/ScoreCyl/Type = "TsCylinder"
s:Ge/ScoreCyl/Parent = "World"
b:Ge/ScoreCyl/IsParallel = "True"
d:Ge/ScoreCyl/RMax = 9.5 cm
d:Ge/ScoreCyl/HL = {depth / 2} cm
i:Ge/ScoreCyl/RBins = {rings}
i:Ge/ScoreCyl/ZBins = {round(depth * 10)}
s:Ge/BeamPosition/Parent = "World"
s:Ge/BeamPosition/Type = "Group"
d:Ge/BeamPosition/TransZ = -{depth / 2 + 0.01} cm
d:Ge/BeamPosition/RotX = 0. deg
s:So/Pencil/Type = "Beam"
s:So/Pencil/Component = "BeamPosition"
s:So/Pencil/BeamParticle = "proton"
d:So/Pencil/BeamEnergy = {energy} MeV
u:So/Pencil/BeamEnergySpread = 0.0
s:So/Pencil/BeamPositionDistribution = "None"
s:So/Pencil/BeamAngularDistribution = "None"
i:So/Pencil/NumberOfHistoriesInRun = {histories}
s:Ph/ListName = "PhysicsList"
s:Ph/PhysicsList/Type = "Geant4_Modular"
sv:Ph/PhysicsList/Modules = {len(physics)} {modules}
d:Ph/PhysicsList/CutForAllParticles = 0.05 mm
d:Ph/PhysicsList/EMRangeMin = 100.0 eV
d:Ph/PhysicsList/EMRangeMax = 500.0 MeV
i:Ts/Seed = {seed}
i:Ts/NumberOfThreads = {threads}
i:Ts/ShowHistoryCountAtInterval = 0
b:Ts/PauseBeforeQuit = "False"
"""
    if slab is not None:
        material, density, start, end = slab
        text += SLAB_MATERIAL[material]
        text += f"""\
d:Ma/Slab/Density = {density} g/cm3
s:Ge/Slab/Type = "TsBox"
s:Ge/Slab/Parent = "Phantom"
s:Ge/Slab/Material = "Slab"
d:Ge/Slab/HLX = 10.0 cm
d:Ge/Slab/HLY = 10.0 cm
d:Ge/Slab/HLZ = {(end - start) / 2} cm
d:Ge/Slab/TransZ = {(start + end) / 2 - depth / 2} cm
"""
    if max_step_mm is not None:
        text += f"d:Ge/Phantom/MaxStepSize = {max_step_mm} mm\n"
    return text


def scorer(run: str, tag: str, quantity: str, *extra: str) -> str:
    """One cylinder scorer writing ``{run}_{tag}.csv``; ``extra`` lines omit ``Sc/{tag}/``."""
    head = f"Sc/{tag}"
    lines = [
        f's:{head}/Quantity = "{quantity}"',
        f's:{head}/Component = "ScoreCyl"',
        f's:{head}/OutputFile = "{run}_{tag}"',
        f's:{head}/OutputType = "csv"',
        f'b:{head}/OutputToConsole = "False"',
        f's:{head}/IfOutputFileAlreadyExists = "Overwrite"',
    ]
    lines += [line.replace(":", f":{head}/", 1) for line in extra]
    return "\n".join(lines) + "\n"


PRIMARY = 's:OnlyIncludeParticlesOfGeneration = "Primary"'
BY_DOSE = 's:WeightBy = "Dose"'
LOOKUP = 'b:UsePreStepLookup = "True"'


def cases() -> dict[str, str]:
    """Return the five comparison cases and the electromagnetic-only run."""

    def scorers(name: str) -> str:
        return (
            scorer(name, "Edep", "EnergyDeposit", 'sv:Report = 2 "Sum" "Standard_Deviation"')
            + scorer(name, "Prim", "EnergyDeposit", PRIMARY)
            + scorer(name, "LETd", "ProtonLET", BY_DOSE)
        )

    out = {name: base(*case) + scorers(name) for name, case in CASES.items()}
    out["p150_emonly"] = base(150.0, 20.0, 100_000, physics=FULL_PHYSICS[:1]) + scorers(
        "p150_emonly"
    )
    return out


def origins() -> dict[str, str]:
    """Split the 150 MeV water dose: primary, elastic recoils, reactions, neutrons, gammas."""
    came_from = "sv:OnlyIncludeIfParticleOrAncestorFromProcess = 1"
    not_from = "sv:OnlyIncludeIfParticleOrAncestorNotFromProcess ="
    charged = 'sv:OnlyIncludeIfParticleOrAncestorNotNamed = 2 "neutron" "gamma"'
    named = "sv:OnlyIncludeIfParticleOrAncestorNamed = 1"
    not_neutron = 'sv:OnlyIncludeIfParticleOrAncestorNotNamed = 1 "neutron"'
    parts = {
        "Tot": (),
        "Prim": (f'{not_from} 2 "protonInelastic" "hadElastic"',),
        "Ela": (f'{came_from} "hadElastic"', f'{not_from} 1 "protonInelastic"', charged),
        "Ine": (f'{came_from} "protonInelastic"', charged),
        "Neu": (f'{named} "neutron"',),
        "Gam": (f'{named} "gamma"', not_neutron),
    }
    out = {}
    for k in range(16):
        name = f"origins_{k}"
        out[name] = base(150.0, 20.0, 8_000, seed=500 + k, threads=1) + "".join(
            scorer(name, tag, "EnergyDeposit", *filters) for tag, filters in parts.items()
        )
    return out


def neutrons() -> dict[str, str]:
    """Deposit with a neutron among the ancestors, for every case."""
    out = {}
    for seed, (case, (energy, depth, _, slab)) in enumerate(CASES.items(), start=700):
        name = f"neutrons_{case}"
        out[name] = base(energy, depth, 100_000, slab, seed=seed) + scorer(
            name, "Neu", "EnergyDeposit", 'sv:OnlyIncludeIfParticleOrAncestorNamed = 1 "neutron"'
        )
    return out


def let() -> dict[str, str]:
    """LETd by both of TOPAS's definitions, against step limit and material."""
    runs: dict[str, tuple[float, int, Slab | None, float | None]] = {
        # depth in cm, histories, slab, step limit in mm
        "let_water": (20.0, 40_000, None, None),
        "let_water_0.2mm": (20.0, 12_000, None, 0.2),
        "let_water_0.05mm": (20.0, 6_000, None, 0.05),
        "let_bone": (20.0, 40_000, BONE, None),
        "let_lung": (24.0, 40_000, LUNG, None),
    }
    out = {}
    for name, (depth, histories, slab, limit) in runs.items():
        out[name] = (
            base(150.0, depth, histories, slab, rings=1, seed=91, threads=6, max_step_mm=limit)
            + scorer(name, "step", "ProtonLET", BY_DOSE)
            + scorer(name, "look", "ProtonLET", BY_DOSE, LOOKUP)
            + scorer(name, "stepP", "ProtonLET", BY_DOSE, PRIMARY)
            + scorer(name, "lookP", "ProtonLET", BY_DOSE, LOOKUP, PRIMARY)
        )
    return out


GROUPS = {"cases": cases, "origins": origins, "neutrons": neutrons, "let": let}


def main() -> None:
    """Write the requested groups, all by default."""
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for group in sys.argv[2:] or GROUPS:
        for name, text in GROUPS[group]().items():
            (out / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
            print(name)


if __name__ == "__main__":
    main()
