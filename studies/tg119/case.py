"""TG-119 C-shape case: pyRadMC geometry, pyRadPlan structures and objectives, machine.

The phantom, its structures (overlap priorities applied) and its objectives come from
pyRadPlan's bundled TG119 (matRad's: target 50 Gy squared deviation x 1000, core 25 Gy
squared overdose x 300, body 30 Gy squared overdose x 100); the dose and its gradients
are pyRadMC's. Engine axes are the CT's (x, y, z) in cm with the grid's corner at the
origin; the grid is cropped to the body in x and y and to the target +- ``Z_MARGIN`` in
z (so the body objective averages over the cropped body).

``TG119_OBJECTIVES`` (environment) picks the objectives every script of the study uses:
``matrad`` (default, the bundled ones above) or a set of ``OBJECTIVE_SETS``; a non-default
set keeps its results in ``results/<set>/`` (``RESULTS``), the MLC calibration stays in
``results/`` (``calibration_path``). ``TG119_HEAD`` picks the collimator head (``HEADS``).

Machine: a 6 MV focal-spot fan (SAD 100 cm) through a tungsten MLC of ``N_PAIRS`` 5 mm
leaf pairs (at the isocentre), no jaws; the fan is the MLC's field, ``FIELD_U`` along the
leaf travel by ``FIELD_V`` along the gantry axis, sized to the target, and acts as a
fixed field collimator. Leaves travel ``OVERTRAVEL`` beyond the fan's edge, where closed
pairs are parked: a closed pair's rounded tips leak a narrow stripe (up to ~20 % of the
open dose), which stays out of the field there. ``MACHINES`` names the other collimator
layouts (tracking jaws, staggered double-layer MLC): generic geometries with this
tungsten and this fan, not models of a clinical head. The Unity-like head
(``TG119_HEAD=unity``) turns the collimator 90 deg, with 0.72 cm leaves. The gantry
rotates about the CT z axis through the target's centre of mass; gantry 0 enters
anteriorly (from -y), 90 from the patient's left (+x).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pyradmc import GY_PER_MEV_PER_G
from pyradmc.adapters.ct import grid_from_hu
from pyradmc.data.materials import TUNGSTEN
from pyradmc.geometry.collimation import MLC, BeamFrame, BeamLimitingStack, JawPair
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import SpectralBeamSource
from pyradmc.scoring.grid import ScoringGrid

SAD = 100.0  # focal spot to isocentre (cm)
MLC_Z = (50.0, 56.0)  # tungsten slab, distance from the focal spot (cm)
TO_MID = 0.5 * sum(MLC_Z) / SAD  # isocentre plane -> MLC mid-plane scaling
# The head every script of a process plans on (``TG119_HEAD``, environment): its collimator
# angle (deg) and leaf width at the isocentre (cm). "unity" is a generic Unity-like head,
# not a model of the clinical one: the collimator turned 90 deg, so the leaves travel along
# the gantry axis (a 1.5 T field's direction) and machine "y"'s tracking jaws are its
# diaphragms; its field is the patient's turned with it (``collimator_field``).
HEADS = {"standard": (0.0, 0.5), "unity": (90.0, 0.72)}
HEAD = os.environ.get("TG119_HEAD", "standard")
COLLIMATOR, LEAF_WIDTH = HEADS[HEAD]
# The beam every script of a process plans with (``TG119_BEAM``, environment), as Ali-Rogers
# parameters: "6x" the Varian 6 MV fit with its flattening filter (option A); "6x-fff" that
# fit with the filter removed, as commissioned against Halcyon depth doses in
# examples/commissioning_vsm_example.py (C2 = 3.25; TPR20,10 0.625 here, 0.620 measured on
# a Halcyon); "7x-fff" a Unity-like beam: the Elekta 6 MV fit's target terms at the 7.4 MeV
# electron energy of a Unity MC model (Friedel et al. 2019), its aluminium-equivalent
# filtration (head and cryostat, which harden the FFF beam) fitted so that TPR20,10 is
# Unity's 0.705 (Powers et al. 2022): C2 = 6.5 reads 0.7048 (beam_reference.py; removing
# a flattening filter instead would need a 11 MeV endpoint). Both FFF beams keep a flat
# fan: the off-axis fall-off is not modelled (the same in both arms).
BEAM = os.environ.get("TG119_BEAM", "6x")
UNITY_BEAM = (7.4, 6.5)  # 7x-fff's endpoint (MeV) and filtration C2 (see above)


def beam_parameters(name: str):
    """Return the Ali-Rogers parameters of a ``TG119_BEAM`` name."""
    from pyradmc.geometry.spectrum import ALI_ROGERS_BEAMS

    if name == "6x":
        return ALI_ROGERS_BEAMS["varian-6mv"]
    if name == "6x-fff":
        return ALI_ROGERS_BEAMS["varian-6mv"]._replace(c2=3.25)
    if name == "7x-fff":
        flat = ALI_ROGERS_BEAMS["elekta-6mv"]
        return flat._replace(e_e=UNITY_BEAM[0], c2=UNITY_BEAM[1])
    raise ValueError(f"unknown beam {name!r}: 6x, 6x-fff or 7x-fff")


def beam_spectrum(name: str = BEAM):
    """Return the photon spectrum of a ``TG119_BEAM`` name."""
    from pyradmc.geometry.spectrum import ali_rogers_mv

    return ali_rogers_mv(beam_parameters(name))


def xs_energy_limit(name: str = BEAM) -> float:
    """Return the cross-section tables' top energy (MeV): 7, or above a harder beam's endpoint."""
    return float(max(7.0, np.ceil(beam_spectrum(name).max_energy)))


BIXEL = 0.5  # fluence-map bixel along the leaf travel, at the isocentre (cm)
OBJECTIVES = os.environ.get("TG119_OBJECTIVES", "matrad")
DEFAULT_FIELD = (12.0, 11.0)  # leaf travel x gantry axis, at the isocentre (cm)
FIELD_MARGIN = 1.5  # cm a side around a patient's target envelope over the arc
# A patient's field: its target's envelope over the full arc plus FIELD_MARGIN a side, as
# static jaws fitted to the arc (``survey_synthrad.py --fields`` prints these entries);
# TG-119 and unlisted patients keep DEFAULT_FIELD.
SYNTHRAD_FIELDS: dict[str, tuple[float, float]] = {
    "1THA210": (10.0, 8.5),  # 55 cc
    "1THA214": (15.0, 14.0),  # 195 cc
    "1THA218": (9.5, 9.0),  # 42 cc
    "1THA220": (13.0, 11.5),  # 214 cc
    "1THA225": (12.5, 11.0),  # 200 cc
    "1THA227": (14.0, 9.0),  # 41 cc
    "1THA229": (19.5, 16.5),  # 246 cc
    "1THA232": (17.5, 19.5),  # 457 cc
    "1THA233": (8.5, 7.0),  # 24 cc
    "1THA239": (15.5, 15.0),  # 468 cc
    "1THA241": (13.0, 9.0),  # 83 cc
    "1THA242": (26.0, 22.0),  # 484 cc
    "1THB051": (10.5, 12.5),  # 66 cc
    "1THB061": (9.0, 8.5),  # 21 cc
    "1THB065": (14.0, 14.0),  # 487 cc
    "1THB116": (15.0, 14.5),  # 232 cc
    "2THA016": (25.0, 16.0),  # 547 cc
    "2THA072": (12.0, 14.0),  # 147 cc
    "2THB085": (22.0, 21.0),  # 583 cc
    "2THB123": (18.5, 15.5),  # 485 cc
    "2THC050": (14.5, 18.5),  # 487 cc
}


def field_size(half_u: float, half_v: float, margin: float = FIELD_MARGIN) -> tuple[float, float]:
    """Return the field centred on the isocentre that holds ``+-half`` plus ``margin`` a side.

    Rounded up to whole bixels along the leaf travel and whole leaf widths along the
    gantry axis (cm at the isocentre).
    """
    u = BIXEL * np.ceil(2.0 * (half_u + margin) / BIXEL - 1e-9)
    v = LEAF_WIDTH * np.ceil(2.0 * (half_v + margin) / LEAF_WIDTH - 1e-9)
    return float(u), float(v)


def collimator_field(name: str, head: str = HEAD) -> tuple[float, float]:
    """Return the field of the named case: its ``SYNTHRAD_FIELDS`` entry or the default.

    A turned head swaps the entry's axes: the leaves travel over its gantry-axis extent,
    and its rotation-plane extent is rounded up to the head's whole leaves.
    """
    u, v = SYNTHRAD_FIELDS.get(name, DEFAULT_FIELD)
    collimator, width = HEADS[head]
    if not collimator:
        return u, v
    return v, float(width * np.ceil(u / width - 1e-9))


FIELD_U, FIELD_V = collimator_field(OBJECTIVES)
N_PAIRS = round(FIELD_V / LEAF_WIDTH)
LEAF_EDGES = tuple(float(e) for e in np.linspace(-0.5, 0.5, N_PAIRS + 1) * FIELD_V * TO_MID)
OVERTRAVEL = 1.0  # cm at the isocentre beyond the fan's edge
TIP_LIMIT = (0.5 * FIELD_U + OVERTRAVEL) * TO_MID  # tip range (mid-plane cm)
Z_MARGIN = 7.5  # cm of body kept beyond the target in z
FLUENCE_UNIT = 1.0e11  # photons per cm^2 at the isocentre per unit weight
DOSE_UNIT = FLUENCE_UNIT * GY_PER_MEV_PER_G  # engine dose (MeV/g per history) x area -> Gy
PRESCRIPTION = 50.0  # Gy, the target objective's reference

JAW_MARGIN = 0.5  # tracking jaws clear the opening by this, at the isocentre (cm): one row
OPEN_GAP = 0.01  # mid-plane cm; a pair closer than this counts as closed when tracking

# (structure, pyRadPlan objective class, its dose parameter (Gy), priority), a DVH class
# with its volume (%) before the priority (OBJECTIVE_PARAMETERS); "matrad" is the bundled
# set as pyRadPlan builds it
OBJECTIVE_SETS = {
    "matrad": None,
    # tuned on a 9-beam FMO so TG-119's C-shape goals hold at D95 = 50 Gy (study notes)
    "tg119": (
        ("OuterTarget", "SquaredDeviation", 50.0, 3000.0),
        ("Core", "SquaredOverdosing", 20.0, 1000.0),
        ("BODY", "SquaredOverdosing", 30.0, 100.0),
    ),
}
# SynthRAD thorax patients in matRad's format, named for their folder: 60 Gy (the files' own
# prescription, as the challenge's table says 35 x 2 Gy). A first set, not tuned on an FMO;
# organs a patient lacks are skipped. Earlier structures of SYNTHRAD_ORGANS keep shared voxels.
SYNTHRAD_ROOT = Path(os.environ.get("SYNTHRAD_ROOT", "D:/synthrad_plandata"))
SYNTHRAD_NAME = re.compile(r"\dTH[A-E]\d{3}")
SYNTHRAD_PRESCRIPTION = 60.0
SYNTHRAD_OBJECTIVES = (
    ("Target", "SquaredUnderdosing", 60.0, 5000.0),  # as the class solution: V60 and V66
    ("Target", "SquaredOverdosing", 63.0, 2000.0),
    ("SpinalCord", "SquaredOverdosing", 30.0, 1000.0),
    ("Esophagus", "SquaredOverdosing", 30.0, 300.0),
    ("Heart", "SquaredOverdosing", 10.0, 300.0),
    ("Lungs", "SquaredOverdosing", 10.0, 300.0),
    ("Breasts", "SquaredOverdosing", 10.0, 300.0),
    ("BODY", "SquaredOverdosing", 30.0, 300.0),
)


def synthrad_objectives(target_overdose: float | None, base: tuple = SYNTHRAD_OBJECTIVES) -> tuple:
    """Return ``base``, with the target's overdose priority replaced if given."""
    if target_overdose is None:
        return base
    overdose = ("Target", "SquaredOverdosing")
    return tuple((*row[:-1], target_overdose) if tuple(row[:2]) == overdose else row
                 for row in base)  # fmt: skip


# An objective row is ``(structure, kind, *parameters, priority)``, its parameters those of
# the kind's pyRadPlan class in constructor order (Gy, and percent of the structure's
# volume): four fields for the squared kinds, five for the DVH kinds, e.g.
# ``("Lungs", "MaxDVH", 20.0, 30.0, 300.0)``: at most 30 % of the lungs above 20 Gy.
# pyRadPlan's definitions (optimization/objectives/_max_dvh.py, _min_dvh.py, matRad's):
# with q the dose quantile at 1 - v / 100 (linear interpolation of the sorted doses),
# MaxDVH penalizes (d - d_ref)^2 on the voxels in [d_ref, q], MinDVH on those in
# [q, d_ref]; summed, over the structure's voxel count, times the priority.
OBJECTIVE_PARAMETERS = {
    "SquaredDeviation": ("d_ref",),
    "SquaredOverdosing": ("d_max",),
    "SquaredUnderdosing": ("d_min",),
    "MaxDVH": ("d", "v_max"),
    "MinDVH": ("d", "v_min"),
}
VOLUME_PARAMETERS = ("v_max", "v_min")  # percent, 0 to 100
SQUARED_KINDS = tuple(k for k, v in OBJECTIVE_PARAMETERS.items() if len(v) == 1)
DVH_KINDS = tuple(k for k, v in OBJECTIVE_PARAMETERS.items() if len(v) == 2)


def check_objective_row(row) -> None:
    """Raise ``ValueError`` unless ``row`` is a known kind with that kind's field count.

    A volume must lie in 0 to 100 % (pyRadPlan's own bound, checked before any run).
    """
    known = len(row) > 1 and isinstance(row[1], str)  # a list from JSON is no kind's name
    names = OBJECTIVE_PARAMETERS.get(row[1]) if known else None
    if names is None or len(row) != len(names) + 3:
        raise ValueError(f"objective row {list(row)}: [structure, kind, dose, priority] for a "
                         f"kind of {SQUARED_KINDS}, [structure, kind, dose, volume %, priority] "
                         f"for {DVH_KINDS}")  # fmt: skip
    for name, value in zip(names, row[2:-1], strict=True):
        if name in VOLUME_PARAMETERS and not 0.0 <= float(value) <= 100.0:
            raise ValueError(f"objective row {list(row)}: volume {value} outside 0 to 100 %")


def objective_object(row):
    """Build the pyRadPlan objective of one row (``OBJECTIVE_PARAMETERS``), checked first."""
    from pyRadPlan.optimization import objectives as module

    check_objective_row(row)
    kind, values, priority = row[1], row[2:-1], row[-1]
    names = OBJECTIVE_PARAMETERS[kind]
    return getattr(module, kind)(**dict(zip(names, values, strict=True)), priority=priority)


SYNTHRAD_TARGET_OVERDOSE = os.environ.get("TG119_TARGET_OVERDOSE_PRIORITY")
# a patient's tuned objectives (``tune.py --save``): ``{"objectives": [[structure, kind,
# dose, priority], [structure, "MaxDVH", dose, volume %, priority], ...]}`` (rows as in
# OBJECTIVE_PARAMETERS) in ``objectives/<patient>.json``, replacing SYNTHRAD_OBJECTIVES
OBJECTIVE_DIR = Path(__file__).parent / "objectives"
# "0": ignore the tuned files (the reference run's class solution, whatever is tuned)
USE_TUNED_OBJECTIVES = os.environ.get("TG119_TUNED_OBJECTIVES", "1") != "0"


def objective_spec(name: str, tuned: bool = True) -> tuple | None:
    """Return the objective rows of a case (``OBJECTIVE_PARAMETERS``), as tuples.

    Rows are ``(structure, kind, dose, priority)``, a DVH kind's ``(structure, kind, dose,
    volume %, priority)``. A patient's tuned file if there is one (``tuned``) or the class
    solution, with the target overdose priority of ``TG119_TARGET_OVERDOSE_PRIORITY`` if
    set; a TG-119 set of ``OBJECTIVE_SETS`` (``None``: pyRadPlan's bundled ones).
    """
    if not SYNTHRAD_NAME.fullmatch(name):
        return OBJECTIVE_SETS[name]
    path = OBJECTIVE_DIR / f"{name}.json"
    base = SYNTHRAD_OBJECTIVES
    if tuned and USE_TUNED_OBJECTIVES and path.exists():
        base = tuple(tuple(row) for row in json.loads(path.read_text())["objectives"])
    over = None if SYNTHRAD_TARGET_OVERDOSE is None else float(SYNTHRAD_TARGET_OVERDOSE)
    return synthrad_objectives(over, base)


def objective_terms(spec: tuple, structures: dict[str, np.ndarray]) -> list:
    """``(structure, pyRadPlan objective)`` of each row whose structure is present.

    Every row is checked (``check_objective_row``), present or not.
    """
    for row in spec:
        check_objective_row(row)
    return [(row[0], objective_object(row)) for row in spec
            if row[0] in structures and structures[row[0]].any()]  # fmt: skip


def objective_record(name: str = OBJECTIVES) -> dict:
    """Return the entry a saved plan records its objectives in."""
    spec = objective_spec(name)
    return {"objective_spec": None if spec is None else [list(row) for row in spec]}


def check_objective_spec(info: dict, name: str = OBJECTIVES) -> None:
    """Raise unless a saved plan's objectives are the case's (class set if unrecorded)."""
    untuned = objective_spec(name, tuned=False)
    default = None if untuned is None else [list(row) for row in untuned]
    if info.get("objective_spec", default) != objective_record(name)["objective_spec"]:
        raise ValueError(f"plan optimized on other objectives than {name}'s current ones "
                         f"(objectives/{name}.json or TG119_TARGET_OVERDOSE_PRIORITY)")  # fmt: skip


SYNTHRAD_ORGANS = {
    "SpinalCord": ("SpinalCord",),
    "Esophagus": ("Esophagus",),
    "Heart": ("Heart",),
    "Lungs": ("Lung_L", "Lung_R", "Lungs"),
    "Breasts": ("Breast_L", "Breast_R"),
    "Plexus": ("BrachialPlex_L", "BrachialPlex_R"),
}
SYNTHRAD_COARSEN = 3  # the CT's 1 x 1 mm to the 3 mm of its slices
# HU the target's lower voxels are raised to, for planning on an overridden PTV; unset: true CT
SYNTHRAD_OVERRIDE_HU = os.environ.get("TG119_PTV_OVERRIDE_HU")
HERE = Path(__file__).parent
CALIBRATION = HERE / "results" / "mlc_calibration.json"
RESULTS = HERE / "results" if OBJECTIVES == "matrad" else HERE / "results" / OBJECTIVES


def beam_reference_path(beam: str = BEAM) -> Path:
    """Return a beam's quality and MU calibration (``beam_reference.py``)."""
    return CALIBRATION.with_name(f"beam_{beam}.json")


def calibration_path(machine_name: str, head: str = HEAD, beam: str = BEAM) -> Path:
    """Return the beamlet model's MLC calibration of a machine (``calibrate_mlc.py``).

    The single MLC's leaves are the same with or without jaws (``mlc``, ``xy``, ``y``);
    the stacked layers, the turned head's leaves and every other beam have their own.
    """
    parts = [""]
    parts += [head] if head != "standard" else ["dual"] if machine_name == "dual" else []
    parts += [beam] if beam != "6x" else []
    return CALIBRATION.with_name("mlc_calibration" + "_".join(parts) + ".json")


@dataclass(frozen=True)
class Jaw:
    """A focused tungsten jaw pair limiting ``axis``; ``z`` from the focal spot (cm)."""

    axis: str
    z_top: float
    z_bottom: float

    @property
    def to_mid(self) -> float:
        """Isocentre plane -> this jaw's mid-plane scaling."""
        return 0.5 * (self.z_top + self.z_bottom) / SAD


@dataclass(frozen=True)
class Layer:
    """One tungsten MLC layer; ``edges`` are its strip edges at the isocentre (cm)."""

    z_top: float
    z_bottom: float
    edges: tuple[float, ...]

    @property
    def to_mid(self) -> float:
        """Isocentre plane -> this layer's mid-plane scaling."""
        return 0.5 * (self.z_top + self.z_bottom) / SAD

    @property
    def n_pairs(self) -> int:
        """Leaf pairs of the layer."""
        return len(self.edges) - 1


SINGLE_LAYER = Layer(*MLC_Z, tuple(float(e) for e in np.linspace(-0.5, 0.5, N_PAIRS + 1) * FIELD_V))


@dataclass(frozen=True)
class Machine:
    """A collimator layout: jaws (upstream) over one or more MLC layers.

    Tips are one array over the layers' pairs, proximal layer first, each at its own
    mid-plane. Jaws are not optimized: :meth:`jaw_settings` derives them from the tips.
    """

    name: str
    jaws: tuple[Jaw, ...] = ()
    layers: tuple[Layer, ...] = (SINGLE_LAYER,)

    @property
    def n_pairs(self) -> int:
        """Leaf pairs over all layers."""
        return sum(layer.n_pairs for layer in self.layers)

    @property
    def to_mid(self) -> np.ndarray:
        """Isocentre plane -> mid-plane scaling, per pair."""
        return np.concatenate([np.full(lay.n_pairs, lay.to_mid) for lay in self.layers])

    @property
    def limit(self) -> np.ndarray:
        """Tip range (mid-plane cm), per pair: the field plus the overtravel."""
        return (0.5 * FIELD_U + OVERTRAVEL) * self.to_mid

    @property
    def strips(self) -> np.ndarray:
        """``(n_pairs, 2)`` strip edges at the isocentre (cm)."""
        return np.concatenate([np.stack([lay.edges[:-1], lay.edges[1:]], axis=1)
                               for lay in self.layers])  # fmt: skip

    @property
    def mlc_devices(self) -> tuple[int, ...]:
        """Stack indices of the MLC layers."""
        return tuple(range(len(self.jaws), len(self.jaws) + len(self.layers)))

    def jaw_settings(self, tips: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Tracking jaw edges ``(neg, pos)``, ``(segments, n_jaws)``, or ``None`` without jaws.

        The opening's bounding box plus ``JAW_MARGIN``, the margin keeping the next row
        out of the jaw's shadow so that it can still open. A layer's box holds its open
        pairs; the opening lies in every layer's box. A closed segment gets the margin
        around the axis.
        """
        if not self.jaws:
            return None
        n_seg = tips.shape[0]
        lo = {"u": np.full(n_seg, -np.inf), "v": np.full(n_seg, -np.inf)}
        hi = {"u": np.full(n_seg, np.inf), "v": np.full(n_seg, np.inf)}
        start = 0
        for layer in self.layers:
            part = tips[:, start : start + layer.n_pairs] / layer.to_mid
            start += layer.n_pairs
            is_open = part[..., 1] - part[..., 0] > OPEN_GAP / layer.to_mid
            edges = np.asarray(layer.edges)
            lo["u"] = np.maximum(lo["u"], np.where(is_open, part[..., 0], np.inf).min(axis=1))
            hi["u"] = np.minimum(hi["u"], np.where(is_open, part[..., 1], -np.inf).max(axis=1))
            lo["v"] = np.maximum(lo["v"], np.where(is_open, edges[:-1], np.inf).min(axis=1))
            hi["v"] = np.minimum(hi["v"], np.where(is_open, edges[1:], -np.inf).max(axis=1))
        neg, pos = np.empty((n_seg, len(self.jaws))), np.empty((n_seg, len(self.jaws)))
        for k, jaw in enumerate(self.jaws):
            shut = ~(lo[jaw.axis] <= hi[jaw.axis])
            a = np.where(shut, 0.0, lo[jaw.axis])
            b = np.where(shut, 0.0, hi[jaw.axis])
            neg[:, k] = (a - JAW_MARGIN) * jaw.to_mid
            pos[:, k] = (b + JAW_MARGIN) * jaw.to_mid
        return neg, pos

    def from_rows(self, tips: np.ndarray) -> np.ndarray:
        """Map tips on the ``N_PAIRS`` rows to this machine's leaves.

        Each leaf opens the union of the open rows it spans, so a row's opening through
        staggered layers contains what the row asked for; a leaf over closed rows only
        is shut and parked.
        """
        if self.layers == (SINGLE_LAYER,):
            return tips
        rows = np.asarray(SINGLE_LAYER.edges)
        row_open = tips[..., 1] - tips[..., 0] > OPEN_GAP
        out = np.empty((*tips.shape[:-2], self.n_pairs, 2))
        for i, (a, b) in enumerate(self.strips):
            spans = np.flatnonzero((rows[:-1] < b - 1e-9) & (rows[1:] > a + 1e-9))
            is_open = row_open[..., spans]
            neg = np.where(is_open, tips[..., spans, 0], np.inf).min(axis=-1)
            pos = np.where(is_open, tips[..., spans, 1], -np.inf).max(axis=-1)
            scale = self.to_mid[i] / TO_MID
            any_open = is_open.any(axis=-1)
            out[..., i, 0] = np.where(any_open, neg * scale, -self.limit[i])
            out[..., i, 1] = np.where(any_open, pos * scale, -self.limit[i])
        return out

    def row_leaves(self) -> np.ndarray:
        """``(layers, N_PAIRS)``: the index into the tips of the leaf over each row, per layer."""
        rows = np.asarray(SINGLE_LAYER.edges)
        centres = 0.5 * (rows[:-1] + rows[1:])
        out, start = [], 0
        for layer in self.layers:
            out.append(start + np.searchsorted(layer.edges, centres) - 1)
            start += layer.n_pairs
        return np.array(out)

    def row_openings(self, tips: np.ndarray) -> np.ndarray:
        """Return each row's opening through every layer, ``(..., rows, 2)`` isocentre cm.

        The single MLC's rows are its pairs; through stacked layers a row is open where
        its leaf in every layer is, and a row without overlap is shut at no width.
        """
        if self.layers == (SINGLE_LAYER,):
            return tips / TO_MID
        leaves = self.row_leaves()
        through = tips[..., leaves, :] / self.to_mid[leaves][..., None]  # (..., layers, rows, 2)
        neg = through[..., 0].max(axis=-2)
        return np.stack([neg, np.maximum(through[..., 1].min(axis=-2), neg)], axis=-1)


def dual_layer_edges(field_v: float) -> tuple[np.ndarray, np.ndarray]:
    """Strip edges (isocentre cm) of two 1 cm layers covering ``field_v``, half a leaf apart.

    The distal layer starts at the field's edge with the fewest whole leaves that cover
    it, the proximal one half a leaf before it with a leaf more where needed, so every
    0.5 cm row lies under one leaf of each (12 and 11 leaves on 11 cm, centred on the
    axis for an even row count).
    """
    low = -0.5 * field_v
    distal = low + np.arange(int(np.ceil(field_v - 1e-9)) + 1)
    proximal = low - 0.5 + np.arange(int(np.ceil(field_v + 0.5 - 1e-9)) + 1)
    return proximal, distal


def collimator_record() -> dict:
    """Return the entries a saved plan records its head and field in (see the check)."""
    return {"collimator_field": [FIELD_U, FIELD_V], "head": HEAD, "beam": BEAM}


def check_collimator_field(info: dict) -> None:
    """Raise unless a saved plan's head and field (defaults if unrecorded) are this process's."""
    head = info.get("head", "standard")
    if head != HEAD:
        raise ValueError(f"plan saved on the {head} head, this process has {HEAD} (TG119_HEAD)")
    beam = info.get("beam", "6x")
    if beam != BEAM:
        raise ValueError(f"plan saved with the {beam} beam, this process has {BEAM} (TG119_BEAM)")
    saved = tuple(info.get("collimator_field", DEFAULT_FIELD))
    if not np.allclose(saved, (FIELD_U, FIELD_V)):
        raise ValueError(f"plan saved on a {saved} cm field, this process has "
                         f"{(FIELD_U, FIELD_V)} (TG119_OBJECTIVES={OBJECTIVES})")  # fmt: skip


_PROXIMAL, _DISTAL = dual_layer_edges(FIELD_V)
MACHINES = {
    "mlc": Machine("mlc"),  # no jaws: the fan is a fixed field collimator
    "xy": Machine("xy", jaws=(Jaw("v", 28.0, 36.0), Jaw("u", 37.0, 45.0))),  # both tracking
    "y": Machine("y", jaws=(Jaw("v", 37.0, 45.0),)),  # one pair, across the leaf travel
    # two 1 cm layers staggered by half a leaf, 0.5 cm effective; no jaws
    "dual": Machine("dual", layers=(
        Layer(42.0, 48.0, tuple(float(e) for e in _PROXIMAL)),
        Layer(*MLC_Z, tuple(float(e) for e in _DISTAL)),
    )),
}  # fmt: skip


@dataclass
class Case:
    """The cropped phantom, its masks and objectives, and the isocentre (engine cm)."""

    grid: VoxelGrid
    hu: np.ndarray  # (nx, ny, nz)
    structures: dict[str, np.ndarray]  # boolean masks on the grid, overlap priorities applied
    objectives: list  # (structure name, pyRadPlan objective)
    iso: np.ndarray
    scoring: ScoringGrid | None = None  # dose grid if not the transport grid (coarsen_case)
    ecut: float | None = None  # the optimizer's electron cutoff if not the engine's (MeV)
    target: str = "OuterTarget"
    core: str = "Core"  # the organ the metrics report
    body: str = "BODY"
    prescription: float = PRESCRIPTION
    avoid_core: bool = True  # the start closes the leaves over the reported organ
    whole: dict[str, np.ndarray] | None = None  # organs as the limits read them (limit_organs)

    @property
    def transport(self) -> dict:
        """Keywords of this case's runs beyond the engine's defaults."""
        return {} if self.ecut is None else {"ecut": self.ecut}

    def objective(self, dose: np.ndarray) -> tuple[float, np.ndarray]:
        """Sum priority x f(dose in the structure), and its gradient w.r.t. the dose (Gy).

        ``f`` and its gradient are the pyRadPlan objects' own ``compute_objective`` and
        ``compute_gradient``, every kind alike (a DVH kind's gradient holds the quantile
        fixed: the penalized voxels are set by their ranks, constant between ties).
        """
        loss, grad = 0.0, np.zeros_like(dose)
        for name, obj in self.objectives:
            mask = self.structures[name]
            values = dose[mask]
            loss += obj.priority * float(obj.compute_objective(values))
            grad[mask] += obj.priority * np.asarray(obj.compute_gradient(values))
        return loss, grad


def pad_air(hu: np.ndarray, masks: dict[str, np.ndarray], spacing, margin: float):
    """Add ``margin`` cm of air around the phantom in x and y; the structures stay put."""
    pad = tuple((n, n) for n in (round(margin / spacing[0]), round(margin / spacing[1]), 0))
    padded = np.pad(hu, pad, constant_values=-1000.0)
    return padded, {name: np.pad(m, pad, constant_values=False) for name, m in masks.items()}


def crop_air(volume: np.ndarray, spacing, margin: float) -> np.ndarray:
    """Return a volume on the voxels it had before :func:`pad_air` added ``margin`` cm."""
    nx, ny = round(margin / spacing[0]), round(margin / spacing[1])
    return volume[nx : volume.shape[0] - nx, ny : volume.shape[1] - ny]


def load_case(z_margin: float = Z_MARGIN, objectives: str = OBJECTIVES,
              air_margin: float = 0.0) -> Case:  # fmt: skip
    """TG119 from pyRadPlan, cropped, as a pyRadMC grid (default HU calibration).

    ``air_margin`` keeps that much air around the body in x and y: an electron leaving
    the grid never returns, so a magnetic field's return dose needs the air to curve in.
    Objective sets named after a patient (``SYNTHRAD_NAME``) load that patient instead.
    """
    if SYNTHRAD_NAME.fullmatch(objectives):
        return load_synthrad(objectives, air_margin=air_margin)
    import SimpleITK as sitk  # noqa: N813
    from pyRadPlan.io import load_tg119

    ct, cst = load_tg119()
    cst = cst.apply_overlap_priorities()
    hu = sitk.GetArrayFromImage(ct.cube_hu).transpose(2, 1, 0)  # (z, y, x) -> (x, y, z)
    spacing = tuple(float(s) / 10.0 for s in ct.cube_hu.GetSpacing())  # mm -> cm
    masks = {
        v.name: sitk.GetArrayFromImage(v.mask).transpose(2, 1, 0).astype(bool) for v in cst.vois
    }
    patient = np.any(list(masks.values()), axis=0)
    lo = np.argwhere(patient).min(axis=0) - 1
    hi = np.argwhere(patient).max(axis=0) + 2
    target = np.argwhere(masks["OuterTarget"])
    nz = round(z_margin / spacing[2])
    lo[2], hi[2] = target[:, 2].min() - nz, target[:, 2].max() + nz + 1
    crop = tuple(slice(max(int(a), 0), int(b)) for a, b in zip(lo, hi, strict=True))
    hu = np.ascontiguousarray(hu[crop])
    structures = {name: np.ascontiguousarray(m[crop]) for name, m in masks.items()}
    if air_margin > 0.0:
        hu, structures = pad_air(hu, structures, spacing, air_margin)
    grid = grid_from_hu(hu, spacing)
    iso = voxel_centres(grid, structures["OuterTarget"]).mean(axis=0)
    return Case(grid=grid, hu=hu, structures=structures, iso=iso,
                objectives=_objectives(cst, objectives))  # fmt: skip


def resample_like_ct(cube: np.ndarray, crop: tuple[slice, ...], factor: int) -> np.ndarray:
    """Return a matRad ``(y, x, z)`` cube on engine axes, cropped, block-averaged in x and y."""
    cropped = cube.transpose(1, 0, 2)[crop]
    nx, ny = cropped.shape[0] // factor, cropped.shape[1] // factor
    shaped = cropped[: nx * factor, : ny * factor].reshape(nx, factor, ny, factor, -1)
    return shaped.mean(axis=(1, 3))


def synthrad_volumes(hu: np.ndarray, masks: dict[str, np.ndarray], resolution, factor: int):
    """HU and structures of matRad ``(y, x, z)`` cubes on the coarse engine grid.

    Air outside ``BODY``, which removes the couch; a voxel belongs to a structure if at least
    half of it does; earlier structures keep the voxels they share with later ones. Returns
    the HU, the structures, the spacing (cm) and the crop of :func:`resample_like_ct`.
    """
    body = masks["BODY"].transpose(1, 0, 2)
    lo = np.maximum(np.argwhere(body).min(axis=0) - 1, 0)
    hi = np.argwhere(body).max(axis=0) + 2
    crop = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    volumes = resample_like_ct(np.where(masks["BODY"], hu, -1000.0), crop, factor)
    structures, taken = {}, np.zeros(volumes.shape, dtype=bool)
    for name, mask in masks.items():
        structures[name] = (resample_like_ct(mask.astype(float), crop, factor) >= 0.5) & ~taken
        taken |= structures[name]
    spacing = (resolution[0] * factor, resolution[1] * factor, resolution[2])
    return np.ascontiguousarray(volumes), structures, spacing, crop


def synthrad_groups(rows) -> dict[str, list[str]]:
    """Return the study's structures as lists of a matRad ``cst``'s names, the target first.

    The target is every PTV carrying objectives (rings such as ``PTV_3CM`` carry none), the
    body the largest external structure (``Skin`` is a shell in some patients). A row reads
    ``(_, name, kind, voxels, _, objectives)``.
    """
    bare = {row[1].removesuffix("_stitched"): row for row in rows}
    groups = {"Target": [bare[n][1] for n in bare
                         if bare[n][2] == "TARGET" and "PTV" in n.upper()
                         and np.size(bare[n][3]) and np.size(bare[n][5])]}  # fmt: skip
    for organ, parts in SYNTHRAD_ORGANS.items():
        found = [bare[part][1] for part in parts if part in bare and np.size(bare[part][3])]
        if found:
            groups[organ] = found
    external = [row for row in rows if row[2] == "EXTERNAL"]
    groups["BODY"] = [max(external, key=lambda row: np.size(row[3]))[1]]
    return groups


def _read_synthrad(name: str):
    """Return the HU cube, the structures on it and the matRad resolution (cm) of a patient."""
    from scipy.io import loadmat

    path = SYNTHRAD_ROOT / name[:3] / name / f"{name}.mat"
    saved = loadmat(path, struct_as_record=False, squeeze_me=True)
    ct, shape = saved["ct"], saved["ct"].cubeHU.shape
    voxels = {row[1]: np.atleast_1d(row[3]).astype(np.int64) - 1 for row in saved["cst"]}
    masks = {}
    for structure, parts in synthrad_groups(saved["cst"]).items():
        mask = np.zeros(int(np.prod(shape)), dtype=bool)
        for part in parts:
            mask[voxels[part]] = True
        masks[structure] = mask.reshape(shape, order="F")
    resolution = tuple(getattr(ct.resolution, a) / 10.0 for a in "xyz")
    return np.asarray(ct.cubeHU, dtype=np.float64), masks, resolution


def raise_density(hu: np.ndarray, mask: np.ndarray, value: float) -> np.ndarray:
    """Return ``hu`` with the voxels of ``mask`` below ``value`` raised to it."""
    return np.where(mask & (hu < value), value, hu)


LIMITS_MINUS_TARGET = ("Lungs",)  # organs whose limits apply outside the target (PTV)


def limit_organs(whole: dict[str, np.ndarray], target: np.ndarray) -> dict[str, np.ndarray]:
    """Return the organs as the limits read them: ``LIMITS_MINUS_TARGET`` without the target."""
    return {organ: mask & ~target if organ in LIMITS_MINUS_TARGET else mask
            for organ, mask in whole.items()}  # fmt: skip


def load_synthrad(name: str, air_margin: float = 0.0) -> Case:
    """Load a SynthRAD patient on a 3 mm grid, the isocentre at the target's centre of mass."""
    hu, masks, resolution = _read_synthrad(name)
    whole = {organ: mask for organ, mask in masks.items() if organ not in ("Target", "BODY")}
    hu, structures, spacing, crop = synthrad_volumes(hu, masks, resolution, SYNTHRAD_COARSEN)
    if SYNTHRAD_OVERRIDE_HU is not None:
        hu = raise_density(hu, structures["Target"], float(SYNTHRAD_OVERRIDE_HU))
    whole = {organ: resample_like_ct(mask.astype(float), crop, SYNTHRAD_COARSEN) >= 0.5
             for organ, mask in whole.items()}  # fmt: skip
    if air_margin > 0.0:
        hu, structures = pad_air(hu, structures, spacing, air_margin)
        _, whole = pad_air(hu, whole, spacing, air_margin)
    whole = limit_organs(whole, structures["Target"])
    grid = grid_from_hu(hu, spacing)
    iso = voxel_centres(grid, structures["Target"]).mean(axis=0)
    objectives = objective_terms(objective_spec(name), structures)
    return Case(grid=grid, hu=hu, structures=structures, iso=iso, objectives=objectives,
                target="Target", core="Lungs", prescription=SYNTHRAD_PRESCRIPTION,
                avoid_core=False, whole=whole)  # fmt: skip


def synthrad_stored_dose(name: str) -> np.ndarray:
    """Return a patient's stored matRad photon plan (Gy over all fractions) on the engine grid."""
    from scipy.io import loadmat

    hu, masks, resolution = _read_synthrad(name)
    _, _, _, crop = synthrad_volumes(hu, masks, resolution, SYNTHRAD_COARSEN)
    path = SYNTHRAD_ROOT / name[:3] / name / f"{name}_photons_plan.mat"
    saved = loadmat(path, struct_as_record=False, squeeze_me=True)
    per_fraction = np.asarray(saved["resultGUI"].physicalDose, dtype=np.float64)
    return resample_like_ct(per_fraction, crop, SYNTHRAD_COARSEN) * saved["pln"].numOfFractions


def coarsen_ct(case: Case, factor: int) -> Case:
    """``case`` on a CT of voxels ``factor`` times larger: dose, objective and transport.

    An optimizer-stage model only (mean HU per block, majority masks; the top partial
    blocks repeat their edge). The frame stays, so tips carry over to the fine case.
    """
    grid = case.grid
    shape = tuple(-(-n // factor) for n in grid.shape)
    pad = [(0, c * factor - n) for c, n in zip(shape, grid.shape, strict=True)]
    split = [x for c in shape for x in (c, factor)]

    def block(field: np.ndarray) -> np.ndarray:
        return np.pad(field, pad, mode="edge").reshape(split).mean(axis=(1, 3, 5))

    hu = block(case.hu.astype(float))
    spacing = tuple(factor * s for s in grid.spacing)
    return replace(
        case,
        grid=grid_from_hu(hu, spacing, origin=grid.origin),
        hu=hu,
        structures={k: block(mask.astype(float)) >= 0.5 for k, mask in case.structures.items()},
    )


def coarsen_case(case: Case, factor: int) -> Case:
    """``case`` with dose and objective on voxels ``factor`` times larger; transport unchanged.

    The isocentre stays the fine case's, so tips carry over. A coarse voxel belongs to a
    structure if at least half of its fine voxels do; ``grid`` then describes the dose
    grid only (shape, spacing, origin), the engine keeping the fine one.
    """
    grid = case.grid
    shape = tuple(-(-n // factor) for n in grid.shape)
    spacing = tuple(factor * s for s in grid.spacing)

    def block(mask: np.ndarray) -> np.ndarray:
        pad = [(0, c * factor - n) for c, n in zip(shape, grid.shape, strict=True)]
        split = [x for c in shape for x in (c, factor)]
        return np.pad(mask, pad).reshape(split).mean(axis=(1, 3, 5)) >= 0.5

    return replace(
        case,
        grid=SimpleNamespace(shape=shape, spacing=spacing, origin=grid.origin),
        structures={name: block(mask) for name, mask in case.structures.items()},
        scoring=ScoringGrid.rebin(grid, shape, spacing, grid.origin),
    )


def _objectives(cst, name: str) -> list:
    """``(structure, objective)`` pairs of the named set (``OBJECTIVE_SETS``)."""
    spec = OBJECTIVE_SETS[name]
    if spec is None:
        return [(v.name, obj) for v in cst.vois for obj in v.objectives]
    return [(row[0], objective_object(row)) for row in spec]


def voxel_centres(grid: VoxelGrid, mask: np.ndarray) -> np.ndarray:
    """Engine-frame centres of the voxels in ``mask``."""
    return (np.argwhere(mask) + 0.5) * np.asarray(grid.spacing)


def beam_axes(angle_deg: float, collimator: float = COLLIMATOR) -> tuple[np.ndarray, ...]:
    """Return ``(u, v, w)`` of the beam at a gantry angle (rotation about +z).

    ``w`` points from the focal spot through the isocentre (0: +y, 90: -x), ``u`` is
    the leaf travel, ``v`` the leaf width; ``u x v = w``. Without a ``collimator`` turn
    (deg, about ``w``) ``v`` is the gantry axis; turned 90 deg, ``u`` is.
    """
    a = np.radians(angle_deg)
    w = np.array([-np.sin(a), np.cos(a), 0.0])
    u = np.array([-np.cos(a), -np.sin(a), 0.0])
    v = np.array([0.0, 0.0, 1.0])
    if not collimator:
        return u, v, w
    c = np.radians(collimator)
    return np.cos(c) * u + np.sin(c) * v, np.cos(c) * v - np.sin(c) * u, w


def focal_point(case: Case, angle_deg: float) -> np.ndarray:
    """Return the focal spot of the beam at a gantry angle."""
    return case.iso - SAD * beam_axes(angle_deg)[2]


def make_fan(case: Case, spectrum, angle_deg: float, centre_uv=(0.0, 0.0),
             size_uv=(FIELD_U, FIELD_V)) -> SpectralBeamSource:  # fmt: skip
    """Build the fan of one gantry angle over a rectangle at the isocentre (default: field)."""
    u, v, _ = beam_axes(angle_deg)
    centre = case.iso + centre_uv[0] * u + centre_uv[1] * v
    return SpectralBeamSource(
        spectrum,
        focal_point=tuple(focal_point(case, angle_deg)),
        center=tuple(centre),
        width_u=size_uv[0],
        width_v=size_uv[1],
        u_axis=tuple(u),
        v_axis=tuple(v),
    )


def make_stack(case: Case, angle_deg: float, tips: np.ndarray,
               machine: Machine = MACHINES["mlc"]) -> BeamLimitingStack:  # fmt: skip
    """One angle's collimators in its beam frame; ``tips`` is ``(n_pairs, 2)`` mid-plane.

    Jaws take the edges that track ``tips``.
    """
    u, v, w = beam_axes(angle_deg)
    devices: list[JawPair | MLC] = []
    settings = machine.jaw_settings(tips[None])
    for k, jaw in enumerate(machine.jaws):
        assert settings is not None
        devices.append(JawPair(axis=jaw.axis, z_top=jaw.z_top, z_bottom=jaw.z_bottom,
                               edge_neg=float(settings[0][0, k]), edge_pos=float(settings[1][0, k]),
                               material=TUNGSTEN, density=19.3, focused=True))  # fmt: skip
    start = 0
    for layer in machine.layers:
        part = tips[start : start + layer.n_pairs]
        start += layer.n_pairs
        devices.append(
            MLC(
                z_top=layer.z_top,
                z_bottom=layer.z_bottom,
                leaf_edges_v=tuple(float(e) for e in np.asarray(layer.edges) * layer.to_mid),
                tips_neg=tuple(float(t) for t in part[:, 0]),
                tips_pos=tuple(float(t) for t in part[:, 1]),
                tip_radius=8.0,
                material=TUNGSTEN,
                density=19.3,
                focused_sides=True,
            )
        )
    return BeamLimitingStack(
        frame=BeamFrame(
            origin=tuple(focal_point(case, angle_deg)),
            u_axis=tuple(u),
            v_axis=tuple(v),
            w_axis=tuple(w),
        ),
        devices=tuple(devices),
    )


def bev_coordinates(case: Case, points: np.ndarray, angle_deg: float,
                    collimator: float = COLLIMATOR) -> np.ndarray:  # fmt: skip
    """Project engine-frame points through the focal spot onto the isocentre plane (u, v)."""
    u, v, w = beam_axes(angle_deg, collimator)
    d = points - focal_point(case, angle_deg)
    scale = SAD / (d @ w)
    return np.stack([(d @ u) * scale, (d @ v) * scale], axis=1)


def project(tips: np.ndarray, limit: np.ndarray | float = TIP_LIMIT) -> np.ndarray:
    """Keep tips inside the field and each pair uncrossed (mid-plane coordinates).

    ``limit`` is a scalar or one value per pair.
    """
    limit = np.asarray(limit)[..., None]
    tips = np.clip(tips, -limit, limit)
    crossed = tips[..., 0] > tips[..., 1]
    middle = 0.5 * (tips[..., 0] + tips[..., 1])
    tips[..., 0] = np.where(crossed, middle, tips[..., 0])
    tips[..., 1] = np.where(crossed, middle, tips[..., 1])
    return tips


def park(tips: np.ndarray, closed: np.ndarray, side: np.ndarray | float = -1.0) -> np.ndarray:
    """Close the pairs ``closed`` (mask over ``tips[..., 0]``) beyond the fan's edge.

    ``side`` is the edge's sign, broadcast like ``closed``.
    """
    edge = np.sign(side) * TIP_LIMIT
    tips[..., 0] = np.where(closed, edge, tips[..., 0])
    tips[..., 1] = np.where(closed, edge, tips[..., 1])
    return tips


def avoiding_tips(case: Case, angles: np.ndarray, margin: float = 0.3,
                  oar_margin: float = 0.2) -> np.ndarray:  # fmt: skip
    """Beam's-eye-view target minus core (one side where the core splits a row).

    The end-to-end arc's start, as in ``examples/vmat_arc_dao.py`` (``--init avoid``):
    every angle opens the same side of the core, the opposed beams cover the other.
    """
    ptv = voxel_centres(case.grid, case.structures[case.target])
    oar = voxel_centres(case.grid, case.structures[case.core]) if case.avoid_core else ptv[:0]
    half_voxel = 0.5 * max(case.grid.spacing)
    rows = np.asarray(LEAF_EDGES) / TO_MID
    tips = np.full((len(angles), N_PAIRS, 2), np.nan)  # NaN: closed, parked below
    for a, angle in enumerate(angles):
        bev_ptv, bev_oar = bev_coordinates(case, ptv, angle), bev_coordinates(case, oar, angle)
        for i in range(N_PAIRS):
            row = (rows[i] - half_voxel, rows[i + 1] + half_voxel)
            inside = (bev_ptv[:, 1] > row[0]) & (bev_ptv[:, 1] < row[1])
            if not inside.any():
                continue
            lo = bev_ptv[inside, 0].min() - margin - half_voxel
            hi = bev_ptv[inside, 0].max() + margin + half_voxel
            blocked = (bev_oar[:, 1] > row[0]) & (bev_oar[:, 1] < row[1])
            if blocked.any():
                o_lo = bev_oar[blocked, 0].min() - oar_margin - half_voxel
                o_hi = bev_oar[blocked, 0].max() + oar_margin + half_voxel
                sides = [(s_lo, s_hi) for s_lo, s_hi in ((lo, min(hi, o_lo)), (max(lo, o_hi), hi))
                         if s_hi - s_lo > 2.0 * half_voxel]  # fmt: skip
                if not sides:
                    continue
                lo, hi = sides[0]
            tips[a, i] = (lo * TO_MID, hi * TO_MID)
    return project(park(tips, np.isnan(tips[..., 0])))
