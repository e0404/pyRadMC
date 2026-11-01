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
``results/`` (``CALIBRATION``).

Machine: a 6 MV focal-spot fan (SAD 100 cm) through a tungsten MLC of ``N_PAIRS`` 5 mm
leaf pairs (at the isocentre), no jaws; the fan is the MLC's field, ``FIELD_U`` along the
leaf travel by ``FIELD_V`` along the gantry axis, sized to the target, and acts as a
fixed field collimator. Leaves travel ``OVERTRAVEL`` beyond the fan's edge, where closed
pairs are parked: a closed pair's rounded tips leak a narrow stripe (up to ~20 % of the
open dose), which stays out of the field there. ``MACHINES`` names the other collimator
layouts (tracking jaws, staggered double-layer MLC): generic geometries with this
tungsten and this fan, not models of a clinical head. The gantry
rotates about the CT z axis through the target's centre of mass; gantry 0 enters
anteriorly (from -y), 90 from the patient's left (+x).
"""

from __future__ import annotations

import os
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
LEAF_WIDTH = 0.5  # at the isocentre (cm)
N_PAIRS = 22
FIELD_U, FIELD_V = 12.0, N_PAIRS * LEAF_WIDTH  # at the isocentre (cm)
LEAF_EDGES = tuple(float(e) for e in np.linspace(-0.5, 0.5, N_PAIRS + 1) * FIELD_V * TO_MID)
OVERTRAVEL = 1.0  # cm at the isocentre beyond the fan's edge
TIP_LIMIT = (0.5 * FIELD_U + OVERTRAVEL) * TO_MID  # tip range (mid-plane cm)
BIXEL = 0.5  # fluence-map bixel along the leaf travel, at the isocentre (cm)
Z_MARGIN = 7.5  # cm of body kept beyond the target in z
FLUENCE_UNIT = 1.0e11  # photons per cm^2 at the isocentre per unit weight
DOSE_UNIT = FLUENCE_UNIT * GY_PER_MEV_PER_G  # engine dose (MeV/g per history) x area -> Gy
PRESCRIPTION = 50.0  # Gy, the target objective's reference

JAW_MARGIN = 0.5  # tracking jaws clear the opening by this, at the isocentre (cm): one row
OPEN_GAP = 0.01  # mid-plane cm; a pair closer than this counts as closed when tracking

# (structure, pyRadPlan objective class, its dose parameter (Gy), priority); "matrad" is
# the bundled set as pyRadPlan builds it
OBJECTIVE_SETS = {
    "matrad": None,
    # tuned on a 9-beam FMO so TG-119's C-shape goals hold at D95 = 50 Gy (study notes)
    "tg119": (
        ("OuterTarget", "SquaredDeviation", 50.0, 3000.0),
        ("Core", "SquaredOverdosing", 20.0, 1000.0),
        ("BODY", "SquaredOverdosing", 30.0, 100.0),
    ),
}
OBJECTIVES = os.environ.get("TG119_OBJECTIVES", "matrad")
HERE = Path(__file__).parent
CALIBRATION = HERE / "results" / "mlc_calibration.json"
RESULTS = HERE / "results" if OBJECTIVES == "matrad" else HERE / "results" / OBJECTIVES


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


MACHINES = {
    "mlc": Machine("mlc"),  # no jaws: the fan is a fixed field collimator
    "xy": Machine("xy", jaws=(Jaw("v", 28.0, 36.0), Jaw("u", 37.0, 45.0))),  # both tracking
    "y": Machine("y", jaws=(Jaw("v", 37.0, 45.0),)),  # one pair, across the leaf travel
    # two 1 cm layers staggered by half a leaf, 0.5 cm effective; no jaws
    "dual": Machine("dual", layers=(
        Layer(42.0, 48.0, tuple(float(e) for e in np.arange(-6.0, 6.5, 1.0))),
        Layer(*MLC_Z, tuple(float(e) for e in np.arange(-5.5, 6.0, 1.0))),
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

    @property
    def transport(self) -> dict:
        """Keywords of this case's runs beyond the engine's defaults."""
        return {} if self.ecut is None else {"ecut": self.ecut}

    def objective(self, dose: np.ndarray) -> tuple[float, np.ndarray]:
        """Sum priority x f(dose in the structure), and its gradient w.r.t. the dose (Gy)."""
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


def load_case(z_margin: float = Z_MARGIN, objectives: str = OBJECTIVES,
              air_margin: float = 0.0) -> Case:  # fmt: skip
    """TG119 from pyRadPlan, cropped, as a pyRadMC grid (default HU calibration).

    ``air_margin`` keeps that much air around the body in x and y: an electron leaving
    the grid never returns, so a magnetic field's return dose needs the air to curve in.
    """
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
    from pyRadPlan.optimization import objectives as module

    spec = OBJECTIVE_SETS[name]
    if spec is None:
        return [(v.name, obj) for v in cst.vois for obj in v.objectives]
    key = {"SquaredDeviation": "d_ref", "SquaredOverdosing": "d_max",
           "SquaredUnderdosing": "d_min"}  # fmt: skip
    return [(s, getattr(module, kind)(**{key[kind]: dose, "priority": priority}))
            for s, kind, dose, priority in spec]  # fmt: skip


def voxel_centres(grid: VoxelGrid, mask: np.ndarray) -> np.ndarray:
    """Engine-frame centres of the voxels in ``mask``."""
    return (np.argwhere(mask) + 0.5) * np.asarray(grid.spacing)


def beam_axes(angle_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u, v, w)`` of the beam at a gantry angle (rotation about +z).

    ``w`` points from the focal spot through the isocentre (0: +y, 90: -x), ``u`` is
    the leaf travel, ``v`` the gantry axis; ``u x v = w``.
    """
    a = np.radians(angle_deg)
    w = np.array([-np.sin(a), np.cos(a), 0.0])
    u = np.array([-np.cos(a), -np.sin(a), 0.0])
    return u, np.array([0.0, 0.0, 1.0]), w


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


def bev_coordinates(case: Case, points: np.ndarray, angle_deg: float) -> np.ndarray:
    """Project engine-frame points through the focal spot onto the isocentre plane (u, v)."""
    u, v, w = beam_axes(angle_deg)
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
    ptv = voxel_centres(case.grid, case.structures["OuterTarget"])
    oar = voxel_centres(case.grid, case.structures["Core"])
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
