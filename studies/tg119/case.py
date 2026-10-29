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
open dose), which stays out of the field there. The gantry
rotates about the CT z axis through the target's centre of mass; gantry 0 enters
anteriorly (from -y), 90 from the patient's left (+x).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pyradmc import GY_PER_MEV_PER_G
from pyradmc.adapters.ct import grid_from_hu
from pyradmc.data.materials import TUNGSTEN
from pyradmc.geometry.collimation import MLC, BeamFrame, BeamLimitingStack
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import SpectralBeamSource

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


@dataclass
class Case:
    """The cropped phantom, its masks and objectives, and the isocentre (engine cm)."""

    grid: VoxelGrid
    hu: np.ndarray  # (nx, ny, nz)
    structures: dict[str, np.ndarray]  # boolean masks on the grid, overlap priorities applied
    objectives: list  # (structure name, pyRadPlan objective)
    iso: np.ndarray

    def objective(self, dose: np.ndarray) -> tuple[float, np.ndarray]:
        """Sum priority x f(dose in the structure), and its gradient w.r.t. the dose (Gy)."""
        loss, grad = 0.0, np.zeros_like(dose)
        for name, obj in self.objectives:
            mask = self.structures[name]
            values = dose[mask]
            loss += obj.priority * float(obj.compute_objective(values))
            grad[mask] += obj.priority * np.asarray(obj.compute_gradient(values))
        return loss, grad


def load_case(z_margin: float = Z_MARGIN, objectives: str = OBJECTIVES) -> Case:
    """TG119 from pyRadPlan, cropped, as a pyRadMC grid (default HU calibration)."""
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
    grid = grid_from_hu(hu, spacing)
    iso = voxel_centres(grid, structures["OuterTarget"]).mean(axis=0)
    return Case(grid=grid, hu=hu, structures=structures, iso=iso,
                objectives=_objectives(cst, objectives))  # fmt: skip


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


def make_stack(case: Case, angle_deg: float, tips: np.ndarray) -> BeamLimitingStack:
    """One angle's tungsten MLC in its beam frame; ``tips`` is ``(N_PAIRS, 2)`` mid-plane."""
    u, v, w = beam_axes(angle_deg)
    return BeamLimitingStack(
        frame=BeamFrame(
            origin=tuple(focal_point(case, angle_deg)),
            u_axis=tuple(u),
            v_axis=tuple(v),
            w_axis=tuple(w),
        ),
        devices=(
            MLC(
                z_top=MLC_Z[0],
                z_bottom=MLC_Z[1],
                leaf_edges_v=LEAF_EDGES,
                tips_neg=tuple(float(t) for t in tips[:, 0]),
                tips_pos=tuple(float(t) for t in tips[:, 1]),
                tip_radius=8.0,
                material=TUNGSTEN,
                density=19.3,
                focused_sides=True,
            ),
        ),
    )


def bev_coordinates(case: Case, points: np.ndarray, angle_deg: float) -> np.ndarray:
    """Project engine-frame points through the focal spot onto the isocentre plane (u, v)."""
    u, v, w = beam_axes(angle_deg)
    d = points - focal_point(case, angle_deg)
    scale = SAD / (d @ w)
    return np.stack([(d @ u) * scale, (d @ v) * scale], axis=1)


def project(tips: np.ndarray) -> np.ndarray:
    """Keep tips inside the field and each pair uncrossed (mid-plane coordinates)."""
    tips = np.clip(tips, -TIP_LIMIT, TIP_LIMIT)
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
