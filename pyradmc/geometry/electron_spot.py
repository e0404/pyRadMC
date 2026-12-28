r"""Electron pencil-beam spot sources: Gaussian position, and BiGaussian emittance.

A scanned electron beam (VHEE included) is a set of spots, each one beamlet of the
Dij (AGENTS.md section 1). Each spot starts its electrons on an emission plane,
for example the nozzle exit, centred at the spot's centre and travelling along
the beam axis ``w``, with the transverse phase space drawn independently per axis
``a`` in ``(u, v)``:

- **BiGaussian emittance** (:class:`EmittanceElectronSpotBeamletSource`): offset
  :math:`a` and slope :math:`a' = da/dw` bivariate normal with widths
  :math:`\sigma_a`, :math:`\sigma_{a'}` and correlation :math:`\rho_a`,

  .. math::

      a = \sigma_a z_1, \qquad
      a' = \sigma_{a'} \left(\rho_a z_1 + \sqrt{1 - \rho_a^2}\, z_2\right),

  the Gaussian beam of accelerator optics, with rms emittance
  :math:`\sigma_a \sigma_{a'} \sqrt{1 - \rho_a^2}` and the drift law
  :math:`\sigma_a^2(d) = \sigma_a^2 + 2 \rho_a \sigma_a \sigma_{a'} d +
  \sigma_{a'}^2 d^2` in vacuum (e.g. Wiedemann, *Particle Accelerator Physics*,
  4th ed. (2015), ch. 8, doi:10.1007/978-3-319-18317-6). The direction is
  :math:`(w + u' u + v' v) / |w + u' u + v' v|`, so a slope is exact at any
  angle, not a small-angle approximation of one.
- **Gaussian position, parallel** (:class:`GaussianElectronSpotBeamletSource`):
  the same with zero divergence. It is that model exactly, so it consumes the
  same draws and emits bit-identical positions.

Stated approximations, named here where they are implemented: every electron of
a spot has the spot's energy (no energy spread), every spot shares one beam axis
(parallel scanning, no virtual source point), and the two planes are
uncorrelated. Each is a property of the beam model; a source that needs more
subclasses :class:`~pyradmc.geometry.source.BeamletSource` (AGENTS.md section 3).

Draw contract (the spot-source precedent of :mod:`pyradmc.geometry.source`):
``emit`` consumes **exactly four uniforms**, two Box-Muller pairs, whatever the
parameters, and the vectorized batch advances one ``PCG64(seed)`` stream by
``4 * history_offset``: chunk-invariant and beamlet-blind, so correlated Dij
sampling replays the same phase-space point in every spot. The vectorized stream
differs from the per-history one, so the two routes agree statistically, never
bit-wise.

The world outside the transport grid is vacuum (AGENTS.md section 8): electrons
fly straight from the emission plane to the grid, which is exactly the drift law
above.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from pyradmc.geometry.source import BeamletSource, Primary, Source
from pyradmc.rng import RNGState, uniform

__all__ = [
    "EmittanceElectronSpotBeamletSource",
    "EmittanceElectronSpotSource",
    "GaussianElectronSpotBeamletSource",
    "GaussianElectronSpotSource",
]

_DRAWS_PER_HISTORY = 4
_BOX_MULLER_FLOOR = 1.0e-300  # keeps log() finite when a uniform is exactly zero
_ORTHONORMAL_TOLERANCE = 1.0e-9
_ELECTRON = frozenset({"electron"})
_IAEA_ELECTRON = 2

Vector = tuple[float, float, float]
_FILLED = ("x", "y", "z", "ux", "uy", "uz")
_PARALLEL_BLOCK = 32_768
"""Histories per block of a threaded batch; a batch under two blocks runs inline."""
_PARALLEL_WORKERS = min(8, os.cpu_count() or 1)
"""Threads filling a large batch: 2.5 to 3.7x faster than one at 8 (i9-13900K,
100k to 350k histories, 2026-12-04)."""
_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _pool() -> ThreadPoolExecutor:
    """Return the module's sampling pool, made on first use."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(_PARALLEL_WORKERS, thread_name_prefix="pyradmc-spot")
        return _POOL


def _unit(vector: Sequence[float], name: str) -> Vector:
    x, y, z = (float(c) for c in vector)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0.0:
        raise ValueError(f"{name} must be non-zero")
    return (x / norm, y / norm, z / norm)


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@dataclass(frozen=True)
class _SpotModel:
    """The shared phase-space model and both sampling routes; see the module docstring."""

    energies: tuple[float, ...]
    centers: tuple[Vector, ...]
    sigma_u: float
    sigma_v: float
    divergence_u: float
    divergence_v: float
    correlation_u: float
    correlation_v: float
    direction: Vector
    u_axis: Vector
    v_axis: Vector

    @classmethod
    def build(
        cls,
        energies: float | Sequence[float],
        centers: Sequence[Sequence[float]],
        sigma_u: float,
        sigma_v: float,
        divergence_u: float,
        divergence_v: float,
        correlation_u: float,
        correlation_v: float,
        direction: Sequence[float],
        u_axis: Sequence[float],
        v_axis: Sequence[float],
    ) -> _SpotModel:
        """Validate the parameters and normalize the frame."""
        spots = tuple((float(c[0]), float(c[1]), float(c[2])) for c in centers)
        if not spots:
            raise ValueError("need at least one spot centre")
        if isinstance(energies, (int, float)):
            per_spot = (float(energies),) * len(spots)
        else:
            per_spot = tuple(float(e) for e in energies)
            if len(per_spot) != len(spots):
                raise ValueError(
                    f"got {len(per_spot)} energies for {len(spots)} spots: give one per "
                    "spot or a single energy for all"
                )
        if any(not e > 0.0 for e in per_spot):
            raise ValueError(f"spot energies must be positive, got {per_spot}")
        for name, value in (
            ("sigma_u", sigma_u),
            ("sigma_v", sigma_v),
            ("divergence_u", divergence_u),
            ("divergence_v", divergence_v),
        ):
            if not value >= 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        for name, value in (("correlation_u", correlation_u), ("correlation_v", correlation_v)):
            if not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [-1, 1], got {value}")
        w, u, v = (_unit(direction, "direction"), _unit(u_axis, "u_axis"), _unit(v_axis, "v_axis"))
        if max(abs(_dot(w, u)), abs(_dot(w, v)), abs(_dot(u, v))) > _ORTHONORMAL_TOLERANCE:
            raise ValueError("direction, u_axis and v_axis must be orthonormal")
        return cls(
            per_spot,
            spots,
            float(sigma_u),
            float(sigma_v),
            float(divergence_u),
            float(divergence_v),
            float(correlation_u),
            float(correlation_v),
            w,
            u,
            v,
        )

    @property
    def max_energy(self) -> float:
        return max(self.energies)

    def check(self, spot: int) -> None:
        if not 0 <= spot < len(self.centers):
            raise IndexError(f"spot {spot} outside the {len(self.centers)} spots")

    def _phase(self, z1u: float, z1v: float, z2u: float, z2v: float) -> tuple[float, ...]:
        """Offsets and slopes from four standard normals (scalar route)."""
        off_u = self.sigma_u * z1u
        off_v = self.sigma_v * z1v
        slope_u = self.divergence_u * (
            self.correlation_u * z1u + math.sqrt(1.0 - self.correlation_u**2) * z2u
        )
        slope_v = self.divergence_v * (
            self.correlation_v * z1v + math.sqrt(1.0 - self.correlation_v**2) * z2v
        )
        return off_u, off_v, slope_u, slope_v

    def emit(self, spot: int, rng_state: RNGState) -> Primary:
        """Emit one electron of ``spot``; consumes exactly four uniforms."""
        self.check(spot)
        r1 = math.sqrt(-2.0 * math.log(max(uniform(rng_state), _BOX_MULLER_FLOOR)))
        a1 = 2.0 * math.pi * uniform(rng_state)
        r2 = math.sqrt(-2.0 * math.log(max(uniform(rng_state), _BOX_MULLER_FLOOR)))
        a2 = 2.0 * math.pi * uniform(rng_state)
        off_u, off_v, slope_u, slope_v = self._phase(
            r1 * math.cos(a1), r1 * math.sin(a1), r2 * math.cos(a2), r2 * math.sin(a2)
        )
        c, w, u, v = self.centers[spot], self.direction, self.u_axis, self.v_axis
        px = c[0] + off_u * u[0] + off_v * v[0]
        py = c[1] + off_u * u[1] + off_v * v[1]
        pz = c[2] + off_u * u[2] + off_v * v[2]
        dx = w[0] + slope_u * u[0] + slope_v * v[0]
        dy = w[1] + slope_u * u[1] + slope_v * v[1]
        dz = w[2] + slope_u * u[2] + slope_v * v[2]
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        return Primary(
            self.energies[spot], px, py, pz, dx / norm, dy / norm, dz / norm, kind="electron"
        )

    def sample_batch(
        self, spot: int, seed: int, history_offset: int, n: int
    ) -> dict[str, npt.NDArray[Any]]:
        """Vectorized pre-sampling route; one PCG64 stream, four draws per history.

        A large batch is filled in blocks of :data:`_PARALLEL_BLOCK` histories on a
        small thread pool (NumPy releases the GIL in the generator and the ufuncs).
        Each block advances its own generator to its first history, so the blocks
        draw exactly the slices of the one stream the whole batch would, and the
        result is bit-identical to a single call (pinned in
        ``tests/unit/test_electron_spot_sources.py``). Measured 2026-12-04: the host
        sampling bounded the Warp engine's VHEE spot runs below about 100 MeV.
        """
        self.check(spot)
        out = {
            "particle_type": np.full(n, _IAEA_ELECTRON, dtype=np.int32),
            "energy": np.full(n, self.energies[spot], dtype=np.float32),
            **{name: np.empty(n, dtype=np.float32) for name in _FILLED},
            "weight": np.ones(n, dtype=np.float32),
        }
        starts = range(0, n, _PARALLEL_BLOCK)
        if n < 2 * _PARALLEL_BLOCK or _PARALLEL_WORKERS < 2:
            self._fill(spot, seed, history_offset, 0, n, out)
        else:
            blocks = [(s, min(_PARALLEL_BLOCK, n - s)) for s in starts]
            for _ in _pool().map(
                lambda b: self._fill(spot, seed, history_offset, b[0], b[1], out), blocks
            ):
                pass
        return out

    def _fill(
        self,
        spot: int,
        seed: int,
        history_offset: int,
        start: int,
        n: int,
        out: dict[str, npt.NDArray[Any]],
    ) -> None:
        """Write histories ``start .. start + n`` of a batch into ``out``.

        Written per Cartesian component on contiguous columns, about twice as fast
        as the ``(n, 3)`` broadcast it replaced, with the same float64 operations
        in the same order, so its bits are unchanged (pinned against that formula):
        each component is ``(c + off_u u) + off_v v``, and the norm is
        ``sqrt((d_x^2 + d_y^2) + d_z^2)``, the order ``np.linalg.norm`` sums a row
        of three in.
        """
        bitgen = np.random.PCG64(seed)
        bitgen.advance(_DRAWS_PER_HISTORY * (history_offset + start))
        # One contiguous row per draw, so every ufunc below runs on unit stride.
        draws = np.random.Generator(bitgen).random((n, _DRAWS_PER_HISTORY)).T.copy()
        r1 = np.sqrt(-2.0 * np.log(np.maximum(draws[0], _BOX_MULLER_FLOOR)))
        a1 = 2.0 * np.pi * draws[1]
        r2 = np.sqrt(-2.0 * np.log(np.maximum(draws[2], _BOX_MULLER_FLOOR)))
        a2 = 2.0 * np.pi * draws[3]
        z1u, z1v = r1 * np.cos(a1), r1 * np.sin(a1)
        z2u, z2v = r2 * np.cos(a2), r2 * np.sin(a2)
        off_u = self.sigma_u * z1u
        off_v = self.sigma_v * z1v
        slope_u = self.divergence_u * (
            self.correlation_u * z1u + math.sqrt(1.0 - self.correlation_u**2) * z2u
        )
        slope_v = self.divergence_v * (
            self.correlation_v * z1v + math.sqrt(1.0 - self.correlation_v**2) * z2v
        )
        c, w, u, v = self.centers[spot], self.direction, self.u_axis, self.v_axis
        rows = slice(start, start + n)
        for k, name in enumerate(("x", "y", "z")):
            out[name][rows] = c[k] + off_u * u[k] + off_v * v[k]
        dx, dy, dz = (w[k] + slope_u * u[k] + slope_v * v[k] for k in range(3))
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        out["ux"][rows] = dx / norm
        out["uy"][rows] = dy / norm
        out["uz"][rows] = dz / norm


class _SpotBeamletSource(BeamletSource):
    """One beamlet per spot over a :class:`_SpotModel`."""

    _model: _SpotModel

    @property
    def max_energy(self) -> float:
        """The highest spot energy, in MeV."""
        return self._model.max_energy

    @property
    def n_beamlets(self) -> int:
        """One beamlet per spot."""
        return len(self._model.centers)

    @property
    def particle_kinds(self) -> frozenset[str]:
        """Electrons only."""
        return _ELECTRON

    def emit(self, beamlet: int, rng_state: RNGState) -> Primary:
        """Emit one electron of spot ``beamlet``; consumes exactly four uniforms."""
        return self._model.emit(beamlet, rng_state)

    def sample_beamlet_batch(
        self, seed: int, history_offset: int, n: int, beamlet: int
    ) -> dict[str, npt.NDArray[Any]]:
        """Vectorized per-spot batch; chunk-invariant and beamlet-blind."""
        return self._model.sample_batch(beamlet, seed, history_offset, n)


class _SpotSource(Source):
    """A single spot as an open-field :class:`~pyradmc.geometry.source.Source`."""

    _model: _SpotModel

    @property
    def max_energy(self) -> float:
        """The spot energy, in MeV."""
        return self._model.max_energy

    @property
    def particle_kinds(self) -> frozenset[str]:
        """Electrons only."""
        return _ELECTRON

    def emit(self, rng_state: RNGState) -> Primary:
        """Emit one electron; consumes exactly four uniforms."""
        return self._model.emit(0, rng_state)

    def sample_batch(self, seed: int, history_offset: int, n: int) -> dict[str, npt.NDArray[Any]]:
        """Vectorized batch, the same stream as spot 0 of the beamlet source."""
        return self._model.sample_batch(0, seed, history_offset, n)


_AXES: dict[str, Vector] = {
    "direction": (0.0, 0.0, 1.0),
    "u_axis": (1.0, 0.0, 0.0),
    "v_axis": (0.0, 1.0, 0.0),
}


class EmittanceElectronSpotBeamletSource(_SpotBeamletSource):
    """Scanned electron spots with a BiGaussian emittance per transverse axis.

    Parameters
    ----------
    energies
        Kinetic energy in MeV: one per spot, or one for all.
    centers
        Spot centres on the emission plane, engine frame, cm; one beamlet each.
    sigma_u, sigma_v
        Rms spot width per axis at the emission plane, cm.
    divergence_u, divergence_v
        Rms slope ``da/dw`` per axis, rad.
    correlation_u, correlation_v
        Width-slope correlation per axis, in ``[-1, 1]``: positive for a
        diverging beam, negative for one converging towards a waist.
    direction, u_axis, v_axis
        Orthonormal beam frame: the beam axis and the two transverse axes.
    """

    def __init__(
        self,
        energies: float | Sequence[float],
        centers: Sequence[Sequence[float]],
        sigma_u: float,
        sigma_v: float,
        divergence_u: float,
        divergence_v: float,
        correlation_u: float = 0.0,
        correlation_v: float = 0.0,
        direction: Sequence[float] = _AXES["direction"],
        u_axis: Sequence[float] = _AXES["u_axis"],
        v_axis: Sequence[float] = _AXES["v_axis"],
    ) -> None:
        self._model = _SpotModel.build(
            energies, centers, sigma_u, sigma_v, divergence_u, divergence_v,
            correlation_u, correlation_v, direction, u_axis, v_axis,
        )  # fmt: skip


class GaussianElectronSpotBeamletSource(_SpotBeamletSource):
    """Scanned electron spots: Gaussian position, every electron along the beam axis.

    The zero-divergence case of :class:`EmittanceElectronSpotBeamletSource`, and
    bit-identical to it there. Parameters as for that class, without divergence
    and correlation.
    """

    def __init__(
        self,
        energies: float | Sequence[float],
        centers: Sequence[Sequence[float]],
        sigma_u: float,
        sigma_v: float,
        direction: Sequence[float] = _AXES["direction"],
        u_axis: Sequence[float] = _AXES["u_axis"],
        v_axis: Sequence[float] = _AXES["v_axis"],
    ) -> None:
        self._model = _SpotModel.build(
            energies, centers, sigma_u, sigma_v, 0.0, 0.0, 0.0, 0.0, direction, u_axis, v_axis
        )


class EmittanceElectronSpotSource(_SpotSource):
    """One BiGaussian-emittance electron spot, for :meth:`run`.

    Emits exactly what spot 0 of an :class:`EmittanceElectronSpotBeamletSource`
    with the same parameters emits. ``energy`` and ``center`` are the spot's.
    """

    def __init__(
        self,
        energy: float,
        center: Sequence[float],
        sigma_u: float,
        sigma_v: float,
        divergence_u: float,
        divergence_v: float,
        correlation_u: float = 0.0,
        correlation_v: float = 0.0,
        direction: Sequence[float] = _AXES["direction"],
        u_axis: Sequence[float] = _AXES["u_axis"],
        v_axis: Sequence[float] = _AXES["v_axis"],
    ) -> None:
        self._model = _SpotModel.build(
            energy, (center,), sigma_u, sigma_v, divergence_u, divergence_v,
            correlation_u, correlation_v, direction, u_axis, v_axis,
        )  # fmt: skip


class GaussianElectronSpotSource(_SpotSource):
    """One Gaussian-position, parallel electron spot, for :meth:`run`."""

    def __init__(
        self,
        energy: float,
        center: Sequence[float],
        sigma_u: float,
        sigma_v: float,
        direction: Sequence[float] = _AXES["direction"],
        u_axis: Sequence[float] = _AXES["u_axis"],
        v_axis: Sequence[float] = _AXES["v_axis"],
    ) -> None:
        self._model = _SpotModel.build(
            energy, (center,), sigma_u, sigma_v, 0.0, 0.0, 0.0, 0.0, direction, u_axis, v_axis
        )
