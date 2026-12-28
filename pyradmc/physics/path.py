"""Free-path sampling.

Pure scalar functions (AGENTS.md section 2.5).
"""

from __future__ import annotations

import math

from pyradmc.rng import RNGState, uniform

__all__ = ["sample_mean_free_paths", "sample_path_length"]


def sample_path_length(mu: float, rng_state: RNGState) -> float:
    r"""Sample a free path from the exponential attenuation law.

    .. math::

        s = -\frac{\ln(1 - u)}{\mu}, \qquad u \sim U[0, 1),

    the inversion of :math:`P(S > s) = e^{-\\mu s}` (e.g. Salvat et al.,
    PENELOPE-2018, sec. 1.4.5; doi:10.1787/32da5043-en). ``log1p(-u)`` keeps full
    precision for small u, and u < 1 (the RNG interface contract) keeps the argument
    strictly positive, so the result is always finite.

    Parameters
    ----------
    mu
        Macroscopic attenuation coefficient in 1/cm; with Woodcock tracking, the
        majorant. Must be positive.
    rng_state
        Per-history RNG state; consumes one uniform.
    """
    return -math.log1p(-uniform(rng_state)) / mu


def sample_mean_free_paths(rng_state: RNGState) -> float:
    r"""Sample the number of mean free paths to the next discrete event.

    .. math::

        n = -\ln(1 - u), \qquad u \sim U[0, 1),

    the free path at unit attenuation, :func:`sample_path_length` with
    :math:`\mu = 1`. A particle whose cross-section changes along its path draws
    it once per event and spends :math:`\sum_i \mu_i L_i` of it, one term per
    stretch :math:`L_i` walked at :math:`\mu_i`; the event fires where it is used
    up. The event is then at optical depth :math:`n` along the walked path
    whatever ends the stretches early (a voxel face, say): an exponential in
    optical depth, a Poisson process with the local rate. Resampling at every
    stretch instead is exact only when where a stretch ends cannot depend on the
    sampled flight. Consumes one uniform.
    """
    return -math.log1p(-uniform(rng_state))
