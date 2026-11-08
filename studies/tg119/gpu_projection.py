"""The leaf-tip projection on a Warp device: one kernel launch, one readback per call.

:class:`DeviceLeafProjection` is :class:`plan.LeafProjection` (same constructor, call,
warm start and mathematics) with the whole ADMM loop inside one kernel: a thread block
per leaf pair, the KKT solves by block cyclic reduction. See the class docstring for the
design, its measured alternatives and the documented differences from the CPU path.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from case import TIP_LIMIT, project
from plan import LeafProjection

f64 = wp.float64

SIGMA = wp.constant(f64(1.0e-6))  # OSQP's sigma, as in LeafProjection
ALPHA = wp.constant(f64(1.6))  # over-relaxation, as in LeafProjection
RHO_CHANGE = wp.constant(f64(LeafProjection.RHO_CHANGE))
NO_BOUND = wp.constant(f64(1.0e300))  # the uncrossed rows' missing lower bound
MAX_ITERATIONS = 3000
CHECK_EVERY = wp.constant(10)  # residuals are formed (and convergence tested) every this many
ADAPT_EVERY = wp.constant(50)  # rho is re-balanced every this many


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
"""
)
def _barrier(): ...


@wp.func
def _factor(
    p: int,
    n_cp: int,
    rho: f64,
    s: wp.array2d(dtype=f64),
    dinv: wp.array2d(dtype=f64),
    sub1: wp.array2d(dtype=f64),
    sub2: wp.array2d(dtype=f64),
):
    """Banded Cholesky ``K = L L^T`` of pair ``p``, interleaved order neg_0, pos_0, neg_1, ...

    ``K = (1 + sigma) I + rho S^-1 C^T C S^-1``; ``C^T C`` has a diagonal of 2 plus the
    travel rows meeting the variable, -1 between the two tips of a control point and -1
    between one tip at consecutive control points. Stores ``1 / L_ii``, ``L_i,i-1``,
    ``L_i,i-2``.
    """
    one = f64(1.0)
    zero = f64(0.0)
    d1 = one  # 1 / L of the previous two rows, and L_{i-1,i-2}
    d2 = one
    l1_prev = zero
    for i in range(2 * n_cp):
        si = s[p, i]
        a = i // 2
        g = f64(2.0)
        if a > 0:
            g = g + one
        if a < n_cp - 1:
            g = g + one
        kii = one + SIGMA + rho * g / (si * si)
        l2 = zero
        if i >= 2:
            l2 = -rho / (si * s[p, i - 2]) * d2
        l1 = zero
        if i >= 1:
            k1 = zero
            if i % 2 == 1:
                k1 = -rho / (si * s[p, i - 1])
            l1 = (k1 - l2 * l1_prev) * d1
        di = one / wp.sqrt(kii - l1 * l1 - l2 * l2)
        dinv[p, i] = di
        sub1[p, i] = l1
        sub2[p, i] = l2
        d2 = d1
        d1 = di
        l1_prev = l1


@wp.func
def _solve(
    p: int,
    n_cp: int,
    rhs: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
    dinv: wp.array2d(dtype=f64),
    sub1: wp.array2d(dtype=f64),
    sub2: wp.array2d(dtype=f64),
):
    """``u = K^-1 rhs`` by the banded factor: forward, then backward substitution."""
    n = 2 * n_cp
    w1 = f64(0.0)  # the last two values of the sweep, kept in registers
    w2 = f64(0.0)
    for i in range(n):
        w = (rhs[p, i] - sub1[p, i] * w1 - sub2[p, i] * w2) * dinv[p, i]
        u[p, i] = w
        w2 = w1
        w1 = w
    w1 = f64(0.0)
    w2 = f64(0.0)
    l1 = f64(0.0)  # L_{i+1,i} and L_{i+2,i}
    l2 = f64(0.0)
    l2_next = f64(0.0)  # L_{i+1,i-1}: the next step's l2
    for k in range(n):
        i = n - 1 - k
        w = (u[p, i] - l1 * w1 - l2 * w2) * dinv[p, i]
        u[p, i] = w
        w2 = w1
        w1 = w
        l2 = l2_next
        l1 = sub1[p, i]
        l2_next = sub2[p, i]


@wp.func
def _blocks_at(
    p: int,
    a: int,
    n_cp: int,
    rho: f64,
    s: wp.array2d(dtype=f64),
    dblk: wp.array2d(dtype=wp.mat22d),
    bm: wp.array2d(dtype=wp.mat22d),
    bp: wp.array2d(dtype=wp.mat22d),
):
    """``K`` as 2x2 blocks: diagonal ``D_a`` (neg, pos of ``a``), couplings to ``a -+ 1``."""
    one = f64(1.0)
    zero = f64(0.0)
    sn = s[p, 2 * a]
    sp = s[p, 2 * a + 1]
    g = f64(2.0)
    if a > 0:
        g = g + one
    if a < n_cp - 1:
        g = g + one
    knp = -rho / (sn * sp)
    dblk[p, a] = wp.mat22d(one + SIGMA + rho * g / (sn * sn), knp, knp,
                           one + SIGMA + rho * g / (sp * sp))  # fmt: skip
    lower = wp.mat22d(zero, zero, zero, zero)
    upper = wp.mat22d(zero, zero, zero, zero)
    if a > 0:
        lower = wp.mat22d(-rho / (sn * s[p, 2 * a - 2]), zero, zero, -rho / (sp * s[p, 2 * a - 1]))
    if a < n_cp - 1:
        upper = wp.mat22d(-rho / (sn * s[p, 2 * a + 2]), zero, zero, -rho / (sp * s[p, 2 * a + 3]))
    bm[p, a] = lower
    bp[p, a] = upper


@wp.func
def _factor_cr(
    p: int,
    t: int,
    threads: int,
    n_cp: int,
    rho: f64,
    s: wp.array2d(dtype=f64),
    dblk: wp.array2d(dtype=wp.mat22d),
    bm: wp.array2d(dtype=wp.mat22d),
    bp: wp.array2d(dtype=wp.mat22d),
    dinvb: wp.array2d(dtype=wp.mat22d),
    alpha: wp.array3d(dtype=wp.mat22d),
    gamma: wp.array3d(dtype=wp.mat22d),
):
    """Block cyclic reduction of ``K`` (block tridiagonal in control points), cooperatively.

    Level ``l`` (stride ``h = 2^l``) eliminates the odd multiples ``b`` of ``h`` from the
    even ones ``a``: ``alpha = -B-_a D_(a-h)^-1``, ``gamma = -B+_a D_(a+h)^-1``, ``D_a +=
    alpha B+_(a-h) + gamma B-_(a+h)``, ``B-_a = alpha B-_(a-h)``, ``B+_a = gamma B+_(a+h)``.
    Kept for the per-iteration solves: ``alpha``, ``gamma`` per level, and each ``b``'s
    ``D^-1`` and couplings at its level (they do not change afterwards); ``D_0^-1`` last.
    Block Gaussian elimination in odd-even order: exact, and stable for SPD ``K``.
    """
    zero = wp.mat22d(f64(0.0), f64(0.0), f64(0.0), f64(0.0))
    for a in range(t, n_cp, threads):
        _blocks_at(p, a, n_cp, rho, s, dblk, bm, bp)
    _barrier()
    h = wp.int32(1)
    level = wp.int32(0)
    while h < n_cp:
        for b in range(t, n_cp, threads):
            if b % (2 * h) == h:
                dinvb[p, b] = wp.inverse(dblk[p, b])
        _barrier()
        for a in range(t, n_cp, threads):
            if a % (2 * h) == 0:
                d = dblk[p, a]
                al = zero
                ga = zero
                lower = zero
                upper = zero
                if a >= h:
                    al = -(bm[p, a] @ dinvb[p, a - h])
                    d = d + al @ bp[p, a - h]
                    lower = al @ bm[p, a - h]
                if a + h < n_cp:
                    ga = -(bp[p, a] @ dinvb[p, a + h])
                    d = d + ga @ bm[p, a + h]
                    upper = ga @ bp[p, a + h]
                alpha[p, level, a] = al
                gamma[p, level, a] = ga
                dblk[p, a] = d
                bm[p, a] = lower
                bp[p, a] = upper
        _barrier()
        h = 2 * h
        level = level + 1
    if t == 0:
        dinvb[p, 0] = wp.inverse(dblk[p, 0])


@wp.func
def _solve_cr(
    p: int,
    t: int,
    threads: int,
    n_cp: int,
    rhs: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
    dinvb: wp.array2d(dtype=wp.mat22d),
    bm: wp.array2d(dtype=wp.mat22d),
    bp: wp.array2d(dtype=wp.mat22d),
    alpha: wp.array3d(dtype=wp.mat22d),
    gamma: wp.array3d(dtype=wp.mat22d),
):
    """``u = K^-1 rhs`` by the reduction of :func:`_factor_cr` (``rhs`` is overwritten).

    Down: ``r_a += alpha r_(a-h) + gamma r_(a+h)`` level by level; ``u_0 = D_0^-1 r_0``;
    up: ``u_b = D_b^-1 (r_b - B-_b u_(b-h) - B+_b u_(b+h))``. One barrier per level.
    """
    h = wp.int32(1)
    level = wp.int32(0)
    while h < n_cp:
        for a in range(t, n_cp, threads):
            if a % (2 * h) == 0:
                r = wp.vec2d(rhs[p, 2 * a], rhs[p, 2 * a + 1])
                if a >= h:
                    r = r + alpha[p, level, a] @ wp.vec2d(rhs[p, 2 * a - 2 * h],
                                                          rhs[p, 2 * a - 2 * h + 1])  # fmt: skip
                if a + h < n_cp:
                    r = r + gamma[p, level, a] @ wp.vec2d(rhs[p, 2 * a + 2 * h],
                                                          rhs[p, 2 * a + 2 * h + 1])  # fmt: skip
                rhs[p, 2 * a] = r[0]
                rhs[p, 2 * a + 1] = r[1]
        _barrier()
        h = 2 * h
        level = level + 1
    if t == 0:
        root = dinvb[p, 0] @ wp.vec2d(rhs[p, 0], rhs[p, 1])
        u[p, 0] = root[0]
        u[p, 1] = root[1]
    _barrier()
    while h > 1:
        h = h // 2
        for b in range(t, n_cp, threads):
            if b % (2 * h) == h:
                r = wp.vec2d(rhs[p, 2 * b], rhs[p, 2 * b + 1])
                r = r - bm[p, b] @ wp.vec2d(u[p, 2 * b - 2 * h], u[p, 2 * b - 2 * h + 1])
                if b + h < n_cp:
                    r = r - bp[p, b] @ wp.vec2d(u[p, 2 * b + 2 * h], u[p, 2 * b + 2 * h + 1])
                v = dinvb[p, b] @ r
                u[p, 2 * b] = v[0]
                u[p, 2 * b + 1] = v[1]
        _barrier()


@wp.func
def _mean(p: int, n_cp: int, metric: wp.array3d(dtype=f64), has_metric: int) -> f64:
    """Return the pair's metric mean (1 without a metric)."""
    if has_metric == 0:
        return f64(1.0)
    total = f64(0.0)
    for a in range(n_cp):
        total = total + metric[a, p, 0] + metric[a, p, 1]
    return total / f64(2 * n_cp)


@wp.func
def _setup_at(
    p: int,
    a: int,
    tips: wp.array3d(dtype=f64),
    metric: wp.array3d(dtype=f64),
    has_metric: int,
    mean: f64,
    s: wp.array2d(dtype=f64),
    inv_s: wp.array2d(dtype=f64),
    target: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
):
    """Scaling ``s = sqrt(D)`` (metric over its mean, clipped), ``target = s y``, ``u = target``."""
    for side in range(2):
        i = 2 * a + side
        d = f64(1.0)
        if has_metric != 0:
            d = wp.clamp(metric[a, p, side] / mean, f64(1.0e-3), f64(1.0e3))
        si = wp.sqrt(d)
        s[p, i] = si
        inv_s[p, i] = f64(1.0) / si
        target[p, i] = si * tips[a, p, side]
        u[p, i] = target[p, i]


@wp.func
def _cold_at(
    p: int,
    a: int,
    n_cp: int,
    limit: f64,
    delta: f64,
    tips: wp.array3d(dtype=f64),
    z: wp.array2d(dtype=f64),
    lam: wp.array2d(dtype=f64),
):
    """Cold start of the rows owned by control point ``a``: ``z = clip(C y)``, ``lam = 0``.

    Rows: identity (``a``, ``n_cp + a``), uncrossed (``2 n_cp + a``) and, before the last
    control point, the travel to ``a + 1`` (``3 n_cp + a``, ``4 n_cp - 1 + a``).
    """
    neg = tips[a, p, 0]
    pos = tips[a, p, 1]
    z[p, a] = wp.clamp(neg, -limit, limit)
    z[p, n_cp + a] = wp.clamp(pos, -limit, limit)
    z[p, 2 * n_cp + a] = wp.min(neg - pos, f64(0.0))
    lam[p, a] = f64(0.0)
    lam[p, n_cp + a] = f64(0.0)
    lam[p, 2 * n_cp + a] = f64(0.0)
    if a < n_cp - 1:
        r = 3 * n_cp + a
        z[p, r] = wp.clamp(tips[a + 1, p, 0] - neg, -delta, delta)
        lam[p, r] = f64(0.0)
        r = 4 * n_cp - 1 + a
        z[p, r] = wp.clamp(tips[a + 1, p, 1] - pos, -delta, delta)
        lam[p, r] = f64(0.0)


@wp.func
def _row(
    p: int,
    r: int,
    cu: f64,
    lo: f64,
    hi: f64,
    rho: f64,
    inv_rho: f64,
    z: wp.array2d(dtype=f64),
    lam: wp.array2d(dtype=f64),
    dz: wp.array2d(dtype=f64),
    check: int,
) -> f64:
    """Relaxed z and multiplier update of one constraint row; returns ``|C x - z|``."""
    z_old = z[p, r]
    relaxed = ALPHA * cu + (f64(1.0) - ALPHA) * z_old
    l_old = lam[p, r]
    z_new = wp.clamp(relaxed + l_old * inv_rho, lo, hi)
    lam[p, r] = l_old + rho * (relaxed - z_new)
    z[p, r] = z_new
    if check != 0:
        dz[p, r] = z_new - z_old
    return wp.abs(cu - z_new)


@wp.func
def _update_at(
    p: int,
    a: int,
    n_cp: int,
    rho: f64,
    inv_rho: f64,
    limit: f64,
    delta: f64,
    inv_s: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
    z: wp.array2d(dtype=f64),
    lam: wp.array2d(dtype=f64),
    dz: wp.array2d(dtype=f64),
    check: int,
) -> f64:
    """Update z and multipliers of the rows owned by ``a`` at ``x = u / s``; primal residual."""
    neg = u[p, 2 * a] * inv_s[p, 2 * a]
    pos = u[p, 2 * a + 1] * inv_s[p, 2 * a + 1]
    res = _row(p, a, neg, -limit, limit, rho, inv_rho, z, lam, dz, check)
    res = wp.max(res, _row(p, n_cp + a, pos, -limit, limit, rho, inv_rho, z, lam, dz, check))
    res = wp.max(res, _row(p, 2 * n_cp + a, neg - pos, -NO_BOUND, f64(0.0), rho, inv_rho, z,
                           lam, dz, check))  # fmt: skip
    if a < n_cp - 1:
        step = u[p, 2 * a + 2] * inv_s[p, 2 * a + 2] - neg
        res = wp.max(res, _row(p, 3 * n_cp + a, step, -delta, delta, rho, inv_rho, z, lam, dz,
                               check))  # fmt: skip
        step = u[p, 2 * a + 3] * inv_s[p, 2 * a + 3] - pos
        res = wp.max(res, _row(p, 4 * n_cp - 1 + a, step, -delta, delta, rho, inv_rho, z, lam,
                               dz, check))  # fmt: skip
    return res


@wp.func
def _ct(p: int, n_cp: int, i: int, v: wp.array2d(dtype=f64)) -> f64:
    """``(C^T v)_i`` at interleaved variable ``i``; rows ``[ident, neg - pos, travel]``."""
    a = i // 2
    side = i % 2
    out = v[p, side * n_cp + a]
    travel = 3 * n_cp + side * (n_cp - 1)
    out = out + (f64(1.0) - f64(2.0) * f64(side)) * v[p, 2 * n_cp + a]  # neg - pos: +-1
    if a >= 1:
        out = out + v[p, travel + a - 1]
    if a <= n_cp - 2:
        out = out - v[p, travel + a]
    return out


@wp.func
def _rhs_at(
    p: int,
    a: int,
    n_cp: int,
    rho: f64,
    inv_s: wp.array2d(dtype=f64),
    target: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
    z: wp.array2d(dtype=f64),
    lam: wp.array2d(dtype=f64),
    dz: wp.array2d(dtype=f64),
    rhs: wp.array2d(dtype=f64),
    check: int,
) -> f64:
    """``rhs = target + sigma u + C^T (rho z - lam) / s`` at ``a``; ``max |C^T dz / s|``."""
    dual = f64(0.0)
    for side in range(2):
        i = 2 * a + side
        ct = rho * _ct(p, n_cp, i, z) - _ct(p, n_cp, i, lam)
        rhs[p, i] = target[p, i] + SIGMA * u[p, i] + ct * inv_s[p, i]
        if check != 0:
            dual = wp.max(dual, wp.abs(_ct(p, n_cp, i, dz)) * inv_s[p, i])
    return dual


@wp.func
def _balanced(rho: f64, primal: f64, dual: f64) -> f64:
    """OSQP's residual-balanced rho, kept unless it moves by ``RHO_CHANGE`` or more."""
    tiny = f64(1.0e-12)
    ratio = wp.clamp(wp.sqrt((primal + tiny) / (dual + tiny)), f64(0.2), f64(5.0))
    new = wp.clamp(rho * ratio, f64(1.0e-4), f64(1.0e4))
    if wp.max(new / rho, rho / new) >= RHO_CHANGE:
        return new
    return rho


@wp.kernel
def _admm_serial(
    tips: wp.array3d(dtype=f64),
    metric: wp.array3d(dtype=f64),
    has_metric: int,
    limits: wp.array(dtype=f64),
    deltas: wp.array2d(dtype=f64),
    warm: int,
    tol: f64,
    max_iterations: int,
    s: wp.array2d(dtype=f64),
    inv_s: wp.array2d(dtype=f64),
    target: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
    rhs: wp.array2d(dtype=f64),
    dinv: wp.array2d(dtype=f64),
    sub1: wp.array2d(dtype=f64),
    sub2: wp.array2d(dtype=f64),
    z: wp.array2d(dtype=f64),
    lam: wp.array2d(dtype=f64),
    dz: wp.array2d(dtype=f64),
    rhos: wp.array(dtype=f64),
    x: wp.array3d(dtype=f64),
    iterations: wp.array(dtype=wp.int32),
):  # Warp kernel (exempt from mypy and coverage): one thread per pair
    p = wp.tid()
    n_cp = tips.shape[0]
    limit = limits[p]
    mean = _mean(p, n_cp, metric, has_metric)
    for a in range(n_cp):
        _setup_at(p, a, tips, metric, has_metric, mean, s, inv_s, target, u)
    if warm == 0:
        rhos[p] = f64(1.0)
        for a in range(n_cp):
            _cold_at(p, a, n_cp, limit, deltas[p, a], tips, z, lam)
    rho = rhos[p]
    _factor(p, n_cp, rho, s, dinv, sub1, sub2)
    for a in range(n_cp):
        _rhs_at(p, a, n_cp, rho, inv_s, target, u, z, lam, dz, rhs, 0)
    it = wp.int32(0)
    done = wp.int32(0)
    while done == 0:
        it = it + 1
        check = wp.int32(0)
        if it % CHECK_EVERY == 0:
            check = 1
        _solve(p, n_cp, rhs, u, dinv, sub1, sub2)
        inv_rho = f64(1.0) / rho
        primal = f64(0.0)
        for a in range(n_cp):
            primal = wp.max(primal, _update_at(p, a, n_cp, rho, inv_rho, limit, deltas[p, a],
                                               inv_s, u, z, lam, dz, check))  # fmt: skip
        dual = f64(0.0)
        for a in range(n_cp):
            dual = wp.max(dual, _rhs_at(p, a, n_cp, rho, inv_s, target, u, z, lam, dz, rhs, check))
        dual = rho * dual
        if check != 0:
            if primal < tol and dual < tol:
                done = 1
            elif it % ADAPT_EVERY == 0:
                new = _balanced(rho, primal, dual)
                if new != rho:
                    rho = new
                    rhos[p] = rho
                    _factor(p, n_cp, rho, s, dinv, sub1, sub2)
                    for a in range(n_cp):
                        _rhs_at(p, a, n_cp, rho, inv_s, target, u, z, lam, dz, rhs, 0)
        if it >= max_iterations:
            done = 1
    iterations[p] = it
    for a in range(n_cp):
        x[a, p, 0] = u[p, 2 * a] * inv_s[p, 2 * a]
        x[a, p, 1] = u[p, 2 * a + 1] * inv_s[p, 2 * a + 1]


@wp.kernel
def _admm_block(
    tips: wp.array3d(dtype=f64),
    metric: wp.array3d(dtype=f64),
    has_metric: int,
    limits: wp.array(dtype=f64),
    deltas: wp.array2d(dtype=f64),
    warm: int,
    tol: f64,
    max_iterations: int,
    s: wp.array2d(dtype=f64),
    inv_s: wp.array2d(dtype=f64),
    target: wp.array2d(dtype=f64),
    u: wp.array2d(dtype=f64),
    rhs: wp.array2d(dtype=f64),
    dinv: wp.array2d(dtype=f64),
    sub1: wp.array2d(dtype=f64),
    sub2: wp.array2d(dtype=f64),
    z: wp.array2d(dtype=f64),
    lam: wp.array2d(dtype=f64),
    dz: wp.array2d(dtype=f64),
    rhos: wp.array(dtype=f64),
    x: wp.array3d(dtype=f64),
    iterations: wp.array(dtype=wp.int32),
    threads: int,
    partial: wp.array3d(dtype=f64),
    dblk: wp.array2d(dtype=wp.mat22d),
    bm: wp.array2d(dtype=wp.mat22d),
    bp: wp.array2d(dtype=wp.mat22d),
    dinvb: wp.array2d(dtype=wp.mat22d),
    alpha: wp.array3d(dtype=wp.mat22d),
    gamma: wp.array3d(dtype=wp.mat22d),
):  # Warp kernel (exempt from mypy and coverage): one block of ``threads`` per pair
    tid = wp.tid()
    p = tid // threads
    t = tid % threads
    n_cp = tips.shape[0]
    limit = limits[p]
    mean = _mean(p, n_cp, metric, has_metric)
    for a in range(t, n_cp, threads):
        _setup_at(p, a, tips, metric, has_metric, mean, s, inv_s, target, u)
        if warm == 0:
            _cold_at(p, a, n_cp, limit, deltas[p, a], tips, z, lam)
    rho = f64(1.0)
    if warm != 0:
        rho = rhos[p]
    _barrier()
    if t == 0:
        rhos[p] = rho
    _factor_cr(p, t, threads, n_cp, rho, s, dblk, bm, bp, dinvb, alpha, gamma)
    for a in range(t, n_cp, threads):
        _rhs_at(p, a, n_cp, rho, inv_s, target, u, z, lam, dz, rhs, 0)
    it = wp.int32(0)
    done = wp.int32(0)
    while done == 0:
        it = it + 1
        check = wp.int32(0)
        if it % CHECK_EVERY == 0:
            check = 1
        _barrier()  # rhs and the factor complete
        _solve_cr(p, t, threads, n_cp, rhs, u, dinvb, bm, bp, alpha, gamma)  # ends on a barrier
        inv_rho = f64(1.0) / rho
        primal = f64(0.0)
        for a in range(t, n_cp, threads):
            primal = wp.max(primal, _update_at(p, a, n_cp, rho, inv_rho, limit, deltas[p, a],
                                               inv_s, u, z, lam, dz, check))  # fmt: skip
        _barrier()  # z, lam (and dz) complete
        dual = f64(0.0)
        for a in range(t, n_cp, threads):
            dual = wp.max(dual, _rhs_at(p, a, n_cp, rho, inv_s, target, u, z, lam, dz, rhs, check))
        if check != 0:
            partial[p, t, 0] = primal
            partial[p, t, 1] = dual
            _barrier()
            primal = f64(0.0)
            dual = f64(0.0)
            for k in range(threads):  # every thread reduces: the same decision everywhere
                primal = wp.max(primal, partial[p, k, 0])
                dual = wp.max(dual, partial[p, k, 1])
            dual = rho * dual
            if primal < tol and dual < tol:
                done = 1
            elif it % ADAPT_EVERY == 0:
                new = _balanced(rho, primal, dual)
                if new != rho:
                    rho = new
                    if t == 0:
                        rhos[p] = rho
                    _factor_cr(p, t, threads, n_cp, rho, s, dblk, bm, bp, dinvb, alpha, gamma)
                    for a in range(t, n_cp, threads):
                        _rhs_at(p, a, n_cp, rho, inv_s, target, u, z, lam, dz, rhs, 0)
        if it >= max_iterations:
            done = 1
    if t == 0:
        iterations[p] = it
    for a in range(t, n_cp, threads):
        x[a, p, 0] = u[p, 2 * a] * inv_s[p, 2 * a]
        x[a, p, 1] = u[p, 2 * a + 1] * inv_s[p, 2 * a + 1]


class DeviceLeafProjection:
    """:class:`plan.LeafProjection` on a Warp device, the whole ADMM loop in one kernel.

    Same problem and iteration: per leaf pair, ``min sum D (x - y)^2`` s.t. ``|x| <=
    limit``, ``neg <= pos``, ``|x(a+1) - x(a)| <= delta``, ``D`` the metric normalized per
    pair to its mean and clipped to ``[1e-3, 1e3]``; ADMM in OSQP's splitting on ``u =
    sqrt(D) x`` (sigma 1e-6, relaxation 1.6), residuals every 10 iterations, rho
    re-balanced every 50 by ``sqrt(primal / dual)`` (step clipped to [0.2, 5], rho to
    [1e-4, 1e4]) and re-factored only when it moves by ``RHO_CHANGE`` or more, at most
    3000 iterations, warm started from the previous call's ``(z, lam, rho)``.
    ``delta=None`` clips and uncrosses only, on the host.

    Differences from the CPU projection, both allowed by design:

    - **Per-pair stopping.** Each pair stops when its own primal and dual residuals are
      below ``tol``; the CPU stops all pairs when the largest residual is. Each pair is
      therefore at least as converged as under the global test (the residuals are tested
      at the same iterations), and its ``(z, lam, rho)`` is the one it stopped with.
      :attr:`iterations` is the largest count over the pairs (the CPU's count).
    - **Float rounding.** float64 throughout, but ``K^-1`` is applied by block cyclic
      reduction on CUDA (by its banded Cholesky factor on the CPU device) instead of the
      CPU projection's dense inverse, divisions by ``s`` and ``rho`` are multiplications
      by reciprocals, and sums run in a different order: results agree to the solver
      tolerance, not bit for bit.

    Design. A pair's ADMM is a chain of dependent iterations (hundreds to about a
    thousand per call, warm), so a launch or a host sync per iteration would cost more
    than the arithmetic; the pairs (22 or 23) are independent. The call is one launch,
    two small uploads and one readback; scratch and the warm state stay on the device.
    On CUDA each pair is one thread block with a thread per control point: the z,
    multiplier and right-hand-side updates are per control point, and ``K``, block
    tridiagonal in control points with 2x2 blocks, is solved by block cyclic reduction
    (``log2(n_cp)`` levels down and up, one barrier each; the per-level elimination
    blocks are re-computed only when rho changes). Measured on an RTX 4070 Laptop
    (float64 at 1/64 of the float32 rate), median per warm call at 45 / 90 control
    points, CPU projection 70 / 300 ms:

    - one thread per pair, banded solve (still on Warp's CPU device): 106 / 283 ms; the
      serial float64 chain of a whole iteration (~5000 operations) is the bottleneck;
      22 pairs in one warp or one per SM time the same;
    - one block per pair, banded solve on one thread: 11.6 / 29 ms, of which the solve
      is about 90 % (timed by solving twice);
    - one block per pair, block cyclic reduction: 5.2 / 9.0 ms, about 11 / 13 us per
      ADMM iteration, barrier and memory latency bound (the shipped design).

    The block kernel needs ``__syncthreads``, which Warp exposes only through a native
    snippet; on the CPU device, where Warp runs a block's threads one after another,
    the one-thread-per-pair kernel runs instead (same per-control-point functions).
    """

    RHO_CHANGE = LeafProjection.RHO_CHANGE
    max_travel = staticmethod(LeafProjection.max_travel)

    def __init__(self, n_cp: int, delta, tol: float = 1e-5, limit=TIP_LIMIT,
                 device=None) -> None:  # fmt: skip
        self.n_cp, self.delta, self.tol, self.limit = n_cp, delta, tol, limit
        self.device = wp.get_device(device)
        self.threads = min(256, 32 * -(-n_cp // 32))  # per pair on CUDA: a control point each
        self.state = None
        self.iterations = 0
        self.caps = None  # per pair and interval: cap_travel
        self._pairs = None

    def _allocate(self, n_pairs: int) -> None:
        """Device buffers for ``n_pairs`` pairs; a new pair count starts cold."""
        n, m = 2 * self.n_cp, 5 * self.n_cp - 2

        def empty(*shape, dtype=f64):
            return wp.empty(shape, dtype=dtype, device=self.device)

        def per_pair(value):
            values = np.broadcast_to(np.asarray(value, dtype=float), (n_pairs,))
            return wp.array(values.copy(), dtype=f64, device=self.device)

        self._tips = empty(self.n_cp, n_pairs, 2)
        self._metric = empty(self.n_cp, n_pairs, 2)
        self._x = empty(self.n_cp, n_pairs, 2)
        self._limits = per_pair(self.limit)
        self._deltas = empty(n_pairs, self.n_cp)
        self._upload_deltas(n_pairs)
        # s, 1/s, target, u, rhs, and the factor: 1/L_ii, L_i,i-1, L_i,i-2
        self._vectors = [empty(n_pairs, n) for _ in range(8)]
        self._z, self._lam, self._dz = (empty(n_pairs, m) for _ in range(3))
        self._rho = empty(n_pairs)
        self._iterations = empty(n_pairs, dtype=wp.int32)
        self._partial = empty(n_pairs, self.threads, 2)
        levels = max(1, int(np.ceil(np.log2(self.n_cp))))
        self._blocks = [empty(n_pairs, self.n_cp, dtype=wp.mat22d) for _ in range(4)]
        self._levels = [empty(n_pairs, levels, self.n_cp, dtype=wp.mat22d) for _ in range(2)]
        self._pairs = n_pairs
        self.state = None

    def _upload_deltas(self, n_pairs: int) -> None:
        """Each pair's travel limit per interval (the last column unused), capped."""
        deltas = np.broadcast_to(np.asarray(self.delta, dtype=float), (n_pairs,))[:, None]
        deltas = deltas * np.ones((1, self.n_cp))
        if self.caps is not None:
            deltas[:, :-1] = np.minimum(deltas[:, :-1], self.caps)
        self._deltas.assign(np.ascontiguousarray(deltas))

    def cap_travel(self, caps: np.ndarray | None) -> None:
        """Bound each interval's travel by ``caps`` too (``LeafProjection.cap_travel``)."""
        self.caps = None if caps is None else np.asarray(caps, dtype=float)
        if self._pairs is not None:
            self._upload_deltas(self._pairs)

    def __call__(self, tips: np.ndarray, metric: np.ndarray | None = None) -> np.ndarray:
        """Project ``(n_cp, n_pairs, 2)`` tips; ``metric`` has their shape."""
        if self.delta is None:
            return project(tips.copy(), self.limit)
        n_pairs = tips.shape[1]
        if n_pairs != self._pairs:
            self._allocate(n_pairs)
        warm = self.state is not None and self.state[0].shape[0] == n_pairs
        self._tips.assign(np.ascontiguousarray(tips, dtype=np.float64))
        if metric is not None:
            self._metric.assign(np.ascontiguousarray(metric, dtype=np.float64))
        inputs = [self._tips, self._metric, int(metric is not None), self._limits, self._deltas,
                  int(warm), float(self.tol), MAX_ITERATIONS, *self._vectors, self._z, self._lam,
                  self._dz, self._rho, self._x, self._iterations]  # fmt: skip
        if self.device.is_cuda:
            wp.launch(_admm_block, dim=n_pairs * self.threads,
                      inputs=[*inputs, self.threads, self._partial, *self._blocks, *self._levels],
                      device=self.device,
                      block_dim=self.threads)  # fmt: skip
        else:  # block barriers mean nothing on the CPU: one thread per pair
            wp.launch(_admm_serial, dim=n_pairs, inputs=inputs, device=self.device)
        x = self._x.numpy()  # the one host sync
        self.iterations = int(self._iterations.numpy().max())
        self.state = (self._z, self._lam, self._rho)
        return project(x, self.limit)
