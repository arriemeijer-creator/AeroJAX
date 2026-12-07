"""
Multigrid pressure solver for MAC (staggered) grid.
Pressure is stored at cell centers (nx, ny) in MAC grid.
"""

import functools

import jax
import jax.numpy as jnp
from typing import Tuple, Literal


@jax.jit(static_argnames=('flow_type', 'max_iter'))
def poisson_jacobi_mac(rhs: jnp.ndarray, mask: jnp.ndarray, dx: float, dy: float, 
                       max_iter: int = 1000, tolerance: float = 1e-6, 
                       flow_type: Literal['von_karman', 'lid_driven_cavity', 'taylor_green'] = 'von_karman') -> jnp.ndarray:
    """
    Jacobi iterative solver for Poisson equation on MAC grid.
    Pressure is cell-centered (nx, ny), same as collocated case.
    """
    nx, ny = rhs.shape
    b = rhs
    
    # Zero out RHS at Dirichlet boundaries based on flow type
    if flow_type == 'von_karman':
        # Only outlet is Dirichlet (p=0), inlet is Neumann (∂p/∂x=0)
        b = b.at[-1, :].set(0.0)  # Outlet: p = 0
    elif flow_type == 'lid_driven_cavity':
        b = b - jnp.mean(b)
    
    p = jnp.zeros_like(b)
    
    def jacobi_step(p, i):
        p_new = jnp.zeros_like(p)
        dx2 = dx * dx
        dy2 = dy * dy
        denom = 2.0 * (dx2 + dy2)
        p_new = p_new.at[1:-1, 1:-1].set(
            (dy2 * (p[2:, 1:-1] + p[:-2, 1:-1]) + dx2 * (p[1:-1, 2:] + p[1:-1, :-2]) - b[1:-1, 1:-1] * dx2 * dy2) / denom
        )
        # Apply boundary conditions
        if flow_type == 'von_karman':
            p_new = p_new.at[0, :].set(0.0)
            p_new = p_new.at[-1, :].set(0.0)
        elif flow_type == 'lid_driven_cavity':
            p_new = p_new.at[0, :].set(p_new[1, :])
            p_new = p_new.at[-1, :].set(p_new[-2, :])
            p_new = p_new.at[:, 0].set(p_new[:, 1])
            p_new = p_new.at[:, -1].set(p_new[:, -2])
        return p_new, i + 1
    
    p, _ = jax.lax.scan(jacobi_step, p, jnp.arange(max_iter))
    
    if flow_type == 'lid_driven_cavity':
        center_x, center_y = nx // 2, ny // 2
        p = p - p[center_x, center_y]
    
    return p


# --------------------------------------------------------------------------------------------------
# Geometric multigrid
#
# The solver solves the same discrete problem as pressure_solvers.FFT.poisson_fft_solve: the 5-point
# Laplacian on the full rectangle of cell centres (obstacles enter only through the RHS), with
#   von_karman:         Neumann (edge padding) at the inlet and the walls, p = 0 on the row i = nx-1
#   lid_driven_cavity:  Neumann on all walls, zero-mean solution
#   taylor_green:       periodic in x and y, zero-mean solution
# Thus the FFT solution is the reference for this solver.
#
# Each level l has the spacing 2^l * (dx, dy) and its own discretization. The boundary of a level is
# given per side as a "ghost rule": the ghost cell value is coef * (value of the boundary cell), with
# coef 1 for Neumann (edge padding). Periodic sides wrap. The outlet row p = 0 is a fixed row on the
# finest level. On a coarse level the cell centres do not fall on x = (nx - 1/2) dx, thus the coarse
# error is linear through the last cell centre and zero at that location, which gives the ghost
# coefficient -(H + h) / (H - h) (H: coarse spacing, h: fine spacing).
#
# Smoother: red-black Gauss-Seidel. Restriction: mean of the 2x2 fine cells. Prolongation: cell-centred
# bilinear interpolation (weights 3/4 and 1/4 per axis) with the ghost rules of the coarse level. The
# coarsest level is solved exactly by fast diagonalization (eigenvectors of the 1D operators at unit
# spacing), so dx and dy can be traced values (jax.grad through the solve).
# --------------------------------------------------------------------------------------------------

import numpy as _np

_EDGE, _WRAP, _FIXED = 'edge', 'wrap', 'fixed'


def _level_specs(nx, ny, flow_type, max_levels, coarsest_max=32):
    """Static list of levels: (nx_l, ny_l, scale, (x_lo, x_hi, y_lo, y_hi)). A side is _EDGE, _WRAP,
    _FIXED (the row is p = 0, finest level only) or a float ghost coefficient."""
    periodic = flow_type == 'taylor_green'
    side = _WRAP if periodic else _EDGE
    specs = []
    n, m, scale = nx, ny, 1
    while True:
        if flow_type == 'von_karman':
            x_hi = _FIXED if scale == 1 else -(scale + 1.0) / (scale - 1.0)
        else:
            x_hi = side
        specs.append((n, m, scale, (side, x_hi, side, side)))
        if (len(specs) >= max_levels or n % 2 or m % 2 or n < 4 or m < 4
                or (n <= coarsest_max and m <= coarsest_max)):
            return specs
        n, m, scale = n // 2, m // 2, scale * 2


def _ghost(first_or_last, other_end, rule, dtype):
    if rule == _EDGE:
        return first_or_last
    if rule == _WRAP:
        return other_end
    if rule == _FIXED:
        return jnp.zeros_like(first_or_last)
    return jnp.asarray(rule, dtype) * first_or_last


def _pad(p, bc):
    """Pad one ghost layer on each side with the ghost rules bc = (x_lo, x_hi, y_lo, y_hi)."""
    x_lo, x_hi, y_lo, y_hi = bc
    q = jnp.concatenate([_ghost(p[:1], p[-1:], x_lo, p.dtype), p,
                         _ghost(p[-1:], p[:1], x_hi, p.dtype)], axis=0)
    return jnp.concatenate([_ghost(q[:, :1], q[:, -1:], y_lo, p.dtype), q,
                            _ghost(q[:, -1:], q[:, :1], y_hi, p.dtype)], axis=1)


def _self_coef(rule):
    """Contribution of a ghost rule to the diagonal (at unit spacing)."""
    if rule == _EDGE:
        return 1.0
    if rule in (_WRAP, _FIXED):
        return 0.0
    return float(rule)


def _laplacian(p, bc, ax, ay):
    q = _pad(p, bc)
    return (ax * (q[2:, 1:-1] + q[:-2, 1:-1] - 2.0 * p)
            + ay * (q[1:-1, 2:] + q[1:-1, :-2] - 2.0 * p))


def _diagonal(n, m, bc, ax, ay, dtype):
    x_lo, x_hi, y_lo, y_hi = bc
    dxv = _np.full(n, -2.0)
    dyv = _np.full(m, -2.0)
    if n > 1:
        dxv[0] += _self_coef(x_lo); dxv[-1] += _self_coef(x_hi)
    if m > 1:
        dyv[0] += _self_coef(y_lo); dyv[-1] += _self_coef(y_hi)
    return ax * jnp.asarray(dxv, dtype)[:, None] + ay * jnp.asarray(dyv, dtype)[None, :]


def _operator_1d(n, lo, hi):
    """1D operator at unit spacing (symmetric). A _FIXED side has the ghost value 0."""
    T = _np.diag(_np.full(n, -2.0)) + _np.diag(_np.ones(n - 1), 1) + _np.diag(_np.ones(n - 1), -1)
    if lo == _WRAP and hi == _WRAP:
        T[0, -1] += 1.0; T[-1, 0] += 1.0
    else:
        T[0, 0] += _self_coef(lo); T[-1, -1] += _self_coef(hi)
    return T


def _direct_solve(b, bc, ax, ay):
    """Exact solve by fast diagonalization. The null space (constant mode) gets zero."""
    x_lo, x_hi, y_lo, y_hi = bc
    fixed = x_hi == _FIXED
    bb = b[:-1] if fixed else b
    n, m = bb.shape
    lx, vx = _np.linalg.eigh(_operator_1d(n, x_lo, _FIXED if fixed else x_hi))
    ly, vy = _np.linalg.eigh(_operator_1d(m, y_lo, y_hi))
    vx, vy = jnp.asarray(vx, b.dtype), jnp.asarray(vy, b.dtype)
    lam = ax * jnp.asarray(lx, b.dtype)[:, None] + ay * jnp.asarray(ly, b.dtype)[None, :]
    null = jnp.asarray((_np.abs(lx)[:, None] < 1e-9) & (_np.abs(ly)[None, :] < 1e-9))
    bh = vx.T @ bb @ vy
    ph = jnp.where(null, 0.0, bh / jnp.where(null, 1.0, lam))
    p = vx @ ph @ vy.T
    if fixed:
        p = jnp.concatenate([p, jnp.zeros((1, m), b.dtype)], axis=0)
    return p


def _smooth(p, b, bc, ax, ay, sweeps):
    """Red-black Gauss-Seidel."""
    n, m = p.shape
    diag = _diagonal(n, m, bc, ax, ay, p.dtype)
    red = jnp.asarray((_np.add.outer(_np.arange(n), _np.arange(m)) % 2) == 0)
    fixed = bc[1] == _FIXED
    for _ in range(sweeps):
        for colour in (red, ~red):
            p = jnp.where(colour, p + (b - _laplacian(p, bc, ax, ay)) / diag, p)
            if fixed:
                p = p.at[-1, :].set(0.0)
    return p


def _prolong(e, bc):
    """Cell-centred bilinear interpolation, with the ghost rules of the coarse level."""
    q = _pad(e, bc)
    n, m = e.shape
    lo = 0.75 * q[1:-1] + 0.25 * q[:-2]           # fine row 2i
    hi = 0.75 * q[1:-1] + 0.25 * q[2:]            # fine row 2i+1
    qx = jnp.stack([lo, hi], axis=1).reshape(2 * n, m + 2)
    lo = 0.75 * qx[:, 1:-1] + 0.25 * qx[:, :-2]
    hi = 0.75 * qx[:, 1:-1] + 0.25 * qx[:, 2:]
    return jnp.stack([lo, hi], axis=2).reshape(2 * n, 2 * m)


@functools.partial(jax.jit, static_argnames=('flow_type', 'v_cycles', 'levels', 'sweeps'))
def poisson_multigrid_mac(rhs: jnp.ndarray, mask: jnp.ndarray, dx: float, dy: float,
                          levels: int = 8, v_cycles: int = 5, tolerance: float = 1e-6,
                          flow_type: Literal['von_karman', 'lid_driven_cavity', 'taylor_green'] = 'von_karman',
                          sweeps: int = 2) -> jnp.ndarray:
    """Geometric multigrid solve of lap(p) = rhs on the cell centres (see the notes above).

    Args:
        rhs: right-hand side (nx, ny), div(u*)/dt.
        mask: not used. As in the FFT solver, obstacles enter only through the RHS.
        dx, dy: grid spacing (can be traced).
        levels: largest number of levels. The coarsening stops at an odd size or at 32 x 32.
        v_cycles: number of V-cycles (fixed: an early stop that depends on the RHS would make the
            approximate inverse nonlinear, and its derivatives inconsistent).
        tolerance: not used (kept for the interface of the other solvers). 5 V-cycles reduce the
            error by about 1e-7 on grids with 0.5 <= dx/dy <= 2 (float64; float32: 1e-5).
        sweeps: smoothing sweeps before and after the coarse correction.
        flow_type: boundary conditions.

    Returns:
        p (nx, ny). It has zero mean for the Neumann and periodic problems, and p = 0 on the outlet
        row for von_karman.
    """
    del mask
    b = jnp.asarray(rhs)
    if not jnp.issubdtype(b.dtype, jnp.inexact):
        b = b.astype(jnp.result_type(float))
    nx, ny = b.shape
    singular = flow_type != 'von_karman'
    if singular:
        b = b - jnp.mean(b)          # compatibility condition
    else:
        b = b.at[-1, :].set(0.0)     # outlet row: p = 0

    specs = _level_specs(nx, ny, flow_type, levels)
    ax0, ay0 = 1.0 / (dx * dx), 1.0 / (dy * dy)
    coef = [(ax0 / (s * s), ay0 / (s * s)) for (_, _, s, _) in specs]

    def residual(p, b_l, l):
        r = b_l - _laplacian(p, specs[l][3], *coef[l])
        if specs[l][3][1] == _FIXED:
            r = r.at[-1, :].set(0.0)
        return r

    def prolong(e, l):
        """Coarse level l+1 -> level l. The fixed outlet row gets no correction."""
        f = _prolong(e, specs[l + 1][3])
        return f.at[-1, :].set(0.0) if specs[l][3][1] == _FIXED else f

    def v_cycle(p, b_l, l):
        bc = specs[l][3]
        if l == len(specs) - 1:
            return _direct_solve(b_l, bc, *coef[l])
        p = _smooth(p, b_l, bc, *coef[l], sweeps)
        coarse0 = jnp.zeros((specs[l + 1][0], specs[l + 1][1]), b.dtype)
        r = residual(p, b_l, l)
        r_coarse = 0.25 * (r[0::2, 0::2] + r[1::2, 0::2] + r[0::2, 1::2] + r[1::2, 1::2])
        e = prolong(v_cycle(coarse0, r_coarse, l + 1), l)
        return _smooth(p + e, b_l, bc, *coef[l], sweeps)

    bc0 = specs[0][3]

    def matvec(p):
        """The operator of the problem, symmetric: the 5-point Laplacian, and for von_karman an
        identity row for the outlet row p[-1] (the other rows see the outlet value as 0)."""
        if singular:
            return _laplacian(p, bc0, ax0, ay0)
        r = _laplacian(p.at[-1, :].set(0.0), bc0, ax0, ay0)
        return r.at[-1, :].set(p[-1, :])

    def mg_solve(_matvec, rhs_):
        """A fixed number of V-cycles from p = 0: a linear map M of rhs_ (not symmetric)."""
        if singular:
            rhs_ = rhs_ - jnp.mean(rhs_)
        p, _ = jax.lax.scan(lambda q, _: (v_cycle(q, rhs_, 0), None), jnp.zeros_like(rhs_), None,
                            length=v_cycles)
        if singular:
            return p - jnp.mean(p)
        return p.at[-1, :].set(rhs_[-1, :])   # identity row (rhs_[-1] = 0 in the forward solve)

    def mg_solve_t(_matvec, ct):
        """The exact transpose M^T of mg_solve (jax.linear_transpose of the linear map)."""
        return jax.linear_transpose(lambda r: mg_solve(_matvec, r), ct)(ct)[0]

    # Implicit differentiation: forward mode applies M to the tangent, reverse mode applies M^T to
    # the cotangent. M approximates A^-1 (A symmetric) and M^T is its exact transpose, so JVP and VJP
    # are consistent (adjoint identity), also when the V-cycles have not converged. The derivative
    # with respect to dx and dy comes from matvec (implicit function theorem).
    return jax.lax.custom_linear_solve(matvec, b, mg_solve, transpose_solve=mg_solve_t)
