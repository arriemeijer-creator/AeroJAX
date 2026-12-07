"""
Fast direct Poisson solver for the pressure projection.

This solver solves, in one direct pass, the discrete problem that the
multigrid and CG solvers iterate toward: the 5-point Laplacian on the full
rectangle (obstacles enter only through the RHS), with these boundary
conditions. The Jacobi solver is different: for von_karman it also sets
p = 0 at the inlet, thus its solution is not the same.

- von_karman: Neumann (edge padding) at the inlet and the walls, and
  p = 0 on the outlet row i = nx-1.
- lid_driven_cavity: Neumann (edge padding) on all walls. The solution has
  zero mean.
- taylor_green: periodic in x and y. The solution has zero mean.

Method: the DCT-II (Neumann, cell-centred) and the FFT (periodic) make the
5-point operator diagonal exactly. The eigenvalues are the discrete ones,
-4/h^2 * sin^2(...), as in moljax.core.fft_nonperiodic. Thus the residual
is at round-off level and the cost is O(N log N).

The outlet row p = 0 uses an odd reflection about that row. The x-axis is
extended to 2*nx - 1 cells, [b_0 .. b_{nx-2}, 0, -b_{nx-2} .. -b_0], and the
extended problem is solved with Neumann conditions at both ends. Its
solution is odd about the centre cell, thus p = 0 there, and its first
nx-1 rows are the solution of the original problem.
"""

from typing import Literal

import jax
import jax.numpy as jnp
from jax.scipy.fft import dct, idct

FlowType = Literal['von_karman', 'lid_driven_cavity', 'taylor_green']


def _neumann_cell_symbol(n: int, h, dtype) -> jnp.ndarray:
    """Eigenvalues of the 1D 5-point Laplacian with edge-padding (cell-centred
    Neumann) at both ends, in DCT-II order."""
    k = jnp.arange(n, dtype=dtype)
    return -4.0 / (h * h) * jnp.sin(jnp.pi * k / (2 * n)) ** 2


def _periodic_symbol(freqs: jnp.ndarray, h) -> jnp.ndarray:
    """Eigenvalues of the 1D periodic 3-point Laplacian. freqs = k / n."""
    return -4.0 / (h * h) * jnp.sin(jnp.pi * freqs) ** 2


def _solve_neumann(b: jnp.ndarray, dx, dy) -> jnp.ndarray:
    """Pure Neumann problem. The constant mode is set to zero, which also
    removes the mean of b (the compatibility condition)."""
    nx, ny = b.shape
    b_hat = dct(dct(b, type=2, axis=0, norm='ortho'), type=2, axis=1, norm='ortho')
    lam = (_neumann_cell_symbol(nx, dx, b.dtype)[:, None]
           + _neumann_cell_symbol(ny, dy, b.dtype)[None, :])
    is_zero_mode = (jnp.arange(nx)[:, None] == 0) & (jnp.arange(ny)[None, :] == 0)
    p_hat = jnp.where(is_zero_mode, 0.0, b_hat / jnp.where(is_zero_mode, 1.0, lam))
    return idct(idct(p_hat, type=2, axis=1, norm='ortho'), type=2, axis=0, norm='ortho')


def _solve_neumann_outlet_dirichlet(b: jnp.ndarray, dx, dy) -> jnp.ndarray:
    """Neumann everywhere, except p = 0 on the last x row (von Karman outlet)."""
    nx, ny = b.shape
    m = nx - 1
    b_in = b[:m]
    zero_row = jnp.zeros((1, ny), dtype=b.dtype)
    b_ext = jnp.concatenate([b_in, zero_row, -b_in[::-1]], axis=0)
    p_ext = _solve_neumann(b_ext, dx, dy)
    return jnp.concatenate([p_ext[:m], zero_row], axis=0)


def _solve_periodic(b: jnp.ndarray, dx, dy) -> jnp.ndarray:
    """Periodic problem. The constant mode is set to zero."""
    nx, ny = b.shape
    b_hat = jnp.fft.rfft2(b)
    lam = (_periodic_symbol(jnp.fft.fftfreq(nx), dx)[:, None]
           + _periodic_symbol(jnp.fft.rfftfreq(ny), dy)[None, :])
    is_zero_mode = (jnp.arange(nx)[:, None] == 0) & (jnp.arange(ny // 2 + 1)[None, :] == 0)
    p_hat = jnp.where(is_zero_mode, 0.0, b_hat / jnp.where(is_zero_mode, 1.0, lam))
    return jnp.fft.irfft2(p_hat, s=(nx, ny)).astype(b.dtype)


@jax.jit(static_argnames=['flow_type'])
def poisson_fft_dirichlet_neumann(rhs: jnp.ndarray, dx: float, dy: float,
                                  flow_type: FlowType = 'von_karman') -> jnp.ndarray:
    """Solve lap(p) = rhs directly. See the module docstring for the boundary
    conditions of each flow type."""
    rhs = jnp.asarray(rhs)
    if not jnp.issubdtype(rhs.dtype, jnp.inexact):
        rhs = rhs.astype(jnp.result_type(float))  # an integer RHS must not truncate p
    if flow_type == 'von_karman':
        return _solve_neumann_outlet_dirichlet(rhs, dx, dy)
    if flow_type == 'lid_driven_cavity':
        return _solve_neumann(rhs, dx, dy)
    if flow_type == 'taylor_green':
        return _solve_periodic(rhs, dx, dy)
    raise ValueError(f"Unknown flow_type: {flow_type!r}")


def poisson_fft_solve(rhs: jnp.ndarray, mask: jnp.ndarray, dx: float, dy: float,
                      flow_type: FlowType = 'von_karman') -> jnp.ndarray:
    """Pressure solve with the same interface as the other solvers.

    The mask is not used. The multigrid and CG solvers also solve on the full
    rectangle, and obstacles enter only through the RHS. Thus this solver
    applies with obstacles too, and it is safe inside jax.jit.
    """
    del mask
    return poisson_fft_dirichlet_neumann(rhs, dx, dy, flow_type=flow_type)
