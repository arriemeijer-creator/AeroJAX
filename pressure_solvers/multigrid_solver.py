import jax
import jax.numpy as jnp
from typing import Tuple, Literal

@jax.jit(static_argnames=('flow_type', 'max_iter'))
def poisson_jacobi(rhs: jnp.ndarray, mask: jnp.ndarray, dx: float, dy: float, max_iter: int = 1000, tolerance: float = 1e-6, flow_type: Literal['von_karman', 'lid_driven_cavity', 'taylor_green'] = 'von_karman') -> jnp.ndarray:
    """Simple Jacobi iterative solver for Poisson equation"""
    nx, ny = rhs.shape
    b = rhs
    
    # Apply immersed boundary mask to RHS
    b = b * mask
    
    # Zero out RHS at Dirichlet boundaries based on flow type
    if flow_type == 'von_karman':
        b = b.at[0, :].set(0.0)
        b = b.at[-1, :].set(0.0)
    elif flow_type == 'lid_driven_cavity':
        # For LDC with pure Neumann BCs, enforce compatibility condition
        b = b - jnp.mean(b)
    
    p = jnp.zeros_like(b)
    
    def jacobi_step(p, i):
        # Simple Jacobi iteration with correct discretization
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
            # Neumann BCs: ∂p/∂n = 0 at all boundaries
            # Set boundary values equal to interior neighbors
            p_new = p_new.at[0, :].set(p_new[1, :])  # Left wall
            p_new = p_new.at[-1, :].set(p_new[-2, :])  # Right wall
            p_new = p_new.at[:, 0].set(p_new[:, 1])  # Bottom wall
            p_new = p_new.at[:, -1].set(p_new[:, -2])  # Top wall
        return p_new, i + 1
    
    p, _ = jax.lax.scan(jacobi_step, p, jnp.arange(max_iter))
    
    # For LDC with pure Neumann BCs, pin pressure at center to remove null space
    if flow_type == 'lid_driven_cavity':
        center_x, center_y = nx // 2, ny // 2
        p = p - p[center_x, center_y]
    
    return p

def poisson_multigrid(rhs: jnp.ndarray, mask: jnp.ndarray, dx: float, dy: float, levels: int = 8, v_cycles: int = 5, tolerance: float = 1e-6, flow_type: Literal['von_karman', 'lid_driven_cavity', 'taylor_green'] = 'von_karman') -> jnp.ndarray:
    """Geometric multigrid for the collocated grid.

    The collocated projection solves the same cell-centred 5-point problem as the MAC projection and as
    pressure_solvers.FFT.poisson_fft_solve (the boundary conditions per flow type are in that module).
    Thus this function uses the multigrid of the MAC module. The result has zero mean for the Neumann
    and periodic problems, and p = 0 on the outlet row for von_karman.

    Args:
        rhs: right-hand side (divergence/dt)
        mask: not used (obstacles enter only through the RHS, as in the FFT solver)
        dx, dy: grid spacing
        levels: largest number of levels
        v_cycles: largest number of V-cycles
        tolerance: relative tolerance, |residual| <= tolerance * |rhs|
        flow_type: boundary conditions
    """
    from .multigrid_solver_mac import poisson_multigrid_mac
    return poisson_multigrid_mac(rhs, mask, dx, dy, levels=levels, v_cycles=v_cycles,
                                 tolerance=tolerance, flow_type=flow_type)


def simple_gauss_seidel(b: jnp.ndarray, dx: float, dy: float, max_iter: int = 50) -> jnp.ndarray:
    """Simple Gauss-Seidel fallback with non-periodic boundary conditions"""
    nx, ny = b.shape
    p = jnp.zeros((nx, ny))

    def smooth_step(p_state, i):
        p = p_state
        # Use ghost cells for non-periodic derivatives
        p_padded = jnp.pad(p, ((1, 1), (1, 1)), mode='edge')
        p_new = (p_padded[2:, 1:-1] + p_padded[:-2, 1:-1] +
                 p_padded[1:-1, 2:] + p_padded[1:-1, :-2] - dx**2 * b) / 4.0
        return p_new, None

    p_final, _ = jax.lax.scan(smooth_step, p, jnp.arange(max_iter))
    return p_final
