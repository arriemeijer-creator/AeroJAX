"""
Visualization step methods for BaselineSolver.
Contains step_for_visualization and step_pure_profiled for real-time viewing and profiling.
"""

import time
import jax
import jax.numpy as jnp

# Import from local modules
from ..operators import (
    vorticity, vorticity_nonperiodic,
    divergence, divergence_nonperiodic,
    scalar_advection_diffusion_periodic, scalar_advection_diffusion_nonperiodic
)
from ..les_models import dynamic_smagorinsky, constant_smagorinsky
from ..boundary_conditions import apply_taylor_green_boundary_conditions
from ..pure_functions import apply_corner_smooth_pressure_gradient

# Import pressure solvers
try:
    from pressure_solvers.multigrid_solver_mac import poisson_multigrid_mac
    MAC_PRESSURE_AVAILABLE = True
except ImportError:
    MAC_PRESSURE_AVAILABLE = False

try:
    from pressure_solvers import poisson_multigrid, poisson_jacobi
except ImportError:
    poisson_multigrid = None
    poisson_jacobi = None

# Import MAC operators
try:
    from advection_schemes.rk3_mac import rk_step_unified_mac
    MAC_ADVECTION_AVAILABLE = True
except ImportError:
    MAC_ADVECTION_AVAILABLE = False

try:
    from solver.operators_mac import (
        divergence_staggered, divergence_nonperiodic_staggered,
        grad_x_staggered, grad_y_staggered,
        grad_x_nonperiodic_staggered, grad_y_nonperiodic_staggered,
        vorticity_nonperiodic_staggered, vorticity_staggered,
        scalar_advection_diffusion_periodic_staggered,
        scalar_advection_diffusion_nonperiodic_staggered
    )
    MAC_OPERATORS_AVAILABLE = True
except ImportError:
    MAC_OPERATORS_AVAILABLE = False

# Constants
rho = 1.0  # Fluid density


def step_pure_profiled(self, u, v, p, dt, iteration):
    """Profile one step of the configured solver.

    It runs the same compiled step as the live solver (self.get_step_jit(), i.e. ns_step with the
    current StepConfig), so the timing and the result belong to the configuration that is selected.
    The first call includes the compile time (timing['compile_or_cache']).
    Returns (u, v, p, timing) with the times in seconds.
    """
    timing = {}
    t0 = time.perf_counter()
    step = self.get_step_jit()
    timing['compile_or_cache'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    u_new, v_new, p_new = step(u, v, self.mask, dt)
    jax.block_until_ready((u_new, v_new, p_new))
    timing['step'] = time.perf_counter() - t0
    timing['total'] = timing['compile_or_cache'] + timing['step']
    return u_new, v_new, p_new, timing


def step_for_visualization(self, compute_vorticity: bool = True, compute_divergence: bool = False, compute_drag_lift: bool = False, compute_diagnostics: bool = False):
    """
    Perform a single time step and return data for visualization.
    
    Args:
        compute_vorticity: Whether to compute vorticity field
        compute_divergence: Whether to compute divergence field
        compute_drag_lift: Whether to compute drag and lift (currently not implemented)
        compute_diagnostics: Whether to compute diagnostics (currently not implemented)
        
    Returns:
        u, v, vort, div (divergence may be None if not requested)
    """
    # Perform step using JIT-compiled step function
    u_new, v_new, p = self._step_jit(self.u, self.v, self.mask, self.dt)
    
    # Update velocity fields
    self.u_prev = jnp.copy(self.u)
    self.v_prev = jnp.copy(self.v)
    self.u = u_new
    self.v = v_new
    self.current_pressure = p
    self.iteration += 1
    
    # Compute vorticity for visualization
    if compute_vorticity:
        if self.sim_params.grid_type == 'mac' and MAC_OPERATORS_AVAILABLE:
            if self.sim_params.flow_type != 'taylor_green':  # walls: channel and cavity
                from solver.operators_mac import vorticity_nonperiodic_staggered
                vort = vorticity_nonperiodic_staggered(self.u, self.v, self.grid.dx, self.grid.dy)
            else:
                from solver.operators_mac import vorticity_staggered
                vort = vorticity_staggered(self.u, self.v, self.grid.dx, self.grid.dy)
        else:
            if self.sim_params.flow_type != 'taylor_green':  # walls: channel and cavity
                vort = vorticity_nonperiodic(self.u, self.v, self.grid.dx, self.grid.dy)
            else:
                vort = vorticity(self.u, self.v, self.grid.dx, self.grid.dy)
    else:
        vort = jnp.zeros_like(self.u)
    
    # Compute divergence for visualization (only if requested)
    if compute_divergence:
        if self.sim_params.grid_type == 'mac' and MAC_OPERATORS_AVAILABLE:
            if self.sim_params.flow_type == 'von_karman':
                from solver.operators_mac import divergence_nonperiodic_staggered
                div = divergence_nonperiodic_staggered(self.u, self.v, self.grid.dx, self.grid.dy)
            else:
                from solver.operators_mac import divergence_staggered
                div = divergence_staggered(self.u, self.v, self.grid.dx, self.grid.dy)
        else:
            if self.sim_params.flow_type == 'von_karman':
                div = divergence_nonperiodic(self.u, self.v, self.grid.dx, self.grid.dy)
            else:
                div = divergence(self.u, self.v, self.grid.dx, self.grid.dy)
    else:
        div = None
    
    return self.u, self.v, vort, div
