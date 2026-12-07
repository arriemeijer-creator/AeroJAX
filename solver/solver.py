"""
Main solver module - imports BaselineSolver from simulation submodule.
Standalone differentiable functions (differentiable_rollout, design_loss) remain here.
"""

import jax
import jax.numpy as jnp
from typing import Tuple

# Import from local modules
from .params import SimState, GridParams, FlowParams, GeometryParams, SimulationParams
from .pure_functions import step_pure, update_dt_pure, apply_corner_smooth_inlet, apply_corner_smooth_pressure_gradient

# Import BaselineSolver from simulation submodule
from .simulation import BaselineSolver

# Check availability of pressure solvers
try:
    from pressure_solvers.cg import poisson_cg_solve
    CG_PRESSURE_AVAILABLE = True
except ImportError:
    CG_PRESSURE_AVAILABLE = False

try:
    from pressure_solvers.FFT import poisson_fft_solve
    FFT_PRESSURE_AVAILABLE = True
except ImportError:
    FFT_PRESSURE_AVAILABLE = False

# Re-export for backward compatibility
__all__ = ['BaselineSolver', 'differentiable_rollout', 'design_loss', 'step_pure', 'update_dt_pure', 'CG_PRESSURE_AVAILABLE', 'FFT_PRESSURE_AVAILABLE']


def _resolve_step_kwargs(params: dict, initial_state: SimState) -> dict:
    """The step_pure arguments of a rollout: params['step_kwargs'], then the step_pure arguments in
    params, then the defaults of the earlier API. differentiable_rollout and design_loss use it, so
    they always see the same values."""
    import inspect
    accepted = set(inspect.signature(step_pure.__wrapped__ if hasattr(step_pure, '__wrapped__') else step_pure).parameters)
    kwargs = dict(params.get('step_kwargs', {}))
    kwargs.update({k: val for k, val in params.items() if k in accepted and k not in ('state', 'mask')})
    kwargs.setdefault('sdf', None)
    kwargs.setdefault('grid_type', initial_state.grid_type)
    # Defaults of the earlier API (prefer params['step_kwargs'] = solver_step_kwargs(solver))
    for name, default in (('dx', 0.01), ('dy', 0.01), ('nu', 0.003), ('U_inf', 2.0)):
        kwargs.setdefault(name, default)
    if kwargs.get('pressure_solver', 'fft') == 'multigrid':
        try:
            aspect = float(kwargs['dx']) / float(kwargs['dy'])
        except (TypeError, jax.errors.ConcretizationTypeError):
            aspect = 1.0   # traced spacing: no check
        if not 0.5 <= aspect <= 2.0:
            import warnings
            warnings.warn(f"multigrid converges slowly on anisotropic grids (dx/dy = {aspect:.2f}); the "
                          f"projection can leave divergence. The fft solver is exact for any dx/dy",
                          RuntimeWarning, stacklevel=3)
    return kwargs


def differentiable_rollout(initial_state: SimState, mask: jnp.ndarray, params: dict, num_steps: int = 200):
    """
    Differentiable rollout using step_pure for inverse design optimization.

    Args:
        initial_state: Starting simulation state (its grid_type must match the step's grid_type)
        mask: Domain mask (1=fluid, 0=solid)
        params: Dictionary of step_pure keyword arguments (design variables such as nu or U_inf may
            be traced). params['step_kwargs'] = solver_step_kwargs(solver) gives the exact
            configuration of a BaselineSolver; the other keys override it. Keys that are not
            step_pure arguments (e.g. 'chord') are ignored.
        num_steps: Number of timesteps to simulate

    Returns:
        final_state: Final simulation state
        history: (u, v) of every step
    """
    kwargs = _resolve_step_kwargs(params, initial_state)

    def step(state, _):
        new_state = step_pure(state, mask, **kwargs)
        return new_state, (new_state.u, new_state.v)

    # Run differentiable scan
    final_state, history = jax.lax.scan(step, initial_state, None, length=num_steps)
    return final_state, history


def design_loss(params: dict, initial_state: SimState, mask: jnp.ndarray, target_cl: float = 1.0):
    """
    Loss function for inverse design optimization.
    
    Args:
        params: Design parameters (e.g., airfoil shape parameters)
        initial_state: Starting simulation state
        mask: Domain mask
        target_cl: Target coefficient of lift
        
    Returns:
        loss: Mean squared error in coefficient of lift
    """
    # Run differentiable rollout
    final_state, _ = differentiable_rollout(initial_state, mask, params, num_steps=200)
    
    # Lift coefficient from the circulation of the final state (Kutta-Joukowski), with the
    # vorticity operator of the state's grid and the resolved step parameters
    from .metrics import compute_CL_circulation
    resolved = _resolve_step_kwargs(params, initial_state)
    dx, dy = resolved['dx'], resolved['dy']
    flow_type = resolved.get('flow_type', 'von_karman')
    if final_state.grid_type == 'mac':
        from .operators_mac import vorticity_staggered, vorticity_nonperiodic_staggered
        vort_fn = vorticity_staggered if flow_type == 'taylor_green' else vorticity_nonperiodic_staggered
    else:
        from .operators import vorticity, vorticity_nonperiodic
        vort_fn = vorticity if flow_type == 'taylor_green' else vorticity_nonperiodic
    vort = vort_fn(final_state.u, final_state.v, dx, dy)
    cl = compute_CL_circulation(vort, mask, dx, dy, resolved['U_inf'], params.get('chord', 1.0))

    # Compute loss
    loss = (cl - target_cl)**2
    return loss


# Gradient computation for optimization
grad_design_loss = jax.grad(design_loss)
