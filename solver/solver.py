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
    import inspect
    from .pure_functions import solver_step_kwargs  # noqa: F401  (documented entry point)
    accepted = set(inspect.signature(step_pure.__wrapped__ if hasattr(step_pure, '__wrapped__') else step_pure).parameters)
    kwargs = dict(params.get('step_kwargs', {}))
    kwargs.update({k: val for k, val in params.items() if k in accepted and k not in ('state', 'mask')})
    if 'sdf' not in kwargs:
        kwargs['sdf'] = None
    kwargs.setdefault('grid_type', initial_state.grid_type)
    for name in ('dx', 'dy', 'nu', 'U_inf'):
        if name not in kwargs:
            raise ValueError(f"differentiable_rollout: params needs '{name}' (or params['step_kwargs'])")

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
    
    # Compute lift coefficient from final state
    # Use existing force computation if available
    try:
        from .metrics import compute_forces_circulation
        chord = params.get('chord', 3.0)
        cl, cd = compute_forces_circulation(
            final_state.u, final_state.v, mask, 
            params.get('dx', 0.01), params.get('dy', 0.01),
            params.get('U_inf', 1.0), chord
        )
    except ImportError:
        # Fallback: simple momentum-based lift estimate
        u_avg = jnp.mean(final_state.u[mask == 1])
        cl = u_avg / params.get('U_inf', 1.0)  # Normalized lift estimate
    
    # Compute loss
    loss = (cl - target_cl)**2
    return loss


# Gradient computation for optimization
grad_design_loss = jax.grad(design_loss)
