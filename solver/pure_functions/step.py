"""
Pure step function for the Navier-Stokes solver.
This is a stateless, JIT-compilable function that performs one timestep on a SimState.
The numerical step is ns_step (solver/pure_functions/ns_step.py), the same function that
BaselineSolver uses, so a rollout of step_pure reproduces the live solver.
"""

import functools
import inspect
import warnings

import jax
import jax.numpy as jnp
from typing import Optional

from ..params import SimState
from ..operators import divergence, divergence_nonperiodic
from .dt_controller import update_dt_pure
from .ns_step import StepConfig, ns_step
from advection_schemes.convection import resolve_scheme


@jax.jit(static_argnames=['flow_type', 'advection_scheme', 'pressure_solver', 'les_model', 'limiter', 'use_les',
                          'v_cycles', 'fast_mode', 'grid_type', 'verbose', 'convection_scheme', 'stage_projection',
                          'slip_walls', 'nu_hyper_ratio', 'pressure_max_iter', 'pressure_tolerance', 'nn_architecture',
                          'nn_pressure_model', 'adaptive_dt'])
def _step_pure_jit(state: SimState, mask: jnp.ndarray, sdf: Optional[jnp.ndarray], dx: float, dy: float,
              nu: float, U_inf: float, use_les: bool = False,
              smagorinsky_constant: float = 0.1, weno_epsilon: float = 1e-6,
              eps: float = 0.01, adaptive_dt: bool = False,
              dt_min: float = 5e-4, dt_max: float = 0.01, target_div: float = 1e-4,
              Kp: float = 0.5, Ki: float = 0.05, Kd: float = 0.1,
              flow_type: str = 'von_karman',
              advection_scheme: str = 'rk3',
              pressure_solver: str = 'fft',
              les_model: str = 'smagorinsky',
              limiter: str = 'van_leer',
              v_cycles: int = 5,
              fast_mode: bool = False,
              brinkman_eta: float = 0.01,
              grid_type: Optional[str] = None,
              verbose: bool = False,
              nn_pressure_model=None,
              convection_scheme: str = 'tvd',
              stage_projection: bool = False,
              slip_walls: bool = False,
              nu_hyper_ratio: float = 0.0,
              pressure_max_iter: int = 1000,
              pressure_tolerance: float = 1e-6,
              nn_architecture: Optional[str] = None) -> SimState:
    """Pure JAX-compatible step function that accepts and returns SimState

    The defaults are the validated configuration of BaselineSolver (fft pressure, tvd convection,
    no-slip walls); the grid type comes from state.grid_type unless grid_type is given. Use solver_step_kwargs(solver) to get the arguments that reproduce
    a BaselineSolver exactly.

    Args:
        state: Current simulation state (u, v, p, dt, iteration, ...)
        mask: Domain mask (1=fluid, 0=solid)
        sdf: Signed distance function (collocated grid only; can be None)
        dx, dy: Grid spacing
        nu: Kinematic viscosity (may be traced)
        U_inf: Freestream velocity (may be traced)
        convection_scheme: 'upwind1', 'upwind2', 'central' or 'tvd' ('auto' is not allowed here:
            nu is traced, so resolve it with advection_schemes.convection.resolve_scheme first)
        adaptive_dt, dt_min, dt_max, target_div, Kp, Ki, Kd: PID control of dt from the divergence
        weno_epsilon, eps, advection_scheme, verbose: kept for backward compatibility (not used)
        Other arguments: as SimulationParams / StepConfig.
    Returns:
        Updated SimState
    """
    u, v, dt, iteration = state.u, state.v, state.dt, state.iteration
    if grid_type is None:
        grid_type = state.grid_type
    if state.grid_type != grid_type:
        raise ValueError(f"state.grid_type={state.grid_type!r} but grid_type={grid_type!r}")

    cfg = StepConfig(grid_type=grid_type, flow_type=flow_type, pressure_solver=pressure_solver,
                     pressure_max_iter=pressure_max_iter, pressure_tolerance=pressure_tolerance,
                     multigrid_v_cycles=v_cycles, use_les=use_les, les_model=les_model,
                     fast_mode=fast_mode, stage_projection=stage_projection, slip_walls=slip_walls,
                     nu_hyper_ratio=nu_hyper_ratio, convection_scheme=resolve_scheme(convection_scheme),
                     limiter=limiter, nn_architecture=nn_architecture)
    u_new, v_new, p = ns_step(u, v, mask, dt, cfg=cfg, nu=nu, U_inf=U_inf, dx=dx, dy=dy,
                              brinkman_eta=brinkman_eta, smagorinsky_constant=smagorinsky_constant,
                              sdf=sdf, nn_pressure_model=nn_pressure_model)

    # Adaptive timestep update if enabled
    if adaptive_dt:
        if grid_type == 'mac':
            from solver.operators_mac import divergence_nonperiodic_staggered, divergence_staggered
            if flow_type == 'von_karman' or flow_type == 'lid_driven_cavity':
                div_new = divergence_nonperiodic_staggered(u_new, v_new, dx, dy)
            else:
                div_new = divergence_staggered(u_new, v_new, dx, dy)
        else:
            if flow_type == 'von_karman' or flow_type == 'lid_driven_cavity':
                div_new = divergence_nonperiodic(u_new, v_new, dx, dy)
            else:
                div_new = divergence(u_new, v_new, dx, dy)
        # RMS divergence. The floor keeps the derivative finite at div = 0 (sqrt'(0) is infinite,
        # which gives NaN gradients through the dt controller from a divergence-free state).
        div_rms = jnp.sqrt(jnp.maximum(jnp.mean(div_new**2), 1e-30))
        eta_max = None
        if flow_type == 'von_karman':
            chi_max = jnp.max(1.0 - mask)
            eta_max = (1.0 / (2.0 * dt)) * chi_max
        # Lower dt_max for the cavity, low viscosity and high velocity (nu and U_inf may be traced)
        dt_max_adaptive = dt_max
        if flow_type == 'lid_driven_cavity':
            dt_max_adaptive = jnp.minimum(dt_max, 0.008)
        dt_max_adaptive = jnp.where(nu < 1e-4, jnp.minimum(dt_max_adaptive, 0.003),
                          jnp.where(nu < 1e-3, jnp.minimum(dt_max_adaptive, 0.005),
                          jnp.where(nu < 2e-3, jnp.minimum(dt_max_adaptive, 0.006), dt_max_adaptive)))
        dt_max_adaptive = jnp.where(U_inf > 5.0, 0.003, jnp.where(U_inf > 3.0, 0.005,
                                    jnp.where(U_inf > 1.5, 0.006, dt_max_adaptive)))
        dt_new, integral_new, error_new = update_dt_pure(
            dt, div_rms, state.integral, state.prev_error,
            target_div, Kp, Ki, Kd, dt_min, dt_max_adaptive, eta_max
        )
    else:
        dt_new = dt
        integral_new = state.integral
        error_new = state.prev_error

    return SimState(
        u=u_new, v=v_new, p=p, u_prev=u, v_prev=v,
        c=state.c, dt=dt_new, iteration=iteration + 1, grid_type=state.grid_type,
        integral=integral_new, prev_error=error_new
    )


@functools.wraps(_step_pure_jit)
def step_pure(*args, **kwargs) -> SimState:
    """step_pure (see _step_pure_jit for the arguments). Before the compiled step, this wrapper warns
    when multigrid is selected on an anisotropic grid with concrete dx and dy (with traced spacing
    there is no check): multigrid then converges slowly and the projection can leave divergence."""
    bound = inspect.signature(_step_pure_jit).bind_partial(*args, **kwargs).arguments
    if bound.get('pressure_solver', 'fft') == 'multigrid':
        dx, dy = bound.get('dx'), bound.get('dy')
        if not isinstance(dx, jax.core.Tracer) and not isinstance(dy, jax.core.Tracer) and dx and dy:
            aspect = float(dx) / float(dy)
            if not 0.5 <= aspect <= 2.0:
                warnings.warn(f"multigrid converges slowly on anisotropic grids (dx/dy = {aspect:.2f}); the "
                              f"projection can leave divergence. The fft solver is exact for any dx/dy",
                              RuntimeWarning, stacklevel=2)
    return _step_pure_jit(*args, **kwargs)


def solver_step_kwargs(solver) -> dict:
    """Keyword arguments for step_pure that reproduce BaselineSolver.get_step_jit() exactly
    (everything except state and mask)."""
    from ..simulation.step_handlers import _step_config, _step_values
    nn_model, nn_arch = getattr(solver, '_nn_pressure', (None, None))   # one snapshot of the pair
    cfg = _step_config(solver, nn_architecture=nn_arch)
    values = _step_values(solver)
    if values['inlet_ramp'] != 1.0:
        raise ValueError("step_pure has no inlet startup ramp; run the solver past startup_ramp_steps first")
    return dict(sdf=getattr(solver, 'sdf', None), dx=values['dx'], dy=values['dy'], nu=values['nu'],
                U_inf=values['U_inf'], brinkman_eta=values['brinkman_eta'],
                smagorinsky_constant=values['smagorinsky_constant'],
                flow_type=cfg.flow_type, pressure_solver=cfg.pressure_solver, les_model=cfg.les_model,
                limiter=cfg.limiter, use_les=cfg.use_les, v_cycles=cfg.multigrid_v_cycles,
                fast_mode=cfg.fast_mode, grid_type=cfg.grid_type, convection_scheme=cfg.convection_scheme,
                stage_projection=cfg.stage_projection, slip_walls=cfg.slip_walls,
                nu_hyper_ratio=cfg.nu_hyper_ratio, pressure_max_iter=cfg.pressure_max_iter,
                pressure_tolerance=cfg.pressure_tolerance, nn_architecture=cfg.nn_architecture,
                nn_pressure_model=nn_model)
