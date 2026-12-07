"""
One Navier-Stokes time step (advection-diffusion RK stages + pressure projection) as a pure function.

This is the single implementation of the step. BaselineSolver._step (the GUI and the validation path),
step_pure (differentiable rollouts) and step_pure_profiled all call ns_step, so they cannot drift apart.

Static configuration (shapes, solver choices, boundary treatment) goes in the hashable StepConfig.
Physical values (nu, U_inf, dx, dy, brinkman_eta, smagorinsky_constant, inlet_ramp) are ordinary
arguments, so they can be traced (jax.grad, lax.scan) or baked in as Python floats.
"""

from dataclasses import dataclass, fields
from typing import Optional, Tuple

import jax.numpy as jnp

from ..operators import (
    grad_x, grad_y, grad_x_nonperiodic, grad_y_nonperiodic,
    divergence, divergence_nonperiodic
)
from ..les_models import dynamic_smagorinsky, constant_smagorinsky
from ..boundary_conditions import apply_taylor_green_boundary_conditions
from .corner_smoothing import apply_corner_smooth_pressure_gradient

try:
    from pressure_solvers.multigrid_solver_mac import poisson_multigrid_mac
    MAC_PRESSURE_AVAILABLE = True
except ImportError:
    MAC_PRESSURE_AVAILABLE = False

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

try:
    from pressure_solvers import poisson_multigrid, poisson_jacobi
except ImportError:
    poisson_multigrid = None
    poisson_jacobi = None

# The MAC kernel and operators are imported at first use (see _mac_modules): advection_schemes.rk3_mac
# imports solver.operators_mac, which initializes the solver package, which imports this module. An
# import at module level here can therefore run before rk3_mac is complete and fail for the process.
import importlib.util as _ilu
MAC_AVAILABLE = (MAC_PRESSURE_AVAILABLE and _ilu.find_spec('advection_schemes.rk3_mac') is not None
                 and _ilu.find_spec('solver.operators_mac') is not None)


MAC_PRESSURE_SOLVERS = ('fft', 'multigrid', 'nn')


def check_step_config(cfg: 'StepConfig') -> None:
    """Reject a configuration that the step cannot run as specified (no silent solver change)."""
    if cfg.grid_type == 'mac' and cfg.pressure_solver not in MAC_PRESSURE_SOLVERS:
        raise ValueError(f"The MAC grid has no '{cfg.pressure_solver}' pressure solver. "
                         f"Select fft or multigrid, or use the collocated grid.")


def _mac_modules():
    from advection_schemes import rk3_mac
    from solver import operators_mac
    return rk3_mac, operators_mac

from advection_schemes.rk3_simple_new import rk_step_unified


@dataclass(frozen=True)
class StepConfig:
    """Static (trace-time) configuration of one step. It is hashable, so it can be a jit static
    argument and a cache key. convection_scheme must be resolved ('auto' is not allowed)."""
    grid_type: str = 'mac'
    flow_type: str = 'von_karman'
    pressure_solver: str = 'fft'
    pressure_max_iter: int = 1000
    pressure_tolerance: float = 1e-6
    multigrid_v_cycles: int = 5
    use_les: bool = False
    les_model: str = 'smagorinsky'
    fast_mode: bool = False
    stage_projection: bool = False
    slip_walls: bool = False
    nu_hyper_ratio: float = 0.0
    convection_scheme: str = 'tvd'
    limiter: str = 'van_leer'
    nn_architecture: Optional[str] = None

    def __post_init__(self):
        if self.convection_scheme == 'auto':
            raise ValueError("StepConfig.convection_scheme must be resolved: use "
                             "advection_schemes.convection.resolve_scheme('auto', Re)")

    def replace(self, **changes):
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.update(changes)
        return StepConfig(**values)


def ns_step(u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt, *, cfg: StepConfig,
            nu, U_inf, dx, dy, brinkman_eta=0.01, smagorinsky_constant=0.1, inlet_ramp=1.0,
            sdf: Optional[jnp.ndarray] = None,
            nn_pressure_model=None) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One time step. Returns (u, v, p); p is the pressure of the whole step.

    inlet_ramp: factor on U_inf for the von Karman inlet (startup ramp; 1.0 = no ramp).
    """
    check_step_config(cfg)
    if cfg.grid_type == 'mac':
        if not MAC_AVAILABLE:
            raise RuntimeError("grid_type='mac' needs advection_schemes.rk3_mac and the MAC pressure solvers")
        return _step_mac(u, v, mask, dt, cfg, nu, U_inf, dx, dy, brinkman_eta, smagorinsky_constant,
                         inlet_ramp, nn_pressure_model)
    return _step_collocated(u, v, mask, dt, cfg, nu, U_inf, dx, dy, brinkman_eta, smagorinsky_constant,
                            inlet_ramp, sdf, nn_pressure_model)


def _nn_pressure(nn_pressure_model, cfg, rhs, mask, u_star, v_star):
    # Check architecture and pass appropriate arguments
    if cfg.nn_architecture in ('NonLinear', 'Advanced'):
        return nn_pressure_model(rhs, mask, u=u_star, v=v_star)
    return nn_pressure_model(rhs, mask)


def _step_collocated(u, v, mask, dt, cfg, nu, U_inf, dx, dy, brinkman_eta, smagorinsky_constant,
                     inlet_ramp, sdf, nn_pressure_model):
    """Single time step using projection method for collocated grid"""
    flow_type = cfg.flow_type

    # Compute SGS eddy viscosity (the RK kernel adds nu_sgs to the molecular nu)
    nu_sgs = None
    if cfg.use_les:
        delta = (dx * dy) ** 0.5  # Filter width for LES
        if cfg.les_model == 'dynamic_smagorinsky':
            nu_sgs, _ = dynamic_smagorinsky(u, v, dx, dy, delta)
        else:
            nu_sgs = constant_smagorinsky(u, v, dx, dy, delta, smagorinsky_constant)

    def project(u_star, v_star, h):
        """Pressure solve, correction u - h grad p and boundary conditions."""
        # Divergence
        if flow_type == 'von_karman' or flow_type == 'lid_driven_cavity':
            div_star = divergence_nonperiodic(u_star, v_star, dx, dy)
        else:
            div_star = divergence(u_star, v_star, dx, dy)

        rhs = div_star / h  # Proper scaling for projection method (h: step of this projection)

        # Pressure solve
        if cfg.pressure_solver == 'nn' and nn_pressure_model is not None:
            p = _nn_pressure(nn_pressure_model, cfg, rhs, mask, u_star, v_star)
        elif cfg.pressure_solver == 'jacobi':
            p = poisson_jacobi(rhs, mask, dx, dy, max_iter=cfg.pressure_max_iter,
                               tolerance=cfg.pressure_tolerance, flow_type=flow_type)
        elif cfg.pressure_solver == 'cg' and CG_PRESSURE_AVAILABLE:
            p = poisson_cg_solve(rhs, mask, dx, dy, maxiter=cfg.pressure_max_iter,
                                 tol=cfg.pressure_tolerance, flow_type=flow_type)
        elif cfg.pressure_solver == 'fft' and FFT_PRESSURE_AVAILABLE:
            # Direct DCT/FFT solve (exact, also with obstacles)
            p = poisson_fft_solve(rhs, mask, dx, dy, flow_type=flow_type)
        else:
            p = poisson_multigrid(rhs, mask, dx, dy, v_cycles=cfg.multigrid_v_cycles,
                                  tolerance=cfg.pressure_tolerance, flow_type=flow_type)

        # Pressure correction
        if flow_type == 'von_karman':
            dp_dx, dp_dy = grad_x_nonperiodic(p, dx), grad_y_nonperiodic(p, dy)
            # Apply corner smoothing to pressure gradient at inlet
            ny = p.shape[1]
            dp_dx = dp_dx.at[0, :].set(0.0)  # No pressure gradient at inlet
            dp_dx = apply_corner_smooth_pressure_gradient(dp_dx, ny, 10)
        else:
            dp_dx, dp_dy = grad_x(p, dx), grad_y(p, dy)

        u_corr = u_star - h * dp_dx
        v_corr = v_star - h * dp_dy

        # Apply boundary conditions (Brinkman is integrated into the RHS computation)
        if flow_type == 'von_karman':
            inlet_velocity = U_inf * inlet_ramp
            # Apply inlet BC (excluding corners - wall BC takes precedence)
            u_corr = u_corr.at[0, 1:-1].set(inlet_velocity)
            v_corr = v_corr.at[0, :].set(0.0)
            u_corr = u_corr.at[-1, :].set(u_corr.at[-2, :].get())
            v_corr = v_corr.at[-1, :].set(v_corr.at[-2, :].get())
            # Wall BCs (including corners)
            u_corr = u_corr.at[:, 0].set(0.0)
            u_corr = u_corr.at[:, -1].set(0.0)
            v_corr = v_corr.at[:, 0].set(0.0)
            v_corr = v_corr.at[:, -1].set(0.0)
        elif flow_type == 'lid_driven_cavity':
            # Top wall: moving lid; other walls: no-slip
            u_corr = u_corr.at[:, -1].set(U_inf)
            v_corr = v_corr.at[:, -1].set(0.0)
            u_corr = u_corr.at[:, 0].set(0.0)
            v_corr = v_corr.at[:, 0].set(0.0)
            u_corr = u_corr.at[0, :].set(0.0)
            v_corr = v_corr.at[0, :].set(0.0)
            u_corr = u_corr.at[-1, :].set(0.0)
            v_corr = v_corr.at[-1, :].set(0.0)
        elif flow_type == 'taylor_green':
            u_corr, v_corr = apply_taylor_green_boundary_conditions(u_corr, v_corr, U_inf, 2*jnp.pi,
                                                                    u.shape[0], u.shape[1])

        # Hard mask zeroing: force velocities to zero inside solid (mask < 0.5)
        # This is needed because mask has smooth sigmoid transition, so multiplication doesn't fully zero
        u_corr = jnp.where(mask > 0.5, u_corr, 0.0)
        v_corr = jnp.where(mask > 0.5, v_corr, 0.0)

        return u_corr, v_corr, p

    out = rk_step_unified(u, v, dt, nu, dx, dy, mask, sdf=sdf,
                          U_inf=U_inf, nu_sgs=nu_sgs,
                          nu_hyper_ratio=cfg.nu_hyper_ratio,
                          slip_walls=cfg.slip_walls,
                          fast_mode=cfg.fast_mode,
                          brinkman_eta=brinkman_eta,
                          flow_type=flow_type,
                          convection_scheme=cfg.convection_scheme, limiter=cfg.limiter,
                          projector=project if cfg.stage_projection else None)
    if cfg.stage_projection:
        # Every RK stage was projected; the kernel returns (u, v, p) with the step pressure
        return out
    u_star, v_star = out
    return project(u_star, v_star, dt)


def _step_mac(u, v, mask, dt, cfg, nu, U_inf, dx, dy, brinkman_eta, smagorinsky_constant,
              inlet_ramp, nn_pressure_model):
    """Single time step using projection method for MAC staggered grid"""
    flow_type = cfg.flow_type
    rk3_mac, ops = _mac_modules()
    rk_step_unified_mac = rk3_mac.rk_step_unified_mac
    interpolate_to_cell_center = ops.interpolate_to_cell_center
    divergence_staggered, divergence_nonperiodic_staggered = ops.divergence_staggered, ops.divergence_nonperiodic_staggered
    grad_x_nonperiodic_staggered, grad_y_nonperiodic_staggered = ops.grad_x_nonperiodic_staggered, ops.grad_y_nonperiodic_staggered
    grad_x_periodic_staggered, grad_y_periodic_staggered = ops.grad_x_periodic_staggered, ops.grad_y_periodic_staggered

    # Compute SGS eddy viscosity
    nu_sgs_field = None
    if cfg.use_les:
        delta = (dx * dy) ** 0.5  # Filter width for LES
        # Interpolate staggered velocities to cell centers for LES computation
        u_center, v_center = interpolate_to_cell_center(u, v)
        if cfg.les_model == 'dynamic_smagorinsky':
            nu_sgs_field, _ = dynamic_smagorinsky(u_center, v_center, dx, dy, delta)
        else:
            nu_sgs_field = constant_smagorinsky(u_center, v_center, dx, dy, delta, smagorinsky_constant)

    # von Karman channel: the prescribed normal faces (inlet u, wall v) are set before the solve and
    # enter the constraint. The tangential boundary values (u in the wall rows, v in the inlet column)
    # stay the projected unknowns: their wall and inlet conditions come from the ghost values of the
    # diffusion and advection stencils (advection_schemes/rk3_mac.py). Overwriting them after the
    # projection adds an O(1) divergence (with stage projection, the next stage divides it by
    # h ~ dt, which gives a pressure ~ 1/dt).
    channel_bc = flow_type == 'von_karman'
    # Lid-driven cavity: the same idea; all four normal faces are zero, the lid enters through the
    # ghost values in the kernel (advection_schemes/rk3_mac.py), and nothing is overwritten after
    # the correction.
    cavity_bc = flow_type == 'lid_driven_cavity'
    inlet_velocity = U_inf * inlet_ramp

    def project(u_star, v_star, h):
        """Pressure solve, correction u - h grad p and boundary conditions."""
        if channel_bc:
            u_star = u_star.at[0, :].set(inlet_velocity)
            v_star = v_star.at[:, 0].set(0.0)
            v_star = v_star.at[:, -1].set(0.0)
        elif cavity_bc:
            u_star = u_star.at[0, :].set(0.0)
            u_star = u_star.at[-1, :].set(0.0)
            v_star = v_star.at[:, 0].set(0.0)
            v_star = v_star.at[:, -1].set(0.0)
        # Divergence
        if flow_type == 'von_karman' or flow_type == 'lid_driven_cavity':
            div_star = divergence_nonperiodic_staggered(u_star, v_star, dx, dy)
        else:
            div_star = divergence_staggered(u_star, v_star, dx, dy)

        rhs = div_star / h  # Proper scaling for projection method (h: step of this projection)

        # Pressure solve
        if cfg.pressure_solver == 'nn' and nn_pressure_model is not None:
            p = _nn_pressure(nn_pressure_model, cfg, rhs, mask, u_star, v_star)
        elif cfg.pressure_solver == 'fft' and FFT_PRESSURE_AVAILABLE:
            # Direct DCT/FFT solve. On the MAC grid div(grad p) is the same 5-point
            # Laplacian, thus the cells become divergence-free to round-off.
            p = poisson_fft_solve(rhs, mask, dx, dy, flow_type=flow_type)
        else:
            p = poisson_multigrid_mac(rhs, mask, dx, dy, v_cycles=cfg.multigrid_v_cycles,
                                  tolerance=cfg.pressure_tolerance, flow_type=flow_type)

        # Pressure correction
        if flow_type == 'von_karman' or flow_type == 'lid_driven_cavity':
            # Edge padding: zero gradient on the boundary faces (they keep their prescribed values)
            dp_dx = grad_x_nonperiodic_staggered(p, dx)
            dp_dy = grad_y_nonperiodic_staggered(p, dy)
        else:
            # Taylor-Green (periodic): the seam faces get the wrap-around gradient
            dp_dx = grad_x_periodic_staggered(p, dx)
            dp_dy = grad_y_periodic_staggered(p, dy)

        u_corr = u_star - h * dp_dx
        v_corr = v_star - h * dp_dy

        if channel_bc:
            # Outlet: zero-gradient copy. It changes only the divergence of the last cell column,
            # where the pressure is the Dirichlet value p = 0 and the constraint does not apply.
            # An outlet u from discrete continuity removes that divergence, but it lets reverse flow
            # grow at the outlet: the stage projection then fails at Re 1e4 and 1e5 (cylinder, N20).
            u_corr = u_corr.at[-1, :].set(u_corr[-2, :])
            v_corr = v_corr.at[-1, :].set(v_corr[-2, :])
        elif flow_type == 'taylor_green':
            # Periodic: keep the seam faces equal to the first faces
            u_corr = u_corr.at[-1, :].set(u_corr[0, :])
            v_corr = v_corr.at[:, -1].set(v_corr[:, 0])

        return u_corr, v_corr, p

    out = rk_step_unified_mac(u, v, dt, nu, dx, dy, mask,
                              U_inf=U_inf, nu_sgs=nu_sgs_field,
                              nu_hyper_ratio=cfg.nu_hyper_ratio,
                              slip_walls=cfg.slip_walls,
                              fast_mode=cfg.fast_mode,
                              brinkman_eta=brinkman_eta,
                              flow_type=flow_type,
                              convection_scheme=cfg.convection_scheme, limiter=cfg.limiter,
                              projector=project if cfg.stage_projection else None)
    if cfg.stage_projection:
        # Every RK stage was projected; the kernel returns (u, v, p) with the step pressure
        return out
    u_star, v_star = out
    return project(u_star, v_star, dt)
