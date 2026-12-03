"""
Step handler methods for BaselineSolver.
Contains time-stepping logic for collocated and MAC grids.
"""

import jax
import jax.numpy as jnp
from typing import Tuple

# Import from local modules
from ..operators import (
    grad_x, grad_y, grad_x_nonperiodic, grad_y_nonperiodic,
    divergence, divergence_nonperiodic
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
        grad_x_nonperiodic_staggered, grad_y_nonperiodic_staggered
    )
    MAC_OPERATORS_AVAILABLE = True
except ImportError:
    MAC_OPERATORS_AVAILABLE = False


def _convection_args(self):
    """Advection-scheme keyword arguments for rk_step_unified / rk_step_unified_mac (static at trace time)."""
    from advection_schemes.convection import resolve_scheme
    scheme = resolve_scheme(getattr(self.sim_params, 'convection_scheme', 'upwind1'), float(self.flow.Re))
    limiter = getattr(self.sim_params, 'limiter', 'van_leer')
    return dict(convection_scheme=scheme, limiter=limiter)


def _step_collocated(self, u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single time step using projection method for collocated grid"""
    dx, dy = self.grid.dx, self.grid.dy
    
    # Compute SGS eddy viscosity (constant Smagorinsky for stability and performance)
    nu_total = self.flow.nu
    nu_sgs = None
    
    if self.sim_params.use_les:
        delta = (dx * dy) ** 0.5  # Filter width for LES
        if self.sim_params.les_model == 'dynamic_smagorinsky':
            nu_sgs, _ = dynamic_smagorinsky(u, v, dx, dy, delta)
        else:
            nu_sgs = constant_smagorinsky(u, v, dx, dy, delta, self.sim_params.smagorinsky_constant)
        nu_total = self.flow.nu + nu_sgs
    
    # Advection
    fast_mode = getattr(self.sim_params, 'fast_mode', False)
    brinkman_eta = self.sim_params.brinkman_eta if hasattr(self.sim_params, 'brinkman_eta') else 0.01
    advection_mask = mask  # Use mask for all flow types including LDC
    
    from advection_schemes.rk3_simple_new import rk_step_unified
    def project(u_star, v_star, h):
        """Pressure solve, correction u - h grad p and boundary conditions."""
        # Divergence
        if self.sim_params.flow_type == 'von_karman' or self.sim_params.flow_type == 'lid_driven_cavity':
            div_star = divergence_nonperiodic(u_star, v_star, dx, dy)
        else:
            div_star = divergence(u_star, v_star, dx, dy)

        rhs = div_star / h  # Proper scaling for projection method (h: step of this projection)

        # Pressure solve
        if self.sim_params.pressure_solver == 'nn' and self.nn_pressure_model is not None:
            # Use learned pressure operator
            # Check architecture and pass appropriate arguments
            if hasattr(self, 'nn_pressure_architecture') and self.nn_pressure_architecture in ['NonLinear', 'Advanced']:
                p = self.nn_pressure_model(rhs, mask, u=u_star, v=v_star)
            else:
                p = self.nn_pressure_model(rhs, mask)
        elif self.sim_params.pressure_solver == 'jacobi':
            # Use Jacobi solver
            p = poisson_jacobi(rhs, mask, dx, dy, max_iter=self.sim_params.pressure_max_iter, 
                              tolerance=self.sim_params.pressure_tolerance, flow_type=self.sim_params.flow_type)
        elif self.sim_params.pressure_solver == 'cg' and CG_PRESSURE_AVAILABLE:
            # Use Conjugate Gradient solver
            p = poisson_cg_solve(rhs, mask, dx, dy, maxiter=self.sim_params.pressure_max_iter, 
                                tol=self.sim_params.pressure_tolerance, flow_type=self.sim_params.flow_type)
        elif self.sim_params.pressure_solver == 'fft' and FFT_PRESSURE_AVAILABLE:
            # Direct DCT/FFT solve (exact, also with obstacles)
            p = poisson_fft_solve(rhs, mask, dx, dy, flow_type=self.sim_params.flow_type)
        else:
            # Use collocated pressure solver
            p = poisson_multigrid(rhs, mask, dx, dy, v_cycles=self.sim_params.multigrid_v_cycles, 
                                  flow_type=self.sim_params.flow_type)
    
        # Pressure correction
        if self.sim_params.flow_type == 'von_karman':
            dp_dx, dp_dy = grad_x_nonperiodic(p, dx), grad_y_nonperiodic(p, dy)
            # Apply corner smoothing to pressure gradient at inlet
            ny = p.shape[1]
            corner_smooth_width = 10
            dp_dx = dp_dx.at[0, :].set(0.0)  # No pressure gradient at inlet
            dp_dx = apply_corner_smooth_pressure_gradient(dp_dx, ny, corner_smooth_width)
        else:
            dp_dx, dp_dy = grad_x(p, dx), grad_y(p, dy)
    
        u_corr = u_star - h * dp_dx
        v_corr = v_star - h * dp_dy

        # Apply boundary conditions (Brinkman is now integrated into RHS computation)
        if self.sim_params.flow_type == 'von_karman':
            # Startup ramp - use cubic (smoothstep) for gentler initial ramp
            if self.iteration >= self.startup_ramp_steps:
                inlet_velocity = self.flow.U_inf
            else:
                t = self.iteration / self.startup_ramp_steps
                ramp_factor = 3 * t**2 - 2 * t**3  # Cubic smoothstep (zero derivative at endpoints)
                inlet_velocity = self.flow.U_inf * ramp_factor

            # Apply inlet BC (excluding corners - wall BC takes precedence)
            u_corr = u_corr.at[0, 1:-1].set(inlet_velocity)  # Inlet, excluding corners
            v_corr = v_corr.at[0, :].set(0.0)
            u_corr = u_corr.at[-1, :].set(u_corr.at[-2, :].get())
            v_corr = v_corr.at[-1, :].set(v_corr.at[-2, :].get())
            # Wall BCs (including corners)
            u_corr = u_corr.at[:, 0].set(0.0)  # Bottom wall (includes corner)
            u_corr = u_corr.at[:, -1].set(0.0)  # Top wall (includes corner)
            v_corr = v_corr.at[:, 0].set(0.0)
            v_corr = v_corr.at[:, -1].set(0.0)
        elif self.sim_params.flow_type == 'lid_driven_cavity':
            # Apply lid-driven cavity boundary conditions
            lid_velocity = self.flow.U_inf if hasattr(self.flow, 'U_inf') else 1.0
            # Top wall: moving lid
            u_corr = u_corr.at[:, -1].set(lid_velocity)
            v_corr = v_corr.at[:, -1].set(0.0)
            # Bottom wall: no-slip
            u_corr = u_corr.at[:, 0].set(0.0)
            v_corr = v_corr.at[:, 0].set(0.0)
            # Left wall: no-slip
            u_corr = u_corr.at[0, :].set(0.0)
            v_corr = v_corr.at[0, :].set(0.0)
            # Right wall: no-slip
            u_corr = u_corr.at[-1, :].set(0.0)
            v_corr = v_corr.at[-1, :].set(0.0)
        elif self.sim_params.flow_type == 'taylor_green':
            u_corr, v_corr = apply_taylor_green_boundary_conditions(u_corr, v_corr, self.flow.U_inf, 2*jnp.pi, self.grid.nx, self.grid.ny)
    
        # Hard mask zeroing: force velocities to zero inside solid (mask < 0.5)
        # This is needed because mask has smooth sigmoid transition, so multiplication doesn't fully zero
        u_corr = jnp.where(mask > 0.5, u_corr, 0.0)
        v_corr = jnp.where(mask > 0.5, v_corr, 0.0)
    
        return u_corr, v_corr, p

    stage_projection = getattr(self.sim_params, 'stage_projection', False)
    out = rk_step_unified(u, v, dt, nu_total, dx, dy, advection_mask, sdf=self.sdf, 
                                     U_inf=self.flow.U_inf, nu_sgs=nu_sgs, 
                                     nu_hyper_ratio=self.nu_hyper_ratio, 
                                     slip_walls=self.slip_walls, 
                                     fast_mode=fast_mode, 
                                     brinkman_eta=brinkman_eta,
                                     flow_type=self.sim_params.flow_type,
                                     **_convection_args(self),
                     projector=project if stage_projection else None)
    if stage_projection:
        # Every RK stage was projected; the kernel returns (u, v, p) of the last stage
        return out
    u_star, v_star = out
    return project(u_star, v_star, dt)


def _step_mac(self, u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single time step using projection method for MAC staggered grid"""
    dx, dy = self.grid.dx, self.grid.dy

    # Compute SGS eddy viscosity (constant Smagorinsky for stability and performance)
    nu_sgs_field = None

    if self.sim_params.use_les:
        delta = (dx * dy) ** 0.5  # Filter width for LES
        # Interpolate staggered velocities to cell centers for LES computation
        from solver.operators_mac import interpolate_to_cell_center
        u_center, v_center = interpolate_to_cell_center(u, v)
        if self.sim_params.les_model == 'dynamic_smagorinsky':
            nu_sgs_field, _ = dynamic_smagorinsky(u_center, v_center, dx, dy, delta)
        else:
            nu_sgs_field = constant_smagorinsky(u_center, v_center, dx, dy, delta, self.sim_params.smagorinsky_constant)
    
    # Advection
    fast_mode = getattr(self.sim_params, 'fast_mode', False)
    brinkman_eta = self.sim_params.brinkman_eta if hasattr(self.sim_params, 'brinkman_eta') else 0.01
    advection_mask = mask  # Use mask for all flow types including LDC

    stage_projection = getattr(self.sim_params, 'stage_projection', False)
    # With stage projection on the von Karman channel, every projection must see only the O(dt)
    # divergence of the stage. Thus the prescribed normal faces (inlet u, wall v) are set before the
    # solve and enter the constraint, and the tangential boundary values (u in the wall rows, v in the
    # inlet column) stay the projected unknowns: the wall and inlet conditions for them come from the
    # ghost values of the diffusion and advection stencils. Overwriting them after the projection
    # adds an O(1) divergence, which the next stage divides by h ~ dt (pressure ~ 1/dt).
    stage_bc = stage_projection and self.sim_params.flow_type == 'von_karman'
    if self.sim_params.flow_type == 'von_karman':
        # Startup ramp - use cubic (smoothstep) for gentler initial ramp
        if self.iteration >= self.startup_ramp_steps:
            inlet_velocity = self.flow.U_inf
        else:
            t_ramp = self.iteration / self.startup_ramp_steps
            inlet_velocity = self.flow.U_inf * (3 * t_ramp**2 - 2 * t_ramp**3)  # Cubic smoothstep

    def project(u_star, v_star, h):
        """Pressure solve, correction u - h grad p and boundary conditions."""
        if stage_bc:
            u_star = u_star.at[0, :].set(inlet_velocity)
            v_star = v_star.at[:, 0].set(0.0)
            v_star = v_star.at[:, -1].set(0.0)
        # Divergence
        if self.sim_params.flow_type == 'von_karman' or self.sim_params.flow_type == 'lid_driven_cavity':
            div_star = divergence_nonperiodic_staggered(u_star, v_star, dx, dy)
        else:
            div_star = divergence_staggered(u_star, v_star, dx, dy)

        rhs = div_star / h  # Proper scaling for projection method (h: step of this projection)
    
        # Pressure solve
        if self.sim_params.pressure_solver == 'nn' and self.nn_pressure_model is not None:
            # Use learned pressure operator
            # Check architecture and pass appropriate arguments
            if hasattr(self, 'nn_pressure_architecture') and self.nn_pressure_architecture in ['NonLinear', 'Advanced']:
                p = self.nn_pressure_model(rhs, mask, u=u_star, v=v_star)
            else:
                p = self.nn_pressure_model(rhs, mask)
        elif self.sim_params.pressure_solver == 'fft' and FFT_PRESSURE_AVAILABLE:
            # Direct DCT/FFT solve. On the MAC grid div(grad p) is the same 5-point
            # Laplacian, thus the interior cells become divergence-free to round-off
            # (the boundary updates below still change the boundary cells).
            p = poisson_fft_solve(rhs, mask, dx, dy, flow_type=self.sim_params.flow_type)
        else:
            p = poisson_multigrid_mac(rhs, mask, dx, dy, v_cycles=self.sim_params.multigrid_v_cycles,
                                      flow_type=self.sim_params.flow_type)

        # Pressure correction
        if self.sim_params.flow_type == 'von_karman' or self.sim_params.flow_type == 'lid_driven_cavity':
            dp_dx = grad_x_nonperiodic_staggered(p, dx)
            dp_dy = grad_y_nonperiodic_staggered(p, dy)
            # Apply corner smoothing to pressure gradient at inlet
            if self.sim_params.flow_type == 'von_karman':
                ny = p.shape[1]
                corner_smooth_width = 10
                dp_dx = dp_dx.at[0, :].set(0.0)  # No pressure gradient at inlet
                dp_dx = apply_corner_smooth_pressure_gradient(dp_dx, ny, corner_smooth_width)
        else:
            # Taylor-Green (periodic): the seam faces get the wrap-around gradient
            from solver.operators_mac import grad_x_periodic_staggered, grad_y_periodic_staggered
            dp_dx = grad_x_periodic_staggered(p, dx)
            dp_dy = grad_y_periodic_staggered(p, dy)
    
        u_corr = u_star - h * dp_dx
        v_corr = v_star - h * dp_dy

        # Apply boundary conditions (Brinkman is now integrated into RHS computation)
        if stage_bc:
            # Outlet: zero-gradient copy. It changes only the divergence of the last cell column,
            # where the pressure is the Dirichlet value p = 0 and the constraint does not apply.
            u_corr = u_corr.at[-1, :].set(u_corr[-2, :])
            v_corr = v_corr.at[-1, :].set(v_corr[-2, :])
        elif self.sim_params.flow_type == 'von_karman':
            # Apply inlet BC (excluding corners - wall BC takes precedence)
            u_corr = u_corr.at[0, 1:-1].set(inlet_velocity)  # Inlet, excluding corners
            v_corr = v_corr.at[0, :].set(0.0)
            u_corr = u_corr.at[-1, :].set(u_corr.at[-2, :].get())
            v_corr = v_corr.at[-1, :].set(v_corr.at[-2, :].get())
            # Wall BCs (including corners)
            u_corr = u_corr.at[:, 0].set(0.0)  # Bottom wall (includes corner)
            u_corr = u_corr.at[:, -1].set(0.0)  # Top wall (includes corner)
            v_corr = v_corr.at[:, 0].set(0.0)
            v_corr = v_corr.at[:, -1].set(0.0)
        elif self.sim_params.flow_type == 'lid_driven_cavity':
            # Apply lid-driven cavity boundary conditions
            lid_velocity = self.flow.U_inf if hasattr(self.flow, 'U_inf') else 1.0
            # Top wall: moving lid
            u_corr = u_corr.at[:, -1].set(lid_velocity)
            v_corr = v_corr.at[:, -1].set(0.0)
            # Bottom wall: no-slip
            u_corr = u_corr.at[:, 0].set(0.0)
            v_corr = v_corr.at[:, 0].set(0.0)
            # Left wall: no-slip
            u_corr = u_corr.at[0, :].set(0.0)
            v_corr = v_corr.at[0, :].set(0.0)
            # Right wall: no-slip
            u_corr = u_corr.at[-1, :].set(0.0)
            v_corr = v_corr.at[-1, :].set(0.0)
        elif self.sim_params.flow_type == 'taylor_green':
            # Periodic: keep the seam faces equal to the first faces
            u_corr = u_corr.at[-1, :].set(u_corr[0, :])
            v_corr = v_corr.at[:, -1].set(v_corr[:, 0])
    
        return u_corr, v_corr, p

    out = rk_step_unified_mac(u, v, dt, self.flow.nu, dx, dy, advection_mask,
                                         U_inf=self.flow.U_inf, nu_sgs=nu_sgs_field,
                                         nu_hyper_ratio=self.nu_hyper_ratio,
                                         slip_walls=self.slip_walls,
                                         fast_mode=fast_mode,
                                         brinkman_eta=brinkman_eta,
                                         flow_type=self.sim_params.flow_type,
                                         **_convection_args(self),
                     projector=project if stage_projection else None)
    if stage_projection:
        # Every RK stage was projected; the kernel returns (u, v, p) of the last stage
        return out
    u_star, v_star = out
    return project(u_star, v_star, dt)


def _step(self, u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single time step using projection method - delegates to grid-specific step function"""
    if self.sim_params.grid_type == 'mac' and MAC_ADVECTION_AVAILABLE and MAC_OPERATORS_AVAILABLE and MAC_PRESSURE_AVAILABLE:
        return self._step_mac(u, v, mask, dt)
    else:
        return self._step_collocated(u, v, mask, dt)


def get_step_jit(self):
    """Get cached JIT function"""
    fast_mode = getattr(self.sim_params, 'fast_mode', False)
    grid_type = self.sim_params.grid_type
    # _step reads these values at trace time, so they must be part of the key
    conv = _convection_args(self)
    key = (self.sim_params.advection_scheme, self.sim_params.pressure_solver,
           self.sim_params.pressure_max_iter, self.grid.nx, self.grid.ny,
           self.grid.dx, self.grid.dy, fast_mode, grid_type,
           float(self.flow.nu), float(self.flow.U_inf), conv['convection_scheme'], conv['limiter'],
           bool(getattr(self.sim_params, 'stage_projection', False)), bool(getattr(self, 'slip_walls', True)),
           float(getattr(self, 'nu_hyper_ratio', 0.0)),
           self.sim_params.flow_type, bool(self.sim_params.use_les), self.sim_params.les_model,
           float(self.sim_params.smagorinsky_constant), float(getattr(self.sim_params, 'brinkman_eta', 0.01)),
           int(self.sim_params.multigrid_v_cycles), float(self.sim_params.pressure_tolerance))
    
    if key not in self._jit_cache:
        if grid_type == 'mac' and self.sim_params.pressure_solver not in ('fft', 'multigrid', 'nn'):
            print(f"WARNING: the MAC grid has no '{self.sim_params.pressure_solver}' pressure solver; "
                  f"it uses multigrid (select fft or multigrid)")
        # A new function object per key: jax.jit caches traces by function, and the bound method
        # self._step compares equal for every key, so a new key must not share its trace cache.
        def step(u, v, mask, dt):
            return self._step(u, v, mask, dt)
        self._jit_cache[key] = jax.jit(step)
    
    return self._jit_cache[key]
