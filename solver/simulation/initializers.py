"""
Flow initialization methods for BaselineSolver.
"""

import jax.numpy as jnp


def _initialize_von_karman_flow(self):
    """Initialize von Karman flow with uniform velocity matching inlet"""
    if self.sim_params.grid_type == 'mac':
        # MAC staggered grid: u at (nx+1, ny), v at (nx, ny+1), p at (nx, ny)
        self.u = jnp.full((self.grid.nx + 1, self.grid.ny), self.flow.U_inf)
        self.v = jnp.zeros((self.grid.nx, self.grid.ny + 1))
    else:
        # Collocated grid
        self.u = jnp.full((self.grid.nx, self.grid.ny), self.flow.U_inf)
        self.v = jnp.zeros((self.grid.nx, self.grid.ny))

    # Reset pressure field to prevent divergence from old pressure state
    self.current_pressure = jnp.zeros((self.grid.nx, self.grid.ny))
    
    # Initialize scalar dye field (always cell-centered)
    self.c = jnp.zeros((self.grid.nx, self.grid.ny))
    
    # Initialize previous velocity fields
    self.u_prev = jnp.copy(self.u)
    self.v_prev = jnp.copy(self.v)

    self.startup_ramp_steps = 0  # Disabled - startup ramp was creating transients
    print(f"Startup: Inlet velocity ramp disabled (startup_ramp_steps={self.startup_ramp_steps}), grid_type={self.sim_params.grid_type}")


def _initialize_cavity_flow(self):
    """Initialize lid-driven cavity flow - simple approach like backup version"""
    lid_velocity = self.flow.U_inf if hasattr(self.flow, 'U_inf') else 1.0
    
    if self.sim_params.grid_type == 'mac':
        # MAC staggered grid: u at (nx+1, ny), v at (nx, ny+1)
        self.u = jnp.zeros((self.grid.nx + 1, self.grid.ny))
        self.v = jnp.zeros((self.grid.nx, self.grid.ny + 1))
        # Start from rest: the lid velocity enters through the ghost values of the step
        # (advection_schemes/rk3_mac.py), not through the top u row (half a cell below the lid)
    else:
        # Collocated grid: u and v at (nx, ny)
        self.u = jnp.zeros((self.grid.nx, self.grid.ny))
        self.v = jnp.zeros((self.grid.nx, self.grid.ny))
        # Apply lid boundary condition at top
        self.u = self.u.at[:, -1].set(lid_velocity)
    
    # Initialize scalar dye field (always cell-centered)
    self.c = jnp.zeros((self.grid.nx, self.grid.ny))
    
    # Initialize pressure field (always cell-centered)
    self.current_pressure = jnp.zeros((self.grid.nx, self.grid.ny))
    
    # Initialize previous velocity fields
    self.u_prev = jnp.copy(self.u)
    self.v_prev = jnp.copy(self.v)
    
    print(f"LDC initialized with Re={self.flow.Re}, lid velocity = {lid_velocity:.6f}, nu = {self.flow.nu:.6f}, grid_type={self.sim_params.grid_type}")


def _initialize_taylor_green_flow(self):
    """Initialize Taylor-Green vortex"""
    X, Y = self.grid.X, self.grid.Y
    if self.sim_params.grid_type == 'mac':
        # Periodic MAC grid: nx x ny cells of size dx = lx/nx, dy = ly/ny. u lives on the x-faces
        # x = i*dx (i = 0..nx, face nx is face 0 again) at y = (j+1/2)*dy; v on the y-faces.
        # The face velocities are differences of the stream function psi = sin(x) sin(y) at the cell
        # corners, thus the discrete divergence is zero also when dx != dy. The factor 1/sqrt(sx*sy)
        # (sx = sin(dx/2)/(dx/2)) makes the values equal to the exact face values when dx == dy.
        nx, ny, dx, dy = self.grid.nx, self.grid.ny, self.grid.dx, self.grid.dy
        x_f, y_f = jnp.arange(nx + 1) * dx, jnp.arange(ny + 1) * dy
        sx, sy = jnp.sin(dx / 2) / (dx / 2), jnp.sin(dy / 2) / (dy / 2)
        psi = self.flow.U_inf * jnp.sin(x_f)[:, None] * jnp.sin(y_f)[None, :] / jnp.sqrt(sx * sy)
        self.u = (psi[:, 1:] - psi[:, :-1]) / dy        # (nx+1, ny):  dpsi/dy
        self.v = -(psi[1:, :] - psi[:-1, :]) / dx       # (nx, ny+1): -dpsi/dx
    else:
        # Collocated grid
        self.u = self.flow.U_inf * jnp.sin(X) * jnp.cos(Y)
        self.v = -self.flow.U_inf * jnp.cos(X) * jnp.sin(Y)
    
    # Initialize scalar dye field (always cell-centered)
    self.c = jnp.zeros((self.grid.nx, self.grid.ny))
    
    # Initialize pressure field
    self.current_pressure = jnp.zeros((self.grid.nx, self.grid.ny))
    
    # Initialize previous velocity fields
    self.u_prev = jnp.copy(self.u)
    self.v_prev = jnp.copy(self.v)
    
    print(f"Taylor-Green initialized with grid_type={self.sim_params.grid_type}")
