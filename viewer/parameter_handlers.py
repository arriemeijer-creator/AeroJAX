"""
Parameter update handlers for the CFD viewer.
Handles updates to simulation parameters like Reynolds number, grid resolution,
advection schemes, pressure solvers, LES settings, and timesteps.
"""

import jax
import jax.numpy as jnp
import gc
import logging
from typing import Optional

from solver import GridParams
from solver.params import SimState
from viewer.state import store, set_reynolds_number, set_u_inf, set_nu

logger = logging.getLogger(__name__)


class ParameterHandlers:
    """Mixin class providing parameter update methods for the viewer."""
    
    def update_reynolds_number(self) -> None:
        """Apply new flow parameters using constraint resolution."""
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        # Store new values before reset
        new_U = self.control_panel.u_input.value()
        new_nu = self.control_panel.nu_input.value()
        new_Re = self.control_panel.re_input.value()
        lock_U = self.control_panel.lock_u_cb.isChecked()
        lock_nu = self.control_panel.lock_nu_cb.isChecked()
        lock_Re = self.control_panel.lock_re_cb.isChecked()
        
        # Store current LES settings to preserve them
        current_use_les = self.solver.sim_params.use_les
        current_les_model = self.solver.sim_params.les_model

        try:
            # Update constraint locks
            self.solver.flow.constraints.lock_U = lock_U
            self.solver.flow.constraints.lock_nu = lock_nu
            self.solver.flow.constraints.lock_Re = lock_Re

            # Apply stored new values from UI
            logger.info(f"UI values: U={new_U}, nu={new_nu}, Re={new_Re}")

            # Compute characteristic length
            if self.solver.sim_params.obstacle_type == 'naca_airfoil':
                L = self.solver.sim_params.naca_chord
            else:
                L = 2.0 * self.solver.geom.radius

            # Compute derived value based on which parameter is unlocked
            # If exactly 2 are locked, derive the third
            # If 1 is locked, derive the other 2 from the locked one and user input
            locked_count = sum([lock_U, lock_nu, lock_Re])
            if locked_count == 2:
                if not lock_U:
                    new_U = new_nu * new_Re / L
                    self.control_panel.u_input.setValue(float(new_U))
                elif not lock_nu:
                    new_nu = new_U * L / new_Re
                    self.control_panel.nu_input.setValue(float(new_nu))
                elif not lock_Re:
                    new_Re = new_U * L / new_nu
                    self.control_panel.re_input.setValue(float(new_Re))
            elif locked_count == 1:
                if lock_U:
                    # U is locked, derive ν and Re from U
                    # Use user's Re input to compute ν
                    new_nu = new_U * L / new_Re
                    self.control_panel.nu_input.setValue(float(new_nu))
                elif lock_nu:
                    # ν is locked, derive U and Re from ν
                    # Use user's Re input to compute U
                    new_U = new_nu * new_Re / L
                    self.control_panel.u_input.setValue(float(new_U))
                elif lock_Re:
                    # Re is locked, derive U and ν from Re
                    # Use user's U input to compute ν
                    new_nu = new_U * L / new_Re
                    self.control_panel.nu_input.setValue(float(new_nu))

            # Warn about high velocities that may cause instability
            if new_U > 5.0:
                logger.warning(f"High inlet velocity U={new_U:.2f} m/s may cause numerical instability.")
                logger.info(f"Consider using a smaller timestep or reducing velocity. Current grid dx={self.solver.grid.dx:.4f} m")
                logger.info(f"Recommended CFL-based dt for U={new_U:.2f} m/s: ~{0.2 * self.solver.grid.dx / new_U:.6f} s")

            # Dispatch Redux actions to update store state (Redux is now single source of truth)
            store.dispatch(set_reynolds_number(new_Re))
            store.dispatch(set_u_inf(new_U))
            store.dispatch(set_nu(new_nu))
            
            # Update vorticity plot title with new parameters
            if hasattr(self, 'flow_viz'):
                naca = self.solver.sim_params.naca_airfoil if hasattr(self.solver.sim_params, 'naca_airfoil') else 'N/A'
                aoa = self.solver.sim_params.naca_angle if hasattr(self.solver.sim_params, 'naca_angle') else 0.0
                self.flow_viz.update_vorticity_title(new_Re, new_U, naca, aoa)

            # Recompute eps_multiplier based on new Re if auto_eps_multiplier is enabled
            if self.solver.sim_params.auto_eps_multiplier:
                from solver.params import compute_eps_multiplier
                self.solver.sim_params.eps_multiplier = compute_eps_multiplier(new_Re)
                self.solver.sim_params.eps = self.solver.sim_params.eps_multiplier * self.solver.grid.dx
                logger.info(f"Auto-updated eps_multiplier = {self.solver.sim_params.eps_multiplier} from Re = {new_Re:.1f}")

                # Recompute mask with new epsilon
                self.solver.mask = self.solver._compute_mask()
                logger.info(f"Recomputed mask with new ε = {self.solver.sim_params.eps:.4f}")

            # Recalculate dt based on new velocity for stability
            # Use Re-dependent parameters from params.py instead of hardcoded values
            from solver.params import get_re_parameters
            re_params = get_re_parameters(new_Re, self.solver.grid.nx)
            cfl_target = re_params['cfl_target']
            dt_max = re_params['dt_max']

            dx = self.solver.grid.dx
            dy = self.solver.grid.dy
            dt_cfl = cfl_target * min(dx, dy) / (new_U + 1e-8)
            dt_diffusion = 0.25 * min(dx**2, dy**2) / new_nu

            self.solver.dt = min(dt_cfl, dt_diffusion, dt_max)
            self.solver.dt = max(self.solver.dt, self.solver.sim_params.dt_min)
            logger.info(f"Recalculated dt for U={new_U:.2f} m/s: dt={self.solver.dt:.6f} (CFL={cfl_target}, Re={new_Re:.0f})")

            # Update GUI to show the derived parameter (not the locked ones)
            if not self.solver.flow.constraints.lock_U:
                self.control_panel.u_input.setValue(self.solver.flow.U_inf)
            if not self.solver.flow.constraints.lock_nu:
                self.control_panel.nu_input.setValue(self.solver.flow.nu)
            if not self.solver.flow.constraints.lock_Re:
                self.control_panel.re_input.setValue(int(self.solver.flow.Re))

            # Restore LES settings that were preserved
            self.solver.sim_params.use_les = current_use_les
            self.solver.sim_params.les_model = current_les_model
            self.solver.sim_params.dynamic_smagorinsky = (current_les_model == "dynamic_smagorinsky")

            # Update solver flow parameters BEFORE reinitializing
            self.solver.flow.U_inf = new_U
            self.solver.flow.nu = new_nu
            self.solver.flow.Re = new_Re
            self.solver.flow.L_char = L

            # Select the compiled step after the flow update: the step uses nu, U and the
            # Re-dependent convection scheme as trace-time constants
            self.solver._step_jit = self.solver.get_step_jit()

            # Suggest grid refinement for high Re
            if new_Re > 15000 and self.solver.grid.nx < 1024:
                logger.warning(f"Re={new_Re:.0f} on {self.solver.grid.nx}×{self.solver.grid.ny} grid may be unstable.")
                logger.info(f"Suggested grid: {min(2048, self.solver.grid.nx*2)}×{min(768, self.solver.grid.ny*2)}")

            # Reinitialize flow state with new parameters (only for Navier-Stokes solver)
            if hasattr(self.solver, '_initialize_von_karman_flow'):
                if self.solver.sim_params.flow_type == 'von_karman':
                    self.solver._initialize_von_karman_flow()
                elif self.solver.sim_params.flow_type == 'lid_driven_cavity':
                    self.solver._initialize_cavity_flow()
                elif self.solver.sim_params.flow_type == 'taylor_green':
                    self.solver._initialize_taylor_green_flow()

            # Preserve user-specified dt - do not recalculate when updating Re
            # The dt is set during solver initialization and should remain constant

            self.solver.iteration = 0
            
            logger.info("Flow parameters applied")
            logger.info(f"  Constraints: U={self.solver.flow.constraints.lock_U}, nu={self.solver.flow.constraints.lock_nu}, Re={self.solver.flow.constraints.lock_Re}")
            logger.info(f"  Resolved: U={self.solver.flow.U_inf:.3f}, nu={self.solver.flow.nu:.6f}, Re={self.solver.flow.Re:.1f}, L={self.solver.flow.L_char:.3f}")
            
            # Update spinboxes with resolved values
            self.control_panel.u_input.setValue(self.solver.flow.U_inf)
            self.control_panel.nu_input.setValue(self.solver.flow.nu)
            self.control_panel.re_input.setValue(int(self.solver.flow.Re))
            
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
            
        except Exception as e:
            logger.error(f"Error updating flow parameters: {e}")
            import traceback
            traceback.print_exc()
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def on_lock_u_changed(self, state) -> None:
        """Handle U lock checkbox change."""
        # Lock validation removed - allow any number of locks
        pass

    def on_lock_nu_changed(self, state) -> None:
        """Handle nu lock checkbox change."""
        # Lock validation removed - allow any number of locks
        pass

    def on_lock_re_changed(self, state) -> None:
        """Handle Re lock checkbox change."""
        # Lock validation removed - allow any number of locks
        pass
    
    def update_precision(self) -> None:
        """Update JAX precision setting and restart application."""
        precision = self.control_panel.precision_combo.currentText()
        
        # Map precision to JAX config
        enable_x64 = (precision == "float64")
        
        # Modify the JAX config in solver/config.py
        try:
            import os
            import sys
            config_file = os.path.join(os.path.dirname(__file__), "..", "solver", "config.py")
            
            # Read the file with UTF-8 encoding
            with open(config_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Replace the jax_enable_x64 line (handle both True/False cases)
            import re
            pattern = r"jax\.config\.update\('jax_enable_x64', (True|False)\)"
            new_config = f"jax.config.update('jax_enable_x64', {enable_x64})"
            
            if re.search(pattern, content):
                content = re.sub(pattern, new_config, content)
                
                # Write back with UTF-8 encoding
                with open(config_file, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                logger.info(f"Precision changed to {precision}")
                logger.info("JAX config updated")
                logger.info("Restarting application...")
                
                # Clean up and restart
                self.close()
                
                # Restart the application
                import subprocess
                subprocess.Popen([sys.executable] + sys.argv)
                
            else:
                logger.warning(f"Could not find JAX config line in {config_file}")
                logger.warning("Please manually change: jax.config.update('jax_enable_x64', {enable_x64})")
                
        except Exception as e:
            logger.error(f"Error updating precision: {e}")
            logger.error("Please manually change in solver/config.py:")
            logger.error(f"  jax.config.update('jax_enable_x64', {enable_x64})")
    
    def update_grid_type(self) -> None:
        """Change the grid type between collocated and MAC staggered."""
        new_grid_type = self.control_panel.grid_type_combo.currentData()
        current_grid_type = self.solver.sim_params.grid_type
        
        if new_grid_type == current_grid_type:
            logger.info(f"Grid type already set to {new_grid_type}")
            return
        
        logger.info(f"Changing grid type from {current_grid_type} to {new_grid_type}")

        # The MAC grid has only the fft and multigrid solvers (and nn)
        from solver.pure_functions.ns_step import MAC_PRESSURE_SOLVERS
        if new_grid_type == 'mac' and self.solver.sim_params.pressure_solver not in MAC_PRESSURE_SOLVERS:
            logger.info(f"The MAC grid has no '{self.solver.sim_params.pressure_solver}' pressure solver: using fft")
            self.solver.sim_params.pressure_solver = 'fft'
            self.control_panel.pressure_solver_combo.setCurrentText('fft')
        
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        try:
            # Clear ALL JAX caches before grid type change
            jax.clear_caches()
            
            # Clear existing JIT compilations
            if hasattr(self.solver, '_step_jit'):
                delattr(self.solver, '_step_jit')
            
            # Clear ALL arrays including mask and scalar field to prevent shape mismatches
            if hasattr(self.solver, 'u'):
                delattr(self.solver, 'u')
            if hasattr(self.solver, 'v'):
                delattr(self.solver, 'v')
            if hasattr(self.solver, 'u_prev'):
                delattr(self.solver, 'u_prev')
            if hasattr(self.solver, 'v_prev'):
                delattr(self.solver, 'v_prev')
            if hasattr(self.solver, 'mask'):
                delattr(self.solver, 'mask')
            if hasattr(self.solver, 'current_pressure'):
                delattr(self.solver, 'current_pressure')
            if hasattr(self.solver, 'c'):
                delattr(self.solver, 'c')
            
            # Clear JIT cache
            if hasattr(self.solver, '_jit_cache'):
                self.solver._jit_cache = {}
            
            # Force garbage collection
            gc.collect()
            for _ in range(3):
                gc.collect()
            
            # Update grid type in simulation parameters
            self.solver.sim_params.grid_type = new_grid_type
            
            # Recompute mask for new grid type
            self.solver.mask = self.solver._compute_mask()
            
            # Reinitialize flow based on new grid type (only if arrays were deleted)
            # Use current grid dimensions to avoid reverting to wrong dimensions
            if not hasattr(self.solver, 'u') or not hasattr(self.solver, 'v'):
                # Save current grid dimensions
                current_nx = self.solver.grid.nx
                current_ny = self.solver.grid.ny
                current_lx = self.solver.grid.lx
                current_ly = self.solver.grid.ly
                
                if hasattr(self.solver, '_initialize_cavity_flow'):
                    if self.solver.sim_params.flow_type == 'lid_driven_cavity':
                        self.solver._initialize_cavity_flow()
                    elif self.solver.sim_params.flow_type == 'taylor_green':
                        self.solver._initialize_taylor_green_flow()
                    else:
                        self.solver._initialize_von_karman_flow()
                else:
                    # LBM solver uses apply_flow_type instead
                    if hasattr(self.solver, 'apply_flow_type'):
                        self.solver.apply_flow_type(self.solver.sim_params.flow_type)
                
                # Restore grid dimensions if they changed during initialization
                if self.solver.grid.nx != current_nx or self.solver.grid.ny != current_ny:
                    logger.warning(f"Grid dimensions changed during grid type change, restoring to {current_nx}x{current_ny}")
                    self.solver.grid.nx = current_nx
                    self.solver.grid.ny = current_ny
                    self.solver.grid.lx = current_lx
                    self.solver.grid.ly = current_ly
                    # Recreate grid coordinates
                    x = jnp.linspace(0, self.solver.grid.lx, self.solver.grid.nx)
                    y = jnp.linspace(0, self.solver.grid.ly, self.solver.grid.ny)
                    self.solver.grid.X, self.solver.grid.Y = jnp.meshgrid(x, y, indexing='ij')
                    # Recreate staggered grid coordinates for MAC grid
                    self.solver.grid.dx = self.solver.grid.lx / self.solver.grid.nx
                    self.solver.grid.dy = self.solver.grid.ly / self.solver.grid.ny
                    self.solver.grid.x_u = jnp.linspace(0, self.solver.grid.lx, self.solver.grid.nx + 1)
                    self.solver.grid.y_v = jnp.linspace(0, self.solver.grid.ly, self.solver.grid.ny + 1)
                    self.solver.grid.X_u, _ = jnp.meshgrid(self.solver.grid.x_u, y, indexing='ij')
                    _, self.solver.grid.Y_v = jnp.meshgrid(x, self.solver.grid.y_v, indexing='ij')
                    # Reinitialize with correct dimensions
                    if self.solver.sim_params.flow_type == 'lid_driven_cavity':
                        self.solver._initialize_cavity_flow()
                    elif self.solver.sim_params.flow_type == 'taylor_green':
                        self.solver._initialize_taylor_green_flow()
                    else:
                        self.solver._initialize_von_karman_flow()
            
            # Ensure staggered grid coordinates are up-to-date for MAC grid
            # This is needed even if dimensions didn't change, to ensure consistency
            self.solver.grid.dx = self.solver.grid.lx / self.solver.grid.nx
            self.solver.grid.dy = self.solver.grid.ly / self.solver.grid.ny
            self.solver.grid.x_u = jnp.linspace(0, self.solver.grid.lx, self.solver.grid.nx + 1)
            self.solver.grid.y_v = jnp.linspace(0, self.solver.grid.ly, self.solver.grid.ny + 1)
            self.solver.grid.X_u, _ = jnp.meshgrid(self.solver.grid.x_u, self.solver.grid.y, indexing='ij')
            _, self.solver.grid.Y_v = jnp.meshgrid(self.solver.grid.x, self.solver.grid.y_v, indexing='ij')
            
            # Update divergence/vorticity functions for new grid type
            if new_grid_type == 'mac':
                from solver.operators_mac import (
                    divergence_staggered, divergence_nonperiodic_staggered,
                    vorticity_staggered, vorticity_nonperiodic_staggered
                )
                if self.solver.sim_params.flow_type == 'von_karman' or self.solver.sim_params.flow_type == 'lid_driven_cavity':
                    self.solver._vorticity = jax.jit(vorticity_nonperiodic_staggered, static_argnums=(2, 3))
                    self.solver._divergence = jax.jit(divergence_nonperiodic_staggered, static_argnums=(2, 3))
                else:
                    self.solver._vorticity = jax.jit(vorticity_staggered, static_argnums=(2, 3))
                    self.solver._divergence = jax.jit(divergence_staggered, static_argnums=(2, 3))
            else:
                # Import collocated grid operators
                from solver.operators import (
                    divergence, divergence_nonperiodic,
                    vorticity, vorticity_nonperiodic
                )
                if self.solver.sim_params.flow_type == 'von_karman' or self.solver.sim_params.flow_type == 'lid_driven_cavity':
                    self.solver._vorticity = jax.jit(vorticity_nonperiodic, static_argnums=(2, 3))
                    self.solver._divergence = jax.jit(divergence_nonperiodic, static_argnums=(2, 3))
                else:
                    self.solver._vorticity = jax.jit(vorticity, static_argnums=(2, 3))
                    self.solver._divergence = jax.jit(divergence, static_argnums=(2, 3))
            
            # Recreate JIT function with new grid type
            self.solver._step_jit = self.solver.get_step_jit()
            
            # Update state with new grid type
            self.solver.state = SimState(
                u=self.solver.u, v=self.solver.v, p=self.solver.current_pressure,
                u_prev=self.solver.u_prev, v_prev=self.solver.v_prev, c=self.solver.c,
                dt=self.solver.dt, iteration=self.solver.iteration,
                grid_type=new_grid_type,
                integral=self.solver.dt_controller.integral if self.solver.dt_controller else 0.0,
                prev_error=self.solver.dt_controller.prev_error if self.solver.dt_controller else 0.0
            )
            
            logger.info(f"Grid type successfully changed to {new_grid_type}")
            logger.info(f"New velocity shapes: u={self.solver.u.shape}, v={self.solver.v.shape}")
            
            # Reset simulation to properly reinitialize visualization and solver state
            self.reset_simulation(keep_timer_running=False)
            
        except Exception as e:
            logger.error(f"Failed to change grid type: {e}")
            import traceback
            traceback.print_exc()
            # Restore original grid type
            self.solver.sim_params.grid_type = current_grid_type
    
    def update_grid_resolution(self) -> None:
        """Change the simulation grid resolution with uniform voxel scaling."""
        # Get custom grid dimensions from spinboxes
        grid_nx = self.control_panel.grid_x_spinbox.value()
        grid_ny = self.control_panel.grid_y_spinbox.value()
        current_flow = self.solver.sim_params.flow_type
        
        # Force square domain for lid-driven cavity
        if current_flow == 'lid_driven_cavity':
            # Use the larger dimension to ensure square domain
            grid_nx = max(grid_nx, grid_ny)
            grid_ny = grid_nx  # Force square
            # Update spinboxes to reflect square domain
            self.control_panel.grid_x_spinbox.blockSignals(True)
            self.control_panel.grid_y_spinbox.blockSignals(True)
            self.control_panel.grid_x_spinbox.setValue(grid_nx)
            self.control_panel.grid_y_spinbox.setValue(grid_ny)
            self.control_panel.grid_x_spinbox.blockSignals(False)
            self.control_panel.grid_y_spinbox.blockSignals(False)
        
        # Calculate domain size to maintain uniform grid spacing (dx = dy)
        # Use base grid spacing from 512x128 with domain 20.0x5.0
        base_dx = 20.0 / 512  # Base grid spacing in x
        base_dy = 5.0 / 128   # Base grid spacing in y
        
        # Use the smaller spacing to ensure uniform voxels (no stretching)
        uniform_spacing = min(base_dx, base_dy)
        
        # Calculate domain dimensions based on uniform spacing
        grid_lx = grid_nx * uniform_spacing
        grid_ly = grid_ny * uniform_spacing
        
        # Handle periodic domains
        if current_flow == 'taylor_green':
            grid_lx, grid_ly = 2 * jnp.pi, 2 * jnp.pi
        
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        try:
            # Clear ALL JAX caches before grid change
            jax.clear_caches()

            # Re-import multigrid solver to force recompilation with new grid dimensions
            import importlib
            import pressure_solvers.multigrid_solver as mg_module
            importlib.reload(mg_module)
            from pressure_solvers import poisson_multigrid
            # Update solver's reference to reloaded multigrid solver
            import solver
            solver.poisson_multigrid = poisson_multigrid

            # Clear existing JIT compilations
            if hasattr(self.solver, '_step_jit'):
                delattr(self.solver, '_step_jit')
            
            # Clear ALL arrays including mask and scalar field to prevent shape mismatches
            if hasattr(self.solver, 'u'):
                delattr(self.solver, 'u')
            if hasattr(self.solver, 'v'):
                delattr(self.solver, 'v')
            if hasattr(self.solver, 'u_prev'):
                delattr(self.solver, 'u_prev')
            if hasattr(self.solver, 'v_prev'):
                delattr(self.solver, 'v_prev')
            if hasattr(self.solver, 'mask'):
                delattr(self.solver, 'mask')
            if hasattr(self.solver, 'current_pressure'):
                delattr(self.solver, 'current_pressure')
            if hasattr(self.solver, 'c'):
                delattr(self.solver, 'c')
            if hasattr(self.solver, 'T'):
                delattr(self.solver, 'T')
            
            # Clear JIT cache to remove compiled functions with old shapes
            if hasattr(self.solver, '_jit_cache'):
                self.solver._jit_cache = {}
            
            # Force garbage collection to ensure old arrays are freed
            gc.collect()
            for _ in range(3):
                gc.collect()
            
            # Update grid
            self.solver.grid = GridParams(nx=grid_nx, ny=grid_ny, lx=grid_lx, ly=grid_ly)
            
            # Recreate coordinates
            x = jnp.linspace(0, grid_lx, grid_nx)
            y = jnp.linspace(0, grid_ly, grid_ny)
            self.solver.grid.X, self.solver.grid.Y = jnp.meshgrid(x, y, indexing='ij')
            
            # Position obstacles correctly for new domain size FIRST
            # Cylinder/NACA: centered in Y, 1/4 from left in X
            if current_flow == 'von_karman':
                cylinder_x = grid_lx * 0.25  # 1/4 from left
                cylinder_y = grid_ly * 0.5   # Centered in Y
                
                # Scale obstacle size proportionally with domain
                scale_factor = min(grid_lx / 20.0, grid_ly / 3.75)  # Scale relative to base domain
                
                # Update cylinder radius (scale from base radius 0.18 for reference domain)
                base_radius = 0.18  # Base radius for reference domain (20.0x3.75)
                scaled_radius = base_radius * scale_factor
                self.solver.geom.radius = jnp.array([scaled_radius])
                
                # Update cylinder position
                self.solver.geom.center_x = jnp.array([cylinder_x])
                self.solver.geom.center_y = jnp.array([cylinder_y])
            
            # Cow: 25% of domain width, 35% of domain height (grounded)
            if hasattr(self.solver.sim_params, 'cow_x'):
                self.solver.sim_params.cow_x = grid_lx * 0.25
            if hasattr(self.solver.sim_params, 'cow_y'):
                self.solver.sim_params.cow_y = grid_ly * 0.35
                
                # Update NACA position if using NACA airfoil
                if hasattr(self.solver.sim_params, 'naca_airfoil') and self.solver.sim_params.naca_airfoil:
                    # Scale x-position as percentage of domain width (25% of lx)
                    x_percentage = 0.25  # 25% from left
                    self.solver.sim_params.naca_x = x_percentage * grid_lx

                    # Scale y-position as percentage of domain height (50% of ly)
                    y_percentage = 0.5  # Centered in Y
                    self.solver.sim_params.naca_y = y_percentage * grid_ly

                    # Scale chord length as percentage of domain width (15% of lx)
                    chord_percentage = 0.15  # 15% of domain width
                    self.solver.sim_params.naca_chord = chord_percentage * grid_lx
            
            # If obstacle type is urban_map, clear old SDF data since grid shape changed
            if getattr(self.solver.sim_params, 'obstacle_type', None) == 'urban_map':
                if hasattr(self.solver.sim_params, 'sdf_field'):
                    delattr(self.solver.sim_params, 'sdf_field')
                if hasattr(self.solver.sim_params, 'individual_sdfs'):
                    delattr(self.solver.sim_params, 'individual_sdfs')
                if hasattr(self.solver.sim_params, 'urban_map_polygons'):
                    delattr(self.solver.sim_params, 'urban_map_polygons')
                print("Grid changed: cleared old urban_map SDF data (reload GeoJSON for new grid)")
            
            # If obstacle type is custom (PNG mask), clear old SDF data temporarily
            # It will be re-sampled after the grid is fully updated
            if getattr(self.solver.sim_params, 'obstacle_type', None) == 'custom':
                if hasattr(self.solver.sim_params, 'sdf_field'):
                    delattr(self.solver.sim_params, 'sdf_field')
                if hasattr(self.solver.sim_params, 'custom_mask'):
                    delattr(self.solver.sim_params, 'custom_mask')
                print("Grid changed: clearing old custom SDF data for re-sampling")
            
            # Clear ALL custom masks since grid dimensions changed
            custom_mask_attrs = ['custom_mask', 'custom_fluid_mask', 'custom_inlet_mask', 'custom_outlet_mask']
            for attr in custom_mask_attrs:
                if hasattr(self.solver.sim_params, attr):
                    delattr(self.solver.sim_params, attr)
            logger.info("Cleared all custom masks for grid dimension change")
            
            # Reinitialize flow with new grid dimensions (only for Navier-Stokes solver)
            if hasattr(self.solver, '_initialize_cavity_flow'):
                if current_flow == 'lid_driven_cavity':
                    self.solver._initialize_cavity_flow()
                elif current_flow == 'channel_flow':
                    self.solver._initialize_channel_flow()
                elif current_flow == 'backward_step':
                    self.solver._initialize_backward_step_flow()
                elif current_flow == 'taylor_green':
                    self.solver._initialize_taylor_green_flow()
                else:
                    self.solver._initialize_von_karman_flow()
                
                # Recreate mask AFTER flow initialization for Navier-Stokes
                try:
                    self.solver.mask = self.solver._compute_mask()
                    logger.info(f"Mask recomputed successfully with shape {self.solver.mask.shape}")
                except Exception as mask_error:
                    logger.error(f"Failed to recompute mask: {mask_error}")
                    raise
            else:
                # LBM solver uses apply_flow_type instead
                if hasattr(self.solver, 'apply_flow_type'):
                    self.solver.apply_flow_type(current_flow)
                    # apply_flow_type already recomputes the mask internally
                    # Verify mask was created
                    if not hasattr(self.solver, 'mask'):
                        logger.warning("LBM apply_flow_type did not create mask, recomputing manually")
                        self.solver.mask = self.solver._compute_mask()
            
            # Reinitialize scalar field (dye concentration) with new grid dimensions
            self.solver.c = jnp.zeros((grid_nx, grid_ny))
            
            # Reinitialize thermal field if enabled
            if hasattr(self.solver, 'lbm_params') and self.solver.lbm_params.enable_thermal:
                self.solver.T = jnp.zeros((grid_nx, grid_ny))
            
            # Recreate previous velocity arrays with new dimensions
            if hasattr(self.solver, 'u'):
                self.solver.u_prev = jnp.copy(self.solver.u)
            if hasattr(self.solver, 'v'):
                self.solver.v_prev = jnp.copy(self.solver.v)
            
            # Recompile ALL JIT functions with error handling
            try:
                self.solver._step_jit = self.solver.get_step_jit()
                # Import required functions for JIT compilation
                from solver import vorticity, divergence
                self.solver._vorticity = jax.jit(vorticity, static_argnums=(2, 3))
                self.solver._divergence = jax.jit(divergence, static_argnums=(2, 3))
            except Exception as e:
                logger.error(f"Error recompiling JIT functions: {e}")
                # Fallback: create minimal JIT functions
                self.solver._step_jit = self.solver.get_step_jit()
            
            # Update visualization with new grid dimensions
            try:
                self.flow_viz.update_plots_for_new_grid(grid_nx, grid_ny, grid_lx, grid_ly)
            except Exception as viz_error:
                logger.warning(f"Failed to update visualization: {viz_error}")
                import traceback
                traceback.print_exc()
            
            # Update VK validator and overlay when grid changes
            if hasattr(self, 'vk_validator') and self.vk_validator is not None:
                dx = grid_lx / grid_nx
                dy = grid_ly / grid_ny
                self.vk_validator.update_grid_dimensions(grid_nx, grid_ny, dx, dy)
            if hasattr(self, 'vk_overlay') and self.vk_overlay is not None:
                self.vk_overlay.update_domain_bounds(0.0, grid_lx, 0.0, grid_ly)
            
            # Update simulation controller shared buffers for new grid size
            try:
                self.sim_controller.update_grid_size(grid_nx, grid_ny)
            except Exception as controller_error:
                logger.warning(f"Failed to update simulation controller: {controller_error}")
            
            logger.info(f"Grid updated to {grid_nx}x{grid_ny} ({grid_lx}x{grid_ly})")
            logger.info("Flow reinitialized and JIT functions recompiled")
            
            # Update NACA chord range based on new domain size
            max_chord = min(grid_lx * 0.5, grid_ly * 0.6, 5.0)  # Max 50% of width, 60% of height, or 5.0
            self.control_panel.set_chord_range_for_domain(max_chord)
            
            # Re-sample PNG mask after grid is fully updated
            if getattr(self.solver.sim_params, 'obstacle_type', None) == 'custom':
                if hasattr(self.solver.sim_params, 'png_original_image'):
                    if hasattr(self.control_panel, 'obstacle_controls'):
                        try:
                            resampled = self.control_panel.obstacle_controls._resample_png_mask(self)
                            if resampled:
                                print("Grid changed: re-sampled PNG mask to new grid size")
                            else:
                                print("Grid changed: failed to re-sample PNG mask")
                        except Exception as e:
                            print(f"Grid changed: error re-sampling PNG mask: {e}")
                            import traceback
                            traceback.print_exc()
            
            # ULTRA-CONSERVATIVE: Minimal initialization to prevent any crashes
            try:
                # Use the most basic step function possible
                if hasattr(self.solver, '_step'):
                    self.solver._step_jit = self.solver._step
                
                # Clear everything
                gc.collect()
                jax.clear_caches()
                
                # Reset simulation to very basic state
                self.solver.iteration = 0
            except Exception as ultra_error:
                print(f"Warning: Ultra-conservative mode failed: {ultra_error}")
                print("Attempting emergency restart...")
                # Last resort: restart with minimal settings
                try:
                    self.solver.iteration = 0
                    self.solver.dt = 0.001  # Very conservative timestep
                except Exception as emergency_error:
                    print(f"Emergency restart failed: {emergency_error}")
            
            # Thread safety: ensure proper cleanup before starting new simulation
            try:
                if hasattr(self, 'sim_controller') and self.sim_controller:
                    self.sim_controller.stop_simulation()
                    # Wait for thread to fully stop
                    import time
                    time.sleep(0.1)  # Brief pause for thread cleanup
            except Exception as thread_error:
                print(f"Warning: Thread cleanup failed: {thread_error}")
            
            print(f"Grid resolution set to {grid_nx} x {grid_ny}")
            
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
            
        except Exception as e:
            print(f"Error updating grid resolution: {e}")
            import traceback
            traceback.print_exc()
            
            # Emergency recovery: try to restore basic functionality
            try:
                print("Attempting emergency recovery...")
                # Recreate basic JIT functions
                self.solver._step_jit = self.solver.get_step_jit()
                print("Emergency recovery: basic JIT functions restored")
            except Exception as recovery_error:
                print(f"Emergency recovery failed: {recovery_error}")
            
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def update_cylinder_radius(self) -> None:
        """Update cylinder radius."""
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        try:
            # Get new radius from UI
            new_radius = self.control_panel.cylinder_radius_spinbox.value()
            
            # Update cylinder radius in solver
            old_radius = float(self.solver.geom.radius.item()) if hasattr(self.solver.geom.radius, 'item') else float(self.solver.geom.radius)
            self.solver.geom.radius = jnp.array(new_radius)  # Store as 0D array
            
            # Clear JAX caches before recompiling with new geometry
            jax.clear_caches()
            
            # Recompute mask with new radius
            self.solver.mask = self.solver._compute_mask()
            
            # Recompile solver (handle different solver types)
            if hasattr(self.solver, '_step'):
                # Baseline solver
                self.solver._step_jit = self.solver.get_step_jit()
            elif hasattr(self.solver, 'get_step_jit'):
                # LBM solver
                self.solver._step_jit = self.solver.get_step_jit()
            else:
                print("Warning: Unknown solver type, skipping recompilation")
            
            # Don't reset simulation - just recompile and continue
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
            
        except Exception as e:
            print(f"Error updating cylinder radius: {e}")
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def update_bc_mode(self) -> None:
        """Update LBM boundary condition mode (supply or extract)."""
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        try:
            # Get new BC mode from UI
            new_bc_mode = self.control_panel.bc_mode_combo.currentData()
            
            # Only apply if LBM solver
            if hasattr(self.solver, 'lbm_params'):
                # Update BC mode in LBM parameters
                self.solver.lbm_params.bc_mode = new_bc_mode
                
                # Clear JIT cache since BC mode changed
                if hasattr(self.solver, '_jit_cache'):
                    self.solver._jit_cache = {}
                
                # Recompile step function with new BC mode
                self.solver._step_jit = self.solver.get_step_jit()
                
                # Reinitialize flow if needed
                if hasattr(self.solver, '_initialize_flow'):
                    self.solver._initialize_flow()
                    from lbm.collision import equilibrium
                    self.solver.f = equilibrium(self.solver.rho, self.solver.u, self.solver.v, 
                                              self.solver.lattice.get_cx(), self.solver.lattice.get_cy(),
                                              self.solver.lattice.w, self.solver.lattice.cs_squared)
                
                # Reset iteration
                self.solver.iteration = 0
                
                logger.info(f"BC mode updated to {new_bc_mode}")
                if new_bc_mode == 'supply':
                    logger.info("Flow: Supply on left, outlet on right (L→R)")
                else:
                    logger.info("Flow: Supply on right, outlet on left (R→L)")
            else:
                logger.warning("BC mode only applies to LBM solver")
            
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
            
        except Exception as e:
            logger.error(f"Error updating BC mode: {e}")
            import traceback
            traceback.print_exc()
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def update_cylinder_array_params(self) -> None:
        """Update cylinder array diameter and spacing."""
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        try:
            # Get new parameters from UI
            new_diameter = self.control_panel.cylinder_diameter_spinbox.value()
            new_spacing = self.control_panel.cylinder_spacing_spinbox.value()
            
            # Update cylinder array parameters in solver
            if hasattr(self.solver.sim_params, 'cylinder_diameter'):
                self.solver.sim_params.cylinder_diameter = new_diameter
            else:
                self.solver.sim_params.cylinder_diameter = new_diameter
            
            if hasattr(self.solver.sim_params, 'cylinder_spacing'):
                self.solver.sim_params.cylinder_spacing = new_spacing
            else:
                self.solver.sim_params.cylinder_spacing = new_spacing
            
            # Clear JAX caches before recompiling with new geometry
            jax.clear_caches()
            
            # Recompute mask with new parameters
            self.solver.mask = self.solver._compute_mask()
            
            # Recompile solver
            self.solver._step_jit = self.solver.get_step_jit()
            
            # Update obstacle outlines
            if hasattr(self, 'obstacle_renderer') and self.obstacle_renderer:
                self.obstacle_renderer.update_obstacle_outlines(self.solver, force_update=True)
            
            # Don't reset simulation - just recompile and continue
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
            
            print(f"Cylinder array updated: diameter={new_diameter}, spacing={new_spacing}")
            
        except Exception as e:
            print(f"Error updating cylinder array parameters: {e}")
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def update_epsilon(self) -> None:
        """Update epsilon multiplier for mask smoothness."""
        # Stop everything
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        self.is_paused = False

        try:
            # Get new eps_multiplier from UI (slider value divided by 1000 for new range)
            slider_value = self.control_panel.epsilon_slider.value()
            new_eps_multiplier = float(slider_value) / 1000.0

            # Safety clamp
            if new_eps_multiplier > 10:
                print(f"WARNING: eps_multiplier {new_eps_multiplier:.2f} too large, clamping to 10")
                new_eps_multiplier = 10.0
                self.control_panel.epsilon_slider.setValue(int(new_eps_multiplier * 1000))
                self.control_panel.epsilon_label.setText(f"{new_eps_multiplier:.2f}")

            # Update epsilon in solver
            if hasattr(self.solver, 'sim_params'):
                self.solver.sim_params.eps_multiplier = new_eps_multiplier
            else:
                print("Error: solver does not have sim_params")
                return
            self.solver.sim_params.eps = self.solver.sim_params.eps_multiplier * self.solver.grid.dx

            # Recompute mask
            self.solver.mask = self.solver._compute_mask()
            print(f"Mask recomputed with eps={self.solver.sim_params.eps:.6f} (eps_multiplier={new_eps_multiplier})")
            print(f"Mask shape: {self.solver.mask.shape}, min: {self.solver.mask.min():.6f}, max: {self.solver.mask.max():.6f}")

            # Force adaptive_dt=False to prevent dt mismatch
            self.solver.sim_params.adaptive_dt = False

            # Clear JAX caches
            jax.clear_caches()

            # Recompile solver
            self.solver._step_jit = self.solver.get_step_jit()
            print(f"Forced adaptive_dt=False and recompiled _step_jit after mask recomputation")

            # Reset flow state (only for Navier-Stokes solver)
            if hasattr(self.solver, '_initialize_von_karman_flow'):
                if self.solver.sim_params.flow_type == 'von_karman':
                    self.solver._initialize_von_karman_flow()
                elif self.solver.sim_params.flow_type == 'lid_driven_cavity':
                    self.solver._initialize_cavity_flow()
                elif self.solver.sim_params.flow_type == 'taylor_green':
                    self.solver._initialize_taylor_green_flow()
            else:
                # LBM solver uses apply_flow_type instead
                if hasattr(self.solver, 'apply_flow_type'):
                    self.solver.apply_flow_type(self.solver.sim_params.flow_type)

            # Reset iteration and history
            self.solver.iteration = 0
            self.solver.u_prev = jnp.copy(self.solver.u)
            self.solver.v_prev = jnp.copy(self.solver.v)
            self.solver.history = {'time': [], 'dt': [], 'drag': [], 'lift': [],
                                  # Change metrics (not error)
                                  'l2_change': [], 'rms_change': [], 'l2_change_u': [], 'l2_change_v': [], 'max_change': [], 'change_99p': [], 'rel_change': [],
                                  # Continuity metrics
                                  'rms_divergence': [], 'l2_divergence': [],
                                  # Airfoil metrics
                                  'airfoil_metrics': {'CL': [], 'CD': [], 'stagnation_x': [], 'separation_x': [], 'Cp_min': [], 'wake_deficit': [], 'strouhal': []}}

            # Enable start button
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)

        except Exception as e:
            print(f"Error updating epsilon: {e}")
            import traceback
            traceback.print_exc()
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def update_metrics_frame_skip(self) -> None:
        """Update the metrics frame skip value."""
        frame_skip = self.info_panel.metrics_frame_skip_input.value()
        self.solver.metrics_frame_skip = frame_skip
        print(f"Metrics frame skip updated to {frame_skip} (compute every {frame_skip} frames)")
    
    def on_metrics_checkbox_changed(self, state) -> None:
        """Handle metrics checkbox state change."""
        is_checked = (state == 2)  # Qt.CheckState.Checked
        if is_checked:
            # Start metrics worker if not running
            if self.sim_controller.metrics_worker is None:
                self.sim_controller.start_metrics()
                print("Metrics computation enabled - worker started")
        else:
            # Stop metrics worker
            if self.sim_controller.metrics_worker is not None:
                self.sim_controller.stop_metrics()
                print("Metrics computation disabled - worker stopped")
            # Clear error metrics labels
            if self.info_panel:
                self.info_panel.clear_error_metrics()
            # Clear airfoil metrics labels
            if self.info_panel:
                self.info_panel.clear_airfoil_metrics()
            # Clear error plot
            if hasattr(self, 'flow_viz') and self.flow_viz:
                self.flow_viz.clear_error_plot()

    def inject_dye(self) -> None:
        """Inject dye at the specified position with the specified amount."""
        x_pos = self.control_panel.dye_x_input.value()
        y_pos = self.control_panel.dye_y_input.value()
        amount = self.control_panel.dye_amount_slider.value() / 100.0  # Convert from 0-100 to 0.0-1.0

        self.solver.inject_dye(x_pos, y_pos, amount)
        print(f"Dye injected at ({x_pos:.2f}, {y_pos:.2f}) with amount {amount:.2f}")

    def update_les_settings(self) -> None:
        """Update LES/SGS model settings."""
        # Store new settings before reset
        use_les = self.control_panel.les_checkbox.isChecked()
        les_model = self.control_panel.les_model_combo.currentText()

        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()

        # Store current Reynolds settings to preserve them
        current_U = self.solver.flow.U_inf
        current_nu = self.solver.flow.nu
        current_Re = self.solver.flow.Re
        # Store current obstacle type to preserve it
        current_obstacle_type = self.solver.sim_params.obstacle_type

        try:
            # Update solver parameters with stored values
            self.solver.sim_params.use_les = use_les
            self.solver.sim_params.les_model = les_model

            # Set dynamic_smagorinsky based on model selection
            self.solver.sim_params.dynamic_smagorinsky = (les_model == "dynamic_smagorinsky")

            # Recompile JIT functions if LES state changed
            if hasattr(self.solver, '_step_jit'):
                delattr(self.solver, '_step_jit')

            jax.clear_caches()

            # Recompile step function with new LES settings using get_step_jit
            self.solver._step_jit = self.solver.get_step_jit()
            # Recompile other JIT functions
            from solver import vorticity, divergence

        except Exception as e:
            print(f"Error updating LES settings: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # Restore Reynolds settings
            self.solver.flow.U_inf = current_U
            self.solver.flow.nu = current_nu
            self.solver.flow.Re = current_Re
            # Restore obstacle type
            self.solver.sim_params.obstacle_type = current_obstacle_type

            self.sim_controller.start_simulation(self.sim_controller.callbacks)
            self.refresh_timer.start()

            print(f"LES settings updated: use_les={use_les}, model={les_model}")

            # Update UI controls to show applied values
            self.control_panel.les_checkbox.setChecked(use_les)
            self.control_panel.les_model_combo.setCurrentText(les_model)

            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)

    def update_pressure_solver_settings(self) -> None:
        """Update pressure solver settings."""
        # Store new settings before reset
        pressure_solver = self.control_panel.pressure_solver_combo.currentText()

        # The MAC grid has only the fft and multigrid solvers (and nn): keep the current solver
        from solver.pure_functions.ns_step import MAC_PRESSURE_SOLVERS
        if self.solver.sim_params.grid_type == 'mac' and pressure_solver not in MAC_PRESSURE_SOLVERS:
            from PyQt6.QtWidgets import QMessageBox
            current = self.solver.sim_params.pressure_solver
            QMessageBox.warning(self, "Pressure solver",
                                f"The MAC grid has no '{pressure_solver}' pressure solver. "
                                f"Select fft or multigrid, or change to the collocated grid.")
            self.control_panel.pressure_solver_combo.setCurrentText(current)
            return

        # Check if CG is available when selected - NO FALLBACK
        if pressure_solver == 'cg':
            from solver.solver import CG_PRESSURE_AVAILABLE
            if not CG_PRESSURE_AVAILABLE:
                raise RuntimeError("CG pressure solver not available. Cannot proceed without fallback.")
        
        # Check if FFT is available when selected - NO FALLBACK
        if pressure_solver == 'fft':
            from solver.solver import FFT_PRESSURE_AVAILABLE
            if not FFT_PRESSURE_AVAILABLE:
                raise RuntimeError("FFT pressure solver not available. Cannot proceed without fallback.")

        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()

        # Store current Reynolds settings to preserve them
        current_U = self.solver.flow.U_inf
        current_nu = self.solver.flow.nu
        current_Re = self.solver.flow.Re
        # Store current obstacle type to preserve it
        current_obstacle_type = self.solver.sim_params.obstacle_type

        try:
            # Update solver parameters
            self.solver.sim_params.pressure_solver = pressure_solver

            # Recompile JIT functions
            if hasattr(self.solver, '_step_jit'):
                delattr(self.solver, '_step_jit')

            jax.clear_caches()

            # Recompile step function with new pressure solver
            self.solver._step_jit = self.solver.get_step_jit()

            print(f"=== PRESSURE SOLVER CHANGE ===")
            print(f"Selected: {pressure_solver}")
            print(f"sim_params.pressure_solver: {self.solver.sim_params.pressure_solver}")
            if pressure_solver == 'cg':
                print(f"CG_PRESSURE_AVAILABLE: {CG_PRESSURE_AVAILABLE}")
            elif pressure_solver == 'fft':
                from solver.solver import FFT_PRESSURE_AVAILABLE
                print(f"FFT_PRESSURE_AVAILABLE: {FFT_PRESSURE_AVAILABLE}")
            print(f"============================")

        except Exception as e:
            print(f"Error updating pressure solver: {e}")
            import traceback
            traceback.print_exc()
            raise  # Re-raise to ensure user knows it failed

        finally:
            # Restore Reynolds settings
            self.solver.flow.U_inf = current_U
            self.solver.flow.nu = current_nu
            self.solver.flow.Re = current_Re
            # Restore obstacle type
            self.solver.sim_params.obstacle_type = current_obstacle_type

            self.sim_controller.start_simulation(self.sim_controller.callbacks)
            self.refresh_timer.start()

            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)

    def update_vcycles(self) -> None:
        """Update multigrid V-cycles setting."""
        vcycles = self.control_panel.vcycles_slider.value()
        
        # Update solver parameter
        self.solver.sim_params.multigrid_v_cycles = vcycles
        
        # Clear JIT cache since this affects the pressure solver
        import jax
        jax.clear_caches()
        if hasattr(self.solver, '_jit_cache'):
            self.solver._jit_cache.clear()
        if hasattr(self.solver, '_step_jit'):
            delattr(self.solver, '_step_jit')
        
        # Recompile step function with new V-cycles
        self.solver._step_jit = self.solver.get_step_jit()
        
        print(f"Multigrid V-cycles updated to {vcycles}")
    
    def update_timestep(self) -> None:
        """Set a fixed timestep value."""
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        try:
            new_dt = self.control_panel.dt_spinbox.value()
            
            # Clear ALL JAX caches before changing timestep
            jax.clear_caches()
            
            # Clear any existing JIT compilations
            if hasattr(self.solver, '_step_jit'):
                delattr(self.solver, '_step_jit')
            if hasattr(self.solver, '_jit_cache'):
                self.solver._jit_cache = {}
            
            # Update timestep
            if hasattr(self.solver, 'set_fixed_dt'):
                # NS solver
                self.solver.set_fixed_dt(new_dt)
            else:
                # LBM solver: directly set dt attribute
                self.solver.dt = new_dt
            
            self.control_panel.dt_spinbox.setValue(self.solver.dt)
            self.control_panel.adaptive_dt_checkbox.setChecked(False)
            
            # Force recompilation
            self.solver._step_jit = self.solver.get_step_jit()

        except Exception as dt_error:
            print(f"Error setting timestep: {dt_error}")
            # Ensure UI is in a usable state
            self.control_panel.start_btn.setEnabled(True)
            self.control_panel.pause_btn.setEnabled(False)
    
    def update_frame_skip(self) -> None:
        """Change the frame skip setting for simulation."""
        frame_skip = self.control_panel.frame_skip_spinbox.value()
        self.config.viz_config.frame_skip = frame_skip
        print(f"Frame skip set to {frame_skip}")
    
    def update_visualization_fps(self) -> None:
        """Change the visualization refresh rate."""
        vis_fps = self.control_panel.vis_fps_input.value()
        self.config.viz_config.target_vis_fps = vis_fps
        if hasattr(self, 'refresh_timer'):
            self.refresh_timer.setInterval(int(1000 / vis_fps))
        print(f"Visualization rate set to {vis_fps} FPS")
    
    def update_solver_type(self) -> None:
        """Switch between Navier-Stokes and Lattice Boltzmann solvers."""
        self.refresh_timer.stop()
        self.sim_controller.stop_simulation()
        
        # Get selected solver type
        solver_type = self.control_panel.solver_type_combo.currentData()
        print(f"Switching to solver type: {solver_type}")
        
        # Store current parameters
        current_grid = self.solver.grid
        current_flow = self.solver.flow
        current_geom = self.solver.geom
        current_sim_params = self.solver.sim_params
        current_dt = self.solver.dt
        
        # Update simulation params
        current_sim_params.solver_type = solver_type
        
        # Hide mask overlay when switching to LBM solver
        if solver_type == 'lattice_boltzmann':
            if hasattr(self.control_panel, 'obstacle_controls') and self.control_panel.obstacle_controls:
                if hasattr(self.control_panel.obstacle_controls, 'show_outline_checkbox'):
                    self.control_panel.obstacle_controls.show_outline_checkbox.setChecked(False)
                    print("Mask overlay disabled for LBM solver")
            
            # Explicitly hide all outline items and clear their paths
            if hasattr(self, 'obstacle_renderer') and self.obstacle_renderer:
                self.obstacle_renderer.show_outlines = False
                
                from PyQt6.QtGui import QPainterPath
                from PyQt6.QtCore import QPointF
                empty_path = QPainterPath()
                
                try:
                    if self.obstacle_renderer.vel_outline is not None and hasattr(self.obstacle_renderer.vel_outline, 'setPath'):
                        self.obstacle_renderer.vel_outline.setPath(empty_path)
                        self.obstacle_renderer.vel_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.vort_outline is not None and hasattr(self.obstacle_renderer.vort_outline, 'setPath'):
                        self.obstacle_renderer.vort_outline.setPath(empty_path)
                        self.obstacle_renderer.vort_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.div_outline is not None and hasattr(self.obstacle_renderer.div_outline, 'setPath'):
                        self.obstacle_renderer.div_outline.setPath(empty_path)
                        self.obstacle_renderer.div_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.scalar_outline is not None and hasattr(self.obstacle_renderer.scalar_outline, 'setPath'):
                        self.obstacle_renderer.scalar_outline.setPath(empty_path)
                        self.obstacle_renderer.scalar_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.pressure_outline is not None and hasattr(self.obstacle_renderer.pressure_outline, 'setPath'):
                        self.obstacle_renderer.pressure_outline.setPath(empty_path)
                        self.obstacle_renderer.pressure_outline.setVisible(False)
                except RuntimeError:
                    pass
        
        try:
            if solver_type == 'lattice_boltzmann':
                # Create LBM solver
                from lbm.solver import LBMSolver
                new_solver = LBMSolver(
                    grid=current_grid,
                    flow=current_flow,
                    geom=current_geom,
                    sim_params=current_sim_params,
                    dt=current_dt
                )
                # Ensure _step_jit is initialized
                if not hasattr(new_solver, '_step_jit') or new_solver._step_jit is None:
                    new_solver._step_jit = new_solver.get_step_jit()
                print("Created LBM solver")
            else:
                # Create Navier-Stokes solver
                from solver import BaselineSolver
                new_solver = BaselineSolver(
                    grid=current_grid,
                    flow=current_flow,
                    geom=current_geom,
                    sim_params=current_sim_params,
                    dt=current_dt
                )
                # Keep the selected wall type (the GUI checkbox; the old solver can be an LBM solver)
                new_solver.slip_walls = self._selected_slip_walls()
                new_solver._step_jit = new_solver.get_step_jit()
                print("Created Navier-Stokes solver")
            
            # Update solver reference
            self.solver = new_solver
            
            # Update references in other components
            self.sim_controller.solver = self.solver
            self.flow_viz.solver = self.solver
            self.info_panel.set_solver(self.solver)
            if hasattr(self, 'obstacle_renderer'):
                self.obstacle_renderer.solver = self.solver
            
            # Recompute mask and update visualization
            self.solver.mask = self.solver._compute_mask()
            if hasattr(self, 'obstacle_renderer'):
                self.obstacle_renderer.update_obstacle_outlines(self.solver, force_update=True)
            
            # For LBM, ensure outlines remain hidden after update
            if solver_type == 'lattice_boltzmann' and hasattr(self, 'obstacle_renderer') and self.obstacle_renderer:
                from PyQt6.QtGui import QPainterPath
                empty_path = QPainterPath()
                try:
                    if self.obstacle_renderer.vel_outline is not None and hasattr(self.obstacle_renderer.vel_outline, 'setPath'):
                        self.obstacle_renderer.vel_outline.setPath(empty_path)
                        self.obstacle_renderer.vel_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.vort_outline is not None and hasattr(self.obstacle_renderer.vort_outline, 'setPath'):
                        self.obstacle_renderer.vort_outline.setPath(empty_path)
                        self.obstacle_renderer.vort_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.div_outline is not None and hasattr(self.obstacle_renderer.div_outline, 'setPath'):
                        self.obstacle_renderer.div_outline.setPath(empty_path)
                        self.obstacle_renderer.div_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.scalar_outline is not None and hasattr(self.obstacle_renderer.scalar_outline, 'setPath'):
                        self.obstacle_renderer.scalar_outline.setPath(empty_path)
                        self.obstacle_renderer.scalar_outline.setVisible(False)
                except RuntimeError:
                    pass
                try:
                    if self.obstacle_renderer.pressure_outline is not None and hasattr(self.obstacle_renderer.pressure_outline, 'setPath'):
                        self.obstacle_renderer.pressure_outline.setPath(empty_path)
                        self.obstacle_renderer.pressure_outline.setVisible(False)
                except RuntimeError:
                    pass
            
            # Clear JAX caches
            jax.clear_caches()
            gc.collect()
            
            # Synchronize Tau slider if switching to LBM
            if solver_type == 'lattice_boltzmann':
                self.sync_tau_slider()
            
            print(f"Successfully switched to {solver_type} solver")
            
        except Exception as e:
            print(f"Error switching solver: {e}")
            import traceback
            traceback.print_exc()
            # Revert to previous solver
            current_sim_params.solver_type = 'navier_stokes'
            self.control_panel.solver_type_combo.blockSignals(True)
            self.control_panel.solver_type_combo.setCurrentIndex(0)
            self.control_panel.solver_type_combo.blockSignals(False)
            return
        
        # Do NOT restart simulation automatically - let user start it manually
        # This prevents background simulation when changing solver type
        self.control_panel.start_btn.setEnabled(True)
        self.control_panel.pause_btn.setEnabled(False)
    
    def update_tau_value(self) -> None:
        """Update LBM Tau parameter during simulation."""
        if not hasattr(self.solver, 'lbm_params'):
            print("Tau parameter is only available for LBM solver")
            return
        
        # Get new tau value from UI
        new_tau = self.control_panel.tau_spinbox.value()
        
        # Validate tau range for stability
        if new_tau < 0.5:
            print("Error: Tau must be >= 0.5 for LBM stability")
            return
        if new_tau > 2.0:
            print("Warning: Tau > 2.0 may cause excessive diffusion")
        
        # Call solver's set_tau method to update and recompile JIT functions
        if hasattr(self.solver, 'set_tau'):
            self.solver.set_tau(new_tau)
        else:
            # Fallback for older solver versions without set_tau method
            old_tau = self.solver.lbm_params.tau
            self.solver.lbm_params.tau = new_tau
            self.solver.lbm_params.omega = 1.0 / new_tau
            print(f"LBM Tau updated: {old_tau:.3f} -> {new_tau:.3f}")
            print(f"New omega: {self.solver.lbm_params.omega:.3f}")
    
    def update_mrt(self) -> None:
        """Update MRT collision model setting."""
        if not hasattr(self.solver, 'lbm_params'):
            print("MRT parameter is only available for LBM solver")
            return
        
        # Get new MRT setting from UI
        use_mrt = self.control_panel.use_mrt_checkbox.isChecked()
        
        # Update LBM parameters
        old_mrt = self.solver.lbm_params.use_mrt
        self.solver.lbm_params.use_mrt = use_mrt
        
        # Clear JIT cache since collision model changed
        self.solver._jit_cache = {}
        self.solver._step_jit = self.solver.get_step_jit()
        
        print(f"LBM MRT updated: {old_mrt} -> {use_mrt}")
    
    def update_vorticity_confinement(self) -> None:
        """Update vorticity confinement coefficient."""
        if not hasattr(self.solver, 'lbm_params'):
            print("Vorticity confinement is only available for LBM solver")
            return
        
        # Get new vorticity confinement value from UI
        vc_value = self.control_panel.vc_spinbox.value()
        
        # Update LBM parameters
        old_vc = self.solver.lbm_params.vorticity_confinement
        self.solver.lbm_params.vorticity_confinement = vc_value
        
        # Clear JIT cache since vorticity confinement changed (static argument)
        self.solver._jit_cache = {}
        self.solver._step_jit = self.solver.get_step_jit()
        
        print(f"LBM Vorticity Confinement updated: {old_vc:.3f} -> {vc_value:.3f}")
    
    def sync_tau_slider(self) -> None:
        """Synchronize Tau slider with current LBM solver parameters."""
        if not hasattr(self.solver, 'lbm_params'):
            return
        
        current_tau = self.solver.lbm_params.tau
        slider_value = int(current_tau * 100)  # Convert to slider range
        self.control_panel.tau_slider.blockSignals(True)
        self.control_panel.tau_slider.setValue(slider_value)
        self.control_panel.tau_spinbox.blockSignals(True)
        self.control_panel.tau_spinbox.setValue(current_tau)
        self.control_panel.tau_spinbox.blockSignals(False)
        self.control_panel.tau_slider.blockSignals(False)
    
    def apply_kh_parameters(self, parameter_type: str, value: float) -> None:
        """Apply Kelvin-Helmholtz flow parameters to the solver."""
        if not hasattr(self.solver, 'sim_params'):
            print("Error: Solver not initialized")
            return
        
        # Update the appropriate parameter in simulation parameters
        if not hasattr(self.solver.sim_params, 'kh_strength'):
            self.solver.sim_params.kh_strength = 1.0
            self.solver.sim_params.kh_perturbation = 0.01
            self.solver.sim_params.kh_thickness = 0.1
        
        if parameter_type == 'strength':
            self.solver.sim_params.kh_strength = value
            print(f"KH strength updated to: {value:.1f}")
        elif parameter_type == 'perturbation':
            self.solver.sim_params.kh_perturbation = value
            print(f"KH perturbation updated to: {value:.3f}")
        elif parameter_type == 'thickness':
            self.solver.sim_params.kh_thickness = value
            print(f"KH thickness updated to: {value:.2f}")
        else:
            print(f"Unknown KH parameter type: {parameter_type}")
            return
        
        # Reinitialize flow if currently running Kelvin-Helmholtz simulation
        if (hasattr(self.solver.sim_params, 'flow_type') and 
            self.solver.sim_params.flow_type == 'kelvin_helmholtz'):
            
            # Stop simulation temporarily
            was_running = hasattr(self, 'sim_controller') and self.sim_controller.running
            if was_running:
                self.sim_controller.stop_simulation()
            
            try:
                # Reinitialize KH flow with new parameters
                if hasattr(self.solver, 'apply_flow_type'):
                    self.solver.apply_flow_type('kelvin_helmholtz')
                elif hasattr(self.solver, '_initialize_kelvin_helmholtz_flow'):
                    self.solver._initialize_kelvin_helmholtz_flow()
                
                # Reset iteration counter
                self.solver.iteration = 0
                
                # Clear JIT cache to force recompilation with new parameters
                if hasattr(self.solver, '_step_jit'):
                    delattr(self.solver, '_step_jit')
                
                # Recompile step function
                self.solver._step_jit = self.solver.get_step_jit()
                
                print(f"Kelvin-Helmholtz flow reinitialized with new {parameter_type}: {value}")
                
                # Resume simulation if it was running
                if was_running:
                    self.sim_controller.start_simulation()
                    
            except Exception as e:
                print(f"Error reinitializing KH flow: {e}")
                import traceback
                traceback.print_exc()
