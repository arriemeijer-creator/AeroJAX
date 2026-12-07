"""
Step handler methods for BaselineSolver.

The numerical step itself is solver/pure_functions/ns_step.py::ns_step (shared with step_pure and
step_pure_profiled). These methods only collect the solver settings into a StepConfig and keep the
compiled steps in a cache.
"""

import jax
import jax.numpy as jnp
from typing import Tuple

from ..pure_functions.ns_step import StepConfig, ns_step, MAC_AVAILABLE


def _convection_args(self):
    """Advection-scheme keyword arguments for rk_step_unified / rk_step_unified_mac (static at trace time)."""
    from advection_schemes.convection import resolve_scheme
    scheme = resolve_scheme(getattr(self.sim_params, 'convection_scheme', 'upwind1'), float(self.flow.Re))
    limiter = getattr(self.sim_params, 'limiter', 'van_leer')
    return dict(convection_scheme=scheme, limiter=limiter)


def _step_config(self, grid_type: str = None) -> StepConfig:
    """The static configuration of the step, from the solver settings."""
    sp = self.sim_params
    if grid_type is None:
        grid_type = 'mac' if (sp.grid_type == 'mac' and MAC_AVAILABLE) else 'collocated'
    conv = _convection_args(self)
    return StepConfig(
        grid_type=grid_type, flow_type=sp.flow_type, pressure_solver=sp.pressure_solver,
        pressure_max_iter=int(sp.pressure_max_iter), pressure_tolerance=float(sp.pressure_tolerance),
        multigrid_v_cycles=int(sp.multigrid_v_cycles), use_les=bool(sp.use_les), les_model=sp.les_model,
        fast_mode=bool(getattr(sp, 'fast_mode', False)),
        stage_projection=bool(getattr(sp, 'stage_projection', False)),
        slip_walls=bool(getattr(self, 'slip_walls', False)),
        nu_hyper_ratio=float(getattr(self, 'nu_hyper_ratio', 0.0)),
        convection_scheme=conv['convection_scheme'], limiter=conv['limiter'],
        nn_architecture=getattr(self, 'nn_pressure_architecture', None))


def _step_values(self) -> dict:
    """The physical values of the step (baked into the compiled step as constants)."""
    iteration = getattr(self, 'iteration', 0)
    ramp_steps = getattr(self, 'startup_ramp_steps', 0)
    if iteration >= ramp_steps:
        ramp = 1.0
    else:
        t = iteration / ramp_steps
        ramp = 3 * t**2 - 2 * t**3  # Cubic smoothstep (zero derivative at endpoints)
    return dict(nu=float(self.flow.nu), U_inf=float(self.flow.U_inf),
                dx=float(self.grid.dx), dy=float(self.grid.dy),
                brinkman_eta=float(getattr(self.sim_params, 'brinkman_eta', 0.01)),
                smagorinsky_constant=float(self.sim_params.smagorinsky_constant),
                inlet_ramp=float(ramp))


def _step_with(self, u, v, mask, dt, cfg):
    return ns_step(u, v, mask, dt, cfg=cfg, **_step_values(self),
                   sdf=getattr(self, 'sdf', None),
                   nn_pressure_model=getattr(self, 'nn_pressure_model', None))


def _step_collocated(self, u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single time step using projection method for collocated grid"""
    return _step_with(self, u, v, mask, dt, _step_config(self, 'collocated'))


def _step_mac(self, u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single time step using projection method for MAC staggered grid"""
    return _step_with(self, u, v, mask, dt, _step_config(self, 'mac'))


def _step(self, u: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single time step using projection method (grid type from sim_params)"""
    return _step_with(self, u, v, mask, dt, _step_config(self))


def get_step_jit(self):
    """Get cached JIT function step(u, v, mask, dt) -> (u, v, p).

    The compiled function binds the StepConfig and the physical values of its cache key (so it
    cannot run with values from a later solver state). The obstacle SDF (collocated Brinkman term)
    is an array argument that is read from the solver at every call, so an obstacle change needs
    no recompilation and cannot use the old geometry.
    """
    cfg = _step_config(self)
    values = _step_values(self)
    nn_model = getattr(self, 'nn_pressure_model', None)
    key = (cfg, tuple(sorted(values.items())), self.grid.nx, self.grid.ny, id(nn_model))

    if key not in self._jit_cache:
        if cfg.grid_type == 'mac' and cfg.pressure_solver not in ('fft', 'multigrid', 'nn'):
            print(f"WARNING: the MAC grid has no '{cfg.pressure_solver}' pressure solver; "
                  f"it uses multigrid (select fft or multigrid)")

        @jax.jit
        def compiled(u, v, mask, dt, sdf):
            return ns_step(u, v, mask, dt, cfg=cfg, **values, sdf=sdf, nn_pressure_model=nn_model)

        def step(u, v, mask, dt):
            sdf = getattr(self, 'sdf', None) if cfg.grid_type == 'collocated' else None
            return compiled(u, v, mask, dt, sdf)

        self._jit_cache[key] = step

    return self._jit_cache[key]
