"""
JAX Configuration

Configure JAX settings before any JAX imports.

Device selection: AeroJAX runs on the CPU by default. To use an accelerator, set the
standard JAX environment variable JAX_PLATFORMS before you start AeroJAX, e.g.
    JAX_PLATFORMS=cuda    NVIDIA GPU
    JAX_PLATFORMS=oneapi  Intel GPU (Arc), experimental JAX plugin: pip install "jax[oneapi]"
    JAX_PLATFORMS=cpu     CPU
When JAX_PLATFORMS is set, AeroJAX does not override it.
"""

import os

import jax


def configure_jax(platform=None, enable_x64=False, debug_nans=False):
    """
    Configure JAX global settings.

    Args:
        platform: 'cpu', 'gpu', 'cuda', 'oneapi' or 'tpu'. None: keep the platform from the
            JAX_PLATFORMS environment variable if it is set, else use 'cpu'.
        enable_x64: Enable 64-bit floats
        debug_nans: Enable NaN debugging
    """
    if platform is None:
        platform = None if os.environ.get('JAX_PLATFORMS') else 'cpu'
    if platform is not None:
        jax.config.update('jax_platform_name', platform)
    jax.config.update('jax_enable_x64', enable_x64)
    jax.config.update('jax_debug_nans', debug_nans)


# Default configuration
configure_jax(platform=None, enable_x64=False, debug_nans=False)
