"""Convective derivative df/dx for the normal advection terms (u du/dx, v dv/dy).

All schemes use one MUSCL form. For flow in the +x direction the face value is
    f_{i+1/2} = f_i + 1/2 * S(f_{i+1} - f_i, f_i - f_{i-1})
and the derivative is (f_{i+1/2} - f_{i-1/2}) / h. The slope S selects the scheme:
    upwind1  S = 0                 first-order upwind (numerical viscosity ~ |u| h / 2)
    upwind2  S = f_i - f_{i-1}     second-order upwind, (3 f_i - 4 f_{i-1} + f_{i-2}) / (2h)
    central  S = f_{i+1} - f_i     second-order central, (f_{i+1} - f_{i-1}) / (2h)
    tvd      S = limiter(...)      van Leer or minmod limiter: second order in smooth
                                   regions, first-order upwind at extrema
The flow in the -x direction uses the mirror image.
"""
import jax.numpy as jnp

SCHEMES = ('upwind1', 'upwind2', 'central', 'tvd')
LIMITERS = ('van_leer', 'minmod')


def resolve_scheme(scheme: str, Re=None, auto_re_max: float = 1000.0) -> str:
    """Map 'auto' to a concrete scheme: central for Re <= auto_re_max, else first-order upwind."""
    if scheme == 'auto':
        if Re is None:
            raise ValueError("convection_scheme='auto' needs the Reynolds number; resolve it before the call")
        return 'central' if float(Re) <= auto_re_max else 'upwind1'
    if scheme not in SCHEMES:
        raise ValueError(f"unknown convection_scheme {scheme!r}; use one of {SCHEMES + ('auto',)}")
    return scheme


def _slope(a, b, scheme, limiter):
    """Limited slope from the downwind difference a and the upwind difference b."""
    if scheme == 'upwind1':
        return jnp.zeros_like(b)
    if scheme == 'upwind2':
        return b
    if scheme == 'central':
        return a
    ab = a * b
    if limiter == 'minmod':
        return jnp.where(ab > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)
    if limiter == 'van_leer':
        s = a + b
        return jnp.where(ab > 0, 2.0 * ab / jnp.where(ab > 0, s, 1.0), 0.0)
    raise ValueError(f"unknown limiter {limiter!r}; use one of {LIMITERS}")


def one_sided_derivatives(f, h, axis, scheme='upwind1', limiter='van_leer', pad_mode='edge'):
    """Return (d_pos, d_neg): df/dx for flow in the +axis and the -axis direction.

    The caller blends the two with its upwind weight. For 'central' both are the same.
    """
    pad = [(0, 0)] * f.ndim
    pad[axis] = (2, 2)
    if pad_mode == 'odd':
        # Odd reflection about the end samples, which are zero wall faces: f_{-k} = -f_{k}
        fp = jnp.pad(f, pad, mode='reflect')
        n_all = fp.shape[axis]
        sign = jnp.ones(n_all, dtype=f.dtype).at[:2].set(-1.0).at[-2:].set(-1.0)
        shape = [1] * f.ndim
        shape[axis] = n_all
        fp = fp * sign.reshape(shape)
    else:
        fp = jnp.pad(f, pad, mode=pad_mode)
    n = f.shape[axis]

    def sh(k):  # f_{i+k}
        return jnp.take(fp, jnp.arange(2 + k, 2 + k + n), axis=axis)

    fm2, fm1, f0, fp1, fp2 = sh(-2), sh(-1), f, sh(1), sh(2)
    if scheme == 'central':
        d = (fp1 - fm1) / (2.0 * h)
        return d, d
    # +direction: faces i+1/2 and i-1/2 reconstructed from the left
    face_p = f0 + 0.5 * _slope(fp1 - f0, f0 - fm1, scheme, limiter)
    face_m = fm1 + 0.5 * _slope(f0 - fm1, fm1 - fm2, scheme, limiter)
    d_pos = (face_p - face_m) / h
    # -direction: faces i+1/2 and i-1/2 reconstructed from the right
    face_p = fp1 - 0.5 * _slope(fp1 - f0, fp2 - fp1, scheme, limiter)
    face_m = f0 - 0.5 * _slope(f0 - fm1, fp1 - f0, scheme, limiter)
    d_neg = (face_p - face_m) / h
    return d_pos, d_neg
