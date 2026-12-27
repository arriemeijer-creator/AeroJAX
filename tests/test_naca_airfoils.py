"""Tests of the NACA airfoil geometry: outline, signed distance, masks, and derivatives."""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import solver  # noqa: F401  (solver.config sets jax_enable_x64, so the fixture below comes after it)
from obstacles import naca_airfoils as naca

NAMES = [c['designation'] for c in naca.NACA_AIRFOILS.values()] + ['23112']


@pytest.fixture(autouse=True, params=[True, False], ids=['float64', 'float32'])
def x64(request):
    """Each test runs in both precisions. The solver uses float32 by default."""
    before = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', request.param)
    yield request.param
    jax.config.update('jax_enable_x64', before)


def params(name, chord=1.0, angle=0.0, x=0.0, y=0.0):
    return naca.NACAParams(f'{len(name)}-digit', name, chord, angle, x, y)


def reference(name, n=4001):
    """Dense closed outline in chord units, written with NumPy only."""
    x = np.sin(np.linspace(0, np.pi / 2, n))**2
    t = int(name[-2:]) / 100
    if len(name) == 4:
        m, p = int(name[0]) / 100, int(name[1]) / 10
        if m == 0:
            yc, dy = 0 * x, 0 * x
        else:
            f = x < p
            q = np.where(f, p, 1 - p)
            yc = m / q**2 * (np.where(f, 0, 1 - 2 * p) + 2 * p * x - x**2)
            dy = 2 * m / q**2 * (p - x)
    else:
        r, k1, k21 = {'230': (0.2025, 15.957, 0), '231': (0.2170, 15.793, 0.00677)}[name[:3]]
        s = np.where(x < r, 1, k21)
        yc = k1 / 6 * (s * (x - r)**3 - k21 * (1 - r)**3 * x - r**3 * x + r**3)
        dy = k1 / 6 * (3 * s * (x - r)**2 - k21 * (1 - r)**3 - r**3)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    c, s = 1 / np.hypot(1, dy), dy / np.hypot(1, dy)
    upper, lower = np.stack([x - yt * s, yc + yt * c], 1), np.stack([x + yt * s, yc - yt * c], 1)
    edge = lower[-1] + np.linspace(0, 1, 50)[:, None] * (upper[-1] - lower[-1])
    return np.concatenate([upper, edge[::-1], lower[::-1]])


def reference_distance(points, outline):
    d = np.array([np.hypot(*(outline - q).T).min() for q in points])
    a, b = outline, np.roll(outline, -1, 0)
    inside = []
    for x, y in points:
        hit = (a[:, 1] <= y) != (b[:, 1] <= y)
        xc = a[hit, 0] + (y - a[hit, 1]) * (b[hit, 0] - a[hit, 0]) / (b[hit, 1] - a[hit, 1])
        inside.append(np.sum(xc > x) % 2 == 1)
    return np.where(inside, -d, d)


@pytest.mark.parametrize('name', NAMES)
def test_signed_distance_agrees_with_dense_outline(name):
    rng = np.random.default_rng(0)
    points = np.concatenate([rng.uniform([-0.3, -0.3], [1.3, 0.3], (300, 2)),
                             rng.uniform([-0.02, -0.03], [0.05, 0.05], (150, 2)),
                             rng.uniform([0.95, -0.02], [1.03, 0.02], (150, 2))])
    ref = reference_distance(points, reference(name))
    chord, angle, x0, y0 = 0.3, 10.0, 2.0, 1.5
    a = np.radians(-angle)  # A positive angle turns the nose up
    gx = x0 + chord * (points[:, 0] * np.cos(a) - points[:, 1] * np.sin(a))
    gy = y0 + chord * (points[:, 0] * np.sin(a) + points[:, 1] * np.cos(a))
    d = np.array(naca.naca_distance(jnp.array(gx), jnp.array(gy), params(name, chord, angle, x0, y0))) / chord
    assert np.abs(d - ref).max() < 2e-4
    clear = np.abs(ref) > 2e-4
    assert np.array_equal(d[clear] < 0, ref[clear] < 0)


@pytest.mark.parametrize('name', NAMES)
def test_thickness_and_finite_values_on_all_grid_points(name):
    # The grid has nodes exactly on the leading edge, on the trailing edge, and on the chord line
    h = 1 / 500
    X, Y = jnp.meshgrid(jnp.arange(-100, 600) * h, jnp.arange(-100, 101) * h, indexing='ij')
    d = np.array(naca.naca_distance(X, Y, params(name)))
    assert np.isfinite(d).all()
    thickness = (d < 0).sum(1).max() * h
    assert abs(thickness - int(name[-2:]) / 100) < 2.5 * h
    # A distance changes by no more than the distance between the points: no jump at the surface
    assert np.abs(np.diff(d, axis=0)).max() < 1.01 * h
    assert np.abs(np.diff(d, axis=1)).max() < 1.01 * h


def test_23012_agrees_with_published_coordinates():
    # UIUC airfoil database, https://m-selig.ae.illinois.edu/ads/coord/naca23012.dat (selected rows)
    points = np.array([
        [1.00003, 0.00126], [0.90482, 0.01602], [0.79449, 0.03145], [0.70417, 0.04285], [0.60496, 0.05405],
        [0.50117, 0.06397], [0.39733, 0.07150], [0.29796, 0.07554], [0.25131, 0.07597], [0.20738, 0.07524],
        [0.16604, 0.07320], [0.12732, 0.06915], [0.09230, 0.06265], [0.06203, 0.05382], [0.03730, 0.04324],
        [0.01865, 0.03176], [0.00628, 0.02030], [0.00015, 0.00956], [0.0, 0.0],
        [0.00533, -0.00792], [0.01557, -0.01401], [0.03029, -0.01870], [0.04915, -0.02248], [0.09868, -0.02922],
        [0.16483, -0.03660], [0.20483, -0.04016], [0.29531, -0.04446], [0.39476, -0.04482], [0.49883, -0.04188],
        [0.60296, -0.03655], [0.70257, -0.02975], [0.79330, -0.02235], [0.90420, -0.01180], [0.99997, -0.00126]])
    d = naca.naca_distance(jnp.array(points[:, 0]), jnp.array(points[:, 1]), params('23012'))
    assert np.abs(np.array(d)).max() < 1e-4


@pytest.mark.parametrize('line', sorted(naca.NACA_5DIGIT_MEAN_LINES))
def test_5digit_mean_lines_have_their_design_properties(line):
    """Thin-airfoil theory finds an error in a tabulated constant."""
    position, reflex = line
    theta = (np.arange(500) + 0.5) * np.pi / 500
    x = jnp.array((1 - np.cos(theta)) / 2)
    xu, yu, xl, yl = map(np.array, naca.generate_naca_5digit(x, 0.3, position / 20, reflex, 0.0))
    slope = np.gradient(yu, xu)
    design_lift = 2 * np.pi * np.mean(slope * np.cos(theta))
    moment = np.pi / 2 * np.mean(slope * (np.cos(2 * theta) - np.cos(theta)))
    assert abs(design_lift - 0.3) < 0.01
    assert abs(xu[np.argmax(yu)] - position / 20) < 0.005
    if reflex:
        assert abs(moment) < 0.002  # A reflexed line has no moment about the quarter chord


def test_designations():
    assert naca.parse_naca_5digit('NACA 23012') == (pytest.approx(0.3), pytest.approx(0.15), 0, pytest.approx(0.12))
    assert naca.parse_naca_5digit('23112')[2] == 1
    for bad in ('26012', '23212', '20012', '2412'):
        with pytest.raises(ValueError):
            naca.parse_naca_5digit(bad)
    with pytest.raises(ValueError):
        naca.parse_naca_4digit('2012')


@pytest.mark.parametrize('name', ['NACA 0012', 'NACA 23012'])
def test_mask_generator(name):
    from solver.simulation.mask_generator import _compute_mask
    X, Y = jnp.meshgrid(jnp.linspace(0, 3, 301), jnp.linspace(0, 1, 101), indexing='ij')
    fake = SimpleNamespace(
        grid=SimpleNamespace(X=X, Y=Y),
        sim_params=SimpleNamespace(flow_type='von_karman', obstacle_type='naca_airfoil', naca_airfoil=name,
                                   naca_chord=1.0, naca_angle=0.0, naca_x=1.0, naca_y=0.5, eps=0.01))
    mask = np.array(_compute_mask(fake))
    assert np.isfinite(mask).all()
    assert 0.09 < (1 - mask).sum(1).max() * 0.01 < 0.13
    # The mask of the LBM solver uses the same distance
    lbm = np.array(naca.create_naca_mask(X, Y, params(name.split()[1], 1.0, 0.0, 1.0, 0.5), 0.01))
    assert np.allclose(mask, lbm, atol=1e-5)


def test_solver_applies_the_selected_airfoil():
    """The "Apply" button of the GUI calls set_obstacle_type with these parameters."""
    from solver.params import FlowParams, GeometryParams, GridParams, SimulationParams
    from solver.simulation.base_solver import BaselineSolver
    s = BaselineSolver(GridParams(nx=96, ny=48, lx=6.0, ly=3.0), FlowParams(Re=100.0, U_inf=1.0),
                       GeometryParams(center_x=jnp.array(1.5), center_y=jnp.array(1.5), radius=jnp.array(0.2)),
                       SimulationParams(eps=0.01, obstacle_type='naca_airfoil', naca_airfoil='NACA 0012', naca_x=1.5, naca_y=1.5,
                                        naca_chord=1.0, naca_angle=0.0, adaptive_dt=False), dt=0.001)
    s.set_obstacle_type('naca_airfoil', airfoil='NACA 23012', chord=2.0, angle=5.0, x=1.0, y=1.4)
    q = s.sim_params
    assert (q.naca_airfoil, q.naca_chord, q.naca_angle, q.naca_x, q.naca_y) == ('NACA 23012', 2.0, 5.0, 1.0, 1.4)
    expected = naca.create_naca_mask(s.grid.X, s.grid.Y, params('23012', 2.0, 5.0, 1.0, 1.4), q.eps)
    assert np.allclose(np.array(s.mask), np.array(expected), atol=1e-5)


@pytest.mark.parametrize('shape', [(0.02, 0.4, 0.12), (0.0, 0.0, 0.12)])
def test_derivative_agrees_with_differences(shape, x64):
    X, Y = jnp.meshgrid(jnp.linspace(-0.2, 1.2, 57), jnp.linspace(-0.2, 0.21, 21), indexing='ij')

    # No row is on the symmetry line: the nearest surface changes there, and the distance has a kink
    def f(q):  # angle, camber, thickness
        d = naca.naca_surface_distance(X, Y, 1.0, q[0], 0.0, 0.0, q[1], shape[1], q[2])
        return jnp.mean(jax.nn.sigmoid(-d / 0.02))

    q = jnp.array([4.0, shape[0], shape[2]])
    g = np.array(jax.grad(f)(q))
    assert np.isfinite(g).all()
    if x64:
        steps = np.diag([1e-4, 1e-6, 1e-6])
        ref = np.array([(f(q + s) - f(q - s)) / (2 * s.max()) for s in steps])
        assert np.allclose(g, ref, rtol=2e-3)
