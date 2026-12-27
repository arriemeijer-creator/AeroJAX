import jax.numpy as jnp
import jax
from dataclasses import dataclass
from typing import Tuple, Dict

# The solver imports this name. If the import fails, set_obstacle_type ignores the airfoil parameters.
NACA_AVAILABLE = True

@dataclass
class NACAParams:
    """Parameters for NACA airfoil generation"""
    airfoil_type: str  # '4-digit' or '5-digit'
    designation: str   # e.g., '2412' or '23012'
    chord_length: float
    angle_of_attack: float  # degrees
    position_x: float
    position_y: float

def parse_naca_4digit(designation: str) -> Tuple[float, float, float]:
    """Parse NACA 4-digit designation: maximum camber, its position, and thickness (fractions of the chord)"""
    # Extract just the digits from the designation
    digits = ''.join(filter(str.isdigit, designation))
    if len(digits) != 4:
        raise ValueError(f"Invalid 4-digit NACA designation: {designation}")
    
    m = int(digits[0]) / 100.0  # Maximum camber
    p = int(digits[1]) / 10.0   # Position of maximum camber
    t = int(digits[2:]) / 100.0 # Maximum thickness
    if m > 0 and p == 0:
        raise ValueError(f"NACA designation with camber but no camber position: {designation}")
    return m, p, t

# Mean lines of the 5-digit series for a design lift coefficient of 0.3 (Jacobs and Pinkerton,
# NACA Report 537; Abbott and von Doenhoff, "Theory of Wing Sections").
# Key: (second digit, third digit). Value: (r, k1, k2/k1). Third digit: 0 = standard, 1 = reflexed.
NACA_5DIGIT_MEAN_LINES = {
    (1, 0): (0.0580, 361.400, 0.0),
    (2, 0): (0.1260, 51.640, 0.0),
    (3, 0): (0.2025, 15.957, 0.0),
    (4, 0): (0.2900, 6.643, 0.0),
    (5, 0): (0.3910, 3.230, 0.0),
    (2, 1): (0.1300, 51.990, 0.000764),
    (3, 1): (0.2170, 15.793, 0.00677),
    (4, 1): (0.3180, 6.520, 0.0303),
    (5, 1): (0.4410, 3.191, 0.1355),
}

def parse_naca_5digit(designation: str) -> Tuple[float, float, int, float]:
    """Parse NACA 5-digit designation: design lift coefficient, position of maximum camber,
    reflex flag (0 or 1), and thickness. Example: 23012 gives (0.3, 0.15, 0, 0.12)."""
    # Extract just the digits from the designation
    digits = ''.join(filter(str.isdigit, designation))
    if len(digits) != 5:
        raise ValueError(f"Invalid 5-digit NACA designation: {designation}")
    if (int(digits[1]), int(digits[2])) not in NACA_5DIGIT_MEAN_LINES:
        raise ValueError(f"NACA designation without a tabulated mean line: {designation}")
    
    cl = int(digits[0]) * 3 / 20.0  # Design lift coefficient
    p = int(digits[1]) / 20.0       # Position of maximum camber
    reflex = int(digits[2])         # 0 = standard mean line, 1 = reflexed mean line
    t = int(digits[3:]) / 100.0     # Maximum thickness
    return cl, p, reflex, t

def _surfaces(x: jnp.ndarray, yc: jnp.ndarray, dyc_dx: jnp.ndarray, t: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Upper and lower surface: the thickness distribution, normal to the camber line"""
    yt = 5 * t * (0.2969 * jnp.sqrt(jnp.abs(x)) - 0.1260 * x - 
                  0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)
    theta = jnp.arctan(dyc_dx)
    return (x - yt * jnp.sin(theta), yc + yt * jnp.cos(theta),
            x + yt * jnp.sin(theta), yc - yt * jnp.cos(theta))

@jax.jit
def generate_naca_4digit(x: jnp.ndarray, m: float, p: float, t: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate NACA 4-digit airfoil coordinates"""
    # A symmetric airfoil has p = 0: no point uses the front formula, but it must stay finite
    front = x < p
    p_front = jnp.where(p > 0, p, 1.0)
    yc = jnp.where(front,
                  m / p_front**2 * (2 * p * x - x**2),
                  m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
    dyc_dx = jnp.where(front,
                      2 * m / p_front**2 * (p - x),
                      2 * m / (1 - p)**2 * (p - x))
    return _surfaces(x, yc, dyc_dx, t)

def generate_naca_5digit(x: jnp.ndarray, cl: float, p: float, reflex: int, t: float) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generate NACA 5-digit airfoil coordinates. The parameters are those of parse_naca_5digit;
    p and reflex select a tabulated mean line and must be Python numbers."""
    r, k1, k21 = NACA_5DIGIT_MEAN_LINES[(round(p * 20), int(reflex))]
    k = k1 / 6 * cl / 0.3  # The camber is proportional to the design lift coefficient
    tail = k21 * (1 - r)**3 + r**3
    front = x < r
    yc = k * (jnp.where(front, 1.0, k21) * (x - r)**3 - tail * x + r**3)
    dyc_dx = k * (3 * jnp.where(front, 1.0, k21) * (x - r)**2 - tail)
    return _surfaces(x, yc, dyc_dx, t)

# Points on each surface of the outline. They are dense at the two edges. The largest gap between
# the polygon and the curve is about 4e-5 chord for a thickness of 12 %, at the leading edge.
_OUTLINE_POINTS = 129

def _outline_x() -> jnp.ndarray:
    return jnp.sin(jnp.linspace(0.0, jnp.pi / 2, _OUTLINE_POINTS))**2

@jax.jit
def _outline_distance(X: jnp.ndarray, Y: jnp.ndarray, chord_length: float, angle_of_attack: float,
                      position_x: float, position_y: float,
                      xu: jnp.ndarray, yu: jnp.ndarray, xl: jnp.ndarray, yl: jnp.ndarray) -> jnp.ndarray:
    """Signed distance (negative inside) to the closed outline of an airfoil.
    The surfaces are in chord units and go from the leading edge to the trailing edge."""
    # Grid points in the frame of the airfoil, in chord units (positive angle = nose UP)
    angle_rad = jnp.radians(angle_of_attack)
    dx, dy = (X - position_x) / chord_length, (Y - position_y) / chord_length
    xg = dx * jnp.cos(angle_rad) - dy * jnp.sin(angle_rad)
    yg = dx * jnp.sin(angle_rad) + dy * jnp.cos(angle_rad)
    
    # Closed polygon: upper surface, trailing edge, lower surface. The leading edge is not repeated.
    x1 = jnp.concatenate([xu, xl[:0:-1]])
    y1 = jnp.concatenate([yu, yl[:0:-1]])
    x2, y2 = jnp.roll(x1, -1), jnp.roll(y1, -1)
    
    def distance_sq(i):
        ex, ey = x2[i] - x1[i], y2[i] - y1[i]
        wx, wy = xg - x1[i], yg - y1[i]
        length_sq = ex**2 + ey**2
        u = jnp.clip((wx * ex + wy * ey) / jnp.where(length_sq > 0, length_sq, 1.0), 0.0, 1.0)
        return (wx - u * ex)**2 + (wy - u * ey)**2
    
    def visit(carry, i):
        best, nearest, inside = carry
        d = distance_sq(i)
        nearest = jnp.where(d < best, i, nearest)
        # Each edge that a ray from the point in the direction +x crosses changes the side
        up = y2[i] > y1[i]
        crosses = (y1[i] <= yg) != (y2[i] <= yg)
        left = (x2[i] - x1[i]) * (yg - y1[i]) - (y2[i] - y1[i]) * (xg - x1[i])
        inside = inside ^ (crosses & jnp.where(up, left > 0, left < 0))
        return (jnp.minimum(best, d), nearest, inside), None
    
    # The search has no derivative. The distance to the nearest edge has it.
    start = (jnp.full_like(xg, jnp.inf), jnp.zeros(xg.shape, dtype=jnp.int32), jnp.zeros(xg.shape, dtype=bool))
    (_, nearest, inside), _ = jax.lax.scan(visit, jax.lax.stop_gradient(start), jnp.arange(x1.size, dtype=jnp.int32))
    d = distance_sq(nearest)
    dist = jnp.where(d > 0, jnp.sqrt(jnp.where(d > 0, d, 1.0)), 0.0) * chord_length
    return jnp.where(inside, -dist, dist)

@jax.jit
def naca_surface_distance(X: jnp.ndarray, Y: jnp.ndarray, chord_length: float, angle_of_attack: float,
                         position_x: float, position_y: float, m: float, p: float, t: float) -> jnp.ndarray:
    """Signed distance (negative inside) to the surface of a NACA 4-digit airfoil"""
    return _outline_distance(X, Y, chord_length, angle_of_attack, position_x, position_y,
                             *generate_naca_4digit(_outline_x(), m, p, t))

def naca_distance(X: jnp.ndarray, Y: jnp.ndarray, params: NACAParams) -> jnp.ndarray:
    """Signed distance (negative inside) to the surface of a NACA 4-digit or 5-digit airfoil"""
    if params.airfoil_type == '4-digit':
        surfaces = generate_naca_4digit(_outline_x(), *parse_naca_4digit(params.designation))
    elif params.airfoil_type == '5-digit':
        surfaces = generate_naca_5digit(_outline_x(), *parse_naca_5digit(params.designation))
    else:
        raise ValueError(f"Unsupported airfoil type: {params.airfoil_type}")
    return _outline_distance(X, Y, params.chord_length, params.angle_of_attack,
                             params.position_x, params.position_y, *surfaces)

def create_naca_mask(X: jnp.ndarray, Y: jnp.ndarray, params: NACAParams, eps: float = 0.05) -> jnp.ndarray:
    """Create SDF mask for NACA airfoil (1 = fluid, 0 = solid)"""
    return jax.nn.sigmoid(naca_distance(X, Y, params) / eps)

# Predefined airfoil configurations
NACA_AIRFOILS = {
    'NACA 0012': {'type': '4-digit', 'designation': '0012', 'description': 'Symmetric 12% thickness'},
    'NACA 2412': {'type': '4-digit', 'designation': '2412', 'description': '2% camber, 12% thickness'},
    'NACA 4412': {'type': '4-digit', 'designation': '4412', 'description': '4% camber, 12% thickness'},
    'NACA 23012': {'type': '5-digit', 'designation': '23012', 'description': 'Design lift 0.3, 12% thickness'},
    'NACA 6412': {'type': '4-digit', 'designation': '6412', 'description': '6% camber, 12% thickness'},
    'NACA 0018': {'type': '4-digit', 'designation': '0018', 'description': 'Symmetric 18% thickness'},
    'NACA 2418': {'type': '4-digit', 'designation': '2418', 'description': '2% camber, 18% thickness'},
}

def get_default_naca_params(airfoil_name: str, chord_length: float = 0.5, angle_of_attack: float = 0.0,
                           position_x: float = 2.0, position_y: float = 2.25) -> NACAParams:
    """Get default parameters for a predefined NACA airfoil"""
    if airfoil_name not in NACA_AIRFOILS:
        raise ValueError(f"Unknown airfoil: {airfoil_name}")
    
    config = NACA_AIRFOILS[airfoil_name]
    return NACAParams(
        airfoil_type=config['type'],
        designation=config['designation'],
        chord_length=chord_length,
        angle_of_attack=angle_of_attack,
        position_x=position_x,
        position_y=position_y
    )
