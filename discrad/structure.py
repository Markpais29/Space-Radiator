"""The spinning hardware: skin, gutter, hollow spokes and rim pumps of one disc.

Layout: a thin carbon skin carries the film on its outward face. A C-shaped gutter with a
catch lip is fixed to the rim and spins with it, so oil slides in at film speed and never has
to be caught. Small pumps in the gutter push the oil back to the hub through hollow spokes.
The spokes lean back to a second hub flange, like a bicycle wheel. That brace matters: a bare
spinning membrane cannot be steered by its hub, because its tilt mode sits exactly at the
spin frequency.
"""
from dataclasses import dataclass

import numpy as np

from .disc import HUB_RADIUS


@dataclass(frozen=True)
class Build:
    skin: float = 0.63              # kg/m2: 0.3 mm carbon skin (0.48) + thin coatings (0.15)
    gutter_shell: float = 0.13      # kg/m: 16 cm of 0.5 mm carbon, bent into a C with a lip
    gutter_width: float = 0.03      # m, pool width along the axle
    pool_at_spoke: float = 0.005    # m, depth kept over each pump inlet
    spokes: int = 8
    spoke_wall: float = 0.6e-3      # m
    brace: float = 0.5              # m, how far behind the disc the spokes meet the axle
    skin_thickness: float = 0.3e-3  # m
    carbon: float = 1600.0          # kg/m3
    spoke_modulus: float = 100e9    # Pa, mostly lengthwise fibre
    swirl: float = 1.35             # assumed extra spoke friction, because spin stirs the oil
    pump_efficiency: float = 0.5
    pump_mass_per_watt: float = 7e-3    # kg per electrical W
    pump_mass_each: float = 0.2     # kg
    power_penalty: float = 1 / 75.0     # kg of satellite per W used (SpaceX: 75 kW per ton)


@dataclass
class Rotor:
    """Everything that spins on one side of the satellite. SI units."""
    skin: np.ndarray
    film: np.ndarray
    gutter: np.ndarray
    pool: np.ndarray
    spokes: np.ndarray
    spoke_oil: np.ndarray
    pumps: np.ndarray
    spoke_bore: np.ndarray      # m, inner diameter
    pool_depth: np.ndarray      # m, deepest point between spokes
    pump_power: np.ndarray      # W electrical
    head: np.ndarray            # Pa, against centrifugal pull
    friction: np.ndarray        # Pa, in the spokes
    inertia: np.ndarray         # kg m2 about the axle
    momentum: np.ndarray        # N m s

    @property
    def dry_mass(self):
        return self.skin + self.gutter + self.spokes + self.pumps

    @property
    def oil_mass(self):
        return self.film + self.pool + self.spoke_oil

    @property
    def mass(self):
        return self.dry_mass + self.oil_mass


def _gutter_pool(nu, per_length, half_arc, gravity, b, steps=60):
    """Oil lying in the gutter between a pump inlet and the midpoint to the next one.

    It creeps along the rim, driven by the slope of its own surface under spin gravity and
    held back by the floor and both side walls. Returns (volume m3, deepest point m).
    """
    def slope(x, z):    # x runs from the pump inlet (0) to the midpoint (half_arc)
        flow = per_length * (half_arc - x)
        small, large = np.minimum(2 * z, b.gutter_width), np.maximum(2 * z, b.gutter_width)
        duct = small**3 * large / 12 * (1 - 0.63 * small / large
                                        * (1 - (small / large) ** 4 / 12))
        return nu * flow / (gravity * duct / 2)     # an open channel is half a closed duct 2z tall

    dx = half_arc / steps
    z = np.full(np.shape(half_arc), b.pool_at_spoke) + 0.0
    area = 0.0
    for i in range(steps):
        x = i * dx
        k1 = slope(x, z)
        k2 = slope(x + dx, z + dx * k1)
        new = z + dx * (k1 + k2) / 2
        area = area + dx * (z + new) / 2
        z = new
    return area * b.gutter_width, z


def build_rotor(disc, b=Build()):
    f, R, w = disc.fluid, disc.radius, disc.omega
    T = disc.T[-1]                       # oil leaves at the rim temperature
    rho, nu = f.density(T), f.viscosity(T)
    vdot = disc.mdot / rho

    per_length = vdot / (2 * np.pi * R)
    pool, z0 = _gutter_pool(nu, per_length, np.pi * R / b.spokes, w**2 * R, b)
    pool = pool * rho * 2 * b.spokes

    # Spoke bore that minimises (oil carried + satellite mass needed to power the friction).
    q = vdot / b.spokes
    mu = rho * nu
    a = (16 * b.swirl * mu * q**2 * b.power_penalty
         / (np.pi**2 * rho * b.pump_efficiency)) ** (1 / 6)
    length = R - HUB_RADIUS
    friction = 8 * b.swirl * mu * length * q / (np.pi * a**4)
    spoke_oil = b.spokes * rho * np.pi * a**2 * length
    spokes = b.spokes * b.carbon * 2 * np.pi * (a + b.spoke_wall / 2) * b.spoke_wall * length

    head = 0.5 * rho * w**2 * (R**2 - HUB_RADIUS**2)
    power = vdot * (head + friction) / b.pump_efficiency
    pumps = b.pump_mass_per_watt * power + b.pump_mass_each * b.spokes

    skin = b.skin * np.pi * R**2
    gutter = b.gutter_shell * 2 * np.pi * R
    film = disc.film_mass
    inertia = (skin * R**2 / 2 + disc.film_inertia + (gutter + pool + pumps) * R**2
               + (spokes + spoke_oil) * (R**2 + R * HUB_RADIUS + HUB_RADIUS**2) / 3)
    return Rotor(skin, film, gutter, pool, spokes, spoke_oil, pumps, 2 * a, z0, power, head,
                 friction, inertia, inertia * w)
