"""Piece 2: one spinning disc. Film thickness, cooling along the radius, and size.

The film spreads under centrifugal pull against its own viscosity (a rotating Nusselt film).
Both faces radiate. Marching is done in temperature instead of radius: start at T_in at the
hub, and the disc simply ends where the film reaches T_out. That makes sizing a single pass
and lets every input be an array, so thousands of designs solve at once.
"""
from dataclasses import dataclass

import numpy as np

from .constants import SIGMA
from .radiation import PAINT, absorbed_per_face

HUB_RADIUS = 0.30   # m, where the film starts
GAP_RATIO = 1.6     # distance between the two discs / disc radius
NODES = 81


def coaxial_view_factor(gap_ratio=GAP_RATIO):
    """How much of one disc's inner view is filled by the other disc."""
    x = 2 + gap_ratio**2
    return 0.5 * (x - np.sqrt(x * x - 4))


def film_thickness(nu, vdot, omega, r):
    """Centrifugal pull balanced by viscous drag, m."""
    return (3 * nu * vdot / (2 * np.pi * omega**2 * r**2)) ** (1 / 3)


def surface_fluxes(T, h, fluid, coat=PAINT, view=0.0):
    """Net heat out of the film face and the back face (W/m2), and both surface temperatures.

    T is the flow-average film temperature. The coefficients are the exact fully developed
    solution for a film with a half-parabola velocity profile, cooled from both sides.
    """
    front, back = coat.film_eps(h), coat.eps
    env_f, env_b = absorbed_per_face(front, coat.alpha), absorbed_per_face(back, coat.alpha)
    rk = h / fluid.conductivity(T)
    ts = tw = T
    for _ in range(4):
        qf = front * SIGMA * ts**4 - env_f
        qb = (1 - view) * (back * SIGMA * tw**4 - env_b)
        ts = T - (0.2357 * qf - 0.1393 * qb) * rk
        tw = T + (0.1393 * qf - 0.4857 * qb) * rk
    return qf, qb, ts, tw


@dataclass
class Disc:
    """One disc of the pair. Arrays along axis 0 run from hub to rim."""
    fluid: object
    heat: np.ndarray
    omega: np.ndarray
    mdot: np.ndarray
    gap_ratio: float
    r: np.ndarray
    T: np.ndarray
    T_surface: np.ndarray
    h: np.ndarray

    @property
    def radius(self):
        return self.r[-1]

    @property
    def area(self):
        return np.pi * self.radius**2

    @property
    def gap(self):
        return self.gap_ratio * self.radius

    @property
    def rim_speed(self):
        return self.omega * self.radius

    def _over_area(self, f):
        return np.trapezoid(f * 2 * np.pi * self.r, self.r, axis=0)

    @property
    def film_mass(self):
        return self._over_area(self.fluid.density(self.T) * self.h)

    @property
    def film_inertia(self):
        return self._over_area(self.fluid.density(self.T) * self.h * self.r**2)

    @property
    def evaporation(self):
        """kg/s leaving the open film, which covers the outward face only."""
        return self._over_area(self.fluid.evaporation_flux(self.T_surface))

    @property
    def radial_speed(self):
        return self.mdot / (self.fluid.density(self.T) * 2 * np.pi * self.r * self.h)

    @property
    def transit_time(self):
        return np.trapezoid(1 / self.radial_speed, self.r, axis=0)

    @property
    def mean_radiating_temperature(self):
        """Uniform temperature that would radiate the same total."""
        return (self._over_area(self.T**4) / self._over_area(np.ones_like(self.r))) ** 0.25


def design_disc(fluid, heat, T_in, T_out, rpm, gap_ratio=GAP_RATIO, coat=PAINT,
                r_hub=HUB_RADIUS, nodes=NODES):
    """Size one disc so its film cools from T_in to T_out while shedding `heat` watts."""
    heat, T_in, T_out, rpm = np.broadcast_arrays(*(np.asarray(v, float) for v in
                                                   (heat, T_in, T_out, rpm)))
    omega = rpm * 2 * np.pi / 60
    # exact enthalpy drop, since heat capacity is linear in T
    mdot = heat / (fluid.heat_capacity(0.5 * (T_in + T_out)) * (T_in - T_out))
    view = coaxial_view_factor(gap_ratio)

    def thickness(T, r2):
        return film_thickness(fluid.viscosity(T), mdot / fluid.density(T), omega, np.sqrt(r2))

    def slope(T, r2):  # d(r^2)/dT
        qf, qb, _, _ = surface_fluxes(T, thickness(T, r2), fluid, coat, view)
        return -mdot * fluid.heat_capacity(T) / (np.pi * (qf + qb))

    s = np.linspace(0, 1, nodes).reshape((-1,) + (1,) * heat.ndim)
    T = T_in + (T_out - T_in) * s
    r2 = np.empty_like(T)
    r2[0] = r_hub**2
    for i in range(nodes - 1):  # classic RK4
        dT = T[i + 1] - T[i]
        k1 = slope(T[i], r2[i])
        k2 = slope(T[i] + dT / 2, r2[i] + dT / 2 * k1)
        k3 = slope(T[i] + dT / 2, r2[i] + dT / 2 * k2)
        k4 = slope(T[i + 1], r2[i] + dT * k3)
        r2[i + 1] = r2[i] + dT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    r = np.sqrt(r2)
    h = thickness(T, r2)
    ts = surface_fluxes(T, h, fluid, coat, view)[2]
    return Disc(fluid, heat, omega, mdot, gap_ratio, r, T, ts, h)
