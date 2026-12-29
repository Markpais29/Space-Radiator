"""Piece 3: two discs and spin. What turning the satellite does to it, the axle and the oil.

Axes used throughout, fixed to the satellite:
    x  toward the Sun (solar wings face it, discs are edge-on to it)
    y  along the solar wings
    z  along the disc axle
"""
from dataclasses import dataclass

import numpy as np

from .structure import Build

CMG_MOMENTUM = 4760.0   # N m s, one space-station control moment gyro (NASA NTRS 20100021932)
CMG_TORQUE = 258.0      # N m, the most it can push
POISSON = 0.3


# ---------------------------------------------------------------- loads on the hardware

def gyro_torque(momentum, turn_rate):
    """Torque needed to swing a spinning disc's axis at `turn_rate` (rad/s)."""
    return momentum * turn_rate


def momentum_change(momentum, angle):
    """Momentum someone has to supply to point a spinning disc `angle` radians away."""
    return 2 * momentum * np.sin(angle / 2)


def hub_stress(disc, rotor, b=Build()):
    """Worst tension in the skin (hoop stress at the hub), Pa. Ignores help from the spokes."""
    w, R, a = disc.omega, disc.radius, disc.r[0]
    density = (rotor.skin + rotor.film) / (disc.area * b.skin_thickness)
    rim_load = (rotor.gutter + rotor.pool + rotor.pumps) * w**2 * R / (
        2 * np.pi * R * b.skin_thickness)
    spin = (3 + POISSON) / 4 * density * w**2 * (R**2 + (1 - POISSON) / (3 + POISSON) * a**2)
    return spin + 2 * rim_load * R**2 / (R**2 - a**2)


def tilt_stiffness(disc, rotor, b=Build()):
    """How hard the leaning spokes resist the disc tipping on its axle, N m/rad."""
    span = np.hypot(disc.radius, b.brace)
    area = np.pi * (rotor.spoke_bore + b.spoke_wall) * b.spoke_wall
    return b.spokes / 2 * b.spoke_modulus * area / span * (b.brace / span) ** 2 * disc.radius**2


# ---------------------------------------------------------------- does the oil stay put?

def film_lift(disc, turn_rate):
    """Peak acceleration trying to pull the film off the rim in a turn, m/s2 (Coriolis)."""
    return 2 * turn_rate * disc.omega * disc.radius


def film_growth(disc, turn_rate):
    """How much a ripple can grow (in e-folds) while it is being pulled, before the disc has
    turned half way round and the pull reverses. Far below 1 means the film stays flat."""
    f, T = disc.fluid, disc.T[-1]
    rho = f.density(T)
    rate = disc.h[-1] ** 3 * (rho * film_lift(disc, turn_rate)) ** 2 / (
        12 * rho * f.viscosity(T) * f.surface_tension(T))
    return rate * np.pi / disc.omega


def pool_tilt(disc, turn_rate):
    """How far the pool in the gutter leans, rad. Spin gravity is so strong it barely moves."""
    return film_lift(disc, turn_rate) / (disc.omega**2 * disc.radius)


# ---------------------------------------------------------------- turning the satellite

@dataclass(frozen=True)
class Satellite:
    """Everything except the discs, plus the gyro that steers it."""
    wing_mass: float = 800.0        # kg, 210 kW of solar array
    wing_span: float = 75.0         # m, SpaceX's figure
    wing_chord: float = 8.0         # m
    bus_mass: float = 1000.0        # kg, compute and structure
    bus_size: float = 2.5           # m
    torque_limit: float = CMG_TORQUE        # steered by one space-station gyro
    momentum_limit: float = CMG_MOMENTUM    # how much it can soak up before it is full


def body_inertia(sat, discs):
    """Principal moments (x, y, z) about the centre. `discs` is a list of (disc, rotor, z)."""
    wing, bus = sat.wing_mass / 12, sat.bus_mass * sat.bus_size**2 / 6
    J = np.array([wing * sat.wing_span**2 + bus,
                  wing * sat.wing_chord**2 + bus,
                  wing * (sat.wing_span**2 + sat.wing_chord**2) + bus])
    for _, rotor, z in discs:   # free to turn about z, so they add nothing there
        J[:2] += rotor.inertia / 2 + rotor.mass * z**2
    return J


def turn_profile(t, angle, duration):
    """Smooth start and stop: angle, rate and acceleration."""
    s = np.clip(t / duration, 0, 1)
    moving = (t >= 0) & (t <= duration)
    k = np.pi / duration
    return (angle * (s - np.sin(2 * np.pi * s) / (2 * np.pi)),
            moving * angle / duration * (1 - np.cos(2 * k * t)),
            moving * angle / duration * 2 * k * np.sin(2 * k * t))


@dataclass
class Turn:
    t: np.ndarray           # s
    attitude: np.ndarray    # quaternion (w, x, y, z) at each time
    asked: np.ndarray       # rad, the angle about x it was told to have
    error: np.ndarray       # rad, how far off it is pointing
    rate: np.ndarray        # rad/s about x, y, z
    gyro: np.ndarray        # N m s held by the steering gyro, along x, y, z

    @property
    def stored(self):
        """How full the steering gyro is, N m s."""
        return np.linalg.norm(self.gyro, axis=1)

    def total_momentum(self, J, spin):
        """Discs + body + steering gyro, in fixed directions. Should never change."""
        inside = J * self.rate + self.gyro + np.array([0, 0, spin])
        w, v = self.attitude[:, :1], self.attitude[:, 1:]
        t = 2 * np.cross(v, inside)
        return inside + w * t + np.cross(v, t)


def simulate_turn(J, spin, known_spin, sat=Satellite(), angle=np.radians(30), duration=180.0,
                  hold=180.0, model_error=0.05, bandwidth=0.1, damping=0.8, dt=0.05, every=20):
    """Tell the satellite to turn about the Sun line (x) and hold, and see what it does.

    `spin` is the leftover disc momentum along z: near zero for a matched pair, all of it for
    one disc. Both versions get the same steering gyro and the same controller, which knows
    about `known_spin` and corrects for it, but believes an inertia `model_error` too high.
    No outside torque acts, so total momentum is conserved and the tests check that.
    """
    disc_spin, believed_spin = np.array([0, 0, spin]), np.array([0, 0, known_spin])
    believed_J = J * (1 + model_error)

    def error(t, q):
        a = turn_profile(t, angle, duration)[0]
        e = _multiply(np.array([np.cos(a / 2), -np.sin(a / 2), 0, 0]), q)
        return e * np.sign(e[0])

    def steer(t, q, w, store):
        _, rate, acc = turn_profile(t, angle, duration)
        want = np.array([rate, 0, 0])
        push = (believed_J * (np.array([acc, 0, 0]) - bandwidth**2 * 2 * error(t, q)[1:]
                              - 2 * damping * bandwidth * (w - want))
                + np.cross(w, believed_J * w + believed_spin + store))
        size = np.linalg.norm(push)
        if size > sat.torque_limit:
            push = push * sat.torque_limit / size
        full = np.linalg.norm(store)
        if full >= sat.momentum_limit:      # gyro is full: drop any push that fills it more
            along = push @ store / full
            push = push - min(0.0, along) * store / full
        return push

    def rates(t, y):
        q, w, store = y[:4], y[4:7], y[7:]
        push = steer(t, q, w, store)
        dw = (push - np.cross(w, J * w + disc_spin + store)) / J
        return np.concatenate([0.5 * _multiply(q, np.array([0, *w])), dw, -push])

    y = np.zeros(10)
    y[0] = 1.0
    rows = []
    for i in range(int(round((duration + hold) / dt)) + 1):
        t = i * dt
        if i % every == 0:
            e = error(t, y[:4])
            rows.append((t, *y[:4], turn_profile(t, angle, duration)[0],
                         2 * np.arcsin(min(1.0, np.linalg.norm(e[1:]))), *y[4:]))
        k1 = rates(t, y)
        k2 = rates(t + dt / 2, y + dt / 2 * k1)
        k3 = rates(t + dt / 2, y + dt / 2 * k2)
        k4 = rates(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[:4] /= np.linalg.norm(y[:4])
    rows = np.array(rows)
    return Turn(rows[:, 0], rows[:, 1:5], rows[:, 5], rows[:, 6], rows[:, 7:10], rows[:, 10:])


def _multiply(p, q):
    a, b, c, d = p
    e, f, g, h = q
    return np.array([a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g,
                     a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e])
