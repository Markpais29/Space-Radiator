"""Piece 7: once around the Earth. What the discs do when the Sun goes away.

The clock starts at orbit noon, with the satellite between Earth and the Sun. Midnight is half
a period later. The orbit plane contains the Sun (beta = 0), which gives the longest shadow a
600 km orbit can have. A Sun-synchronous orbit like the one SpaceX plans sees far less of it.

The film is solved in full: rings of oil from hub to rim that each fill, drain, warm up and
cool down. That matters because cold oil is thick, and a thick film borrows oil from the tank.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .constants import ALBEDO, ALTITUDE, R_EARTH, SOLAR, earth_view_vertical, orbit_period
from .design import POWER, twin
from .disc import HUB_RADIUS, coaxial_view_factor, surface_fluxes
from .fluids import MEPH
from .radiation import PAINT
from .structure import Build, _gutter_pool

SUN_WIDTH = np.radians(0.533)   # how wide the Sun looks
ARRAY = 210e3                   # W, SpaceX's figure for AI1's solar array
SHADOW_POWER = 0.6              # share of compute kept running in shadow

# Batteries in low orbit cycle about 5,400 times a year, so only a slice is used each time.
BATTERY_DEPTH = 0.30            # NASA's low-orbit life tests use 20, 30 and 40% (NTRS 20070022412)
BATTERY_WH_PER_KG = 160.0       # assumed, whole pack
ROUND_TRIP = 0.90               # assumed, share of the charge that comes back out

GUTTER_WALL = 0.05              # m, 16 cm of shell = 3 floor + 2 x 5 walls + 3 lip
SAFE_DEPTH = 0.8 * GUTTER_WALL  # deepest pool that still leaves room to slosh
SAFE_PRESSURE = 2.0             # most the rim pumps can push, as a multiple of normal


# ---------------------------------------------------------------- the shadow

def shadow_half_angle(alt=ALTITUDE):
    """Half of the arc spent in Earth's shadow, rad."""
    return np.arcsin(R_EARTH / (R_EARTH + alt))


def eclipse_length(alt=ALTITUDE):
    """Sunset to sunrise, s."""
    return shadow_half_angle(alt) / np.pi * orbit_period(alt)


def sunlight(t, alt=ALTITUDE):
    """1 in full sun, 0 in shadow. Sunset itself takes about 9 seconds."""
    from_midnight = np.abs(np.mod(t / orbit_period(alt), 1.0) - 0.5) * 2 * np.pi
    return np.clip((from_midnight - shadow_half_angle(alt)) / SUN_WIDTH + 0.5, 0, 1)


def daylight_below(t, alt=ALTITUDE):
    """How brightly the ground under the satellite is lit: cosine of the Sun's angle there."""
    return np.maximum(0.0, np.cos(2 * np.pi * t / orbit_period(alt)))


# ---------------------------------------------------------------- power and flow plans

def steady(share):
    """The same share of the design value, all the time."""
    return lambda t: np.full(np.shape(t), float(share))


def throttled(share, ramp=120.0, alt=ALTITUDE):
    """Drop to `share` at sunset and come back at sunrise, taking `ramp` seconds each."""
    period, half = orbit_period(alt), eclipse_length(alt) / 2

    def plan(t):
        t = np.mod(np.asarray(t, float), period)
        down = np.clip((t - (period / 2 - half)) / ramp, 0, 1)
        up = np.clip((t - (period / 2 + half)) / ramp, 0, 1)
        return 1 - (1 - share) * (down - up)
    return plan


# ---------------------------------------------------------------- the oil loop

@dataclass(frozen=True)
class Loop:
    """What the film connects to. Estimates, not SpaceX data."""
    chips: float = 250e3        # J/K per disc: 50 kg of coolant, cold plates, boards
    returning: float = 40.0     # kg per disc on its way back: gutter, spokes, pipes, exchanger
    spare: float = 60.0         # kg per disc in the tank, for cold spells
    skin_cp: float = 900.0      # J/kg/K, carbon laminate
    exchanger: float = 0.8      # share of the coolant-to-oil temperature gap it closes


@dataclass
class Run:
    """What one disc does over time. Every array but `r` has time as its last axis."""
    t: np.ndarray           # s
    power: np.ndarray       # W, compute on the whole satellite
    flow: np.ndarray        # kg/s of oil sent to this disc
    hub: np.ndarray         # K, oil arriving at the hub
    rim: np.ndarray         # K, oil leaving the rim
    mean: np.ndarray        # K, the even temperature that would glow as brightly
    chips: np.ndarray       # K, coolant coming back from the chips
    film: np.ndarray        # kg of oil on this disc
    tank: np.ndarray        # kg of oil not on this disc
    rejected: np.ndarray    # W, net heat both discs lose to space
    rings: np.ndarray       # K, film temperature ring by ring
    r: np.ndarray           # m, middle of each ring


class _Film:
    """Rings of oil on one disc, plus the tank and the chips. State: kg/m2, K, K, K."""

    def __init__(self, disc, power, plan, flow, daylight, loop, build, coat, rings):
        self.d, self.f, self.loop, self.coat, self.n = disc, disc.fluid, loop, coat, rings
        self.power, self.plan, self.flow, self.daylight = power, plan, flow, daylight
        edge = np.linspace(disc.r[0], disc.radius, rings + 1)
        self.r = (edge[1:, None] + edge[:-1, None]) / 2
        self.area = np.pi * np.diff(edge**2)[:, None]
        self.skin = build.skin * loop.skin_cp
        self.view = coaxial_view_factor(disc.gap_ratio)
        self.oil = disc.film_mass + loop.returning + loop.spare

    def design_point(self):
        d, r = self.d, self.r[:, 0]
        cold, hot = self.heat(d.T[-1]), self.heat(d.T[0])
        chips = self.warmth(cold + (hot - cold) / self.loop.exchanger)
        return np.concatenate([np.interp(r, d.r, d.h * d.fluid.density(d.T)),
                               np.interp(r, d.r, d.T), [d.T[-1], chips]])

    def heat(self, T):
        """Heat content of oil, J/kg."""
        return self.f.cp[0] * T + self.f.cp[1] * T**2 / 2

    def warmth(self, H):
        """The reverse: temperature from heat content."""
        a, b = self.f.cp
        return (np.sqrt(a * a + 2 * b * H) - a) / b

    def split(self, y):
        return y[:self.n], y[self.n:-2], y[-2], y[-1]

    def tank(self, w):
        return np.maximum(1.0, self.oil - (w * self.area).sum(axis=0))

    def hub(self, tank_T, chips):
        cold = self.heat(tank_T)
        return self.warmth(cold + self.loop.exchanger * (self.heat(chips) - cold))

    def outflow(self, w, T):
        """kg/s leaving each ring outward: spin pull against viscous drag."""
        rho = self.f.density(T)
        return 2 * np.pi * rho * self.d.omega**2 * self.r**2 * (w / rho) ** 3 / (
            3 * self.f.viscosity(T))

    def cooling(self, t, w, T, hub):
        """Net W/m2 lost by each ring from both faces, and its mid-ring temperature."""
        middle = (np.vstack([hub[None, :], T[:-1]]) + T) / 2
        qf, qb, _, _ = surface_fluxes(middle, w / self.f.density(T), self.f, self.coat, self.view)
        # surface_fluxes assumes orbit-average reflected sunlight; put the real value back
        glare = self.coat.alpha * ALBEDO * SOLAR * earth_view_vertical() * (
            self.daylight(t) - 1 / np.pi)
        return qf + qb - (2 - self.view) * glare, middle

    def __call__(self, t, y):
        flat = y.ndim == 1
        w, T, tank_T, chips = self.split(y[:, None] if flat else y)
        feed = self.d.mdot * self.flow(t)
        hub, out = self.hub(tank_T, chips), self.outflow(w, T)
        arriving = np.vstack([np.full_like(hub, feed)[None, :], out[:-1]])
        warmer = self.heat(np.vstack([hub[None, :], T[:-1]])) - self.heat(T)
        q, _ = self.cooling(t, w, T, hub)
        cp = self.f.heat_capacity
        rate = np.vstack([
            (arriving - out) / self.area,
            (arriving * warmer / self.area - q) / (w * cp(T) + self.skin),
            out[-1] * (self.heat(T[-1]) - self.heat(tank_T)) / (self.tank(w) * cp(tank_T)),
            (self.power / 2 * self.plan(t) - feed * (self.heat(hub) - self.heat(tank_T)))
            / self.loop.chips])
        return rate[:, 0] if flat else rate


def fly(disc, plan, flow=steady(1), daylight=daylight_below, power=POWER, orbits=3, samples=201,
        loop=Loop(), build=Build(), coat=PAINT, rings=40, tol=1e-5):
    """Fly round enough times to forget the start, then return the last lap.

    `plan` and `flow` give compute and oil flow at any time as a share of the design value.
    """
    m = _Film(disc, power, plan, flow, daylight, loop, build, coat, rings)
    period = orbit_period()
    first = (orbits - 1) * period
    sol = solve_ivp(m, (0, orbits * period), m.design_point(), method="BDF", vectorized=True,
                    rtol=tol, atol=tol, max_step=60.0,
                    t_eval=first + np.linspace(0, period, samples))
    if not sol.success:
        raise RuntimeError(sol.message)
    w, T, tank_T, chips = m.split(sol.y)
    hub = m.hub(tank_T, chips)
    q, middle = m.cooling(sol.t, w, T, hub)
    mean = ((middle**4 * m.area).sum(axis=0) / m.area.sum()) ** 0.25
    return Run(sol.t - first, power * plan(sol.t), disc.mdot * flow(sol.t), hub, T[-1], mean,
               chips, (w * m.area).sum(axis=0), m.tank(w), 2 * (q * m.area).sum(axis=0), T,
               m.r[:, 0])


# ---------------------------------------------------------------- how cold is too cold?

@dataclass
class ColdOil:
    """Worst moment of a run. Cold oil is thick: it piles up and is hard to pump."""
    spare_oil: float    # kg per disc the tank has to lend out
    pool_depth: float   # m, in the gutter
    pressure: float     # what the rim pumps have to push, as a multiple of normal

    @property
    def safe(self):
        return self.pool_depth <= SAFE_DEPTH and self.pressure <= SAFE_PRESSURE


def cold_oil(disc, rotor, run, b=Build()):
    f, R = disc.fluid, disc.radius
    rho, nu = f.density(run.rim), f.viscosity(run.rim)
    volume, depth = _gutter_pool(nu, run.flow / rho / (2 * np.pi * R), np.pi * R / b.spokes,
                                 disc.omega**2 * R, b)
    pool = volume * rho * 2 * b.spokes
    a = rotor.spoke_bore / 2
    friction = 8 * b.swirl * nu * run.flow / b.spokes * (R - HUB_RADIUS) / (np.pi * a**4)
    return ColdOil(float((run.film + pool).max() - rotor.film - rotor.pool), float(depth.max()),
                   float((rotor.head + friction).max() / (rotor.head + rotor.friction)))


def lowest_safe_power(fluid=MEPH, floor=0.2):
    """Smallest share of compute that can run through the whole shadow without the oil
    getting too thick for the gutter or the pumps."""
    disc, rotor = twin(fluid=fluid)

    def safe(share):
        return cold_oil(disc, rotor, fly(disc, throttled(share), samples=61, orbits=2)).safe

    if safe(floor):
        return floor
    low, high = floor, 1.0
    while high - low > 0.01:
        mid = (low + high) / 2
        low, high = (low, mid) if safe(mid) else (mid, high)
    return high


# ---------------------------------------------------------------- keeping the lights on

def battery(share, power=POWER, ramp=120.0):
    """What it takes to keep `share` of the compute running through every shadow."""
    t = np.linspace(0, orbit_period(), 200001)
    load, sun = power * throttled(share, ramp)(t), sunlight(t)
    drawn = np.trapezoid(load * (1 - sun), t) / 3.6e6                   # kWh each orbit
    direct = np.trapezoid(load * sun, t) / 3.6e6
    installed = drawn / BATTERY_DEPTH
    return {"drawn_kwh": drawn, "installed_kwh": installed,
            "mass_kg": installed * 1000 / BATTERY_WH_PER_KG,
            "array_kw": (direct + drawn / ROUND_TRIP) / (np.trapezoid(sun, t) / 3600)}


def shadow_options(shares=(1.0, SHADOW_POWER, 0.3), fluid=MEPH):
    """The numbers behind the choice: how much compute to keep running in shadow."""
    disc, rotor = twin(fluid=fluid)
    rows = []
    for share in shares:
        run = fly(disc, throttled(share))
        oil = cold_oil(disc, rotor, run)
        rows.append({"share": share, **battery(share), "coldest_k": run.mean.min(),
                     "warmest_k": run.mean.max(),
                     "dimmer": 1 - (run.mean.min() / run.mean.max()) ** 4,
                     "spare_oil_kg": 2 * oil.spare_oil, "pool_mm": oil.pool_depth * 1000,
                     "pressure": oil.pressure, "safe": oil.safe})
    return rows


# ---------------------------------------------------------------- for the web page

def simulate(share=SHADOW_POWER, power=POWER, samples=201, **kw):
    """One repeating orbit in plain lists, compute throttled in shadow and at full power."""
    disc, _ = twin(power=power)
    period, half = orbit_period(), eclipse_length() / 2

    def block(plan):
        run = fly(disc, plan, power=power, samples=samples, **kw)
        usual = disc.mean_radiating_temperature
        return {"power_kw": _plain(run.power / 1e3, 1), "hub_k": _plain(run.hub, 2),
                "rim_k": _plain(run.rim, 2), "mean_k": _plain(run.mean, 2),
                "glow": _plain((run.mean / usual) ** 4, 4), "film_kg": _plain(run.film, 1)}

    t = np.linspace(0, period, samples)
    return {"period_s": round(period, 1), "sunset_s": round(float(period / 2 - half), 1),
            "sunrise_s": round(float(period / 2 + half), 1), "shadow_share": share,
            "t_s": _plain(t, 1), "sunlit": _plain(sunlight(t), 3),
            "throttled": block(throttled(share)), "full": block(steady(1))}


def _plain(values, digits):
    return [round(float(v), digits) for v in values]
