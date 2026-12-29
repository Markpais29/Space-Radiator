"""Piece 4: how much oil gets away. The spinning discs against NASA's droplet radiator.

A droplet radiator sprays a sheet of oil drops through open space and catches them again. It
loses oil three ways: drops evaporate, some miss the collector, and a satellite that turns
moves the collector out from under the drops still in flight. The discs never let go of the
oil. What is left is evaporation, and whatever meteoroids knock loose.

[W87]  White, NASA TM-89852 (1987), "Liquid Droplet Radiator Development Status".
[B85]  Buch & Huntress, NASA CR-175033 (1985), oil evaporation, Tables IV and IX.
[G85]  Grun et al., Icarus 62, 244 (1985), meteoroid flux at 1 AU.
[M95]  Mundo, Sommerfeld & Tropea, Int. J. Multiphase Flow 21, 151 (1995), splash limit.
[MH85] Mattick & Hertzberg (1985), "Liquid droplet radiator technology issues".
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expn

from .constants import SIGMA, YEAR
from .design import POWER, T_IN, T_OUT, twin
from .fluids import DC705, MEPH
from .radiation import absorbed_per_face, sheet_emissivity, surface_reflectance
from .spin import turn_profile
from .structure import Build

SPLASH_LIMIT = 57.7     # [M95] below this, a drop or film lands without throwing off spray

# Share of the drops that miss. 1 in 10^8 is NASA's design goal, met in the lab with 30 streams
# [W87]. 1 in 10^7 is the usual requirement [MH85]. A full radiator has about 57,000 streams.
MISSES = (1e-8, 1e-7, 1e-6)             # low, best, high
SURPRISE_TURNS = (0.0, 1.0, 3.0)        # a year, with the sheet running. ASSUMED.
COLLECTOR_MARGIN = 0.10                 # extra collector on each side, share of width. ASSUMED.

# Oil thrown off per mass of meteoroid. Rock throws about 1,000 times. Deep water would throw
# about 0.1 (20 km/s / 3 m/s)^1.65 = 200,000 times, 3 m/s being the slowest push that still
# breaks a 1 mm film into spray. A thin film sits somewhere between. ESTIMATE, needs a test.
EJECTA = (1e3, 1e4, 2e5)

# Spread of the evaporation numbers, as multiples. MePh: our vapor pressure is from the worse of
# NASA's two batches. The other lost about 30 times less at the same temperature, and ours lost
# 2.4 times more until its light end had boiled off [B85]. DC-705: two published fits.
VAPOUR = {"meph": (1 / 30, 1.0, 2.4), "dc705": (0.8, 1.0, 1.25)}


# ---------------------------------------------------------------- the spinning discs

def splash_number(fluid, T, thickness, speed):
    """Mundo's K for a drop or film of this thickness landing at this speed."""
    weber = fluid.density(T) * speed**2 * thickness / fluid.surface_tension(T)
    reynolds = speed * thickness / fluid.viscosity(T)
    return np.sqrt(weber) * reynolds**0.25


def gutter_splash(disc):
    """Splash number where the film meets a gutter that turns with the disc, and one that
    stands still. The film's surface runs 1.5 times faster than its average."""
    out = 1.5 * disc.radial_speed[-1]
    args = disc.fluid, disc.T[-1], disc.h[-1]
    return splash_number(*args, out), splash_number(*args, np.hypot(out, disc.rim_speed))


def meteoroid_count(m):
    """Meteoroids of at least `m` grams hitting one side of a plate at 1 AU, per m2 per s [G85].

    Used as is at 600 km: Earth's gravity pulls in more grains and its bulk blocks some, and the
    two roughly cancel. Man-made debris is NOT counted and could add a few times more.
    """
    return ((2.2e3 * m**0.306 + 15) ** -4.38
            + 1.3e-9 * (m + 1e11 * m**2 + 1e27 * m**4) ** -0.36
            + 1.3e-16 * (m + 1e6 * m**2) ** -0.85)


@lru_cache(maxsize=1)
def meteoroid_mass_flux():
    """Total mass landing on one side of a plate, kg/m2/s."""
    m = np.geomspace(1e-18, 1e2, 4000)
    return float(np.trapezoid(meteoroid_count(m), m)) * 1e-3


def disc_losses(disc, rotor, b=Build()):
    """kg/yr from ONE disc.

    evaporation  the open film plus the open top of the gutter pool
    meteoroids   oil splashed off by grains hitting either face (the skin is too thin to stop
                 the ones that matter), best estimate
    strays       an allowance, not an expected loss. The gutter turns with the disc, so there is
                 no gap to miss. It reserves NASA's 1 in 10^8 collector goal anyway.
    """
    f = disc.fluid
    pool = 2 * np.pi * disc.radius * b.gutter_width * f.evaporation_flux(disc.T[-1])
    return {"evaporation": (disc.evaporation + pool) * YEAR,
            "meteoroids": 2 * disc.area * meteoroid_mass_flux() * EJECTA[1] * YEAR,
            "strays": MISSES[0] * disc.mdot * YEAR}


# ---------------------------------------------------------------- the droplet radiator

@lru_cache(maxsize=32)
def drop_emittance(diameter, T=330.0):
    """One oil drop, from the same measured spectrum as our film. This is kinder to the droplet
    radiator than the 1987 numbers in [W87]: 0.61 for 600 um drops, 0.17 for 200 um."""
    s = (np.arange(40) + 0.5) / 40      # paths through a sphere: path length = diameter * sqrt(s)
    return float((1 - surface_reflectance())
                 * np.mean([sheet_emissivity(diameter * np.sqrt(x), T) for x in s]))


@lru_cache(maxsize=32)
def cloud_emittance(depth, eps, cells=200):
    """How strongly a sheet of drops emits, compared with a solid black surface.

    Exact solution for an even-temperature sheet whose drops absorb `eps` of what hits them and
    scatter the rest evenly. With eps = 1 it also gives the share of vapour that gets out, since
    a molecule that hits another drop sticks to it.
    """
    edge = np.linspace(0, depth, cells + 1)
    mid = (edge[1:] + edge[:-1]) / 2
    reach = np.sign(mid[:, None] - edge) * (1 - expn(2, np.abs(mid[:, None] - edge)))
    share = (reach[:, :-1] - reach[:, 1:]) / 2      # of what cell j sends out, landing in i
    source = np.linalg.solve(np.eye(cells) - (1 - eps) * share, np.full(cells, eps))
    return float(2 * source @ (expn(3, edge[:-1]) - expn(3, edge[1:])))


@dataclass
class DropletRadiator:
    """A flat sheet of drops flying from a generator to a collector. Loses kg/yr."""
    fluid: object
    area: np.ndarray            # m2, one side of the sheet
    sheet_mass: np.ndarray      # kg in flight
    mdot: np.ndarray            # kg/s
    length: np.ndarray          # m, generator to collector
    width: np.ndarray           # m
    evaporation: np.ndarray     # kg/yr
    drop: float                 # m, diameter
    speed: float                # m/s
    stream_flow: float          # kg/s from one nozzle

    @property
    def flight_time(self):
        return self.sheet_mass / self.mdot

    @property
    def streams(self):
        return self.mdot / self.stream_flow


def design_droplet_radiator(fluid, power, T_in=T_IN, T_out=T_OUT, drop=300e-6, depth=1.5,
                            speed=5.0, spacing=2.5, eps_drop=None, nodes=81):
    """Size a droplet sheet for the same heat and oil temperatures as the discs.

    Defaults are from [W87]: drops of 50-500 um (300-500 in the tests), 3-30 m/s with clean
    capture below 6 m/s, drops 2-3 diameters apart. `depth` is the optical depth of the sheet,
    about 20 rows of streams.
    """
    power, T = np.asarray(power, float), np.linspace(T_in, T_out, nodes)
    mean = (T_in + T_out) / 2
    mdot = power / (fluid.heat_capacity(mean) * (T_in - T_out))
    eps = cloud_emittance(depth, drop_emittance(drop) if eps_drop is None else eps_drop)
    net = 2 * (eps * SIGMA * T**4 - absorbed_per_face(eps))     # W/m2, both sides
    vapour = 2 * cloud_emittance(depth, 1.0) * fluid.evaporation_flux(T)
    area = mdot * np.trapezoid(fluid.heat_capacity(T) / net, -T)
    evaporation = mdot * np.trapezoid(fluid.heat_capacity(T) / net * vapour, -T) * YEAR
    rho = fluid.density(mean)
    sheet_mass = area * 2 / 3 * rho * drop * depth
    length = speed * sheet_mass / mdot
    stream_flow = np.pi / 6 * drop**2 * rho * speed / spacing
    return DropletRadiator(fluid, area, sheet_mass, mdot, length, area / length, evaporation,
                           drop, speed, stream_flow)


def turn_spill(sheet, angle=np.radians(30), duration=180.0, margin=COLLECTOR_MARGIN):
    """kg lost if the sheet keeps running through one turn (the same turn as in spin.py).

    Drops fly straight while the satellite turns, so by the time they arrive the collector has
    moved by rate x length x flight time. The turn is taken in the plane of the sheet, where the
    collector is widest. Any other direction is worse.
    """
    t = np.linspace(0, duration, 2001)
    rate = turn_profile(t, angle, duration)[1]
    moved = rate * sheet.length * sheet.flight_time / sheet.width
    return float(sheet.mdot * np.trapezoid(np.clip(moved - margin, 0, 1), t))


def slowest_turn(sheet, angle=np.radians(30), margin=COLLECTOR_MARGIN):
    """Seconds the same turn must take for every drop to still be caught."""
    return 2 * angle * sheet.length * sheet.flight_time / (margin * sheet.width)


def misaimed_nozzle(sheet, days=14.0):
    """kg lost if one nozzle points wrong and nobody turns it off."""
    return sheet.stream_flow * days * 86400


# ---------------------------------------------------------------- before and after

def comparison(power=POWER, years=5):
    """Yearly oil loss of four designs, so the gain from the discs and the gain from the oil
    show up separately. Each part carries a best estimate and a low and high."""
    def part(key, name, best, low, high):
        return {"key": key, "name": name, "kg_yr": float(best), "low_kg_yr": float(low),
                "high_kg_yr": float(high)}

    def design(key, name, fluid, parts):
        total = {k: sum(p[k] for p in parts) for k in ("kg_yr", "low_kg_yr", "high_kg_yr")}
        return {"key": key, "name": name, "fluid": fluid.key, "parts": parts, **total,
                "years": years, "kg_total": total["kg_yr"] * years,
                "low_kg_total": total["low_kg_yr"] * years,
                "high_kg_total": total["high_kg_yr"] * years}

    def droplets(fluid, name):
        s = design_droplet_radiator(fluid, power)
        lo, _, hi = VAPOUR[fluid.key]
        flow = s.mdot * YEAR
        return design(f"droplet_{fluid.key}", name, fluid, [
            part("evaporation", "Evaporation", s.evaporation, lo * s.evaporation,
                 hi * s.evaporation),
            part("misses", "Drops that miss", MISSES[1] * flow, MISSES[0] * flow,
                 MISSES[2] * flow),
            part("spill", "Spilled in a surprise turn",
                 *(SURPRISE_TURNS[i] * s.sheet_mass for i in (1, 0, 2)))])

    def discs(fluid, name):
        one = {k: 2 * float(v) for k, v in disc_losses(*twin(power, fluid)).items()}
        lo, _, hi = VAPOUR[fluid.key]
        hit = one["meteoroids"] / EJECTA[1]
        return design(f"discs_{fluid.key}", name, fluid, [
            part("evaporation", "Evaporation", one["evaporation"], lo * one["evaporation"],
                 hi * one["evaporation"]),
            part("meteoroids", "Knocked off by meteoroids", hit * EJECTA[1], hit * EJECTA[0],
                 hit * EJECTA[2]),
            part("strays", "Allowance for strays", 0.0, 0.0, one["strays"])])

    return [droplets(DC705, "Droplet radiator, classic oil"),
            droplets(MEPH, "Droplet radiator, better oil"),
            discs(DC705, "Twin discs, classic oil"),
            discs(MEPH, "Twin discs, better oil")]
