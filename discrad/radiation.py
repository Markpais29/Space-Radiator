"""Piece 1: radiation, the SpaceX AI1 panel baseline, and the two kill checks."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import (ALBEDO, E_CHARGE, EARTH_IR, EPS0, SIGMA, SOLAR, earth_view_vertical)

EPS_PANEL = 0.90
ALPHA_SOLAR = 0.30  # aged white, IR-black coating (Z-93 class)

# SpaceX's published AI1 figures: average compute (W), deployable radiator (m2, one side)
AI1 = (175e3, 160.0)
AI1_HEIGHT = 30.0   # m, how tall the whole satellite stands once its radiator has unfolded

_DATA = Path(__file__).parent / "data" / "dc705_extinction.csv"
OIL_INDEX = 1.58    # refractive index of DC-705


# ---------------------------------------------------------------- panels and sink

def absorbed_per_face(eps=EPS_PANEL, alpha=ALPHA_SOLAR):
    """Orbit-average environmental heat absorbed by one radiator face, W/m2.

    Faces are kept edge-on to the Sun (as SpaceX says AI1 does) and stand perpendicular to
    the ground, so they see Earth at grazing angle. Reflected sunlight averages to 1/pi of
    its value above the noon point.
    """
    f = earth_view_vertical()
    return eps * EARTH_IR * f + alpha * ALBEDO * SOLAR * f / np.pi


def sink_temperature(eps=EPS_PANEL):
    return (absorbed_per_face(eps) / (eps * SIGMA)) ** 0.25


def panel_temperature(power, area, eps=EPS_PANEL, sink=True):
    """Temperature a two-sided panel needs to reject `power`; `area` is one side."""
    t4 = power / (2 * area * eps * SIGMA)
    return (t4 + (sink_temperature(eps) ** 4 if sink else 0.0)) ** 0.25


def panel_area(power, T, eps=EPS_PANEL):
    return power / (2 * eps * SIGMA * (T**4 - sink_temperature(eps) ** 4))


# ---------------------------------------------------------------- check 1: emissivity

@lru_cache(maxsize=1)
def _spectrum():
    lam, ext = np.loadtxt(_DATA, delimiter=",", skiprows=3).T
    grid = np.linspace(2.5, 120.0, 4000)
    # No data past 25 um: treat the oil as clear there, as the 1996 paper effectively did.
    return grid, np.where(grid <= 25.0, np.interp(grid, lam, ext), 0.0)


def _planck_mean(values, grid, T):
    w = grid**-5 / np.expm1(14387.77 / (grid * T))
    return np.trapezoid(w * values, grid) / np.trapezoid(w, grid)


def sheet_emissivity(thickness, T):
    """Free oil sheet, ignoring surface reflection. This is what NASA measured."""
    grid, ext = _spectrum()
    return _planck_mean(1 - np.exp(-ext * thickness * 1e6), grid, T)


def surface_reflectance(n=OIL_INDEX):
    """Hemispherical reflectance of a smooth oil surface seen from vacuum."""
    th = np.linspace(0, np.pi / 2, 2001)
    c, ct = np.cos(th), np.sqrt(1 - (np.sin(th) / n) ** 2)
    rs = ((c - n * ct) / (c + n * ct)) ** 2
    rp = ((n * c - ct) / (n * c + ct)) ** 2
    return np.trapezoid((rs + rp) * np.sin(th) * np.cos(th), th)


def film_emissivity(thickness, T=330.0, eps_wall=0.92):
    """Oil film on a coated disc: the oil emits, and the coating fills in what leaks through."""
    grid, ext = _spectrum()
    t2 = np.exp(-2 * 1.66 * ext * thickness * 1e6)  # diffuse light, down and back up
    re = surface_reflectance()
    ri = 1 - (1 - re) / OIL_INDEX**2
    rw = 1 - eps_wall
    return _planck_mean((1 - re) * (1 - rw * t2) / (1 - ri * rw * t2), grid, T)


@dataclass(frozen=True)
class Coating:
    """What the disc is painted with. The film side shows the oil and the paint together."""
    key: str
    name: str
    eps: float      # infrared emissivity, bare
    alpha: float    # sunlight absorbed, after years in orbit

    def film_eps(self, thickness):
        h, e = _film_table(self.eps)
        return np.interp(np.log(thickness), h, e)


@lru_cache(maxsize=8)
def _film_table(eps_wall):
    h = np.geomspace(1e-5, 0.1, 60)
    return np.log(h), np.array([film_emissivity(x, eps_wall=eps_wall) for x in h])


PAINT = Coating("paint", "White radiator paint", 0.92, ALPHA_SOLAR)
CARBON = Coating("carbon", "Bare carbon fibre", 0.82, 0.92)
METAL = Coating("metal", "Polished aluminium", 0.05, 0.15)
COATINGS = {c.key: c for c in (PAINT, CARBON, METAL)}


# ---------------------------------------------------------------- check 2: plasma

def debye_length(density, energy_ev):
    """Distance over which plasma hides an electric charge, m."""
    return np.sqrt(EPS0 * energy_ev / (density * E_CHARGE))
