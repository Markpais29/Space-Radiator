"""Piece 1: radiation, the SpaceX AI1 panel baseline, and the two kill checks."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import (ALBEDO, E_CHARGE, EARTH_IR, EPS0, SIGMA, SOLAR, earth_view_vertical)

EPS_DISC = 0.90     # both faces; film_emissivity() below is where this comes from
EPS_PANEL = 0.90
ALPHA_SOLAR = 0.30  # aged white, IR-black coating (Z-93 class)

# Reported AI1 specs: (average compute W, deployable radiator m2, one side)
AI1_JUNE = (120e3, 110.0)
AI1_AUGUST = (175e3, 160.0)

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


# ---------------------------------------------------------------- check 2: plasma

def debye_length(density, energy_ev):
    """Distance over which plasma hides an electric charge, m."""
    return np.sqrt(EPS0 * energy_ev / (density * E_CHARGE))
