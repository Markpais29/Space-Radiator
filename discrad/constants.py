"""Physical constants and the 600 km orbit environment (SI units throughout)."""
from math import atan, pi, sqrt

SIGMA = 5.670374419e-8  # W/m2/K4
K_B = 1.380649e-23
E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12
R_GAS = 8.314462618
TORR = 133.322368  # Pa
YEAR = 365.25 * 86400.0

MU_EARTH = 3.986004418e14
R_EARTH = 6.371e6
ALTITUDE = 600e3

SOLAR = 1361.0  # W/m2
ALBEDO = 0.30
EARTH_IR = 237.0  # W/m2, global mean


def orbit_period(alt=ALTITUDE):
    return 2 * pi * sqrt((R_EARTH + alt) ** 3 / MU_EARTH)


def earth_view_vertical(alt=ALTITUDE):
    """View factor from a small vertical plate (normal along the horizon) to Earth."""
    h = (R_EARTH + alt) / R_EARTH
    s = sqrt(h * h - 1)
    return (atan(1 / s) - s / h**2) / pi
