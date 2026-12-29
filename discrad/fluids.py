"""Working-fluid properties, with sources.

[B85]  Buch & Huntress, NASA CR-175033 (1985), "Organosiloxane working fluids for the
       liquid droplet radiator". Measured MePh and Me2 siloxanes, 255-394 K.
[DOW]  Dow Corning 702/704/705 datasheet: log10 P[torr] = 12.31 - 6490/T, 175 cSt and
       specific gravity 1.097 at 25 C, surface tension 36.5 mN/m.

Two honest gaps:
* DC-705 viscosity was only available to me at 25 C. Its shape with temperature is taken
  from MePh, the closest measured phenylmethylsiloxane, scaled through 175 cSt at 298 K.
  Heat capacity and conductivity are borrowed from MePh too.
* The MePh and Me2 vapor pressures were measured at 417-508 K and are extrapolated here.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from .constants import R_GAS, TORR


def _viscosity_curve(points):
    """Interpolate viscosity in ASTM D341 (Walther) coordinates, where oils are near-straight."""
    t, nu = np.array(points, float).T
    return PchipInterpolator(np.log10(t), np.log10(np.log10(nu + 0.7)), extrapolate=True)


@dataclass(frozen=True)
class Fluid:
    key: str
    name: str
    molar_mass: float      # kg/mol
    vap_a: float           # log10 P[torr] = vap_a - vap_b / T
    vap_b: float
    visc_points: tuple     # (K, cSt) measurements
    visc_anchor: tuple     # (K, cSt) the curve is scaled to pass through, or None
    rho: tuple             # kg/m3  = rho0 + rho1 T
    cp: tuple              # J/kg/K = cp0 + cp1 T
    k: tuple               # W/m/K  = k0 + k1 T + k2 T^2
    gamma: tuple           # N/m    = g0 + g1 T
    note: str = ""
    _curve: object = field(init=False, repr=False, compare=False)
    _scale: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        curve = _viscosity_curve(self.visc_points)
        scale = 1.0
        if self.visc_anchor:
            t, nu = self.visc_anchor
            scale = nu / (10 ** (10 ** curve(np.log10(t))) - 0.7)
        object.__setattr__(self, "_curve", curve)
        object.__setattr__(self, "_scale", float(scale))

    def viscosity(self, T):
        """Kinematic viscosity, m2/s."""
        return self._scale * (10 ** (10 ** self._curve(np.log10(T))) - 0.7) * 1e-6

    def density(self, T):
        return self.rho[0] + self.rho[1] * T

    def heat_capacity(self, T):
        return self.cp[0] + self.cp[1] * T

    def conductivity(self, T):
        return self.k[0] + self.k[1] * T + self.k[2] * T**2

    def surface_tension(self, T):
        return self.gamma[0] + self.gamma[1] * T

    def vapor_pressure(self, T):
        """Pa."""
        return TORR * 10 ** (self.vap_a - self.vap_b / T)

    def evaporation_flux(self, T, sticking=1.0):
        """Hertz-Knudsen free evaporation into vacuum, kg/m2/s."""
        return sticking * self.vapor_pressure(T) * np.sqrt(
            self.molar_mass / (2 * np.pi * R_GAS * T))


_MEPH_VISC = ((255, 6450.0), (297, 145.4), (339, 31.9), (394, 10.4))  # [B85] Table III
_ME2_VISC = ((255, 76.3), (297, 28.8), (339, 14.49), (394, 7.20))     # [B85] Table III

MEPH = Fluid("meph", "MePh siloxane", 1.300, 14.8254, 8502.0, _MEPH_VISC, None,
             (1311.0, -0.772), (901.0, 1.93), (0.1237, 1.5858e-4, -3.66e-7),
             (0.0397, -5.35e-5), "Made by Dow Corning for NASA's droplet radiator, 1985.")

ME2 = Fluid("me2", "Me2 siloxane", 2.500, 16.7247, 10087.0, _ME2_VISC, None,
            (1221.0, -0.8878), (1058.0, 1.66), (0.1904, -8.023e-5, -1.54e-7),
            (0.0411, -6.94e-5), "Thinner when cold, less resistant to radiation and oxygen.")

DC705 = Fluid("dc705", "DC-705", 0.5466, 12.31, 6490.0, _MEPH_VISC, (298.15, 175.0),
              (1097.0 + 0.772 * 298.15, -0.772), MEPH.cp, MEPH.k,
              (0.0365 + 5.35e-5 * 298.15, -5.35e-5), "The classic diffusion-pump oil.")

FLUIDS = {f.key: f for f in (DC705, MEPH, ME2)}


def dc705_vapor_pressure_nasa(T):
    """Second, independent DC-705 fit from [B85] Fig. 1, Pa. Used only as a cross-check."""
    return TORR * 10 ** (-8200.0 / T - 10.07 * np.log10(T) + 42.96)
