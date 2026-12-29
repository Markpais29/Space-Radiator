"""Piece 2: one spinning disc."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from discrad.disc import (HUB_RADIUS, coaxial_view_factor, design_disc, film_thickness,
                          surface_fluxes)
from discrad.fluids import MEPH


@pytest.fixture(scope="module")
def disc():
    return design_disc(MEPH, 60e3, 340.0, 320.0, 30.0)


def test_disc_is_the_size_the_back_of_the_envelope_says(disc):
    assert 4.2 < disc.radius < 4.8


def test_heat_radiated_equals_heat_the_film_gives_up(disc):
    view = coaxial_view_factor(disc.gap_ratio)
    qf, qb, _, _ = surface_fluxes(disc.T, disc.h, disc.fluid, view=view)
    radiated = np.trapezoid((qf + qb) * 2 * np.pi * disc.r, disc.r)
    assert radiated == pytest.approx(60e3, rel=2e-3)


def test_marching_in_temperature_matches_marching_in_radius(disc):
    """Solve the same disc the obvious way (dT/dr with an adaptive solver) and compare."""
    view = coaxial_view_factor(disc.gap_ratio)

    def dTdr(r, y):
        T = y[0]
        h = film_thickness(MEPH.viscosity(T), disc.mdot / MEPH.density(T), disc.omega, r)
        qf, qb, _, _ = surface_fluxes(T, h, MEPH, view=view)
        return [-2 * np.pi * r * (qf + qb) / (disc.mdot * MEPH.heat_capacity(T))]

    sol = solve_ivp(dTdr, (HUB_RADIUS, disc.radius), [340.0], rtol=1e-9, atol=1e-9)
    assert sol.y[0, -1] == pytest.approx(320.0, abs=0.02)


def test_film_moves_exactly_the_flow_it_was_given(disc):
    """Integrate the half-parabola velocity profile and recover the volume flow."""
    i = 40
    nu, r, h = MEPH.viscosity(disc.T[i]), disc.r[i], disc.h[i]
    z = np.linspace(0, h, 2001)
    u = disc.omega**2 * r / nu * (h * z - z**2 / 2)
    flow = 2 * np.pi * r * np.trapezoid(u, z)
    assert flow == pytest.approx(disc.mdot / MEPH.density(disc.T[i]), rel=1e-4)


def test_film_surface_drop_coefficients():
    """Check the closed-form film temperatures against a numerical conduction solution."""
    y = np.linspace(0, 1, 4001)
    u = 3 * y - 1.5 * y**2
    cum = lambda f: np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(y))])
    # unit heat flux leaving the free surface, insulated wall
    T = -cum(cum(u))
    bulk = np.trapezoid(u * T, y)
    assert bulk - T[-1] == pytest.approx(0.2357, abs=1e-3)
    assert T[0] - bulk == pytest.approx(0.1393, abs=1e-3)
    # unit heat flux leaving through the wall, insulated surface
    T = cum(1 - cum(u))
    bulk = np.trapezoid(u * T, y)
    assert bulk - T[0] == pytest.approx(0.4857, abs=1e-3)
    assert T[-1] - bulk == pytest.approx(0.1393, abs=1e-3)


def test_view_factor_limits():
    assert coaxial_view_factor(1e-3) == pytest.approx(1.0, abs=2e-3)
    assert coaxial_view_factor(100.0) == pytest.approx(1e-4, rel=0.05)


def test_grid_is_converged():
    a = design_disc(MEPH, 60e3, 340.0, 320.0, 30.0, nodes=21).radius
    b = design_disc(MEPH, 60e3, 340.0, 320.0, 30.0, nodes=401).radius
    assert a == pytest.approx(b, rel=1e-4)  # half a millimetre on a 4.5 m disc


def test_arrays_give_the_same_answer_as_one_at_a_time():
    heats = np.array([20e3, 60e3, 500e3])
    many = design_disc(MEPH, heats, 340.0, 320.0, 30.0).radius
    one = [design_disc(MEPH, q, 340.0, 320.0, 30.0).radius for q in heats]
    assert many == pytest.approx(one)
