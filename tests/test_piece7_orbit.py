"""Piece 7: the shadow, the cooling discs and the batteries."""
import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from discrad.constants import (ALBEDO, ALTITUDE, EARTH_IR, R_EARTH, SIGMA, SOLAR,
                               earth_view_vertical, orbit_period)
from discrad.design import POWER, twin
from discrad.disc import coaxial_view_factor
from discrad.fluids import ME2, MEPH
from discrad.orbit import (ARRAY, SHADOW_POWER, Loop, _Film, battery, cold_oil, daylight_below,
                           eclipse_length, fly, lowest_safe_power, simulate, steady, sunlight,
                           throttled)
from discrad.radiation import PAINT
from discrad.structure import Build


@pytest.fixture(scope="module")
def pair():
    return twin()


@pytest.fixture(scope="module")
def eased(pair):
    return fly(pair[0], throttled(SHADOW_POWER))


def test_shadow_length_matches_the_textbook_formula():
    """Wertz: share of a circular orbit in shadow = acos(sqrt(h^2 + 2 R h) / (R + h)) / 180."""
    h, R = ALTITUDE, R_EARTH
    share = np.degrees(np.arccos(np.sqrt(h * h + 2 * R * h) / (R + h))) / 180
    assert eclipse_length() == pytest.approx(share * orbit_period(), rel=1e-9)
    assert eclipse_length() / 60 == pytest.approx(35.4, abs=0.1)
    t = np.linspace(0, orbit_period(), 400001)
    assert np.trapezoid(1 - sunlight(t), t) == pytest.approx(eclipse_length(), rel=1e-4)


def test_left_alone_the_film_settles_at_the_design_point(pair):
    """The rings know nothing about the design solver, so this checks both."""
    disc, _ = pair
    run = fly(disc, steady(1), daylight=lambda t: 1 / np.pi, orbits=1)
    assert run.hub[-1] == pytest.approx(340.0, abs=0.05)
    assert run.rim[-1] == pytest.approx(320.0, abs=0.05)
    assert run.film[-1] == pytest.approx(disc.film_mass, rel=0.01)


def test_heat_out_equals_compute_in_over_one_lap(eased):
    assert np.trapezoid(eased.rejected, eased.t) == pytest.approx(
        np.trapezoid(eased.power, eased.t), rel=1e-3)
    assert eased.mean[0] == pytest.approx(eased.mean[-1], abs=0.01)     # the lap repeats


def test_heat_out_again_from_the_temperatures_alone(pair, eased):
    """Rebuild the radiated heat by hand from the ring temperatures."""
    disc, _ = pair
    edges = np.linspace(disc.r[0], disc.radius, len(eased.r) + 1)
    area = np.pi * np.diff(edges**2)[:, None]
    open_view = 1 - coaxial_view_factor(disc.gap_ratio)
    front, back = 0.893, PAINT.eps
    env = lambda eps: earth_view_vertical() * (
        eps * EARTH_IR + PAINT.alpha * ALBEDO * SOLAR * daylight_below(eased.t))
    glow = SIGMA * eased.rings**4
    out = 2 * (area * (front * glow - env(front) + open_view * (back * glow - env(back)))).sum(0)
    assert np.trapezoid(out, eased.t) == pytest.approx(
        np.trapezoid(eased.power, eased.t), rel=0.02)


def test_cold_temperature_matches_a_hand_balance(pair, eased):
    """In an endless night the discs settle where a one-line balance says. In a real shadow
    35 minutes gets them most of the way there, and never below it."""
    disc, _ = pair
    open_view = 1 - coaxial_view_factor(disc.gap_ratio)
    warm = earth_view_vertical() * EARTH_IR
    T4 = (SHADOW_POWER * POWER / 2 / disc.area / (0.893 + open_view * PAINT.eps) + warm) / SIGMA
    night = fly(disc, steady(SHADOW_POWER), daylight=steady(0)).mean[-1]
    assert night == pytest.approx(T4**0.25, abs=1.0)
    assert night < eased.mean.min() < night + 3


def test_answer_does_not_depend_on_the_grid_or_the_time_step(pair, eased):
    fine = fly(pair[0], throttled(SHADOW_POWER), rings=80, tol=1e-7)
    assert fine.mean == pytest.approx(eased.mean, abs=0.1)
    assert fine.film == pytest.approx(eased.film, rel=0.01)


def test_plain_small_steps_agree_with_the_solver(pair):
    """March ten minutes after a power cut with the simplest method there is, and compare."""
    m = _Film(pair[0], POWER, steady(SHADOW_POWER), steady(1), steady(0), Loop(), Build(),
              PAINT, 20)
    y, dt = m.design_point(), 0.25
    for i in range(int(600 / dt)):
        y = y + dt * m(i * dt, y)
    smart = solve_ivp(m, (0, 600), m.design_point(), method="BDF", vectorized=True, rtol=1e-7,
                      atol=1e-7).y[:, -1]
    assert y == pytest.approx(smart, abs=0.05)


def test_full_power_barely_dims_and_easing_off_does(pair, eased):
    full = fly(pair[0], steady(1))
    assert 0.02 < 1 - (full.mean.min() / full.mean.max()) ** 4 < 0.06
    assert 0.33 < 1 - (eased.mean.min() / eased.mean.max()) ** 4 < 0.43


def test_nasas_oil_gets_too_thick_for_a_deep_nap(pair):
    disc, rotor = pair
    assert cold_oil(disc, rotor, fly(disc, throttled(SHADOW_POWER))).safe
    assert not cold_oil(disc, rotor, fly(disc, throttled(0.3))).safe
    assert 0.5 < lowest_safe_power(MEPH) < SHADOW_POWER
    assert lowest_safe_power(ME2) < 0.3


def test_battery_sums():
    full = battery(1.0)
    assert full["drawn_kwh"] == pytest.approx(175 * eclipse_length() / 3600, rel=1e-3)
    assert full["mass_kg"] > 2000                       # about the mass of a whole AI1
    assert battery(0.3)["array_kw"] == pytest.approx(ARRAY / 1e3, rel=0.02)


def test_page_data_is_plain_and_loops():
    s = json.loads(json.dumps(simulate()))
    n = len(s["t_s"])
    assert n == 201 and len(s["sunlit"]) == n
    for case in ("throttled", "full"):
        assert all(len(v) == n for v in s[case].values())
        assert s[case]["mean_k"][0] == pytest.approx(s[case]["mean_k"][-1], abs=0.05)
    assert s["sunset_s"] < s["period_s"] / 2 < s["sunrise_s"]
