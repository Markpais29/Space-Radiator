"""Piece 3: two discs and spin."""
import numpy as np
import pytest
from scipy.integrate import solve_bvp

from discrad.design import RPM, T_IN, T_OUT, single, twin
from discrad.disc import design_disc
from discrad.fluids import MEPH
from discrad.radiation import CARBON, METAL
from discrad.spin import (CMG_MOMENTUM, CMG_TORQUE, POISSON, Satellite, body_inertia,
                          film_growth, film_lift, gyro_torque, hub_stress, momentum_change,
                          pool_tilt, simulate_turn, tilt_stiffness)
from discrad.structure import Build, build_rotor

HALF_DEGREE = np.radians(0.5)


@pytest.fixture(scope="module")
def pair():
    return twin()


@pytest.fixture(scope="module")
def solo():
    return single()


@pytest.fixture(scope="module")
def turns(pair, solo):
    (d, r), (d1, r1), sat, z = pair, solo, Satellite(), pair[0].gap / 2
    J2 = body_inertia(sat, [(d, r, z), (d, r, -z)])
    J1 = body_inertia(sat, [(d1, r1, z)])
    return (J2, simulate_turn(J2, 0.01 * r.momentum, 0.0),       # 1% mismatch it can't see
            J1, simulate_turn(J1, r1.momentum, r1.momentum))     # spin it knows all about


def test_one_big_disc_is_worth_seven_space_station_gyros(solo):
    assert solo[1].momentum / CMG_MOMENTUM == pytest.approx(7.5, abs=0.5)
    assert gyro_torque(solo[1].momentum, HALF_DEGREE) > CMG_TORQUE
    assert momentum_change(solo[1].momentum, np.radians(30)) > 3 * CMG_MOMENTUM


def test_the_twist_is_still_there_but_the_axle_carries_it(pair):
    """Counter-rotation hides the twist from the satellite. It doesn't remove it."""
    twist = gyro_torque(pair[1].momentum, HALF_DEGREE)
    assert 50 < twist < 150
    tip = twist / tilt_stiffness(*pair)
    assert tip * pair[0].radius < 2e-3      # the rim moves under 2 mm


def test_braced_disc_is_far_from_its_tilt_resonance(pair):
    d, r = pair
    assert np.sqrt(tilt_stiffness(d, r) / (r.inertia / 2)) > 3 * d.omega


def test_hub_stress_matches_solving_the_disc_equations(pair):
    """Formula against a numerical solution of the rotating annulus."""
    d, r = pair
    b, w, R, a = Build(), d.omega, d.radius, d.r[0]
    rho = (r.skin + r.film) / (d.area * b.skin_thickness)
    pull = (r.gutter + r.pool + r.pumps) * w**2 * R / (2 * np.pi * R * b.skin_thickness)

    def ode(x, y):  # y = radial stress, hoop stress
        sr, st = y
        return [(st - sr) / x - rho * w**2 * x,
                (sr - st) / x - POISSON * rho * w**2 * x]

    x = np.geomspace(a, R, 200)
    sol = solve_bvp(ode, lambda ya, yb: [ya[0], yb[0] - pull], x, np.ones((2, 200)) * pull,
                    tol=1e-6)
    assert sol.success
    assert hub_stress(d, r) == pytest.approx(sol.sol(a)[1], rel=1e-3)
    assert hub_stress(d, r) < 5e6           # carbon laminate takes hundreds of MPa


def test_film_growth_matches_the_fastest_growing_ripple(pair):
    d = pair[0]
    T, h, a = d.T[-1], d.h[-1], film_lift(d, HALF_DEGREE)
    rho, mu, g = MEPH.density(T), MEPH.density(T) * MEPH.viscosity(T), MEPH.surface_tension(T)
    k = np.linspace(1, 2000, 200001)
    fastest = (h**3 / (3 * mu) * (rho * a * k**2 - g * k**4)).max()
    assert film_growth(d, HALF_DEGREE) == pytest.approx(fastest * np.pi / d.omega, rel=1e-4)


def test_oil_stays_put_in_a_turn(pair):
    assert film_growth(pair[0], np.radians(5)) < 0.3
    assert pool_tilt(pair[0], np.radians(5)) < np.radians(5)


def test_gutter_pool_carries_all_the_oil_to_the_pumps(pair):
    """With a very wide gutter the marched pool must match the wide-channel formula."""
    d, _ = pair
    b = Build(gutter_width=2.0)
    z = build_rotor(d, b).pool_depth
    nu, R = MEPH.viscosity(d.T[-1]), d.radius
    per_length = d.mdot / MEPH.density(d.T[-1]) / (2 * np.pi * R)
    exact = (b.pool_at_spoke**4 + 6 * nu * per_length * (np.pi * R / b.spokes) ** 2
             / (d.omega**2 * R * b.gutter_width)) ** 0.25
    assert z == pytest.approx(exact, rel=0.01)


def test_chosen_spin_rate_is_within_two_percent_of_the_lightest():
    rpm = np.arange(15.0, 80.0)
    b = Build()
    r = build_rotor(design_disc(MEPH, 87.5e3, T_IN, T_OUT, rpm), b)
    cost = r.mass + r.pump_power * b.power_penalty
    assert cost[rpm == RPM][0] < 1.02 * cost.min()
    assert 30 < rpm[cost.argmin()] < 50


def test_same_steering_twin_turns_and_single_disc_does_not(turns):
    _, two, _, one = turns
    assert np.degrees(two.error.max()) < 0.5
    assert np.degrees(one.error[-1]) > 20
    assert one.stored.max() == pytest.approx(CMG_MOMENTUM, rel=0.01)     # its gyro filled up
    assert two.stored.max() < 0.6 * CMG_MOMENTUM


def test_single_disc_wobbles_at_the_period_theory_says(turns, solo):
    _, _, J, one = turns
    w, x, y, z = one.attitude.T
    sideways = 2 * (x * z + w * y)          # how far the axle leans out of the turn
    late = sideways[one.t > 100] - np.convolve(sideways, np.ones(15) / 15, "same")[one.t > 100]
    crossings = np.sum(np.diff(np.sign(late[:-15])) != 0)
    period = 2 * (len(late) - 15) * (one.t[1] - one.t[0]) / crossings
    theory = 2 * np.pi * np.sqrt(J[0] * J[1]) / solo[1].momentum
    assert period == pytest.approx(theory, rel=0.15)


def test_turning_creates_no_momentum_from_nowhere(turns, solo):
    """No outside torque, so discs + body + steering gyro must add up to the start."""
    _, _, J, one = turns
    assert one.total_momentum(J, solo[1].momentum) == pytest.approx(
        np.tile([0, 0, solo[1].momentum], (len(one.t), 1)), abs=1e-3 * solo[1].momentum)


def test_coating_matters():
    painted, carbon, metal = (design_disc(MEPH, 87.5e3, T_IN, T_OUT, RPM, **kw).area for kw in
                              ({}, {"coat": CARBON}, {"coat": METAL}))
    assert painted < carbon < metal
    assert metal > 1.4 * painted
