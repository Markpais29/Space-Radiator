"""Piece 4: fluid loss before and after. Checked against outside numbers and other methods."""
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from discrad.constants import SIGMA, YEAR
from discrad.design import twin
from discrad.fluids import DC705, MEPH
from discrad.loss import (COLLECTOR_MARGIN, SPLASH_LIMIT, VAPOUR, cloud_emittance, comparison,
                          design_droplet_radiator, disc_losses, drop_emittance, gutter_splash,
                          meteoroid_mass_flux, misaimed_nozzle, slowest_turn, splash_number,
                          turn_spill)
from discrad.radiation import absorbed_per_face


@pytest.fixture(scope="module")
def sheet():
    return design_droplet_radiator(MEPH, 175e3)


@pytest.fixture(scope="module")
def designs():
    return {d["key"]: d for d in comparison()}


# ---------------------------------------------------------------- evaporation

def test_evaporation_law_matches_nasas_number_for_a_sister_oil():
    """CR-175033 Table IV lists 1.74e-8 kg/m2/s for DC-704 at 298 K, from the same theory."""
    dc704 = replace(DC705, molar_mass=0.4848, vap_a=11.025, vap_b=5570.0)
    assert dc704.evaporation_flux(298.0) == pytest.approx(1.74e-8, rel=0.15)


def test_oil_batch_spread_matches_nasas_tables():
    """CR-175033 Tables IV and IX, mass loss in kg/m2/s."""
    ours_at_466 = 2.36e-6 * 10 ** (8523 * (1 / 455 - 1 / 466))
    assert 2.31e-7 / ours_at_466 == pytest.approx(VAPOUR["meph"][0], rel=0.2)   # other batch
    assert 3.97e-7 / 1.63e-7 == pytest.approx(VAPOUR["meph"][2], rel=0.05)      # when fresh


@pytest.mark.parametrize("depth, eps", [(1.5, 0.7), (2.0, 0.61), (0.5, 1.0)])
def test_sheet_emittance_against_random_photons(depth, eps):
    """Send diffuse light at the sheet and count what is absorbed. What absorbs, emits."""
    rng = np.random.default_rng(1)
    n = 200_000
    where, way, caught = np.zeros(n), np.sqrt(rng.random(n)), 0
    while len(where):
        where = where - way * np.log(rng.random(len(where)))
        where = where[(where > 0) & (where < depth)]
        absorbed = rng.random(len(where)) < eps
        caught += absorbed.sum()
        where = where[~absorbed]
        way = 2 * rng.random(len(where)) - 1
    assert cloud_emittance(depth, eps) == pytest.approx(caught / n, abs=0.005)


def test_very_thin_sheet_hides_nothing():
    """With no drop behind another, each side sends out 2 x depth x eps."""
    assert cloud_emittance(1e-3, 0.7) == pytest.approx(2 * 1e-3 * 0.7, rel=0.01)


def test_drops_are_not_made_worse_than_nasa_measured():
    assert drop_emittance(600e-6) > 0.61 - 0.05
    assert drop_emittance(200e-6) < drop_emittance(600e-6) < 0.91


def test_drops_cool_to_the_asked_temperature_over_the_sheet(sheet):
    """Follow one kilogram per second along the sheet with an adaptive solver."""
    eps = cloud_emittance(1.5, drop_emittance(300e-6))

    def cool(area, T):
        return -2 * (eps * SIGMA * T**4 - absorbed_per_face(eps)) / (
            sheet.mdot * MEPH.heat_capacity(T))

    end = solve_ivp(cool, (0, float(sheet.area)), [340.0], rtol=1e-9).y[0, -1]
    assert end == pytest.approx(320.0, abs=0.02)


def test_sheet_evaporation_by_hand():
    """Barely cooling sheet: both sides, times the share that gets past the other drops."""
    s = design_droplet_radiator(MEPH, 175e3, 330.1, 329.9)
    by_hand = 2 * s.area * cloud_emittance(1.5, 1.0) * MEPH.evaporation_flux(330.0) * YEAR
    assert s.evaporation == pytest.approx(by_hand, rel=1e-3)


# ---------------------------------------------------------------- the droplet radiator

def test_one_bad_nozzle_loses_a_sheet_in_two_weeks_as_nasa_says(sheet):
    """TM-89852: with 10^5 streams, one misaimed stream loses about the whole sheet in two weeks."""
    share = misaimed_nozzle(sheet) * sheet.streams / 1e5        # same flow in 10^5 streams
    assert 0.5 < share / sheet.sheet_mass < 1.6


def test_streams_hold_about_as_many_drops_as_nasa_expected(sheet):
    """TM-89852: about 10^5 drops in each stream."""
    assert 3e4 < sheet.length / (2.5 * sheet.drop) < 3e5


def test_collector_moves_as_far_as_a_drop_flown_in_a_straight_line(sheet):
    """Let go of a drop, turn the satellite at the peak rate, and see where each one ends up."""
    rate, t = np.radians(60) / 180.0, float(sheet.flight_time)
    nozzle = np.array([-7.0, 0.0])                      # off centre, which must not matter
    speed = np.array([sheet.speed, rate * nozzle[0]])   # the nozzle is moving when it lets go
    drop = nozzle + speed * t
    c, s = np.cos(rate * t), np.sin(rate * t)
    collector = np.array([[c, -s], [s, c]]) @ (nozzle + [sheet.length, 0])
    along_collector = np.array([-s, c])
    miss = (collector - drop) @ along_collector
    assert miss == pytest.approx(rate * sheet.length * t, rel=0.05)


def test_slow_enough_turns_spill_nothing(sheet):
    slow = slowest_turn(sheet)
    assert turn_spill(sheet, duration=slow * 1.01) == 0
    assert turn_spill(sheet, duration=slow * 0.9) > 0
    assert slow > 5 * 180                               # far slower than the turn we want


def test_turning_with_the_sheet_running_loses_more_than_is_in_flight(sheet):
    lost = turn_spill(sheet)
    assert sheet.sheet_mass < lost < sheet.mdot * 180


# ---------------------------------------------------------------- the discs

def test_splash_number_is_the_published_form():
    """Mundo et al. write it as K = Oh Re^1.25."""
    T, d, v = 330.0, 300e-6, 5.0
    mu, gamma = MEPH.viscosity(T) * MEPH.density(T), MEPH.surface_tension(T)
    ohnesorge = mu / np.sqrt(MEPH.density(T) * gamma * d)
    reynolds = v * d / MEPH.viscosity(T)
    assert splash_number(MEPH, T, d, v) == pytest.approx(ohnesorge * reynolds**1.25)


def test_splash_limit_agrees_with_nasas_collector_tests():
    """TM-89852 reports clean capture at every setting below 6 m/s."""
    assert splash_number(MEPH, 320.0, 300e-6, 6.0) < SPLASH_LIMIT
    assert splash_number(MEPH, 320.0, 300e-6, 8.0) > SPLASH_LIMIT


def test_gutter_must_turn_with_the_disc():
    turning, still = gutter_splash(twin()[0])
    assert turning < SPLASH_LIMIT / 20
    assert still > 5 * SPLASH_LIMIT


def test_meteoroid_flux_gives_the_known_density_of_space_dust():
    """Grun et al. quote about 1e-16 g/m3 at 1 AU. Even flux on one side is density x speed / 4."""
    density = 4 * meteoroid_mass_flux() * 1e3 / 20e3
    assert density == pytest.approx(1e-16, rel=0.3)


def test_disc_losses_take_arrays():
    many = disc_losses(*twin(np.array([[100e3], [175e3]]), rpm=np.array([25.0, 35.0, 45.0])))
    one = disc_losses(*twin())
    for key in ("evaporation", "meteoroids", "strays"):
        assert many[key].shape == (2, 3)
        assert many[key][1, 1] == pytest.approx(one[key])


# ---------------------------------------------------------------- before and after

def test_comparison_follows_the_page_contract(designs):
    assert list(designs) == ["droplet_dc705", "droplet_meph", "discs_dc705", "discs_meph"]
    json.dumps(comparison())
    for d in designs.values():
        assert d["low_kg_yr"] <= d["kg_yr"] <= d["high_kg_yr"]
        assert d["kg_yr"] == pytest.approx(sum(p["kg_yr"] for p in d["parts"]))
        assert d["kg_total"] == pytest.approx(5 * d["kg_yr"])


def test_the_oil_fixes_evaporation_and_the_discs_fix_the_rest(designs):
    lost = {k: {p["key"]: p["kg_yr"] for p in d["parts"]} for k, d in designs.items()}
    for shape in ("droplet", "discs"):      # better oil helps either shape a thousandfold
        assert lost[f"{shape}_dc705"]["evaporation"] > 1000 * lost[f"{shape}_meph"]["evaporation"]
    # same oil: a sheet has two open faces, the discs keep oil on one
    ratio = lost["droplet_meph"]["evaporation"] / lost["discs_meph"]["evaporation"]
    assert ratio == pytest.approx(2 * cloud_emittance(1.5, 1.0), rel=0.2)
    assert lost["droplet_meph"]["misses"] + lost["droplet_meph"]["spill"] > 100 * (
        lost["droplet_meph"]["evaporation"])


def test_ranges_are_wide_enough_to_be_honest(designs):
    """Even so, our worst case stays below the droplet radiator's best estimate, but it does
    overlap a droplet radiator that meets NASA's goal and never has a surprise turn."""
    ours, theirs = designs["discs_meph"], designs["droplet_meph"]
    assert ours["high_kg_yr"] < theirs["kg_yr"]
    assert ours["high_kg_yr"] > theirs["low_kg_yr"]
