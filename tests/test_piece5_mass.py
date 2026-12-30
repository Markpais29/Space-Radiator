"""Piece 5: what it weighs, and where discs beat panels."""
import json

import numpy as np
import pytest

from discrad.fluids import DC705, FLUIDS, MEPH
from discrad.loss import comparison, disc_losses
from discrad.mass import (AI1, BELT_KG_PER_M2, BELT_VIEW, FACES, NAMES, PANELS, RANGES,
                          SHADOW_OIL, STATION_RADIATOR, Parts, axle_wall, belt_mass, crossing,
                          disc_system, droplet_mass, monte_carlo, panel_mass, sweep, tables)
from discrad.orbit import SHADOW_POWER, Loop, cold_oil, fly, throttled
from discrad.radiation import METAL
from discrad.structure import Build

HEADLINE = dict(rpm=35.0, pairs=1, gap_ratio=1.6)


@pytest.fixture(scope="module")
def ours():
    return disc_system(175e3, **HEADLINE)


@pytest.fixture(scope="module")
def chart():
    return sweep()


def curve(chart, key):
    return next(s for s in chart["series"] if s["key"] == key)


def mark(chart, key):
    return next(m for m in chart["marks"] if m["vs"] == key)


def test_total_matches_a_hand_count(ours):
    """Pencil-and-paper sizes for two 10.8 m discs, item by item, kg."""
    area, rim = np.pi * 5.41**2, 2 * np.pi * 5.41
    # rim pumps (piece 3), plus pushing 2.67 L/s through the lines (57 kPa at Re 2,725, friction
    # factor 0.0285, 31 mm bore, 3.66 m/s) and the exchanger (50 kPa), half of it lost as heat
    pump_w = 2 * (1482 + 2.67e-3 * (57e3 + 50e3) / 0.5)
    hand = {
        "skins": 2 * 0.63 * area,
        "film": 2 * 72,                                 # piece 2
        "rims": 2 * (0.13 * rim + 17.6),                # shell + pool
        "spokes": 2 * (2.2 + 9.8),
        "pumps": 7e-3 * pump_w + 0.2 * 16,
        "hubs": 2 * (8 + 3 * 2.84),
        "axle": 2 * (2 * np.pi * 0.151 * 1e-3 * 1600 * 4.33     # tube
                     + 8.66 * (np.pi * 0.0155**2 * 1056 + 2.7 * 2 * np.pi * 0.0155)),
        "exchanger": 0.52 * 175,
        "power": pump_w / 75}
    for key, kg in hand.items():
        assert float(ours.items[key]) == pytest.approx(kg, rel=0.03), key
    dry = sum(hand[k] for k in ("skins", "pumps", "hubs", "exchanger")) + 2 * (
        0.13 * rim + 2.2 + 6.6 + 2.3)
    folding = 0.15 * (hand["skins"] + 2 * (0.13 * rim + 2.2 + 6.6))
    rest = 34 + folding + 0.25 * (dry + folding)        # spare oil, folding, margin
    assert float(ours.total) == pytest.approx(sum(hand.values()) + rest, rel=0.02)


def test_nothing_is_counted_twice_or_dropped(ours):
    assert ours.items.keys() == NAMES.keys() - {"shadow_oil"}   # AI1's orbit stays in the Sun
    assert float(ours.total) == pytest.approx(sum(float(v) for v in ours.items.values()))
    r, p = ours.rotor, Parts()
    in_rotors = sum(float(ours.items[k]) for k in ("skins", "film", "rims", "spokes"))
    assert in_rotors + 2 * float(r.pumps) == pytest.approx(2 * float(r.mass))
    lost = 2 * p.years * sum(float(v) for v in disc_losses(ours.disc, r).values())
    assert float(ours.items["spare_oil"]) > (1 + p.tank) * (lost + p.spare * 2 * float(r.oil_mass))


def test_page_table_adds_up_to_the_headline_design(ours):
    t = tables()
    assert sum(i["kg"] for i in t["mass_items"]) == pytest.approx(float(ours.total))
    assert [round(i["kg"]) for i in t["panel_items"]] == [960, 1440, 2496]


@pytest.mark.parametrize("power, rpm", [(175e3, 35.0), (87.5e3, 52.0)])
def test_shadow_oil_matches_the_orbit_model(power, rpm):
    """The allowance is a share of the film. Fly two sizes through a long shadow and check."""
    s, k = disc_system(power, rpm=rpm, pairs=1, gap_ratio=1.6), power / 175e3
    loop = Loop(chips=250e3 * k, returning=40 * k, spare=60 * k)
    run = fly(s.disc, throttled(SHADOW_POWER), power=power, samples=61, orbits=2, loop=loop)
    lent = 2 * cold_oil(s.disc, s.rotor, run).spare_oil
    assert SHADOW_OIL * float(s.items["film"]) == pytest.approx(lent, rel=0.05)


def test_long_shadows_cost_what_the_page_says(ours, chart):
    dark = disc_system(175e3, parts=Parts(shadow_oil=SHADOW_OIL), **HEADLINE)
    assert float(dark.items["shadow_oil"]) == pytest.approx(1.1 * 114, rel=0.02)
    assert float(dark.total - ours.total) == pytest.approx(float(dark.items["shadow_oil"]))
    for m in chart["marks"]:        # discs still win, but from a slightly bigger satellite
        assert m["power_kw"] < m["shadow_power_kw"] < 1.3 * m["power_kw"]


def test_weight_per_area_is_close_to_nasas_itemised_belt(ours):
    """CR-174901 costs a complete oil radiator, exchanger and unfolding gear included, at
    1.28 kg/m2 counting both faces. Ours with the same scope should be in that region."""
    same_scope = ours.bare + ours.items["exchanger"] + ours.items["folding"]
    both_faces = FACES * 2 * ours.disc.area
    assert float(same_scope / both_faces) == pytest.approx(BELT_KG_PER_M2, rel=0.3)
    assert float(ours.bare) < 0.7 * float(ours.total)


def test_nasa_counts_both_faces_of_a_panel():
    """Rebuild NASA's own table from the station radiator's real size and mass. MARVL slide 5
    says ~7.0 kg/m2 and ~1300 m2. The station has six of these and four smaller ones."""
    r = STATION_RADIATOR
    one_face = r["length"] * r["width"]
    assert r["mass"] / (FACES * one_face) == pytest.approx(7.0, rel=0.02)
    assert PANELS["panel_iss"][0] == pytest.approx(r["mass"] / (FACES * one_face), rel=0.12)
    assert 10 * one_face < 1300                             # one face each can't get there
    assert 6 * FACES * one_face < 1300 < 10 * FACES * one_face


def test_panels_are_exact():
    """AI1's 160 m2 is 320 m2 of face."""
    for key, kg in (("panel_goal", 960), ("panel_near", 1440), ("panel_iss", 2496)):
        assert panel_mass(AI1[0], PANELS[key][0]) == pytest.approx(kg)
        assert panel_mass(1e6, PANELS[key][0]) == pytest.approx(kg * 1e6 / 175e3)


def test_belt_reproduces_its_own_design_study():
    """CR-174901: belt 3.35 m wide and 43.0 m round, both faces, 0.9 view: 332.1 kg in all.
    The same area rule must also explain its two parametric cases (Table 2.5)."""
    for width, loop, kg, density in ((3.35, 43.0, 332.1, BELT_KG_PER_M2),
                                     (2.90, 36.45, 229.3, 1.20), (3.02, 37.98, 224.1, 1.08)):
        prime_area = BELT_VIEW * FACES * width * loop
        assert density * prime_area == pytest.approx(kg, rel=0.01)
    assert 2 < belt_mass(1e3) < 3


def test_droplet_radiator_pays_for_the_oil_it_loses():
    hardware = 175.0
    assert droplet_mass(175e3, years=0) == pytest.approx(hardware)
    assert droplet_mass(175e3, misses=1e-6) > 5 * hardware
    assert droplet_mass(175e3, DC705) > 4 * droplet_mass(175e3, MEPH)
    # the chart and the oil-loss table must tell the same story
    shed = next(d for d in comparison() if d["key"] == "droplet_meph")["kg_total"]
    assert droplet_mass(175e3) == pytest.approx(hardware + shed, rel=1e-3)


def test_axle_keeps_the_disc_clear_of_resonance():
    """Exact two-degree-of-freedom sway of a heavy disc on the end of the axle."""
    s, b = disc_system(1e6, rpm=20.0, pairs=1, gap_ratio=1.6), Build()
    wall, radius = (float(v) for v in axle_wall(s.disc, s.rotor, b, Parts()))
    assert wall > Parts().axle_wall         # stiffness sets it here, not the thinnest tube
    L, EI = float(s.disc.gap) / 2, np.pi * radius**3 * wall * b.spoke_modulus
    K = EI / L**3 * np.array([[12, -6 * L], [-6 * L, 4 * L**2]])
    M = np.diag([float(s.rotor.mass), float(s.rotor.inertia) / 2])
    sway = np.sqrt(np.linalg.eigvals(np.linalg.solve(M, K)).real.min())
    assert sway / float(s.disc.omega) == pytest.approx(2.5, rel=0.06)


def test_no_random_design_beats_the_chosen_one():
    best = disc_system(400e3)
    rng = np.random.default_rng(0)
    n = 500
    others = disc_system(np.full(n, 400e3), pairs=rng.integers(1, 12, n).astype(float),
                         rpm=rng.uniform(12, 120, n), gap_ratio=rng.uniform(0.8, 2.4, n))
    assert float(best.total) < others.total.min() * 1.005


def test_headline_design_is_close_to_the_lightest(ours):
    assert float(ours.total) < 1.05 * float(disc_system(175e3).total)


def test_arrays_match_one_at_a_time():
    P, S = np.meshgrid([50e3, 175e3], [25.0, 35.0, 50.0], indexing="ij")
    many = disc_system(P, rpm=S, pairs=1, gap_ratio=1.6).total
    one = [[float(disc_system(p, rpm=s, pairs=1, gap_ratio=1.6).total) for s in S[0]]
           for p in P[:, 0]]
    assert many == pytest.approx(np.array(one))


def test_the_choices_that_should_hurt_do(ours):
    assert disc_system(175e3, DC705, **HEADLINE).total > 2 * ours.total     # five years of top-up
    assert disc_system(175e3, coat=METAL, **HEADLINE).total > 1.3 * ours.total
    small = [float(disc_system(p).per_kw) for p in (5e3, 10e3, 20e3, 40e3)]
    assert small == sorted(small, reverse=True)     # fixed parts are spread over more power


def test_crossing_finds_where_two_lines_meet():
    p = np.geomspace(1, 1000, 50)
    assert crossing(p, 100 / p, np.ones(50)) == pytest.approx(100, rel=0.02)
    assert crossing(p, 100 / p + 2, np.ones(50)) is None


def test_each_crossing_is_real(chart):
    """Weigh designs just either side of every crossing on the chart."""
    for m in chart["marks"]:
        line = m["kg_per_kw"]
        assert disc_system(0.9e3 * m["power_kw"]).per_kw > line
        assert disc_system(1.1e3 * m["power_kw"]).per_kw < line
        assert m["low_kw"] < m["power_kw"] < m["high_kw"]


def test_the_win_at_ai1_size_is_bigger_than_the_doubt(chart, ours):
    """Every crossing sits far below 175 kW, and even a pessimistic disc beats NASA's goal."""
    assert all(m["high_kw"] < 50 for m in chart["marks"])
    goal = mark(chart, "panel_goal")["kg_per_kw"]
    assert np.percentile(monte_carlo(ours), 90) < goal
    # but charge discs for everything and panels at half NASA's goal, and panels win
    assert ours.per_kw > 0.5 * goal


def test_spacex_radiator_mass_is_not_guessed(chart):
    a = chart["ai1"]
    assert a["satellite_kg"] == pytest.approx(2333, abs=1)          # 175 kW at 75 kW per ton
    assert a["satellite_kg_per_kw"] == pytest.approx(13.3, abs=0.05)
    assert a["radiator_kg"] is None
    assert a["share_percent"]["panel_iss"] > 95     # a station-class radiator is a whole AI1
    assert a["share_percent"]["discs"] == pytest.approx(31, abs=1.5)
    assert a["break_even_kg_per_m2"] * 320 == pytest.approx(
        a["share_percent"]["discs"] / 100 * a["satellite_kg"])


def test_uncertainty_band_wraps_the_best_estimate(chart):
    d = curve(chart, "discs")
    assert np.all(d["low"] < d["kg_per_kw"]) and np.all(d["kg_per_kw"] < d["high"])


def test_monte_carlo_is_repeatable_and_centred(ours, monkeypatch):
    assert np.array_equal(monte_carlo(ours, samples=20), monte_carlo(ours, samples=20))
    monkeypatch.setattr("discrad.mass.RANGES", {k: (1 - 1e-9, 1 + 1e-9) for k in RANGES})
    assert monte_carlo(ours, samples=3) == pytest.approx(float(ours.per_kw), rel=2e-3)


def test_chart_block_has_what_the_page_reads(chart):
    keys = [s["key"] for s in chart["series"]]
    assert keys == ["discs", "panel_goal", "panel_near", "panel_iss", "droplet", "belt"]
    assert all(len(s["kg_per_kw"]) == len(chart["power_kw"]) for s in chart["series"])
    from discrad.export import rounded
    json.dumps(rounded(chart), allow_nan=False)


def test_pump_power_has_no_jumps():
    """Oil lines go from smooth to turbulent flow somewhere in this range. No sudden step."""
    power = np.geomspace(20e3, 1e6, 1500)
    for fluid in FLUIDS.values():
        pumps = disc_system(power, fluid, rpm=35.0, pairs=1, gap_ratio=1.6).pump_power
        assert np.abs(np.diff(np.log(pumps))).max() < 0.01
