"""Piece 1: the AI1 baseline and the two kill checks."""
import numpy as np
import pytest

from discrad.fluids import DC705, MEPH, dc705_vapor_pressure_nasa
from discrad.radiation import (AI1, debye_length, film_emissivity, panel_area,
                               panel_temperature, sheet_emissivity)


def test_ai1_panels_sit_near_322_k_alone_and_331_k_near_earth():
    assert panel_temperature(*AI1, sink=False) == pytest.approx(321.7, abs=0.5)
    assert panel_temperature(*AI1) == pytest.approx(330.6, abs=0.5)


def test_an_earlier_reported_ai1_spec_implies_the_same_temperature():
    """120 kW on 110 m2 was reported before SpaceX's own page said 175 kW on 160 m2."""
    assert panel_temperature(120e3, 110.0) == pytest.approx(panel_temperature(*AI1), abs=0.5)


def test_panel_area_inverts_panel_temperature():
    assert panel_area(120e3, panel_temperature(120e3, 110)) == pytest.approx(110)


@pytest.mark.parametrize("microns, measured", [(100, 0.718), (150, 0.797), (200, 0.818), (300, 0.847)])
def test_oil_sheet_matches_nasa_measurements(microns, measured):
    """Englehart, McConley & Chubb 1996, Fig. 2, measured at 373 K."""
    assert sheet_emissivity(microns * 1e-6, 373.0) == pytest.approx(measured, abs=0.025)


def test_film_on_coated_disc_supports_the_design_emissivity():
    for h in (3e-4, 7e-4, 3e-3):
        assert 0.87 < film_emissivity(h) < 0.92


def test_plasma_hides_charge_within_centimetres():
    lengths = [debye_length(n, e) for n in (1e10, 1e12) for e in (0.1, 0.25)]
    assert max(lengths) < 0.05 and min(lengths) > 1e-3


def test_two_independent_dc705_vapor_pressure_fits_agree():
    for T in (290, 320, 350):
        ratio = DC705.vapor_pressure(T) / dc705_vapor_pressure_nasa(T)
        assert 0.7 < ratio < 1.4


def test_meph_vapor_pressure_matches_the_value_nasa_quotes():
    """CR-175033 Table X lists 1.3e-6 Pa at 373 K. Also proves the fit is in torr."""
    assert MEPH.vapor_pressure(373.0) == pytest.approx(1.3e-6, rel=0.15)


def test_viscosity_passes_through_measured_points():
    for T, cst in ((255, 6450.0), (297, 145.4), (339, 31.9), (394, 10.4)):
        assert MEPH.viscosity(T) * 1e6 == pytest.approx(cst, rel=1e-3)
    assert DC705.viscosity(298.15) * 1e6 == pytest.approx(175.0, rel=1e-3)
    assert np.all(np.diff([MEPH.viscosity(T) for T in range(255, 395, 5)]) < 0)
