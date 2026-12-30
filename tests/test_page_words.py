"""The web page says some results in everyday words. These fail if the model stops backing them."""
import json
import re
from pathlib import Path

import pytest

from discrad.constants import YEAR
from discrad.loss import meteoroid_count

DOCS = Path(__file__).resolve().parent.parent / "docs"
PAGE = re.sub(r"<[^>]+>|\s+", " ", (DOCS / "index.html").read_text())
PAGE = re.sub(r"\s+", " ", PAGE)
MODEL = json.loads((DOCS / "data" / "model.json").read_text())
HEAD = MODEL["headline"]
GOAL = MODEL["panel_items"][0]["kg"]
LOSS = {d["key"]: d for d in MODEL["loss"]["designs"]}
CUP = 0.237 * 1.08      # kg of oil in a US cup
GRAIN = 1.3e-6          # g, a 0.1 mm speck of dust, enough to pierce the 0.3 mm skin


def oil_on_board_dc705():
    a, g = MODEL["axes"], MODEL["grid"]
    fluid, power, rpm = a["fluid"].index("dc705"), a["power_kw"].index(175), a["rpm"].index(35)
    return g["oil_kg"][(fluid * len(a["power_kw"]) + power) * len(a["rpm"]) + rpm]


CLAIMS = {
    "more than 100 room heaters": HEAD["power_kw"] / 1.5 > 100,                 # 1.5 kW each
    "as big as a volleyball court": abs(HEAD["panel_area_m2"] / (18 * 9) - 1) < 0.05,
    "as wide as a school bus is long": 10.5 < HEAD["disc_diameter_m"] < 12.5,   # 35 to 40 ft
    "thinner than a credit card at the edge": HEAD["film_rim_mm"] < 0.76,
    "About a fifth less than a panel that size, even at NASA’s toughest target":
        0.17 < 1 - HEAD["likely_kg"]["middle"] / GOAL < 0.25 and HEAD["likely_kg"]["high"] < GOAL,
    "less than a cup a year": LOSS["discs_meph"]["kg_yr"] < CUP,
    "under a cup a year": LOSS["discs_meph"]["kg_yr"] < CUP,
    "usual oil would all evaporate within a year":
        LOSS["discs_dc705"]["parts"][0]["kg_yr"] > oil_on_board_dc705(),
    "The discs are 11 m across. SpaceX’s satellite is 30 m tall.":
        round(HEAD["disc_diameter_m"]) == 11 and HEAD["satellite_tall_m"] == 30,
    "A third as tall as SpaceX’s satellite": 0.30 < HEAD["disc_diameter_m"] / HEAD["satellite_tall_m"] < 0.37,
    "their pushes cancel out": HEAD["twin_worst_error_deg"] < 0.5,
    "hundreds of tiny holes":
        200 < 2 * HEAD["disc_area_m2"] * meteoroid_count(GRAIN) * YEAR < 1000,
}


@pytest.mark.parametrize("words", CLAIMS)
def test_plain_words_match_the_model(words):
    assert words in PAGE, "the page no longer says this; update the claim list"
    assert CLAIMS[words]
