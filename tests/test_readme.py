"""The README quotes the model. If the model moves, these fail until the README is updated."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = re.sub(r"\s+", " ", (ROOT / "README.md").read_text())
MODEL = json.loads((ROOT / "docs" / "data" / "model.json").read_text())

HEAD = MODEL["headline"]
PANEL = {p["key"]: p["kg"] for p in MODEL["panel_items"]}
LOSS = {d["key"]: d for d in MODEL["loss"]["designs"]}
SERIES = {s["key"]: s for s in MODEL["crossover"]["series"]}
MARK = {m["vs"]: m for m in MODEL["crossover"]["marks"]}
OTHER = MODEL["alternatives"]

CLAIMS = [      # (words around the number in the README, value from the model, allowed error)
    (r"two discs, ([\d.]+) m across", HEAD["disc_diameter_m"], 0.05),
    (r"\*\*([\d,]+) kg\*\*, everything counted", HEAD["system_kg"], 0.5),
    (r"([\d,]+) kg \(NASA's stretch goal\)", PANEL["panel_goal"], 0.5),
    (r"([\d,]+) kg \(NASA's minimum target\)", PANEL["panel_near"], 0.5),
    (r"([\d,]+) kg \(space station class\)", PANEL["panel_iss"], 0.5),
    (r"\*\*([\d.]+) kg\*\* \(range", LOSS["discs_meph"]["kg_total"], 0.05),
    (r"loses ([\d,]+) kg of oil in 5 years with NASA's best oil",
     LOSS["droplet_meph"]["kg_total"], 0.5),
    (r"and ([\d,]+) kg with the usual one", LOSS["droplet_dc705"]["kg_total"], 0.5),
    (r"under about ([\d.]+) kg/m² \(counting both faces\)",
     MODEL["crossover"]["ai1"]["break_even_kg_per_m2"], 0.05),
    (r"([\d.]+) mm thick at the hub", HEAD["film_hub_mm"], 0.05),
    (r"at the hub and ([\d.]+) mm at the rim", HEAD["film_rim_mm"], 0.05),
    (r"crosses in about ([\d]+) seconds", HEAD["transit_s"], 0.5),
    (r"evaporates at ([\d]+) kg a year", LOSS["discs_dc705"]["parts"][0]["kg_yr"], 0.5),
    (r"stays within ([\d.]+)° of where it should point", HEAD["twin_worst_error_deg"], 0.05),
    (r"The discs are ([\d]+) m across", HEAD["disc_diameter_m"], 0.5),
    (r"SpaceX's satellite is ([\d]+) m tall", HEAD["satellite_tall_m"], 0.5),
    (r"between the discs: ([\d]+) N·m", HEAD["axle_twist_nm"], 0.5),
    (r"needs ([\d]+) kg more oil and tank", OTHER["long_shadows"]["extra_kg"], 0.5),
    (r"stretch-goal panels above about ([\d]+) kW", MARK["panel_goal"]["power_kw"], 0.5),
    (r"a droplet radiator \(([\d.]+) kg/kW\)", SERIES["droplet"]["kg_per_kw"][0], 0.05),
    (r"a liquid belt \(([\d.]+)\)", SERIES["belt"]["kg_per_kw"][0], 0.05),
    (r"still than the discs \(([\d.]+)\)", HEAD["system_kg_per_kw"], 0.05),
    (r"Two pairs of ([\d.]+) m discs", OTHER["two_pairs"]["disc_diameter_m"], 0.05),
    (r"come out about ([\d]+)% lighter", OTHER["two_pairs"]["lighter_percent"], 0.5),
]


@pytest.mark.parametrize("words, value, slack", CLAIMS, ids=[c[0][:40] for c in CLAIMS])
def test_readme_number_matches_the_model(words, value, slack):
    found = re.search(words, README)
    assert found, "the README no longer says this; update the claim list"
    assert float(found.group(1).replace(",", "")) == pytest.approx(value, abs=slack + 1e-9)
