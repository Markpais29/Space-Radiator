"""Run the whole model and write docs/data/model.json, the only thing the web page reads.

    python -m discrad.export            write the file
    python -m discrad.export --check    fail if the file no longer matches the model

The page never does physics. Its sliders look values up in the grid saved here.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .constants import YEAR
from .design import POWER, RPM, T_IN, T_OUT, single, twin
from .disc import GAP_RATIO, HUB_RADIUS, design_disc
from .fluids import FLUIDS
from .loss import comparison
from .mass import SHADOW_OIL, Parts, disc_system, monte_carlo, sweep, tables
from .orbit import shadow_options, simulate
from .radiation import AI1, COATINGS, panel_temperature
from .spin import (CMG_MOMENTUM, Satellite, body_inertia, gyro_torque, hub_stress,
                   simulate_turn)
from .structure import build_rotor

OUT = Path(__file__).resolve().parent.parent / "docs" / "data" / "model.json"

POWERS = np.array([25, 35, 50, 70, 100, 140, 175, 250, 350, 500, 700, 1000]) * 1e3
SPINS = np.array([15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70.0])
FLUID_KEYS = ["meph", "dc705", "me2"]
COATING_KEYS = ["paint", "carbon", "metal"]
SAMPLES = 9     # temperatures stored along each disc's radius


def rounded(x, digits=4):
    """Keep `digits` significant figures so the file stays small and stable."""
    if np.ndim(x) == 0 and hasattr(x, "item"):
        x = x.item()    # numpy scalar to plain number
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v, digits) for v in x]
    if isinstance(x, (bool, str, int)) or x is None:
        return x
    return float(f"{float(x):.{digits}g}")


def slider_grid():
    """Every combination the sliders can reach: coating x fluid x power x spin rate."""
    P, S = np.meshgrid(POWERS, SPINS, indexing="ij")
    names = ("radius_m", "gap_m", "system_kg", "oil_kg", "evaporation_kg_yr", "pump_w",
             "film_kg", "film_hub_mm", "film_rim_mm", "rim_speed_ms", "momentum_nms",
             "single_radius_m", "single_momentum_nms")
    grid = {n: [] for n in names}
    share = np.linspace(0, 1, SAMPLES)
    temps = []
    for c in COATING_KEYS:
        for f in FLUID_KEYS:
            whole = disc_system(P, FLUIDS[f], COATINGS[c], rpm=S, pairs=1, gap_ratio=GAP_RATIO)
            d, r = whole.disc, whole.rotor
            d1 = design_disc(FLUIDS[f], P, T_IN, T_OUT, S, coat=COATINGS[c], gap_ratio=1e6)
            r1 = build_rotor(d1)
            values = (d.radius, d.gap, whole.total, 2 * r.oil_mass, 2 * d.evaporation * YEAR,
                      whole.pump_power, 2 * r.film, d.h[0] * 1e3, d.h[-1] * 1e3, d.rim_speed,
                      r.momentum, d1.radius, r1.momentum)
            for n, v in zip(names, values):
                grid[n].append(v)
            x = (d.r - d.r[0]) / (d.r[-1] - d.r[0])
            temps.append([[np.interp(share, x[:, i, j], d.T_surface[:, i, j])
                           for j in range(len(SPINS))] for i in range(len(POWERS))])
    flat = {n: np.concatenate([np.ravel(v) for v in vs]) for n, vs in grid.items()}
    return flat, {"x": share, "temp_k": np.ravel(temps)}


def turn_block():
    (d, r), (d1, r1), sat = twin(), single(), Satellite()
    z = d.gap / 2
    two = simulate_turn(body_inertia(sat, [(d, r, z), (d, r, -z)]), 0.01 * r.momentum, 0.0)
    J = body_inertia(sat, [(d1, r1, z)])
    one = simulate_turn(J, r1.momentum, r1.momentum)
    full = int(np.argmax(one.stored > 0.999 * CMG_MOMENTUM))
    block = {"t_s": two.t, "asked_deg": np.degrees(two.asked)}
    for key, run in (("twin", two), ("single", one)):
        block[key] = {"q": np.round(run.attitude, 5), "error_deg": np.degrees(run.error)}
    facts = {"twin_worst_error_deg": block["twin"]["error_deg"].max(),
             "single_stuck_at_deg": np.degrees(one.asked[full]),
             "single_stuck_after_s": one.t[full],
             "single_final_error_deg": np.degrees(one.error[-1]),
             "wobble_period_s": 2 * np.pi * np.sqrt(J[0] * J[1]) / r1.momentum}
    return block, facts


def headline():
    (d, r), (d1, r1) = twin(), single()
    whole = disc_system(POWER, rpm=RPM, pairs=1, gap_ratio=GAP_RATIO)
    likely = np.percentile(monte_carlo(whole, samples=2000), (10, 50, 90)) * POWER / 1e3
    half = np.radians(0.5)
    return {
        "power_kw": POWER / 1e3, "panel_area_m2": AI1[1],
        "panel_temp_k": panel_temperature(*AI1), "t_in_k": T_IN, "t_out_k": T_OUT, "rpm": RPM,
        "fluid": "meph", "coating": "paint", "disc_diameter_m": 2 * d.radius,
        "disc_area_m2": d.area, "hub_radius_m": HUB_RADIUS, "gap_m": d.gap, "film_hub_mm": d.h[0] * 1e3,
        "film_rim_mm": d.h[-1] * 1e3, "film_kg": 2 * r.film, "oil_kg": 2 * r.oil_mass,
        "transit_s": d.transit_time, "rim_speed_ms": d.rim_speed, "flow_kg_s": 2 * d.mdot,
        "pump_w": whole.pump_power, "system_kg": whole.total,
        "likely_kg": dict(zip(("low", "middle", "high"), likely)),
        "system_kg_per_kw": whole.per_kw, "bare_kg": whole.bare, "evaporation_kg_yr": 2 * d.evaporation * YEAR,
        "hub_stress_mpa": hub_stress(d, r) / 1e6, "momentum_nms": r.momentum,
        "single_diameter_m": 2 * d1.radius, "single_momentum_nms": r1.momentum,
        "single_iss_gyros": r1.momentum / CMG_MOMENTUM,
        "single_torque_nm": gyro_torque(r1.momentum, half),
        "axle_twist_nm": gyro_torque(r.momentum, half)}


def alternatives():
    """The headline radiator built two other ways."""
    main = disc_system(POWER, rpm=RPM, pairs=1, gap_ratio=GAP_RATIO).total
    dark = disc_system(POWER, rpm=RPM, pairs=1, gap_ratio=GAP_RATIO,
                       parts=Parts(shadow_oil=SHADOW_OIL)).total
    small = disc_system(POWER, pairs=2, parts=replace(Parts(), folding=0.0))
    return {"long_shadows": {"kg": dark, "extra_kg": dark - main},
            "two_pairs": {"kg": small.total, "disc_diameter_m": 2 * small.disc.radius,
                          "rpm": small.rpm, "lighter_percent": 100 * (1 - small.total / main)}}


def build():
    grid, profile = slider_grid()
    turn, facts = turn_block()
    model = {
        "headline": {**headline(), **facts},
        "axes": {"power_kw": POWERS / 1e3, "rpm": SPINS, "fluid": FLUID_KEYS,
                 "coating": COATING_KEYS},
        "labels": {"fluid": {k: {"name": FLUIDS[k].name, "note": FLUIDS[k].note}
                             for k in FLUID_KEYS},
                   "coating": {k: {"name": COATINGS[k].name, "note": ""}
                               for k in COATING_KEYS}},
        "grid": grid, "profile": profile, "turn": turn,
        "loss": {"years": 5, "designs": comparison(years=5)},
        **tables(), "alternatives": alternatives(), "crossover": sweep(),
        "orbit": {**simulate(), "options": shadow_options()}}
    return rounded(model)


def same(a, b, rel=5e-3):
    """Equal apart from last-digit differences between computers."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= rel * max(abs(a), abs(b)) + 2e-3
    return a == b


def main(argv):
    text = json.dumps(build(), separators=(",", ":"), allow_nan=False)
    if "--check" in argv:
        if not same(json.loads(OUT.read_text()), json.loads(text)):
            sys.exit("docs/data/model.json is out of date. Run: python -m discrad.export")
        print("model.json matches the model")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n")
    print(f"wrote {OUT} ({len(text) / 1024:.0f} kB)")


if __name__ == "__main__":
    main(sys.argv[1:])
