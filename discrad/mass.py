"""Piece 5: what the whole radiator weighs, and where discs beat flat panels.

Discs are charged for everything: folding hardware, a heat exchanger, spare oil, five years of
top-up, the satellite mass spent on powering the pumps, and a 25% margin on hardware. Panels get
the benefit of the doubt: only their published mass per area, with no pumps, power or margin.

Mind the area. SpaceX's 160 m2 is one side of a panel that radiates from both. NASA's kg/m2
counts both faces, so those panels are 320 m2 in NASA's terms. See FACES.

SpaceX hasn't said what AI1's radiator weighs, so nothing here is a claim against it. Its goal
of 75 kW per ton for the whole satellite implies something lighter than station-class panels.

Sources
[B86]  Teagan & Fitzgerald, NASA CR-174901 (1986), "Liquid Belt Radiator Design Study".
       Table 4.2 itemises a complete 75 kW oil radiator near room temperature.
[D87]  White, NASA TM-89852 (1987), "Liquid Droplet Radiator Development Status", Fig. 16.
[I93]  White, Fleming & Lee, SAE 932151 (1993), space station photovoltaic radiator.
[S]    NASA, "ISS Active Thermal Control System Overview": size and mass of one radiator.
[M25]  NASA MARVL slides: NTRS 20250007547 (slide 5) and 20250010635.
[M26]  NASA MARVL paper, ICES 2026, Table 4: radiator mass targets.
"""
from dataclasses import dataclass, field, fields, replace

import numpy as np

from .constants import SIGMA, YEAR
from .design import RPM, T_IN, T_OUT
from .disc import GAP_RATIO, design_disc
from .fluids import MEPH
from .loss import SURPRISE_TURNS, design_droplet_radiator, disc_losses
from .radiation import AI1, PAINT, panel_area, panel_temperature, sink_temperature
from .structure import Build, build_rotor


# ---------------------------------------------------------------- the disc radiator

@dataclass(frozen=True)
class Parts:
    """Hardware that build_rotor() doesn't cover. "Assumed" means my estimate, not a source."""
    hub: float = 8.0                # kg per disc: flanges, bearings, spin motor. Assumed
    hub_per_flow: float = 3.0       # kg per kg/s: two-way spinning oil seal, valves. Assumed
    exchanger: float = 0.52e-3      # kg/W: [B86] oil-to-coolant exchanger, 39 kg for 75 kW
    exchanger_drop: float = 50e3    # Pa of oil pressure lost in it. Assumed
    axle_slenderness: float = 0.035     # axle radius / length of one arm. Assumed
    axle_wall: float = 1.0e-3       # m, thinnest tube worth making. Assumed
    axle_strength: float = 100e6    # Pa, cautious for carbon. Assumed
    line_wall: float = 2.7          # kg/m2: oil lines in 1 mm aluminium
    spare: float = 0.10             # extra oil carried, share of what's loaded. Assumed
    tank: float = 0.10              # kg of tank per kg of spare oil. Assumed
    years: float = 5.0              # of losses topped up from the tank
    shadow_oil: float = 0.0         # kg per kg of film. 0 suits an orbit always in sunlight,
                                    # like AI1's. Long shadows need SHADOW_OIL
    folding: float = 0.15           # hinges and latches, share of rotor and axle. Assumed
    margin: float = 0.25            # growth on all hardware. 20-30% is usual for a paper design


# In a long shadow with compute eased to 60%, the film cools and thickens, and the tank has to
# lend out this much oil per kg of film. Worked out in orbit.py; the same within a few percent
# from 10 to 200 kW a pair. Keeping compute at full power needs only 0.02.
SHADOW_OIL = 0.79

NAMES = {
    "skins": "Disc skins and coating",
    "film": "Oil film",
    "rims": "Rim gutters and their oil",
    "spokes": "Hollow spokes and their oil",
    "pumps": "Pumps",
    "hubs": "Hubs, bearings, oil seals",
    "axle": "Axle and oil lines",
    "exchanger": "Heat exchanger",
    "spare_oil": "Spare oil, 5-year top-up, tank",
    "shadow_oil": "Extra oil for long shadows",     # only listed when asked for
    "power": "Satellite mass to power the pumps",
    "folding": "Folding hardware",
    "margin": "Margin on hardware",
}


@dataclass
class System:
    """A complete disc radiator. Numbers cover the whole satellite unless noted."""
    power: np.ndarray       # W
    pairs: np.ndarray       # how many twin-disc units share the job
    rpm: np.ndarray
    gap_ratio: np.ndarray
    disc: object            # one disc
    rotor: object           # one disc's hardware
    pump_power: np.ndarray  # W electrical, all pumps
    items: dict = field(default_factory=dict)   # kg, see NAMES

    @property
    def total(self):
        return sum(self.items.values())

    @property
    def per_kw(self):
        return self.total / (self.power / 1e3)

    @property
    def bare(self):
        """Only what a panel's kg/m2 covers: the radiating hardware and its plumbing."""
        return sum(self.items[k] for k in ("skins", "film", "rims", "spokes", "pumps", "hubs",
                                           "axle"))

    @property
    def per_area(self):
        """kg per m2 counting both faces of every disc, the way NASA counts panels."""
        return self.total / (FACES * 2 * self.pairs * self.disc.area)


def axle_wall(disc, rotor, b, p):
    """Tube wall for one arm: stiff enough, strong enough, and thick enough to make."""
    arm = disc.gap / 2
    radius = p.axle_slenderness * arm
    # Stiff: the disc must sway at least 2.5x faster than it spins, or it could resonate.
    swaying = rotor.mass + 2.25 * (rotor.inertia / 2) / arm**2
    stiff = (2.5 * disc.omega) ** 2 * swaying * arm**3 / 3 / (
        np.pi * radius**3 * b.spoke_modulus)
    # Strong: twice the gyro twist of a 1 degree/s turn.
    strong = 2 * rotor.momentum * np.radians(1.0) / (np.pi * radius**2 * p.axle_strength)
    return np.maximum(np.maximum(stiff, strong), p.axle_wall), radius


def _oil_lines(disc, b, p):
    """Supply and return lines from the exchanger to one hub: oil kg, pipe kg, pressure Pa."""
    f, T, length = disc.fluid, 0.5 * (disc.T[0] + disc.T[-1]), disc.gap
    rho, nu = f.density(T), f.viscosity(T)
    q = disc.mdot / rho
    # bore that balances oil carried against pump power, as for the spokes
    a = (16 * rho * nu * q**2 * b.power_penalty / (np.pi**2 * rho * b.pump_efficiency)) ** (1 / 6)
    speed = q / (np.pi * a**2)
    reynolds = 2 * a * speed / nu
    # smooth flow below Re 2,300, turbulent above 4,000, and a gradual change in between
    rough = np.clip((reynolds - 2300) / 1700, 0, 1)
    friction = (1 - rough) * 64 / reynolds + rough * 0.316 / reynolds**0.25
    drop = friction * length / (2 * a) * rho * speed**2 / 2
    return rho * np.pi * a**2 * length, p.line_wall * 2 * np.pi * a * length, drop


def _evaluate(power, pairs, rpm, gap_ratio, fluid, coat, b, p, nodes=41):
    """Weigh a given design. Every number may be an array of matching shape."""
    power, pairs, rpm, gap_ratio = np.broadcast_arrays(
        *(np.asarray(v, float) for v in (power, pairs, rpm, gap_ratio)))
    disc = design_disc(fluid, power / pairs / 2, T_IN, T_OUT, rpm, gap_ratio=gap_ratio,
                       coat=coat, nodes=nodes)
    rotor = build_rotor(disc, b)
    discs = 2 * pairs

    line_oil, line_pipe, line_drop = _oil_lines(disc, b, p)
    wall, radius = axle_wall(disc, rotor, b, p)
    axle = 2 * np.pi * radius * wall * b.carbon * disc.gap / 2
    feed_power = disc.mdot / fluid.density(T_OUT) * (
        line_drop + p.exchanger_drop) / b.pump_efficiency
    pump_power = discs * (rotor.pump_power + feed_power)

    skins, film = discs * rotor.skin, discs * rotor.film
    pumps = discs * (rotor.pumps + b.pump_mass_per_watt * feed_power)
    hubs = discs * (p.hub + p.hub_per_flow * disc.mdot)
    exchanger = p.exchanger * power
    lost = sum(disc_losses(disc, rotor).values()) * discs
    loaded = discs * (rotor.oil_mass + line_oil)
    folding = p.folding * discs * (rotor.skin + rotor.gutter + rotor.spokes + axle)
    hardware = (skins + pumps + hubs + exchanger + folding
                + discs * (rotor.gutter + rotor.spokes + axle + line_pipe))
    items = {
        "skins": skins, "film": film,
        "rims": discs * (rotor.gutter + rotor.pool),
        "spokes": discs * (rotor.spokes + rotor.spoke_oil),
        "pumps": pumps, "hubs": hubs,
        "axle": discs * (axle + line_pipe + line_oil),
        "exchanger": exchanger,
        "spare_oil": (p.spare * loaded + p.years * lost) * (1 + p.tank),
        "power": pump_power * b.power_penalty,
        "folding": folding, "margin": p.margin * hardware}
    if p.shadow_oil:
        items["shadow_oil"] = p.shadow_oil * film * (1 + p.tank)
    return System(power, pairs, rpm, gap_ratio, disc, rotor, pump_power, items)


RPMS = np.geomspace(12, 400, 50)     # candidates for the lightest design
GAPS = np.linspace(0.8, 2.4, 9)
MOST_PAIRS = 120


def _lightest_unit(power, rpm, gap_ratio, fluid, coat, b, p):
    """Best spin rate and gap for one twin-disc unit at each power (1-D array)."""
    rpms = RPMS if rpm is None else np.array([float(rpm)])
    gaps = GAPS if gap_ratio is None else np.array([float(gap_ratio)])
    P, S, G = np.meshgrid(power, rpms, gaps, indexing="ij")
    total = _evaluate(P, 1.0, S, G, fluid, coat, b, p, nodes=13).total.reshape(len(power), -1)
    best = total.argmin(axis=1)
    return total.min(axis=1), S[0].ravel()[best], G[0].ravel()[best]


def disc_system(power, fluid=MEPH, coat=PAINT, rpm=None, pairs=None, gap_ratio=None,
                build=Build(), parts=Parts()):
    """Weigh the disc radiator for `power` watts (number or array).

    rpm, pairs or gap_ratio left as None are chosen to make it lightest. If all three are given
    they may be arrays too, and the answer comes straight from one pass.
    """
    power = np.asarray(power, float)
    if rpm is not None and pairs is not None and gap_ratio is not None:
        return _evaluate(power, pairs, rpm, gap_ratio, fluid, coat, build, parts)
    if np.ndim(rpm) or np.ndim(gap_ratio) or np.ndim(pairs):
        raise ValueError("arrays of rpm, pairs or gap_ratio need all three to be given")
    flat = np.atleast_1d(power).ravel()
    if pairs is None:
        # Weigh single units of every size, then see how many share each job best.
        size = np.geomspace(max(flat.min() / MOST_PAIRS, 500.0), flat.max(), 80)
        unit = _lightest_unit(size, rpm, gap_ratio, fluid, coat, build, parts)[0]
        n = np.arange(1, MOST_PAIRS + 1)[:, None]
        n = 1 + (n * np.exp(np.interp(np.log(flat / n), np.log(size), np.log(unit)))).argmin(axis=0)
    else:
        n = np.full(flat.shape, pairs)
    _, s, g = _lightest_unit(flat / n, rpm, gap_ratio, fluid, coat, build, parts)
    shape = lambda v: np.reshape(v, power.shape)
    return _evaluate(power, shape(n), shape(s), shape(g), fluid, coat, build, parts)


# ---------------------------------------------------------------- the competition

# NASA's kg/m2 counts both faces. [M25] lists the station's radiators at about 7.0 kg/m2 and
# 1,300 m2, and sizes a panel as "2.5m x 1.0m = 5m2 (double sided)". The station's real hardware
# agrees: 1,122.64 kg over two 23.3 x 3.4 m faces is 7.1 kg/m2. The tests rebuild that.
# (The 5 kg/m2 heat-pipe line in [D87] Fig. 16 counts one face. It isn't used here.)
FACES = 2
STATION_RADIATOR = {"length": 23.3, "width": 3.4, "mass": 1122.64}      # [S] m, m, kg

PANELS = {      # kg per m2, both faces counted. Pumps, power and margin are never added.
    "panel_goal": (3.0, "Flat panels, NASA stretch goal",
                   "[M26] goal: panels and the pipes that feed them"),
    "panel_near": (4.5, "Flat panels, NASA minimum target",
                   "[M26] threshold: panels and the pipes that feed them"),
    "panel_iss": (7.8, "Flat panels, space station class",
                  "[I93] solar-array radiators, with base, folding gear and two coolant loops. "
                  "The station's main radiators work out at 7.1"),
}


def panel_mass(power, kg_per_m2):
    """Flat panels running as warm as SpaceX's: 175 kW needs 160 m2, which is 320 m2 of face."""
    return kg_per_m2 * FACES * panel_area(np.asarray(power, float), panel_temperature(*AI1))


DROPLET_KG_PER_KW = 1.0     # [D87] about 1 kW per kg with DC-705 near 325 K
DROPLET_MISSES = 1e-7       # share of drops that miss. Required by Mattick & Hertzberg 1985


def droplet_mass(power, fluid=MEPH, misses=DROPLET_MISSES, years=5.0,
                 surprise_turns=SURPRISE_TURNS[1]):
    """Classic droplet radiator: 1980s hardware estimate, plus all the oil it sheds (the same
    best estimates as loss.comparison: evaporation, misses and one surprise turn a year)."""
    r = design_droplet_radiator(fluid, power)
    lost = r.evaporation + misses * r.mdot * YEAR + surprise_turns * r.sheet_mass
    return DROPLET_KG_PER_KW * power / 1e3 + years * lost


BELT_KG_PER_M2 = 1.28       # [B86] whole system per m2 of "prime area": both faces of the belt,
BELT_VIEW = 0.9             # less the tenth of the view that the loop itself blocks
BELT_EPS = 0.8


def belt_mass(power):
    """Oil-soaked belt looping through space, sized for the same temperature as the panels."""
    T = panel_temperature(*AI1)
    prime_area = np.asarray(power, float) / (
        BELT_EPS * SIGMA * (T**4 - sink_temperature() ** 4))
    return BELT_KG_PER_M2 * prime_area


# ---------------------------------------------------------------- how sure are we?

@dataclass(frozen=True)
class _VariedFluid:
    base: object
    factor: object

    def viscosity(self, T):
        return self.factor * self.base.viscosity(T)

    def __getattr__(self, name):
        return getattr(self.base, name)


@dataclass(frozen=True)
class _VariedCoat:
    base: object
    factor: object

    @property
    def eps(self):
        return self.factor * self.base.eps

    @property
    def alpha(self):
        return self.base.alpha

    def film_eps(self, thickness):
        return self.factor * self.base.film_eps(thickness)


# (lowest, highest) multiplier on each uncertain input. Most likely value is 1.
RANGES = {
    "skin": (0.75, 1.50),               # 0.2 mm carbon up to 0.5 mm
    "pump_mass_per_watt": (0.6, 2.0),
    "pump_efficiency": (0.8, 1.3),
    "power_penalty": (0.75, 1.5),       # 10-20 kg/kW
    "hub": (0.6, 2.0),
    "hub_per_flow": (0.6, 2.0),
    "exchanger": (0.4, 1.4),            # compact core up to heavier than [B86]
    "folding": (0.4, 2.5),
    "margin": (0.4, 1.6),               # 10-40%
    "viscosity": (0.8, 1.3),            # batch to batch, and running a little cold
    "emissivity": (0.92, 1.02),         # coating ageing under oil
}


def _varied(factors, fluid, coat):
    """Apply a dict of multipliers to the inputs."""
    b, p = Build(), Parts()
    names = {f.name for f in fields(Build)}
    b = replace(b, **{k: v * getattr(b, k) for k, v in factors.items() if k in names})
    p = replace(p, **{k: v * getattr(p, k) for k, v in factors.items()
                      if k in {f.name for f in fields(Parts)}})
    return (_VariedFluid(fluid, factors.get("viscosity", 1.0)),
            _VariedCoat(coat, factors.get("emissivity", 1.0)), b, p)


def monte_carlo(system, fluid=MEPH, coat=PAINT, samples=400, seed=1):
    """kg/kW with every uncertain input drawn at random. Shape (samples, powers).

    Spin rate, gap and number of pairs stay as chosen, since those are fixed before launch.
    """
    rng = np.random.default_rng(seed)
    shape = (samples, np.size(system.power))
    factors = {k: rng.triangular(lo, 1.0, hi, samples)[:, None] for k, (lo, hi) in RANGES.items()}
    cast = lambda v: np.broadcast_to(np.ravel(v), shape)
    return _evaluate(cast(system.power), cast(system.pairs), cast(system.rpm),
                     cast(system.gap_ratio), *_varied(factors, fluid, coat), nodes=13).per_kw


def sensitivity(power=AI1[0], fluid=MEPH, coat=PAINT, **choices):
    """Swing each uncertain input alone: {input: (kg/kW at its low end, at its high end)}."""
    s = disc_system(power, fluid, coat, **choices)
    return {k: tuple(float(_evaluate(s.power, s.pairs, s.rpm, s.gap_ratio,
                                     *_varied({k: f}, fluid, coat)).per_kw) for f in ends)
            for k, ends in RANGES.items()}


# ---------------------------------------------------------------- the crossover chart

def tables(power=AI1[0], rpm=RPM, pairs=1, gap_ratio=GAP_RATIO, **kw):
    """Item-by-item weights of the headline design, next to flat panels for the same heat."""
    s = disc_system(power, rpm=rpm, pairs=pairs, gap_ratio=gap_ratio, **kw)
    return {"mass_items": [{"key": k, "name": NAMES[k], "kg": float(v)}
                           for k, v in s.items.items()],
            "panel_items": [{"key": k, "name": name, "kg_per_m2": density, "note": note,
                             "kg": float(panel_mass(power, density))}
                            for k, (density, name, note) in PANELS.items()]}


def crossing(power, ours, theirs):
    """First power where `ours` drops below `theirs`, or None. Interpolated on a log scale."""
    gap = np.asarray(ours) - np.asarray(theirs)
    below = np.flatnonzero(gap <= 0)
    if len(below) == 0:
        return None
    i = below[0]
    if i == 0:
        return float(power[0])
    share = gap[i - 1] / (gap[i - 1] - gap[i])
    return float(np.exp(np.log(power[i - 1]) + share * np.log(power[i] / power[i - 1])))


AI1_KW_PER_TON = 75.0       # SpaceX's figure for the whole satellite


def ai1_block():
    """How much of SpaceX's whole satellite each radiator would use up.

    AI1's own radiator mass isn't public, so it is None rather than a guess. `break_even_...` is
    the panel weight that would tie with the headline discs. A lighter panel beats them.
    """
    power, area = AI1
    whole = 1e3 * (power / 1e3) / AI1_KW_PER_TON
    discs = float(disc_system(power, rpm=RPM, pairs=1, gap_ratio=GAP_RATIO).total)
    options = {"discs": discs, **{k: float(panel_mass(power, density))
                                  for k, (density, _, _) in PANELS.items()}}
    return {"satellite_kg": whole, "satellite_kg_per_kw": 1e3 / AI1_KW_PER_TON,
            "radiator_kg": None, "break_even_kg_per_m2": discs / (FACES * area),
            "share_percent": {k: 100 * kg / whole for k, kg in options.items()}}


def sweep(powers=np.geomspace(1e3, 10e6, 81), samples=400):
    """Mass per kW against satellite size, for every kind of radiator.

    Starts far below any AI satellite, because that is where discs overtake panels.
    `marks` holds each crossing (None if there isn't one) with its 10-90% range, the best the
    discs ever do against that line (negative percent is lighter), and the odds that the
    lightest disc design wins at AI1's size.
    Anything named shadow_* is the same design carrying extra oil for an orbit with long shadows.
    """
    powers = np.asarray(powers, float)
    s = disc_system(powers)
    shadowed = disc_system(powers, parts=Parts(shadow_oil=SHADOW_OIL)).per_kw
    ours = s.per_kw
    low, high = np.percentile(monte_carlo(s, samples=samples), (10, 90), axis=0)
    at_ai1 = monte_carlo(disc_system(AI1[0]), samples=samples)
    kw = powers / 1e3
    series = [{"key": "discs", "name": "Twin discs, everything counted", "kg_per_kw": ours,
               "low": low, "high": high, "bare_kg_per_kw": s.bare / kw,
               "shadow_kg_per_kw": shadowed,
               "pairs": s.pairs.astype(int), "rpm": s.rpm, "disc_diameter_m": 2 * s.disc.radius}]
    marks = []
    for key, (density, name, note) in PANELS.items():
        line = panel_mass(powers, density) / kw
        series.append({"key": key, "name": name, "kg_per_m2": density, "note": note,
                       "kg_per_kw": line})
        at, first, last, in_shadow = (
            c and c / 1e3 for c in (crossing(powers, v, line) for v in (ours, low, high, shadowed)))
        best = int(np.argmin(ours / line))
        marks.append({"vs": key, "power_kw": at, "kg_per_kw": line[0],
                      "low_kw": first, "high_kw": last, "shadow_power_kw": in_shadow,
                      "closest_kw": kw[best],
                      "closest_percent": 100 * (ours[best] / line[best] - 1),
                      "odds_at_ai1_percent": 100 * float(np.mean(at_ai1 < line[0]))})
    series += [
        {"key": "droplet", "name": "Droplet radiator, on paper",
         "kg_per_kw": droplet_mass(powers) / kw,
         "note": "[D87] hardware estimate plus five years of lost oil. Can't cool while turning"},
        {"key": "belt", "name": "Liquid belt, on paper", "kg_per_kw": belt_mass(powers) / kw,
         "note": "[B86] complete 1986 design study, scaled to this temperature"}]
    return {"power_kw": kw, "series": series, "marks": marks, "ai1": ai1_block()}
