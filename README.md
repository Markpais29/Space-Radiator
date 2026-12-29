# Spinning-disc space radiator

**How light, and how leak-proof, can a spinning liquid radiator be for an AI data centre in orbit?**

An AI satellite turns all of its power into heat, and in space the only way to lose heat is to glow it away. SpaceX's AI1 plans to do that with 160 m² of flat panels. This project models another way: two thin discs spinning in opposite directions, each with a film of oil flowing from hub to rim, glowing in infrared as it goes.

![Two glowing discs on an AI satellite above Earth](docs/img/hero.png)

**[Open the interactive page](https://markpais29.github.io/Space-Radiator/)** to spin it, change the oil, swap in flat panels, and fly it through Earth's shadow. The physics is Python. The page only draws what the model worked out.

## The short answer

For 175 kW, the same heat as SpaceX's AI1:

| | Twin discs (this project) | Flat panels |
|---|---|---|
| Size | two discs, 10.8 m across, 35 rpm | 160 m², both sides glowing |
| Mass | **706 kg**, everything counted | 960 kg (NASA's stretch goal), 1,440 kg (NASA's minimum target), 2,496 kg (space station class) |
| Oil lost in 5 years | **0.8 kg** (range 0.05 to 16) | none |
| Turning the satellite | no net spin, turns normally | turns normally |

Against the classic liquid radiator, which sprays droplets through open space, the same job loses 387 kg of oil in 5 years with NASA's best oil and 2,550 kg with the usual one.

**What this does not show.** SpaceX has not said what AI1's radiator weighs. Its figure of 75 kW per ton for the whole satellite implies something light, so nothing here claims to beat it. Any panel under about 2.2 kg/m² (counting both faces) would beat these discs. Nobody has built one of these at this temperature either.

## How it works

1. Hot oil at 340 K (67 °C) comes up the axle and out onto each disc near the hub.
2. Spin spreads it into a film, 3.2 mm thick at the hub and 0.6 mm at the rim. It crosses in about 25 seconds, cooling to 320 K as it glows.
3. A gutter on the rim turns with the disc, so the oil slides in at a crawl instead of hitting a wall at 20 m/s. A lip catches anything stray.
4. Small pumps in the gutter push the oil back to the hub through hollow spokes.
5. The second disc spins the other way, so the satellite feels no net spin.

## What the model found

- **The usual oil fails.** DC-705, the standard choice for liquid radiators, evaporates at 224 kg a year at this temperature. An oil NASA had made in 1985 (a phenyl-methyl siloxane) cuts that about 2,000 times, to 0.1 kg a year.
- **A gutter that stands still would splash.** The oil would hit it at almost seven times the splash limit. One that spins with the disc stays more than 40 times under it.
- **One disc is not enough.** A single disc doing the whole job stores as much spin as 7.4 space-station gyros. Told to turn 30°, that satellite gets 7° in, swings sideways and wobbles. The twin follows to within 0.2°.
- **The twist has not gone away.** It passes through the axle between the discs: 92 N·m in a 0.5°/s turn.
- **Cold is a problem.** In a long shadow, cutting compute below about 58% makes the oil too thick to pump. Easing to 60% works, but needs 125 kg more oil and tank.
- **Discs beat panels early.** The lightest disc design passes NASA's stretch-goal panels above about 12 kW per satellite. On paper, a droplet radiator (1.5 kg/kW) and a liquid belt (2.6) are lighter still than the discs (4.0), but the droplet one sheds oil and cannot cool while the satellite turns.

## Still open

- **The oil's vapour pressure** was measured at 417 to 465 K and is extrapolated down to 320 K here. It needs a test at the real temperature.
- **Years of sunlight, radiation and atomic oxygen** could thicken the oil or make lighter, faster-evaporating bits.
- **Meteoroids** will pierce the thin disc about 430 times a year. The film should close over the holes, but how much oil each hit throws off is a guess.
- **Folding a 10.8 m disc** for launch and opening it flat. Two pairs of 7.7 m discs would fit Starship's 8 m bay unfolded, and come out about 6% lighter.
- **Starting, stopping and balancing** a film of oil in zero gravity.
- **Seals.** The oil has to cross a spinning joint at each hub.
- **Catching strays with an electric charge** was in the first sketch. Plasma at 600 km hides a charge within a few centimetres, so a plain lip replaced it.

## Run it

```bash
pip install -e ".[dev]"
pytest                      # 113 checks, many against NASA measurements
python -m discrad.export    # rebuild the page's data
python -m http.server -d docs   # then open http://localhost:8000
```

```python
from discrad.design import twin
from discrad.mass import disc_system

disc, rotor = twin(power=175e3)     # one disc of the pair
print(disc.radius, disc.film_mass)  # 5.41 m, 72 kg of oil in the film

best = disc_system(500e3)           # lightest design for 500 kW
print(best.total, best.pairs, best.rpm)
```

## What is where

| File | What it does |
|---|---|
| `discrad/radiation.py` | Panels, how warm space feels at 600 km, how well oil glows, plasma check |
| `discrad/fluids.py` | Three oils: evaporation, thickness, heat capacity, with sources |
| `discrad/disc.py` | The film on one disc: thickness, cooling, size |
| `discrad/structure.py` | Skin, gutter, hollow spokes, pumps |
| `discrad/spin.py` | Gyro loads, whether the oil stays put, turning the satellite |
| `discrad/loss.py` | Oil lost each year, against a droplet radiator |
| `discrad/mass.py` | Every kilogram, uncertainty, and the crossover against panels |
| `discrad/orbit.py` | One orbit through Earth's shadow, and the batteries it takes |
| `discrad/export.py` | Writes `docs/data/model.json` for the page |
| `docs/` | The page: plain HTML, CSS and JavaScript with three.js |

## Sources

**AI1 and panels.** [SpaceX AI1 page](https://www.spacex.com/spacexai/starmind) · [NASA MARVL radiator targets, 2026](https://ntrs.nasa.gov/citations/20260002836) and [slides](https://ntrs.nasa.gov/citations/20250007547) · [Space station cooling system overview](https://www.nasa.gov/wp-content/uploads/2021/02/473486main_iss_atcs_overview.pdf) · White, Fleming & Lee, SAE 932151 (1993) · [Space station gyros](https://ntrs.nasa.gov/citations/20100021932)

**Oils.** [Buch & Huntress, NASA CR-175033](https://ntrs.nasa.gov/citations/19860006911) · [Englehart, McConley & Chubb 1996, how well oil glows](https://ntrs.nasa.gov/citations/19970023379) · Dow Corning DC-705 data sheet

**Other liquid radiators.** [White 1987, droplet radiators, NASA TM-89852](https://ntrs.nasa.gov/citations/19870010920) · [Teagan & Fitzgerald 1986, liquid belt, NASA CR-174901](https://ntrs.nasa.gov/citations/19860006789) · [Mattick & Hertzberg 1985](https://scispace.com/papers/liquid-droplet-radiator-technology-issues-3tp002c50i) · [Juhasz & Peterson 1994 review](https://ntrs.nasa.gov/citations/19940032314)

**Earlier spinning radiators.** [Elliott 1985, rotary disc](https://scispace.com/papers/rotary-radiators-for-reduced-space-powerplant-temperatures-m0noasd79d) · [Kim, Bankoff & Miksis 1993, spinning film held by an electric field](https://scispace.com/papers/design-considerations-for-the-rotating-electrostatic-liquid-4jpmiwr1sl) · [Koeppl 1992, droplet wheel with returning spokes](https://scispace.com/papers/heat-exchanger-especially-for-spacecraft-381kgnrhda) · [Webb & Coomes 1988, spinning bubble](https://patents.google.com/patent/US4789517)

**Space environment.** Grün et al. 1985, meteoroids · Mundo, Sommerfeld & Tropea 1995, splashing · [Battery life tests in low orbit](https://ntrs.nasa.gov/citations/20070022412)

What looks new here, as far as I could find: two discs spinning opposite ways so the satellite can still turn, sized for a 330 K AI satellite, with an open model anyone can run.

## Licence

Code: MIT. Earth images: NASA. [three.js](https://threejs.org) (MIT) and the Red Hat fonts (SIL Open Font Licence) are included in `docs/`.
