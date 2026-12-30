# Keeping AI cool in space

**A lighter way to cool AI satellites: two spinning discs covered in a thin layer of hot oil.**

![Two spinning discs of hot oil on an AI satellite above Earth](docs/img/hero.jpg)

**[Open the interactive page](https://markpais.com/Space-Radiator/)** for the story in seven short questions, then fly the satellite yourself.

## Why I started this

SpaceX plans to cool its AI satellites with big panels that shine heat out into space. That got me thinking: what other ways are there to get to the same result, and keep the chips cool? I started brainstorming, and this is what came out of it. I dreamed it up, then brought it to life with Claude.

By [Mark Pais](https://markpais.com), astrophysics at Michigan State University.

## Why this matters

AI computers run hot. The US has cleared SpaceX to launch [up to a million AI satellites](https://satellitetoday.com/connectivity/2026/11/25/fcc-approves-spacexs-1-million-satellite-orbital-data-center-constellation), and every one of them has to get rid of its heat.

That is harder than it sounds. Space is cold, but it is also empty, so there is no air to carry heat away. It is like the inside of a thermos. The only way out is to shine the heat away as light our eyes can't see. Today that takes big, heavy panels, and every kilogram costs thousands of dollars to launch.

## The idea

Let hot oil do the shining. Two thin discs, each as wide as a school bus is long, spin in opposite directions. Oil carries the heat onto them, spreads out thinner than a credit card, cools as it shines, gets caught at the rim, and is pumped back for more.

The closest earlier design is a [spinning oil disc](https://www.osti.gov/servlets/purl/10183849) that David Elliott sketched at NASA's Jet Propulsion Laboratory in 1984. This project uses a pair that spin in opposite directions so the satellite stays steady, picks an oil that lasts, and fits it all to today's AI satellites. A search of papers and patents found nobody who had paired two oil discs before.

## What it achieves, on paper

For one AI satellite making 175 kW of heat, about the same as 115 room heaters:

| | Two discs (this project) | Flat panels (SpaceX's way) |
|---|---|---|
| Size | two discs, 10.8 m across, 35 rpm | 160 m² of panel, on a satellite 30 m tall |
| Weight | **706 kg**, everything counted (likely 690 to 810) | 960 kg (NASA's stretch goal), 1,440 kg (NASA's minimum target), 2,496 kg (space station class) |
| Oil lost in 5 years | **0.8 kg** (range 0.05 to 16) | none |
| Turning the satellite | turns normally | turns normally |

- **It is compact.** The discs are 11 m across. SpaceX's satellite is 30 m tall once its panel unfolds.
- **It is lighter.** Discs beat NASA's stretch-goal panels above about 12 kW per satellite, and AI satellites are far bigger than that.
- **It stays steady.** The two discs spin in opposite directions, so their pushes cancel out. Told to turn 30°, the satellite stays within 0.2° of where it should point.
- **It keeps its oil.** The old alternative, spraying droplets through open space and catching them, loses 387 kg of oil in 5 years with NASA's best oil and 2,550 kg with the usual one.
- **The oil lasts.** The usual oil, DC-705, evaporates at 224 kg a year at this temperature, more than all the oil on board. One made for NASA in 1985 (a phenyl-methyl siloxane) cuts that about 2,000 times.

**What this does not show.** SpaceX has not said what its own radiator weighs. Its figure of 75 kW per ton for the whole satellite implies something light, so nothing here claims to beat it. Any panel under about 2.2 kg/m² (counting both faces) would beat these discs. And nobody has built one.

## How it works

1. Hot oil at 340 K (67 °C) comes up the axle and out onto each disc near the hub.
2. Spin spreads it into a film, 3.2 mm thick at the hub and 0.6 mm at the rim. It crosses in about 25 seconds, cooling to 320 K as it glows.
3. A gutter on the rim turns with the disc, so the oil slides in at a crawl instead of hitting a wall at 20 m/s. A lip catches anything stray.
4. Small pumps in the gutter push the oil back to the hub through hollow spokes.
5. The second disc spins the other way, so the satellite feels no net spin. The twist does not vanish. It passes through the axle between the discs: 92 N·m in a 0.5°/s turn.

## What else the model found

- **A gutter that stands still would splash.** The oil would hit it at almost seven times the splash limit. One that spins with the disc stays more than 40 times under it.
- **Cold is a problem.** In a long shadow, cutting compute below about 58% makes the oil too thick to pump. Easing to 60% works, but needs 125 kg more oil and tank.
- **Two other liquid coolers are lighter on paper.** Per kilowatt, a droplet radiator (3.2 kg/kW) and a liquid belt (2.6) are lighter still than the discs (4.0), but the droplet one sheds oil and can only cool in slow turns.

## Still open

- **Nobody has tested the disc itself.** The next step is a small one spreading hot oil in a vacuum tank.
- **The oil's vapour pressure** was measured at 417 to 465 K and is extrapolated down to 320 K here.
- **Years of sunlight, radiation and atomic oxygen** could thicken the oil or make lighter, faster-evaporating bits.
- **Meteoroids** will pierce the discs about 430 times a year. The film should close over the holes, but how much oil each hit throws off is a guess.
- **Folding a 10.8 m disc** for launch and opening it flat. Two pairs of 7.7 m discs would fit Starship's 8 m bay unfolded, and come out about 6% lighter.
- **Seals, starting and stopping.** The oil has to cross a spinning joint at each hub, for years, and settle without gravity.
- **Escaped oil** could settle on solar wings and lenses.
- **A closed disc, like Elliott's,** would lose even less oil. It deserves another look.

## Run it

```bash
pip install -e ".[dev]"
pytest                          # physics checks, plus checks that every quoted number is current
python -m discrad.export        # rebuild the page's data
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

**AI1 and panels.** [SpaceX AI1 page](https://www.spacex.com/spacexai/starmind) · [NASA MARVL radiator targets, 2026](https://ntrs.nasa.gov/citations/20260002836) and [slides](https://ntrs.nasa.gov/citations/20250007547) (set for a nuclear Mars ship) · [Space station cooling system overview](https://www.nasa.gov/wp-content/uploads/2021/02/473486main_iss_atcs_overview.pdf) · White, Fleming & Lee, SAE 932151 (1993) · [Space station gyros](https://ntrs.nasa.gov/citations/20100021932)

**Oils.** [Buch & Huntress, NASA CR-175033](https://ntrs.nasa.gov/citations/19860006911) · [Englehart, McConley & Chubb 1996, how well oil glows](https://ntrs.nasa.gov/citations/19970023379) · Dow Corning DC-705 data sheet

**Earlier spinning coolers.** [Elliott 1984, rotating disk radiator, JPL](https://www.osti.gov/servlets/purl/10183849) and [1985](https://scispace.com/papers/rotary-radiators-for-reduced-space-powerplant-temperatures-m0noasd79d) · [Apley & Babb 1988, four counter-rotating lithium rings](https://scispace.com/papers/rotating-solid-radiative-coolant-system-for-space-nuclear-42gkuirgpo) · [Webb & Coomes 1988, spinning bubble](https://patents.google.com/patent/US4789517) · [Koeppl 1992, droplet wheel with returning spokes](https://scispace.com/papers/heat-exchanger-especially-for-spacecraft-381kgnrhda) · [Kim, Bankoff & Miksis 1993, film held by an electric field](https://scispace.com/papers/design-considerations-for-the-rotating-electrostatic-liquid-4jpmiwr1sl)

**Other liquid coolers.** [White 1987, droplet radiators, NASA TM-89852](https://ntrs.nasa.gov/citations/19870010920) · [Teagan & Fitzgerald 1986, liquid belt, NASA CR-174901](https://ntrs.nasa.gov/citations/19860006789) · [Mattick & Hertzberg 1985](https://scispace.com/papers/liquid-droplet-radiator-technology-issues-3tp002c50i) · [Juhasz & Peterson 1994 review](https://ntrs.nasa.gov/citations/19940032314)

**Space environment.** Grün et al. 1985, meteoroids · Mundo, Sommerfeld & Tropea 1995, splashing · [Battery life tests in low orbit](https://ntrs.nasa.gov/citations/20070022412)

## Licence

Code: MIT. Earth images: NASA. [three.js](https://threejs.org) (MIT) and the Red Hat fonts (SIL Open Font Licence) are included in `docs/`.
