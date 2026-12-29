"""The headline design: one satellite, SpaceX AI1's heat load, two discs."""
from .disc import design_disc
from .fluids import MEPH
from .radiation import AI1
from .structure import Build, build_rotor

POWER = AI1[0]          # W of heat, all of the compute
T_IN, T_OUT = 340.0, 320.0  # K, oil at the hub and at the rim. Averages out at AI1's panels.
RPM = 35.0


def twin(power=POWER, fluid=MEPH, rpm=RPM, build=Build(), **kw):
    """One of the two matching discs. Double everything for the satellite."""
    disc = design_disc(fluid, power / 2, T_IN, T_OUT, rpm, **kw)
    return disc, build_rotor(disc, build)


def single(power=POWER, fluid=MEPH, rpm=RPM, build=Build(), **kw):
    """One big disc doing the whole job, with nothing facing its back."""
    disc = design_disc(fluid, power, T_IN, T_OUT, rpm, gap_ratio=1e6, **kw)
    return disc, build_rotor(disc, build)
