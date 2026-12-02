from .alinea import ALINEA
from .base import Controller, FixedRate, NoControl, Observation
from .li_savla import LiSavlaAdaptiveMPC
from .robust_stl_mpc import RobustSTLMPC

__all__ = ["ALINEA", "Controller", "FixedRate", "NoControl", "Observation",
           "LiSavlaAdaptiveMPC", "NominalLPMPC", "RobustSTLMPC"]


def __getattr__(name):
    # cvxpy is only needed for the MPC; import it on first use.
    if name == "NominalLPMPC":
        from .mpc_lp import NominalLPMPC
        return NominalLPMPC
    raise AttributeError(name)
