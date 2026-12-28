"""Common derived parameters for the nonlinear F-16 models."""

_L = 0.0065
_R = 287.0531
_T0 = 288.15
_RHO0 = 1.225


def _isa_dynamic_pressure(altitude_m: float, velocity_mps: float, g: float) -> float:
    T = _T0 - _L * altitude_m
    rho = _RHO0 * (T / _T0) ** (g / (_L * _R) - 1.0)
    return float(0.5 * rho * velocity_mps**2)


class FlightParameters:
    """Keep live derived fields in sync without changing dataclass constructors."""

    V: float
    Oy: float
    g: float
    bA: float
    q: float
    rcgx: float

    def __setattr__(self, name, value):
        # The derived fields first appear in __post_init__. Preserve explicit
        # overrides until the corresponding flight condition changes.
        object.__setattr__(self, name, value)
        if name in ("V", "Oy", "g") and "q" in vars(self):
            self.q = _isa_dynamic_pressure(self.Oy, self.V, self.g)
        elif name == "bA" and "rcgx" in vars(self):
            self.rcgx = -0.05 * self.bA
