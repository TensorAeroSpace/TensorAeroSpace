"""Strip-theory aerodynamic corrections from DamageState.

All deltas are dimensionless (normalized so they add directly to the base
F-16 coefficients Cy/Cx/Cz/Mx/My/Mz). The base S used for normalisation is
the BaseGeometry's total wing area.

Per-section contributions follow the convention established in Phase 1:
  - cl_alpha_contribution is the section's CL_α (1/rad) — its share of the
    aircraft-level lift-curve slope (aggregate Σ cl_α·area/S_total ≈ 4.5)
  - cd0_contribution is the section's additive contribution to Cx0 (sums
    directly to the aircraft-level Cx0)
"""

from __future__ import annotations

from .geometry import BaseGeometry
from .state import DamageState

_JAGGED_DRAG_COEF = 0.05  # peaks at f=0.5; calibrated heuristically


def _base_wing_area(geo: BaseGeometry) -> float:
    return geo.total_wing_area()


def delta_cy(alpha: float, beta: float, geo: BaseGeometry, state: DamageState) -> float:
    """Lost normal-force contribution: ΔCy = -Σ cl_α_s · α · f_s · (area_s/S_base)."""
    S_base = _base_wing_area(geo)
    if S_base <= 0.0:
        return 0.0
    return float(
        -sum(
            s.cl_alpha_contribution
            * alpha
            * state.section_loss.get(s.name, 0.0)
            * (s.area / S_base)
            for s in geo.sections
            if s.type == "wing"
        )
    )


def delta_cx(alpha: float, beta: float, geo: BaseGeometry, state: DamageState) -> float:
    """Drag delta: lost cd0 contribution + jagged-edge drag from partial damage.

    A fully-lost wing section removes its cd0 contribution from the aircraft
    drag. A partially-damaged section also adds extra "jagged-edge" drag that
    peaks at f=0.5 (full-cut surface gives maximum exposed cross-section).
    """
    S_base = _base_wing_area(geo)
    if S_base <= 0.0:
        return 0.0
    delta = 0.0
    for s in geo.sections:
        f = state.section_loss.get(s.name, 0.0)
        if f <= 0.0:
            continue
        delta -= s.cd0_contribution * f
        if s.type == "wing":
            # Jagged-edge drag: peaks at f=0.5
            delta += _JAGGED_DRAG_COEF * f * (1.0 - f) * (s.area / S_base)
    return float(delta)


def delta_cz(alpha: float, beta: float, geo: BaseGeometry, state: DamageState) -> float:
    """Side-force delta: dominated by vtail loss (proportional to β)."""
    delta = 0.0
    for s in geo.sections:
        f = state.section_loss.get(s.name, 0.0)
        if f <= 0.0:
            continue
        if s.type == "vtail":
            # Treat vtail's cl_alpha-equivalent for sideslip with a small
            # constant. F-16 vertical tail provides ~0.4 /rad effective
            # ∂Cz/∂β at the aircraft level.
            VTAIL_BETA_GAIN = 0.40  # 1/rad
            delta -= VTAIL_BETA_GAIN * beta * f
    return float(delta)


def _max_half_span(geo: BaseGeometry) -> float:
    """Largest absolute span_position over wing sections (used for normalisation)."""
    return max(
        (abs(s.span_position) for s in geo.sections if s.type == "wing"),
        default=1.0,
    )


def delta_mx(alpha: float, beta: float, geo: BaseGeometry, state: DamageState) -> float:
    """Roll-moment coefficient delta from asymmetric lift loss.

    ΔMx (dimensionless) = Σ cl_α_s · α · f_s · (area_s/S_base) · (y_arm_s/b_base)
    where b_base = 2 · max half-span (for normalisation: cmx = Mx/(q·S·l)).
    """
    S_base = _base_wing_area(geo)
    if S_base <= 0.0:
        return 0.0
    b_base = 2.0 * _max_half_span(geo)
    # z points down, so a loss of lift gives a positive force increment
    # along z. Its roll moment is y * delta_Fz.
    return float(
        sum(
            s.cl_alpha_contribution
            * alpha
            * state.section_loss.get(s.name, 0.0)
            * (s.area / S_base)
            * (s.span_position / b_base)
            for s in geo.sections
            if s.type == "wing"
        )
    )


def delta_mz(alpha: float, beta: float, geo: BaseGeometry, state: DamageState) -> float:
    """Yaw-moment coefficient delta from asymmetric drag.

    Uses local ΔCx contribution on each section (lost cd0 + jagged-edge drag),
    multiplied by its y-arm.
    """
    S_base = _base_wing_area(geo)
    if S_base <= 0.0:
        return 0.0
    b_base = 2.0 * _max_half_span(geo)
    out = 0.0
    for s in geo.sections:
        f = state.section_loss.get(s.name, 0.0)
        if f <= 0.0:
            continue
        local_dcx = -s.cd0_contribution * f
        if s.type == "wing":
            local_dcx += _JAGGED_DRAG_COEF * f * (1.0 - f) * (s.area / S_base)
        out += local_dcx * (s.span_position / b_base)
    return float(out)


def delta_my(alpha: float, beta: float, geo: BaseGeometry, state: DamageState) -> float:
    """Pitch-moment coefficient delta from lost lift × x-arm.

    Normalised by S_base × bA_base (area-weighted MAC).
    """
    S_base = _base_wing_area(geo)
    if S_base <= 0.0:
        return 0.0
    # bA_base for normalisation: area-weighted chord over wing sections
    wing_area_chord_sum = sum(
        s.chord * s.area for s in geo.sections if s.type == "wing"
    )
    bA_base = wing_area_chord_sum / S_base if S_base > 0 else 1.0
    if bA_base == 0.0:
        return 0.0
    return float(
        -sum(
            s.cl_alpha_contribution
            * alpha
            * state.section_loss.get(s.name, 0.0)
            * (s.area / S_base)
            * (s.aero_x_arm / bA_base)
            for s in geo.sections
            if s.type in ("wing", "stab")
        )
    )
