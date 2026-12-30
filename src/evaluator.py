"""Exact room and two-shift rotation simulator/evaluator for Simplex Island."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.roster import ActiveSkill, OwnedOperator
from src.skills import (
    DORM_RECOVERY_BY_LEVEL,
    DURIN_OPERATOR_NAMES,
    FACTORY_CAPACITY_MODS,
    HOUEI_HUNTING_SQUAD_NAMES,
    KNIGHT_OPERATOR_NAMES,
    METALWORK_BUFF_IDS,
    OPERATION_PLATFORM_NAMES,
    PINUS_SYLVESTRIS_BUFF_IDS,
    RHINE_TECH_BUFF_IDS,
    ROOM_DRAIN_MODS,
    SELF_DRAIN_MODS,
    SOUBO_ADVENTURERS_NAMES,
    STANDARDIZATION_BUFF_IDS,
    TRADING_ORDER_LIMIT_MODS,
    TRADING_TAILORING_HIGH,
    TRADING_TAILORING_SLIGHT,
    BaseContext,
    BaseTokens,
    is_alter_operator,
    is_cc_smiley_skill,
    parse_control_skill,
    parse_dorm_skill,
    parse_office_skill,
    parse_power_skill,
    parse_reception_skill,
    reception_operator_innate_pct,
    reception_room_and_ambience_pct,
    skill_applies_to_product,
    time_avg_jaye_e0_bonus,
    time_avg_linear_ramp,
    time_avg_totter_efficiency,
)


FACTORY_GOLD_ITEM_WEIGHT: int = 2
FACTORY_EXP_ITEM_WEIGHT: dict[int, int] = {1: 2, 2: 3, 3: 5}
FACTORY_EXP_ITEM_VALUE: dict[int, float] = {1: 200.0, 2: 400.0, 3: 1000.0}


def _avg_token_fn(tok: BaseTokens, fn: Callable[[int, int], float]) -> float:
    """Evaluate a (worldly_plight, perception_info) function time-averaged across Ling/Dusk crossings."""
    if not tok.token_segments:
        return fn(tok.worldly_plight, tok.perception_info)
    return sum(w * fn(wp, pi) for w, wp, pi in tok.token_segments)


@dataclass(frozen=True)
class RoomEvaluation:
    """Simulated output and morale stats for a single facility during a shift."""

    facility_id: str
    room_type: str
    level: int
    product: str
    operators: tuple[OwnedOperator, ...]
    efficiency_pct: float
    drains_per_hour: tuple[float, ...]
    max_drain_per_hour: float
    lmd_per_hour: float = 0.0
    gold_consumed_per_hour: float = 0.0
    gold_produced_per_hour: float = 0.0
    gold_lmd_equiv_per_hour: float = 0.0
    exp_per_hour: float = 0.0
    effective_order_limit: int = 0
    effective_capacity: int = 0
    dorm_single_target_bonus: float = 0.0
    hours_to_cap: float = 0.0
    capped_by_storage: bool = False
    drone_lmd_per_drone: float = 0.0
    drone_gold_per_drone: float = 0.0


@dataclass(frozen=True)
class ShiftEvaluation:
    """Aggregated evaluation across all 7 facilities in a single shift."""

    rooms: dict[str, RoomEvaluation]
    max_drain_per_hour: float
    trading_lmd_per_hour: float
    gold_consumed_per_hour: float
    gold_produced_per_hour: float
    gold_lmd_equiv_per_hour: float
    exp_per_hour: float
    instant_value_per_hour: float


@dataclass(frozen=True)
class TwoShiftEvaluation:
    """Full Shift A + Shift B cycle simulation results."""

    shift_a: ShiftEvaluation
    shift_b: ShiftEvaluation
    shift_a_hours: float
    shift_b_hours: float
    cycle_hours: float
    bottleneck_operators_a: tuple[str, ...]
    steady_state_feasible: bool
    max_shift_b_morale_used: float
    avg_trading_lmd_per_hour: float
    avg_gold_produced_per_hour: float
    avg_gold_consumed_per_hour: float
    avg_net_gold_per_hour: float
    avg_gold_lmd_equiv_per_hour: float
    avg_exp_per_hour: float
    objective_per_hour: float


@dataclass(frozen=True)
class FullShiftEvaluation:
    """Aggregated evaluation across every modeled facility in a full base shift."""

    rooms: dict[str, RoomEvaluation]
    tokens: BaseTokens
    max_production_drain_per_hour: float
    max_cc_drain_per_hour: float
    trading_lmd_per_hour: float
    gold_consumed_per_hour: float
    gold_produced_per_hour: float
    gold_lmd_equiv_per_hour: float
    exp_per_hour: float
    drone_rate_per_hour: float
    instant_value_per_hour: float


@dataclass(frozen=True)
class DroneTargetSlice:
    """Single target room's share of allocated Power Plant drones."""

    target: str
    share_pct: float
    drones_per_hour: float
    output_per_day: float
    output_unit: str


@dataclass(frozen=True)
class DroneAllocationResult:
    """Exact cross-shift drone allocation outcome and per-resource daily/hourly deltas."""

    bonus_per_hour: float = 0.0
    target_summary: str = ""
    drone_lmd_per_hour: float = 0.0
    drone_gold_produced_per_hour: float = 0.0
    drone_gold_consumed_per_hour: float = 0.0
    drone_exp_per_hour: float = 0.0
    allocations: tuple[DroneTargetSlice, ...] = ()


@dataclass(frozen=True)
class FullTwoShiftEvaluation:
    """Full Shift A + Shift B cycle simulation across all modeled base facilities."""

    shift_a: FullShiftEvaluation
    shift_b: FullShiftEvaluation
    shift_a_hours: float
    shift_b_hours: float
    cycle_hours: float
    bottleneck_operators_a: tuple[str, ...]
    steady_state_feasible: bool
    max_shift_b_morale_used: float
    avg_trading_lmd_per_hour: float
    avg_gold_produced_per_hour: float
    avg_gold_consumed_per_hour: float
    avg_net_gold_per_hour: float
    avg_gold_lmd_equiv_per_hour: float
    avg_exp_per_hour: float
    avg_drone_rate_per_hour: float
    objective_per_hour: float
    shift_a_draining_ops: int = 0
    shift_b_draining_ops: int = 0
    dorm_capacity: int = 0
    drone_bonus_per_hour: float = 0.0
    drone_target_summary: str = ""
    drone_lmd_per_hour: float = 0.0
    drone_gold_produced_per_hour: float = 0.0
    drone_gold_consumed_per_hour: float = 0.0
    drone_exp_per_hour: float = 0.0
    drone_allocations: tuple[DroneTargetSlice, ...] = ()

    @property
    def peak_draining_ops(self) -> int:
        return max(self.shift_a_draining_ops, self.shift_b_draining_ops)

    @property
    def dorm_capacity_feasible(self) -> bool:
        return self.peak_draining_ops <= self.dorm_capacity

    @property
    def fully_sustainable(self) -> bool:
        return self.steady_state_feasible and self.dorm_capacity_feasible

    @property
    def total_trading_lmd_per_hour(self) -> float:
        return self.avg_trading_lmd_per_hour + self.drone_lmd_per_hour

    @property
    def total_gold_produced_per_hour(self) -> float:
        return self.avg_gold_produced_per_hour + self.drone_gold_produced_per_hour

    @property
    def total_gold_consumed_per_hour(self) -> float:
        return self.avg_gold_consumed_per_hour + self.drone_gold_consumed_per_hour

    @property
    def total_net_gold_per_hour(self) -> float:
        return self.total_gold_produced_per_hour - self.total_gold_consumed_per_hour

    @property
    def total_exp_per_hour(self) -> float:
        return self.avg_exp_per_hour + self.drone_exp_per_hour


@dataclass(frozen=True)
class FullCyclicEvaluation:
    """Multi-period cyclic full-base schedule verified by forward morale simulation."""

    shifts: tuple[FullShiftEvaluation, ...]
    num_shifts: int
    shift_hours: float
    cycle_hours: float
    steady_state_feasible: bool
    min_morale_seen: float
    max_dorm_used: int
    dorm_capacity: int
    morale_violations: tuple[str, ...]
    avg_trading_lmd_per_hour: float
    avg_gold_produced_per_hour: float
    avg_gold_consumed_per_hour: float
    avg_net_gold_per_hour: float
    avg_gold_lmd_equiv_per_hour: float
    avg_exp_per_hour: float
    avg_drone_rate_per_hour: float
    objective_per_hour: float
    drone_bonus_per_hour: float = 0.0
    drone_target_summary: str = ""
    drone_lmd_per_hour: float = 0.0
    drone_gold_produced_per_hour: float = 0.0
    drone_gold_consumed_per_hour: float = 0.0
    drone_exp_per_hour: float = 0.0
    drone_allocations: tuple[DroneTargetSlice, ...] = ()

    @property
    def total_trading_lmd_per_hour(self) -> float:
        return self.avg_trading_lmd_per_hour + self.drone_lmd_per_hour

    @property
    def total_gold_produced_per_hour(self) -> float:
        return self.avg_gold_produced_per_hour + self.drone_gold_produced_per_hour

    @property
    def total_gold_consumed_per_hour(self) -> float:
        return self.avg_gold_consumed_per_hour + self.drone_gold_consumed_per_hour

    @property
    def total_net_gold_per_hour(self) -> float:
        return self.total_gold_produced_per_hour - self.total_gold_consumed_per_hour

    @property
    def total_exp_per_hour(self) -> float:
        return self.avg_exp_per_hour + self.drone_exp_per_hour


def compute_room_drains(
    room_type: str,
    operators: tuple[OwnedOperator, ...],
    product: str,
    config: dict[str, Any],
    base_ctx: BaseContext | None = None,
) -> tuple[tuple[float, ...], float]:
    """Compute per-operator hourly morale drain rates in a room."""
    n = len(operators)
    if n == 0:
        return ((), 0.0)

    morale_cfg = config["morale"]
    base_drain = float(morale_cfg["base_drain_per_hour"][str(n)])
    min_drain = float(morale_cfg.get("min_drain_per_hour", 0.05))
    op_names = {op.name for op in operators}
    tok = base_ctx.tokens if (base_ctx is not None and base_ctx.tokens.full_base_active) else None

    # First calculate room-wide morale drain modifier from each operator
    room_mod_by_idx: list[float] = [0.0] * n
    self_mod_by_idx: list[float] = [0.0] * n
    ignore_others_by_idx: list[bool] = [False] * n

    for idx, op in enumerate(operators):
        room_skills = (
            op.trading_skills
            if room_type == "TRADING"
            else (op.factory_skills if room_type == "MANUFACTURE" else op.skills_for_room(room_type))
        )
        for sk in room_skills:
            if room_type == "MANUFACTURE" and not skill_applies_to_product(sk.targets, product):
                continue
            bid = sk.buff_id
            if bid in ROOM_DRAIN_MODS:
                room_mod_by_idx[idx] += ROOM_DRAIN_MODS[bid]
            if bid in SELF_DRAIN_MODS:
                self_mod_by_idx[idx] += SELF_DRAIN_MODS[bid]

            # Partner-gated morale skills
            if bid in ("trade_ord_limit&cost_P[000]", "trade_ord_limit&cost_P[001]") and "Texas" in op_names:
                self_mod_by_idx[idx] -= 0.10
            elif bid == "trade_ord_limit&cost_P[010]" and "Exusiai" in op_names:
                self_mod_by_idx[idx] -= 0.30
            elif bid == "trade_ord_limit&cost_P[020]" and "Vigil" in op_names:
                self_mod_by_idx[idx] -= 0.10
            elif bid == "trade_ord_spd&cost_P[000]" and "Lappland" in op_names:
                self_mod_by_idx[idx] += 0.30
            elif bid == "manu_cost_all[000]":
                ignore_others_by_idx[idx] = True

            # Full-base token-gated morale skills
            if tok is not None:
                if bid == "manu_formula_spd&cost_bd[000]" and product == "F_GOLD":
                    self_mod_by_idx[idx] -= 0.15 * min(3, tok.blacksteel_in_base)
                elif bid == "trade_cost&bd2[000]":
                    room_mod_by_idx[idx] -= _avg_token_fn(tok, lambda wp, _pi: 0.01 * (wp // 10))
                elif bid == "trade_cost&bd2[001]":
                    room_mod_by_idx[idx] -= _avg_token_fn(tok, lambda wp, _pi: 0.02 * (wp // 10))

    total_room_mod = sum(room_mod_by_idx)
    global_drain_mod = (tok.cc_innate_drain_mod + tok.cc_other_room_drain_mod) if tok is not None else 0.0
    drains: list[float] = []
    for idx in range(n):
        if ignore_others_by_idx[idx]:
            # Team Spirit ignores effects of *other* operators on this operator's drain
            applied_room_mod = room_mod_by_idx[idx]
        else:
            applied_room_mod = total_room_mod
        d = max(min_drain, base_drain + applied_room_mod + self_mod_by_idx[idx] + global_drain_mod)
        drains.append(round(d, 6))

    return (tuple(drains), max(drains))


def build_base_context(
    assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
) -> BaseContext:
    """Compute cross-facility context strictly within modeled Trading Posts and Factories."""
    tp_list = config["facilities"]["trading_posts"]
    fac_list = config["facilities"]["factories"]

    stationed_names: set[str] = set()
    tp_names: set[str] = set()
    num_elite_fac = 0
    num_sui_fac = 0
    num_houei_tp = 0

    for fac_def in tp_list:
        ops = assignments.get(fac_def["id"], ())
        has_elite = False
        has_sui = False
        for op in ops:
            stationed_names.add(op.name)
            tp_names.add(op.name)
            if op.group_id == "elite":
                has_elite = True
            if op.group_id == "sui":
                has_sui = True
            if op.name in HOUEI_HUNTING_SQUAD_NAMES:
                num_houei_tp += 1
        if has_elite:
            num_elite_fac += 1
        if has_sui:
            num_sui_fac += 1

    for fac_def in fac_list:
        ops = assignments.get(fac_def["id"], ())
        has_elite = False
        has_sui = False
        for op in ops:
            stationed_names.add(op.name)
            if op.group_id == "elite":
                has_elite = True
            if op.group_id == "sui":
                has_sui = True
        if has_elite:
            num_elite_fac += 1
        if has_sui:
            num_sui_fac += 1

    actual_gold_factories = sum(1 for f in fac_list if f["product"] == "F_GOLD")
    durin_stationed = sum(1 for n in stationed_names if n in DURIN_OPERATOR_NAMES)
    durin_gold_lines = 0
    for fac_def in tp_list:
        for op in assignments.get(fac_def["id"], ()):
            if any(sk.buff_id == "trade_ord_line_durin[010]" for sk in op.trading_skills):
                durin_gold_lines += min(4, durin_stationed)
    # Kirara (trade_ord_line_gold) counts only actual Gold Factories, not Pozëmka's Durin lines
    extra_gold_lines = 0
    for fac_def in tp_list:
        for op in assignments.get(fac_def["id"], ()):
            for sk in op.trading_skills:
                if sk.buff_id == "trade_ord_line_gold[000]":
                    extra_gold_lines += (actual_gold_factories // 4) * 2
                elif sk.buff_id == "trade_ord_line_gold[010]":
                    extra_gold_lines += (actual_gold_factories // 2) * 2

    recipe_types = len({f["product"] for f in fac_list})
    return BaseContext(
        num_trading_posts=len(tp_list),
        num_gold_factories=actual_gold_factories,
        num_recipe_types=recipe_types,
        stationed_names=frozenset(stationed_names),
        trading_post_names=frozenset(tp_names),
        num_elite_facilities=num_elite_fac,
        num_sui_facilities=num_sui_fac,
        num_houei_in_trading=num_houei_tp,
        total_gold_production_lines=actual_gold_factories + durin_gold_lines + extra_gold_lines,
    )


def _compute_cc_drains_internal(
    cc_ops: tuple[OwnedOperator, ...],
    passion: int,
    abyssal_non_dorm: int,
    config: dict[str, Any],
    abyssal_dorm: int = 0,
    abyssal_dorm_full_equiv: float = 0.0,
) -> tuple[tuple[float, ...], float]:
    """Compute exact per-operator Control Center morale drain rates (clamped at 0.0)."""
    n = len(cc_ops)
    if n == 0:
        return ((), 0.0)
    cc_names = {op.name for op in cc_ops}
    base_drain = 1.0 - 0.05 * n
    rainbow_cc = sum(1 for op in cc_ops if op.team_id == "rainbow")
    kjerag_cc = sum(1 for op in cc_ops if op.nation_id == "kjerag")
    lda_cc = sum(1 for op in cc_ops if op.team_id == "lee")
    lgd_cc = sum(1 for op in cc_ops if op.group_id == "lgd")
    ursus_cc = sum(1 for op in cc_ops if op.team_id == "student")
    alt_cc = sum(1 for op in cc_ops if is_alter_operator(op.char_id))
    has_sargon_cc = any(op.nation_id == "sargon" for op in cc_ops)
    has_ling_reset = any(
        sk.buff_id == "control_facCostReset[000]" for op in cc_ops for sk in op.skills_for_room("CONTROL")
    )
    has_mutsumi_reset = any(
        sk.buff_id == "control_mp_cost_reset[000]" for op in cc_ops for sk in op.skills_for_room("CONTROL")
    )
    has_sakiko = "Sakiko Togawa" in cc_names
    has_amiya = "Amiya" in cc_names
    has_aak = "Aak" in cc_names

    cc_all_mod = 0.0
    self_mods = [0.0] * n
    for idx, op in enumerate(cc_ops):
        for sk in op.skills_for_room("CONTROL"):
            info = parse_control_skill(sk)
            cc_all_mod += info.cc_all_drain_mod
            tag = info.special_tag
            if tag == "rainbow_cc_rec":
                cc_all_mod -= 0.05 * rainbow_cc
            elif tag == "gnosis_cc_rec":
                cc_all_mod -= 0.05 * kjerag_cc
            elif tag == "hung_lda_cc_rec":
                cc_all_mod -= 0.05 * lda_cc
                for j, other in enumerate(cc_ops):
                    if other.team_id == "lee":
                        self_mods[j] -= 0.20 * lda_cc
            elif tag == "chen_lgd_cc_rec":
                cc_all_mod -= 0.05 * lgd_cc
            elif tag == "rosa_ursus_cc_rec":
                cc_all_mod -= 0.05 * ursus_cc
            elif tag == "alt_cc_rec":
                cc_all_mod -= 0.05 * alt_cc
            elif tag in ("varkaris_minos_4", "varkaris_minos_5") and has_sargon_cc:
                self_mods[idx] += 0.02
            elif tag == "lee_aak_rec" and has_aak:
                cc_all_mod -= 0.25
            elif tag == "ela_cc_drain_others":
                cc_all_mod += 0.25
                self_mods[idx] -= 0.25
            elif tag == "civilight_amiya_rec" and has_amiya:
                rec = 0.10 if sk.buff_id == "control_mp_cost_double[001]" else 0.05
                self_mods[idx] -= rec
                for j, other in enumerate(cc_ops):
                    if other.name == "Amiya":
                        self_mods[j] -= rec
            elif tag == "gladiia_tide":
                self_mods[idx] += 0.5 * abyssal_non_dorm - 0.5 * abyssal_dorm - 0.5 * abyssal_dorm_full_equiv
            elif tag == "mutsumi_passion_tp":
                has_self_reset = has_sakiko and any(
                    s.buff_id == "control_mp_cost_reset[000]" for s in op.skills_for_room("CONTROL")
                )
                if not has_self_reset:
                    self_mods[idx] += 0.01 * (passion // 8)
            elif tag == "sakiko_passion_drain" and passion >= 40:
                self_mods[idx] += 0.05
            elif tag == "nyamu_sakiko_drain" and has_sakiko:
                for j, other in enumerate(cc_ops):
                    if other.name == "Sakiko Togawa":
                        self_mods[j] += 0.05
            elif tag == "uika_dorm_rec" and has_sakiko:
                for j, other in enumerate(cc_ops):
                    if other.name == "Sakiko Togawa":
                        self_mods[j] -= 0.10
            elif info.self_drain_mod != 0.0:
                if has_ling_reset and op.group_id == "sui" and info.self_drain_mod > 0:
                    continue
                self_mods[idx] += info.self_drain_mod

    drains: list[float] = []
    for idx, op in enumerate(cc_ops):
        if has_ling_reset and op.group_id == "sui":
            d = max(0.0, base_drain)
        else:
            d = max(0.0, base_drain + cc_all_mod + self_mods[idx])
        drains.append(round(d, 6))
    return (tuple(drains), max(drains))


def _compute_power_room_drone_pct(
    operators: tuple[OwnedOperator, ...],
    num_power_plants: int,
    total_dorm_levels: int,
    cc_names: frozenset[str] | set[str],
    logos_in_training: bool,
    power_operation_platforms: int,
    power_laterano_count: int,
    duration_hours: float = 24.0,
    rhine_in_base: int = 0,
    stationed_names: frozenset[str] | set[str] = frozenset(),
    max_drone_cap: int = 235,
    op_prior_room_hours: dict[str, float] | None = None,
) -> float:
    """Single source of truth for a Power Plant's hourly drone recovery speed bonus (%)."""
    drone_pct = 5.0 * len(operators) if operators else 0.0
    for op in operators:
        for sk in op.skills_for_room("POWER"):
            pinfo = parse_power_skill(sk)
            drone_pct += pinfo.drone_speed_pct
            tag = pinfo.special_tag
            if tag == "greyy_max_drone":
                drone_pct += min(25.0, float(max_drone_cap // 10))
            elif tag == "muelsyse_rhine":
                self_counted = 1 if op.name in stationed_names else 0
                other_rhine = max(0, rhine_in_base - self_counted)
                drone_pct += 3.0 * min(5, other_rhine)
            elif tag == "friston_kaltsit" and "Kal'tsit" in cc_names:
                drone_pct += 5.0
            elif tag == "phonor_logos" and logos_in_training:
                drone_pct += 5.0
            elif tag == "gallus_bot_bonus" and power_operation_platforms >= 2:
                drone_pct += 5.0
            elif tag == "confess_laterano" and power_laterano_count >= 2:
                drone_pct += 5.0
            elif tag == "philae_dorm_drone":
                drone_pct += 0.5 * total_dorm_levels
            elif tag == "spuria_drone_ramp_e0":
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                drone_pct += time_avg_linear_ramp(10.0, 1.0, 15.0, duration_hours, prior_hours=prior_h)
            elif tag == "spuria_drone_ramp":
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                drone_pct += time_avg_linear_ramp(15.0, 1.0, 20.0, duration_hours, prior_hours=prior_h)
    return drone_pct


def build_full_base_context(
    assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_start_morale: dict[str, float] | None = None,
    op_prior_room_hours: dict[str, float] | None = None,
) -> BaseContext:
    """Compute cross-facility BaseContext + full BaseTokens across every modeled room."""
    facs = config["facilities"]
    tp_list = facs["trading_posts"]
    fac_list = facs["factories"]
    power_list = facs.get("power_plants", [])
    dorm_list = facs.get("dormitories", [])
    cc_def = facs.get("control_center")
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    workshop_def = facs.get("workshop")
    training_def = facs.get("training")

    cc_ops = assignments.get(cc_def["id"], ()) if cc_def else ()
    office_ops = assignments.get(office_def["id"], ()) if office_def else ()
    reception_ops = assignments.get(reception_def["id"], ()) if reception_def else ()
    workshop_ops = assignments.get(workshop_def["id"], ()) if workshop_def else ()
    training_ops = assignments.get(training_def["id"], ()) if training_def else ()

    stationed_names: set[str] = set()
    tp_names: set[str] = set()
    non_dorm_ops: list[OwnedOperator] = []
    num_elite_fac = 0
    num_sui_fac = 0
    num_houei_tp = 0

    for tp_def in tp_list:
        ops = assignments.get(tp_def["id"], ())
        has_elite = False
        has_sui = False
        for op in ops:
            stationed_names.add(op.name)
            tp_names.add(op.name)
            non_dorm_ops.append(op)
            if op.group_id == "elite":
                has_elite = True
            if op.group_id == "sui":
                has_sui = True
            if op.name in HOUEI_HUNTING_SQUAD_NAMES:
                num_houei_tp += 1
        if has_elite:
            num_elite_fac += 1
        if has_sui:
            num_sui_fac += 1

    for f_def in fac_list:
        ops = assignments.get(f_def["id"], ())
        has_elite = False
        has_sui = False
        for op in ops:
            stationed_names.add(op.name)
            non_dorm_ops.append(op)
            if op.group_id == "elite":
                has_elite = True
            if op.group_id == "sui":
                has_sui = True
        if has_elite:
            num_elite_fac += 1
        if has_sui:
            num_sui_fac += 1

    for ops in (cc_ops, office_ops, reception_ops, workshop_ops, training_ops):
        for op in ops:
            stationed_names.add(op.name)
            non_dorm_ops.append(op)

    power_ops_by_room: list[tuple[OwnedOperator, ...]] = []
    power_operation_platforms = 0
    lancet_in_power = False
    greyy_alt_power_idx = -1
    justice_knight_in_power = False
    for p_idx, p_def in enumerate(power_list):
        ops = assignments.get(p_def["id"], ())
        power_ops_by_room.append(ops)
        for op in ops:
            stationed_names.add(op.name)
            non_dorm_ops.append(op)
            if op.name in OPERATION_PLATFORM_NAMES:
                power_operation_platforms += 1
            if op.name == "Lancet-2":
                lancet_in_power = True
            if op.name == "'Justice Knight'":
                justice_knight_in_power = True
            if any(sk.buff_id == "power_count[000]" for sk in op.skills_for_room("POWER")):
                greyy_alt_power_idx = p_idx

    # Dormitories
    total_dorm_levels = sum(int(d["level"]) for d in dorm_list)
    max_morale_cfg = float(config.get("morale", {}).get("max_morale", 24.0))
    dorm_rec_cfg = float(config.get("morale", {}).get("dorm_recovery_per_hour", 2.0))
    dorm_operators_count = 0
    perception_info = 0
    soundless_resonance = 0
    worldly_plight = 0
    monster_meal = 0
    fiammetta_in_dorm = False
    abyssal_dorm = 0
    abyssal_dorm_full_equiv = 0.0
    all_assigned_ops: list[OwnedOperator] = list(non_dorm_ops)

    for d_def in dorm_list:
        d_lv = int(d_def["level"])
        d_ops = assignments.get(d_def["id"], ())
        dorm_operators_count += len(d_ops)
        all_assigned_ops.extend(d_ops)
        for op in d_ops:
            if op.name == "Fiammetta":
                fiammetta_in_dorm = True
            if op.group_id == "abyssal" and not is_alter_operator(op.char_id):
                abyssal_dorm += 1
                m0_ah = op_start_morale.get(op.char_id, max_morale_cfg) if op_start_morale is not None else max_morale_cfg
                if m0_ah >= max_morale_cfg - 1e-6:
                    abyssal_dorm_full_equiv += 1.0
                elif duration_hours > 0.0 and dorm_rec_cfg > 1e-9:
                    t_full = (max_morale_cfg - m0_ah) / dorm_rec_cfg
                    abyssal_dorm_full_equiv += max(0.0, (duration_hours - t_full) / duration_hours)
            for sk in op.skills_for_room("DORMITORY"):
                if sk.buff_id == "dorm_rec_bd_n1[000]":
                    perception_info += d_lv
                elif sk.buff_id == "dorm_rec_bd_n1[100]":
                    perception_info += d_lv
                elif sk.buff_id == "dorm_bd_num[000]":
                    soundless_resonance += len(d_ops)
                elif sk.buff_id == "dorm_rec_bd_dungeon[000]":
                    monster_meal += d_lv

    # Base-wide faction counts (non-dorm / full base excluding assistants & activity rooms)
    # Alters do not count as Blacksteel Worldwide, Rhine Lab, or Abyssal Hunter for base-wide faction count skills.
    blacksteel_in_base = sum(1 for op in all_assigned_ops if op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
    rhine_in_base = sum(1 for op in all_assigned_ops if op.group_id == "rhine" and not is_alter_operator(op.char_id))
    durin_in_base = sum(1 for op in all_assigned_ops if op.name in DURIN_OPERATOR_NAMES)
    minos_in_base = sum(1 for op in all_assigned_ops if op.nation_id == "minos")
    wandering_medics_in_base = sum(1 for op in all_assigned_ops if op.sub_profession == "wandermedic")
    sui_non_dorm = sum(1 for op in non_dorm_ops if op.group_id == "sui")
    abyssal_in_base = sum(1 for op in all_assigned_ops if op.group_id == "abyssal" and not is_alter_operator(op.char_id))
    abyssal_non_dorm = sum(1 for op in non_dorm_ops if op.group_id == "abyssal" and not is_alter_operator(op.char_id))
    abyssal_in_facs = sum(
        1
        for f_def in fac_list
        for op in assignments.get(f_def["id"], ())
        if op.group_id == "abyssal" and not is_alter_operator(op.char_id)
    )

    # Facility levels (excluding Activity Rooms)
    training_level = int(training_def["level"]) if training_def else 0
    total_building_levels = (
        sum(int(f["level"]) for f in tp_list)
        + sum(int(f["level"]) for f in fac_list)
        + sum(int(f["level"]) for f in power_list)
        + total_dorm_levels
        + (int(cc_def["level"]) if cc_def else 0)
        + (int(office_def["level"]) if office_def else 0)
        + (int(reception_def["level"]) if reception_def else 0)
        + (int(workshop_def["level"]) if workshop_def else 0)
        + training_level
    )

    # Office & Reception tokens
    reception_level = int(reception_def["level"]) if reception_def else 0
    office_extra_slots = int(office_def.get("extra_recruit_slots", 0)) if office_def else 0
    ursus_in_reception = sum(1 for op in reception_ops if op.team_id == "student")
    office_clue_speed_pct = 0.0
    for op in office_ops:
        for sk in op.skills_for_room("HIRE"):
            if sk.buff_id == "hire_spd_bd_n1[000]":
                perception_info += 10 * office_extra_slots
            elif sk.buff_id == "hire_spd_bd_n1_n1[200]":
                worldly_plight += 10 * office_extra_slots
            elif sk.buff_id == "hire_spd_bd_n1_n1[300]":
                soundless_resonance += 15 * office_extra_slots
            elif sk.buff_id in (
                "hire_spd&clue[100]",
                "hire_spd&clue[101]",
                "hire_spd&clue[110]",
                "hire_spd&clue[120]",
                "hire_spd&clue[121]",
            ):
                office_clue_speed_pct += 5.0 * office_extra_slots

    # Count elite- and sui-occupied facilities across ALL non-activity rooms (TP/Fac already counted above)
    all_elite_facs = num_elite_fac
    all_sui_facs = num_sui_fac
    for ops in (cc_ops, office_ops, reception_ops, workshop_ops, training_ops):
        if any(op.group_id == "elite" for op in ops):
            all_elite_facs += 1
        if any(op.group_id == "sui" for op in ops):
            all_sui_facs += 1
    for p_ops in power_ops_by_room:
        if any(op.group_id == "elite" for op in p_ops):
            all_elite_facs += 1
        if any(op.group_id == "sui" for op in p_ops):
            all_sui_facs += 1
    for d_def in dorm_list:
        d_ops_chk = assignments.get(d_def["id"], ())
        if any(op.group_id == "elite" for op in d_ops_chk):
            all_elite_facs += 1
        if any(op.group_id == "sui" for op in d_ops_chk):
            all_sui_facs += 1

    # Production room self-fed tokens (Rosmontis, Ebenholz, Mr. Nothing)
    ebenholz_converts_pi = False
    for f_def in fac_list:
        for op in assignments.get(f_def["id"], ()):
            if any(sk.buff_id == "manu_prod_spd_bd_n1[000]" for sk in op.factory_skills):
                perception_info += dorm_operators_count
    for tp_def in tp_list:
        for op in assignments.get(tp_def["id"], ()):
            if any(sk.buff_id == "trade_ord_spd_bd_n1[000]" for sk in op.trading_skills):
                perception_info += dorm_operators_count
                ebenholz_converts_pi = True
            if any(sk.buff_id == "trade_ord_spd_bd_n2[000]" for sk in op.trading_skills):
                worldly_plight += dorm_operators_count

    # Control Center tokens & buffs
    cc_names = {op.name for op in cc_ops}
    soubo_in_cc = sum(1 for op in cc_ops if op.name in SOUBO_ADVENTURERS_NAMES)
    lgd_in_cc = sum(1 for op in cc_ops if op.group_id == "lgd")
    rainbow_in_cc = sum(1 for op in cc_ops if op.team_id == "rainbow")
    ursus_in_cc = sum(1 for op in cc_ops if op.team_id == "student")

    passion = 0
    intelligence_reserve = 0
    felvine = 0
    ursus_beverage = 0
    for op in cc_ops:
        for sk in op.skills_for_room("CONTROL"):
            bid = sk.buff_id
            if bid == "control_dorm_bd[000]":
                passion += dorm_operators_count
            elif bid == "control_hire_spd&bd[000]":
                passion += 10
            elif bid == "control_meeting_spd&bd[000]":
                passion += 10
            elif bid == "control_mp_bd&trade[000]":
                passion += 20
            elif bid == "control_mp_bd[000]":
                intelligence_reserve += rainbow_in_cc
            elif bid == "control_mp_bd2[000]":
                felvine += 2 * soubo_in_cc
            elif bid == "control_mp_cost&bd2[010]":
                felvine += 8
            elif bid == "control_mp_bd[010]":
                ursus_beverage += ursus_in_cc
            elif bid == "control_mp_cost&bd_up[000]":
                worldly_plight += 5 * min(5, sui_non_dorm)

    # Ling / Dusk morale-threshold tokens (exact fraction & piecewise segments across 12-morale crossings)
    cc_drains, _ = _compute_cc_drains_internal(
        cc_ops,
        passion,
        abyssal_non_dorm,
        config,
        abyssal_dorm=abyssal_dorm,
        abyssal_dorm_full_equiv=abyssal_dorm_full_equiv,
    )
    base_wp = worldly_plight
    base_pi = perception_info
    ld_entries: list[tuple[str, float, float]] = []
    ld_crossings: set[float] = set()
    for idx, op in enumerate(cc_ops):
        d = cc_drains[idx]
        m0 = op_start_morale.get(op.char_id, 24.0) if op_start_morale else 24.0
        if duration_hours > 0 and d > 1e-9:
            t_half = max(0.0, (m0 - 12.0) / d)
            frac_high = min(1.0, t_half / duration_hours)
        else:
            frac_high = 1.0 if m0 > 12.0 else 0.0
        for sk in op.skills_for_room("CONTROL"):
            bid = sk.buff_id
            if bid in ("control_costToBD[000]", "control_mp_cost&bd1[000]", "control_mp_cost&bd2[000]"):
                ld_entries.append((bid, m0, d))
                if duration_hours > 0 and d > 1e-9:
                    t_cross = (m0 - 12.0) / d
                    if 1e-9 < t_cross < duration_hours - 1e-9:
                        ld_crossings.add(t_cross)
            if bid == "control_costToBD[000]":
                # Ling: >12 -> WP +15; <12 -> PI +10
                worldly_plight += int(round(15 * frac_high))
                perception_info += int(round(10 * (1.0 - frac_high)))
            elif bid == "control_mp_cost&bd1[000]":
                # Dusk: <12 -> WP +15
                worldly_plight += int(round(15 * (1.0 - frac_high)))
            elif bid == "control_mp_cost&bd2[000]":
                # Dusk: >12 -> PI +10
                perception_info += int(round(10 * frac_high))

    token_segments: tuple[tuple[float, int, int], ...] = ()
    if ld_crossings and duration_hours > 0:
        bps = sorted({0.0, duration_hours, *ld_crossings})
        segs: list[tuple[float, int, int]] = []
        for a, b in zip(bps, bps[1:]):
            if b - a <= 1e-9:
                continue
            t_mid = 0.5 * (a + b)
            wp_seg = base_wp
            pi_seg = base_pi
            for bid, m0, d in ld_entries:
                is_high = (m0 - d * t_mid) > 12.0
                if bid == "control_costToBD[000]":
                    if is_high:
                        wp_seg += 15
                    else:
                        pi_seg += 10
                elif bid == "control_mp_cost&bd1[000]":
                    if not is_high:
                        wp_seg += 15
                elif bid == "control_mp_cost&bd2[000]":
                    if is_high:
                        pi_seg += 10
            segs.append(((b - a) / duration_hours, wp_seg, pi_seg))
        token_segments = tuple(segs)

    # Effective Power Plant count (Eunectes + Lancet-2, Greyy the Lightningbearer)
    effective_power_plants = len(power_list)
    if any(sk.buff_id == "control_pow_bot[000]" for op in cc_ops for sk in op.skills_for_room("CONTROL")) and lancet_in_power:
        effective_power_plants += 2
    if greyy_alt_power_idx >= 0:
        other_bots = sum(
            1
            for p_idx, p_ops in enumerate(power_ops_by_room)
            if p_idx != greyy_alt_power_idx
            for op in p_ops
            if op.name in OPERATION_PLATFORM_NAMES
        )
        if other_bots == 0:
            effective_power_plants += 1

    # Power Plant drone recovery speed (single source of truth shared with evaluate_power_plant)
    logos_in_training = any(t.name == "Logos" for t in training_ops)
    power_laterano_count = sum(1 for p_ops in power_ops_by_room for op in p_ops if op.nation_id == "laterano")
    max_drone_cap = int(config.get("economics", {}).get("max_drone_cap", 235))
    drone_speed_bonus_pct = sum(
        _compute_power_room_drone_pct(
            p_ops,
            num_power_plants=len(power_list),
            total_dorm_levels=total_dorm_levels,
            cc_names=cc_names,
            logos_in_training=logos_in_training,
            power_operation_platforms=power_operation_platforms,
            power_laterano_count=power_laterano_count,
            duration_hours=duration_hours,
            rhine_in_base=rhine_in_base,
            stationed_names=stationed_names,
            max_drone_cap=max_drone_cap,
            op_prior_room_hours=op_prior_room_hours,
        )
        for p_ops in power_ops_by_room
    )

    # Global & faction CC buffs
    cc_smiley_count = sum(
        1
        for op in cc_ops
        for sk in op.skills_for_room("CONTROL")
        if is_cc_smiley_skill(sk.buff_id)
    )
    cc_global_tp_eff = 0.0
    cc_global_fac_eff = 0.0
    cc_global_gold_eff = 0.0
    cc_blacksteel_fac_eff = 0.0
    cc_pinus_exp_eff = 0.0
    cc_pinus_gold_eff = 0.0
    cc_knight_fac_eff = 0.0
    cc_glasgow_tp_eff = 0.0
    cc_siracusa_tp_eff = 0.0
    cc_kjerag_tp_eff = 0.0
    cc_kjerag_tp_limit = 0
    cc_kjerag_3op_tp_eff = 0.0
    cc_hoederer_tp_limit = 0
    cc_innate_drain_mod = -0.05 * len(cc_ops)
    cc_other_room_drain_mod = 0.0
    cc_support_room_drain_mod = 0.0
    non_chongyue_other_drain = 0.0
    non_chongyue_support_drain = 0.0
    has_chongyue_solitary = False
    cc_dorm_all_rec = 0.0
    cc_dorm_elite_rec = 0.0
    cc_hire_speed_pct = 0.0
    cc_saileach_hire_active = False
    cc_clue_speed_strongest = 0.0
    cc_clue_speed_extra = 0.0
    nyamu_clue_pct = 0.0
    cc_ines_clue_speed_pct = 0.0
    gladiia_cc_active = False
    gladiia_cc_rate = 0.0

    for op in cc_ops:
        for sk in op.skills_for_room("CONTROL"):
            info = parse_control_skill(sk)
            cc_global_tp_eff = max(cc_global_tp_eff, info.global_tp_eff)
            cc_global_fac_eff = max(cc_global_fac_eff, info.global_fac_eff)
            cc_dorm_all_rec = max(cc_dorm_all_rec, info.dorm_all_rec)
            tag = info.special_tag
            if tag == "soubo_global_tp_7" and soubo_in_cc >= 2:
                cc_global_tp_eff = max(cc_global_tp_eff, 7.0)
            elif tag == "soubo_global_fac_2" and soubo_in_cc >= 2:
                cc_global_fac_eff = max(cc_global_fac_eff, 2.0)
            elif tag == "lgd_global_fac_3" and lgd_in_cc >= 2:
                cc_global_fac_eff = max(cc_global_fac_eff, 3.0)
            elif tag == "pudding_overclock" and power_operation_platforms >= 2:
                cc_global_fac_eff = max(cc_global_fac_eff, 2.0)
            elif tag == "wang_expedience":
                influence = len(tp_list) + effective_power_plants
                territory = len(fac_list)
                if influence >= territory:
                    cc_global_tp_eff = max(cc_global_tp_eff, 7.0)
                else:
                    cc_global_fac_eff = max(cc_global_fac_eff, 2.0)
            elif tag == "gnosis_karlan":
                cc_kjerag_tp_eff = -15.0
                cc_kjerag_tp_limit = 6
            elif tag == "reignfrost_karlan":
                cc_kjerag_3op_tp_eff = 10.0
            elif tag == "delphine_glasgow":
                cc_glasgow_tp_eff = 10.0
            elif tag == "umiri_siracusa":
                cc_siracusa_tp_eff = 5.0
            elif tag == "wisadel_conspirator":
                cc_hoederer_tp_limit = max(
                    cc_hoederer_tp_limit,
                    2 if sk.buff_id == "control_meeting&ord[001]" else 1,
                )
                cc_ines_clue_speed_pct = max(cc_ines_clue_speed_pct, 5.0)
            elif tag == "wisadel_babel":
                val = -0.20 if "Civilight Eterna" in cc_names else -0.10
                non_chongyue_other_drain = min(non_chongyue_other_drain, val)
                non_chongyue_support_drain = min(non_chongyue_support_drain, val)
                cc_other_room_drain_mod = min(cc_other_room_drain_mod, val)
                cc_support_room_drain_mod = min(cc_support_room_drain_mod, val)
            elif tag == "mlynar_business":
                o_val = -0.05 * cc_smiley_count
                s_val = -(0.10 + 0.05 * cc_smiley_count)
                non_chongyue_other_drain = min(non_chongyue_other_drain, o_val)
                non_chongyue_support_drain = min(non_chongyue_support_drain, s_val)
                cc_other_room_drain_mod = min(cc_other_room_drain_mod, o_val)
                cc_support_room_drain_mod = min(cc_support_room_drain_mod, s_val)
            elif tag == "chongyue_solitary":
                has_chongyue_solitary = True
            elif tag == "flametail_pinus":
                cc_pinus_exp_eff = 10.0
                cc_pinus_gold_eff = -10.0
            elif tag == "viviana_knight":
                cc_knight_fac_eff = 7.0
            elif tag == "jessica_alt_blacksteel":
                cc_blacksteel_fac_eff = 5.0
            elif tag == "gladiia_group_hunt":
                gladiia_cc_rate = max(gladiia_cc_rate, 10.0 if sk.buff_id == "control_mp_aegir2[010]" else 5.0)
                gladiia_cc_active = True
            elif tag == "mutsumi_passion_tp":
                cc_global_tp_eff = max(cc_global_tp_eff, float(passion // 8))
            elif tag == "sakiko_passion_gold":
                step = 1.0 if sk.buff_id == "control_prod_bd_spd[010]" else 0.5
                cc_global_gold_eff += step + step * (passion // 20)
            elif tag == "raidian_dorm_elite_rec":
                cc_dorm_elite_rec = max(cc_dorm_elite_rec, 0.1)
            elif tag in ("umiri_passion", "violet_orchid_hire_spd"):
                cc_hire_speed_pct = max(cc_hire_speed_pct, 10.0)
            elif tag == "saileach_hire_spd":
                cc_saileach_hire_active = True
            elif tag == "lee_clue_speed_25":
                cc_clue_speed_strongest = max(cc_clue_speed_strongest, 25.0)
            elif tag == "civilight_clue_speed_15":
                cc_clue_speed_strongest = max(cc_clue_speed_strongest, 15.0)
            elif tag == "varkaris_minos_4":
                cc_clue_speed_strongest = max(cc_clue_speed_strongest, float(min(20, 4 * minos_in_base)))
            elif tag == "varkaris_minos_5":
                cc_clue_speed_strongest = max(cc_clue_speed_strongest, float(min(25, 5 * minos_in_base)))
            elif tag == "zima_alt_ursus_clue":
                cc_clue_speed_extra += 10.0 * ursus_in_reception
            elif tag == "nyamu_passion":
                nyamu_clue_pct += 5.0
            elif tag == "nyamu_sakiko_drain" and "Sakiko Togawa" in cc_names:
                nyamu_clue_pct += 5.0
    cc_clue_speed_strongest = max(cc_clue_speed_strongest, nyamu_clue_pct)
    if has_chongyue_solitary:
        if token_segments:
            cc_other_room_drain_mod = sum(
                w * min(non_chongyue_other_drain, -(0.05 + 0.05 * (wp // 20)))
                for w, wp, _ in token_segments
            )
            cc_support_room_drain_mod = sum(
                w * min(non_chongyue_support_drain, -(0.05 + 0.05 * (wp // 20)))
                for w, wp, _ in token_segments
            )
        else:
            val = -(0.05 + 0.05 * (worldly_plight // 20))
            cc_other_room_drain_mod = min(cc_other_room_drain_mod, val)
            cc_support_room_drain_mod = min(cc_support_room_drain_mod, val)

    # Order Flow Visualization (Pure Gold lines)
    # Kirara (trade_ord_line_gold) counts only actual Gold Factories, not Pozëmka's Durin lines
    actual_gold_factories = sum(1 for f in fac_list if f["product"] == "F_GOLD")
    durin_gold_lines = 0
    for tp_def in tp_list:
        for op in assignments.get(tp_def["id"], ()):
            if any(sk.buff_id == "trade_ord_line_durin[010]" for sk in op.trading_skills):
                durin_gold_lines += min(4, durin_in_base)
    extra_gold_lines = 0
    for tp_def in tp_list:
        for op in assignments.get(tp_def["id"], ()):
            for sk in op.trading_skills:
                if sk.buff_id == "trade_ord_line_gold[000]":
                    extra_gold_lines += (actual_gold_factories // 4) * 2
                elif sk.buff_id == "trade_ord_line_gold[010]":
                    extra_gold_lines += (actual_gold_factories // 2) * 2

    tokens = BaseTokens(
        cc_global_tp_eff=cc_global_tp_eff,
        cc_global_fac_eff=cc_global_fac_eff,
        cc_global_gold_eff=cc_global_gold_eff,
        cc_blacksteel_fac_eff=cc_blacksteel_fac_eff,
        cc_pinus_exp_eff=cc_pinus_exp_eff,
        cc_pinus_gold_eff=cc_pinus_gold_eff,
        cc_knight_fac_eff=cc_knight_fac_eff,
        cc_glasgow_tp_eff=cc_glasgow_tp_eff,
        cc_siracusa_tp_eff=cc_siracusa_tp_eff,
        cc_kjerag_tp_eff=cc_kjerag_tp_eff,
        cc_kjerag_tp_limit=cc_kjerag_tp_limit,
        cc_kjerag_3op_tp_eff=cc_kjerag_3op_tp_eff,
        cc_hoederer_tp_limit=cc_hoederer_tp_limit,
        cc_innate_drain_mod=cc_innate_drain_mod,
        cc_other_room_drain_mod=cc_other_room_drain_mod,
        cc_support_room_drain_mod=cc_support_room_drain_mod,
        cc_dorm_all_rec=cc_dorm_all_rec,
        cc_dorm_elite_rec=cc_dorm_elite_rec,
        cc_hire_speed_pct=cc_hire_speed_pct,
        cc_saileach_hire_active=cc_saileach_hire_active,
        cc_clue_speed_pct=cc_clue_speed_strongest + cc_clue_speed_extra,
        cc_ines_clue_speed_pct=cc_ines_clue_speed_pct,
        office_clue_speed_pct=office_clue_speed_pct,
        wild_mane_fac_eff=5.0 if justice_knight_in_power else 0.0,
        effective_power_plants=effective_power_plants,
        num_power_plants=len(power_list),
        power_operation_platforms=power_operation_platforms,
        perception_info=perception_info,
        soundless_resonance=soundless_resonance,
        worldly_plight=worldly_plight,
        intelligence_reserve=intelligence_reserve,
        felvine=felvine,
        ursus_beverage=ursus_beverage,
        monster_meal=monster_meal,
        passion=passion,
        blacksteel_in_base=blacksteel_in_base,
        rhine_in_base=rhine_in_base,
        durin_in_base=durin_in_base,
        minos_in_base=minos_in_base,
        wandering_medics_in_base=wandering_medics_in_base,
        sui_non_dorm=sui_non_dorm,
        abyssal_in_base=abyssal_in_base,
        abyssal_non_dorm=abyssal_non_dorm,
        abyssal_dorm=abyssal_dorm,
        abyssal_dorm_full_equiv=abyssal_dorm_full_equiv,
        abyssal_in_facs=abyssal_in_facs,
        token_segments=token_segments,
        total_dorm_levels=total_dorm_levels,
        dorm_operators_count=dorm_operators_count,
        reception_level=reception_level,
        office_extra_slots=office_extra_slots,
        training_level=training_level,
        total_building_levels=total_building_levels,
        drone_speed_bonus_pct=drone_speed_bonus_pct,
        full_base_active=True,
        gladiia_cc_active=(gladiia_cc_rate > 0.0),
        has_chongyue_solitary=has_chongyue_solitary,
        gladiia_cc_rate=gladiia_cc_rate,
        fiammetta_in_dorm=fiammetta_in_dorm,
        ebenholz_converts_pi=ebenholz_converts_pi,
        logos_in_training=logos_in_training,
        power_laterano_count=power_laterano_count,
        cc_names=frozenset(cc_names),
    )

    recipe_types = len({f["product"] for f in fac_list})
    return BaseContext(
        num_trading_posts=len(tp_list),
        num_gold_factories=actual_gold_factories,
        num_recipe_types=recipe_types,
        stationed_names=frozenset(stationed_names),
        trading_post_names=frozenset(tp_names),
        num_elite_facilities=all_elite_facs,
        num_sui_facilities=all_sui_facs,
        num_houei_in_trading=num_houei_tp,
        total_gold_production_lines=actual_gold_factories + durin_gold_lines + extra_gold_lines,
        tokens=tokens,
    )


def evaluate_trading_post(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_prior_room_hours: dict[str, float] | None = None,
    cap_window_hours: float | None = None,
) -> RoomEvaluation:
    """Evaluate expected LMD/hr, Gold/hr, and morale drain for one Trading Post."""
    level = int(facility["level"])
    base_order_limit = int(facility["order_limit"])
    drains, max_drain = compute_room_drains("TRADING", operators, "LMD", config, base_ctx=base_ctx)
    tok = base_ctx.tokens if base_ctx.tokens.full_base_active else None

    n = len(operators)
    op_names = {op.name for op in operators}
    glasgow_count = sum(1 for op in operators if op.group_id == "glasgow")
    laterano_count = sum(1 for op in operators if op.nation_id == "laterano")

    # Per-operator static order efficiency and order-limit contributions
    static_eff = [0.0] * n
    snowsant_excluded_eff = [0.0] * n
    limit_mod = [0] * n
    shared_eff_bonus = [0.0] * n

    has_whispers = False
    has_proviso_law = False
    has_closure = False
    has_pepe = False
    proviso_extra_gold = 0
    investment_bonus_lmd = 0
    has_jaye_naive = False
    has_jaye_e0_diff = False
    has_jaye_e1_count = False
    tailoring_slight_count = 0
    tailoring_high_count = 0

    variable_skills: list[tuple[int, ActiveSkill]] = []

    for idx, op in enumerate(operators):
        for sk in op.trading_skills:
            bid = sk.buff_id
            eff = sk.base_efficiency

            if bid in TRADING_ORDER_LIMIT_MODS:
                limit_mod[idx] += TRADING_ORDER_LIMIT_MODS[bid]
            if bid in ("trade_ord_limit&trade&lv[000]", "trade_ord_limit&trade&lv[001]"):
                limit_mod[idx] += level
            elif bid == "trade_ord_limit&cost_P[000]" and "Texas" in op_names:
                limit_mod[idx] += 2
            elif bid == "trade_ord_limit&cost_P[001]" and "Texas" in op_names:
                limit_mod[idx] += 4
            elif bid == "trade_ord_limit&cost_P[020]" and "Vigil" in op_names:
                limit_mod[idx] += 2

            # Conditional static efficiency additions
            if bid == "trade_ord_spd&cost_P[000]" and "Lappland" in op_names:
                eff += 65.0
            elif bid == "trade_ord_spd&multiPar[100]" and (
                "Exusiai" in op_names or "Exusiai the New Covenant" in op_names
            ):
                eff += 25.0
            elif bid == "trade_ord_spd&par[001]" and glasgow_count > 0:
                eff += 10.0
            elif bid == "trade_ord_spd_par[000]":
                eff += 20.0 * glasgow_count
                if "Siege" in op_names:
                    eff += 35.0
            elif bid == "trade_ord_spd_par[001]":
                eff += 15.0 * laterano_count
            elif bid == "trade_ord_spd&limit_tag[000]":
                eff += 20.0 * base_ctx.num_houei_in_trading
            elif bid == "trade_ord_spd&formula[000]":
                eff += 2.0 * base_ctx.num_recipe_types
            elif bid == "trade_ord_spd&gold[000]":
                eff += 15.0 * (base_ctx.total_gold_production_lines // 4)
            elif bid == "trade_ord_spd&gold[010]":
                eff += 15.0 * (base_ctx.total_gold_production_lines // 2)
            elif bid == "trade_ord_spd&gold[100]":
                eff += 5.0 * base_ctx.total_gold_production_lines
            elif bid == "trade_ord_par&per[000]" and "Ines" in base_ctx.stationed_names:
                eff += 5.0
            elif bid == "trade_ord_par&per[001]":
                if "Ines" in base_ctx.stationed_names:
                    eff += 5.0
                if "W" in base_ctx.stationed_names:
                    eff += 5.0
            elif bid == "trade_ord_spd_ext[000]" and "Ulpianus" in base_ctx.stationed_names:
                eff += 5.0
            elif bid == "trade_ord_spd_ext[001]" and "Ulpianus" in base_ctx.stationed_names:
                eff += 10.0
            elif bid == "trade_ord_spd_ext[020]" and "Vigil" in base_ctx.stationed_names:
                eff += 5.0
            elif bid == "trade_ord_spd_ext[021]" and "Vigil" in base_ctx.stationed_names:
                eff += 10.0
            elif bid == "trade_ord_spd&tag[010]":
                eff += 2.0 * min(10, base_ctx.num_elite_facilities)
            elif bid == "trade_ord_spd&tag[020]":
                eff += 4.0 * min(5, base_ctx.num_sui_facilities)
            elif bid == "trade_ord_spd&share[000]":
                shared_eff_bonus[idx] += 15.0
            elif bid == "trade_ord_spd&share[001]":
                shared_eff_bonus[idx] += 10.0
            elif bid == "trade_ord_spd&share[002]":
                shared_eff_bonus[idx] += 20.0

            # Special order / scaling mechanics
            if bid == "trade_ord_vodfox[000]":
                has_whispers = True
            elif bid == "trade_ord_law[000]":
                has_proviso_law = True
            elif bid == "trade_ord_closure[000]":
                has_closure = True
            elif bid == "trade_ord_pepe[000]":
                has_pepe = True
            elif bid == "trade_ord_against[000]":
                proviso_extra_gold = max(proviso_extra_gold, 1)
            elif bid == "trade_ord_against[010]":
                proviso_extra_gold = max(proviso_extra_gold, 2)
            elif bid == "trade_ord_long[000]":
                investment_bonus_lmd += 250
            elif bid == "trade_ord_long[010]":
                investment_bonus_lmd += 500
            elif bid == "trade_ord_spd&wt[000]":
                has_jaye_naive = True
            elif bid == "trade_ord_limit_diff[000]":
                has_jaye_e0_diff = True
            elif bid == "trade_ord_limit_count[000]":
                has_jaye_e1_count = True
            elif bid in TRADING_TAILORING_SLIGHT:
                tailoring_slight_count += 1
            elif bid in TRADING_TAILORING_HIGH:
                tailoring_high_count += 1
            elif bid in (
                "trade_ord_spd_variable[000]",
                "trade_ord_spd_variable2[000]",
                "trade_ord_spd_variable2[001]",
                "trade_ord_spd_variable3[000]",
            ):
                variable_skills.append((idx, sk))

            static_eff[idx] += eff

        # Full-base cross-facility Trading Post modifiers
        if tok is not None:
            if op.nation_id == "kjerag":
                static_eff[idx] += tok.cc_kjerag_tp_eff
                limit_mod[idx] += tok.cc_kjerag_tp_limit
            if op.group_id == "glasgow":
                static_eff[idx] += tok.cc_glasgow_tp_eff
            if op.nation_id == "siracusa":
                static_eff[idx] += tok.cc_siracusa_tp_eff
            if op.name == "Hoederer":
                limit_mod[idx] += tok.cc_hoederer_tp_limit
            for sk in op.trading_skills:
                bid = sk.buff_id
                if bid == "trade_ord_spd&dorm&lv[000]":
                    static_eff[idx] += 1.0 * tok.total_dorm_levels
                elif bid == "trade_ord_spd&dorm&lv[010]":
                    static_eff[idx] += 2.0 * tok.total_dorm_levels
                elif bid in ("trade_ord_spd&meet[000]", "trade_ord_spd&meet[010]"):
                    # Base +25% (Vigil) / +15% (Mitm) is already in sk.base_efficiency
                    static_eff[idx] += min(15.0, 5.0 * tok.reception_level)
                elif bid == "trade_ord_spd_bd[000]":
                    sr = tok.soundless_resonance
                    static_eff[idx] += _avg_token_fn(tok, lambda _wp, pi, _sr=sr: float((pi + _sr) // 4))
                elif bid == "trade_ord_spd_bd[010]":
                    sr = tok.soundless_resonance
                    static_eff[idx] += _avg_token_fn(tok, lambda _wp, pi, _sr=sr: float((pi + _sr) // 2))
                elif bid == "trade_ord_spd_bd_n2[000]":
                    wp_eff = _avg_token_fn(tok, lambda wp, _pi: float(wp))
                    static_eff[idx] += wp_eff
                    snowsant_excluded_eff[idx] += wp_eff
                elif bid == "trade_ord_spd&limit&bd[000]":
                    static_eff[idx] += 3.0 * tok.felvine
                elif bid == "trade_ord_spd_bd[100]":
                    static_eff[idx] += 1.0 * tok.monster_meal

    # Apply shared buffs ("other Operators working in the Trading Post have +X%")
    if n > 1:
        total_shared = sum(shared_eff_bonus)
        for idx in range(n):
            static_eff[idx] += total_shared - shared_eff_bonus[idx]

    # Resolve variable scaling skills (Investment Solicitations, Heavenly Reward, Champion's Bearing)
    pos_limit_mod = [max(0, m) for m in limit_mod]
    total_static = sum(static_eff)
    total_limit_bonus = sum(limit_mod)

    var_eff = [0.0] * n
    for idx, sk in variable_skills:
        bid = sk.buff_id
        other_eff_for_snowsant = sum(static_eff[j] - snowsant_excluded_eff[j] for j in range(n) if j != idx)
        other_limit_pos = sum(pos_limit_mod[j] for j in range(n) if j != idx)
        if bid == "trade_ord_spd_variable[000]":
            var_eff[idx] += 4.0 * other_limit_pos
        elif bid == "trade_ord_spd_variable2[000]":
            var_eff[idx] += min(25.0, float(int(other_eff_for_snowsant // 5.0)) * 5.0)
        elif bid == "trade_ord_spd_variable2[001]":
            var_eff[idx] += min(35.0, float(int(other_eff_for_snowsant // 5.0)) * 5.0)
        elif bid == "trade_ord_spd_variable3[000]":
            var_eff[idx] += min(100.0, float(other_limit_pos // 5) * 25.0)

    # Jaye's order-limit penalty (computed before Jaye efficiency bonus)
    jaye_limit_penalty = 0
    if has_jaye_e1_count:
        # Find Jaye's index to measure other ops' efficiency
        jaye_idx = next(
            i for i, op in enumerate(operators)
            if any(sk.buff_id == "trade_ord_limit_count[000]" for sk in op.trading_skills)
        )
        other_eff_for_jaye = (total_static + sum(var_eff)) - (static_eff[jaye_idx] + var_eff[jaye_idx])
        jaye_limit_penalty = int(max(0.0, other_eff_for_jaye) // 10.0)

    effective_order_limit = max(1, base_order_limit + total_limit_bonus - jaye_limit_penalty)

    # Order value & duration distribution (computed first so Jaye uses exact expected base hours)
    tp_cfg = config["economics"]["trading_post_base"][str(level)]
    order_probs = {int(k): float(v) for k, v in tp_cfg["order_probs"].items()}
    base_hours = {int(k): float(v) for k, v in tp_cfg["base_hours"].items()}
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])

    probs = dict(order_probs)
    if not has_pepe and not has_closure and not has_jaye_naive:
        target: dict[int, float] | None = None
        ramp_h = 0.0
        if level in (2, 3) and (tailoring_high_count > 0 or tailoring_slight_count > 0):
            if level == 2:
                # Tailoring/Handicrafts can generate 4-gold orders even in a Lv.2 TP
                if 4 not in base_hours:
                    base_hours[4] = float(config["economics"]["trading_post_base"]["3"]["base_hours"]["4"])
                if 4 not in order_probs:
                    order_probs[4] = 0.0
            if (tailoring_high_count >= 1 and tailoring_slight_count >= 1) or tailoring_high_count >= 2:
                target = {2: 0.04, 3: 0.08, 4: 0.88}
                ramp_h = 4.0
            elif tailoring_high_count >= 1:
                target = {2: 0.05, 3: 0.10, 4: 0.85}
                ramp_h = 5.0
            elif tailoring_slight_count >= 2:
                target = {2: 0.13, 3: 0.22, 4: 0.65}
                ramp_h = 3.0
            else:
                target = {2: 0.15, 3: 0.30, 4: 0.55}
                ramp_h = 3.0
        if target is not None:
            if tailoring_high_count >= 1 and tailoring_slight_count >= 1:
                active_tailor_bids = TRADING_TAILORING_HIGH | TRADING_TAILORING_SLIGHT
            elif tailoring_high_count >= 1:
                active_tailor_bids = TRADING_TAILORING_HIGH
            else:
                active_tailor_bids = TRADING_TAILORING_SLIGHT
            prior_tailor_h = 0.0
            if op_prior_room_hours:
                matching_priors = [
                    op_prior_room_hours.get(op.char_id, 0.0)
                    for op in operators
                    if any(sk.buff_id in active_tailor_bids for sk in op.trading_skills)
                ]
                if matching_priors:
                    prior_tailor_h = min(ramp_h, min(matching_priors))
            t_sat = max(0.0, ramp_h - prior_tailor_h)
            if duration_hours <= 0 or t_sat <= 0:
                alpha = 1.0
            elif duration_hours <= t_sat:
                alpha = (prior_tailor_h + 0.5 * duration_hours) / ramp_h
            else:
                alpha = ((prior_tailor_h + 0.5 * t_sat) / ramp_h * t_sat + (duration_hours - t_sat)) / duration_hours
            probs = {
                b: (1.0 - alpha) * order_probs[b] + alpha * target[b]
                for b in order_probs
            }

    if has_closure or has_jaye_naive:
        exp_base_hours = 2.4
    elif has_pepe:
        exp_base_hours = 4.5
    else:
        exp_base_hours = sum(p * base_hours[bars] for bars, p in probs.items())

    innate_tp_eff = float(n)
    cc_tp_eff = 0.0
    if tok is not None:
        cc_tp_eff += tok.cc_global_tp_eff
        if n == 3 and all(op.nation_id == "kjerag" for op in operators):
            cc_tp_eff += tok.cc_kjerag_3op_tp_eff

    # Analytical shift-length average for Jaye E0/E1+
    non_jaye_eff = total_static + sum(var_eff) + cc_tp_eff + innate_tp_eff
    jaye_eff_bonus = 0.0
    if not has_whispers:
        if has_jaye_e0_diff and has_jaye_e1_count:
            # 4*(L - k) + 4*k = 4*L independent of queued order count k
            jaye_eff_bonus = 4.0 * float(effective_order_limit)
        elif has_jaye_e0_diff:
            jaye_eff_bonus = time_avg_jaye_e0_bonus(
                non_jaye_eff, effective_order_limit, exp_base_hours, duration_hours
            )
        elif has_jaye_e1_count:
            jaye_eff_bonus = 4.0 * float(effective_order_limit) - time_avg_jaye_e0_bonus(
                non_jaye_eff, effective_order_limit, exp_base_hours, duration_hours
            )

    # Compute final Trading Post efficiency (innate +1%/op is exempt from Whispers zero-out)
    if has_whispers:
        # Whispers zeroes out efficiency contributed by all other operators, grants +45% per other operator
        total_efficiency = 45.0 * max(0, n - 1) + cc_tp_eff + innate_tp_eff
    else:
        total_efficiency = total_static + sum(var_eff) + jaye_eff_bonus + cc_tp_eff + innate_tp_eff

    if has_pepe:
        # Special Exclusive Orders: 0 Pure Gold -> 1,000 LMD, fixed 4.5 hr, unaffected by efficiency
        orders_per_hour = 1.0 / 4.5
        lmd_per_hour = orders_per_hour * 1000.0
        gold_consumed_per_hour = 0.0
        drone_lmd_per_drone = 0.0
        drone_gold_per_drone = 0.0
    elif has_closure:
        # Closure's Special Order: 2 Pure Gold -> 1,200 LMD, base 2.4 hr, affected by efficiency
        exp_gold = 2.0
        exp_lmd = 1200.0
        speed_mult = max(0.1, 1.0 + total_efficiency / 100.0)
        orders_per_hour = speed_mult / exp_base_hours
        lmd_per_hour = orders_per_hour * exp_lmd
        gold_consumed_per_hour = orders_per_hour * exp_gold
        drone_lmd_per_drone = 0.05 * (exp_lmd / exp_base_hours)
        drone_gold_per_drone = 0.05 * (exp_gold / exp_base_hours)
    elif has_jaye_naive:
        # All orders become 2-gold orders (2.4 hr base)
        exp_gold = 2.0
        exp_lmd = 2.0 * lmd_per_gold
        speed_mult = max(0.1, 1.0 + total_efficiency / 100.0)
        orders_per_hour = speed_mult / exp_base_hours
        lmd_per_hour = orders_per_hour * exp_lmd
        gold_consumed_per_hour = orders_per_hour * exp_gold
        drone_lmd_per_drone = 0.05 * (exp_lmd / exp_base_hours)
        drone_gold_per_drone = 0.05 * (exp_gold / exp_base_hours)
    else:
        exp_gold = 0.0
        exp_lmd = 0.0
        for bars, p in probs.items():
            traded_bars = bars
            is_defaulted = has_proviso_law and bars < 4
            if is_defaulted and proviso_extra_gold > 0:
                traded_bars = bars + proviso_extra_gold
            order_lmd = traded_bars * lmd_per_gold
            # Investment α/β explicitly excludes Defaulted trades
            if investment_bonus_lmd > 0 and bars > 3 and not is_defaulted:
                order_lmd += investment_bonus_lmd
            exp_gold += p * traded_bars
            exp_lmd += p * order_lmd

        speed_mult = max(0.1, 1.0 + total_efficiency / 100.0)
        orders_per_hour = speed_mult / exp_base_hours
        lmd_per_hour = orders_per_hour * exp_lmd
        gold_consumed_per_hour = orders_per_hour * exp_gold
        drone_lmd_per_drone = 0.05 * (exp_lmd / exp_base_hours) if exp_base_hours > 0 else 0.0
        drone_gold_per_drone = 0.05 * (exp_gold / exp_base_hours) if exp_base_hours > 0 else 0.0

    hours_to_cap = (float(effective_order_limit) / orders_per_hour) if orders_per_hour > 1e-12 else float("inf")
    capped_by_storage = False
    if cap_window_hours is not None and cap_window_hours > 0.0 and hours_to_cap < cap_window_hours - 1e-9:
        cap_scale = hours_to_cap / cap_window_hours
        lmd_per_hour *= cap_scale
        gold_consumed_per_hour *= cap_scale
        capped_by_storage = True

    return RoomEvaluation(
        facility_id=facility["id"],
        room_type="TRADING",
        level=level,
        product="LMD",
        operators=operators,
        efficiency_pct=round(total_efficiency, 3),
        drains_per_hour=drains,
        max_drain_per_hour=max_drain,
        lmd_per_hour=lmd_per_hour,
        gold_consumed_per_hour=gold_consumed_per_hour,
        effective_order_limit=effective_order_limit,
        hours_to_cap=hours_to_cap,
        capped_by_storage=capped_by_storage,
        drone_lmd_per_drone=drone_lmd_per_drone,
        drone_gold_per_drone=drone_gold_per_drone,
    )


def evaluate_factory(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_start_morale: dict[str, float] | None = None,
    op_prior_room_hours: dict[str, float] | None = None,
    cap_window_hours: float | None = None,
) -> RoomEvaluation:
    """Evaluate productivity, output/hr, and morale drain for one Factory."""
    level = int(facility["level"])
    base_cap = int(facility["output_capacity"])
    product = str(facility["product"])
    drains, max_drain = compute_room_drains("MANUFACTURE", operators, product, config, base_ctx=base_ctx)
    tok = base_ctx.tokens if base_ctx.tokens.full_base_active else None

    n = len(operators)
    op_names = {op.name for op in operators}
    ursus_students = sum(1 for op in operators if op.team_id == "student")
    a1_count = sum(1 for op in operators if op.team_id == "reserve1")

    # Detect factory-wide tag / override mechanics
    has_compat = False
    has_vermeil = False
    has_bubble = False
    has_zero_others = False
    power_automation_rate_per_pp = 0.0
    has_sc_restruct = False
    has_workflow = False
    sc_restruct_owner_idx = -1
    workflow_owner_idx = -1

    std_skill_count = 0
    rhine_skill_count = 0
    pinus_skill_count = 0
    metal_skill_count = 0

    cap_mod_by_idx = [0] * n
    static_op_prod_by_idx = [0.0] * n  # Non-time-varying productivity per operator
    waai_fu_excluded_by_idx = [0.0] * n  # CC faction buffs excluded from Waai Fu (Flametail, Viviana)
    time_avg_op_prod_by_idx = [0.0] * n  # Time-averaged ramp/decay productivity per operator
    time_varying_specs: list[tuple[int, str, tuple[Any, ...]]] = []
    totter_blizzard_caps: list[tuple[int, float, bool]] = []
    facility_prod_bonus = 0.0   # Facility-count productivity (exempt from zero-out)

    tag_count_skills: list[tuple[int, str]] = []
    waai_fu_indices: list[int] = []

    for idx, op in enumerate(operators):
        for sk in op.factory_skills:
            bid = sk.buff_id
            if not skill_applies_to_product(sk.targets, product):
                continue

            if bid in FACTORY_CAPACITY_MODS:
                cap_mod_by_idx[idx] += FACTORY_CAPACITY_MODS[bid]

            if bid in STANDARDIZATION_BUFF_IDS:
                std_skill_count += 1
            if bid in RHINE_TECH_BUFF_IDS:
                rhine_skill_count += 1
            if bid in PINUS_SYLVESTRIS_BUFF_IDS:
                pinus_skill_count += 1
            if bid in METALWORK_BUFF_IDS:
                metal_skill_count += 1

            if bid == "manu_skill_change[000]":
                has_compat = True
            elif bid == "manu_prod_spd_variable[000]":
                has_vermeil = True
            elif bid == "manu_prod_spd_variable3[000]":
                has_bubble = True
            elif bid == "manu_prod_spd_variable2[000]":
                waai_fu_indices.append(idx)
            elif bid.startswith("manu_prod_spd&power"):
                has_zero_others = True
                if bid == "manu_prod_spd&power[020]":
                    power_automation_rate_per_pp += 15.0
                elif bid == "manu_prod_spd&power[010]":
                    power_automation_rate_per_pp += 10.0
                else:
                    power_automation_rate_per_pp += 5.0
            elif bid == "manu_prod_spd&manu[000]":
                has_zero_others = True
                has_sc_restruct = True
                sc_restruct_owner_idx = idx
            elif bid == "manu_prod_spd&manu[100]":
                has_zero_others = True
                has_workflow = True
                workflow_owner_idx = idx
            elif bid in ("manu_skill_spd1[000]", "manu_skill_spd1[010]", "manu_skill_spd1[020]", "manu_skill_limit[000]"):
                tag_count_skills.append((idx, bid))

            # Productivity contributions
            eff = sk.base_efficiency
            if bid == "manu_formula_spd&bd[001]":
                # +10% when another Ursus Student Self-Government Group operator is in the same Factory
                other_students = ursus_students - (1 if op.team_id == "student" else 0)
                if other_students > 0:
                    eff += 10.0
            elif bid == "manu_prod_spd&fraction[000]":
                eff += 10.0 * a1_count
            elif bid == "manu_prod_spd_double[000]" and "Warmy" in op_names:
                eff += 15.0
            elif bid == "manu_prod_spd_double[100]" and "Tragodia" in op_names:
                eff += 30.0
            elif bid == "manu_formula_spd_P[000]" and "Gummy" in base_ctx.trading_post_names:
                eff += 35.0
            elif bid == "manu_prod_spd&trade[000]":
                facility_prod_bonus += 20.0 * base_ctx.num_trading_posts
                continue
            elif bid == "manu_prod_spd&trade[1000]":
                facility_prod_bonus += 3.0 * base_ctx.num_trading_posts
                continue
            elif bid in ("manu_prod_spd_addition[030]", "manu_prod_spd_addition[031]"):
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                time_avg_op_prod_by_idx[idx] += time_avg_linear_ramp(20.0, 1.0, 25.0, duration_hours, prior_hours=prior_h)
                time_varying_specs.append((idx, "ramp", (20.0, 1.0, 25.0, prior_h)))
                continue
            elif bid in ("manu_prod_spd_addition[040]", "manu_prod_spd_addition[041]"):
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                time_avg_op_prod_by_idx[idx] += time_avg_linear_ramp(15.0, 2.0, 25.0, duration_hours, prior_hours=prior_h)
                time_varying_specs.append((idx, "ramp", (15.0, 2.0, 25.0, prior_h)))
                continue
            elif bid == "manu_prod_spd_addition[100]":
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                time_avg_op_prod_by_idx[idx] += time_avg_linear_ramp(0.0, 2.0, 20.0, duration_hours, prior_hours=prior_h)
                time_varying_specs.append((idx, "ramp", (0.0, 2.0, 20.0, prior_h)))
                continue
            elif bid == "manu_prod_spd_reduce[000]":
                has_blizzard = any(s.buff_id == "manu_prod_spd_addition&cost[000]" for s in op.factory_skills)
                m0 = op_start_morale.get(op.char_id, 24.0) if op_start_morale else 24.0
                start_lost = max(0.0, 24.0 - m0)
                if has_blizzard:
                    end_lost = start_lost + drains[idx] * duration_hours
                    if start_lost > 12.0:
                        bliz_frac = 1.0
                    elif end_lost <= 12.0 or duration_hours <= 0.0 or drains[idx] <= 1e-9:
                        bliz_frac = 0.0
                    else:
                        bliz_frac = max(0.0, (duration_hours - (12.0 - start_lost) / drains[idx]) / duration_hours)
                    bliz_cap_active_end = start_lost > 12.0 or (duration_hours > 0.0 and end_lost > 12.0)
                    totter_blizzard_caps.append((idx, bliz_frac, bliz_cap_active_end))
                time_avg_op_prod_by_idx[idx] += time_avg_totter_efficiency(
                    drains[idx], duration_hours, has_blizzard, start_morale_lost=start_lost
                )
                time_varying_specs.append((idx, "totter", (drains[idx], has_blizzard, start_lost, 0.0)))
                continue
            elif bid == "manu_prod_cost_min[001]":
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                rem_wait = max(0.0, 12.0 - prior_h)
                if duration_hours > rem_wait:
                    time_avg_op_prod_by_idx[idx] += 10.0 * (duration_hours - rem_wait) / duration_hours
                    if rem_wait <= 0.0:
                        time_varying_specs.append((idx, "step_after", (0.0, 10.0)))
                    else:
                        time_varying_specs.append((idx, "step_after", (rem_wait, 10.0)))
                continue

            static_op_prod_by_idx[idx] += eff

        # Full-base cross-facility Factory modifiers
        if tok is not None:
            if op.group_id == "pinus":
                pinus_delta = tok.cc_pinus_gold_eff if product == "F_GOLD" else tok.cc_pinus_exp_eff
                static_op_prod_by_idx[idx] += pinus_delta
                waai_fu_excluded_by_idx[idx] += pinus_delta
            if op.name in KNIGHT_OPERATOR_NAMES:
                static_op_prod_by_idx[idx] += tok.cc_knight_fac_eff
                waai_fu_excluded_by_idx[idx] += tok.cc_knight_fac_eff
            if op.group_id == "blacksteel" and not is_alter_operator(op.char_id):
                static_op_prod_by_idx[idx] += tok.cc_blacksteel_fac_eff
            for sk in op.factory_skills:
                if not skill_applies_to_product(sk.targets, product):
                    continue
                bid = sk.buff_id
                if bid == "manu_token_prod_spd[000]":
                    static_op_prod_by_idx[idx] += 5.0 * tok.power_operation_platforms
                elif bid == "manu_token_prod_spd[010]":
                    static_op_prod_by_idx[idx] += 10.0 * tok.power_operation_platforms
                elif bid == "manu_formula_spd&cost_bd[000]":
                    static_op_prod_by_idx[idx] += 2.0 * min(3, tok.blacksteel_in_base)
                elif bid == "manu_formula_spd&dorm&lv[000]":
                    static_op_prod_by_idx[idx] += 1.0 * tok.total_dorm_levels
                elif bid == "manu_prod_spd_bd[000]":
                    static_op_prod_by_idx[idx] += _avg_token_fn(tok, lambda _wp, pi: float(pi // 2))
                elif bid == "manu_prod_spd_bd[010]":
                    static_op_prod_by_idx[idx] += _avg_token_fn(tok, lambda _wp, pi: float(pi))
                elif bid == "manu_prod_spd_bd[300]":
                    static_op_prod_by_idx[idx] += _avg_token_fn(tok, lambda wp, _pi: float(wp // 3))
                elif bid == "manu_prod_spd_bd[200]":
                    static_op_prod_by_idx[idx] += _avg_token_fn(tok, lambda wp, _pi: float(wp // 5))
                elif bid == "manu_prod_spd_bd[201]":
                    static_op_prod_by_idx[idx] += _avg_token_fn(tok, lambda wp, _pi: float((wp // 5) * 2))
                elif bid == "manu_prod_spd_bd[100]":
                    eng_robots = min(64, tok.total_building_levels)
                    static_op_prod_by_idx[idx] += 5.0 * (eng_robots // 16)
                elif bid == "manu_prod_spd_bd[110]":
                    eng_robots = min(64, tok.total_building_levels)
                    static_op_prod_by_idx[idx] += 5.0 * (eng_robots // 8)
                elif bid == "manu_formula_spd&cost_bd[100]" and product == "F_GOLD":
                    static_op_prod_by_idx[idx] += 3.0 * min(5, tok.rhine_in_base)
                elif bid == "manu_prod_spd_train&lv[000]":
                    static_op_prod_by_idx[idx] += min(30.0, 10.0 * tok.training_level)
                elif bid == "manu_prod_spd&limit&bd[000]":
                    static_op_prod_by_idx[idx] += 1.0 * tok.felvine
                elif bid == "manu_prod_bd[000]":
                    cap_mod_by_idx[idx] += 2 * tok.ursus_beverage
                elif bid == "manu_prod_spd_bd[400]":
                    static_op_prod_by_idx[idx] += 1.0 * tok.monster_meal

    if tok is not None and "Wild Mane" in op_names:
        facility_prod_bonus += tok.wild_mane_fac_eff

    # Tag-counting skills & Rhine capacity bonus
    eff_std_count = std_skill_count + (rhine_skill_count + pinus_skill_count if has_compat else 0)
    for idx, bid in tag_count_skills:
        if bid == "manu_skill_spd1[000]":
            static_op_prod_by_idx[idx] += 5.0 * eff_std_count
        elif bid == "manu_skill_spd1[010]":
            static_op_prod_by_idx[idx] += 5.0 * rhine_skill_count
        elif bid == "manu_skill_spd1[020]":
            static_op_prod_by_idx[idx] += 5.0 * metal_skill_count
        elif bid == "manu_skill_limit[000]":
            cap_mod_by_idx[idx] += 5 * rhine_skill_count

    if has_sc_restruct:
        cap_mod_by_idx[sc_restruct_owner_idx] += 5 * n
    if has_workflow:
        cap_mod_by_idx[workflow_owner_idx] += 5 * n

    # Capacity-to-productivity conversions (Bubble overrides Vermeil)
    if has_bubble:
        for idx, cap_add in enumerate(cap_mod_by_idx):
            if cap_add > 0:
                rate = 3.0 if cap_add > 16 else 1.0
                static_op_prod_by_idx[idx] += cap_add * rate
    elif has_vermeil:
        for idx, cap_add in enumerate(cap_mod_by_idx):
            if cap_add > 0:
                static_op_prod_by_idx[idx] += cap_add * 2.0

    # Totter E1 (Blizzard Outside) adds +6 storage capacity when morale lost > 12
    for t_idx, bliz_frac, _active_end in totter_blizzard_caps:
        if bliz_frac > 0.0:
            if has_bubble:
                cap_conv_rate = 3.0 if (cap_mod_by_idx[t_idx] + 6) > 16 else 1.0
            elif has_vermeil:
                cap_conv_rate = 2.0
            else:
                cap_conv_rate = 0.0
            if cap_conv_rate > 0.0:
                time_avg_op_prod_by_idx[t_idx] += 6.0 * cap_conv_rate * bliz_frac
                for s_i, (spec_idx, kind, params) in enumerate(time_varying_specs):
                    if spec_idx == t_idx and kind == "totter":
                        d_rate, has_bliz, start_lost, _old_rate = params
                        time_varying_specs[s_i] = (spec_idx, kind, (d_rate, has_bliz, start_lost, cap_conv_rate))
                        break

    # Zero-out rules (Automation / Scientific Restructuring / Workflow Optimization)
    if has_zero_others:
        if tok is not None and power_automation_rate_per_pp > 0.0:
            # Automation exempts facility-count productivity, so multiple Automation operators stack
            facility_prod_bonus += power_automation_rate_per_pp * tok.effective_power_plants
        total_op_prod = 10.0 * n if has_workflow else 0.0
    else:
        op_prod_by_idx = [static_op_prod_by_idx[i] + time_avg_op_prod_by_idx[i] for i in range(n)]
        # Resolve Waai Fu (Cooperative Will): +5% per 5% other operator productivity, max +40%
        if waai_fu_indices:
            base_sum = sum(op_prod_by_idx[i] - waai_fu_excluded_by_idx[i] for i in range(n))
            for wf_idx in waai_fu_indices:
                other_tv = [spec for spec in time_varying_specs if spec[0] != wf_idx]
                if not other_tv or duration_hours <= 0:
                    other_prod = base_sum - (op_prod_by_idx[wf_idx] - waai_fu_excluded_by_idx[wf_idx])
                    if other_prod > 0:
                        op_prod_by_idx[wf_idx] += min(40.0, float(int(other_prod // 5.0)) * 5.0)
                else:
                    # Exact piecewise-constant integration of Waai Fu over [0, duration_hours]
                    bps: set[float] = {0.0, duration_hours}
                    for _oidx, kind, params in other_tv:
                        if kind == "ramp":
                            _s, _st, _m, prior_h = params
                            first_int = int(math.floor(prior_h)) + 1
                            last_int = int(math.ceil(prior_h + duration_hours))
                            for h in range(first_int, last_int):
                                t_cross = float(h) - prior_h
                                if 0.0 < t_cross < duration_hours:
                                    bps.add(t_cross)
                        elif kind == "step_after":
                            threshold_h, _bonus_val = params
                            if 0.0 < threshold_h < duration_hours:
                                bps.add(threshold_h)
                        elif kind == "totter":
                            d_rate, _has_bliz, start_lost, _cap_conv_rate = params
                            if d_rate > 1e-9:
                                for m in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0):
                                    t_cross = (m - start_lost) / d_rate
                                    if 0.0 < t_cross < duration_hours:
                                        bps.add(t_cross)
                    sorted_bps = sorted(bps)
                    other_static = sum(
                        static_op_prod_by_idx[i] - waai_fu_excluded_by_idx[i]
                        for i in range(n)
                        if i != wf_idx
                    )
                    weighted_wf = 0.0
                    for a, b in zip(sorted_bps, sorted_bps[1:]):
                        if b - a <= 1e-9:
                            continue
                        t_mid = 0.5 * (a + b)
                        other_inst = other_static
                        for _oidx, kind, params in other_tv:
                            if kind == "ramp":
                                s_eff, step_eff, m_eff, prior_h = params
                                hour_idx = int(math.floor(prior_h + t_mid))
                                other_inst += min(m_eff, s_eff + hour_idx * step_eff)
                            elif kind == "step_after":
                                threshold_h, bonus_val = params
                                if t_mid >= threshold_h:
                                    other_inst += bonus_val
                            elif kind == "totter":
                                d_rate, has_bliz, start_lost, cap_conv_rate = params
                                m_lost = start_lost + t_mid * d_rate
                                t_eff = 30.0 - 5.0 * int(m_lost // 4.0)
                                if has_bliz and m_lost > 12.0:
                                    t_eff += 10.0 + 6.0 * cap_conv_rate
                                other_inst += t_eff
                        wf_inst = min(40.0, float(int(max(0.0, other_inst) // 5.0)) * 5.0)
                        weighted_wf += (b - a) * wf_inst
                    op_prod_by_idx[wf_idx] += weighted_wf / duration_hours
        # Gladiia Abyssal Hunters Factory bonus (excluded from Waai Fu and zeroed by Automation)
        ah_room_bonus = 0.0
        if tok is not None and tok.gladiia_cc_rate > 0.0:
            ah_in_this_fac = sum(
                1 for op in operators if op.group_id == "abyssal" and not is_alter_operator(op.char_id)
            )
            if ah_in_this_fac > 0:
                total_ah_fac = max(tok.abyssal_in_facs, ah_in_this_fac)
                max_ah_room = 9.0 * tok.gladiia_cc_rate
                ah_room_bonus = min(max_ah_room, float(ah_in_this_fac * total_ah_fac) * tok.gladiia_cc_rate)
        total_op_prod = sum(op_prod_by_idx) + ah_room_bonus

    innate_fac_eff = float(n)
    total_efficiency = total_op_prod + facility_prod_bonus + innate_fac_eff
    if tok is not None:
        total_efficiency += tok.cc_global_fac_eff
        if product == "F_GOLD" and not has_zero_others:
            total_efficiency += tok.cc_global_gold_eff
    effective_capacity = max(
        1,
        base_cap + sum(cap_mod_by_idx) + sum(6 for _, _, active_end in totter_blizzard_caps if active_end),
    )
    mult = max(0.1, 1.0 + total_efficiency / 100.0)

    econ = config["economics"]
    if product == "F_GOLD":
        gold_per_hr = float(econ["gold_factory_base_bars_per_hour"]) * mult
        gold_lmd_equiv = gold_per_hr * float(econ["lmd_per_gold_bar"])
        max_items = max(1, effective_capacity // FACTORY_GOLD_ITEM_WEIGHT)
        hours_to_cap = (float(max_items) / gold_per_hr) if gold_per_hr > 1e-12 else float("inf")
        capped_by_storage = False
        if cap_window_hours is not None and cap_window_hours > 0.0 and hours_to_cap < cap_window_hours - 1e-9:
            cap_scale = hours_to_cap / cap_window_hours
            gold_per_hr *= cap_scale
            gold_lmd_equiv *= cap_scale
            capped_by_storage = True
        return RoomEvaluation(
            facility_id=facility["id"],
            room_type="MANUFACTURE",
            level=level,
            product=product,
            operators=operators,
            efficiency_pct=round(total_efficiency, 3),
            drains_per_hour=drains,
            max_drain_per_hour=max_drain,
            gold_produced_per_hour=gold_per_hr,
            gold_lmd_equiv_per_hour=gold_lmd_equiv,
            effective_capacity=effective_capacity,
            hours_to_cap=hours_to_cap,
            capped_by_storage=capped_by_storage,
        )
    else:
        exp_base = float(econ["exp_factory_base_exp_per_hour"][str(level)])
        exp_per_hr = exp_base * mult
        item_weight = FACTORY_EXP_ITEM_WEIGHT.get(level, 5)
        item_exp = FACTORY_EXP_ITEM_VALUE.get(level, 1000.0)
        max_items = max(1, effective_capacity // item_weight)
        items_per_hr = exp_per_hr / item_exp
        hours_to_cap = (float(max_items) / items_per_hr) if items_per_hr > 1e-12 else float("inf")
        capped_by_storage = False
        if cap_window_hours is not None and cap_window_hours > 0.0 and hours_to_cap < cap_window_hours - 1e-9:
            cap_scale = hours_to_cap / cap_window_hours
            exp_per_hr *= cap_scale
            capped_by_storage = True
        return RoomEvaluation(
            facility_id=facility["id"],
            room_type="MANUFACTURE",
            level=level,
            product=product,
            operators=operators,
            efficiency_pct=round(total_efficiency, 3),
            drains_per_hour=drains,
            max_drain_per_hour=max_drain,
            exp_per_hour=exp_per_hr,
            effective_capacity=effective_capacity,
            hours_to_cap=hours_to_cap,
            capped_by_storage=capped_by_storage,
        )


def evaluate_shift(
    assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
    duration_hours: float = 24.0,
    cap_window_hours: float | None = None,
) -> ShiftEvaluation:
    """Evaluate all 7 modeled facilities for one shift."""
    base_ctx = build_base_context(assignments, config)
    rooms: dict[str, RoomEvaluation] = {}
    weights = config["economics"]["weights"]

    for tp in config["facilities"]["trading_posts"]:
        ops = assignments.get(tp["id"], ())
        rooms[tp["id"]] = evaluate_trading_post(
            tp, ops, base_ctx, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
        )

    for fac in config["facilities"]["factories"]:
        ops = assignments.get(fac["id"], ())
        rooms[fac["id"]] = evaluate_factory(
            fac, ops, base_ctx, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
        )

    max_drain = max((r.max_drain_per_hour for r in rooms.values()), default=0.0)
    tp_lmd = sum(r.lmd_per_hour for r in rooms.values())
    gold_cons = sum(r.gold_consumed_per_hour for r in rooms.values())
    gold_prod = sum(r.gold_produced_per_hour for r in rooms.values())
    gold_lmd_eq = sum(r.gold_lmd_equiv_per_hour for r in rooms.values())
    exp_hr = sum(r.exp_per_hour for r in rooms.values())

    instant_val = (
        float(weights["trading_lmd"]) * tp_lmd
        + float(weights["factory_gold_lmd_equiv"]) * gold_lmd_eq
        + float(weights["factory_exp"]) * exp_hr
    )

    return ShiftEvaluation(
        rooms=rooms,
        max_drain_per_hour=max_drain,
        trading_lmd_per_hour=tp_lmd,
        gold_consumed_per_hour=gold_cons,
        gold_produced_per_hour=gold_prod,
        gold_lmd_equiv_per_hour=gold_lmd_eq,
        exp_per_hour=exp_hr,
        instant_value_per_hour=instant_val,
    )


def evaluate_control_center(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
) -> RoomEvaluation:
    """Evaluate Control Center drains (can reach 0.0/hr for immortal teams like R6)."""
    tok = base_ctx.tokens
    drains, max_drain = _compute_cc_drains_internal(
        operators,
        tok.passion,
        tok.abyssal_non_dorm,
        config,
        abyssal_dorm=tok.abyssal_dorm,
        abyssal_dorm_full_equiv=tok.abyssal_dorm_full_equiv,
    )
    return RoomEvaluation(
        facility_id=facility["id"],
        room_type="CONTROL",
        level=int(facility["level"]),
        product="CONTROL",
        operators=operators,
        efficiency_pct=round(tok.cc_global_tp_eff + tok.cc_global_fac_eff, 3),
        drains_per_hour=drains,
        max_drain_per_hour=max_drain,
    )


def evaluate_power_plant(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_prior_room_hours: dict[str, float] | None = None,
) -> RoomEvaluation:
    """Evaluate a single Power Plant's drone recovery bonus and morale drain."""
    n = len(operators)
    base_drain = 1.0 if n > 0 else 0.0
    min_drain = float(config["morale"].get("min_drain_per_hour", 0.05))
    tok = base_ctx.tokens
    max_drone_cap = int(config.get("economics", {}).get("max_drone_cap", 235))
    drone_pct = _compute_power_room_drone_pct(
        operators,
        num_power_plants=tok.num_power_plants,
        total_dorm_levels=tok.total_dorm_levels,
        cc_names=tok.cc_names,
        logos_in_training=tok.logos_in_training,
        power_operation_platforms=tok.power_operation_platforms,
        power_laterano_count=tok.power_laterano_count,
        duration_hours=duration_hours,
        rhine_in_base=tok.rhine_in_base,
        stationed_names=base_ctx.stationed_names,
        max_drone_cap=max_drone_cap,
        op_prior_room_hours=op_prior_room_hours,
    )
    drains: list[float] = []
    for op in operators:
        d_mod = sum(parse_power_skill(sk).self_drain_mod for sk in op.skills_for_room("POWER"))
        drains.append(round(max(min_drain, base_drain + d_mod + tok.cc_innate_drain_mod + tok.cc_support_room_drain_mod), 6))
    return RoomEvaluation(
        facility_id=facility["id"],
        room_type="POWER",
        level=int(facility["level"]),
        product="DRONE",
        operators=operators,
        efficiency_pct=round(drone_pct, 3),
        drains_per_hour=tuple(drains),
        max_drain_per_hour=max(drains, default=0.0),
    )


def evaluate_office(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
) -> RoomEvaluation:
    """Evaluate HR Office contacting speed and morale drain."""
    n = len(operators)
    base_drain = 1.0 if n > 0 else 0.0
    min_drain = float(config["morale"].get("min_drain_per_hour", 0.05))
    speed_pct = 0.0
    drains: list[float] = []
    tok = base_ctx.tokens
    for op in operators:
        d_mod = 0.0
        for sk in op.skills_for_room("HIRE"):
            oinfo = parse_office_skill(sk)
            speed_pct += oinfo.contact_speed_pct
            d_mod += oinfo.self_drain_mod
            if oinfo.special_tag == "blitz_intel":
                speed_pct += 5.0 * tok.intelligence_reserve + 5.0 * tok.ursus_beverage
            elif oinfo.special_tag == "pramanix_alt_reignfrost" and "SilverAsh the Reignfrost" in tok.cc_names:
                speed_pct += 10.0
            elif oinfo.special_tag == "qanipalaat_extra_slots":
                d_mod -= 0.1 * tok.office_extra_slots
            elif oinfo.special_tag == "lin_extra_slots":
                speed_pct += 10.0 * tok.office_extra_slots
            elif oinfo.special_tag == "tin_man_dorm_lv":
                step = 2.0 if sk.buff_id == "hire_spd_dorm&lv[010]" else 1.0
                speed_pct += step * tok.total_dorm_levels
            elif oinfo.special_tag == "kaltsit_alt_elite_facs":
                speed_pct += 4.0 * min(5, base_ctx.num_elite_facilities)
        drains.append(round(max(min_drain, base_drain + d_mod + tok.cc_innate_drain_mod + tok.cc_support_room_drain_mod), 6))
    speed_pct += (5.0 if n > 0 else 0.0) + tok.cc_hire_speed_pct
    if tok.cc_saileach_hire_active and n > 0 and speed_pct < 30.0:
        speed_pct += 20.0
    return RoomEvaluation(
        facility_id=facility["id"],
        room_type="HIRE",
        level=int(facility["level"]),
        product="CONTACT",
        operators=operators,
        efficiency_pct=round(speed_pct, 3),
        drains_per_hour=tuple(drains),
        max_drain_per_hour=max(drains, default=0.0),
    )


def evaluate_reception(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_prior_room_hours: dict[str, float] | None = None,
) -> RoomEvaluation:
    """Evaluate Reception Room clue search speed and morale drain."""
    n = len(operators)
    op_names = {op.name for op in operators}
    base_drain = 1.0 if n > 0 else 0.0
    min_drain = float(config["morale"].get("min_drain_per_hour", 0.05))
    clue_pct = 0.0
    drains: list[float] = []
    tok = base_ctx.tokens
    for op in operators:
        clue_pct += reception_operator_innate_pct(op.rarity, op.elite)
        if op.name == "Ines" and tok.cc_ines_clue_speed_pct > 0:
            clue_pct += tok.cc_ines_clue_speed_pct
        d_mod = 0.0
        for sk in op.skills_for_room("MEETING"):
            rinfo = parse_reception_skill(sk)
            clue_pct += rinfo.clue_speed_pct
            d_mod += rinfo.self_drain_mod
            tag = rinfo.special_tag
            if tag == "ines_ramp":
                prior_h = op_prior_room_hours.get(op.char_id, 0.0) if op_prior_room_hours else 0.0
                clue_pct += time_avg_linear_ramp(20.0, 2.0, 30.0, duration_hours, prior_hours=prior_h)
            elif tag == "iana_intel":
                clue_pct += 5.0 * tok.intelligence_reserve
            elif tag == "laios_monster_meal":
                clue_pct += 2.0 * tok.monster_meal
            elif tag == "chen_alter_wp":
                clue_pct += _avg_token_fn(tok, lambda wp, _pi: float(wp // 10))
            elif tag == "surfer_blacksteel" and sum(
                1 for o in operators if o.group_id == "blacksteel" and not is_alter_operator(o.char_id)
            ) >= 2:
                clue_pct += 20.0 if sk.buff_id == "meet_spd&sami[110]" else 15.0
                if sk.buff_id == "meet_spd&sami[100]":
                    d_mod += 0.5
            elif tag == "valarqvin_typhon" and "Typhon" in op_names:
                clue_pct += 15.0
                d_mod += 0.5
            elif tag == "vulpisfoglia_suzuran" and "Suzuran" in op_names:
                clue_pct += 30.0
            elif tag == "windscoot_extra_slots":
                clue_pct += 5.0 * tok.office_extra_slots
            elif tag == "typhon_sami" and sum(1 for o in operators if o.nation_id == "sami" and o is not op) >= 1:
                clue_pct += 5.0
                d_mod += 0.5
            elif tag == "solo_clue_bonus" and n == 1:
                if sk.buff_id == "meet_spd&cost_condChar[000]":
                    clue_pct += 50.0
                    d_mod += 2.0
                elif sk.buff_id in ("meet_spd&cost_condChar[001]", "meet_spd&cost_condChar[020]"):
                    clue_pct += 15.0
                    d_mod += 1.0
                elif sk.buff_id in ("meet_spd&cost_condChar[011]", "meet_spd&cost_condChar[021]"):
                    clue_pct += 35.0
                    d_mod += 1.0
                elif sk.buff_id == "meet_spd_condChar[000]":
                    clue_pct += 35.0
            elif tag == "miksaparato_fiammetta" and tok.fiammetta_in_dorm:
                clue_pct += 10.0
            elif tag == "ri_recon_orchid" and "Violet Mizutsune Orchid" in tok.cc_names:
                clue_pct += 10.0
        drains.append(round(max(min_drain, base_drain + d_mod + tok.cc_innate_drain_mod + tok.cc_support_room_drain_mod), 6))
    if n > 0:
        clue_pct += reception_room_and_ambience_pct(int(facility["level"]), tok.total_dorm_levels)
    clue_pct += tok.cc_clue_speed_pct + tok.office_clue_speed_pct
    return RoomEvaluation(
        facility_id=facility["id"],
        room_type="MEETING",
        level=int(facility["level"]),
        product="CLUE",
        operators=operators,
        efficiency_pct=round(clue_pct, 3),
        drains_per_hour=tuple(drains),
        max_drain_per_hour=max(drains, default=0.0),
    )


def evaluate_dormitory(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
) -> RoomEvaluation:
    """Evaluate Dormitory per-operator recovery rates (stored as negative drains_per_hour)."""
    lv = int(facility["level"])
    base_rec = float(facility.get("recovery_per_hour", DORM_RECOVERY_BY_LEVEL[lv]))
    tok = base_ctx.tokens
    n = len(operators)

    best_all = 0.0
    best_other_all = 0.0
    other_all_owners: list[int] = []
    best_single = 0.0
    has_senshi_laios = False
    self_recs: list[float] = []
    excludes: list[bool] = []
    has_swap = False

    for idx, op in enumerate(operators):
        s_rec = 0.0
        excl = False
        for sk in op.skills_for_room("DORMITORY"):
            dinfo = parse_dorm_skill(sk)
            tag = dinfo.special_tag
            if tag == "yu_sui_dorm":
                best_all = max(best_all, 0.06 * min(4, tok.sui_non_dorm))
            elif tag == "virtuosa_wordless_anthem":
                sr = tok.soundless_resonance
                if tok.ebenholz_converts_pi:
                    best_all = max(best_all, _avg_token_fn(tok, lambda _wp, pi, _sr=sr: 0.2 + 0.01 * ((_sr + pi) // 5)))
                else:
                    best_all = max(best_all, 0.2 + 0.01 * (sr // 5))
            elif tag == "arene_akkord_self":
                s_rec += 0.7 + 0.05 * max(0, n - 1)
                continue
            elif tag == "coldshot_even_split":
                if n > 0:
                    best_all = max(best_all, 0.8 / n)
            elif tag == "eyja_alt_wandermedic":
                best_all = max(best_all, 0.06 * min(4, tok.wandering_medics_in_base))
            elif tag == "cairn_dorm_lv":
                best_all = max(best_all, 0.15 + 0.02 * lv)
            elif tag == "bobbing_unfull":
                best_all = max(best_all, 0.2 + 0.01 * n)
            elif tag == "hire_to_rec_all":
                step = 0.1 if sk.buff_id == "dorm_hireToRecAll[021]" else 0.05
                best_all = max(best_all, dinfo.all_rec_per_hr + step * tok.office_extra_slots)
            elif tag == "pow_to_rec_all":
                best_all = max(best_all, dinfo.all_rec_per_hr + 0.05 * tok.num_power_plants)
            elif tag == "senshi_laios_dorm":
                best_all = max(best_all, 0.15)
                has_senshi_laios = True
            elif tag == "other_ops_all_rec":
                best_other_all = max(best_other_all, dinfo.all_rec_per_hr)
                other_all_owners.append(idx)
            else:
                best_all = max(best_all, dinfo.all_rec_per_hr)
            best_single = max(best_single, dinfo.single_rec_per_hr)
            s_rec += dinfo.self_rec_per_hr
            if dinfo.excludes_other_rec:
                excl = True
            if dinfo.is_morale_swap:
                has_swap = True
        self_recs.append(s_rec)
        excludes.append(excl)

    # Recovery stored as negative drain so min/max semantics stay consistent
    rec_rates: list[float] = []
    for idx, op in enumerate(operators):
        if excludes[idx]:
            rec = base_rec + self_recs[idx]
        else:
            applied_all = best_all
            if best_other_all > applied_all and (len(other_all_owners) > 1 or idx not in other_all_owners):
                applied_all = best_other_all
            extra_faction = 0.15 if (has_senshi_laios and op.team_id == "laios") else 0.0
            extra_elite = tok.cc_dorm_elite_rec if op.group_id == "elite" else 0.0
            rec = base_rec + applied_all + tok.cc_dorm_all_rec + extra_faction + extra_elite + self_recs[idx]
        rec_rates.append(round(rec, 6))

    neg_drains = tuple(-r for r in rec_rates)
    eff_label = round(base_rec + best_all + tok.cc_dorm_all_rec, 3)
    return RoomEvaluation(
        facility_id=facility["id"],
        room_type="DORMITORY",
        level=lv,
        product="SWAP" if has_swap else "REST",
        operators=operators,
        efficiency_pct=eff_label,
        drains_per_hour=neg_drains,
        max_drain_per_hour=max(neg_drains, default=0.0),
        dorm_single_target_bonus=round(best_single, 3),
    )


def evaluate_full_shift(
    assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_start_morale: dict[str, float] | None = None,
    op_prior_room_hours: dict[str, float] | None = None,
    cap_window_hours: float | None = None,
) -> FullShiftEvaluation:
    """Evaluate every modeled facility in a full base shift with unified BaseTokens."""
    base_ctx = build_full_base_context(
        assignments,
        config,
        duration_hours=duration_hours,
        op_start_morale=op_start_morale,
        op_prior_room_hours=op_prior_room_hours,
    )
    facs = config["facilities"]
    rooms: dict[str, RoomEvaluation] = {}
    weights = config["economics"]["weights"]

    for tp in facs["trading_posts"]:
        rooms[tp["id"]] = evaluate_trading_post(
            tp,
            assignments.get(tp["id"], ()),
            base_ctx,
            config,
            duration_hours=duration_hours,
            op_prior_room_hours=op_prior_room_hours,
            cap_window_hours=cap_window_hours,
        )
    for fac in facs["factories"]:
        rooms[fac["id"]] = evaluate_factory(
            fac,
            assignments.get(fac["id"], ()),
            base_ctx,
            config,
            duration_hours=duration_hours,
            op_start_morale=op_start_morale,
            op_prior_room_hours=op_prior_room_hours,
            cap_window_hours=cap_window_hours,
        )

    cc_def = facs.get("control_center")
    if cc_def:
        rooms[cc_def["id"]] = evaluate_control_center(cc_def, assignments.get(cc_def["id"], ()), base_ctx, config)
    for p_def in facs.get("power_plants", []):
        rooms[p_def["id"]] = evaluate_power_plant(
            p_def,
            assignments.get(p_def["id"], ()),
            base_ctx,
            config,
            duration_hours=duration_hours,
            op_prior_room_hours=op_prior_room_hours,
        )
    if facs.get("office"):
        o_def = facs["office"]
        rooms[o_def["id"]] = evaluate_office(o_def, assignments.get(o_def["id"], ()), base_ctx, config)
    if facs.get("reception"):
        r_def = facs["reception"]
        rooms[r_def["id"]] = evaluate_reception(
            r_def,
            assignments.get(r_def["id"], ()),
            base_ctx,
            config,
            duration_hours=duration_hours,
            op_prior_room_hours=op_prior_room_hours,
        )
    for d_def in facs.get("dormitories", []):
        rooms[d_def["id"]] = evaluate_dormitory(d_def, assignments.get(d_def["id"], ()), base_ctx, config)

    prod_ids = {f["id"] for f in facs["trading_posts"]} | {f["id"] for f in facs["factories"]}
    max_prod_drain = max((rooms[fid].max_drain_per_hour for fid in prod_ids), default=0.0)
    max_cc_drain = rooms[cc_def["id"]].max_drain_per_hour if cc_def else 0.0

    tp_lmd = sum(rooms[fid].lmd_per_hour for fid in prod_ids)
    gold_cons = sum(rooms[fid].gold_consumed_per_hour for fid in prod_ids)
    gold_prod = sum(rooms[fid].gold_produced_per_hour for fid in prod_ids)
    gold_lmd_eq = sum(rooms[fid].gold_lmd_equiv_per_hour for fid in prod_ids)
    exp_hr = sum(rooms[fid].exp_per_hour for fid in prod_ids)

    num_pp = len(facs.get("power_plants", []))
    drone_rate = num_pp * 10.0 * (1.0 + base_ctx.tokens.drone_speed_bonus_pct / 100.0)

    instant_val = (
        float(weights["trading_lmd"]) * tp_lmd
        + float(weights["factory_gold_lmd_equiv"]) * gold_lmd_eq
        + float(weights["factory_exp"]) * exp_hr
    )

    return FullShiftEvaluation(
        rooms=rooms,
        tokens=base_ctx.tokens,
        max_production_drain_per_hour=max_prod_drain,
        max_cc_drain_per_hour=max_cc_drain,
        trading_lmd_per_hour=tp_lmd,
        gold_consumed_per_hour=gold_cons,
        gold_produced_per_hour=gold_prod,
        gold_lmd_equiv_per_hour=gold_lmd_eq,
        exp_per_hour=exp_hr,
        drone_rate_per_hour=drone_rate,
        instant_value_per_hour=instant_val,
    )


EXCESS_TP_LMD_TIEBREAK: float = 0.001

DEFAULT_FOCUS_PRESETS: dict[str, dict[str, float]] = {
    "exp": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 1.0,
        "factory_exp": 4.0,
    },
    "lean_exp": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 1.0,
        "factory_exp": 2.0,
    },
    "parity": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 1.0,
        "factory_exp": 1.0,
    },
    "lean_gold": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 2.0,
        "factory_exp": 1.0,
    },
    "gold": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 4.0,
        "factory_exp": 1.0,
    },
}


def uses_balanced_gold(config: dict[str, Any]) -> bool:
    """Return True when the base has both Trading Posts and Factories (enforce Gold conservation)."""
    facs = config["facilities"]
    return bool(facs.get("trading_posts")) and bool(facs.get("factories"))


def extract_tp_streams(
    shifts: Sequence[ShiftEvaluation | FullShiftEvaluation],
    shift_weights: Sequence[float],
    config: dict[str, Any],
) -> list[tuple[float, float]]:
    """Extract weighted per-room `(lmd_per_hour, gold_consumed_per_hour)` streams across shifts."""
    tp_ids = [tp["id"] for tp in config["facilities"].get("trading_posts", [])]
    streams: list[tuple[float, float]] = []
    for sh, wt in zip(shifts, shift_weights):
        if wt <= 0.0:
            continue
        for tid in tp_ids:
            room = sh.rooms.get(tid)
            if room is not None:
                streams.append((wt * room.lmd_per_hour, wt * room.gold_consumed_per_hour))
    return streams


def compute_balanced_gold_effective_lmd(
    tp_streams: Sequence[tuple[float, float]],
    gold_produced_per_hour: float,
) -> tuple[float, float, float]:
    """Compute priority-fulfilled effective LMD under balanced Pure Gold accounting.

    Zero-Gold streams (e.g. Pepe) are fulfilled unconditionally; Gold-consuming
    streams are fulfilled in descending order of LMD per Gold bar up to
    `gold_produced_per_hour`.

    Returns `(effective_tp_lmd, total_tp_lmd, total_gold_consumed)`.
    """
    eff_lmd = 0.0
    total_lmd = 0.0
    total_gold = 0.0
    gold_streams: list[tuple[float, float, float]] = []
    for lmd, g_cons in tp_streams:
        if lmd <= 0.0 and g_cons <= 0.0:
            continue
        total_lmd += lmd
        total_gold += g_cons
        if g_cons <= 1e-12:
            eff_lmd += lmd
        else:
            gold_streams.append((lmd / g_cons, lmd, g_cons))

    rem_gold = max(0.0, gold_produced_per_hour)
    if rem_gold > 1e-12 and gold_streams:
        gold_streams.sort(key=lambda item: -item[0])
        for _ratio, lmd, g_cons in gold_streams:
            if rem_gold <= 1e-12:
                break
            if rem_gold >= g_cons - 1e-12:
                eff_lmd += lmd
                rem_gold = max(0.0, rem_gold - g_cons)
            else:
                eff_lmd += lmd * (rem_gold / g_cons)
                rem_gold = 0.0

    return eff_lmd, total_lmd, total_gold


def score_balanced_gold_objective(
    tp_streams: Sequence[tuple[float, float]],
    gold_produced_per_hour: float,
    exp_per_hour: float,
    config: dict[str, Any],
) -> float:
    """Compute the balanced-Gold base objective/hr from TP streams, Gold output, and EXP output."""
    weights = config["economics"]["weights"]
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
    eff_lmd, total_lmd, total_gc = compute_balanced_gold_effective_lmd(tp_streams, gold_produced_per_hour)
    excess_tp = max(0.0, total_lmd - eff_lmd)
    surplus_gold = max(0.0, gold_produced_per_hour - total_gc)
    surplus_tiebreak = 0.05 * lmd_per_gold * surplus_gold
    return (
        float(weights["factory_gold_lmd_equiv"]) * (eff_lmd + EXCESS_TP_LMD_TIEBREAK * excess_tp + surplus_tiebreak)
        + float(weights["factory_exp"]) * exp_per_hour
    )


def evaluate_full_two_shift_schedule(
    shift_a: dict[str, tuple[OwnedOperator, ...]],
    shift_b: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
    drone_lmd_value: float = 0.0,
    allow_immortal_cc_reuse: bool = True,
) -> FullTwoShiftEvaluation:
    """Simulate full Shift A -> Shift B cycle across TP, Factory, Power, and Control Center."""
    morale_cfg = config["morale"]
    max_morale = float(morale_cfg["max_morale"])
    dorm_rec = float(morale_cfg["dorm_recovery_per_hour"])
    weights = config["economics"]["weights"]
    facs = config["facilities"]

    cc_def = facs.get("control_center")
    cc_id = cc_def["id"] if cc_def else None
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    active_ids = (
        {f["id"] for f in facs["trading_posts"]}
        | {f["id"] for f in facs["factories"]}
        | {f["id"] for f in facs.get("power_plants", [])}
        | ({cc_id} if cc_id else set())
        | ({office_def["id"]} if office_def else set())
        | ({reception_def["id"]} if reception_def else set())
    )

    # Pass 1: determine exact Shift A duration across all active non-dorm rooms
    eval_a_init = evaluate_full_shift(shift_a, config, duration_hours=24.0)
    max_drain_a = max(
        (r.max_drain_per_hour for fid, r in eval_a_init.rooms.items() if fid in active_ids),
        default=0.0,
    )
    t_a = (max_morale / max_drain_a) if max_drain_a > 1e-9 else 24.0
    t_b = max_morale / dorm_rec

    # Pass 2: re-evaluate time-dependent skills at exact T_A and T_B
    eval_a = evaluate_full_shift(shift_a, config, duration_hours=t_a, cap_window_hours=min(t_a, 12.0))
    eval_b = evaluate_full_shift(shift_b, config, duration_hours=t_b, cap_window_hours=min(t_b, 12.0))

    bottlenecks: list[str] = []
    for fid in active_ids:
        room = eval_a.rooms.get(fid)
        if room is None:
            continue
        for op, d in zip(room.operators, room.drains_per_hour):
            if math.isclose(d, max_drain_a, rel_tol=1e-5, abs_tol=1e-5):
                bottlenecks.append(f"{op.name} ({room.facility_id}, {d:.2f}/hr)")

    # Check operator disjointness across active rooms (allowing immortal 0-drain CC reuse)
    disjoint_ok = True
    seen_a: dict[str, tuple[str, float]] = {}
    for fid in active_ids:
        room = eval_a.rooms.get(fid)
        if room is None:
            continue
        for op, d in zip(room.operators, room.drains_per_hour):
            if op.char_id in seen_a:
                disjoint_ok = False
                break
            seen_a[op.char_id] = (fid, d)
        if not disjoint_ok:
            break

    if disjoint_ok:
        seen_b: set[str] = set()
        for fid in active_ids:
            room = eval_b.rooms.get(fid)
            if room is None:
                continue
            for op, d in zip(room.operators, room.drains_per_hour):
                if op.char_id in seen_b:
                    disjoint_ok = False
                    break
                seen_b.add(op.char_id)
                if op.char_id in seen_a:
                    fid_a, d_a = seen_a[op.char_id]
                    is_immortal_cc = (
                        allow_immortal_cc_reuse
                        and cc_id is not None
                        and fid_a == cc_id
                        and fid == cc_id
                        and d_a <= 1e-9
                        and d <= 1e-9
                    )
                    if not is_immortal_cc:
                        disjoint_ok = False
                        break
            if not disjoint_ok:
                break

    # Verify same-shift working-vs-dormitory disjointness, dorm uniqueness, and dorm slot caps
    if disjoint_ok:
        dorm_defs = facs.get("dormitories", [])
        for shift_assign, active_seen in ((shift_a, set(seen_a.keys())), (shift_b, seen_b)):
            dorm_seen: set[str] = set()
            for d_def in dorm_defs:
                d_ops = shift_assign.get(d_def["id"], ())
                if len(d_ops) > int(d_def["max_operators"]):
                    disjoint_ok = False
                    break
                for op in d_ops:
                    if op.char_id in active_seen or op.char_id in dorm_seen:
                        disjoint_ok = False
                        break
                    dorm_seen.add(op.char_id)
                if not disjoint_ok:
                    break
            if not disjoint_ok:
                break

    max_drain_b = max(
        (r.max_drain_per_hour for fid, r in eval_b.rooms.items() if fid in active_ids),
        default=0.0,
    )
    max_b_morale_used = max_drain_b * t_b
    steady_feasible = (
        disjoint_ok
        and (max_b_morale_used <= max_morale + 1e-6)
        and (dorm_rec * t_a >= max_b_morale_used - 1e-6)
    )

    cycle_hours = t_a + t_b
    w_a = t_a / cycle_hours
    w_b = t_b / cycle_hours

    avg_tp_lmd = w_a * eval_a.trading_lmd_per_hour + w_b * eval_b.trading_lmd_per_hour
    avg_gold_prod = w_a * eval_a.gold_produced_per_hour + w_b * eval_b.gold_produced_per_hour
    avg_gold_cons = w_a * eval_a.gold_consumed_per_hour + w_b * eval_b.gold_consumed_per_hour
    avg_net_gold = avg_gold_prod - avg_gold_cons
    avg_gold_lmd_eq = w_a * eval_a.gold_lmd_equiv_per_hour + w_b * eval_b.gold_lmd_equiv_per_hour
    avg_exp = w_a * eval_a.exp_per_hour + w_b * eval_b.exp_per_hour
    avg_drone_rate = w_a * eval_a.drone_rate_per_hour + w_b * eval_b.drone_rate_per_hour

    drone_res = DroneAllocationResult()
    if drone_lmd_value > 0.0:
        drone_res = evaluate_optimal_drone_allocation_detail(
            [eval_a, eval_b], [w_a, w_b], config, shift_labels=["Shift A", "Shift B"]
        )
    drone_bonus = drone_res.bonus_per_hour

    if uses_balanced_gold(config):
        tp_streams = extract_tp_streams([eval_a, eval_b], [w_a, w_b], config)
        objective = score_balanced_gold_objective(tp_streams, avg_gold_prod, avg_exp, config) + drone_bonus
    else:
        objective = (
            float(weights["trading_lmd"]) * avg_tp_lmd
            + float(weights["factory_gold_lmd_equiv"]) * avg_gold_lmd_eq
            + float(weights["factory_exp"]) * avg_exp
            + drone_bonus
        )

    shift_a_draining_ops = sum(
        1 for fid, r in eval_a.rooms.items() if fid in active_ids for d in r.drains_per_hour if d > 1e-9
    )
    shift_b_draining_ops = sum(
        1 for fid, r in eval_b.rooms.items() if fid in active_ids for d in r.drains_per_hour if d > 1e-9
    )
    dorm_capacity = sum(int(d["max_operators"]) for d in facs.get("dormitories", []))

    return FullTwoShiftEvaluation(
        shift_a=eval_a,
        shift_b=eval_b,
        shift_a_hours=t_a,
        shift_b_hours=t_b,
        cycle_hours=cycle_hours,
        bottleneck_operators_a=tuple(bottlenecks),
        steady_state_feasible=steady_feasible,
        max_shift_b_morale_used=max_b_morale_used,
        avg_trading_lmd_per_hour=avg_tp_lmd,
        avg_gold_produced_per_hour=avg_gold_prod,
        avg_gold_consumed_per_hour=avg_gold_cons,
        avg_net_gold_per_hour=avg_net_gold,
        avg_gold_lmd_equiv_per_hour=avg_gold_lmd_eq,
        avg_exp_per_hour=avg_exp,
        avg_drone_rate_per_hour=avg_drone_rate,
        objective_per_hour=objective,
        shift_a_draining_ops=shift_a_draining_ops,
        shift_b_draining_ops=shift_b_draining_ops,
        dorm_capacity=dorm_capacity,
        drone_bonus_per_hour=drone_res.bonus_per_hour,
        drone_target_summary=drone_res.target_summary,
        drone_lmd_per_hour=drone_res.drone_lmd_per_hour,
        drone_gold_produced_per_hour=drone_res.drone_gold_produced_per_hour,
        drone_gold_consumed_per_hour=drone_res.drone_gold_consumed_per_hour,
        drone_exp_per_hour=drone_res.drone_exp_per_hour,
        drone_allocations=drone_res.allocations,
    )


def evaluate_full_cyclic_schedule(
    shifts: list[dict[str, tuple[OwnedOperator, ...]]] | tuple[dict[str, tuple[OwnedOperator, ...]], ...],
    shift_hours: float,
    config: dict[str, Any],
    drone_lmd_value: float = 0.0,
    sim_cycles: int = 10,
) -> FullCyclicEvaluation:
    """Evaluate a K-period cyclic full-base schedule via multi-cycle forward morale simulation."""
    if not shifts:
        raise ValueError("shifts must be non-empty.")
    if shift_hours <= 0:
        raise ValueError("shift_hours must be > 0.")
    if sim_cycles < 2:
        raise ValueError("sim_cycles must be >= 2 to verify cyclic steady state.")

    num_shifts = len(shifts)
    morale_cfg = config["morale"]
    max_morale = float(morale_cfg["max_morale"])
    dorm_rec = float(morale_cfg["dorm_recovery_per_hour"])
    weights = config["economics"]["weights"]
    facs = config["facilities"]

    cc_def = facs.get("control_center")
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    active_defs: dict[str, dict[str, Any]] = {}
    for f in facs["trading_posts"]:
        active_defs[f["id"]] = f
    for f in facs["factories"]:
        active_defs[f["id"]] = f
    for p in facs.get("power_plants", []):
        active_defs[p["id"]] = p
    if cc_def:
        active_defs[cc_def["id"]] = cc_def
    if office_def:
        active_defs[office_def["id"]] = office_def
    if reception_def:
        active_defs[reception_def["id"]] = reception_def
    active_ids = set(active_defs.keys())
    dorm_defs = facs.get("dormitories", [])
    dorm_capacity = sum(int(d["max_operators"]) for d in dorm_defs)

    evals: list[FullShiftEvaluation] = [
        evaluate_full_shift(s, config, duration_hours=shift_hours, cap_window_hours=shift_hours) for s in shifts
    ]

    struct_ok = True
    violations: list[str] = []
    work_drain: list[dict[str, float]] = []
    dorm_set: list[set[str]] = []
    name_by_id: dict[str, str] = {}
    max_dorm_used = 0

    for t, (s_assign, s_ev) in enumerate(zip(shifts, evals)):
        seen_t: set[str] = set()
        wd_t: dict[str, float] = {}
        ds_t: set[str] = set()

        for fid, fdef in active_defs.items():
            ops = s_assign.get(fid, ())
            if len(ops) > int(fdef["max_operators"]):
                struct_ok = False
                if len(violations) < 10:
                    violations.append(f"Room {fid} over cap in shift {t}: {len(ops)}/{fdef['max_operators']}")
            room = s_ev.rooms[fid]
            for op, d in zip(room.operators, room.drains_per_hour):
                name_by_id[op.char_id] = op.name
                if op.char_id in seen_t:
                    struct_ok = False
                    if len(violations) < 10:
                        violations.append(f"{op.name} double-booked in shift {t} ({fid})")
                seen_t.add(op.char_id)
                wd_t[op.char_id] = d

        dorm_count_t = 0
        for d_def in dorm_defs:
            did = d_def["id"]
            d_ops = s_assign.get(did, ())
            dorm_count_t += len(d_ops)
            if len(d_ops) > int(d_def["max_operators"]):
                struct_ok = False
                if len(violations) < 10:
                    violations.append(f"Dorm {did} over cap in shift {t}: {len(d_ops)}/{d_def['max_operators']}")
            for op in d_ops:
                name_by_id[op.char_id] = op.name
                if op.char_id in seen_t:
                    struct_ok = False
                    if len(violations) < 10:
                        violations.append(f"{op.name} in both work/dorm or duplicated in shift {t} ({did})")
                seen_t.add(op.char_id)
                ds_t.add(op.char_id)

        max_dorm_used = max(max_dorm_used, dorm_count_t)
        work_drain.append(wd_t)
        dorm_set.append(ds_t)

    # Identify shifts whose morale drains depend on live starting morale (Ling/Dusk -> Chongyue/Wind Chimes, or Gladiia + Dorm AH)
    morale_dep_shifts: list[bool] = []
    for t, s_assign in enumerate(shifts):
        cc_ops_t = s_assign.get(cc_def["id"], ()) if cc_def else ()
        has_ld = any(
            sk.buff_id in ("control_costToBD[000]", "control_mp_cost&bd1[000]", "control_mp_cost&bd2[000]")
            for op in cc_ops_t
            for sk in op.skills_for_room("CONTROL")
        )
        has_cy = any(
            sk.buff_id == "control_mp_bd_cost_expand[000]"
            for op in cc_ops_t
            for sk in op.skills_for_room("CONTROL")
        )
        has_wc = any(
            sk.buff_id in ("trade_cost&bd2[000]", "trade_cost&bd2[001]")
            for tp_def in facs["trading_posts"]
            for op in s_assign.get(tp_def["id"], ())
            for sk in op.trading_skills
        )
        has_gladiia_dorm = (
            evals[t].tokens.abyssal_dorm > 0
            and any(
                sk.buff_id == "control_mp_aegir1[000]"
                for op in cc_ops_t
                for sk in op.skills_for_room("CONTROL")
            )
        )
        morale_dep_shifts.append((has_ld and (has_cy or has_wc)) or has_gladiia_dorm)

    # Forward multi-cycle morale simulation across every working operator
    morale: dict[str, float] = {cid: max_morale for wd in work_drain for cid in wd}
    min_morale_seen = max_morale
    cycle_start: dict[str, float] = dict(morale)
    steady_start_morale: list[dict[str, float]] = [{} for _ in range(num_shifts)]

    for cycle in range(sim_cycles):
        if cycle == sim_cycles - 1:
            cycle_start = dict(morale)
        for t in range(num_shifts):
            if cycle == sim_cycles - 1:
                steady_start_morale[t] = dict(morale)
            if morale_dep_shifts[t]:
                ev_dyn = evaluate_full_shift(
                    shifts[t],
                    config,
                    duration_hours=shift_hours,
                    op_start_morale=morale,
                    cap_window_hours=shift_hours,
                )
                wd_t = {
                    op.char_id: d
                    for fid in active_ids
                    for op, d in zip(ev_dyn.rooms[fid].operators, ev_dyn.rooms[fid].drains_per_hour)
                }
            else:
                wd_t = work_drain[t]
            ds_t = dorm_set[t]
            for cid in morale:
                if cid in wd_t:
                    morale[cid] -= wd_t[cid] * shift_hours
                    if morale[cid] < min_morale_seen:
                        min_morale_seen = morale[cid]
                    if morale[cid] < -1e-6 and len(violations) < 10:
                        violations.append(
                            f"{name_by_id.get(cid, cid)} (cycle {cycle}, shift {t}, morale {morale[cid]:.2f})"
                        )
                elif cid in ds_t:
                    morale[cid] = min(max_morale, morale[cid] + dorm_rec * shift_hours)

    # Infinite-horizon steady-state periodicity check on the final cycle
    for cid, m_end in morale.items():
        m_start = cycle_start.get(cid, max_morale)
        if m_end < m_start - 1e-6 and len(violations) < 10:
            violations.append(
                f"{name_by_id.get(cid, cid)} (secular drift: {m_start:.2f} -> {m_end:.2f})"
            )

    steady_feasible = struct_ok and (len(violations) == 0) and (max_dorm_used <= dorm_capacity)

    # Compute periodic consecutive-shift room tenure for ramp/step carry-over (5.5 preset rule)
    room_by_t: list[dict[str, str]] = []
    for s_assign in shifts:
        rmap: dict[str, str] = {}
        for fid in active_defs:
            for op in s_assign.get(fid, ()):
                rmap[op.char_id] = fid
        room_by_t.append(rmap)

    prior_room_hours: list[dict[str, float]] = [{} for _ in range(num_shifts)]
    for t in range(num_shifts):
        for cid, fid in room_by_t[t].items():
            consec = 0
            for step in range(1, num_shifts + 1):
                prev_t = (t - step) % num_shifts
                if room_by_t[prev_t].get(cid) == fid:
                    consec += 1
                else:
                    break
            prior_room_hours[t][cid] = 24.0 if consec >= num_shifts else consec * shift_hours

    # Pass 2: re-evaluate shifts with converged steady-state morale and consecutive-shift tenure
    evals = [
        evaluate_full_shift(
            s,
            config,
            duration_hours=shift_hours,
            op_start_morale=steady_start_morale[t],
            op_prior_room_hours=prior_room_hours[t],
            cap_window_hours=shift_hours,
        )
        for t, s in enumerate(shifts)
    ]

    w = 1.0 / num_shifts
    avg_tp_lmd = sum(w * ev.trading_lmd_per_hour for ev in evals)
    avg_gold_prod = sum(w * ev.gold_produced_per_hour for ev in evals)
    avg_gold_cons = sum(w * ev.gold_consumed_per_hour for ev in evals)
    avg_net_gold = avg_gold_prod - avg_gold_cons
    avg_gold_lmd_eq = sum(w * ev.gold_lmd_equiv_per_hour for ev in evals)
    avg_exp = sum(w * ev.exp_per_hour for ev in evals)
    avg_drone_rate = sum(w * ev.drone_rate_per_hour for ev in evals)

    drone_res = DroneAllocationResult()
    if drone_lmd_value > 0.0:
        drone_res = evaluate_optimal_drone_allocation_detail(
            evals,
            [w] * num_shifts,
            config,
            shift_labels=[f"Shift {i + 1}" for i in range(num_shifts)],
        )
    drone_bonus = drone_res.bonus_per_hour

    if uses_balanced_gold(config):
        tp_streams = extract_tp_streams(evals, [w] * num_shifts, config)
        objective = score_balanced_gold_objective(tp_streams, avg_gold_prod, avg_exp, config) + drone_bonus
    else:
        objective = (
            float(weights["trading_lmd"]) * avg_tp_lmd
            + float(weights["factory_gold_lmd_equiv"]) * avg_gold_lmd_eq
            + float(weights["factory_exp"]) * avg_exp
            + drone_bonus
        )

    return FullCyclicEvaluation(
        shifts=tuple(evals),
        num_shifts=num_shifts,
        shift_hours=shift_hours,
        cycle_hours=num_shifts * shift_hours,
        steady_state_feasible=steady_feasible,
        min_morale_seen=min_morale_seen,
        max_dorm_used=max_dorm_used,
        dorm_capacity=dorm_capacity,
        morale_violations=tuple(violations),
        avg_trading_lmd_per_hour=avg_tp_lmd,
        avg_gold_produced_per_hour=avg_gold_prod,
        avg_gold_consumed_per_hour=avg_gold_cons,
        avg_net_gold_per_hour=avg_net_gold,
        avg_gold_lmd_equiv_per_hour=avg_gold_lmd_eq,
        avg_exp_per_hour=avg_exp,
        avg_drone_rate_per_hour=avg_drone_rate,
        objective_per_hour=objective,
        drone_bonus_per_hour=drone_res.bonus_per_hour,
        drone_target_summary=drone_res.target_summary,
        drone_lmd_per_hour=drone_res.drone_lmd_per_hour,
        drone_gold_produced_per_hour=drone_res.drone_gold_produced_per_hour,
        drone_gold_consumed_per_hour=drone_res.drone_gold_consumed_per_hour,
        drone_exp_per_hour=drone_res.drone_exp_per_hour,
        drone_allocations=drone_res.allocations,
    )


def evaluate_two_shift_schedule(
    shift_a: dict[str, tuple[OwnedOperator, ...]],
    shift_b: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
) -> TwoShiftEvaluation:
    """Simulate full Shift A -> Dorm Recovery (Shift B) -> Shift A cycle."""
    morale_cfg = config["morale"]
    max_morale = float(morale_cfg["max_morale"])
    dorm_rec = float(morale_cfg["dorm_recovery_per_hour"])
    weights = config["economics"]["weights"]

    # Pass 1: determine exact shift durations from morale drain rates
    eval_a_init = evaluate_shift(shift_a, config, duration_hours=24.0)
    max_drain_a = eval_a_init.max_drain_per_hour
    t_a = (max_morale / max_drain_a) if max_drain_a > 1e-9 else 24.0
    t_b = max_morale / dorm_rec

    # Pass 2: re-evaluate time-dependent skills with exact T_A and T_B
    eval_a = evaluate_shift(shift_a, config, duration_hours=t_a, cap_window_hours=min(t_a, 12.0))
    eval_b = evaluate_shift(shift_b, config, duration_hours=t_b, cap_window_hours=min(t_b, 12.0))

    bottlenecks: list[str] = []
    for room in eval_a.rooms.values():
        for op, d in zip(room.operators, room.drains_per_hour):
            if math.isclose(d, max_drain_a, rel_tol=1e-5, abs_tol=1e-5):
                bottlenecks.append(f"{op.name} ({room.facility_id}, {d:.2f}/hr)")

    max_drain_b = eval_b.max_drain_per_hour
    max_b_morale_used = max_drain_b * t_b
    steady_feasible = (max_b_morale_used <= max_morale + 1e-6) and (
        dorm_rec * t_a >= max_b_morale_used - 1e-6
    )

    cycle_hours = t_a + t_b
    w_a = t_a / cycle_hours
    w_b = t_b / cycle_hours

    avg_tp_lmd = w_a * eval_a.trading_lmd_per_hour + w_b * eval_b.trading_lmd_per_hour
    avg_gold_prod = w_a * eval_a.gold_produced_per_hour + w_b * eval_b.gold_produced_per_hour
    avg_gold_cons = w_a * eval_a.gold_consumed_per_hour + w_b * eval_b.gold_consumed_per_hour
    avg_net_gold = avg_gold_prod - avg_gold_cons
    avg_gold_lmd_eq = w_a * eval_a.gold_lmd_equiv_per_hour + w_b * eval_b.gold_lmd_equiv_per_hour
    avg_exp = w_a * eval_a.exp_per_hour + w_b * eval_b.exp_per_hour

    effective_tp_lmd = avg_tp_lmd
    if uses_balanced_gold(config):
        tp_streams = extract_tp_streams([eval_a, eval_b], [w_a, w_b], config)
        effective_tp_lmd, _, _ = compute_balanced_gold_effective_lmd(tp_streams, avg_gold_prod)
        objective = score_balanced_gold_objective(tp_streams, avg_gold_prod, avg_exp, config)
    else:
        objective = (
            float(weights["trading_lmd"]) * effective_tp_lmd
            + float(weights["factory_gold_lmd_equiv"]) * avg_gold_lmd_eq
            + float(weights["factory_exp"]) * avg_exp
        )

    return TwoShiftEvaluation(
        shift_a=eval_a,
        shift_b=eval_b,
        shift_a_hours=t_a,
        shift_b_hours=t_b,
        cycle_hours=cycle_hours,
        bottleneck_operators_a=tuple(bottlenecks),
        steady_state_feasible=steady_feasible,
        max_shift_b_morale_used=max_b_morale_used,
        avg_trading_lmd_per_hour=avg_tp_lmd,
        avg_gold_produced_per_hour=avg_gold_prod,
        avg_gold_consumed_per_hour=avg_gold_cons,
        avg_net_gold_per_hour=avg_net_gold,
        avg_gold_lmd_equiv_per_hour=avg_gold_lmd_eq,
        avg_exp_per_hour=avg_exp,
        objective_per_hour=objective,
    )


def evaluate_optimal_drone_allocation_detail(
    shifts: list[FullShiftEvaluation] | tuple[FullShiftEvaluation, ...],
    shift_weights: list[float] | tuple[float, ...],
    config: dict[str, Any],
    shift_labels: list[str] | None = None,
) -> DroneAllocationResult:
    """Allocate generated Power Plant drones and return bonus, summary, and exact hourly resource deltas."""
    if not shifts or not shift_weights:
        return DroneAllocationResult()
    econ = config["economics"]
    facs = config["facilities"]
    weights = econ["weights"]
    w_tr = float(weights["trading_lmd"])
    w_gold = float(weights["factory_gold_lmd_equiv"])
    w_exp = float(weights["factory_exp"])
    lmd_per_gold = float(econ["lmd_per_gold_bar"])
    gold_base_hr = float(econ["gold_factory_base_bars_per_hour"])
    exp_base_map = econ["exp_factory_base_exp_per_hour"]

    has_gold_fac = any(f.get("product") == "F_GOLD" for f in facs.get("factories", []))
    gold_pd = (0.05 * gold_base_hr) if has_gold_fac else 0.0
    exp_facs = [f for f in facs.get("factories", []) if f.get("product") != "F_GOLD"]
    best_exp_fac = max(exp_facs, key=lambda f: float(exp_base_map[str(int(f["level"]))]), default=None)
    exp_pd = (0.05 * float(exp_base_map[str(int(best_exp_fac["level"]))])) if best_exp_fac else 0.0
    allow_tp_drones = bool(econ.get("allow_tp_drones", True))
    tp_list = list(facs.get("trading_posts", []))
    tp_name_by_id = {tp["id"]: tp.get("name", tp["id"]) for tp in tp_list}
    labels = shift_labels if (shift_labels and len(shift_labels) == len(shifts)) else [f"S{i + 1}" for i in range(len(shifts))]

    if not uses_balanced_gold(config):
        total_bonus = 0.0
        drone_lmd_hr = 0.0
        drone_gold_prod_hr = 0.0
        drone_gold_cons_hr = 0.0
        drone_exp_hr = 0.0
        per_shift_targets: list[tuple[str, str]] = []
        agg_nonbal: dict[str, list[Any]] = {}
        total_nonbal_drones = 0.0
        for idx, (sh, wt) in enumerate(zip(shifts, shift_weights)):
            drones_wt = wt * sh.drone_rate_per_hour
            cands: list[tuple[float, str, str, str, float, float]] = []
            if has_gold_fac:
                cands.append((w_gold * gold_pd * lmd_per_gold, "Gold Factory", "Gold Factory", "gold", gold_pd, 0.0))
            if best_exp_fac is not None:
                exp_name = f"EXP Factory Lv{best_exp_fac['level']}"
                cands.append((w_exp * exp_pd, exp_name, exp_name, "exp", exp_pd, 0.0))
            if allow_tp_drones:
                for tp in tp_list:
                    tid = tp["id"]
                    if tid in sh.rooms:
                        r = sh.rooms[tid]
                        if r.drone_lmd_per_drone > 0.0:
                            tp_nm = tp_name_by_id[tid]
                            cands.append(
                                (
                                    w_tr * r.drone_lmd_per_drone,
                                    f"{tp_nm} ({r.drone_lmd_per_drone:.1f}/drone)",
                                    tp_nm,
                                    "tp",
                                    r.drone_lmd_per_drone,
                                    r.drone_gold_per_drone,
                                )
                            )
            if not cands:
                continue
            best_val, best_lbl, tgt_name, kind, r1, r2 = max(cands, key=lambda x: x[0])
            total_bonus += drones_wt * best_val
            total_nonbal_drones += drones_wt
            out_unit = "bars/d" if kind == "gold" else ("EXP/d" if kind == "exp" else "LMD/d")
            if kind == "gold":
                drone_gold_prod_hr += drones_wt * r1
            elif kind == "exp":
                drone_exp_hr += drones_wt * r1
            else:
                drone_lmd_hr += drones_wt * r1
                drone_gold_cons_hr += drones_wt * r2
            entry = agg_nonbal.setdefault(tgt_name, [0.0, 0.0, out_unit])
            entry[0] += drones_wt
            entry[1] += drones_wt * r1 * 24.0
            per_shift_targets.append((labels[idx], best_lbl))
        if not per_shift_targets:
            return DroneAllocationResult(
                bonus_per_hour=total_bonus,
                drone_lmd_per_hour=drone_lmd_hr,
                drone_gold_produced_per_hour=drone_gold_prod_hr,
                drone_gold_consumed_per_hour=drone_gold_cons_hr,
                drone_exp_per_hour=drone_exp_hr,
            )
        slices_nb: list[DroneTargetSlice] = []
        if total_nonbal_drones > 1e-12:
            for tgt_name, (d_hr, out_day, out_unit) in sorted(agg_nonbal.items(), key=lambda kv: -kv[1][0]):
                share = d_hr / total_nonbal_drones
                if share > 0.01:
                    slices_nb.append(
                        DroneTargetSlice(
                            target=tgt_name,
                            share_pct=100.0 * share,
                            drones_per_hour=d_hr,
                            output_per_day=out_day,
                            output_unit=out_unit,
                        )
                    )
        unique_tgts = {t for _, t in per_shift_targets}
        summary = (
            next(iter(unique_tgts))
            if len(unique_tgts) == 1
            else "; ".join(f"{lbl}: {tgt}" for lbl, tgt in per_shift_targets)
        )
        return DroneAllocationResult(
            bonus_per_hour=total_bonus,
            target_summary=summary,
            drone_lmd_per_hour=drone_lmd_hr,
            drone_gold_produced_per_hour=drone_gold_prod_hr,
            drone_gold_consumed_per_hour=drone_gold_cons_hr,
            drone_exp_per_hour=drone_exp_hr,
            allocations=tuple(slices_nb),
        )

    # Balanced Gold mode: exact cross-shift priority-order GLOP LP
    base_streams = extract_tp_streams(shifts, shift_weights, config)
    base_g_prod = sum(wt * sh.gold_produced_per_hour for sh, wt in zip(shifts, shift_weights))
    base_g_cons = sum(wt * sh.gold_consumed_per_hour for sh, wt in zip(shifts, shift_weights))
    base_exp = sum(wt * sh.exp_per_hour for sh, wt in zip(shifts, shift_weights))
    base_obj = score_balanced_gold_objective(base_streams, base_g_prod, base_exp, config)

    d_budget = [wt * sh.drone_rate_per_hour for sh, wt in zip(shifts, shift_weights)]
    total_drones = sum(d_budget)
    if total_drones <= 1e-12:
        return DroneAllocationResult()

    from ortools.linear_solver import pywraplp

    solver = pywraplp.Solver.CreateSolver("GLOP") or pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("No OR-Tools LP solver backend (GLOP, SCIP) is available.")

    d_gold_vars: list[Any] = []
    d_exp_vars: list[Any] = []
    d_tp_entries: list[tuple[Any, float, float, str]] = []
    for t, (sh, budget) in enumerate(zip(shifts, d_budget)):
        if budget <= 1e-12:
            continue
        shift_alloc: list[Any] = []
        if has_gold_fac:
            dg = solver.NumVar(0.0, budget, f"dg_{t}")
            d_gold_vars.append(dg)
            shift_alloc.append(dg)
        if best_exp_fac is not None:
            de = solver.NumVar(0.0, budget, f"de_{t}")
            d_exp_vars.append(de)
            shift_alloc.append(de)
        if allow_tp_drones:
            for tp in tp_list:
                tid = tp["id"]
                if tid in sh.rooms:
                    r = sh.rooms[tid]
                    if r.drone_lmd_per_drone > 1e-9:
                        dtp = solver.NumVar(0.0, budget, f"dtp_{t}_{tid}")
                        d_tp_entries.append((dtp, r.drone_lmd_per_drone, r.drone_gold_per_drone, tp_name_by_id[tid]))
                        shift_alloc.append(dtp)
        if shift_alloc:
            solver.Add(solver.Sum(shift_alloc) <= budget)

    g_prod_expr = base_g_prod + (gold_pd * solver.Sum(d_gold_vars) if d_gold_vars else 0.0)
    g_cons_expr = base_g_cons + (
        solver.Sum([g_pd * v for v, _, g_pd, _ in d_tp_entries]) if d_tp_entries else 0.0
    )
    gold_sold = solver.NumVar(0.0, solver.infinity(), "gold_sold")
    solver.Add(gold_sold <= g_prod_expr)
    solver.Add(gold_sold <= g_cons_expr)

    base_free_lmd = sum(lmd for lmd, g in base_streams if g <= 1e-12)
    base_total_lmd = sum(lmd for lmd, _ in base_streams)
    total_lmd_expr = base_total_lmd + (
        solver.Sum([l_pd * v for v, l_pd, _, _ in d_tp_entries]) if d_tp_entries else 0.0
    )

    prem_gold_terms: list[Any] = []
    prem_lmd_terms: list[Any] = []
    for idx, (lmd, g) in enumerate(base_streams):
        if g > 1e-12 and (lmd - lmd_per_gold * g) > 1e-9:
            u = solver.NumVar(0.0, 1.0, f"ub_{idx}")
            prem_gold_terms.append(g * u)
            prem_lmd_terms.append((lmd - lmd_per_gold * g) * u)
    for idx, (v, l_pd, g_pd, _nm) in enumerate(d_tp_entries):
        if g_pd > 1e-12 and (l_pd - lmd_per_gold * g_pd) > 1e-9:
            u = solver.NumVar(0.0, v.ub(), f"ud_{idx}")
            solver.Add(u <= v)
            prem_gold_terms.append(g_pd * u)
            prem_lmd_terms.append((l_pd - lmd_per_gold * g_pd) * u)
    if prem_gold_terms:
        solver.Add(solver.Sum(prem_gold_terms) <= gold_sold)

    eff_lmd_expr = (
        base_free_lmd
        + lmd_per_gold * gold_sold
        + (solver.Sum(prem_lmd_terms) if prem_lmd_terms else 0.0)
    )
    surplus_gold_expr = g_prod_expr - gold_sold
    exp_expr = base_exp + (exp_pd * solver.Sum(d_exp_vars) if d_exp_vars else 0.0)
    solver.Maximize(
        w_gold
        * (
            (1.0 - EXCESS_TP_LMD_TIEBREAK) * eff_lmd_expr
            + EXCESS_TP_LMD_TIEBREAK * total_lmd_expr
            + 0.05 * lmd_per_gold * surplus_gold_expr
        )
        + w_exp * exp_expr
    )

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return DroneAllocationResult()

    alloc_gold = sum(v.solution_value() for v in d_gold_vars)
    alloc_exp = sum(v.solution_value() for v in d_exp_vars)
    alloc_tp_by_name: dict[str, float] = {}
    alloc_tp_lmd_by_name: dict[str, float] = {}
    drone_lmd_hr = 0.0
    drone_gold_cons_hr = 0.0
    final_streams = list(base_streams)
    for v, l_pd, g_pd, tp_nm in d_tp_entries:
        val = v.solution_value()
        if val > 1e-9:
            alloc_tp_by_name[tp_nm] = alloc_tp_by_name.get(tp_nm, 0.0) + val
            alloc_tp_lmd_by_name[tp_nm] = alloc_tp_lmd_by_name.get(tp_nm, 0.0) + val * l_pd
            drone_lmd_hr += val * l_pd
            drone_gold_cons_hr += val * g_pd
            final_streams.append((val * l_pd, val * g_pd))

    drone_gold_prod_hr = gold_pd * alloc_gold
    drone_exp_hr = exp_pd * alloc_exp
    final_gp = base_g_prod + drone_gold_prod_hr
    final_exp = base_exp + drone_exp_hr
    bonus = max(0.0, score_balanced_gold_objective(final_streams, final_gp, final_exp, config) - base_obj)
    slices: list[DroneTargetSlice] = []
    if alloc_gold / total_drones > 0.01:
        slices.append(
            DroneTargetSlice(
                target="Gold Factory",
                share_pct=100.0 * alloc_gold / total_drones,
                drones_per_hour=alloc_gold,
                output_per_day=drone_gold_prod_hr * 24.0,
                output_unit="bars/d",
            )
        )
    if alloc_exp / total_drones > 0.01:
        exp_lbl = f"EXP Factory Lv{best_exp_fac['level']}" if best_exp_fac else "EXP Factory"
        slices.append(
            DroneTargetSlice(
                target=exp_lbl,
                share_pct=100.0 * alloc_exp / total_drones,
                drones_per_hour=alloc_exp,
                output_per_day=drone_exp_hr * 24.0,
                output_unit="EXP/d",
            )
        )
    for tp_nm, val in alloc_tp_by_name.items():
        if val / total_drones > 0.01:
            slices.append(
                DroneTargetSlice(
                    target=tp_nm,
                    share_pct=100.0 * val / total_drones,
                    drones_per_hour=val,
                    output_per_day=alloc_tp_lmd_by_name[tp_nm] * 24.0,
                    output_unit="LMD/d",
                )
            )
    slices.sort(key=lambda s: -s.drones_per_hour)

    def _fmt_slice(s: DroneTargetSlice) -> str:
        out_str = f"{s.output_per_day:.1f}" if s.output_unit == "bars/d" else f"{s.output_per_day:,.0f}"
        return f"{s.target} {s.share_pct:.0f}% (~{s.drones_per_hour * 24.0:.0f}/d, +{out_str} {s.output_unit})"

    return DroneAllocationResult(
        bonus_per_hour=bonus,
        target_summary=", ".join(_fmt_slice(s) for s in slices),
        drone_lmd_per_hour=drone_lmd_hr,
        drone_gold_produced_per_hour=drone_gold_prod_hr,
        drone_gold_consumed_per_hour=drone_gold_cons_hr,
        drone_exp_per_hour=drone_exp_hr,
        allocations=tuple(slices),
    )


def evaluate_optimal_drone_allocation(
    shifts: list[FullShiftEvaluation] | tuple[FullShiftEvaluation, ...],
    shift_weights: list[float] | tuple[float, ...],
    config: dict[str, Any],
    shift_labels: list[str] | None = None,
) -> tuple[float, str]:
    """Allocate generated Power Plant drones to the highest-value actual staffed room(s)."""
    res = evaluate_optimal_drone_allocation_detail(
        shifts, shift_weights, config, shift_labels=shift_labels
    )
    return res.bonus_per_hour, res.target_summary


def compute_drone_value(
    config: dict[str, Any],
    focus: str = "parity",
) -> float:
    """Compute first-principles value per Power Plant drone (1 drone = 3 min = 0.05 hr of base production)."""
    econ = config["economics"]
    facs = config["facilities"]
    presets = econ.get("focus_presets", {})
    weights = presets.get(focus, DEFAULT_FOCUS_PRESETS.get(focus, econ["weights"]))
    w_tr = float(weights["trading_lmd"])
    w_gold = float(weights["factory_gold_lmd_equiv"])
    w_exp = float(weights["factory_exp"])
    lmd_per_gold = float(econ["lmd_per_gold_bar"])
    drone_hours = 0.05  # 3 minutes per drone

    candidates: list[float] = []
    if any(f.get("product") == "F_GOLD" for f in facs.get("factories", [])):
        gold_base_hr = float(econ["gold_factory_base_bars_per_hour"])
        candidates.append(drone_hours * gold_base_hr * lmd_per_gold * w_gold)
    for f in facs.get("factories", []):
        if f.get("product") != "F_GOLD":
            exp_base_hr = float(econ["exp_factory_base_exp_per_hour"][str(int(f["level"]))])
            candidates.append(drone_hours * exp_base_hr * w_exp)
    if not uses_balanced_gold(config) and bool(econ.get("allow_tp_drones", True)):
        for tp in facs.get("trading_posts", []):
            tp_cfg = econ["trading_post_base"][str(int(tp["level"]))]
            order_probs = tp_cfg["order_probs"]
            base_hours = tp_cfg["base_hours"]
            exp_lmd = sum(float(p) * int(b) * lmd_per_gold for b, p in order_probs.items())
            exp_hr = sum(float(p) * float(base_hours[b]) for b, p in order_probs.items())
            if exp_hr > 0:
                candidates.append(drone_hours * (exp_lmd / exp_hr) * w_tr)

    return max(candidates, default=0.0)
