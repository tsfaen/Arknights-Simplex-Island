"""Exact room and two-shift rotation simulator/evaluator for Simplex Island."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.roster import ActiveSkill, OwnedOperator
from src.skills import (
    FACTORY_CAPACITY_MODS,
    METALWORK_BUFF_IDS,
    PINUS_SYLVESTRIS_BUFF_IDS,
    RHINE_TECH_BUFF_IDS,
    ROOM_DRAIN_MODS,
    SELF_DRAIN_MODS,
    STANDARDIZATION_BUFF_IDS,
    TRADING_ORDER_LIMIT_MODS,
    TRADING_TAILORING_HIGH,
    TRADING_TAILORING_SLIGHT,
    BaseContext,
    skill_applies_to_product,
    time_avg_linear_ramp,
    time_avg_totter_efficiency,
)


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


def compute_room_drains(
    room_type: str,
    operators: tuple[OwnedOperator, ...],
    product: str,
    config: dict[str, Any],
) -> tuple[tuple[float, ...], float]:
    """Compute per-operator hourly morale drain rates in a room."""
    n = len(operators)
    if n == 0:
        return ((), 0.0)

    morale_cfg = config["morale"]
    base_drain = float(morale_cfg["base_drain_per_hour"][str(n)])
    min_drain = float(morale_cfg.get("min_drain_per_hour", 0.05))
    op_names = {op.name for op in operators}

    # First calculate room-wide morale drain modifier from each operator
    room_mod_by_idx: list[float] = [0.0] * n
    self_mod_by_idx: list[float] = [0.0] * n
    ignore_others_by_idx: list[bool] = [False] * n

    for idx, op in enumerate(operators):
        for sk in op.skills_for_room(room_type):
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

    total_room_mod = sum(room_mod_by_idx)
    drains: list[float] = []
    for idx in range(n):
        if ignore_others_by_idx[idx]:
            # Team Spirit ignores effects of *other* operators on this operator's drain
            applied_room_mod = room_mod_by_idx[idx]
        else:
            applied_room_mod = total_room_mod
        d = max(min_drain, base_drain + applied_room_mod + self_mod_by_idx[idx])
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
            if any(sk.buff_id == "trade_ord_spd&limit_tag[000]" for sk in op.trading_skills):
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

    base_gold_lines = sum(1 for f in fac_list if f["product"] == "F_GOLD")
    extra_gold_lines = 0
    # Pass 1 -> Pass 2 resolution for Order Flow Visualization (trade_ord_line_gold)
    for _ in range(2):
        current_lines = base_gold_lines + extra_gold_lines
        extra_gold_lines = 0
        for fac_def in tp_list:
            for op in assignments.get(fac_def["id"], ()):
                for sk in op.trading_skills:
                    if sk.buff_id == "trade_ord_line_gold[000]":
                        extra_gold_lines += (current_lines // 4) * 2
                    elif sk.buff_id == "trade_ord_line_gold[010]":
                        extra_gold_lines += (current_lines // 2) * 2

    recipe_types = len({f["product"] for f in fac_list})
    return BaseContext(
        num_trading_posts=len(tp_list),
        num_gold_factories=base_gold_lines,
        num_recipe_types=recipe_types,
        stationed_names=frozenset(stationed_names),
        trading_post_names=frozenset(tp_names),
        num_elite_facilities=num_elite_fac,
        num_sui_facilities=num_sui_fac,
        num_houei_in_trading=num_houei_tp,
        total_gold_production_lines=base_gold_lines + extra_gold_lines,
    )


def evaluate_trading_post(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
) -> RoomEvaluation:
    """Evaluate expected LMD/hr, Gold/hr, and morale drain for one Trading Post."""
    level = int(facility["level"])
    base_order_limit = int(facility["order_limit"])
    drains, max_drain = compute_room_drains("TRADING", operators, "LMD", config)

    n = len(operators)
    op_names = {op.name for op in operators}
    glasgow_count = sum(1 for op in operators if op.group_id == "glasgow")
    laterano_count = sum(1 for op in operators if op.nation_id == "laterano")

    # Per-operator static order efficiency and order-limit contributions
    static_eff = [0.0] * n
    limit_mod = [0] * n
    shared_eff_bonus = [0.0] * n

    has_whispers = False
    has_proviso_law = False
    proviso_extra_gold = 0
    investment_bonus_lmd = 0
    has_jaye_naive = False
    has_jaye_e0_diff = False
    has_jaye_e1_count = False
    tailoring_tier = 0  # 0=none, 1=slight (~+4%), 2=high (~+8%)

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
            elif bid == "trade_ord_spd&multiPar[100]" and "Exusiai" in op_names:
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
            elif bid == "trade_ord_par&per[001]" and (
                "Ines" in base_ctx.stationed_names or "W" in base_ctx.stationed_names
            ):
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
                tailoring_tier = max(tailoring_tier, 1)
            elif bid in TRADING_TAILORING_HIGH:
                tailoring_tier = max(tailoring_tier, 2)
            elif bid in (
                "trade_ord_spd_variable[000]",
                "trade_ord_spd_variable2[000]",
                "trade_ord_spd_variable2[001]",
                "trade_ord_spd_variable3[000]",
            ):
                variable_skills.append((idx, sk))

            static_eff[idx] += eff

    # Apply shared buffs ("other Operators working in the Trading Post have +X%")
    if n > 1:
        total_shared = sum(shared_eff_bonus)
        for idx in range(n):
            static_eff[idx] += total_shared - shared_eff_bonus[idx]

    # Resolve variable scaling skills (Investment Solicitations, Heavenly Reward, Champion's Bearing)
    total_static = sum(static_eff)
    total_limit_bonus = sum(limit_mod)

    var_eff = [0.0] * n
    for idx, sk in variable_skills:
        bid = sk.buff_id
        other_eff = total_static - static_eff[idx]
        other_limit_pos = sum(max(0, limit_mod[j]) for j in range(n) if j != idx)
        if bid == "trade_ord_spd_variable[000]":
            var_eff[idx] += 4.0 * other_limit_pos
        elif bid == "trade_ord_spd_variable2[000]":
            var_eff[idx] += min(25.0, float(int(other_eff // 5.0)) * 5.0)
        elif bid == "trade_ord_spd_variable2[001]":
            var_eff[idx] += min(35.0, float(int(other_eff // 5.0)) * 5.0)
        elif bid == "trade_ord_spd_variable3[000]":
            all_limit_pos = sum(max(0, m) for m in limit_mod)
            var_eff[idx] += min(100.0, float(all_limit_pos // 5) * 25.0)

    # Jaye's order-limit interaction
    jaye_eff_bonus = 0.0
    jaye_limit_penalty = 0
    if has_jaye_e1_count:
        # Find Jaye's index to measure other ops' efficiency
        jaye_idx = next(
            i for i, op in enumerate(operators)
            if any(sk.buff_id == "trade_ord_limit_count[000]" for sk in op.trading_skills)
        )
        other_eff_for_jaye = (total_static + sum(var_eff)) - (static_eff[jaye_idx] + var_eff[jaye_idx])
        jaye_limit_penalty = int(max(0.0, other_eff_for_jaye) // 10.0)
        jaye_eff_bonus = 4.0 * base_ctx.avg_orders_queued

    effective_order_limit = max(1, base_order_limit + total_limit_bonus - jaye_limit_penalty)
    if has_jaye_e0_diff:
        jaye_eff_bonus = 4.0 * max(0.0, float(effective_order_limit) - base_ctx.avg_orders_queued)

    # Compute final Trading Post efficiency
    if has_whispers:
        # Whispers zeroes out efficiency contributed by all other operators, grants +45% per other operator
        total_efficiency = 45.0 * max(0, n - 1)
    else:
        total_efficiency = total_static + sum(var_eff) + jaye_eff_bonus

    # Order value & duration distribution
    tp_cfg = config["economics"]["trading_post_base"][str(level)]
    order_probs = {int(k): float(v) for k, v in tp_cfg["order_probs"].items()}
    base_hours = {int(k): float(v) for k, v in tp_cfg["base_hours"].items()}
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])

    if has_jaye_naive:
        # All orders become 2-gold orders (2.4 hr base)
        exp_gold = 2.0
        exp_lmd = 2.0 * lmd_per_gold
        exp_base_hours = base_hours[2]
    else:
        # Apply tailoring distribution shift (when Proviso isn't already forcing >=4 bars)
        probs = dict(order_probs)
        if tailoring_tier > 0 and not (has_proviso_law and proviso_extra_gold > 0):
            shift = 0.08 if tailoring_tier == 1 else 0.16
            if level == 3:
                take2 = min(probs[2], shift)
                probs[2] -= take2
                probs[4] += take2 * 0.65
                probs[3] += take2 * 0.35
            elif level == 2:
                take2 = min(probs[2], shift)
                probs[2] -= take2
                probs[3] += take2

        exp_gold = 0.0
        exp_lmd = 0.0
        exp_base_hours = 0.0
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
            exp_base_hours += p * base_hours[bars]

    speed_mult = max(0.1, 1.0 + total_efficiency / 100.0)
    orders_per_hour = speed_mult / exp_base_hours
    lmd_per_hour = orders_per_hour * exp_lmd
    gold_consumed_per_hour = orders_per_hour * exp_gold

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
    )


def evaluate_factory(
    facility: dict[str, Any],
    operators: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float = 24.0,
) -> RoomEvaluation:
    """Evaluate productivity, output/hr, and morale drain for one Factory."""
    level = int(facility["level"])
    base_cap = int(facility["output_capacity"])
    product = str(facility["product"])
    drains, max_drain = compute_room_drains("MANUFACTURE", operators, product, config)

    n = len(operators)
    op_names = {op.name for op in operators}
    ursus_students = sum(1 for op in operators if op.team_id == "student")
    a1_count = sum(1 for op in operators if op.team_id == "reserve1")

    # Detect factory-wide tag / override mechanics
    has_compat = False
    has_vermeil = False
    has_bubble = False
    has_zero_others = False
    zero_others_owner_idx = -1
    zero_others_mode = ""  # 'power' | 'sc_restruct' | 'workflow'

    std_skill_count = 0
    rhine_skill_count = 0
    pinus_skill_count = 0
    metal_skill_count = 0

    cap_mod_by_idx = [0] * n
    static_op_prod_by_idx = [0.0] * n  # Non-time-varying productivity per operator
    time_avg_op_prod_by_idx = [0.0] * n  # Time-averaged ramp/decay productivity per operator
    time_varying_specs: list[tuple[int, str, tuple[Any, ...]]] = []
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
                zero_others_owner_idx = idx
                zero_others_mode = "power"
            elif bid == "manu_prod_spd&manu[000]":
                has_zero_others = True
                zero_others_owner_idx = idx
                zero_others_mode = "sc_restruct"
            elif bid == "manu_prod_spd&manu[100]":
                has_zero_others = True
                zero_others_owner_idx = idx
                zero_others_mode = "workflow"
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
                time_avg_op_prod_by_idx[idx] += time_avg_linear_ramp(20.0, 1.0, 25.0, duration_hours)
                time_varying_specs.append((idx, "ramp", (20.0, 1.0, 25.0)))
                continue
            elif bid in ("manu_prod_spd_addition[040]", "manu_prod_spd_addition[041]"):
                time_avg_op_prod_by_idx[idx] += time_avg_linear_ramp(15.0, 2.0, 25.0, duration_hours)
                time_varying_specs.append((idx, "ramp", (15.0, 2.0, 25.0)))
                continue
            elif bid == "manu_prod_spd_addition[100]":
                time_avg_op_prod_by_idx[idx] += time_avg_linear_ramp(2.0, 2.0, 20.0, duration_hours)
                time_varying_specs.append((idx, "ramp", (2.0, 2.0, 20.0)))
                continue
            elif bid == "manu_prod_spd_reduce[000]":
                has_blizzard = any(s.buff_id == "manu_prod_spd_addition&cost[000]" for s in op.factory_skills)
                time_avg_op_prod_by_idx[idx] += time_avg_totter_efficiency(drains[idx], duration_hours, has_blizzard)
                time_varying_specs.append((idx, "totter", (drains[idx], has_blizzard)))
                continue

            static_op_prod_by_idx[idx] += eff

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

    if zero_others_mode in ("sc_restruct", "workflow"):
        cap_mod_by_idx[zero_others_owner_idx] += 5 * n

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

    # Zero-out rules (Automation / Scientific Restructuring / Workflow Optimization)
    if has_zero_others:
        if zero_others_mode == "power":
            # Power Plants are excluded per 2-5-2 scope -> 0% from Power Plants
            total_op_prod = 0.0
        elif zero_others_mode == "sc_restruct":
            total_op_prod = 0.0
        else:  # workflow (Eunectes)
            total_op_prod = 10.0 * n
    else:
        op_prod_by_idx = [static_op_prod_by_idx[i] + time_avg_op_prod_by_idx[i] for i in range(n)]
        # Resolve Waai Fu (Cooperative Will): +5% per 5% other operator productivity, max +40%
        if waai_fu_indices:
            base_sum = sum(op_prod_by_idx)
            for wf_idx in waai_fu_indices:
                other_tv = [spec for spec in time_varying_specs if spec[0] != wf_idx]
                if not other_tv or duration_hours <= 0:
                    other_prod = base_sum - op_prod_by_idx[wf_idx]
                    if other_prod > 0:
                        op_prod_by_idx[wf_idx] += min(40.0, float(int(other_prod // 5.0)) * 5.0)
                else:
                    # Exact piecewise-constant integration of Waai Fu over [0, duration_hours]
                    bps: set[float] = {0.0, duration_hours}
                    for _oidx, kind, params in other_tv:
                        if kind == "ramp":
                            for h in range(1, int(math.ceil(duration_hours))):
                                if 0.0 < float(h) < duration_hours:
                                    bps.add(float(h))
                        elif kind == "totter":
                            d_rate, _has_bliz = params
                            if d_rate > 1e-9:
                                for m in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0):
                                    t_cross = m / d_rate
                                    if 0.0 < t_cross < duration_hours:
                                        bps.add(t_cross)
                    sorted_bps = sorted(bps)
                    other_static = sum(static_op_prod_by_idx[i] for i in range(n) if i != wf_idx)
                    weighted_wf = 0.0
                    for a, b in zip(sorted_bps, sorted_bps[1:]):
                        if b - a <= 1e-9:
                            continue
                        t_mid = 0.5 * (a + b)
                        other_inst = other_static
                        for _oidx, kind, params in other_tv:
                            if kind == "ramp":
                                s_eff, step_eff, m_eff = params
                                hour_idx = int(math.floor(t_mid))
                                other_inst += min(m_eff, s_eff + hour_idx * step_eff)
                            elif kind == "totter":
                                d_rate, has_bliz = params
                                m_lost = t_mid * d_rate
                                t_eff = 30.0 - 5.0 * int(m_lost // 4.0)
                                if has_bliz and m_lost > 12.0:
                                    t_eff += 10.0
                                other_inst += t_eff
                        wf_inst = min(40.0, float(int(max(0.0, other_inst) // 5.0)) * 5.0)
                        weighted_wf += (b - a) * wf_inst
                    op_prod_by_idx[wf_idx] += weighted_wf / duration_hours
        total_op_prod = sum(op_prod_by_idx)

    total_efficiency = total_op_prod + facility_prod_bonus
    effective_capacity = max(1, base_cap + sum(cap_mod_by_idx))
    mult = max(0.1, 1.0 + total_efficiency / 100.0)

    econ = config["economics"]
    if product == "F_GOLD":
        gold_per_hr = float(econ["gold_factory_base_bars_per_hour"]) * mult
        gold_lmd_equiv = gold_per_hr * float(econ["lmd_per_gold_bar"])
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
        )
    else:
        exp_base = float(econ["exp_factory_base_exp_per_hour"][str(level)])
        exp_per_hr = exp_base * mult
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
        )


def evaluate_shift(
    assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
    duration_hours: float = 24.0,
) -> ShiftEvaluation:
    """Evaluate all 7 modeled facilities for one shift."""
    base_ctx = build_base_context(assignments, config)
    rooms: dict[str, RoomEvaluation] = {}
    weights = config["economics"]["weights"]

    for tp in config["facilities"]["trading_posts"]:
        ops = assignments.get(tp["id"], ())
        rooms[tp["id"]] = evaluate_trading_post(tp, ops, base_ctx, config)

    for fac in config["facilities"]["factories"]:
        ops = assignments.get(fac["id"], ())
        rooms[fac["id"]] = evaluate_factory(fac, ops, base_ctx, config, duration_hours=duration_hours)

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


def evaluate_two_shift_schedule(
    shift_a: dict[str, tuple[OwnedOperator, ...]],
    shift_b: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
    gold_mode: str = "uncapped",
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
    eval_a = evaluate_shift(shift_a, config, duration_hours=t_a)
    eval_b = evaluate_shift(shift_b, config, duration_hours=t_b)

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
    if gold_mode == "balanced":
        if avg_gold_cons > avg_gold_prod and avg_gold_cons > 1e-9:
            effective_tp_lmd = avg_tp_lmd * (avg_gold_prod / avg_gold_cons)
        surplus_gold_hr = max(0.0, avg_gold_prod - avg_gold_cons)
        surplus_tiebreak = 0.05 * float(config["economics"]["lmd_per_gold_bar"]) * surplus_gold_hr
        gold_pipe_w = float(weights["factory_gold_lmd_equiv"])
        objective = (
            gold_pipe_w * (effective_tp_lmd + surplus_tiebreak)
            + float(weights["factory_exp"]) * avg_exp
        )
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
        avg_trading_lmd_per_hour=effective_tp_lmd,
        avg_gold_produced_per_hour=avg_gold_prod,
        avg_gold_consumed_per_hour=avg_gold_cons,
        avg_net_gold_per_hour=avg_net_gold,
        avg_gold_lmd_equiv_per_hour=avg_gold_lmd_eq,
        avg_exp_per_hour=avg_exp,
        objective_per_hour=objective,
    )
