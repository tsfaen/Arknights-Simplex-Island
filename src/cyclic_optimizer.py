"""Cyclic multi-shift full-base MILP optimizer with 20-slot Dormitory cap and 10-cycle verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations, permutations
import math
import os
from typing import Any

from ortools.linear_solver import pywraplp

from src.evaluator import (
    FullCyclicEvaluation,
    _compute_cc_drains_internal,
    build_full_base_context,
    compute_room_drains,
    evaluate_control_center,
    evaluate_factory,
    evaluate_full_cyclic_schedule,
    evaluate_full_shift,
    evaluate_office,
    evaluate_power_plant,
    evaluate_reception,
    evaluate_trading_post,
    uses_balanced_gold,
)
from src.full_base_optimizer import (
    CCPowerRegime,
    FlexCCCand,
    Stage2TeamExtras,
    SupportOfficeCand,
    SupportPowerCand,
    SupportReceptionCand,
    _CORE_ARCHETYPE_CC_TAGS,
    _DORM_TOKEN_TAGS,
    _SUI_CC_TAGS,
    _TOKEN_OFFICE_TAG_TO_DEMAND,
    _add_milp_drone_valuation_terms,
    _add_stage2_cross_room_terms,
    _add_support_faction_terms,
    _build_flex_cc_candidates,
    _build_free_support_candidates,
    _build_local_team_context,
    _cc_only_token_signature,
    _cc_sec_bonus,
    _clean_full_base_context,
    _collect_locked_stationed_names,
    _complete_cc_with_globals,
    _compute_stage2_team_extras,
    _discover_cc_groups,
    _discover_dorm_token_ops,
    _discover_office_op,
    _room_token_cache_key,
    _discover_reception_ops,
    _eval_power_op_score,
    _evaluate_stage2_regime,
    _has_tf_skill,
    _layout_base_hourly_values,
    _make_dummy_dorm_op,
    _op_drone_score,
    _owned_token_demand,
    _pack_dormitories,
    _pad_cc_ops,
    _pick_power_preset,
    _reception_synergy_pairs,
    _schedule_rank_key,
    _single_shift_score,
    _solve_milp_model_stage2,
    generate_room_teams_full,
    generate_stage2_regimes,
)
from src.optimizer import (
    BalancedGoldAccumulator,
    RoomTemplate,
    TeamCandidate,
    _add_shift_cross_room_terms,
    _create_milp_solver,
    _fac_priority_weight,
    _fill_partial_rooms,
    _group_room_templates,
    apply_focus_weights,
)
from src.roster import OwnedOperator
from src.skills import (
    DURIN_OPERATOR_NAMES,
    OPERATION_PLATFORM_NAMES,
    TRADING_TAILORING_HIGH,
    TRADING_TAILORING_SLIGHT,
    BaseContext,
    BaseTokens,
    collect_roster_partner_requirements,
    is_alter_operator,
    parse_control_skill,
    parse_dorm_skill,
    parse_office_skill,
)

# Skills whose effective output depends on consecutive-shift tenure (`op_prior_room_hours`) in the same room ID.
_FACTORY_TENURE_BUFF_IDS: frozenset[str] = frozenset({
    "manu_prod_spd_addition[030]",
    "manu_prod_spd_addition[031]",
    "manu_prod_spd_addition[040]",
    "manu_prod_spd_addition[041]",
    "manu_prod_spd_addition[100]",
    "manu_prod_cost_min[001]",
})
_TRADING_TENURE_BUFF_IDS: frozenset[str] = TRADING_TAILORING_HIGH | TRADING_TAILORING_SLIGHT
_POWER_TENURE_BUFF_IDS: frozenset[str] = frozenset({
    "power_rec_spd&addition[000]",
    "power_rec_spd&addition[001]",
})


CYCLIC_SCHEDULES: dict[str, tuple[int, float]] = {
    "3x12h": (3, 12.0),
    "3x8h": (3, 8.0),
    "4x6h": (4, 6.0),
    "4x8h": (4, 8.0),
    "4x12h": (4, 12.0),
}


def parse_cyclic_schedule(schedule: str) -> tuple[int, float]:
    """Return (num_shifts, shift_hours) for a cyclic schedule name."""
    if schedule not in CYCLIC_SCHEDULES:
        raise ValueError(f"Unsupported cyclic schedule: {schedule!r}")
    return CYCLIC_SCHEDULES[schedule]


def _compute_support_steady_start_morale(
    shift_burns: list[float | None],
    dorm_gain: float,
    max_morale: float,
    num_cycles: int = 10,
) -> list[float] | None:
    """Simulate a fixed operator's cyclic morale trajectory (None = resting in Dorm).

    Returns the steady-state starting morale before each shift if feasible across
    num_cycles with zero depletion and no net downward drift; otherwise returns None.
    """
    n = len(shift_burns)
    rest_count = sum(1 for b in shift_burns if b is None)
    total_burn = sum(b for b in shift_burns if b is not None and b > 0.0)
    if total_burn > 1e-9 and total_burn > rest_count * dorm_gain + 1e-6:
        return None
    m = max_morale
    starts = [max_morale] * n
    for _c in range(num_cycles):
        for t in range(n):
            b = shift_burns[t]
            starts[t] = m
            if b is None:
                m = min(max_morale, m + dorm_gain)
            else:
                m -= b
                if m < -1e-6:
                    return None
    return starts


def _is_support_op_morale_feasible(
    shift_burns: list[float | None],
    dorm_gain: float,
    max_morale: float,
) -> bool:
    return _compute_support_steady_start_morale(shift_burns, dorm_gain, max_morale) is not None


def _op_continuity_weight(op: OwnedOperator, room_type: str) -> int:
    if room_type == "MANUFACTURE":
        if any(sk.buff_id in _FACTORY_TENURE_BUFF_IDS for sk in op.factory_skills):
            return 100
    elif room_type == "TRADING":
        if any(sk.buff_id in _TRADING_TENURE_BUFF_IDS for sk in op.trading_skills):
            return 100
    elif room_type == "POWER":
        if any(sk.buff_id in _POWER_TENURE_BUFF_IDS for sk in op.skills_for_room("POWER")):
            return 100
    return 1


def _align_cyclic_room_teams(
    teams_by_shift: list[list[tuple[OwnedOperator, ...]]],
    room_type: str,
) -> list[list[tuple[OwnedOperator, ...]]]:
    """Permute identical-room assignments across shifts to preserve room tenure and minimize swaps."""
    num_shifts = len(teams_by_shift)
    if num_shifts <= 1:
        return teams_by_shift
    m = len(teams_by_shift[0])
    if m <= 1 or any(len(teams) != m for teams in teams_by_shift):
        return teams_by_shift

    weights_by_shift: list[list[dict[str, int]]] = [
        [{op.char_id: _op_continuity_weight(op, room_type) for op in team} for team in teams]
        for teams in teams_by_shift
    ]

    def _pair_score(
        t_a: int,
        perm_a: tuple[int, ...],
        t_b: int,
        perm_b: tuple[int, ...],
    ) -> int:
        wa = weights_by_shift[t_a]
        wb = weights_by_shift[t_b]
        score = 0
        for slot in range(m):
            da = wa[perm_a[slot]]
            db = wb[perm_b[slot]]
            for cid, w in da.items():
                if cid in db:
                    score += w
        return score

    id_perm = tuple(range(m))
    all_perms = list(permutations(range(m)))
    best_perms: list[tuple[int, ...]] = [id_perm] * num_shifts

    if num_shifts == 3 and m <= 3:
        best_sc = -1
        for p1 in all_perms:
            s01 = _pair_score(0, id_perm, 1, p1)
            for p2 in all_perms:
                sc = s01 + _pair_score(1, p1, 2, p2) + _pair_score(2, p2, 0, id_perm)
                if sc > best_sc:
                    best_sc = sc
                    best_perms = [id_perm, p1, p2]
    elif num_shifts == 4 and m <= 3:
        best_sc = -1
        for p1 in all_perms:
            s01 = _pair_score(0, id_perm, 1, p1)
            for p2 in all_perms:
                s012 = s01 + _pair_score(1, p1, 2, p2)
                for p3 in all_perms:
                    sc = s012 + _pair_score(2, p2, 3, p3) + _pair_score(3, p3, 0, id_perm)
                    if sc > best_sc:
                        best_sc = sc
                        best_perms = [id_perm, p1, p2, p3]
    else:
        for t in range(1, num_shifts):
            prev_p = best_perms[t - 1]
            best_sc = -1
            best_p = id_perm
            for p in all_perms:
                sc = _pair_score(t - 1, prev_p, t, p)
                if t == num_shifts - 1:
                    sc += _pair_score(t, p, 0, id_perm)
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            best_perms[t] = best_p

    return [[teams_by_shift[t][p] for p in best_perms[t]] for t in range(num_shifts)]


def _compute_team_op_drains(
    teams: list[TeamCandidate],
    facility: dict[str, Any],
    tokens: BaseTokens,
    config: dict[str, Any],
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
) -> dict[frozenset[str], tuple[float, ...]]:
    """Compute exact per-operator hourly morale drain rates for every kept TeamCandidate."""
    room_type = facility["room_type"]
    product = facility.get("product", "LMD")
    clean_ctx = _clean_full_base_context(
        config, tokens, regime_elite_facs=regime_elite_facs, regime_sui_facs=regime_sui_facs
    )
    out: dict[frozenset[str], tuple[float, ...]] = {}
    for tc in teams:
        if not tc.operators:
            out[tc.op_ids] = ()
            continue
        local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
        drains, _ = compute_room_drains(
            room_type, tc.operators, product, config, base_ctx=local_ctx
        )
        out[tc.op_ids] = drains
    return out


_MORALE_THRESHOLD_BUFF_IDS: frozenset[str] = frozenset({
    "control_costToBD[000]",
    "control_mp_cost&bd1[000]",
    "control_mp_cost&bd2[000]",
})


def _is_fixed_cc_regime(reg: CCPowerRegime, allow_immortal_cc_reuse: bool = True) -> bool:
    """Return True if a CC lineup must stay fixed instead of using Flex CC MILP."""
    if allow_immortal_cc_reuse and reg.is_immortal_cc:
        return True
    cc_ops = reg.cc_ops
    if any(
        parse_control_skill(sk).special_tag == "mlynar_business"
        for op in cc_ops
        for sk in op.skills_for_room("CONTROL")
    ):
        return True
    if sum(1 for op in cc_ops if op.team_id == "mujica") >= 3:
        return True
    has_threshold = any(
        sk.buff_id in _MORALE_THRESHOLD_BUFF_IDS
        for op in cc_ops
        for sk in op.skills_for_room("CONTROL")
    )
    has_ling_reset = any(
        sk.buff_id == "control_facCostReset[000]"
        for op in cc_ops
        for sk in op.skills_for_room("CONTROL")
    )
    if has_threshold and not has_ling_reset:
        return True
    return False


def _extract_atomic_cc_core(
    reg: CCPowerRegime,
    allow_immortal_cc_reuse: bool = True,
) -> tuple[OwnedOperator, ...]:
    """Extract atomic synergy-preserving CC core ops (or full CC for fixed-CC archetypes)."""
    if _is_fixed_cc_regime(reg, allow_immortal_cc_reuse=allow_immortal_cc_reuse):
        return reg.cc_ops
    return tuple(
        op
        for op in reg.cc_ops
        if any(
            parse_control_skill(sk).special_tag in _CORE_ARCHETYPE_CC_TAGS
            for sk in op.skills_for_room("CONTROL")
        )
    )


def _compute_regime_support_drains(
    reg: CCPowerRegime,
    config: dict[str, Any],
    duration_hours: float,
    effective_cc_count: int | None = None,
) -> dict[str, float]:
    """Compute exact per-operator hourly morale drain for CC, Power, Office, and Reception."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    dorm_list = facs.get("dormitories", [])

    dedicated = [op for ops in reg.dorm_token_ops.values() for op in ops]
    dummies = [_make_dummy_dorm_op(i) for i in range(max(0, reg.assumed_dorm_count - len(dedicated)))]
    temp_dorms = _pack_dormitories(dorm_list, dedicated, dummies, max_total_override=reg.assumed_dorm_count)

    assignments: dict[str, tuple[OwnedOperator, ...]] = {}
    if cc_def:
        assignments[cc_def["id"]] = reg.cc_ops
    assignments.update(reg.power_assignments)
    if office_def:
        assignments[office_def["id"]] = reg.office_ops
    if reception_def:
        assignments[reception_def["id"]] = reg.reception_ops
    assignments.update(temp_dorms)

    base_ctx = build_full_base_context(assignments, config, duration_hours=duration_hours)
    if effective_cc_count is not None and effective_cc_count > len(reg.cc_ops):
        base_ctx = replace(
            base_ctx,
            tokens=replace(base_ctx.tokens, cc_innate_drain_mod=-0.05 * effective_cc_count),
        )
    drains: dict[str, float] = {}

    if cc_def and reg.cc_ops:
        if effective_cc_count is not None and effective_cc_count > len(reg.cc_ops):
            pad_n = effective_cc_count - len(reg.cc_ops)
            padded_cc = reg.cc_ops + tuple(_make_dummy_dorm_op(1000 + i) for i in range(pad_n))
            cc_d, _ = _compute_cc_drains_internal(
                padded_cc,
                base_ctx.tokens.passion,
                base_ctx.tokens.abyssal_non_dorm,
                config,
                abyssal_dorm=base_ctx.tokens.abyssal_dorm,
                abyssal_dorm_full_equiv=base_ctx.tokens.abyssal_dorm_full_equiv,
            )
            for op, d in zip(reg.cc_ops, cc_d[: len(reg.cc_ops)]):
                drains[op.char_id] = d
        else:
            ev = evaluate_control_center(cc_def, reg.cc_ops, base_ctx, config)
            for op, d in zip(ev.operators, ev.drains_per_hour):
                drains[op.char_id] = d
    for p_def in facs.get("power_plants", []):
        p_ops = reg.power_assignments.get(p_def["id"], ())
        if p_ops:
            ev = evaluate_power_plant(p_def, p_ops, base_ctx, config, duration_hours=duration_hours)
            for op, d in zip(ev.operators, ev.drains_per_hour):
                drains[op.char_id] = d
    if office_def and reg.office_ops:
        ev = evaluate_office(office_def, reg.office_ops, base_ctx, config)
        for op, d in zip(ev.operators, ev.drains_per_hour):
            drains[op.char_id] = d
    if reception_def and reg.reception_ops:
        ev = evaluate_reception(reception_def, reg.reception_ops, base_ctx, config, duration_hours=duration_hours)
        for op, d in zip(ev.operators, ev.drains_per_hour):
            drains[op.char_id] = d
    return drains


def _pick_staggered_power(
    pool: list[OwnedOperator],
    power_list: list[dict[str, Any]],
    pa_main: dict[str, tuple[OwnedOperator, ...]],
    exclude_p0: set[str],
    exclude_p1: set[str],
    exclude_p2: set[str],
    is_immortal_cc: bool,
) -> tuple[
    dict[str, tuple[OwnedOperator, ...]],
    dict[str, tuple[OwnedOperator, ...]],
    dict[str, tuple[OwnedOperator, ...]],
]:
    """Rotate Power Plant operators across 3 periods so each non-bot rests at least 1 period."""
    num_pp = len(power_list)
    if num_pp == 0:
        return ({}, {}, {})

    def _to_map(ops: list[OwnedOperator]) -> dict[str, tuple[OwnedOperator, ...]]:
        return {
            p_def["id"]: ((ops[i],) if i < len(ops) else ())
            for i, p_def in enumerate(power_list)
        }

    def _ranked_drone(excl: set[str], no_bots: bool = False) -> list[OwnedOperator]:
        return sorted(
            (
                op
                for op in pool
                if op.char_id not in excl and (not no_bots or op.name not in OPERATION_PLATFORM_NAMES)
            ),
            key=lambda o: (-_op_drone_score(o), _has_tf_skill(o), -o.rarity, o.name),
        )

    if is_immortal_cc:
        needed = max(num_pp, int(math.ceil(1.5 * num_pp)))
        drone_pool = _ranked_drone(exclude_p0 | exclude_p1 | exclude_p2)
        if len(drone_pool) < num_pp:
            drone_pool = _ranked_drone(set())
        if len(drone_pool) >= needed and num_pp >= 2:
            ring = drone_pool[:needed]
            p0 = [ring[i % needed] for i in range(num_pp)]
            p1 = [ring[(i + num_pp) % needed] for i in range(num_pp)]
            p2 = [ring[(i + 2 * num_pp) % needed] for i in range(num_pp)]
            return (_to_map(p0), _to_map(p1), _to_map(p2))
        if len(drone_pool) >= 2 * num_pp:
            return (
                _to_map(drone_pool[:num_pp]),
                _to_map(drone_pool[:num_pp]),
                _to_map(drone_pool[num_pp : 2 * num_pp]),
            )
        base_ops = drone_pool[:num_pp]
        return (_to_map(base_ops), _to_map(base_ops), _to_map([]))

    # Check if Lancet-2 is in pa_main (Eunectes synergy)
    main_ops = [op for p_def in power_list for op in pa_main.get(p_def["id"], ())]
    lancet_list = [op for op in main_ops if op.name == "Lancet-2" and op.char_id not in exclude_p0 and op.char_id not in exclude_p1]

    if lancet_list:
        lancet = lancet_list[0]
        # Gather top non-robot drone ops disjoint from all 3 exclusion sets where possible
        drone_cands = _ranked_drone(exclude_p0 | exclude_p1 | exclude_p2 | {lancet.char_id}, no_bots=True)
        if len(drone_cands) < max(num_pp, 2):
            drone_cands = _ranked_drone({lancet.char_id}, no_bots=True)
        # Keep Greyy the Lightningbearer reserved for P2 (never paired with Lancet-2 or robots)
        greyy_cands = [op for op in pool if op.name == "Greyy the Lightningbearer" and op.char_id not in exclude_p2 and op.char_id != lancet.char_id]
        greyy_id = greyy_cands[0].char_id if greyy_cands else None
        non_greyy = [op for op in drone_cands if op.char_id != greyy_id]
        # Fallback if pool is tiny
        if len(non_greyy) < num_pp:
            non_greyy = _ranked_drone({lancet.char_id} | ({greyy_id} if greyy_id else set()))

        p0_ops = [lancet]
        p1_ops = [lancet]
        p2_ops: list[OwnedOperator] = [greyy_cands[0]] if greyy_cands else []

        # Assign slots cleanly so only Lancet-2 is shared between P0 and P1 (forced rest [<=1, <=1, 1])
        # For num_pp == 3: P0=[Lancet, p1, p4], P1=[Lancet, p2, p3], P2=[Greyy/p5, p1, p2]
        # For num_pp == 2: P0=[Lancet, p1],     P1=[Lancet, p2],     P2=[Greyy/p3, p1]
        p1_pick = non_greyy[0] if len(non_greyy) >= 1 else None
        p2_pick = non_greyy[1] if len(non_greyy) >= 2 else None
        p3_pick = non_greyy[2] if len(non_greyy) >= 3 else None
        p4_pick = non_greyy[3] if len(non_greyy) >= 4 else None
        p5_pick = non_greyy[4] if len(non_greyy) >= 5 else None

        if p1_pick is not None and len(p0_ops) < num_pp:
            p0_ops.append(p1_pick)
        if p2_pick is not None and len(p1_ops) < num_pp:
            p1_ops.append(p2_pick)
        if len(p2_ops) < num_pp and p1_pick is not None:
            p2_ops.append(p1_pick)
        if num_pp >= 3:
            if p4_pick is not None and len(p0_ops) < num_pp:
                p0_ops.append(p4_pick)
            if p3_pick is not None and len(p1_ops) < num_pp:
                p1_ops.append(p3_pick)
            if p2_pick is not None and len(p2_ops) < num_pp:
                p2_ops.append(p2_pick)
        elif not greyy_cands and len(p2_ops) < num_pp and p3_pick is not None:
            p2_ops.append(p3_pick)

        # Pad any remaining slots cleanly while keeping both_01 <= {Lancet-2}
        used0 = {o.char_id for o in p0_ops}
        if len(p0_ops) < num_pp:
            for op in _ranked_drone(exclude_p0 | used0 | {o.char_id for o in p1_ops}):
                p0_ops.append(op); used0.add(op.char_id)
                if len(p0_ops) >= num_pp: break
        used1 = {o.char_id for o in p1_ops}
        if len(p1_ops) < num_pp:
            for op in _ranked_drone(exclude_p1 | used1 | used0):
                p1_ops.append(op); used1.add(op.char_id)
                if len(p1_ops) >= num_pp: break
        both_01 = used0 & used1
        used2 = {o.char_id for o in p2_ops}
        if len(p2_ops) < num_pp:
            for op in _ranked_drone(exclude_p2 | used2 | both_01, no_bots=bool(greyy_cands)):
                p2_ops.append(op); used2.add(op.char_id)
                if len(p2_ops) >= num_pp: break
        if len(p2_ops) < num_pp and p5_pick is not None and p5_pick.char_id not in (exclude_p2 | used2 | both_01):
            p2_ops.append(p5_pick)

        return (_to_map(p0_ops[:num_pp]), _to_map(p1_ops[:num_pp]), _to_map(p2_ops[:num_pp]))

    # Non-Lancet case: clean ring stagger (max 1 shared op between P0 and P1 for num_pp <= 3)
    needed = max(num_pp, int(math.ceil(1.5 * num_pp)))
    non_bot_pool = _ranked_drone(exclude_p0 | exclude_p1 | exclude_p2, no_bots=True)
    if len(non_bot_pool) < needed:
        non_bot_pool = _ranked_drone(exclude_p0 | exclude_p1 | exclude_p2)
    if len(non_bot_pool) < needed:
        non_bot_pool = _ranked_drone(set())

    greyy_cands = [
        op
        for op in pool
        if op.name == "Greyy the Lightningbearer"
        and op.char_id not in (exclude_p0 | exclude_p1 | exclude_p2)
    ]
    if len(non_bot_pool) >= needed and num_pp >= 2:
        ring = list(non_bot_pool[:needed])
        # Put Greyy (if owned) in a slot that lands in P2
        if greyy_cands:
            g = greyy_cands[0]
            if g.char_id not in {o.char_id for o in ring}:
                p2_slot_idx = (2 * num_pp) % needed
                ring[p2_slot_idx] = g
        p0_ops = [ring[i % needed] for i in range(num_pp)]
        p1_ops = [ring[(i + num_pp) % needed] for i in range(num_pp)]
        p2_ops = [ring[(i + 2 * num_pp) % needed] for i in range(num_pp)]
        return (_to_map(p0_ops), _to_map(p1_ops), _to_map(p2_ops))

    # Small-roster fallback
    p0_ops = [op for op in main_ops if op.char_id not in exclude_p0][:num_pp]
    p0_ids = {op.char_id for op in p0_ops}
    if len(p0_ops) < num_pp:
        for op in _ranked_drone(exclude_p0 | p0_ids):
            p0_ops.append(op); p0_ids.add(op.char_id)
            if len(p0_ops) >= num_pp: break
    p1_ops = [op for op in _ranked_drone(exclude_p1 | p0_ids)][:num_pp]
    if len(p1_ops) < num_pp:
        p1_ops.extend(op for op in p0_ops if op.char_id not in (exclude_p1 | {o.char_id for o in p1_ops}))
        p1_ops = p1_ops[:num_pp]
    both_01 = p0_ids & {op.char_id for op in p1_ops}
    p2_ops = _ranked_drone(exclude_p2 | both_01)[:num_pp]
    return (_to_map(p0_ops), _to_map(p1_ops), _to_map(p2_ops))


def _ensure_single_office_alt(
    pool: list[OwnedOperator],
    exclude_ids: set[str],
    preferred_tag: str = "",
) -> tuple[OwnedOperator, ...]:
    off = _discover_office_op(pool, preferred_tag, exclude_ids)
    return off


def _pick_staggered_power_n(
    pool: list[OwnedOperator],
    power_list: list[dict[str, Any]],
    pa_main: dict[str, tuple[OwnedOperator, ...]],
    exclude_by_t: list[set[str]],
    is_immortal_cc: bool,
    max_work: int = 2,
) -> tuple[dict[str, tuple[OwnedOperator, ...]], ...]:
    """Rotate Power Plant operators across N >= 4 periods respecting per-op shift limits."""
    num_shifts = len(exclude_by_t)
    num_pp = len(power_list)
    if num_pp == 0:
        return tuple({} for _ in range(num_shifts))

    def _to_map(ops: list[OwnedOperator]) -> dict[str, tuple[OwnedOperator, ...]]:
        return {
            p_def["id"]: ((ops[i],) if i < len(ops) else ())
            for i, p_def in enumerate(power_list)
        }

    def _ranked_drone(excl: set[str], no_bots: bool = False) -> list[OwnedOperator]:
        return sorted(
            (
                op
                for op in pool
                if op.char_id not in excl and (not no_bots or op.name not in OPERATION_PLATFORM_NAMES)
            ),
            key=lambda o: (-_op_drone_score(o), _has_tf_skill(o), -o.rarity, o.name),
        )

    union_excl: set[str] = set().union(*exclude_by_t) if exclude_by_t else set()
    main_ops = [op for p_def in power_list for op in pa_main.get(p_def["id"], ())]
    eff_max_work = max(1, min(max_work, num_shifts - 1))

    if is_immortal_cc:
        needed = max(num_pp, int(math.ceil(num_pp * num_shifts / eff_max_work)))
        drone_pool = _ranked_drone(union_excl)
        if len(drone_pool) < num_pp:
            drone_pool = _ranked_drone(set())
        if len(drone_pool) >= needed and num_pp >= 1:
            ring = drone_pool[:needed]
            return tuple(
                _to_map([ring[(t * num_pp + i) % needed] for i in range(num_pp)])
                for t in range(num_shifts)
            )
        base_ops = drone_pool[:num_pp]
        return tuple(
            _to_map(base_ops if t < eff_max_work else []) for t in range(num_shifts)
        )

    use_cnt: dict[str, int] = {}
    out_maps: list[dict[str, tuple[OwnedOperator, ...]]] = []
    lancet = next((op for op in main_ops if op.name == "Lancet-2"), None)
    greyy = next((op for op in pool if op.name == "Greyy the Lightningbearer"), None)
    non_bot_pool = _ranked_drone(union_excl, no_bots=True)
    if len(non_bot_pool) < num_pp * 2:
        non_bot_pool = _ranked_drone(set(), no_bots=True)

    for t in range(num_shifts):
        picked: list[OwnedOperator] = []
        used_t: set[str] = set()
        if (
            lancet is not None
            and lancet.char_id not in exclude_by_t[t]
            and use_cnt.get(lancet.char_id, 0) < eff_max_work
        ):
            picked.append(lancet)
            used_t.add(lancet.char_id)
            use_cnt[lancet.char_id] = use_cnt.get(lancet.char_id, 0) + 1
        elif (
            greyy is not None
            and greyy.char_id not in exclude_by_t[t]
            and use_cnt.get(greyy.char_id, 0) < eff_max_work
        ):
            picked.append(greyy)
            used_t.add(greyy.char_id)
            use_cnt[greyy.char_id] = use_cnt.get(greyy.char_id, 0) + 1

        for cand in non_bot_pool:
            if len(picked) >= num_pp:
                break
            if cand.char_id in exclude_by_t[t] or cand.char_id in used_t:
                continue
            if use_cnt.get(cand.char_id, 0) >= eff_max_work:
                continue
            picked.append(cand)
            used_t.add(cand.char_id)
            use_cnt[cand.char_id] = use_cnt.get(cand.char_id, 0) + 1
        out_maps.append(_to_map(picked[:num_pp]))
    return tuple(out_maps)


def _backfill_cyclic_free_support(
    full_shifts: list[dict[str, tuple[OwnedOperator, ...]]],
    triple: tuple[CCPowerRegime, ...],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    *,
    shift_hours: float,
    drone_lmd_value: float,
    extra_pinned_by_t: list[set[str]] | None = None,
) -> list[dict[str, tuple[OwnedOperator, ...]]]:
    """Deterministically fill open Power, Office, and Reception slots when 10-cycle safe and strictly improving."""
    facs = config["facilities"]
    power_list = facs.get("power_plants", [])
    office_def = facs.get("office")
    rec_def = facs.get("reception")
    dorm_defs = facs.get("dormitories", [])
    dorm_ids = {d["id"] for d in dorm_defs}
    n_shifts = len(full_shifts)

    cur_shifts = [dict(s) for s in full_shifts]
    cur_ev = evaluate_full_cyclic_schedule(
        cur_shifts,
        shift_hours=shift_hours,
        config=config,
        drone_lmd_value=drone_lmd_value,
        sim_cycles=10,
    )
    if not cur_ev.steady_state_feasible:
        return full_shifts

    pinned_by_t = [
        {op.char_id for ops in triple[t].dorm_token_ops.values() for op in ops}
        | (extra_pinned_by_t[t] if extra_pinned_by_t and t < len(extra_pinned_by_t) else set())
        for t in range(n_shifts)
    ]

    def _remove_from_dorms(shift_map: dict[str, tuple[OwnedOperator, ...]], cid: str) -> None:
        for d_def in dorm_defs:
            did = d_def["id"]
            ops = shift_map.get(did, ())
            if any(o.char_id == cid for o in ops):
                shift_map[did] = tuple(o for o in ops if o.char_id != cid)

    def _try_place_with_rest(
        base_shifts: list[dict[str, tuple[OwnedOperator, ...]]],
        room_id: str,
        new_ops: tuple[OwnedOperator, ...],
        work_t: int,
    ) -> tuple[list[dict[str, tuple[OwnedOperator, ...]]], Any] | None:
        trial = [dict(s) for s in base_shifts]
        old_ops = trial[work_t].get(room_id, ())
        old_ids = {o.char_id for o in old_ops}
        added_ops = [o for o in new_ops if o.char_id not in old_ids]
        if not added_ops:
            return None

        # Verify added_ops aren't already working in another room in shift work_t or pinned in Dorm
        working_other_t = {
            o.char_id
            for fid, ops in trial[work_t].items()
            if fid not in dorm_ids and fid != room_id
            for o in ops
        }
        for op in added_ops:
            if op.char_id in working_other_t or op.char_id in pinned_by_t[work_t]:
                return None

        trial[work_t][room_id] = new_ops
        for op in added_ops:
            _remove_from_dorms(trial[work_t], op.char_id)

        all_working_ids = {
            o.char_id
            for s in trial
            for fid, ops in s.items()
            if fid not in dorm_ids
            for o in ops
        }

        # Ensure every added op has at least one Dorm rest shift (swapping out idle fillers if needed)
        for op in added_ops:
            cid = op.char_id
            already_resting = any(
                cid == d_op.char_id
                for t2 in range(n_shifts)
                if t2 != work_t
                for d_id in dorm_ids
                for d_op in trial[t2].get(d_id, ())
            )
            if already_resting:
                continue
            placed = False
            for t_rest in range(n_shifts):
                if t_rest == work_t:
                    continue
                working_t_rest = {
                    o.char_id for fid, ops in trial[t_rest].items() if fid not in dorm_ids for o in ops
                }
                if cid in working_t_rest:
                    continue
                # 1. Empty Dorm slot
                for d_def in dorm_defs:
                    did = d_def["id"]
                    d_ops = trial[t_rest].get(did, ())
                    if len(d_ops) < int(d_def["max_operators"]):
                        trial[t_rest][did] = d_ops + (op,)
                        placed = True
                        break
                if placed:
                    break
                # 2. Swap out a non-draining idle filler (not working in ANY shift, not pinned)
                for d_def in dorm_defs:
                    did = d_def["id"]
                    d_ops = list(trial[t_rest].get(did, ()))
                    for idx, d_op in enumerate(d_ops):
                        if d_op.char_id not in all_working_ids and d_op.char_id not in pinned_by_t[t_rest]:
                            d_ops[idx] = op
                            trial[t_rest][did] = tuple(d_ops)
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            if not placed:
                return None

        ev_try = evaluate_full_cyclic_schedule(
            trial,
            shift_hours=shift_hours,
            config=config,
            drone_lmd_value=drone_lmd_value,
            sim_cycles=10,
        )
        if not ev_try.steady_state_feasible:
            return None
        return (trial, ev_try)

    def _eligible_ops_for_shift(t: int, room_id: str, skill_room: str) -> list[OwnedOperator]:
        working_t = {
            o.char_id
            for fid, ops in cur_shifts[t].items()
            if fid not in dorm_ids and fid != room_id
            for o in ops
        }
        return [
            op
            for op in owned_ops
            if op.char_id not in working_t
            and op.char_id not in pinned_by_t[t]
            and op.skills_for_room(skill_room)
        ]

    for t in range(n_shifts):
        base_ctx_t = build_full_base_context(cur_shifts[t], config, duration_hours=shift_hours)

        # 1. Fill any empty Power Plant slots
        has_greyy_t = any(
            o.name == "Greyy the Lightningbearer"
            for p_def in power_list
            for o in cur_shifts[t].get(p_def["id"], ())
        )
        for p_def in power_list:
            pid = p_def["id"]
            if cur_shifts[t].get(pid, ()):
                continue
            p_cands: list[tuple[float, float, str, OwnedOperator]] = []
            for op in _eligible_ops_for_shift(t, pid, "POWER"):
                if op.name in ("Lancet-2", "Greyy the Lightningbearer"):
                    continue
                if has_greyy_t and op.name in OPERATION_PLATFORM_NAMES:
                    continue
                eff_pct, drain = _eval_power_op_score(op, p_def, base_ctx_t, config, duration_hours=shift_hours)
                if eff_pct > 1e-6:
                    p_cands.append((-eff_pct, drain, op.name, op))
            p_cands.sort()
            best_trial: list[dict[str, tuple[OwnedOperator, ...]]] | None = None
            best_ev = cur_ev
            for _, _, _, op in p_cands[:12]:
                res = _try_place_with_rest(cur_shifts, pid, (op,), t)
                if res is not None and _schedule_rank_key(res[1]) > _schedule_rank_key(best_ev):
                    best_trial, best_ev = res
            if best_trial is not None:
                cur_shifts = best_trial
                cur_ev = best_ev
                base_ctx_t = build_full_base_context(cur_shifts[t], config, duration_hours=shift_hours)

        # 2. Fill empty HR Office slot
        if office_def:
            oid = office_def["id"]
            if not cur_shifts[t].get(oid, ()):
                o_cands: list[tuple[float, float, str, OwnedOperator]] = []
                for op in _eligible_ops_for_shift(t, oid, "HIRE"):
                    ev_o = evaluate_office(office_def, (op,), base_ctx_t, config)
                    if ev_o.efficiency_pct > 1e-6:
                        o_cands.append((-ev_o.efficiency_pct, ev_o.max_drain_per_hour, op.name, op))
                o_cands.sort()
                best_trial = None
                best_ev = cur_ev
                for _, _, _, op in o_cands[:12]:
                    res = _try_place_with_rest(cur_shifts, oid, (op,), t)
                    if res is not None and _schedule_rank_key(res[1]) > _schedule_rank_key(best_ev):
                        best_trial, best_ev = res
                if best_trial is not None:
                    cur_shifts = best_trial
                    cur_ev = best_ev
                    base_ctx_t = build_full_base_context(cur_shifts[t], config, duration_hours=shift_hours)

        # 3. Fill empty or partial Reception Room slot
        if rec_def:
            rid = rec_def["id"]
            rec_slots = int(rec_def["max_operators"])
            cur_rec = cur_shifts[t].get(rid, ())
            if len(cur_rec) < rec_slots:
                avail_rec = _eligible_ops_for_shift(t, rid, "MEETING")
                if not cur_rec:
                    solo_r: list[tuple[float, float, OwnedOperator]] = []
                    for op in avail_rec:
                        ev_r = evaluate_reception(rec_def, (op,), base_ctx_t, config, duration_hours=shift_hours)
                        solo_r.append((ev_r.efficiency_pct, ev_r.max_drain_per_hour, op))
                    solo_r.sort(key=lambda x: (-x[0], x[1], x[2].name))
                    top_m = [x[2] for x in solo_r[:8]]
                    raw_teams: list[tuple[OwnedOperator, ...]] = [(op,) for op in top_m]
                    if rec_slots >= 2:
                        for a, b in combinations(top_m, 2):
                            raw_teams.append((a, b))
                        for a, b in _reception_synergy_pairs(avail_rec):
                            raw_teams.append((a, b))
                else:
                    cur_r_ids = {o.char_id for o in cur_rec}
                    raw_teams = [
                        cur_rec + (op,)
                        for op in avail_rec
                        if op.char_id not in cur_r_ids
                    ]

                seen_rt: set[frozenset[str]] = set()
                r_cands: list[tuple[float, float, tuple[str, ...], tuple[OwnedOperator, ...]]] = []
                for team in raw_teams:
                    if len(team) > rec_slots:
                        continue
                    sig = frozenset(o.char_id for o in team)
                    if sig in seen_rt:
                        continue
                    seen_rt.add(sig)
                    ev_r = evaluate_reception(rec_def, team, base_ctx_t, config, duration_hours=shift_hours)
                    if ev_r.efficiency_pct > 1e-6:
                        r_cands.append((-ev_r.efficiency_pct, ev_r.max_drain_per_hour, tuple(sorted(o.name for o in team)), team))
                r_cands.sort()
                best_trial = None
                best_ev = cur_ev
                for _, _, _, team in r_cands[:16]:
                    res = _try_place_with_rest(cur_shifts, rid, team, t)
                    if res is not None and _schedule_rank_key(res[1]) > _schedule_rank_key(best_ev):
                        best_trial, best_ev = res
                if best_trial is not None:
                    cur_shifts = best_trial
                    cur_ev = best_ev

    return cur_shifts


def _backfill_cyclic_cc(
    full_shifts: list[dict[str, tuple[OwnedOperator, ...]]],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    *,
    shift_hours: float,
    drone_lmd_value: float,
    triple: tuple[CCPowerRegime, ...] | None = None,
    extra_pinned_by_t: list[set[str]] | None = None,
) -> list[dict[str, tuple[OwnedOperator, ...]]]:
    """Backfill open Control Center slots with spare ops if strictly improving & 10-cycle safe."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    if not cc_def:
        return full_shifts
    cc_id = cc_def["id"]
    cc_slots = int(cc_def["max_operators"])
    dorm_defs = facs.get("dormitories", [])
    dorm_ids = {d["id"] for d in dorm_defs}
    n_shifts = len(full_shifts)
    cur_shifts = [dict(s) for s in full_shifts]
    cur_ev = evaluate_full_cyclic_schedule(
        cur_shifts, shift_hours=shift_hours, config=config, drone_lmd_value=drone_lmd_value, sim_cycles=10
    )
    if not cur_ev.steady_state_feasible:
        return full_shifts

    pinned_by_t = [
        (
            {op.char_id for ops in triple[t].dorm_token_ops.values() for op in ops}
            if triple is not None and t < len(triple)
            else set()
        )
        | (extra_pinned_by_t[t] if extra_pinned_by_t and t < len(extra_pinned_by_t) else set())
        for t in range(n_shifts)
    ]

    def _remove_from_dorms(shift_map: dict[str, tuple[OwnedOperator, ...]], cid: str) -> None:
        for d_def in dorm_defs:
            did = d_def["id"]
            ops = shift_map.get(did, ())
            if any(o.char_id == cid for o in ops):
                shift_map[did] = tuple(o for o in ops if o.char_id != cid)

    def _try_add_cc_with_rest(
        base_shifts: list[dict[str, tuple[OwnedOperator, ...]]],
        work_t: int,
        op: OwnedOperator,
    ) -> tuple[list[dict[str, tuple[OwnedOperator, ...]]], Any] | None:
        trial = [dict(s) for s in base_shifts]
        cid = op.char_id
        trial[work_t][cc_id] = trial[work_t].get(cc_id, ()) + (op,)
        _remove_from_dorms(trial[work_t], cid)

        all_working_ids = {
            o.char_id
            for s in trial
            for fid, ops in s.items()
            if fid not in dorm_ids
            for o in ops
        }
        already_resting = any(
            cid == d_op.char_id
            for t2 in range(n_shifts)
            if t2 != work_t
            for d_id in dorm_ids
            for d_op in trial[t2].get(d_id, ())
        )
        if not already_resting:
            placed = False
            for t_rest in range(n_shifts):
                if t_rest == work_t:
                    continue
                working_t_rest = {
                    o.char_id for fid, ops in trial[t_rest].items() if fid not in dorm_ids for o in ops
                }
                if cid in working_t_rest:
                    continue
                for d_def in dorm_defs:
                    did = d_def["id"]
                    d_ops = trial[t_rest].get(did, ())
                    if len(d_ops) < int(d_def["max_operators"]):
                        trial[t_rest][did] = d_ops + (op,)
                        placed = True
                        break
                if placed:
                    break
                for d_def in dorm_defs:
                    did = d_def["id"]
                    d_ops = list(trial[t_rest].get(did, ()))
                    for idx, d_op in enumerate(d_ops):
                        if d_op.char_id not in all_working_ids and d_op.char_id not in pinned_by_t[t_rest]:
                            d_ops[idx] = op
                            trial[t_rest][did] = tuple(d_ops)
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            if not placed:
                return None

        ev_try = evaluate_full_cyclic_schedule(
            trial,
            shift_hours=shift_hours,
            config=config,
            drone_lmd_value=drone_lmd_value,
            sim_cycles=10,
        )
        if not ev_try.steady_state_feasible:
            return None
        return (trial, ev_try)

    for t in range(n_shifts):
        while len(cur_shifts[t].get(cc_id, ())) < cc_slots:
            working_t = {op.char_id for fid, ops in cur_shifts[t].items() if fid not in dorm_ids for op in ops}
            candidates = sorted(
                (
                    op
                    for op in owned_ops
                    if op.char_id not in working_t
                    and op.char_id not in pinned_by_t[t]
                    and op.skills_for_room("CONTROL")
                ),
                key=lambda o: (-_cc_sec_bonus(o), o.name),
            )
            chosen_trial: list[dict[str, tuple[OwnedOperator, ...]]] | None = None
            chosen_ev = cur_ev
            chosen_sec = -1.0
            base_cc_drain = cur_ev.shifts[t].max_cc_drain_per_hour
            chosen_drain = base_cc_drain
            for op in candidates[:16]:
                res = _try_add_cc_with_rest(cur_shifts, t, op)
                if res is None:
                    continue
                trial, ev_try = res
                rk_try = _schedule_rank_key(ev_try)
                rk_cur = _schedule_rank_key(chosen_ev)
                sec_op = _cc_sec_bonus(op)
                try_drain = ev_try.shifts[t].max_cc_drain_per_hour
                lowers_drain = try_drain < chosen_drain - 1e-6
                if rk_try > rk_cur or (
                    rk_try == rk_cur
                    and (
                        (sec_op > chosen_sec and sec_op > 1e-6)
                        or (lowers_drain and chosen_sec <= 0.0)
                    )
                ):
                    chosen_trial = trial
                    chosen_ev = ev_try
                    chosen_sec = sec_op
                    chosen_drain = try_drain
            if chosen_trial is None:
                break
            cur_shifts = chosen_trial
            cur_ev = chosen_ev
    return cur_shifts


def _estimate_cc_extra_value(
    cc_seed: list[OwnedOperator],
    cand: OwnedOperator,
    config: dict[str, Any],
    power_ops: dict[str, tuple[OwnedOperator, ...]] | None = None,
) -> float:
    """Estimate exact hourly value gain of adding cand to cc_seed for this base layout."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    if not cc_def:
        return 0.0
    cc_id = cc_def["id"]
    econ = config["economics"]
    weights = econ["weights"]
    w_tr = float(weights["trading_lmd"])
    w_gold = float(weights["factory_gold_lmd_equiv"])
    w_exp = float(weights["factory_exp"])
    lmd_per_gold = float(econ["lmd_per_gold_bar"])

    # Exact 0%-efficiency baseline hourly production values for this base's actual rooms/levels
    base_tp_val_hr = 0.0
    for tp in facs["trading_posts"]:
        tp_cfg = econ["trading_post_base"][str(int(tp["level"]))]
        order_probs = {int(k): float(v) for k, v in tp_cfg["order_probs"].items()}
        base_hours = {int(k): float(v) for k, v in tp_cfg["base_hours"].items()}
        exp_lmd = sum(p * bars * lmd_per_gold for bars, p in order_probs.items())
        exp_hr = sum(p * base_hours[bars] for bars, p in order_probs.items())
        if exp_hr > 0:
            base_tp_val_hr += (exp_lmd / exp_hr) * w_tr

    base_gold_val_hr = 0.0
    base_exp_val_hr = 0.0
    gold_base_hr = float(econ["gold_factory_base_bars_per_hour"])
    exp_base_map = econ["exp_factory_base_exp_per_hour"]
    for fac in facs["factories"]:
        if fac.get("product") == "F_GOLD":
            base_gold_val_hr += gold_base_hr * lmd_per_gold * w_gold
        else:
            base_exp_val_hr += float(exp_base_map[str(int(fac["level"]))]) * w_exp

    base_assign: dict[str, tuple[OwnedOperator, ...]] = dict(power_ops or {})
    base_assign[cc_id] = tuple(cc_seed)
    cand_assign = dict(base_assign)
    cand_assign[cc_id] = tuple(cc_seed) + (cand,)

    tok0 = build_full_base_context(base_assign, config, duration_hours=12.0).tokens
    tok1 = build_full_base_context(cand_assign, config, duration_hours=12.0).tokens

    d_tp = tok1.cc_global_tp_eff - tok0.cc_global_tp_eff
    d_fac = tok1.cc_global_fac_eff - tok0.cc_global_fac_eff
    d_gold = tok1.cc_global_gold_eff - tok0.cc_global_gold_eff
    d_kjerag_lim = tok1.cc_kjerag_tp_limit - tok0.cc_kjerag_tp_limit
    d_kjerag_3op = tok1.cc_kjerag_3op_tp_eff - tok0.cc_kjerag_3op_tp_eff
    d_eff_pp = tok1.effective_power_plants - tok0.effective_power_plants
    d_drain = tok1.cc_other_room_drain_mod - tok0.cc_other_room_drain_mod

    return (
        base_tp_val_hr * (d_tp / 100.0)
        + (base_gold_val_hr + base_exp_val_hr) * (d_fac / 100.0)
        + base_gold_val_hr * (d_gold / 100.0)
        + (30.0 if d_kjerag_lim > 0 else 0.0)
        + (15.0 if d_kjerag_3op > 0 else 0.0)
        + 80.0 * max(0, d_eff_pp)
        + (-d_drain * 5.0)
    )


def _is_eunectes_power_bot(op: OwnedOperator) -> bool:
    return any(
        parse_control_skill(sk).special_tag == "eunectes_power_bot"
        or sk.buff_id.startswith("control_pow_bot")
        for sk in op.skills_for_room("CONTROL")
    )


def _build_cyclic_support_schedules(
    reg_main: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float,
    num_shifts: int = 3,
    allow_immortal_cc_reuse: bool = True,
    max_dorm_holders: int | None = None,
    max_alt_variants: int | None = 2,
    flex_cc: bool = False,
) -> list[tuple[CCPowerRegime, ...]]:
    """Build N-period support schedules with atomic CC cores, synced Eunectes/Lancet-2, and rotated Office tokens."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    power_list = facs.get("power_plants", [])
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    dorm_list = facs.get("dormitories", [])
    rec_slots = int(reception_def["max_operators"]) if reception_def else 0
    total_dorm_slots = sum(int(d["max_operators"]) for d in dorm_list)
    total_working_slots = (
        sum(int(f["max_operators"]) for f in facs["trading_posts"])
        + sum(int(f["max_operators"]) for f in facs["factories"])
        + (int(cc_def["max_operators"]) if cc_def else 0)
        + len(power_list)
        + (int(office_def["max_operators"]) if office_def else 0)
        + rec_slots
    )
    assumed_dorm_count = min(total_dorm_slots, max(0, len(owned_ops) - total_working_slots))

    max_morale = float(config["morale"]["max_morale"])
    dorm_rec = float(config["morale"]["dorm_recovery_per_hour"])
    dorm_gain = dorm_rec * shift_hours
    can_3_of_4 = (num_shifts >= 4) and (
        3.0 * 0.75 * shift_hours <= min(max_morale, dorm_gain) + 1e-6
    )
    max_cc_work = 3 if can_3_of_4 else 2
    max_off_work = max_cc_work

    demand = _owned_token_demand(owned_ops)
    all_dorm_holders = _discover_dorm_token_ops(owned_ops, demand=demand)
    holder_cap = assumed_dorm_count if max_dorm_holders is None else min(assumed_dorm_count, max(0, max_dorm_holders))
    active_dorm = all_dorm_holders[:holder_cap] if total_dorm_slots > 0 else []
    active_dorm_ids = {op.char_id for op in active_dorm}

    work_pool = [op for op in owned_ops if op.char_id not in active_dorm_ids]
    is_immortal = allow_immortal_cc_reuse and reg_main.cc_max_drain == 0.0 and len(reg_main.cc_ops) > 0
    has_lancet_owned = any(op.name == "Lancet-2" for op in work_pool)
    has_wild_mane = any(op.name == "Wild Mane" for op in owned_ops)
    is_eun_robot_reg = reg_main.tokens.effective_power_plants > len(power_list)

    # Map each demanded Office token tag to its owned operator in work_pool (for per-shift rotation)
    office_token_ops: dict[str, OwnedOperator] = {}
    if office_def:
        for tag, d_key in _TOKEN_OFFICE_TAG_TO_DEMAND.items():
            if d_key not in demand:
                continue
            cand = next(
                (
                    op
                    for op in work_pool
                    if any(parse_office_skill(sk).special_tag == tag for sk in op.skills_for_room("HIRE"))
                ),
                None,
            )
            if cand is not None:
                office_token_ops[tag] = cand

    cc_slots = int(cc_def["max_operators"]) if cc_def else 0
    cc_main = tuple(op for op in reg_main.cc_ops if op.char_id not in active_dorm_ids)
    main_fixed = _is_fixed_cc_regime(reg_main, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
    core_main = tuple(
        op
        for op in _extract_atomic_cc_core(reg_main, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
        if op.char_id not in active_dorm_ids
    )
    core_main_ids = {op.char_id for op in core_main}
    cc_schedules: list[tuple[tuple[OwnedOperator, ...], ...]] = []

    def _complete_non_flex_schedule(
        raw_by_t: tuple[tuple[OwnedOperator, ...], ...],
        fixed_flags: tuple[bool, ...],
    ) -> tuple[tuple[OwnedOperator, ...], ...]:
        if flex_cc or cc_slots <= 0:
            return raw_by_t
        out = list(raw_by_t)
        use_cnt: dict[str, int] = {}
        for c_t in out:
            for op in c_t:
                use_cnt[op.char_id] = use_cnt.get(op.char_id, 0) + 1
        for t in range(num_shifts):
            if fixed_flags[t] or len(out[t]) >= cc_slots:
                continue
            forb = set(active_dorm_ids) | {cid for cid, cnt in use_cnt.items() if cnt >= max_cc_work}
            # Allow ops already in out[t] so _complete_cc_with_globals keeps the core intact
            forb -= {op.char_id for op in out[t]}
            completed = _complete_cc_with_globals(
                list(out[t]), work_pool, cc_slots, forb, config, power_ops=None
            )
            old_ids = {op.char_id for op in out[t]}
            out[t] = completed
            for op in completed:
                if op.char_id not in old_ids:
                    use_cnt[op.char_id] = use_cnt.get(op.char_id, 0) + 1
        return tuple(out)

    if is_immortal:
        cc_schedules.append(tuple(cc_main for _ in range(num_shifts)))
    else:
        cc_b_forbidden = core_main_ids | active_dorm_ids
        alt_regs = generate_stage2_regimes(
            owned_ops,
            config,
            forbidden_ids=frozenset(cc_b_forbidden),
            reusable_dorm_ops=active_dorm,
            max_regimes=None,
        )

        # Rank Shift B/C CC archetypes strictly by CC-only synergy value (Power is staggered separately)
        def _alt_cc_rank(r: CCPowerRegime) -> tuple[bool, bool, float, float, float]:
            t = r.tokens
            is_unbacked_eun = (not has_lancet_owned) and r.is_eunectes_automation
            has_karlan = (t.cc_kjerag_tp_limit > 0) or (t.cc_kjerag_3op_tp_eff > 0)
            cc_val = (
                (25.0 if t.cc_kjerag_tp_limit > 0 else 0.0)
                + (15.0 if t.cc_kjerag_3op_tp_eff > 0 else 0.0)
                + (-t.cc_other_room_drain_mod * 60.0)
                + t.cc_global_tp_eff
                + t.cc_global_fac_eff * 2.5
                + t.cc_global_gold_eff * 2.0
            )
            return (is_unbacked_eun, not has_karlan, -cc_val, r.cc_max_drain, r.name)

        best_by_cc_sig: dict[tuple[Any, ...], CCPowerRegime] = {}
        for r in alt_regs:
            cc_sig = _cc_only_token_signature(r)
            prev = best_by_cc_sig.get(cc_sig)
            if prev is None:
                best_by_cc_sig[cc_sig] = r
            else:
                r_key = (r.cc_max_drain, _alt_cc_rank(r))
                p_key = (prev.cc_max_drain, _alt_cc_rank(prev))
                if r_key < p_key:
                    best_by_cc_sig[cc_sig] = r
        alt_regs_dedup = sorted(best_by_cc_sig.values(), key=_alt_cc_rank)
        seen_cc_sigs: set[tuple[frozenset[str], ...]] = set()

        def _emit_cc_schedule(
            raw_by_t: tuple[tuple[OwnedOperator, ...], ...],
            fixed_flags: tuple[bool, ...],
        ) -> None:
            completed = _complete_non_flex_schedule(raw_by_t, fixed_flags)
            sig = tuple(frozenset(o.char_id for o in c_t) for c_t in completed)
            if sig not in seen_cc_sigs:
                seen_cc_sigs.add(sig)
                cc_schedules.append(completed)

        main_needs_alt = (2.0 * reg_main.cc_max_drain * shift_hours) > (max_morale + 1e-6)
        for alt_r in alt_regs_dedup:
            if max_alt_variants is not None and len(cc_schedules) >= max(1, max_alt_variants):
                break
            alt_fixed = _is_fixed_cc_regime(alt_r, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
            alt_core = tuple(
                op
                for op in _extract_atomic_cc_core(alt_r, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
                if op.char_id not in active_dorm_ids
                and op.char_id not in core_main_ids
                and (has_lancet_owned or not _is_eunectes_power_bot(op))
            )
            if num_shifts == 3:
                # Pattern A: Overlapping dual-shift alt (when both main & alt cores fit together on Shift 1)
                if (
                    not main_fixed
                    and not alt_fixed
                    and len(alt_core) > 0
                    and len(core_main) + len(alt_core) <= cc_slots
                ):
                    _emit_cc_schedule((core_main, core_main + alt_core, alt_core), (False, False, False))
                    if max_alt_variants is not None and len(cc_schedules) >= max(1, max_alt_variants):
                        break
                # Pattern B: Non-overlapping (main on S0+S1, alt on S2)
                _emit_cc_schedule((core_main, core_main, alt_core), (main_fixed, main_fixed, alt_fixed))
            elif can_3_of_4:
                # 75% CC uptime (3 of 4 shifts): Pattern A overlaps on shift 2; Pattern B gives main S0..S2
                if (
                    not main_fixed
                    and not alt_fixed
                    and len(alt_core) > 0
                    and len(core_main) + len(alt_core) <= cc_slots
                ):
                    raw_a = tuple(
                        (core_main if t < 2 else (core_main + alt_core if t == 2 else alt_core))
                        for t in range(num_shifts)
                    )
                    _emit_cc_schedule(raw_a, tuple(False for _ in range(num_shifts)))
                    if max_alt_variants is not None and len(cc_schedules) >= max(1, max_alt_variants):
                        break
                raw_b = tuple(
                    (core_main if t < num_shifts - 1 else alt_core)
                    for t in range(num_shifts)
                )
                fix_b = tuple(
                    (main_fixed if t < num_shifts - 1 else alt_fixed)
                    for t in range(num_shifts)
                )
                _emit_cc_schedule(raw_b, fix_b)
            else:
                alt_needs_alt = (2.0 * alt_r.cc_max_drain * shift_hours) > (max_morale + 1e-6)
                if main_needs_alt or alt_needs_alt:
                    # Alternating (W,R,W,R) for high-drain CC cores (e.g. 4x12h)
                    raw_alt = tuple(
                        (core_main if (t % 2 == 0) else alt_core)
                        for t in range(num_shifts)
                    )
                    fix_alt = tuple(
                        (main_fixed if (t % 2 == 0) else alt_fixed)
                        for t in range(num_shifts)
                    )
                    _emit_cc_schedule(raw_alt, fix_alt)
                else:
                    # Consecutive blocks (main on first half, alt on second half)
                    half = num_shifts // 2
                    raw_con = tuple(
                        (core_main if t < half else alt_core)
                        for t in range(num_shifts)
                    )
                    fix_con = tuple(
                        (main_fixed if t < half else alt_fixed)
                        for t in range(num_shifts)
                    )
                    _emit_cc_schedule(raw_con, fix_con)

        if not cc_schedules:
            if num_shifts == 3:
                _emit_cc_schedule((core_main, core_main, ()), (main_fixed, main_fixed, False))
            elif can_3_of_4:
                _emit_cc_schedule(
                    tuple((core_main if t < num_shifts - 1 else ()) for t in range(num_shifts)),
                    tuple((main_fixed if t < num_shifts - 1 else False) for t in range(num_shifts)),
                )
            elif main_needs_alt:
                _emit_cc_schedule(
                    tuple((core_main if (t % 2 == 0) else ()) for t in range(num_shifts)),
                    tuple((main_fixed if (t % 2 == 0) else False) for t in range(num_shifts)),
                )
            else:
                half = num_shifts // 2
                _emit_cc_schedule(
                    tuple((core_main if t < half else ()) for t in range(num_shifts)),
                    tuple((main_fixed if t < half else False) for t in range(num_shifts)),
                )

    def _has_pudding_in_cc(cc_ops: tuple[OwnedOperator, ...]) -> bool:
        return any(
            parse_control_skill(sk).special_tag == "pudding_overclock"
            for op in cc_ops
            for sk in op.skills_for_room("CONTROL")
        )

    main_power_bots = [
        op
        for p_def in power_list
        for op in reg_main.power_assignments.get(p_def["id"], ())
        if op.name in OPERATION_PLATFORM_NAMES
    ]
    lancet_op = next((op for op in work_pool if op.name == "Lancet-2"), None)
    greyy_alt_op = next((op for op in work_pool if op.name == "Greyy the Lightningbearer"), None)
    has_greyy_in_main = any(
        op.name == "Greyy the Lightningbearer"
        for ops in reg_main.power_assignments.values()
        for op in ops
    )

    def _keep_token_power_only(
        raw_pa: dict[str, tuple[OwnedOperator, ...]],
        cc_t: tuple[OwnedOperator, ...],
        off_t: tuple[OwnedOperator, ...],
        allow_lancet_t: bool,
    ) -> dict[str, tuple[OwnedOperator, ...]]:
        out: dict[str, tuple[OwnedOperator, ...]] = {}
        has_eun_t = any(_is_eunectes_power_bot(op) for op in cc_t)
        cc_off_ids = {op.char_id for op in cc_t} | {op.char_id for op in off_t}
        for p_def in power_list:
            pid = p_def["id"]
            kept: list[OwnedOperator] = []
            for op in raw_pa.get(pid, ()):
                if op.char_id in cc_off_ids:
                    continue
                if op.name == "Lancet-2":
                    if allow_lancet_t and has_eun_t:
                        kept.append(op)
                elif op.name == "Greyy the Lightningbearer":
                    if not has_eun_t:
                        kept.append(op)
                elif op.name == "'Justice Knight'" and has_wild_mane:
                    kept.append(op)
                elif is_eun_robot_reg and op.name in OPERATION_PLATFORM_NAMES and has_eun_t:
                    kept.append(op)
            out[pid] = tuple(kept)

        # Strictly synchronize Lancet-2 onto shift t whenever Eunectes is in cc_t (and budget allows)
        if allow_lancet_t and has_eun_t and lancet_op is not None and lancet_op.char_id not in cc_off_ids:
            already_has_lancet = any(
                op.char_id == lancet_op.char_id for ops in out.values() for op in ops
            )
            if not already_has_lancet and power_list:
                target_pid = next(
                    (p_def["id"] for p_def in power_list if not out.get(p_def["id"])),
                    power_list[0]["id"],
                )
                out[target_pid] = (lancet_op,)

        # Ensure Greyy alt is kept on a non-Eunectes shift when main used Greyy
        if (
            has_greyy_in_main
            and not has_eun_t
            and greyy_alt_op is not None
            and greyy_alt_op.char_id not in cc_off_ids
            and not any(op.name == "Greyy the Lightningbearer" for ops in out.values() for op in ops)
            and power_list
        ):
            target_pid = next((p_def["id"] for p_def in power_list if not out.get(p_def["id"])), None)
            if target_pid is not None and not any(
                op.name in OPERATION_PLATFORM_NAMES for ops in out.values() for op in ops
            ):
                out[target_pid] = (greyy_alt_op,)

        if (
            _has_pudding_in_cc(cc_t)
            and reg_main.tokens.power_operation_platforms >= 2
            and len(power_list) >= 2
        ):
            has_greyy_out = any(
                op.name == "Greyy the Lightningbearer"
                for ops in out.values()
                for op in ops
            )
            if not has_greyy_out:
                kept_bots = [
                    op
                    for ops in out.values()
                    for op in ops
                    if op.name in OPERATION_PLATFORM_NAMES
                ]
                if len(kept_bots) < 2:
                    excl_ids = cc_off_ids | {op.char_id for ops in out.values() for op in ops}
                    cand_bots: list[OwnedOperator] = []
                    seen_bot_ids: set[str] = set()
                    for op in main_power_bots + [
                        o
                        for o in work_pool
                        if o.name in OPERATION_PLATFORM_NAMES and o.skills_for_room("POWER")
                    ]:
                        if op.char_id in excl_ids or op.char_id in seen_bot_ids:
                            continue
                        cand_bots.append(op)
                        seen_bot_ids.add(op.char_id)
                    bot_idx = 0
                    for p_def in power_list:
                        if len(kept_bots) >= 2 or bot_idx >= len(cand_bots):
                            break
                        pid = p_def["id"]
                        if out.get(pid):
                            continue
                        bot = cand_bots[bot_idx]
                        bot_idx += 1
                        out[pid] = (bot,)
                        kept_bots.append(bot)
        return out

    schedules_out: list[tuple[CCPowerRegime, ...]] = []
    for v_idx, cc_by_t in enumerate(cc_schedules):
        cc_ids_by_t = tuple({op.char_id for op in cc_t} for cc_t in cc_by_t)

        # Unlocked per-shift Office token rotation matching each shift's CC archetype (<= max_off_work shifts/op)
        off_by_t: list[tuple[OwnedOperator, ...]] = [() for _ in range(num_shifts)]
        if office_def and office_token_ops and not reg_main.is_clean_baseline:
            off_used: dict[str, int] = {}
            for t in range(num_shifts):
                has_sui_t = any(
                    parse_control_skill(sk).special_tag in _SUI_CC_TAGS
                    for op in cc_by_t[t]
                    for sk in op.skills_for_room("CONTROL")
                )
                if has_sui_t and "mulberry_wp" in office_token_ops:
                    prim_tag = "mulberry_wp"
                elif (
                    t < num_shifts - 1
                    and reg_main.has_office_tag("bassline_sr")
                    and "bassline_sr" in office_token_ops
                ):
                    prim_tag = "bassline_sr"
                elif "whisperain_pi" in office_token_ops:
                    prim_tag = "whisperain_pi"
                elif "bassline_sr" in office_token_ops:
                    prim_tag = "bassline_sr"
                elif "mulberry_wp" in office_token_ops:
                    prim_tag = "mulberry_wp"
                else:
                    prim_tag = ""
                order: list[str] = []
                if prim_tag:
                    order.append(prim_tag)
                for fb_tag in ("whisperain_pi", "bassline_sr", "mulberry_wp"):
                    if fb_tag != prim_tag and fb_tag in office_token_ops:
                        order.append(fb_tag)
                for tag in order:
                    cand_off = office_token_ops[tag]
                    if off_used.get(cand_off.char_id, 0) >= max_off_work:
                        continue
                    if cand_off.char_id in cc_ids_by_t[t]:
                        continue
                    off_by_t[t] = (cand_off,)
                    off_used[cand_off.char_id] = off_used.get(cand_off.char_id, 0) + 1
                    break
        off_ids_by_t = [{op.char_id for op in off_t} for off_t in off_by_t]

        # Reception: solved directly inside MILP (zero hardcoded Laios/Iana preference)
        rec_by_t: list[tuple[OwnedOperator, ...]] = [() for _ in range(num_shifts)]

        # Power: strictly sync Lancet-2 <-> Eunectes across all shifts (max max_cc_work shifts for Lancet-2)
        p_excl_by_t = [cc_ids_by_t[t] | off_ids_by_t[t] for t in range(num_shifts)]
        if num_shifts == 3:
            raw_pa_by_t = _pick_staggered_power(
                work_pool,
                power_list,
                reg_main.power_assignments,
                p_excl_by_t[0],
                p_excl_by_t[1],
                p_excl_by_t[2],
                is_immortal,
            )
        else:
            raw_pa_by_t = _pick_staggered_power_n(
                work_pool,
                power_list,
                reg_main.power_assignments,
                p_excl_by_t,
                is_immortal,
                max_work=max_cc_work,
            )
        lancet_used = 0
        pa_list: list[dict[str, tuple[OwnedOperator, ...]]] = []
        for t in range(num_shifts):
            raw_pa_t = raw_pa_by_t[t]
            cc_t = cc_by_t[t]
            off_t = off_by_t[t]
            has_eun_t = any(_is_eunectes_power_bot(op) for op in cc_t)
            allow_l = has_eun_t and (lancet_used < max_cc_work)
            pa_t = _keep_token_power_only(raw_pa_t, cc_t, off_t, allow_lancet_t=allow_l)
            if any(op.name == "Lancet-2" for ops in pa_t.values() for op in ops):
                lancet_used += 1
            pa_list.append(pa_t)

        tag_suffix = "" if v_idx == 0 else f"_v{v_idx}"
        regs: list[CCPowerRegime] = []
        for t in range(num_shifts):
            regs.append(
                _evaluate_stage2_regime(
                    f"{reg_main.name}{tag_suffix}_c{t}",
                    cc_by_t[t],
                    pa_list[t],
                    off_by_t[t],
                    rec_by_t[t],
                    active_dorm,
                    assumed_dorm_count,
                    config,
                    duration_hours=shift_hours,
                )
            )

        is_flex_by_t = [
            flex_cc
            and cc_def is not None
            and (not _is_fixed_cc_regime(regs[t], allow_immortal_cc_reuse=allow_immortal_cc_reuse))
            and len(regs[t].cc_ops) < cc_slots
            for t in range(num_shifts)
        ]

        # Check whether any fixed support op burns too much morale for its assigned periods
        # (using effective full cc_slots innate drain on Flex CC shifts)
        s_drains = [
            _compute_regime_support_drains(
                regs[t], config, shift_hours, effective_cc_count=(cc_slots if is_flex_by_t[t] else None)
            )
            for t in range(num_shifts)
        ]
        all_sids = {cid for sd in s_drains for cid in sd}
        overloaded_by_t: list[set[str]] = [set() for _ in range(num_shifts)]
        for cid in all_sids:
            if num_shifts == 3:
                worked_t = [t for t in range(3) if cid in s_drains[t]]
                total_burn = sum(shift_hours * s_drains[t][cid] for t in worked_t)
                rest_periods = 3 - len(worked_t)
                if total_burn > max_morale + 1e-6 or total_burn > rest_periods * dorm_gain + 1e-6:
                    if len(worked_t) >= 2:
                        overloaded_by_t[worked_t[-1]].add(cid)
                    elif worked_t:
                        overloaded_by_t[worked_t[0]].add(cid)
            else:
                shift_burns: list[float | None] = [
                    (shift_hours * s_drains[t][cid] if cid in s_drains[t] else None)
                    for t in range(num_shifts)
                ]
                while not _is_support_op_morale_feasible(shift_burns, dorm_gain, max_morale):
                    worked_t = [t for t in range(num_shifts) if shift_burns[t] is not None]
                    if not worked_t:
                        break
                    worked_set = set(worked_t)
                    drop_t = worked_t[-1]
                    best_run_len = -1
                    for tw in worked_t:
                        run_len = 1
                        cur = tw
                        while ((cur - 1) % num_shifts) in worked_set and run_len < num_shifts:
                            run_len += 1
                            cur = (cur - 1) % num_shifts
                        if run_len > best_run_len:
                            best_run_len = run_len
                            drop_t = tw
                    overloaded_by_t[drop_t].add(cid)
                    shift_burns[drop_t] = None

        for t in range(num_shifts):
            drop_ids = overloaded_by_t[t]
            if not drop_ids:
                continue
            rt = regs[t]
            new_cc = tuple(op for op in rt.cc_ops if op.char_id not in drop_ids)
            new_pa = {
                pid: tuple(op for op in ops if op.char_id not in drop_ids)
                for pid, ops in rt.power_assignments.items()
            }
            # Keep Eunectes <-> Lancet-2 strictly coupled if either was dropped
            still_has_eun = any(_is_eunectes_power_bot(op) for op in new_cc)
            still_has_lancet = any(op.name == "Lancet-2" for ops in new_pa.values() for op in ops)
            if still_has_lancet and not still_has_eun:
                new_pa = {
                    pid: tuple(op for op in ops if op.name != "Lancet-2")
                    for pid, ops in new_pa.items()
                }
            elif still_has_eun and not still_has_lancet:
                new_cc = tuple(op for op in new_cc if not _is_eunectes_power_bot(op))
            new_off = tuple(op for op in rt.office_ops if op.char_id not in drop_ids)
            new_rec = tuple(op for op in rt.reception_ops if op.char_id not in drop_ids)
            regs[t] = _evaluate_stage2_regime(
                rt.name,
                new_cc,
                new_pa,
                new_off,
                new_rec,
                active_dorm,
                assumed_dorm_count,
                config,
                duration_hours=shift_hours,
            )
            is_flex_by_t[t] = (
                flex_cc
                and cc_def is not None
                and (not _is_fixed_cc_regime(regs[t], allow_immortal_cc_reuse=allow_immortal_cc_reuse))
                and len(regs[t].cc_ops) < cc_slots
            )
            s_drains[t] = _compute_regime_support_drains(
                regs[t], config, shift_hours, effective_cc_count=(cc_slots if is_flex_by_t[t] else None)
            )

            # Re-pad dropped Control Center slot(s) on NON-flex shifts before MILP
            if (not is_flex_by_t[t]) and cc_def and len(new_cc) < cc_slots:
                has_lancet_t = any(
                    op.name == "Lancet-2" for ops in new_pa.values() for op in ops
                )
                max_one_shift_drain = min(max_morale, (num_shifts - 1) * dorm_gain) / shift_hours
                forbidden_pad = (
                    active_dorm_ids
                    | drop_ids
                    | {op.char_id for op in new_cc}
                    | {op.char_id for ops in new_pa.values() for op in ops}
                    | {op.char_id for op in new_off}
                    | {op.char_id for op in new_rec}
                )
                pad_scored: list[tuple[float, float, int, str, OwnedOperator]] = []
                for op in work_pool:
                    if op.char_id in forbidden_pad or _has_tf_skill(op):
                        continue
                    if not op.skills_for_room("CONTROL"):
                        continue
                    if op.name == "Eunectes" and not has_lancet_t:
                        continue
                    worked_other_cc = sum(
                        1
                        for t2 in range(num_shifts)
                        if t2 != t and op.char_id in {o.char_id for o in regs[t2].cc_ops}
                    )
                    if worked_other_cc >= max_cc_work:
                        continue
                    worked_other_all = sum(
                        1 for t2 in range(num_shifts) if t2 != t and op.char_id in s_drains[t2]
                    )
                    if worked_other_all >= max_cc_work:
                        continue
                    est_val = _estimate_cc_extra_value(list(new_cc), op, config, power_ops=new_pa)
                    pad_scored.append((-est_val, -_cc_sec_bonus(op), worked_other_all, op.name, op))
                pad_scored.sort()

                for _, _, _, _, cand in pad_scored:
                    if len(new_cc) >= cc_slots:
                        break
                    trial_cc = new_cc + (cand,)
                    trial_reg = _evaluate_stage2_regime(
                        rt.name,
                        trial_cc,
                        new_pa,
                        new_off,
                        new_rec,
                        active_dorm,
                        assumed_dorm_count,
                        config,
                        duration_hours=shift_hours,
                    )
                    sd_try = _compute_regime_support_drains(trial_reg, config, shift_hours)
                    cand_d = sd_try.get(cand.char_id, 0.0)
                    if cand_d > max_one_shift_drain + 1e-6:
                        continue
                    trial_sd = [sd_try if i == t else s_drains[i] for i in range(num_shifts)]
                    morale_ok = True
                    for cid_chk in {cid for sd in trial_sd for cid in sd}:
                        if num_shifts == 3:
                            wt = [i for i in range(3) if cid_chk in trial_sd[i]]
                            burn = sum(shift_hours * trial_sd[i][cid_chk] for i in wt)
                            rest_p = 3 - len(wt)
                            if burn > max_morale + 1e-6 or burn > rest_p * dorm_gain + 1e-6:
                                morale_ok = False
                                break
                        else:
                            s_burns_chk: list[float | None] = [
                                (shift_hours * trial_sd[i][cid_chk] if cid_chk in trial_sd[i] else None)
                                for i in range(num_shifts)
                            ]
                            if not _is_support_op_morale_feasible(s_burns_chk, dorm_gain, max_morale):
                                morale_ok = False
                                break
                    if not morale_ok:
                        continue
                    new_cc = trial_cc
                    regs[t] = trial_reg
                    s_drains[t] = sd_try
                    forbidden_pad.add(cand.char_id)

        # Pass-2 carry-over morale for consecutive support shifts (e.g., Dusk/Ling 12-morale threshold)
        if num_shifts == 3:
            for t in range(3):
                prev_t = (t - 1) % 3
                start_m_t: dict[str, float] = {}
                for cid in s_drains[t]:
                    if cid in s_drains[prev_t]:
                        d_prev = s_drains[prev_t][cid]
                        if d_prev > 1e-9:
                            start_m_t[cid] = max(0.0, max_morale - shift_hours * d_prev)
                if start_m_t:
                    rt = regs[t]
                    regs[t] = _evaluate_stage2_regime(
                        rt.name,
                        rt.cc_ops,
                        rt.power_assignments,
                        rt.office_ops,
                        rt.reception_ops,
                        active_dorm,
                        assumed_dorm_count,
                        config,
                        duration_hours=shift_hours,
                        op_start_morale=start_m_t,
                    )
                if is_flex_by_t[t] and cc_def is not None:
                    # Match full cc_slots innate drain so team generation & op_drains match final packed CC
                    regs[t] = replace(
                        regs[t],
                        tokens=replace(regs[t].tokens, cc_innate_drain_mod=-0.05 * cc_slots),
                    )
        else:
            starts_by_cid: dict[str, list[float]] = {}
            for cid in {cid for sd in s_drains for cid in sd}:
                s_burns_c: list[float | None] = [
                    (shift_hours * s_drains[i][cid] if cid in s_drains[i] else None)
                    for i in range(num_shifts)
                ]
                st = _compute_support_steady_start_morale(s_burns_c, dorm_gain, max_morale)
                if st is not None:
                    starts_by_cid[cid] = st
            for t in range(num_shifts):
                start_m_t = {
                    cid: starts_by_cid[cid][t]
                    for cid in s_drains[t]
                    if cid in starts_by_cid and starts_by_cid[cid][t] < max_morale - 1e-6
                }
                if start_m_t:
                    rt = regs[t]
                    regs[t] = _evaluate_stage2_regime(
                        rt.name,
                        rt.cc_ops,
                        rt.power_assignments,
                        rt.office_ops,
                        rt.reception_ops,
                        active_dorm,
                        assumed_dorm_count,
                        config,
                        duration_hours=shift_hours,
                        op_start_morale=start_m_t,
                    )
                if is_flex_by_t[t] and cc_def is not None:
                    regs[t] = replace(
                        regs[t],
                        tokens=replace(regs[t].tokens, cc_innate_drain_mod=-0.05 * cc_slots),
                    )

        schedules_out.append(tuple(regs))

    return schedules_out


def _build_cyclic_support_triples(
    reg_main: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float,
    allow_immortal_cc_reuse: bool = True,
    max_dorm_holders: int | None = None,
    max_alt_variants: int | None = 2,
    flex_cc: bool = False,
) -> list[tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime]]:
    """Build 3-period support triples (backward-compatible wrapper around _build_cyclic_support_schedules)."""
    return _build_cyclic_support_schedules(
        reg_main,
        owned_ops,
        config,
        shift_hours=shift_hours,
        num_shifts=3,
        allow_immortal_cc_reuse=allow_immortal_cc_reuse,
        max_dorm_holders=max_dorm_holders,
        max_alt_variants=max_alt_variants,
        flex_cc=flex_cc,
    )  # type: ignore[return-value]


def _build_cyclic_support_triple(
    reg_main: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float,
    allow_immortal_cc_reuse: bool = True,
    max_dorm_holders: int | None = None,
) -> tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime]:
    """Build a single 3-period support triple (reg_0, reg_1, reg_2) with valid staggered rest."""
    return _build_cyclic_support_triples(
        reg_main,
        owned_ops,
        config,
        shift_hours=shift_hours,
        allow_immortal_cc_reuse=allow_immortal_cc_reuse,
        max_dorm_holders=max_dorm_holders,
        max_alt_variants=1,
    )[0]


def _add_flex_cc_production_terms(
    solver: Any,
    shift_tag: str,
    cc_vars: list[tuple[FlexCCCand, Any]],
    rvars: dict[str, list[tuple[TeamCandidate, Any]]],
    tpl_by_key: dict[str, RoomTemplate],
    reg_t: CCPowerRegime,
    config: dict[str, Any],
    shift_hours: float,
    sw: float,
    gold_acc: BalancedGoldAccumulator,
    gold_prod_terms: list[Any],
    gold_lmd_eq_terms: list[Any],
    exp_terms: list[Any],
    sec_terms: list[Any],
) -> None:
    """Add exact linear global TP (+7%), global Factory (+2%/+3%), and Sakiko Gold (+1%) Flex CC terms."""
    if not cc_vars:
        return
    facs = config["facilities"]
    econ = config["economics"]
    lmd_per_gold = float(econ["lmd_per_gold_bar"])
    gold_base_hr = float(econ["gold_factory_base_bars_per_hour"])
    exp_base_map = econ["exp_factory_base_exp_per_hour"]
    num_tps = max(1, len(facs.get("trading_posts", [])))
    num_gold_facs = max(1, sum(1 for f in facs.get("factories", []) if f.get("product") == "F_GOLD"))
    clean_ctx = _clean_full_base_context(
        config,
        reg_t.tokens,
        regime_elite_facs=reg_t.regime_elite_facs,
        regime_sui_facs=reg_t.regime_sui_facs,
    )

    # Secondary CC tie-break
    for fc, v in cc_vars:
        sec_terms.append((sw * (0.002 * fc.sec_bonus + 0.0005)) * v)

    # 1. Global TP +7% (exact boolean OR + ratio-bucketed McCormick bounds into gold_acc)
    if reg_t.tokens.cc_global_tp_eff < 7.0 - 1e-6:
        tp7_vars = [v for fc, v in cc_vars if fc.global_tp_eff >= 7.0 - 1e-6]
        if tp7_vars:
            y_gtp = solver.BoolVar(f"{shift_tag}_y_gtp")
            solver.Add(y_gtp <= solver.Sum(tp7_vars))
            for v in tp7_vars:
                solver.Add(y_gtp >= v)
            buckets: dict[tuple[float, float], list[Any]] = {}
            for k, pairs in rvars.items():
                facility = tpl_by_key[k].representative
                if facility["room_type"] != "TRADING":
                    continue
                for tc, x in pairs:
                    if tc.lmd_per_hour <= 1e-9 and tc.gold_cons_per_hour <= 1e-9:
                        continue
                    has_jaye = any(
                        sk.buff_id in ("trade_ord_spd_diff[000]", "trade_ord_limit_count[000]")
                        for op in tc.operators
                        for sk in op.trading_skills
                    )
                    if not has_jaye:
                        dlmd = 1.4 * tc.drone_lmd_per_drone
                        dgc = 1.4 * tc.drone_gold_per_drone
                    else:
                        local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                        ev0 = evaluate_trading_post(
                            facility, tc.operators, local_ctx, config,
                            duration_hours=shift_hours, cap_window_hours=shift_hours,
                        )
                        tok1 = replace(local_ctx.tokens, cc_global_tp_eff=7.0)
                        ev1 = evaluate_trading_post(
                            facility, tc.operators, replace(local_ctx, tokens=tok1), config,
                            duration_hours=shift_hours, cap_window_hours=shift_hours,
                        )
                        dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                        dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                    if dlmd > 1e-6 or dgc > 1e-6:
                        key_b = (round(dlmd, 4), round(dgc, 5))
                        buckets.setdefault(key_b, []).append(x)
            bal_gold = uses_balanced_gold(config)
            for b_idx, ((dlmd_b, dgc_b), b_vars) in enumerate(buckets.items()):
                s_b = solver.Sum(b_vars)
                ub_b = float(num_tps)
                u_b = solver.NumVar(0.0, ub_b, f"{shift_tag}_gtp_u_{b_idx}")
                solver.Add(u_b <= ub_b * y_gtp)
                solver.Add(u_b <= s_b)
                if bal_gold:
                    solver.Add(u_b >= s_b - ub_b * (1.0 - y_gtp))
                gold_acc.add_stream(u_b, sw * dlmd_b, sw * dgc_b)

    # 2. Global Factory +2% / +3% (atomic LGD >= 2 gating with BoolVar y_gfac3)
    base_gfac = reg_t.tokens.cc_global_fac_eff
    if base_gfac < 3.0 - 1e-6:
        core_lgd = sum(1 for o in reg_t.cc_ops if o.group_id == "lgd")
        core_has_lgd_anchor = any(
            parse_control_skill(sk).special_tag == "lgd_global_fac_3"
            for o in reg_t.cc_ops
            for sk in o.skills_for_room("CONTROL")
        )
        lgd_anchor_vars = [v for fc, v in cc_vars if fc.is_lgd_fac3_anchor]
        lgd_flex_vars = [v for fc, v in cc_vars if fc.is_lgd]
        fac2_vars = [v for fc, v in cc_vars if fc.global_fac_eff >= 2.0 - 1e-6]

        y_gfac3: Any | None = None
        if (core_has_lgd_anchor or lgd_anchor_vars) and (core_lgd + len(lgd_flex_vars) >= 2):
            y_gfac3 = solver.BoolVar(f"{shift_tag}_y_gfac3")
            if not core_has_lgd_anchor:
                solver.Add(y_gfac3 <= solver.Sum(lgd_anchor_vars))
            solver.Add(2 * y_gfac3 <= core_lgd + solver.Sum(lgd_flex_vars))

        y_gfac2: Any | None = None
        if base_gfac < 2.0 - 1e-6 and (fac2_vars or y_gfac3 is not None):
            y_gfac2 = solver.NumVar(0.0, 1.0, f"{shift_tag}_y_gfac2")
            g2_rhs_terms: list[Any] = list(fac2_vars)
            if y_gfac3 is not None:
                g2_rhs_terms.append(y_gfac3)
            solver.Add(y_gfac2 <= solver.Sum(g2_rhs_terms))

        if y_gfac2 is not None or y_gfac3 is not None:
            step2 = max(0.0, 2.0 - base_gfac) if y_gfac2 is not None else 0.0
            step3 = max(0.0, 3.0 - max(2.0, base_gfac)) if y_gfac3 is not None else 0.0
            for k, pairs in rvars.items():
                tpl = tpl_by_key[k]
                facility = tpl.representative
                if facility["room_type"] != "MANUFACTURE":
                    continue
                prod = facility.get("product", "F_GOLD")
                lv = int(facility["level"])
                req = float(tpl.required_count)
                if lv >= 2:
                    if prod == "F_GOLD":
                        rate_gp = 0.01 * gold_base_hr * req
                        rate_gl = rate_gp * lmd_per_gold
                        if y_gfac2 is not None and step2 > 0:
                            gold_prod_terms.append((sw * rate_gp * step2) * y_gfac2)
                            gold_lmd_eq_terms.append((sw * rate_gl * step2) * y_gfac2)
                        if y_gfac3 is not None and step3 > 0:
                            gold_prod_terms.append((sw * rate_gp * step3) * y_gfac3)
                            gold_lmd_eq_terms.append((sw * rate_gl * step3) * y_gfac3)
                    else:
                        rate_exp = 0.01 * float(exp_base_map[str(lv)]) * req
                        if y_gfac2 is not None and step2 > 0:
                            exp_terms.append((sw * rate_exp * step2) * y_gfac2)
                        if y_gfac3 is not None and step3 > 0:
                            exp_terms.append((sw * rate_exp * step3) * y_gfac3)
                else:
                    # Lv.1 Factories may hit storage cap within shift_hours: exact per-team deltas
                    b2: dict[tuple[float, float, float], list[Any]] = {}
                    b3: dict[tuple[float, float, float], list[Any]] = {}
                    for tc, x in pairs:
                        local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                        ev0 = evaluate_factory(
                            facility, tc.operators, local_ctx, config,
                            duration_hours=shift_hours, cap_window_hours=shift_hours,
                        )
                        if y_gfac2 is not None and step2 > 0:
                            tok2 = replace(local_ctx.tokens, cc_global_fac_eff=2.0)
                            ev2 = evaluate_factory(
                                facility, tc.operators, replace(local_ctx, tokens=tok2), config,
                                duration_hours=shift_hours, cap_window_hours=shift_hours,
                            )
                            dgp = max(0.0, ev2.gold_produced_per_hour - ev0.gold_produced_per_hour)
                            dgl = max(0.0, ev2.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                            dexp = max(0.0, ev2.exp_per_hour - ev0.exp_per_hour)
                            if dgp > 1e-6 or dgl > 1e-6 or dexp > 1e-6:
                                b2.setdefault((round(dgp, 5), round(dgl, 4), round(dexp, 4)), []).append(x)
                        else:
                            ev2 = ev0
                        if y_gfac3 is not None and step3 > 0:
                            tok3 = replace(local_ctx.tokens, cc_global_fac_eff=3.0)
                            ev3 = evaluate_factory(
                                facility, tc.operators, replace(local_ctx, tokens=tok3), config,
                                duration_hours=shift_hours, cap_window_hours=shift_hours,
                            )
                            dgp3 = max(0.0, ev3.gold_produced_per_hour - ev2.gold_produced_per_hour)
                            dgl3 = max(0.0, ev3.gold_lmd_equiv_per_hour - ev2.gold_lmd_equiv_per_hour)
                            dexp3 = max(0.0, ev3.exp_per_hour - ev2.exp_per_hour)
                            if dgp3 > 1e-6 or dgl3 > 1e-6 or dexp3 > 1e-6:
                                b3.setdefault((round(dgp3, 5), round(dgl3, 4), round(dexp3, 4)), []).append(x)
                    for idx_b, ((dgp, dgl, dexp), bvars) in enumerate(b2.items()):
                        u = solver.NumVar(0.0, req, f"{shift_tag}_gf2_{k}_{idx_b}")
                        solver.Add(u <= req * y_gfac2)
                        solver.Add(u <= solver.Sum(bvars))
                        if dgp > 1e-6:
                            gold_prod_terms.append((sw * dgp) * u)
                        if dgl > 1e-6:
                            gold_lmd_eq_terms.append((sw * dgl) * u)
                        if dexp > 1e-6:
                            exp_terms.append((sw * dexp) * u)
                    for idx_b, ((dgp, dgl, dexp), bvars) in enumerate(b3.items()):
                        u = solver.NumVar(0.0, req, f"{shift_tag}_gf3_{k}_{idx_b}")
                        solver.Add(u <= req * y_gfac3)
                        solver.Add(u <= solver.Sum(bvars))
                        if dgp > 1e-6:
                            gold_prod_terms.append((sw * dgp) * u)
                        if dgl > 1e-6:
                            gold_lmd_eq_terms.append((sw * dgl) * u)
                        if dexp > 1e-6:
                            exp_terms.append((sw * dexp) * u)

    # 3. Global Gold +X% (Sakiko Togawa — non-Automation Gold Factories only)
    for fc, v_sak in cc_vars:
        if fc.global_gold_eff <= 1e-6:
            continue
        sak_buckets: dict[tuple[float, float], list[Any]] = {}
        for k, pairs in rvars.items():
            tpl = tpl_by_key[k]
            facility = tpl.representative
            if facility["room_type"] != "MANUFACTURE" or facility.get("product") != "F_GOLD":
                continue
            lv = int(facility["level"])
            for tc, x in pairs:
                has_auto = any(
                    sk.buff_id.startswith(("manu_prod_spd&power", "manu_prod_spd&manu"))
                    for op in tc.operators
                    for sk in op.factory_skills
                )
                if has_auto:
                    continue
                if lv >= 2:
                    dgp = 0.01 * fc.global_gold_eff * gold_base_hr
                    dgl = dgp * lmd_per_gold
                else:
                    local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                    ev0 = evaluate_factory(
                        facility, tc.operators, local_ctx, config,
                        duration_hours=shift_hours, cap_window_hours=shift_hours,
                    )
                    tok1 = replace(local_ctx.tokens, cc_global_gold_eff=local_ctx.tokens.cc_global_gold_eff + fc.global_gold_eff)
                    ev1 = evaluate_factory(
                        facility, tc.operators, replace(local_ctx, tokens=tok1), config,
                        duration_hours=shift_hours, cap_window_hours=shift_hours,
                    )
                    dgp = max(0.0, ev1.gold_produced_per_hour - ev0.gold_produced_per_hour)
                    dgl = max(0.0, ev1.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                if dgp > 1e-6 or dgl > 1e-6:
                    sak_buckets.setdefault((round(dgp, 5), round(dgl, 4)), []).append(x)
        for idx_b, ((dgp, dgl), bvars) in enumerate(sak_buckets.items()):
            z = solver.NumVar(0.0, float(num_gold_facs), f"{shift_tag}_sak_{fc.op.char_id}_{idx_b}")
            solver.Add(z <= float(num_gold_facs) * v_sak)
            solver.Add(z <= solver.Sum(bvars))
            if dgp > 1e-6:
                gold_prod_terms.append((sw * dgp) * z)
            if dgl > 1e-6:
                gold_lmd_eq_terms.append((sw * dgl) * z)


def _add_dynamic_dorm_token_terms(
    solver: Any,
    shift_tag: str,
    dorm_token_holders: list[OwnedOperator],
    rest_vars: dict[tuple[str, int], Any],
    t: int,
    rvars: dict[str, list[tuple[TeamCandidate, Any]]],
    rec_vars: list[tuple[SupportReceptionCand, Any]],
    tpl_by_key: dict[str, RoomTemplate],
    reg_t: CCPowerRegime,
    config: dict[str, Any],
    shift_hours: float,
    sw: float,
    w_rec: float,
    gold_acc: BalancedGoldAccumulator,
    gold_prod_terms: list[Any],
    gold_lmd_eq_terms: list[Any],
    exp_terms: list[Any],
    sec_terms: list[Any],
) -> None:
    """Couple dynamic per-shift Dorm token holders (Iris, Czerny, Virtuosa, Senshi) to consumers."""
    dorm_list = config["facilities"].get("dormitories", [])
    if not dorm_token_holders or not dorm_list or reg_t.assumed_dorm_count <= 0:
        return
    sorted_dorms = sorted(dorm_list, key=lambda d: (-int(d["level"]), d["id"]))
    top_dorm_level = int(sorted_dorms[0]["level"])
    top_dorm_cap = int(sorted_dorms[0]["max_operators"])
    top_dorm_occ = min(top_dorm_cap, reg_t.assumed_dorm_count)
    if top_dorm_level <= 0 or top_dorm_cap <= 0:
        return

    pi_r_vars: list[Any] = []
    virt_r_var: Any | None = None
    senshi_r_var: Any | None = None
    all_dh_r_vars: list[Any] = []
    for op in dorm_token_holders:
        rv = rest_vars.get((op.char_id, t))
        if rv is None:
            continue
        all_dh_r_vars.append(rv)
        for sk in op.skills_for_room("DORMITORY"):
            tag = parse_dorm_skill(sk).special_tag
            if tag in ("iris_pi", "czerny_pi"):
                pi_r_vars.append(rv)
            elif tag == "virtuosa_sr":
                virt_r_var = rv
            elif tag == "senshi_monster_meal":
                senshi_r_var = rv
    if not all_dh_r_vars:
        return
    # Guarantee all chosen Dorm token holders pack into the single highest-level Dormitory
    if top_dorm_cap < len(all_dh_r_vars):
        solver.Add(solver.Sum(all_dh_r_vars) <= top_dorm_cap)

    max_extra_pi = top_dorm_level * len(pi_r_vars)
    extra_pi_expr = (top_dorm_level * solver.Sum(pi_r_vars)) if pi_r_vars else 0.0
    max_extra_sr = top_dorm_occ if virt_r_var is not None else 0
    extra_sr_expr = (top_dorm_occ * virt_r_var) if virt_r_var is not None else 0.0
    max_extra_pisr = max_extra_pi + max_extra_sr
    extra_pisr_expr = extra_pi_expr + extra_sr_expr
    max_extra_mm = top_dorm_level if senshi_r_var is not None else 0
    extra_mm_expr = (top_dorm_level * senshi_r_var) if senshi_r_var is not None else 0.0

    clean_ctx = _clean_full_base_context(
        config,
        reg_t.tokens,
        regime_elite_facs=reg_t.regime_elite_facs,
        regime_sui_facs=reg_t.regime_sui_facs,
    )
    bal_gold = uses_balanced_gold(config)
    tok_segs = reg_t.tokens.token_segments
    d_idx = 0

    for k, pairs in rvars.items():
        facility = tpl_by_key[k].representative
        rt = facility["room_type"]
        for tc, x in pairs:
            if rt == "MANUFACTURE":
                f_bids = {sk.buff_id for op in tc.operators for sk in op.factory_skills}
                has_ros_e2 = "manu_prod_spd_bd[010]" in f_bids and max_extra_pi > 0
                has_ros_e0 = (not has_ros_e2) and ("manu_prod_spd_bd[000]" in f_bids and max_extra_pi > 0)
                has_marc = "manu_prod_spd_bd[400]" in f_bids and max_extra_mm > 0
                if not (has_ros_e2 or has_ros_e0 or has_marc):
                    continue
                local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                ev0 = evaluate_factory(
                    facility, tc.operators, local_ctx, config,
                    duration_hours=shift_hours, cap_window_hours=shift_hours,
                )
                if has_ros_e2 or has_ros_e0:
                    div = 1 if has_ros_e2 else 2
                    tok1 = replace(
                        local_ctx.tokens,
                        perception_info=local_ctx.tokens.perception_info + div,
                        token_segments=tuple((w, wp, pi + div) for w, wp, pi in local_ctx.tokens.token_segments),
                    )
                    ev1 = evaluate_factory(
                        facility, tc.operators, replace(local_ctx, tokens=tok1), config,
                        duration_hours=shift_hours, cap_window_hours=shift_hours,
                    )
                    dgp = max(0.0, ev1.gold_produced_per_hour - ev0.gold_produced_per_hour)
                    dgl = max(0.0, ev1.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                    dexp = max(0.0, ev1.exp_per_hour - ev0.exp_per_hour)
                    if dgp > 1e-6 or dgl > 1e-6 or dexp > 1e-6:
                        if div == 1:
                            d_idx += 1
                            z = solver.NumVar(0.0, float(max_extra_pi), f"{shift_tag}_dt_re2_{d_idx}")
                            solver.Add(z <= float(max_extra_pi) * x)
                            solver.Add(z <= extra_pi_expr)
                            if dgp > 1e-6:
                                gold_prod_terms.append((sw * dgp) * z)
                            if dgl > 1e-6:
                                gold_lmd_eq_terms.append((sw * dgl) * z)
                            if dexp > 1e-6:
                                exp_terms.append((sw * dexp) * z)
                        elif not tok_segs:
                            rem_pi = local_ctx.tokens.perception_info % 2
                            max_q = (max_extra_pi + rem_pi) // 2
                            d_idx += 1
                            q = solver.IntVar(0, max_q, f"{shift_tag}_dt_re0_{d_idx}")
                            solver.Add(q <= max_q * x)
                            solver.Add(2 * q <= extra_pi_expr + rem_pi)
                            if dgp > 1e-6:
                                gold_prod_terms.append((sw * dgp) * q)
                            if dgl > 1e-6:
                                gold_lmd_eq_terms.append((sw * dgl) * q)
                            if dexp > 1e-6:
                                exp_terms.append((sw * dexp) * q)
                        else:
                            for seg_i, (w_seg, _wp_s, pi_s) in enumerate(local_ctx.tokens.token_segments):
                                rem_s = pi_s % 2
                                max_q = (max_extra_pi + rem_s) // 2
                                d_idx += 1
                                q = solver.IntVar(0, max_q, f"{shift_tag}_dt_re0s{seg_i}_{d_idx}")
                                solver.Add(q <= max_q * x)
                                solver.Add(2 * q <= extra_pi_expr + rem_s)
                                if dgp > 1e-6:
                                    gold_prod_terms.append((sw * w_seg * dgp) * q)
                                if dgl > 1e-6:
                                    gold_lmd_eq_terms.append((sw * w_seg * dgl) * q)
                                if dexp > 1e-6:
                                    exp_terms.append((sw * w_seg * dexp) * q)
                if has_marc and senshi_r_var is not None:
                    tok_m = replace(local_ctx.tokens, monster_meal=local_ctx.tokens.monster_meal + max_extra_mm)
                    ev_m = evaluate_factory(
                        facility, tc.operators, replace(local_ctx, tokens=tok_m), config,
                        duration_hours=shift_hours, cap_window_hours=shift_hours,
                    )
                    dgp = max(0.0, ev_m.gold_produced_per_hour - ev0.gold_produced_per_hour)
                    dgl = max(0.0, ev_m.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                    dexp = max(0.0, ev_m.exp_per_hour - ev0.exp_per_hour)
                    if dgp > 1e-6 or dgl > 1e-6 or dexp > 1e-6:
                        d_idx += 1
                        z = solver.NumVar(0.0, 1.0, f"{shift_tag}_dt_mm_{d_idx}")
                        solver.Add(z <= x)
                        solver.Add(z <= senshi_r_var)
                        if dgp > 1e-6:
                            gold_prod_terms.append((sw * dgp) * z)
                        if dgl > 1e-6:
                            gold_lmd_eq_terms.append((sw * dgl) * z)
                        if dexp > 1e-6:
                            exp_terms.append((sw * dexp) * z)
            else:
                t_bids = {sk.buff_id for op in tc.operators for sk in op.trading_skills}
                has_eben_e2 = "trade_ord_spd_bd[010]" in t_bids and max_extra_pisr > 0
                has_eben_e0 = (not has_eben_e2) and ("trade_ord_spd_bd[000]" in t_bids and max_extra_pisr > 0)
                has_chil = "trade_ord_spd_bd[100]" in t_bids and max_extra_mm > 0
                if not (has_eben_e2 or has_eben_e0 or has_chil):
                    continue
                local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                ev0 = evaluate_trading_post(
                    facility, tc.operators, local_ctx, config,
                    duration_hours=shift_hours, cap_window_hours=shift_hours,
                )
                if has_eben_e2 or has_eben_e0:
                    div = 2 if has_eben_e2 else 4
                    tok1 = replace(
                        local_ctx.tokens,
                        soundless_resonance=local_ctx.tokens.soundless_resonance + div,
                    )
                    ev1 = evaluate_trading_post(
                        facility, tc.operators, replace(local_ctx, tokens=tok1), config,
                        duration_hours=shift_hours, cap_window_hours=shift_hours,
                    )
                    dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                    dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                    if dlmd > 1e-6 or dgc > 1e-6:
                        if not tok_segs:
                            rem_d = (local_ctx.tokens.perception_info + local_ctx.tokens.soundless_resonance) % div
                            max_q = (max_extra_pisr + rem_d) // div
                            d_idx += 1
                            q = solver.IntVar(0, max_q, f"{shift_tag}_dt_eb_{d_idx}")
                            solver.Add(q <= max_q * x)
                            solver.Add(div * q <= extra_pisr_expr + rem_d)
                            if bal_gold and dgc > 1e-6:
                                solver.Add(
                                    div * q
                                    >= extra_pisr_expr + rem_d - (div - 1) - float(max_extra_pisr + rem_d) * (1.0 - x)
                                )
                            gold_acc.add_stream(q, sw * dlmd, sw * dgc)
                        else:
                            sr0 = local_ctx.tokens.soundless_resonance
                            for seg_i, (w_seg, _wp_s, pi_s) in enumerate(local_ctx.tokens.token_segments):
                                rem_s = (pi_s + sr0) % div
                                max_q = (max_extra_pisr + rem_s) // div
                                d_idx += 1
                                q = solver.IntVar(0, max_q, f"{shift_tag}_dt_ebs{seg_i}_{d_idx}")
                                solver.Add(q <= max_q * x)
                                solver.Add(div * q <= extra_pisr_expr + rem_s)
                                if bal_gold and dgc > 1e-6:
                                    solver.Add(
                                        div * q
                                        >= extra_pisr_expr + rem_s - (div - 1) - float(max_extra_pisr + rem_s) * (1.0 - x)
                                    )
                                gold_acc.add_stream(q, sw * w_seg * dlmd, sw * w_seg * dgc)
                if has_chil and senshi_r_var is not None:
                    tok_c = replace(local_ctx.tokens, monster_meal=local_ctx.tokens.monster_meal + max_extra_mm)
                    ev_c = evaluate_trading_post(
                        facility, tc.operators, replace(local_ctx, tokens=tok_c), config,
                        duration_hours=shift_hours, cap_window_hours=shift_hours,
                    )
                    dlmd = max(0.0, ev_c.lmd_per_hour - ev0.lmd_per_hour)
                    dgc = max(0.0, ev_c.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                    if dlmd > 1e-6 or dgc > 1e-6:
                        d_idx += 1
                        z = solver.NumVar(0.0, 1.0, f"{shift_tag}_dt_ch_{d_idx}")
                        solver.Add(z <= x)
                        solver.Add(z <= senshi_r_var)
                        if bal_gold and dgc > 1e-6:
                            solver.Add(z >= senshi_r_var - (1.0 - x))
                        gold_acc.add_stream(z, sw * dlmd, sw * dgc)

    # Laios in Reception Room (+2% clue speed per Monster Meal)
    if senshi_r_var is not None and rec_vars:
        for rc, vr in rec_vars:
            if any(
                sk.buff_id == "meet_spd_bd[001]"
                for op in rc.ops
                for sk in op.skills_for_room("MEETING")
            ):
                d_idx += 1
                z = solver.NumVar(0.0, 1.0, f"{shift_tag}_dt_laios_{d_idx}")
                solver.Add(z <= vr)
                solver.Add(z <= senshi_r_var)
                sec_terms.append((sw * w_rec * 2.0 * top_dorm_level) * z)


def _solve_cyclic_milp_model(
    shift_hours: float,
    templates: list[RoomTemplate],
    teams_by_t: list[dict[str, list[TeamCandidate]]],
    extras_by_t: list[dict[str, dict[frozenset[str], Stage2TeamExtras]]],
    op_drains_by_t: list[dict[str, dict[frozenset[str], tuple[float, ...]]]],
    support_drains_by_t: list[dict[str, float]],
    dorm_free_cap_by_t: list[int],
    config: dict[str, Any],
    time_limit_ms: int = 30000,
    free_power_by_t: list[list[SupportPowerCand]] | None = None,
    free_power_slots_by_t: list[list[str]] | None = None,
    free_office_by_t: list[list[SupportOfficeCand]] | None = None,
    free_rec_by_t: list[list[SupportReceptionCand]] | None = None,
    free_cc_by_t: list[list[FlexCCCand]] | None = None,
    free_cc_slots_by_t: list[int] | None = None,
    dorm_token_holders: list[OwnedOperator] | None = None,
    drone_lmd_value: float = 0.0,
    regimes_by_t: list[CCPowerRegime] | None = None,
) -> tuple[
    list[dict[str, tuple[OwnedOperator, ...]]],
    list[set[str]],
    list[dict[str, tuple[OwnedOperator, ...]]],
] | None:
    """Solve 3-period cyclic MILP jointly across TP, Factories, Flex CC, Dorm token holders, and free support."""
    num_shifts = len(teams_by_t)
    tpl_by_key = {t.key: t for t in templates}
    all_fids = [fid for tpl in templates for fid in tpl.facility_ids]
    morale_cfg = config["morale"]
    max_morale = float(morale_cfg["max_morale"])
    dorm_rec = float(morale_cfg["dorm_recovery_per_hour"])
    dorm_gain_per_period = dorm_rec * shift_hours
    cc_def = config["facilities"].get("control_center")
    cc_slots = int(cc_def["max_operators"]) if cc_def else 0
    office_def = config["facilities"].get("office")
    rec_def = config["facilities"].get("reception")

    weights = config["economics"]["weights"]
    w_tr = float(weights["trading_lmd"])
    w_gold = float(weights["factory_gold_lmd_equiv"])
    w_exp = float(weights["factory_exp"])
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])

    solver = _create_milp_solver()
    solver.SetTimeLimit(time_limit_ms)

    vars_by_t: list[dict[str, list[tuple[TeamCandidate, Any]]]] = []
    cc_vars_by_t: list[list[tuple[FlexCCCand, Any]]] = [[] for _ in range(num_shifts)]
    pwr_vars_by_t: list[list[tuple[SupportPowerCand, Any]]] = [[] for _ in range(num_shifts)]
    off_vars_by_t: list[list[tuple[SupportOfficeCand, Any]]] = [[] for _ in range(num_shifts)]
    rec_vars_by_t: list[list[tuple[SupportReceptionCand, Any]]] = [[] for _ in range(num_shifts)]
    flex_cc_active_by_t = [
        bool(
            cc_def
            and regimes_by_t is not None
            and free_cc_slots_by_t
            and free_cc_by_t
            and t < len(free_cc_slots_by_t)
            and free_cc_slots_by_t[t] > 0
            and free_cc_by_t[t]
        )
        for t in range(num_shifts)
    ]
    op_work_vars: dict[tuple[str, int], list[Any]] = {}
    op_drain_terms: dict[tuple[str, int], list[tuple[float, Any]]] = {}
    cid_op_map: dict[str, OwnedOperator] = {}
    all_var_cids: set[str] = set()
    dorm_tok_holder_ids = {op.char_id for op in (dorm_token_holders or [])}
    for op in (dorm_token_holders or []):
        cid_op_map.setdefault(op.char_id, op)

    if regimes_by_t is not None:
        for reg_t in regimes_by_t:
            for op in reg_t.cc_ops:
                cid_op_map.setdefault(op.char_id, op)
            for pops in reg_t.power_assignments.values():
                for op in pops:
                    cid_op_map.setdefault(op.char_id, op)
            for op in reg_t.office_ops:
                cid_op_map.setdefault(op.char_id, op)
            for op in reg_t.reception_ops:
                cid_op_map.setdefault(op.char_id, op)

    for t in range(num_shifts):
        rvars: dict[str, list[tuple[TeamCandidate, Any]]] = {}
        for tpl in templates:
            k = tpl.key
            opts = teams_by_t[t][k]
            if len(opts) < tpl.required_count:
                return None
            drains_map = op_drains_by_t[t][k]
            rlist: list[tuple[TeamCandidate, Any]] = []
            for idx, tc in enumerate(opts):
                v = solver.BoolVar(f"c{t}_{k}_{idx}")
                rlist.append((tc, v))
                op_drains = drains_map.get(tc.op_ids, ())
                for op, d_val in zip(tc.operators, op_drains):
                    cid = op.char_id
                    all_var_cids.add(cid)
                    cid_op_map.setdefault(cid, op)
                    op_work_vars.setdefault((cid, t), []).append(v)
                    op_drain_terms.setdefault((cid, t), []).append((round(d_val * shift_hours, 6), v))
            solver.Add(solver.Sum([v for _, v in rlist]) == tpl.required_count)
            rvars[k] = rlist
        vars_by_t.append(rvars)

        # Flex Control Center slots (exact equality so full cc_slots innate drain holds)
        if flex_cc_active_by_t[t] and free_cc_by_t and free_cc_slots_by_t:
            if len(free_cc_by_t[t]) < free_cc_slots_by_t[t]:
                return None
            c_list: list[tuple[FlexCCCand, Any]] = []
            for idx, fc in enumerate(free_cc_by_t[t]):
                vc = solver.BoolVar(f"cc{t}_{idx}")
                c_list.append((fc, vc))
                cid = fc.op.char_id
                all_var_cids.add(cid)
                cid_op_map.setdefault(cid, fc.op)
                op_work_vars.setdefault((cid, t), []).append(vc)
            solver.Add(solver.Sum([vc for _, vc in c_list]) == free_cc_slots_by_t[t])
            cc_vars_by_t[t] = c_list

        # Free Power Plant slots
        if free_power_by_t and free_power_slots_by_t and free_power_slots_by_t[t] and free_power_by_t[t]:
            p_list: list[tuple[SupportPowerCand, Any]] = []
            for idx, pc in enumerate(free_power_by_t[t]):
                vp = solver.BoolVar(f"p{t}_{idx}")
                p_list.append((pc, vp))
                cid = pc.op.char_id
                all_var_cids.add(cid)
                cid_op_map.setdefault(cid, pc.op)
                op_work_vars.setdefault((cid, t), []).append(vp)
                op_drain_terms.setdefault((cid, t), []).append((round(pc.drain_per_hour * shift_hours, 6), vp))
            solver.Add(solver.Sum([vp for _, vp in p_list]) <= len(free_power_slots_by_t[t]))
            pwr_vars_by_t[t] = p_list

        # Free HR Office slot
        if free_office_by_t and office_def and free_office_by_t[t]:
            o_list: list[tuple[SupportOfficeCand, Any]] = []
            for idx, oc in enumerate(free_office_by_t[t]):
                vo = solver.BoolVar(f"o{t}_{idx}")
                o_list.append((oc, vo))
                cid = oc.op.char_id
                all_var_cids.add(cid)
                cid_op_map.setdefault(cid, oc.op)
                op_work_vars.setdefault((cid, t), []).append(vo)
                op_drain_terms.setdefault((cid, t), []).append((round(oc.drain_per_hour * shift_hours, 6), vo))
            solver.Add(solver.Sum([vo for _, vo in o_list]) <= 1)
            off_vars_by_t[t] = o_list

        # Free Reception Room slot
        if free_rec_by_t and rec_def and free_rec_by_t[t]:
            rc_list: list[tuple[SupportReceptionCand, Any]] = []
            for idx, rc in enumerate(free_rec_by_t[t]):
                vr = solver.BoolVar(f"rc{t}_{idx}")
                rc_list.append((rc, vr))
                for op, d_val in zip(rc.ops, rc.drains_per_hour):
                    cid = op.char_id
                    all_var_cids.add(cid)
                    cid_op_map.setdefault(cid, op)
                    op_work_vars.setdefault((cid, t), []).append(vr)
                    op_drain_terms.setdefault((cid, t), []).append((round(d_val * shift_hours, 6), vr))
            solver.Add(solver.Sum([vr for _, vr in rc_list]) <= 1)
            rec_vars_by_t[t] = rc_list

    all_support_cids = {cid for sd in support_drains_by_t for cid in sd}
    all_cids = all_var_cids | all_support_cids | dorm_tok_holder_ids

    rest_vars: dict[tuple[str, int], Any] = {}
    dorm_usage_by_t: list[list[Any]] = [[] for _ in range(num_shifts)]
    active_cids: list[str] = []

    # Pass 1: create rest variables for all active operators (incl. dynamic Dorm token holders)
    for cid in all_cids:
        fixed_drain_total = sum(support_drains_by_t[t].get(cid, 0.0) * shift_hours for t in range(num_shifts))
        has_prod = any((cid, t) in op_work_vars for t in range(num_shifts))
        if not has_prod and fixed_drain_total <= 1e-9 and cid not in dorm_tok_holder_ids:
            continue
        active_cids.append(cid)
        for t in range(num_shifts):
            w_vars = op_work_vars.get((cid, t), [])
            if cid in support_drains_by_t[t]:
                if w_vars:
                    return None
            else:
                r_var = solver.BoolVar(f"r_{cid}_{t}")
                rest_vars[(cid, t)] = r_var
                dorm_usage_by_t[t].append(r_var)
                if w_vars:
                    solver.Add(solver.Sum(w_vars) + r_var <= 1)

    ah_cids = [
        cid
        for cid, op in cid_op_map.items()
        if op.group_id == "abyssal" and not is_alter_operator(op.char_id)
    ]

    # Precompute exact linear CC morale drain expressions per shift when Flex CC is active
    flex_cc_meta: dict[int, dict[str, Any]] = {}
    for t in range(num_shifts):
        if not flex_cc_active_by_t[t] or regimes_by_t is None:
            continue
        core_cc = regimes_by_t[t].cc_ops
        core_names = {o.name for o in core_cc}
        base_d = 1.0 - 0.05 * cc_slots
        rainbow_cc = sum(1 for o in core_cc if o.team_id == "rainbow")
        kjerag_core = sum(1 for o in core_cc if o.nation_id == "kjerag")
        lda_cc = sum(1 for o in core_cc if o.team_id == "lee")
        lgd_core = sum(1 for o in core_cc if o.group_id == "lgd")
        ursus_cc = sum(1 for o in core_cc if o.team_id == "student")
        alt_cc = sum(1 for o in core_cc if is_alter_operator(o.char_id))
        has_aak = "Aak" in core_names
        has_ling_reset = any(
            sk.buff_id == "control_facCostReset[000]"
            for o in core_cc
            for sk in o.skills_for_room("CONTROL")
        )
        has_gnosis_rec = False
        has_chen_core_rec = False
        civilight_rec = 0.0
        core_direct_all = 0.0
        core_self_mod: dict[str, float] = {o.char_id: 0.0 for o in core_cc}
        for o in core_cc:
            for sk in o.skills_for_room("CONTROL"):
                info = parse_control_skill(sk)
                core_direct_all += info.cc_all_drain_mod
                tag = info.special_tag
                if tag == "rainbow_cc_rec":
                    core_direct_all -= 0.05 * rainbow_cc
                elif tag == "gnosis_cc_rec":
                    has_gnosis_rec = True
                elif tag == "hung_lda_cc_rec":
                    core_direct_all -= 0.05 * lda_cc
                    for other in core_cc:
                        if other.team_id == "lee":
                            core_self_mod[other.char_id] -= 0.20 * lda_cc
                elif tag == "chen_lgd_cc_rec":
                    has_chen_core_rec = True
                elif tag == "rosa_ursus_cc_rec":
                    core_direct_all -= 0.05 * ursus_cc
                elif tag == "alt_cc_rec":
                    core_direct_all -= 0.05 * alt_cc
                elif tag == "lee_aak_rec" and has_aak:
                    core_direct_all -= 0.25
                elif tag == "ela_cc_drain_others":
                    core_direct_all += 0.25
                    core_self_mod[o.char_id] -= 0.25
                elif tag == "civilight_amiya_rec":
                    civilight_rec = max(
                        civilight_rec,
                        0.10 if sk.buff_id == "control_mp_cost_double[001]" else 0.05,
                    )
                elif tag == "gladiia_tide":
                    continue
                elif info.self_drain_mod != 0.0:
                    if not (has_ling_reset and o.group_id == "sui" and info.self_drain_mod > 0):
                        core_self_mod[o.char_id] += info.self_drain_mod

        cc_vars_t = cc_vars_by_t[t]
        cc_all_terms: list[Any] = []
        min_cc_all = core_direct_all
        if abs(core_direct_all) > 1e-9:
            cc_all_terms.append(core_direct_all)
        if has_gnosis_rec:
            kjerag_flex = [v for fc, v in cc_vars_t if fc.is_kjerag]
            cc_all_terms.append(-0.05 * kjerag_core)
            if kjerag_flex:
                cc_all_terms.append(-0.05 * solver.Sum(kjerag_flex))
                min_cc_all -= 0.05 * min(free_cc_slots_by_t[t], len(kjerag_flex))  # type: ignore[index]
            min_cc_all -= 0.05 * kjerag_core
        lgd_flex = [v for fc, v in cc_vars_t if fc.is_lgd]
        if has_chen_core_rec:
            cc_all_terms.append(-0.05 * lgd_core)
            if lgd_flex:
                cc_all_terms.append(-0.05 * solver.Sum(lgd_flex))
                min_cc_all -= 0.05 * min(free_cc_slots_by_t[t], len(lgd_flex))  # type: ignore[index]
            min_cc_all -= 0.05 * lgd_core
        for fc, v in cc_vars_t:
            if fc.cc_all_drain_mod != 0.0:
                cc_all_terms.append(fc.cc_all_drain_mod * v)
                if fc.cc_all_drain_mod < 0.0:
                    min_cc_all += fc.cc_all_drain_mod
            if fc.is_chen_lgd_rec:
                z_chen = solver.NumVar(0.0, float(cc_slots), f"c{t}_z_chen_lgd_{fc.op.char_id}")
                solver.Add(z_chen <= float(cc_slots) * v)
                solver.Add(z_chen <= lgd_core + (solver.Sum(lgd_flex) if lgd_flex else 0.0))
                cc_all_terms.append(-0.05 * z_chen)
                min_cc_all -= 0.05 * float(cc_slots)
        v_amiya = next((v for fc, v in cc_vars_t if fc.is_amiya), None)
        cc_all_expr = solver.Sum(cc_all_terms) if cc_all_terms else 0.0
        max_cc_all = core_direct_all
        flex_by_cid = {fc.op.char_id: (fc, v) for fc, v in cc_vars_t}
        flex_cc_meta[t] = {
            "core_cc_ids": {o.char_id for o in core_cc},
            "base_drain": base_d,
            "has_ling_reset": has_ling_reset,
            "civilight_rec": civilight_rec,
            "v_amiya": v_amiya,
            "core_self_mod": core_self_mod,
            "cc_all_expr": cc_all_expr,
            "max_cc_all": max_cc_all,
            "min_cc_all": min_cc_all,
            "flex_by_cid": flex_by_cid,
        }

    # Pass 2: build cycle morale balance, exact linear Flex CC drain, Dorm-AH Gladiia offset, and LP cuts
    for cid in active_cids:
        total_burn_terms: list[Any] = []
        total_rec_terms: list[Any] = []
        burn_by_t: dict[int, Any] = {}
        dyn_burn_by_t: dict[int, Any] = {}
        for t in range(num_shifts):
            is_fixed = cid in support_drains_by_t[t]
            meta_t = flex_cc_meta.get(t)
            t_burn_terms: list[Any] = []
            if is_fixed:
                d_fix = round(support_drains_by_t[t][cid] * shift_hours, 6)
                is_core_cc_flex = meta_t is not None and cid in meta_t["core_cc_ids"]
                is_gladiia = (
                    regimes_by_t is not None
                    and t < len(regimes_by_t)
                    and any(
                        op.char_id == cid
                        and any(sk.buff_id == "control_mp_aegir1[000]" for sk in op.skills_for_room("CONTROL"))
                        for op in regimes_by_t[t].cc_ops
                    )
                )
                if is_gladiia:
                    ah_burn = 0.5 * shift_hours
                    raw_g_terms: list[Any] = []
                    if is_core_cc_flex and meta_t is not None:
                        core_ah_non_dorm = sum(
                            1
                            for o in regimes_by_t[t].cc_ops  # type: ignore[index]
                            if o.group_id == "abyssal" and not is_alter_operator(o.char_id)
                        )
                        for p_ops in regimes_by_t[t].power_assignments.values():  # type: ignore[index]
                            core_ah_non_dorm += sum(
                                1 for o in p_ops if o.group_id == "abyssal" and not is_alter_operator(o.char_id)
                            )
                        core_ah_non_dorm += sum(
                            1
                            for o in (*regimes_by_t[t].office_ops, *regimes_by_t[t].reception_ops)  # type: ignore[index]
                            if o.group_id == "abyssal" and not is_alter_operator(o.char_id)
                        )
                        raw_g_terms.append(
                            shift_hours
                            * (meta_t["base_drain"] + meta_t["core_self_mod"].get(cid, 0.0) + meta_t["cc_all_expr"])
                        )
                        if core_ah_non_dorm > 0:
                            raw_g_terms.append(ah_burn * core_ah_non_dorm)
                        for fc, vc in cc_vars_by_t[t]:
                            if fc.abyssal_count > 0:
                                raw_g_terms.append((ah_burn * fc.abyssal_count) * vc)
                    elif d_fix > 0:
                        raw_g_terms.append(d_fix)
                    for pairs_t in vars_by_t[t].values():
                        for tc, v in pairs_t:
                            c_ah = sum(
                                1
                                for op in tc.operators
                                if op.group_id == "abyssal" and not is_alter_operator(op.char_id)
                            )
                            if c_ah > 0:
                                raw_g_terms.append((ah_burn * c_ah) * v)
                    for pc, vp in pwr_vars_by_t[t]:
                        if pc.abyssal_count > 0:
                            raw_g_terms.append((ah_burn * pc.abyssal_count) * vp)
                    for oc, vo in off_vars_by_t[t]:
                        if oc.abyssal_count > 0:
                            raw_g_terms.append((ah_burn * oc.abyssal_count) * vo)
                    for rc, vr in rec_vars_by_t[t]:
                        if rc.abyssal_count > 0:
                            raw_g_terms.append((ah_burn * rc.abyssal_count) * vr)

                    reg_dorm_ids = {
                        op.char_id
                        for ops in regimes_by_t[t].dorm_token_ops.values()  # type: ignore[index]
                        for op in ops
                    }
                    for ah_cid in ah_cids:
                        if ah_cid == cid or ah_cid in reg_dorm_ids or (ah_cid, t) not in rest_vars:
                            continue
                        r_ah = rest_vars[(ah_cid, t)]
                        raw_g_terms.append(-ah_burn * r_ah)
                        if not any(support_drains_by_t[t2].get(ah_cid, 0.0) > 1e-9 for t2 in range(num_shifts)):
                            full_ah = solver.NumVar(0.0, 1.0, f"g_full_{t}_{ah_cid}")
                            solver.Add(full_ah <= r_ah)
                            for t2 in range(num_shifts):
                                w_t2 = op_work_vars.get((ah_cid, t2), [])
                                if w_t2:
                                    solver.Add(full_ah + solver.Sum(w_t2) <= 1)
                            raw_g_terms.append(-ah_burn * full_ah)

                    g_burn_t = solver.NumVar(0.0, max_morale, f"g_burn_{t}")
                    if raw_g_terms:
                        solver.Add(g_burn_t >= solver.Sum(raw_g_terms))
                    t_burn_terms.append(g_burn_t)
                    dyn_burn_by_t[t] = g_burn_t
                elif is_core_cc_flex and meta_t is not None:
                    op_obj = cid_op_map[cid]
                    if meta_t["has_ling_reset"] and op_obj.group_id == "sui":
                        const_b = round(shift_hours * max(0.0, meta_t["base_drain"]), 6)
                        if const_b > 0:
                            t_burn_terms.append(const_b)
                    else:
                        self_expr: Any = meta_t["core_self_mod"].get(cid, 0.0)
                        if (
                            meta_t["civilight_rec"] > 0.0
                            and op_obj.name == "Civilight Eterna"
                            and meta_t["v_amiya"] is not None
                        ):
                            self_expr = self_expr - meta_t["civilight_rec"] * meta_t["v_amiya"]
                        c_burn_t = solver.NumVar(0.0, max_morale, f"cc_cb_{t}_{cid}")
                        solver.Add(
                            c_burn_t
                            >= shift_hours * (meta_t["base_drain"] + self_expr + meta_t["cc_all_expr"])
                        )
                        t_burn_terms.append(c_burn_t)
                        dyn_burn_by_t[t] = c_burn_t
                elif d_fix > 0:
                    t_burn_terms.append(d_fix)
            else:
                r_var = rest_vars[(cid, t)]
                total_rec_terms.append(dorm_gain_per_period * r_var)
                for d_coeff, xv in op_drain_terms.get((cid, t), []):
                    if d_coeff > 0:
                        t_burn_terms.append(d_coeff * xv)
                if meta_t is not None and cid in meta_t["flex_by_cid"]:
                    fc, v_fc = meta_t["flex_by_cid"][cid]
                    if meta_t["has_ling_reset"] and fc.is_sui:
                        const_fb = round(shift_hours * max(0.0, meta_t["base_drain"]), 6)
                        if const_fb > 0:
                            t_burn_terms.append(const_fb * v_fc)
                    else:
                        self_mod = fc.self_drain_mod - (meta_t["civilight_rec"] if fc.is_amiya else 0.0)
                        m_fb = shift_hours * max(0.0, meta_t["base_drain"] + self_mod + meta_t["max_cc_all"])
                        f_burn = solver.NumVar(0.0, max_morale, f"cc_fb_{t}_{cid}")
                        solver.Add(
                            f_burn
                            >= shift_hours * (meta_t["base_drain"] + self_mod + meta_t["cc_all_expr"])
                            - m_fb * (1.0 - v_fc)
                        )
                        t_burn_terms.append(f_burn)
                        dyn_burn_by_t[t] = f_burn
            if t_burn_terms:
                total_burn_terms.extend(t_burn_terms)
                burn_by_t[t] = t_burn_terms[0] if len(t_burn_terms) == 1 else solver.Sum(t_burn_terms)

        if total_burn_terms:
            burn_expr = solver.Sum(total_burn_terms)
            if total_rec_terms:
                solver.Add(burn_expr <= solver.Sum(total_rec_terms))
                if num_shifts >= 4:
                    # Exact per-shift cyclic morale state trajectory (0 extra binaries)
                    m_vars = [
                        solver.NumVar(0.0, max_morale, f"m_{cid}_{t}")
                        for t in range(num_shifts)
                    ]
                    for t in range(num_shifts):
                        b_t = burn_by_t.get(t, 0.0)
                        if t in burn_by_t:
                            solver.Add(m_vars[t] >= b_t)
                        rec_t = 0.0 if (cid in support_drains_by_t[t]) else dorm_gain_per_period * rest_vars[(cid, t)]
                        solver.Add(m_vars[(t + 1) % num_shifts] <= m_vars[t] - b_t + rec_t)
                for t_w in range(num_shifts):
                    other_r = [
                        rest_vars[(cid, t2)]
                        for t2 in range(num_shifts)
                        if t2 != t_w and (cid, t2) in rest_vars
                    ]
                    if t_w in dyn_burn_by_t:
                        if other_r and max_morale > 1e-9:
                            solver.Add(solver.Sum(other_r) >= dyn_burn_by_t[t_w] / max_morale)
                        meta_tw = flex_cc_meta.get(t_w)
                        if meta_tw is not None and cid in meta_tw["flex_by_cid"]:
                            fc, v_fc = meta_tw["flex_by_cid"][cid]
                            self_mod = fc.self_drain_mod - (meta_tw["civilight_rec"] if fc.is_amiya else 0.0)
                            if meta_tw["base_drain"] + self_mod + meta_tw["min_cc_all"] > 1e-6:
                                if other_r:
                                    solver.Add(solver.Sum(other_r) >= v_fc)
                                else:
                                    solver.Add(v_fc == 0)
                    elif cid in support_drains_by_t[t_w]:
                        if support_drains_by_t[t_w][cid] > 1e-9 and other_r:
                            solver.Add(solver.Sum(other_r) >= 1)
                    else:
                        pos_w = [xv for d_c, xv in op_drain_terms.get((cid, t_w), []) if d_c > 1e-9]
                        meta_tw = flex_cc_meta.get(t_w)
                        if meta_tw is not None and cid in meta_tw["flex_by_cid"]:
                            fc, v_fc = meta_tw["flex_by_cid"][cid]
                            if meta_tw["has_ling_reset"] and fc.is_sui and meta_tw["base_drain"] > 1e-9:
                                pos_w.append(v_fc)
                        if pos_w:
                            if other_r:
                                solver.Add(solver.Sum(other_r) >= solver.Sum(pos_w))
                            else:
                                solver.Add(solver.Sum(pos_w) == 0)
            else:
                solver.Add(burn_expr <= 0.0)
            if num_shifts <= 3:
                solver.Add(burn_expr <= max_morale)

    for t in range(num_shifts):
        if dorm_usage_by_t[t]:
            solver.Add(solver.Sum(dorm_usage_by_t[t]) <= dorm_free_cap_by_t[t])

    gold_acc = BalancedGoldAccumulator(lmd_per_gold)
    gold_prod_terms: list[Any] = []
    gold_lmd_eq_terms: list[Any] = []
    exp_terms: list[Any] = []
    sec_terms: list[Any] = []
    drone_val_terms: list[Any] = []
    sw = 1.0 / num_shifts
    w_drone = drone_lmd_value if drone_lmd_value > 0 else 0.05
    w_office = 0.005
    w_rec = 0.005

    dorm_rest_by_t: list[list[tuple[OwnedOperator, Any]]] = [[] for _ in range(num_shifts)]
    for (cid, t_r), r_var in rest_vars.items():
        if cid in cid_op_map:
            dorm_rest_by_t[t_r].append((cid_op_map[cid], r_var))

    for t in range(num_shifts):
        rvars = vars_by_t[t]
        for pairs in rvars.values():
            for tc, v in pairs:
                if tc.lmd_per_hour > 1e-9 or tc.gold_cons_per_hour > 1e-9:
                    gold_acc.add_stream(v, sw * tc.lmd_per_hour, sw * tc.gold_cons_per_hour)
                if tc.gold_prod_per_hour > 1e-9:
                    gold_prod_terms.append((sw * tc.gold_prod_per_hour) * v)
                if tc.gold_lmd_equiv_per_hour > 1e-9:
                    gold_lmd_eq_terms.append((sw * tc.gold_lmd_equiv_per_hour) * v)
                if tc.exp_per_hour > 1e-9:
                    exp_terms.append((sw * tc.exp_per_hour) * v)

        reg_t_cur = regimes_by_t[t] if (regimes_by_t is not None and t < len(regimes_by_t)) else None
        extra_drone_terms: list[Any] = []
        if reg_t_cur is not None:
            if flex_cc_active_by_t[t]:
                _add_flex_cc_production_terms(
                    solver=solver,
                    shift_tag=f"c{t}",
                    cc_vars=cc_vars_by_t[t],
                    rvars=rvars,
                    tpl_by_key=tpl_by_key,
                    reg_t=reg_t_cur,
                    config=config,
                    shift_hours=shift_hours,
                    sw=sw,
                    gold_acc=gold_acc,
                    gold_prod_terms=gold_prod_terms,
                    gold_lmd_eq_terms=gold_lmd_eq_terms,
                    exp_terms=exp_terms,
                    sec_terms=sec_terms,
                )
            if dorm_token_holders:
                _add_dynamic_dorm_token_terms(
                    solver=solver,
                    shift_tag=f"c{t}",
                    dorm_token_holders=dorm_token_holders,
                    rest_vars=rest_vars,
                    t=t,
                    rvars=rvars,
                    rec_vars=rec_vars_by_t[t],
                    tpl_by_key=tpl_by_key,
                    reg_t=reg_t_cur,
                    config=config,
                    shift_hours=shift_hours,
                    sw=sw,
                    w_rec=w_rec,
                    gold_acc=gold_acc,
                    gold_prod_terms=gold_prod_terms,
                    gold_lmd_eq_terms=gold_lmd_eq_terms,
                    exp_terms=exp_terms,
                    sec_terms=sec_terms,
                )
            n_fp = len(free_power_slots_by_t[t]) if (free_power_slots_by_t and t < len(free_power_slots_by_t)) else 0
            _, sf_gp, sf_gl, _, sf_exp, sf_sec = _add_support_faction_terms(
                solver=solver,
                shift_tag=f"c{t}",
                rvars=rvars,
                tpl_by_key=tpl_by_key,
                pwr_vars=pwr_vars_by_t[t],
                off_vars=off_vars_by_t[t],
                rec_vars=rec_vars_by_t[t],
                reg_t=reg_t_cur,
                config=config,
                shift_hours=shift_hours,
                sw=sw,
                n_free_power_slots=n_fp,
                w_drone=w_drone,
                cap_window_hours=shift_hours,
                gold_acc=gold_acc,
                extra_drone_rate_terms=extra_drone_terms if drone_lmd_value > 0.0 else None,
                dorm_rest_vars=dorm_rest_by_t[t],
                cc_vars=cc_vars_by_t[t] if flex_cc_active_by_t[t] else None,
            )
            gold_prod_terms.extend(sf_gp)
            gold_lmd_eq_terms.extend(sf_gl)
            exp_terms.extend(sf_exp)
            sec_terms.extend(sf_sec)

        if drone_lmd_value > 0.0 and reg_t_cur is not None:
            _, dgp_t, _, de_t, dv_t = _add_milp_drone_valuation_terms(
                solver,
                f"c{t}",
                rvars,
                tpl_by_key,
                pwr_vars_by_t[t],
                reg_t_cur,
                config,
                sw,
                drone_lmd_value,
                gold_acc=gold_acc,
                extra_drone_rate_terms=extra_drone_terms,
                extra_drone_rate_ub=1.5 * len(extra_drone_terms) if extra_drone_terms else 0.0,
            )
            gold_prod_terms.extend(dgp_t)
            exp_terms.extend(de_t)
            drone_val_terms.extend(dv_t)
        else:
            for pc, vp in pwr_vars_by_t[t]:
                sec_terms.append((sw * w_drone * pc.drone_delta) * vp)
        for oc, vo in off_vars_by_t[t]:
            sec_terms.append((sw * (w_office * oc.contact_speed_pct + w_rec * oc.office_clue_speed_pct + 0.0005)) * vo)
        for rc, vr in rec_vars_by_t[t]:
            sec_terms.append((sw * (w_rec * rc.clue_speed_pct + 0.0005)) * vr)

        extra_st_vars: dict[str, list[Any]] = {}
        for fc, vc in cc_vars_by_t[t]:
            extra_st_vars.setdefault(fc.op.name, []).append(vc)
        for pc, vp in pwr_vars_by_t[t]:
            extra_st_vars.setdefault(pc.op.name, []).append(vp)
        for oc, vo in off_vars_by_t[t]:
            extra_st_vars.setdefault(oc.op.name, []).append(vo)
        for rc, vr in rec_vars_by_t[t]:
            for op in rc.ops:
                extra_st_vars.setdefault(op.name, []).append(vr)
        locked_st = _collect_locked_stationed_names(reg_t_cur) if reg_t_cur is not None else frozenset()

        _, _, x_exp = _add_shift_cross_room_terms(
            solver,
            f"c{t}",
            rvars,
            tpl_by_key,
            sw,
            extra_stationed_vars=extra_st_vars,
            locked_stationed_names=locked_st,
            gold_acc=gold_acc,
        )
        exp_terms.extend(x_exp)

        _, s2_gp, s2_gl, _, s2_exp = _add_stage2_cross_room_terms(
            solver, f"c{t}", rvars, extras_by_t[t], sw, gold_acc=gold_acc
        )
        gold_prod_terms.extend(s2_gp)
        gold_lmd_eq_terms.extend(s2_gl)
        exp_terms.extend(s2_exp)

    g_prod_expr = solver.Sum(gold_prod_terms) if gold_prod_terms else 0.0
    g_lmd_eq_expr = solver.Sum(gold_lmd_eq_terms) if gold_lmd_eq_terms else 0.0
    exp_expr = solver.Sum(exp_terms) if exp_terms else 0.0
    sec_expr = solver.Sum(sec_terms) if sec_terms else 0.0
    drone_val_expr = solver.Sum(drone_val_terms) if drone_val_terms else 0.0

    if uses_balanced_gold(config):
        bal_gold_expr = gold_acc.build_objective_expr(solver, g_prod_expr, w_gold)
        solver.Maximize(bal_gold_expr + w_exp * exp_expr + drone_val_expr + sec_expr)
    else:
        lmd_expr = solver.Sum(gold_acc.lmd_terms) if gold_acc.lmd_terms else 0.0
        solver.Maximize(w_tr * lmd_expr + w_gold * g_lmd_eq_expr + w_exp * exp_expr + drone_val_expr + sec_expr)

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return None

    out_assigns: list[dict[str, tuple[OwnedOperator, ...]]] = [{fid: () for fid in all_fids} for _ in range(num_shifts)]
    sup_assigns: list[dict[str, tuple[OwnedOperator, ...]]] = [{} for _ in range(num_shifts)]
    rest_by_t: list[set[str]] = [set() for _ in range(num_shifts)]

    for tpl in templates:
        k = tpl.key
        teams_by_shift: list[list[tuple[OwnedOperator, ...]]] = []
        for t in range(num_shifts):
            chosen = [tc for tc, v in vars_by_t[t][k] if solver.value(v) > 0.5]
            chosen.sort(key=lambda tc: (-tc.primary_value, tc.max_drain, tuple(sorted(tc.op_ids))))
            teams_by_shift.append([tc.operators for tc in chosen])
        aligned_teams = _align_cyclic_room_teams(teams_by_shift, tpl.representative["room_type"])
        for t in range(num_shifts):
            for fid, ops in zip(tpl.facility_ids, aligned_teams[t]):
                out_assigns[t][fid] = ops

    chosen_power_by_t: list[list[SupportPowerCand]] = []
    for t in range(num_shifts):
        if free_power_slots_by_t and free_power_slots_by_t[t]:
            chosen_p = [pc for pc, vp in pwr_vars_by_t[t] if solver.value(vp) > 0.5]
            chosen_p.sort(key=lambda pc: (-pc.drone_delta, pc.drain_per_hour, pc.op.name))
            chosen_power_by_t.append(chosen_p)
        else:
            chosen_power_by_t.append([])
    if (
        free_power_slots_by_t
        and len(free_power_slots_by_t) == num_shifts
        and len(free_power_slots_by_t[0]) >= 2
        and all(slots == free_power_slots_by_t[0] for slots in free_power_slots_by_t)
    ):
        aligned_power = _align_cyclic_room_teams(
            [[(pc.op,) for pc in chosen_p] for chosen_p in chosen_power_by_t],
            "POWER",
        )
        for t in range(num_shifts):
            for pid, ops in zip(free_power_slots_by_t[t], aligned_power[t]):
                sup_assigns[t][pid] = ops
    else:
        for t in range(num_shifts):
            if free_power_slots_by_t and free_power_slots_by_t[t]:
                for pid, pc in zip(free_power_slots_by_t[t], chosen_power_by_t[t]):
                    sup_assigns[t][pid] = (pc.op,)

    for t in range(num_shifts):
        if cc_def and flex_cc_active_by_t[t] and regimes_by_t is not None:
            chosen_cc = tuple(fc.op for fc, vc in cc_vars_by_t[t] if solver.value(vc) > 0.5)
            sup_assigns[t][cc_def["id"]] = regimes_by_t[t].cc_ops + chosen_cc
        if office_def:
            chosen_o = [oc for oc, vo in off_vars_by_t[t] if solver.value(vo) > 0.5]
            if chosen_o:
                sup_assigns[t][office_def["id"]] = (chosen_o[0].op,)
        if rec_def:
            chosen_r = [rc for rc, vr in rec_vars_by_t[t] if solver.value(vr) > 0.5]
            if chosen_r:
                sup_assigns[t][rec_def["id"]] = chosen_r[0].ops

    for (cid, t), r_var in rest_vars.items():
        if solver.value(r_var) > 0.5:
            rest_by_t[t].add(cid)

    return out_assigns, rest_by_t, sup_assigns


def _pack_cyclic_period_assignment(
    reg: CCPowerRegime,
    prod_assign: dict[str, tuple[OwnedOperator, ...]],
    rest_ids: set[str],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    extra_support: dict[str, tuple[OwnedOperator, ...]] | None = None,
    dorm_token_holder_ids: frozenset[str] = frozenset(),
) -> dict[str, tuple[OwnedOperator, ...]]:
    """Merge support + production rooms and pack Dorms prioritizing token holders and resting ops."""
    facs = config["facilities"]
    out: dict[str, tuple[OwnedOperator, ...]] = dict(prod_assign)
    cc_def = facs.get("control_center")
    if cc_def:
        out[cc_def["id"]] = reg.cc_ops
    for pid, pops in reg.power_assignments.items():
        out[pid] = pops
    office_def = facs.get("office")
    if office_def:
        out[office_def["id"]] = reg.office_ops
    reception_def = facs.get("reception")
    if reception_def:
        out[reception_def["id"]] = reg.reception_ops
    if extra_support:
        for sid, s_ops in extra_support.items():
            if s_ops:
                out[sid] = s_ops

    dorm_list = facs.get("dormitories", [])
    if dorm_list:
        working_ids = {op.char_id for ops in out.values() for op in ops}
        by_id = {op.char_id: op for op in owned_ops}
        dedicated = [op for ops in reg.dorm_token_ops.values() for op in ops if op.char_id not in working_ids]
        dedicated_ids = {op.char_id for op in dedicated}
        for cid in sorted(rest_ids & dorm_token_holder_ids):
            if cid not in working_ids and cid not in dedicated_ids and cid in by_id:
                dedicated.append(by_id[cid])
                dedicated_ids.add(cid)

        fillers: list[OwnedOperator] = []
        seen_fill: set[str] = set()
        # 1. All MILP-selected resting operators MUST get a Dorm slot
        for cid in sorted(rest_ids):
            if cid not in working_ids and cid not in dedicated_ids and cid not in seen_fill and cid in by_id:
                fillers.append(by_id[cid])
                seen_fill.add(cid)
        # 2. Fill remaining Dorm slots with non-token idle ops first (avoid unchosen token-holder drift)
        for op in owned_ops:
            if (
                op.char_id not in working_ids
                and op.char_id not in dedicated_ids
                and op.char_id not in seen_fill
                and op.char_id not in dorm_token_holder_ids
            ):
                fillers.append(op)
                seen_fill.add(op.char_id)
        for op in owned_ops:
            if op.char_id not in working_ids and op.char_id not in dedicated_ids and op.char_id not in seen_fill:
                fillers.append(op)
                seen_fill.add(op.char_id)
        out.update(_pack_dormitories(dorm_list, dedicated, fillers))
    return out


def _cyclic_shortlist_signature(
    reg: CCPowerRegime,
    demand: set[str],
    num_power_plants: int,
) -> tuple[Any, ...]:
    core_ids = frozenset(o.char_id for o in _extract_atomic_cc_core(reg))
    locked_off_ids = frozenset(
        o.char_id
        for o in reg.office_ops
        if any(
            parse_office_skill(sk).special_tag in _TOKEN_OFFICE_TAG_TO_DEMAND
            and _TOKEN_OFFICE_TAG_TO_DEMAND[parse_office_skill(sk).special_tag] in demand
            for sk in o.skills_for_room("HIRE")
        )
    )
    has_lancet = any(
        op.name == "Lancet-2"
        for ops in reg.power_assignments.values()
        for op in ops
    )
    has_greyy_alt = any(
        op.name == "Greyy the Lightningbearer"
        for ops in reg.power_assignments.values()
        for op in ops
    )
    has_pudding_2bots = (
        any(
            parse_control_skill(sk).special_tag == "pudding_overclock"
            for op in reg.cc_ops
            for sk in op.skills_for_room("CONTROL")
        )
        and reg.tokens.power_operation_platforms >= 2
    )
    eff_pp_boosted = reg.tokens.effective_power_plants > num_power_plants
    return (core_ids, locked_off_ids, has_lancet, has_greyy_alt, has_pudding_2bots, eff_pp_boosted)


_LOCKED_CROSS_ROOM_NAMES: frozenset[str] = frozenset({"Ines", "W", "Ulpianus", "Vigil"})


def _pure_support_rest_pattern(
    cid: str,
    perm: tuple[int, ...],
    support_drains_by_t: list[dict[str, float]],
    shift_hours: float,
    max_morale: float,
    dorm_gain_per_period: float,
) -> tuple[tuple[int, ...], Any] | None:
    """Return canonical rest signature for a pure support operator, or None if 0-drain."""
    total_burn = sum(support_drains_by_t[p].get(cid, 0.0) * shift_hours for p in perm)
    if total_burn <= 1e-9:
        return None
    worked_idx = tuple(idx for idx, p in enumerate(perm) if cid in support_drains_by_t[p])
    if len(perm) >= 4:
        drain_tuple = tuple(round(support_drains_by_t[p].get(cid, -1.0), 4) for p in perm)
        return (worked_idx, drain_tuple)
    if total_burn > max_morale + 1e-6:
        req_rest = 99
    else:
        req_rest = (
            int(math.ceil((total_burn - 1e-9) / dorm_gain_per_period))
            if dorm_gain_per_period > 1e-9
            else 99
        )
    return (worked_idx, req_rest)


def _build_cyclic_milp_cache_key(
    triple: tuple[CCPowerRegime, ...],
    templates: list[RoomTemplate],
    teams_by_t: list[dict[str, list[TeamCandidate]]],
    free_power_by_t: list[list[SupportPowerCand]],
    free_power_slots_by_t: list[list[str]],
    free_office_by_t: list[list[SupportOfficeCand]],
    free_rec_by_t: list[list[SupportReceptionCand]],
    support_drains_by_t: list[dict[str, float]],
    dorm_free_cap_by_t: list[int],
    shift_hours: float,
    max_morale: float,
    dorm_gain_per_period: float,
    free_cc_by_t: list[list[FlexCCCand]] | None = None,
    free_cc_slots_by_t: list[int] | None = None,
    dorm_token_holders: list[OwnedOperator] | None = None,
) -> tuple[tuple[Any, ...], tuple[int, ...], set[str], list[str]]:
    """Build a canonical cache key for an exact N-period cyclic MILP subproblem.

    For N == 3, canonicalizes across all 6 permutations (all preserve triangle adjacency).
    For N >= 4, canonicalizes ONLY across the N directed cyclic rotations so non-adjacent
    morale patterns (e.g. W,R,W,R vs W,W,R,R) never collide.
    """
    num_shifts = len(triple)
    all_var_cids: set[str] = set()
    dorm_holder_ids = {op.char_id for op in (dorm_token_holders or [])}
    for t in range(num_shifts):
        for tpl in templates:
            for tc in teams_by_t[t][tpl.key]:
                all_var_cids.update(tc.op_ids)
        if free_cc_by_t:
            for fc in free_cc_by_t[t]:
                all_var_cids.add(fc.op.char_id)
        for pc in free_power_by_t[t]:
            all_var_cids.add(pc.op.char_id)
        for oc in free_office_by_t[t]:
            all_var_cids.add(oc.op.char_id)
        for rc in free_rec_by_t[t]:
            for op in rc.ops:
                all_var_cids.add(op.char_id)

    sup_op_by_cid: dict[str, OwnedOperator] = {}
    for reg_t in triple:
        for op in reg_t.cc_ops:
            sup_op_by_cid.setdefault(op.char_id, op)
        for pops in reg_t.power_assignments.values():
            for op in pops:
                sup_op_by_cid.setdefault(op.char_id, op)
        for op in reg_t.office_ops:
            sup_op_by_cid.setdefault(op.char_id, op)
        for op in reg_t.reception_ops:
            sup_op_by_cid.setdefault(op.char_id, op)

    flex_core_cids = {
        op.char_id
        for t in range(num_shifts)
        if free_cc_slots_by_t and free_cc_slots_by_t[t] > 0
        for op in triple[t].cc_ops
    }
    gladiia_cids = {
        op.char_id
        for reg_t in triple
        for op in reg_t.cc_ops
        if any(sk.buff_id == "control_mp_aegir1[000]" for sk in op.skills_for_room("CONTROL"))
    }
    faction_sup_cids = {
        cid
        for cid, op in sup_op_by_cid.items()
        if (op.group_id in ("rhine", "blacksteel", "abyssal") and not is_alter_operator(op.char_id))
        or op.name in DURIN_OPERATOR_NAMES
    }
    shared_cids = all_var_cids | dorm_holder_ids | flex_core_cids | gladiia_cids | faction_sup_cids

    period_fp: list[tuple[Any, ...]] = []
    dorm_holder_fp = tuple(sorted(dorm_holder_ids))
    for t in range(num_shifts):
        reg_t = triple[t]
        locked_cross = tuple(sorted(_collect_locked_stationed_names(reg_t) & _LOCKED_CROSS_ROOM_NAMES))
        has_gladiia = any(
            any(sk.buff_id == "control_mp_aegir1[000]" for sk in op.skills_for_room("CONTROL"))
            for op in reg_t.cc_ops
        )
        fcc_slots_t = free_cc_slots_by_t[t] if free_cc_slots_by_t else 0
        fcc_fp = (
            tuple(
                (
                    fc.op.char_id,
                    round(fc.global_tp_eff, 2),
                    round(fc.global_fac_eff, 2),
                    fc.is_lgd_fac3_anchor,
                    round(fc.global_gold_eff, 2),
                    round(fc.self_drain_mod, 4),
                    round(fc.cc_all_drain_mod, 4),
                )
                for fc in free_cc_by_t[t]
            )
            if (free_cc_by_t and fcc_slots_t > 0)
            else ()
        )
        flex_core_fp = tuple(sorted(o.char_id for o in reg_t.cc_ops)) if fcc_slots_t > 0 else ()
        period_fp.append(
            (
                _room_token_cache_key("TRADING", reg_t.tokens),
                _room_token_cache_key("MANUFACTURE", reg_t.tokens),
                round(reg_t.drone_rate_per_hour, 4),
                reg_t.regime_elite_facs,
                reg_t.regime_sui_facs,
                locked_cross,
                has_gladiia,
                dorm_free_cap_by_t[t],
                dorm_holder_fp,
                fcc_slots_t,
                flex_core_fp,
                fcc_fp,
                tuple(
                    (
                        tpl.key,
                        tuple(
                            (
                                tuple(sorted(tc.op_ids)),
                                round(tc.lmd_per_hour, 4),
                                round(tc.gold_prod_per_hour, 5),
                                round(tc.gold_cons_per_hour, 5),
                                round(tc.exp_per_hour, 4),
                                round(tc.max_drain, 4),
                            )
                            for tc in teams_by_t[t][tpl.key]
                        ),
                    )
                    for tpl in templates
                ),
                len(free_power_slots_by_t[t]),
                tuple(
                    (pc.op.char_id, round(pc.drone_delta, 4), round(pc.drain_per_hour, 4))
                    for pc in free_power_by_t[t]
                ),
                tuple(
                    (
                        oc.op.char_id,
                        round(oc.contact_speed_pct, 2),
                        round(oc.office_clue_speed_pct, 2),
                        round(oc.drain_per_hour, 4),
                    )
                    for oc in free_office_by_t[t]
                ),
                tuple(
                    (
                        tuple(o.char_id for o in rc.ops),
                        round(rc.clue_speed_pct, 2),
                        tuple(round(d, 4) for d in rc.drains_per_hour),
                    )
                    for rc in free_rec_by_t[t]
                ),
            )
        )

    all_support_cids = {cid for sd in support_drains_by_t for cid in sd}
    shared_sup_cids = sorted(all_support_cids & shared_cids)
    pure_sup_cids = sorted(all_support_cids - shared_cids)

    best_key: tuple[Any, ...] | None = None
    best_perm: tuple[int, ...] = tuple(range(num_shifts))
    cand_perms: list[tuple[int, ...]] = (
        list(permutations((0, 1, 2)))
        if num_shifts == 3
        else [tuple((t + k) % num_shifts for t in range(num_shifts)) for k in range(num_shifts)]
    )
    for perm in cand_perms:
        p_fps = tuple(period_fp[p] for p in perm)
        shared_sup_fp = tuple(
            (cid, tuple(round(support_drains_by_t[p].get(cid, -1.0), 4) for p in perm))
            for cid in shared_sup_cids
        )
        pure_sup_patterns: list[tuple[tuple[int, ...], Any]] = []
        for cid in pure_sup_cids:
            pat = _pure_support_rest_pattern(
                cid, perm, support_drains_by_t, shift_hours, max_morale, dorm_gain_per_period
            )
            if pat is not None:
                pure_sup_patterns.append(pat)
        cand_key = (p_fps, shared_sup_fp, tuple(sorted(pure_sup_patterns)))
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_perm = perm

    assert best_key is not None
    return best_key, best_perm, shared_cids, pure_sup_cids


def _resolve_worker_count(max_workers: int | None, task_count: int) -> int:
    if task_count <= 1:
        return 1
    if max_workers is not None:
        return max(1, min(int(max_workers), task_count))
    avail = max(1, (os.cpu_count() or 1) - 1)
    return max(1, min(8, avail, task_count))


def optimize_cyclic_shifts(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float = 12.0,
    num_shifts: int = 3,
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    allow_immortal_cc_reuse: bool = True,
    max_regimes: int | None = None,
    eval_cache: dict[tuple[Any, ...], Any] | None = None,
    max_workers: int | None = None,
) -> FullCyclicEvaluation:
    """Optimize an N-period cyclic full-base schedule (e.g. 3x12h, 3x8h, 4x6h, 4x8h, 4x12h) with exact Dorm cap."""
    if shift_hours <= 0:
        raise ValueError("shift_hours must be > 0.")
    if num_shifts < 2:
        raise ValueError("num_shifts must be >= 2.")

    effective_config = apply_focus_weights(config, focus)
    weights = effective_config["economics"]["weights"]
    facilities = list(effective_config["facilities"]["trading_posts"]) + list(
        effective_config["facilities"]["factories"]
    )
    facilities_ordered = sorted(
        facilities,
        key=lambda f: (-_fac_priority_weight(f, weights), -int(f["max_operators"]), -int(f["level"]), f["id"]),
    )
    templates = _group_room_templates(facilities_ordered)
    syn_flags = collect_roster_partner_requirements(owned_ops)
    dorm_list = effective_config["facilities"].get("dormitories", [])
    total_dorm_slots = sum(int(d["max_operators"]) for d in dorm_list)

    # Phase 1: score all distinct full-base CC+Power archetypes at shift_hours and shortlist top 6 (+ immortal R6)
    if eval_cache is None:
        eval_cache = {}
    regimes_a = generate_stage2_regimes(owned_ops, effective_config, max_regimes=max_regimes)
    phase1_items: list[
        tuple[
            CCPowerRegime,
            dict[str, list[TeamCandidate]],
            dict[str, dict[frozenset[str], Stage2TeamExtras]],
        ]
    ] = []
    for reg in regimes_a:
        teams_fast = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg.reserved_ids,
                duration_hours=shift_hours,
                max_teams=100,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=shift_hours,
                eval_cache=eval_cache,
            )
            for tpl in templates
        }
        extras_fast = {
            tpl.key: _compute_stage2_team_extras(
                teams_fast[tpl.key],
                tpl.representative,
                reg.tokens,
                effective_config,
                duration_hours=shift_hours,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=shift_hours,
            )
            for tpl in templates
        }
        phase1_items.append((reg, teams_fast, extras_fast))

    def _score_phase1_item(
        item: tuple[
            CCPowerRegime,
            dict[str, list[TeamCandidate]],
            dict[str, dict[frozenset[str], Stage2TeamExtras]],
        ],
    ) -> tuple[float, CCPowerRegime]:
        reg, teams_fast, extras_fast = item
        solved = _solve_milp_model_stage2(
            templates,
            teams_fast,
            teams_fast,
            extras_fast,
            extras_fast,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            solve_a=True,
            solve_b=False,
            time_limit_ms=8000,
            drone_lmd_value=drone_lmd_value,
            reg_a=reg,
            duration_a=shift_hours,
        )
        prod_a = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
        used = set(reg.reserved_ids) | {op.char_id for ops in prod_a.values() for op in ops}
        prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used)
        full_a = _pack_cyclic_period_assignment(reg, prod_a, set(), owned_ops, effective_config)
        ev_fast = evaluate_full_shift(full_a, effective_config, duration_hours=shift_hours, cap_window_hours=shift_hours)
        sc = _single_shift_score(ev_fast, effective_config, drone_lmd_value)
        return (sc, reg)

    p1_workers = _resolve_worker_count(max_workers, len(phase1_items))
    if p1_workers > 1:
        with ThreadPoolExecutor(max_workers=p1_workers) as pool:
            scored_regimes = list(pool.map(_score_phase1_item, phase1_items))
    else:
        scored_regimes = [_score_phase1_item(it) for it in phase1_items]

    demand = _owned_token_demand(owned_ops)
    facs_cfg = effective_config["facilities"]
    power_list_cfg = facs_cfg.get("power_plants", [])

    scored_regimes.sort(key=lambda x: -x[0])
    shortlist: list[CCPowerRegime] = []
    shortlist_names: set[str] = set()
    shortlist_sigs: set[tuple[Any, ...]] = set()
    for _sc, r in scored_regimes:
        if len(shortlist) >= 6:
            break
        rsig = _cyclic_shortlist_signature(r, demand, len(power_list_cfg))
        if rsig in shortlist_sigs:
            continue
        shortlist.append(r)
        shortlist_names.add(r.name)
        shortlist_sigs.add(rsig)
    if allow_immortal_cc_reuse:
        shortlist_ids = {id(r) for r in shortlist}
        for _sc, r in scored_regimes:
            if r.is_immortal_cc and id(r) not in shortlist_ids:
                shortlist.append(r)
                shortlist_ids.add(id(r))
                break

    # Cache team generation, extras, and per-op drains per unique (tokens, reserved_ids, elite_facs, sui_facs)
    # plus per-template lossless caches keyed strictly on the room/product's relevant token fields.
    team_cache: dict[
        tuple[BaseTokens, frozenset[str], int, int],
        tuple[
            dict[str, list[TeamCandidate]],
            dict[str, dict[frozenset[str], Stage2TeamExtras]],
            dict[str, dict[frozenset[str], tuple[float, ...]]],
        ],
    ] = {}
    extras_tpl_cache: dict[tuple[Any, ...], dict[frozenset[str], Stage2TeamExtras]] = {}
    drains_tpl_cache: dict[tuple[Any, ...], dict[frozenset[str], tuple[float, ...]]] = {}

    def _get_period_data(reg: CCPowerRegime) -> tuple[
        dict[str, list[TeamCandidate]],
        dict[str, dict[frozenset[str], Stage2TeamExtras]],
        dict[str, dict[frozenset[str], tuple[float, ...]]],
    ]:
        ckey = (reg.tokens, reg.reserved_ids, reg.regime_elite_facs, reg.regime_sui_facs)
        cached = team_cache.get(ckey)
        if cached is not None:
            return cached
        teams = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg.reserved_ids,
                duration_hours=shift_hours,
                max_teams=130,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=shift_hours,
                eval_cache=eval_cache,
            )
            for tpl in templates
        }
        extras: dict[str, dict[frozenset[str], Stage2TeamExtras]] = {}
        drains: dict[str, dict[frozenset[str], tuple[float, ...]]] = {}
        for tpl in templates:
            rt = tpl.representative["room_type"]
            prod = tpl.representative.get("product", "LMD")
            t_sub_key = (
                tpl.key,
                _room_token_cache_key(rt, reg.tokens, prod),
                reg.regime_elite_facs if rt == "TRADING" else 0,
                reg.regime_sui_facs if rt == "TRADING" else 0,
                tuple(tc.op_ids for tc in teams[tpl.key]),
            )
            ex_cached = extras_tpl_cache.get(t_sub_key)
            if ex_cached is None:
                ex_cached = _compute_stage2_team_extras(
                    teams[tpl.key],
                    tpl.representative,
                    reg.tokens,
                    effective_config,
                    duration_hours=shift_hours,
                    regime_elite_facs=reg.regime_elite_facs,
                    regime_sui_facs=reg.regime_sui_facs,
                    cap_window_hours=shift_hours,
                )
                extras_tpl_cache[t_sub_key] = ex_cached
            dr_cached = drains_tpl_cache.get(t_sub_key)
            if dr_cached is None:
                dr_cached = _compute_team_op_drains(
                    teams[tpl.key],
                    tpl.representative,
                    reg.tokens,
                    effective_config,
                    regime_elite_facs=reg.regime_elite_facs,
                    regime_sui_facs=reg.regime_sui_facs,
                )
                drains_tpl_cache[t_sub_key] = dr_cached
            extras[tpl.key] = ex_cached
            drains[tpl.key] = dr_cached
        val = (teams, extras, drains)
        team_cache[ckey] = val  # type: ignore[index]
        return val

    prod_slots = sum(int(f["max_operators"]) for f in facilities_ordered)
    dorm_rec = float(effective_config["morale"]["dorm_recovery_per_hour"])
    cc_def_cfg = facs_cfg.get("control_center")
    cc_slots_cfg = int(cc_def_cfg["max_operators"]) if cc_def_cfg else 0
    office_def_cfg = facs_cfg.get("office")
    rec_def_cfg = facs_cfg.get("reception")
    total_working_slots = (
        prod_slots
        + cc_slots_cfg
        + len(power_list_cfg)
        + (int(office_def_cfg["max_operators"]) if office_def_cfg else 0)
        + (int(rec_def_cfg["max_operators"]) if rec_def_cfg else 0)
    )
    assumed_dorm_count_cfg = min(total_dorm_slots, max(0, len(owned_ops) - total_working_slots))
    demanded_dorm_holders = _discover_dorm_token_ops(owned_ops, demand=demand)
    dorm_tok_ops = (
        [
            op
            for op in demanded_dorm_holders
            if any(parse_dorm_skill(sk).special_tag in _DORM_TOKEN_TAGS for sk in op.skills_for_room("DORMITORY"))
        ]
        if (total_dorm_slots > 0 and assumed_dorm_count_cfg > 0)
        else []
    )
    dorm_tok_holder_ids = frozenset(op.char_id for op in dorm_tok_ops)
    best_eval: FullCyclicEvaluation | None = None
    single_period_score_cache: dict[tuple[Any, ...], float] = {}
    completed_preview_cache: dict[tuple[Any, ...], CCPowerRegime] = {}

    def _complete_for_preview(reg_t: CCPowerRegime) -> CCPowerRegime:
        if (
            cc_def_cfg is None
            or len(reg_t.cc_ops) >= cc_slots_cfg
            or _is_fixed_cc_regime(reg_t, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
        ):
            return reg_t
        ck = (
            frozenset(o.char_id for o in reg_t.cc_ops),
            frozenset(o.char_id for ops in reg_t.power_assignments.values() for o in ops),
            frozenset(o.char_id for o in reg_t.office_ops),
            frozenset(o.char_id for o in reg_t.reception_ops),
            reg_t.assumed_dorm_count,
        )
        cached = completed_preview_cache.get(ck)
        if cached is not None:
            return cached
        forb = (
            {o.char_id for ops in reg_t.power_assignments.values() for o in ops}
            | {o.char_id for o in reg_t.office_ops}
            | {o.char_id for o in reg_t.reception_ops}
            | {o.char_id for ops in reg_t.dorm_token_ops.values() for o in ops}
        )
        comp_cc = _complete_cc_with_globals(
            list(reg_t.cc_ops), owned_ops, cc_slots_cfg, forb, effective_config, power_ops=reg_t.power_assignments
        )
        comp_reg = _evaluate_stage2_regime(
            reg_t.name,
            comp_cc,
            reg_t.power_assignments,
            reg_t.office_ops,
            reg_t.reception_ops,
            [op for ops in reg_t.dorm_token_ops.values() for op in ops],
            reg_t.assumed_dorm_count,
            effective_config,
            duration_hours=shift_hours,
        )
        completed_preview_cache[ck] = comp_reg
        return comp_reg

    def _build_fast_period_key(
        reg_t: CCPowerRegime,
        tm: dict[str, list[TeamCandidate]],
    ) -> tuple[Any, ...]:
        return (
            tuple(
                (
                    tpl.key,
                    _room_token_cache_key(
                        tpl.representative["room_type"],
                        reg_t.tokens,
                        tpl.representative.get("product", "LMD"),
                    ),
                    tuple(tc.op_ids for tc in tm[tpl.key]),
                )
                for tpl in templates
            ),
            round(reg_t.drone_rate_per_hour, 4),
            round(reg_t.tokens.drone_speed_bonus_pct, 2),
            reg_t.regime_elite_facs,
            reg_t.regime_sui_facs,
            reg_t.tokens.blacksteel_in_base,
            reg_t.tokens.rhine_in_base,
            reg_t.tokens.durin_in_base,
            reg_t.tokens.sui_non_dorm,
            reg_t.tokens.abyssal_non_dorm,
            reg_t.tokens.abyssal_in_facs,
            reg_t.tokens.gladiia_cc_rate,
            reg_t.tokens.dorm_operators_count,
            frozenset(op.char_id for ops in reg_t.power_assignments.values() for op in ops),
            frozenset(op.char_id for ops in reg_t.dorm_token_ops.values() for op in ops),
            frozenset(
                op.name
                for op in (
                    *reg_t.cc_ops,
                    *(o for ops in reg_t.power_assignments.values() for o in ops),
                    *reg_t.office_ops,
                    *reg_t.reception_ops,
                )
                if op.name in ("Ines", "W", "Ulpianus", "Vigil", "Gummy")
            ),
            None if len(owned_ops) >= prod_slots + len(reg_t.reserved_ids) + 2 else reg_t.reserved_ids,
        )

    def _eval_fast_period_task(
        item: tuple[
            tuple[Any, ...],
            CCPowerRegime,
            dict[str, list[TeamCandidate]],
            dict[str, dict[frozenset[str], Stage2TeamExtras]],
        ],
    ) -> tuple[tuple[Any, ...], float]:
        ckey, reg_t, tm, ex = item
        solved_fast = _solve_milp_model_stage2(
            templates,
            tm,
            tm,
            ex,
            ex,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            solve_a=True,
            solve_b=False,
            time_limit_ms=2000,
            drone_lmd_value=drone_lmd_value,
            reg_a=reg_t,
            duration_a=shift_hours,
        )
        prod_fast = solved_fast[0] if solved_fast else {f["id"]: () for f in facilities_ordered}
        used_fast = set(reg_t.reserved_ids) | {op.char_id for ops in prod_fast.values() for op in ops}
        prod_fast = _fill_partial_rooms(prod_fast, facilities_ordered, owned_ops, used_fast)
        full_fast = _pack_cyclic_period_assignment(reg_t, prod_fast, set(), owned_ops, effective_config)
        ev_t = evaluate_full_shift(full_fast, effective_config, duration_hours=shift_hours, cap_window_hours=shift_hours)
        return (ckey, _single_shift_score(ev_t, effective_config, drone_lmd_value))

    def _prewarm_single_period_scores(regs_to_score: list[CCPowerRegime]) -> None:
        pending: dict[
            tuple[Any, ...],
            tuple[
                tuple[Any, ...],
                CCPowerRegime,
                dict[str, list[TeamCandidate]],
                dict[str, dict[frozenset[str], Stage2TeamExtras]],
            ],
        ] = {}
        for reg_t in regs_to_score:
            reg_prev = _complete_for_preview(reg_t)
            tm = {
                tpl.key: generate_room_teams_full(
                    owned_ops,
                    tpl.representative,
                    reg_prev.tokens,
                    effective_config,
                    syn_flags,
                    excluded_ids=reg_prev.reserved_ids,
                    duration_hours=shift_hours,
                    max_teams=60,
                    max_candidates=28,
                    regime_elite_facs=reg_prev.regime_elite_facs,
                    regime_sui_facs=reg_prev.regime_sui_facs,
                    cap_window_hours=shift_hours,
                    eval_cache=eval_cache,
                )
                for tpl in templates
            }
            ckey = _build_fast_period_key(reg_prev, tm)
            if ckey in single_period_score_cache or ckey in pending:
                continue
            ex = {
                tpl.key: _compute_stage2_team_extras(
                    tm[tpl.key],
                    tpl.representative,
                    reg_prev.tokens,
                    effective_config,
                    duration_hours=shift_hours,
                    regime_elite_facs=reg_prev.regime_elite_facs,
                    regime_sui_facs=reg_prev.regime_sui_facs,
                    cap_window_hours=shift_hours,
                )
                for tpl in templates
            }
            pending[ckey] = (ckey, reg_prev, tm, ex)
        if not pending:
            return
        items = list(pending.values())
        fw = _resolve_worker_count(max_workers, len(items))
        if fw > 1:
            with ThreadPoolExecutor(max_workers=fw) as pool:
                for ckey, sc_t in pool.map(_eval_fast_period_task, items):
                    single_period_score_cache[ckey] = sc_t
        else:
            for item in items:
                ckey, sc_t = _eval_fast_period_task(item)
                single_period_score_cache[ckey] = sc_t

    def _score_single_period_fast(reg_t: CCPowerRegime) -> float:
        reg_prev = _complete_for_preview(reg_t)
        tm = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg_prev.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg_prev.reserved_ids,
                duration_hours=shift_hours,
                max_teams=60,
                max_candidates=28,
                regime_elite_facs=reg_prev.regime_elite_facs,
                regime_sui_facs=reg_prev.regime_sui_facs,
                cap_window_hours=shift_hours,
                eval_cache=eval_cache,
            )
            for tpl in templates
        }
        ckey = _build_fast_period_key(reg_prev, tm)
        cached_sc = single_period_score_cache.get(ckey)
        if cached_sc is not None:
            return cached_sc
        ex = {
            tpl.key: _compute_stage2_team_extras(
                tm[tpl.key],
                tpl.representative,
                reg_prev.tokens,
                effective_config,
                duration_hours=shift_hours,
                regime_elite_facs=reg_prev.regime_elite_facs,
                regime_sui_facs=reg_prev.regime_sui_facs,
                cap_window_hours=shift_hours,
            )
            for tpl in templates
        }
        _ck, sc_t = _eval_fast_period_task((ckey, reg_prev, tm, ex))
        single_period_score_cache[ckey] = sc_t
        return sc_t

    seen_triple_sigs: set[tuple[Any, ...]] = set()
    max_morale_cfg = float(effective_config["morale"]["max_morale"])
    dorm_gain_per_period_cfg = dorm_rec * shift_hours
    can_3_of_4 = (num_shifts >= 4) and (
        3.0 * 0.75 * shift_hours <= min(max_morale_cfg, dorm_gain_per_period_cfg) + 1e-6
    )
    max_cc_work = 3 if can_3_of_4 else 2
    collected_entries: list[
        tuple[
            tuple[CCPowerRegime, ...],
            list[dict[str, float]],
            tuple[Any, ...],
            tuple[int, ...],
            list[str],
        ]
    ] = []
    unique_milp_tasks: dict[tuple[Any, ...], dict[str, Any]] = {}
    milp_cache: dict[
        tuple[Any, ...],
        tuple[
            tuple[int, ...],
            list[dict[str, tuple[OwnedOperator, ...]]],
            list[set[str]],
            dict[tuple[tuple[int, ...], Any], list[tuple[int, ...]]],
            list[dict[str, tuple[OwnedOperator, ...]]],
        ]
        | None,
    ] = {}

    for reg_idx, reg_main in enumerate(shortlist):
        target_k = 2 if reg_idx < 2 else 1
        # Dynamic per-shift Dorm token holders eliminate the 3x holder_cap outer loop!
        triples = _build_cyclic_support_schedules(
            reg_main,
            owned_ops,
            effective_config,
            shift_hours=shift_hours,
            num_shifts=num_shifts,
            allow_immortal_cc_reuse=allow_immortal_cc_reuse,
            max_dorm_holders=0,
            max_alt_variants=None,
            flex_cc=True,
        )
        feasible_entries: list[
            tuple[
                tuple[CCPowerRegime, ...],
                tuple[Any, ...],
                list[dict[str, float]],
                list[int],
            ]
        ] = []
        for triple in triples:
            tsig = tuple(
                (
                    frozenset(o.char_id for o in r.cc_ops),
                    frozenset((pid, frozenset(o.char_id for o in pops)) for pid, pops in r.power_assignments.items()),
                    frozenset(o.char_id for o in r.office_ops),
                    frozenset(o.char_id for o in r.reception_ops),
                    frozenset(o.char_id for ops in r.dorm_token_ops.values() for o in ops),
                )
                for r in triple
            )
            if tsig in seen_triple_sigs:
                continue

            support_drains_by_t = [
                _compute_regime_support_drains(
                    reg_t,
                    effective_config,
                    shift_hours,
                    effective_cc_count=(
                        cc_slots_cfg
                        if (
                            cc_def_cfg is not None
                            and len(reg_t.cc_ops) < cc_slots_cfg
                            and not _is_fixed_cc_regime(reg_t, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
                        )
                        else None
                    ),
                )
                for reg_t in triple
            ]
            dorm_free_cap_by_t = [
                max(0, total_dorm_slots - sum(len(ops) for ops in reg_t.dorm_token_ops.values()))
                for reg_t in triple
            ]

            # Fast pre-MILP Dorm-slot pigeonhole feasibility check (fixed support + prod only)
            all_sids = {cid for sd in support_drains_by_t for cid in sd}
            forced_support_rest = [0] * num_shifts
            flex_support_rest = 0
            sup_impossible = False
            for cid in all_sids:
                worked_t = [t for t in range(num_shifts) if cid in support_drains_by_t[t]]
                total_burn = sum(shift_hours * support_drains_by_t[t][cid] for t in worked_t)
                if num_shifts == 3:
                    if len(worked_t) == 2 and total_burn > 1e-9:
                        off_t = 3 - worked_t[0] - worked_t[1]
                        forced_support_rest[off_t] += 1
                    elif len(worked_t) == 1 and total_burn > 1e-9:
                        flex_support_rest += 1
                elif total_burn > 1e-9:
                    rest_t = [t for t in range(num_shifts) if t not in worked_t]
                    if not rest_t:
                        sup_impossible = True
                        break
                    req_rest = (
                        int(math.ceil((total_burn - 1e-9) / dorm_gain_per_period_cfg))
                        if dorm_gain_per_period_cfg > 1e-9
                        else 99
                    )
                    if req_rest > len(rest_t):
                        sup_impossible = True
                        break
                    if len(rest_t) == 1 or req_rest == len(rest_t):
                        for rt_i in rest_t:
                            forced_support_rest[rt_i] += 1
                    else:
                        flex_support_rest += req_rest
            if sup_impossible:
                continue

            free_after_forced = [dorm_free_cap_by_t[t] - forced_support_rest[t] for t in range(num_shifts)]
            if any(f < 0 for f in free_after_forced):
                continue
            tp_max_slots = max(
                (int(tp["max_operators"]) for tp in facs_cfg.get("trading_posts", [])),
                default=0,
            )
            has_solo_tp_op = any(
                sk.buff_id == "trade_ord_pepe[000]" for op in owned_ops for sk in op.trading_skills
            )
            solo_tp_rest_savings = max(0, tp_max_slots - 1) if has_solo_tp_op else 0
            eff_prod_slots = min(prod_slots, len(owned_ops))
            if num_shifts == 3:
                min_prod_rest_needed = max(0, int(math.ceil(1.5 * eff_prod_slots)) - solo_tp_rest_savings)
            else:
                # Conservative lossless bound: at most (num_shifts - 1) shifts worked per production op
                min_prod_rest_needed = max(
                    0,
                    int(math.ceil(eff_prod_slots * num_shifts / (num_shifts - 1))) - solo_tp_rest_savings,
                )
            if (
                eff_prod_slots > 0
                and dorm_rec * shift_hours > 1e-9
                and sum(free_after_forced) - flex_support_rest < min_prod_rest_needed
            ):
                continue
            feasible_entries.append((triple, tsig, support_drains_by_t, dorm_free_cap_by_t))

        if len(feasible_entries) > target_k:
            _prewarm_single_period_scores(
                [r for entry in feasible_entries for r in entry[0][1:]]
            )
            scored_entries = [
                (sum(_score_single_period_fast(r) for r in entry[0][1:]), entry)
                for entry in feasible_entries
            ]
            scored_entries.sort(key=lambda x: -x[0])
            selected_entries: list[
                tuple[
                    tuple[CCPowerRegime, ...],
                    tuple[Any, ...],
                    list[dict[str, float]],
                    list[int],
                ]
            ] = []
            seen_alt_cc: set[tuple[Any, ...]] = set()
            chosen_ids: set[int] = set()
            for _sc_e, entry in scored_entries:
                if len(selected_entries) >= target_k:
                    break
                cc_pair_sig = tuple(
                    _cc_only_token_signature(_complete_for_preview(r)) for r in entry[0][1:]
                )
                if cc_pair_sig not in seen_alt_cc:
                    seen_alt_cc.add(cc_pair_sig)
                    selected_entries.append(entry)
                    chosen_ids.add(id(entry))
            if len(selected_entries) < target_k:
                for _sc_e, entry in scored_entries:
                    if len(selected_entries) >= target_k:
                        break
                    if id(entry) not in chosen_ids:
                        selected_entries.append(entry)
                        chosen_ids.add(id(entry))
        else:
            selected_entries = feasible_entries

        for triple, tsig, support_drains_by_t, dorm_free_cap_by_t in selected_entries:
            if tsig in seen_triple_sigs:
                continue
            seen_triple_sigs.add(tsig)

            triple_list = list(triple)
            free_cc_by_t: list[list[FlexCCCand]] = [[] for _ in range(num_shifts)]
            free_cc_slots_by_t: list[int] = [0] * num_shifts
            can_try_flex = cc_def_cfg is not None and len(owned_ops) >= total_working_slots
            if can_try_flex:
                for t in range(num_shifts):
                    reg_t = triple_list[t]
                    if (
                        len(reg_t.cc_ops) < cc_slots_cfg
                        and not _is_fixed_cc_regime(reg_t, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
                    ):
                        free_slots = cc_slots_cfg - len(reg_t.cc_ops)
                        fc_list = _build_flex_cc_candidates(reg_t, owned_ops, effective_config, free_slots)
                        free_cc_slots_by_t[t] = free_slots
                        free_cc_by_t[t] = fc_list

            # Exact pigeonhole check: Flex CC equality needs enough operator-shifts (<= max_cc_work shifts/op)
            flex_union_ids = {fc.op.char_id for lst in free_cc_by_t for fc in lst}
            flex_feasible = (
                can_try_flex
                and all(len(free_cc_by_t[t]) >= free_cc_slots_by_t[t] for t in range(num_shifts))
                and (max_cc_work * len(flex_union_ids) >= sum(free_cc_slots_by_t))
            )
            if not flex_feasible and cc_def_cfg is not None:
                # Tiny-roster fallback: stagger non-flex CC completion across shifts (<= max_cc_work shifts/op)
                free_cc_by_t = [[] for _ in range(num_shifts)]
                free_cc_slots_by_t = [0] * num_shifts
                cc_use_cnt: dict[str, int] = {}
                for reg_t in triple_list:
                    for o in reg_t.cc_ops:
                        cc_use_cnt[o.char_id] = cc_use_cnt.get(o.char_id, 0) + 1
                for t in range(num_shifts):
                    reg_t = triple_list[t]
                    if (
                        len(reg_t.cc_ops) >= cc_slots_cfg
                        or _is_fixed_cc_regime(reg_t, allow_immortal_cc_reuse=allow_immortal_cc_reuse)
                    ):
                        continue
                    old_ids = {o.char_id for o in reg_t.cc_ops}
                    forb = (
                        {o.char_id for ops in reg_t.power_assignments.values() for o in ops}
                        | {o.char_id for o in reg_t.office_ops}
                        | {o.char_id for o in reg_t.reception_ops}
                        | {o.char_id for ops in reg_t.dorm_token_ops.values() for o in ops}
                        | {cid for cid, cnt in cc_use_cnt.items() if cnt >= max_cc_work and cid not in old_ids}
                    )
                    comp_cc = _complete_cc_with_globals(
                        list(reg_t.cc_ops), owned_ops, cc_slots_cfg, forb, effective_config,
                        power_ops=reg_t.power_assignments,
                    )
                    for o in comp_cc:
                        if o.char_id not in old_ids:
                            cc_use_cnt[o.char_id] = cc_use_cnt.get(o.char_id, 0) + 1
                    triple_list[t] = _evaluate_stage2_regime(
                        reg_t.name,
                        comp_cc,
                        reg_t.power_assignments,
                        reg_t.office_ops,
                        reg_t.reception_ops,
                        [op for ops in reg_t.dorm_token_ops.values() for op in ops],
                        reg_t.assumed_dorm_count,
                        effective_config,
                        duration_hours=shift_hours,
                    )
                    support_drains_by_t[t] = _compute_regime_support_drains(
                        triple_list[t], effective_config, shift_hours
                    )
            triple_final = tuple(triple_list)

            teams_by_t: list[dict[str, list[TeamCandidate]]] = []
            extras_by_t: list[dict[str, dict[frozenset[str], Stage2TeamExtras]]] = []
            op_drains_by_t: list[dict[str, dict[frozenset[str], tuple[float, ...]]]] = []
            free_power_by_t: list[list[SupportPowerCand]] = []
            free_power_slots_by_t: list[list[str]] = []
            free_office_by_t: list[list[SupportOfficeCand]] = []
            free_rec_by_t: list[list[SupportReceptionCand]] = []

            for t, reg_t in enumerate(triple_final):
                tm, ex, dr = _get_period_data(reg_t)
                teams_by_t.append(tm)
                extras_by_t.append(ex)
                op_drains_by_t.append(dr)

                fp_ids = [
                    p_def["id"]
                    for p_def in power_list_cfg
                    if not reg_t.power_assignments.get(p_def["id"])
                ]
                has_greyy_t = any(
                    op.name == "Greyy the Lightningbearer"
                    for ops in reg_t.power_assignments.values()
                    for op in ops
                )
                pc, oc, rc = _build_free_support_candidates(
                    reg_t,
                    owned_ops,
                    effective_config,
                    shift_hours,
                    has_free_office=bool(office_def_cfg and not reg_t.office_ops),
                    has_free_rec=bool(rec_def_cfg and not reg_t.reception_ops),
                    free_power_ids=fp_ids,
                    disallow_bots_in_power=has_greyy_t,
                    effective_cc_count=(cc_slots_cfg if free_cc_slots_by_t[t] > 0 else None),
                )
                free_power_slots_by_t.append(fp_ids)
                free_power_by_t.append(pc)
                free_office_by_t.append(oc)
                free_rec_by_t.append(rc)

            m_key, m_perm, shared_cids, pure_sup_cids = _build_cyclic_milp_cache_key(
                triple=triple_final,
                templates=templates,
                teams_by_t=teams_by_t,
                free_power_by_t=free_power_by_t,
                free_power_slots_by_t=free_power_slots_by_t,
                free_office_by_t=free_office_by_t,
                free_rec_by_t=free_rec_by_t,
                support_drains_by_t=support_drains_by_t,
                dorm_free_cap_by_t=dorm_free_cap_by_t,
                shift_hours=shift_hours,
                max_morale=max_morale_cfg,
                dorm_gain_per_period=dorm_gain_per_period_cfg,
                free_cc_by_t=free_cc_by_t,
                free_cc_slots_by_t=free_cc_slots_by_t,
                dorm_token_holders=dorm_tok_ops,
            )
            collected_entries.append((triple_final, support_drains_by_t, m_key, m_perm, pure_sup_cids))
            if m_key not in unique_milp_tasks:
                unique_milp_tasks[m_key] = {
                    "triple": triple_final,
                    "teams_by_t": teams_by_t,
                    "extras_by_t": extras_by_t,
                    "op_drains_by_t": op_drains_by_t,
                    "support_drains_by_t": support_drains_by_t,
                    "dorm_free_cap_by_t": dorm_free_cap_by_t,
                    "free_power_by_t": free_power_by_t,
                    "free_power_slots_by_t": free_power_slots_by_t,
                    "free_office_by_t": free_office_by_t,
                    "free_rec_by_t": free_rec_by_t,
                    "free_cc_by_t": free_cc_by_t,
                    "free_cc_slots_by_t": free_cc_slots_by_t,
                    "dorm_token_holders": dorm_tok_ops,
                    "m_perm": m_perm,
                    "shared_cids": shared_cids,
                    "pure_sup_cids": pure_sup_cids,
                }

    # Phase B: solve all unique cyclic MILPs (in parallel across CPU cores when workers > 1)
    milp_time_limit_ms = 45000 if num_shifts >= 4 else 30000

    def _run_unique_task(
        item: tuple[tuple[Any, ...], dict[str, Any]],
    ) -> tuple[
        tuple[Any, ...],
        tuple[
            tuple[int, ...],
            list[dict[str, tuple[OwnedOperator, ...]]],
            list[set[str]],
            dict[tuple[tuple[int, ...], Any], list[tuple[int, ...]]],
            list[dict[str, tuple[OwnedOperator, ...]]],
        ]
        | None,
    ]:
        m_key, task = item
        solved = _solve_cyclic_milp_model(
            shift_hours=shift_hours,
            templates=templates,
            teams_by_t=task["teams_by_t"],
            extras_by_t=task["extras_by_t"],
            op_drains_by_t=task["op_drains_by_t"],
            support_drains_by_t=task["support_drains_by_t"],
            dorm_free_cap_by_t=task["dorm_free_cap_by_t"],
            config=effective_config,
            time_limit_ms=milp_time_limit_ms,
            free_power_by_t=task["free_power_by_t"],
            free_power_slots_by_t=task["free_power_slots_by_t"],
            free_office_by_t=task["free_office_by_t"],
            free_rec_by_t=task["free_rec_by_t"],
            free_cc_by_t=task["free_cc_by_t"],
            free_cc_slots_by_t=task["free_cc_slots_by_t"],
            dorm_token_holders=task["dorm_token_holders"],
            drone_lmd_value=drone_lmd_value,
            regimes_by_t=list(task["triple"]),
        )
        if solved is None:
            return m_key, None
        prod_assigns, rest_by_t, sup_assigns = solved
        t_perm = task["m_perm"]
        t_shared = task["shared_cids"]
        t_pure = task["pure_sup_cids"]
        t_sup_drains = task["support_drains_by_t"]
        c_rest_shared = [r & t_shared for r in rest_by_t]
        c_pure_rest_by_pat: dict[tuple[tuple[int, ...], Any], list[tuple[int, ...]]] = {}
        for cid in t_pure:
            pat = _pure_support_rest_pattern(
                cid,
                t_perm,
                t_sup_drains,
                shift_hours,
                max_morale_cfg,
                dorm_gain_per_period_cfg,
            )
            if pat is None:
                continue
            rest_idx_tuple = tuple(i for i in range(num_shifts) if cid in rest_by_t[t_perm[i]])
            c_pure_rest_by_pat.setdefault(pat, []).append(rest_idx_tuple)
        return (
            m_key,
            (
                t_perm,
                [dict(d) for d in prod_assigns],
                c_rest_shared,
                c_pure_rest_by_pat,
                [dict(d) for d in sup_assigns],
            ),
        )

    unique_tasks_list = list(unique_milp_tasks.items())
    workers = _resolve_worker_count(max_workers, len(unique_tasks_list))
    if workers <= 1:
        for item in unique_tasks_list:
            m_key, packed = _run_unique_task(item)
            milp_cache[m_key] = packed
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for m_key, packed in ex.map(_run_unique_task, unique_tasks_list):
                milp_cache[m_key] = packed

    # Phase C: deterministic remap, post-processing, 10-cycle verification & ranking
    for triple, support_drains_by_t, m_key, m_perm, pure_sup_cids in collected_entries:
        cached_milp = milp_cache.get(m_key)
        if cached_milp is None:
            continue
        cached_perm, c_prod, c_rest_shared, c_pure_rest_by_pat, c_sup = cached_milp
        src_to_dst = {cached_perm[i]: m_perm[i] for i in range(num_shifts)}
        prod_assigns = [{} for _ in range(num_shifts)]
        sup_assigns = [{} for _ in range(num_shifts)]
        rest_by_t = [set() for _ in range(num_shifts)]
        for t_src in range(num_shifts):
            t_dst = src_to_dst[t_src]
            prod_assigns[t_dst] = dict(c_prod[t_src])
            sup_assigns[t_dst] = dict(c_sup[t_src])
            rest_by_t[t_dst].update(c_rest_shared[t_src])
        avail_by_pat = {k: list(v) for k, v in c_pure_rest_by_pat.items()}
        for cid in pure_sup_cids:
            pat = _pure_support_rest_pattern(
                cid,
                m_perm,
                support_drains_by_t,
                shift_hours,
                max_morale_cfg,
                dorm_gain_per_period_cfg,
            )
            if pat is None:
                continue
            rest_idx_tuple = avail_by_pat[pat].pop()
            for r_idx in rest_idx_tuple:
                rest_by_t[m_perm[r_idx]].add(cid)

        full_shifts: list[dict[str, tuple[OwnedOperator, ...]]] = []
        for t in range(num_shifts):
            reg_t = triple[t]
            prod_t = prod_assigns[t]
            sup_t = sup_assigns[t]
            other_work_ids = {
                op.char_id
                for t2 in range(num_shifts)
                if t2 != t
                for d_map in (prod_assigns[t2], sup_assigns[t2])
                for ops in d_map.values()
                for op in ops
            }
            used_t = (
                set(reg_t.reserved_ids)
                | set(rest_by_t[t])
                | other_work_ids
                | {op.char_id for ops in prod_t.values() for op in ops}
                | {op.char_id for ops in sup_t.values() for op in ops}
            )
            prod_t = _fill_partial_rooms(prod_t, facilities_ordered, owned_ops, used_t)
            packed_t = _pack_cyclic_period_assignment(
                reg_t,
                prod_t,
                rest_by_t[t],
                owned_ops,
                effective_config,
                extra_support=sup_t,
                dorm_token_holder_ids=dorm_tok_holder_ids,
            )
            full_shifts.append(packed_t)

        extra_pinned_by_t = [rest_by_t[t] & dorm_tok_holder_ids for t in range(num_shifts)]
        full_shifts = _backfill_cyclic_free_support(
            full_shifts,
            triple,
            owned_ops,
            effective_config,
            shift_hours=shift_hours,
            drone_lmd_value=drone_lmd_value,
            extra_pinned_by_t=extra_pinned_by_t,
        )

        full_shifts = _backfill_cyclic_cc(
            full_shifts,
            owned_ops,
            effective_config,
            shift_hours=shift_hours,
            drone_lmd_value=drone_lmd_value,
            triple=triple,
            extra_pinned_by_t=extra_pinned_by_t,
        )

        ev = evaluate_full_cyclic_schedule(
            full_shifts,
            shift_hours=shift_hours,
            config=effective_config,
            drone_lmd_value=drone_lmd_value,
            sim_cycles=10,
        )
        if ev.steady_state_feasible:
            if best_eval is None or _schedule_rank_key(ev) > _schedule_rank_key(best_eval):
                best_eval = ev

    if best_eval is None:
        empty = {f["id"]: () for f in facilities_ordered}
        return evaluate_full_cyclic_schedule(
            [dict(empty) for _ in range(num_shifts)],
            shift_hours=shift_hours,
            config=effective_config,
            drone_lmd_value=drone_lmd_value,
            sim_cycles=10,
        )
    return best_eval


def optimize_cyclic_three_shifts(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float = 12.0,
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    allow_immortal_cc_reuse: bool = True,
    max_regimes: int | None = None,
    eval_cache: dict[tuple[Any, ...], Any] | None = None,
    max_workers: int | None = None,
) -> FullCyclicEvaluation:
    """Optimize a 3-period cyclic full-base schedule (backward-compatible wrapper around optimize_cyclic_shifts)."""
    return optimize_cyclic_shifts(
        owned_ops,
        config,
        shift_hours=shift_hours,
        num_shifts=3,
        focus=focus,
        drone_lmd_value=drone_lmd_value,
        allow_immortal_cc_reuse=allow_immortal_cc_reuse,
        max_regimes=max_regimes,
        eval_cache=eval_cache,
        max_workers=max_workers,
    )
