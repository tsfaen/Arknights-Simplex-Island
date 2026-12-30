"""Cyclic 3-shift full-base MILP optimizer with 20-slot Dormitory cap and 10-cycle verification."""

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
    Stage2TeamExtras,
    SupportOfficeCand,
    SupportPowerCand,
    SupportReceptionCand,
    _TOKEN_OFFICE_TAG_TO_DEMAND,
    _add_milp_drone_valuation_terms,
    _add_stage2_cross_room_terms,
    _add_support_faction_terms,
    _build_free_support_candidates,
    _build_local_team_context,
    _cc_only_token_signature,
    _clean_full_base_context,
    _collect_locked_stationed_names,
    _compute_stage2_team_extras,
    _discover_cc_groups,
    _discover_dorm_token_ops,
    _discover_office_op,
    _room_token_cache_key,
    _discover_reception_ops,
    _eval_power_op_score,
    _evaluate_stage2_regime,
    _has_tf_skill,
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


def _compute_regime_support_drains(
    reg: CCPowerRegime,
    config: dict[str, Any],
    duration_hours: float,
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
    drains: dict[str, float] = {}

    if cc_def and reg.cc_ops:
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


def _backfill_cyclic_free_support(
    full_shifts: list[dict[str, tuple[OwnedOperator, ...]]],
    triple: tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    *,
    shift_hours: float,
    drone_lmd_value: float,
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


def _cc_sec_bonus(op: OwnedOperator) -> float:
    """Secondary utility score for filling open Control Center slots."""
    sc = 0.0
    for sk in op.skills_for_room("CONTROL"):
        info = parse_control_skill(sk)
        sc += info.dorm_all_rec * 10.0 + (-info.cc_all_drain_mod) * 5.0 + (-info.other_room_drain_mod) * 8.0
        if sk.buff_id.startswith(("control_upMeetingSpeed", "control_train_spd", "control_hire_spd")):
            sc += max(1.0, float(sk.base_efficiency)) * 0.1
    return sc


def _backfill_cyclic_cc(
    full_shifts: list[dict[str, tuple[OwnedOperator, ...]]],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    *,
    shift_hours: float,
    drone_lmd_value: float,
    triple: tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime] | None = None,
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
        {op.char_id for ops in triple[t].dorm_token_ops.values() for op in ops}
        if triple is not None and t < len(triple)
        else set()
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


def _build_cyclic_support_triples(
    reg_main: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float,
    allow_immortal_cc_reuse: bool = True,
    max_dorm_holders: int | None = None,
    max_alt_variants: int | None = 2,
) -> list[tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime]]:
    """Build up to max_alt_variants 3-period support triples with valid staggered rest."""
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

    demand = _owned_token_demand(owned_ops)
    all_dorm_holders = _discover_dorm_token_ops(owned_ops, demand=demand)
    holder_cap = assumed_dorm_count if max_dorm_holders is None else min(assumed_dorm_count, max(0, max_dorm_holders))
    active_dorm = all_dorm_holders[:holder_cap] if total_dorm_slots > 0 else []
    active_dorm_ids = {op.char_id for op in active_dorm}

    work_pool = [op for op in owned_ops if op.char_id not in active_dorm_ids]
    is_immortal = allow_immortal_cc_reuse and reg_main.cc_max_drain == 0.0 and len(reg_main.cc_ops) > 0
    has_lancet_in_main = any(
        op.name == "Lancet-2" for ops in reg_main.power_assignments.values() for op in ops
    )
    has_wild_mane = any(op.name == "Wild Mane" for op in owned_ops)
    is_eun_robot_reg = reg_main.tokens.effective_power_plants > len(power_list)

    off_tag_main = ""
    if not is_immortal:
        for op in reg_main.office_ops:
            for sk in op.skills_for_room("HIRE"):
                tag = parse_office_skill(sk).special_tag
                if tag in ("whisperain_pi", "mulberry_wp", "bassline_sr"):
                    off_tag_main = tag
                    break
    else:
        off_tag_main = "whisperain_pi"

    locked_off_ids: set[str] = set()
    if office_def and off_tag_main in _TOKEN_OFFICE_TAG_TO_DEMAND and _TOKEN_OFFICE_TAG_TO_DEMAND[off_tag_main] in demand:
        locked_off_ids = {
            op.char_id
            for op in reg_main.office_ops
            if op.char_id not in active_dorm_ids
            and any(parse_office_skill(sk).special_tag == off_tag_main for sk in op.skills_for_room("HIRE"))
        }

    cc_slots = int(cc_def["max_operators"]) if cc_def else 0
    cc_main = tuple(op for op in reg_main.cc_ops if op.char_id not in active_dorm_ids)
    cc_main_ids = {op.char_id for op in cc_main}

    cc_triples: list[tuple[tuple[OwnedOperator, ...], tuple[OwnedOperator, ...], tuple[OwnedOperator, ...]]] = []

    if is_immortal:
        cc_triples.append((cc_main, cc_main, cc_main))
    else:
        # Do NOT exclude non-token Power (e.g. Greyy the Lightningbearer) or Reception ops when discovering Shift B CC archetypes
        cc_b_forbidden = cc_main_ids | active_dorm_ids | locked_off_ids
        alt_regs = generate_stage2_regimes(
            owned_ops,
            config,
            forbidden_ids=frozenset(cc_b_forbidden),
            reusable_dorm_ops=active_dorm,
            max_regimes=None,
        )

        # Rank Shift B CC archetypes strictly by CC-only synergy value (Power is staggered separately)
        def _alt_cc_rank(r: CCPowerRegime) -> tuple[bool, bool, float, float, float]:
            t = r.tokens
            is_unbacked_eun = (not has_lancet_in_main) and r.is_eunectes_automation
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
        seen_cc_sigs: set[tuple[frozenset[str], frozenset[str], frozenset[str]]] = set()

        def _build_cc_variant(alt_cc_ops: tuple[OwnedOperator, ...]) -> None:
            alt_disjoint = [
                op
                for op in alt_cc_ops
                if op.char_id not in active_dorm_ids
                and op.char_id not in cc_main_ids
                and (has_lancet_in_main or not _is_eunectes_power_bot(op))
            ]
            if len(cc_main) >= 4 and len(alt_disjoint) >= 2:
                core_3 = cc_main[:3]
                flex_2 = cc_main[3:]
                core_has_global = any(
                    parse_control_skill(sk).global_tp_eff > 0
                    or parse_control_skill(sk).global_fac_eff > 0
                    or parse_control_skill(sk).special_tag == "lgd_global_fac_3"
                    for op in core_3
                    for sk in op.skills_for_room("CONTROL")
                )

                alt_groups = _discover_cc_groups(alt_disjoint)
                karlan_ids = {o.char_id for o in alt_groups["karlan"]}
                babel_ids = {o.char_id for o in alt_groups["babel"]}
                has_karlan_pair = len(karlan_ids) >= 2
                has_babel_pair = len(babel_ids) >= 2

                def _alt_key(op: OwnedOperator) -> tuple[int, bool, bool, bool, str]:
                    if core_has_global:
                        if has_babel_pair and op.char_id in babel_ids:
                            pair_rank = 0
                        elif has_karlan_pair and op.char_id in karlan_ids:
                            pair_rank = 1
                        else:
                            pair_rank = 2
                    else:
                        if has_karlan_pair and op.char_id in karlan_ids:
                            pair_rank = 0
                        elif has_babel_pair and op.char_id in babel_ids:
                            pair_rank = 1
                        else:
                            pair_rank = 2
                    infos = [parse_control_skill(sk) for sk in op.skills_for_room("CONTROL")]
                    is_global_only = any(i.global_tp_eff > 0 or i.global_fac_eff > 0 for i in infos) and not any(
                        i.special_tag in ("wisadel_babel", "mlynar_business", "gnosis_karlan", "reignfrost_karlan")
                        for i in infos
                    )
                    is_synergy = op.char_id in babel_ids or op.char_id in karlan_ids or any(
                        i.special_tag in ("wisadel_babel", "mlynar_business", "gnosis_karlan", "reignfrost_karlan")
                        for i in infos
                    )
                    is_drain_red = any(i.cc_all_drain_mod < 0 for i in infos)
                    if core_has_global:
                        return (pair_rank, is_global_only, not is_synergy, not is_drain_red, op.name)
                    return (pair_rank, not is_synergy, is_global_only, not is_drain_red, op.name)

                alt_disjoint.sort(key=_alt_key)
                alt_2 = tuple(alt_disjoint[:2])
                cc2_seed = list(flex_2) + list(alt_2)
                cc2_seed_ids = {op.char_id for op in cc2_seed}
                excl_extra = (
                    active_dorm_ids
                    | {op.char_id for op in core_3}
                    | cc2_seed_ids
                    | locked_off_ids
                )
                alt_rest = [op for op in alt_disjoint[2:] if not _is_eunectes_power_bot(op) and op.char_id not in excl_extra]
                seen_extra = {op.char_id for op in alt_rest}
                for op in work_pool:
                    if op.char_id in excl_extra or op.char_id in seen_extra or _has_tf_skill(op) or _is_eunectes_power_bot(op):
                        continue
                    if not op.skills_for_room("CONTROL"):
                        continue
                    alt_rest.append(op)
                    seen_extra.add(op.char_id)

                scored_extra: list[tuple[float, float, str, OwnedOperator]] = []
                for op in alt_rest:
                    est_val = _estimate_cc_extra_value(cc2_seed, op, config, power_ops=None)
                    drain_est = sum(
                        parse_control_skill(sk).self_drain_mod + parse_control_skill(sk).cc_all_drain_mod
                        for sk in op.skills_for_room("CONTROL")
                    )
                    scored_extra.append((-est_val, drain_est, op.name, op))
                scored_extra.sort()
                alt_extra = tuple(row[3] for row in scored_extra[: max(0, cc_slots - len(flex_2) - len(alt_2))])
                cc_0 = core_3 + flex_2
                cc_1 = core_3 + alt_2
                cc_2_base = list(flex_2) + list(alt_2) + list(alt_extra)
                if len(cc_2_base) < cc_slots:
                    cc_2 = _pad_cc_ops(
                        cc_2_base,
                        work_pool,
                        cc_slots,
                        forbidden_ids=(
                            active_dorm_ids
                            | {op.char_id for op in core_3}
                            | locked_off_ids
                        ),
                    )
                else:
                    cc_2 = tuple(cc_2_base[:cc_slots])
            else:
                cc_0 = cc_main
                cc_1 = cc_main
                cc_2 = tuple(alt_disjoint)

            sig = (
                frozenset(o.char_id for o in cc_0),
                frozenset(o.char_id for o in cc_1),
                frozenset(o.char_id for o in cc_2),
            )
            if sig not in seen_cc_sigs:
                seen_cc_sigs.add(sig)
                cc_triples.append((cc_0, cc_1, cc_2))

        for alt_r in alt_regs_dedup:
            if max_alt_variants is not None and len(cc_triples) >= max(1, max_alt_variants):
                break
            _build_cc_variant(alt_r.cc_ops)
        if not cc_triples:
            _build_cc_variant(())

    max_morale = float(config["morale"]["max_morale"])
    dorm_rec = float(config["morale"]["dorm_recovery_per_hour"])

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

    def _keep_token_power_only(
        raw_pa: dict[str, tuple[OwnedOperator, ...]],
        cc_t: tuple[OwnedOperator, ...],
        off_t: tuple[OwnedOperator, ...],
    ) -> dict[str, tuple[OwnedOperator, ...]]:
        out: dict[str, tuple[OwnedOperator, ...]] = {}
        for p_def in power_list:
            pid = p_def["id"]
            kept: list[OwnedOperator] = []
            for op in raw_pa.get(pid, ()):
                if op.name in ("Lancet-2", "Greyy the Lightningbearer") and (is_eun_robot_reg or op.name == "Greyy the Lightningbearer"):
                    kept.append(op)
                elif op.name == "'Justice Knight'" and has_wild_mane:
                    kept.append(op)
                elif is_eun_robot_reg and op.name in OPERATION_PLATFORM_NAMES and reg_main.is_eunectes_automation:
                    kept.append(op)
            out[pid] = tuple(kept)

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
                    excl_ids = (
                        {op.char_id for op in cc_t}
                        | {op.char_id for op in off_t}
                        | {op.char_id for ops in out.values() for op in ops}
                    )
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

    triples_out: list[tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime]] = []
    for v_idx, (cc_0, cc_1, cc_2) in enumerate(cc_triples):
        cc_0_ids = {op.char_id for op in cc_0}
        cc_1_ids = {op.char_id for op in cc_1}
        cc_2_ids = {op.char_id for op in cc_2}

        # Office: ONLY lock token-producing Office op when its token is actually demanded; else MILP chooses!
        off_0: tuple[OwnedOperator, ...] = ()
        off_1: tuple[OwnedOperator, ...] = ()
        off_2: tuple[OwnedOperator, ...] = ()
        if office_def and locked_off_ids:
            cand_tok_off = tuple(
                op
                for op in reg_main.office_ops
                if op.char_id in locked_off_ids and op.char_id not in cc_0_ids
            )
            if cand_tok_off:
                off_0 = cand_tok_off
                off_1 = tuple(op for op in off_0 if op.char_id not in cc_1_ids)
        off_0_ids = {op.char_id for op in off_0}
        off_1_ids = {op.char_id for op in off_1}
        off_2_ids = {op.char_id for op in off_2}

        # Reception: solved directly inside MILP (zero hardcoded Laios/Iana preference)
        rec_0: tuple[OwnedOperator, ...] = ()
        rec_1: tuple[OwnedOperator, ...] = ()
        rec_2: tuple[OwnedOperator, ...] = ()

        # Power: ONLY lock token-critical Power Plant operators (Lancet-2, Greyy alt, Justice Knight w/ Wild Mane, robot count)
        p_excl_0 = cc_0_ids | off_0_ids
        p_excl_1 = cc_1_ids | off_1_ids
        p_excl_2 = cc_2_ids | off_2_ids
        raw_pa_0, raw_pa_1, raw_pa_2 = _pick_staggered_power(
            work_pool, power_list, reg_main.power_assignments, p_excl_0, p_excl_1, p_excl_2, is_immortal
        )
        pa_0 = _keep_token_power_only(raw_pa_0, cc_0, off_0)
        pa_1 = _keep_token_power_only(raw_pa_1, cc_1, off_1)
        pa_2 = _keep_token_power_only(raw_pa_2, cc_2, off_2)

        tag_suffix = "" if v_idx == 0 else f"_v{v_idx}"
        regs: list[CCPowerRegime] = []
        for t, (cc_t, pa_t, off_t, rec_t) in enumerate(
            ((cc_0, pa_0, off_0, rec_0), (cc_1, pa_1, off_1, rec_1), (cc_2, pa_2, off_2, rec_2))
        ):
            regs.append(
                _evaluate_stage2_regime(
                    f"{reg_main.name}{tag_suffix}_c{t}",
                    cc_t,
                    pa_t,
                    off_t,
                    rec_t,
                    active_dorm,
                    assumed_dorm_count,
                    config,
                    duration_hours=shift_hours,
                )
            )

        # Check whether any fixed support op burns too much morale for its assigned periods
        # (e.g., low dorm recovery configs): drop its last worked period cleanly.
        s_drains = [_compute_regime_support_drains(r, config, shift_hours) for r in regs]
        all_sids = {cid for sd in s_drains for cid in sd}
        overloaded_by_t: list[set[str]] = [set(), set(), set()]
        for cid in all_sids:
            worked_t = [t for t in range(3) if cid in s_drains[t]]
            total_burn = sum(shift_hours * s_drains[t][cid] for t in worked_t)
            rest_periods = 3 - len(worked_t)
            if total_burn > max_morale + 1e-6 or total_burn > rest_periods * dorm_rec * shift_hours + 1e-6:
                if len(worked_t) >= 2:
                    overloaded_by_t[worked_t[-1]].add(cid)
                elif worked_t:
                    overloaded_by_t[worked_t[0]].add(cid)

        for t in range(3):
            drop_ids = overloaded_by_t[t]
            if not drop_ids:
                continue
            rt = regs[t]
            new_cc = tuple(op for op in rt.cc_ops if op.char_id not in drop_ids)
            new_pa = {
                pid: tuple(op for op in ops if op.char_id not in drop_ids)
                for pid, ops in rt.power_assignments.items()
            }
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
            s_drains[t] = _compute_regime_support_drains(regs[t], config, shift_hours)

            # Re-pad dropped Control Center slot(s) with morale-safe spare CC operators before MILP
            if cc_def and len(new_cc) < cc_slots:
                has_lancet_t = any(
                    op.name == "Lancet-2" for ops in new_pa.values() for op in ops
                )
                max_one_shift_drain = min(max_morale, 2.0 * dorm_rec * shift_hours) / shift_hours
                forbidden_pad = (
                    active_dorm_ids
                    | locked_off_ids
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
                        for t2 in range(3)
                        if t2 != t and op.char_id in {o.char_id for o in regs[t2].cc_ops}
                    )
                    if worked_other_cc >= 2:
                        continue
                    worked_other_all = sum(
                        1 for t2 in range(3) if t2 != t and op.char_id in s_drains[t2]
                    )
                    if worked_other_all >= 2:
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
                    trial_sd = [sd_try if i == t else s_drains[i] for i in range(3)]
                    morale_ok = True
                    for cid_chk in {cid for sd in trial_sd for cid in sd}:
                        wt = [i for i in range(3) if cid_chk in trial_sd[i]]
                        burn = sum(shift_hours * trial_sd[i][cid_chk] for i in wt)
                        rest_p = 3 - len(wt)
                        if burn > max_morale + 1e-6 or burn > rest_p * dorm_rec * shift_hours + 1e-6:
                            morale_ok = False
                            break
                    if not morale_ok:
                        continue
                    new_cc = trial_cc
                    regs[t] = trial_reg
                    s_drains[t] = sd_try
                    forbidden_pad.add(cand.char_id)

        # Pass-2 carry-over morale for consecutive support shifts (e.g., Dusk/Ling 12-morale threshold)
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

        triples_out.append((regs[0], regs[1], regs[2]))

    return triples_out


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
    drone_lmd_value: float = 0.0,
    regimes_by_t: list[CCPowerRegime] | None = None,
) -> tuple[
    list[dict[str, tuple[OwnedOperator, ...]]],
    list[set[str]],
    list[dict[str, tuple[OwnedOperator, ...]]],
] | None:
    """Solve 3-period cyclic MILP jointly across TP, Factories, and free Power/Office/Reception slots."""
    num_shifts = len(teams_by_t)
    tpl_by_key = {t.key: t for t in templates}
    all_fids = [fid for tpl in templates for fid in tpl.facility_ids]
    morale_cfg = config["morale"]
    max_morale = float(morale_cfg["max_morale"])
    dorm_rec = float(morale_cfg["dorm_recovery_per_hour"])
    dorm_gain_per_period = dorm_rec * shift_hours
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
    pwr_vars_by_t: list[list[tuple[SupportPowerCand, Any]]] = [[] for _ in range(num_shifts)]
    off_vars_by_t: list[list[tuple[SupportOfficeCand, Any]]] = [[] for _ in range(num_shifts)]
    rec_vars_by_t: list[list[tuple[SupportReceptionCand, Any]]] = [[] for _ in range(num_shifts)]
    op_work_vars: dict[tuple[str, int], list[Any]] = {}
    op_drain_terms: dict[tuple[str, int], list[tuple[float, Any]]] = {}
    cid_op_map: dict[str, OwnedOperator] = {}
    all_var_cids: set[str] = set()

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
    all_cids = all_var_cids | all_support_cids

    rest_vars: dict[tuple[str, int], Any] = {}
    dorm_usage_by_t: list[list[Any]] = [[] for _ in range(num_shifts)]
    active_cids: list[str] = []

    # Pass 1: create rest variables for all active operators so Gladiia & Dorm-faction coupling see the full set
    for cid in all_cids:
        # Skip fixed 0-drain support ops (e.g., immortal R6 CC)
        fixed_drain_total = sum(support_drains_by_t[t].get(cid, 0.0) * shift_hours for t in range(num_shifts))
        has_prod = any((cid, t) in op_work_vars for t in range(num_shifts))
        if not has_prod and fixed_drain_total <= 1e-9:
            continue
        active_cids.append(cid)
        for t in range(num_shifts):
            w_vars = op_work_vars.get((cid, t), [])
            if cid in support_drains_by_t[t]:
                # Fixed support op works in period t (cannot also rest or work in TP/Fac)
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

    # Pass 2: build cycle morale balance, Dorm-AH Gladiia offset, and valid LP strengthening cuts
    for cid in active_cids:
        total_burn_terms: list[Any] = []
        total_rec_terms: list[Any] = []
        gladiia_burn_by_t: dict[int, Any] = {}
        for t in range(num_shifts):
            is_fixed = cid in support_drains_by_t[t]
            if is_fixed:
                d_fix = round(support_drains_by_t[t][cid] * shift_hours, 6)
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
                    if d_fix > 0:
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
                        for ops in regimes_by_t[t].dorm_token_ops.values()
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
                    total_burn_terms.append(g_burn_t)
                    gladiia_burn_by_t[t] = g_burn_t
                elif d_fix > 0:
                    total_burn_terms.append(d_fix)
            else:
                r_var = rest_vars[(cid, t)]
                total_rec_terms.append(dorm_gain_per_period * r_var)
                for d_coeff, xv in op_drain_terms.get((cid, t), []):
                    if d_coeff > 0:
                        total_burn_terms.append(d_coeff * xv)

        if total_burn_terms:
            burn_expr = solver.Sum(total_burn_terms)
            # Infinite-horizon cyclic balance: morale burned per cycle <= morale recovered in Dorms
            if total_rec_terms:
                solver.Add(burn_expr <= solver.Sum(total_rec_terms))
                # Valid LP strengthening cut: burning >0 morale on shift t_w requires resting on some t2 != t_w
                for t_w in range(num_shifts):
                    other_r = [
                        rest_vars[(cid, t2)]
                        for t2 in range(num_shifts)
                        if t2 != t_w and (cid, t2) in rest_vars
                    ]
                    if t_w in gladiia_burn_by_t:
                        if other_r and max_morale > 1e-9:
                            solver.Add(solver.Sum(other_r) >= gladiia_burn_by_t[t_w] / max_morale)
                    elif cid in support_drains_by_t[t_w]:
                        if support_drains_by_t[t_w][cid] > 1e-9 and other_r:
                            solver.Add(solver.Sum(other_r) >= 1)
                    else:
                        pos_w = [xv for d_c, xv in op_drain_terms.get((cid, t_w), []) if d_c > 1e-9]
                        if pos_w:
                            if other_r:
                                solver.Add(solver.Sum(other_r) >= solver.Sum(pos_w))
                            else:
                                solver.Add(solver.Sum(pos_w) == 0)
            else:
                solver.Add(burn_expr <= 0.0)
            # No intra-cycle depletion below 0 morale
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

        fillers: list[OwnedOperator] = []
        seen_fill: set[str] = set()
        # 1. All MILP-selected resting operators MUST get a Dorm slot
        for cid in sorted(rest_ids):
            if cid not in working_ids and cid not in dedicated_ids and cid not in seen_fill and cid in by_id:
                fillers.append(by_id[cid])
                seen_fill.add(cid)
        # 2. Fill remaining Dorm slots with non-working real operators so dorm_operators_count matches regime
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
    cc_ids = frozenset(o.char_id for o in reg.cc_ops)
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
    return (cc_ids, locked_off_ids, has_lancet, has_greyy_alt, has_pudding_2bots, eff_pp_boosted)


_LOCKED_CROSS_ROOM_NAMES: frozenset[str] = frozenset({"Ines", "W", "Ulpianus", "Vigil"})


def _pure_support_rest_pattern(
    cid: str,
    perm: tuple[int, int, int],
    support_drains_by_t: list[dict[str, float]],
    shift_hours: float,
    max_morale: float,
    dorm_gain_per_period: float,
) -> tuple[tuple[int, ...], int] | None:
    """Return canonical (worked_indices, required_rest_periods) for a pure support operator, or None if 0-drain."""
    total_burn = sum(support_drains_by_t[p].get(cid, 0.0) * shift_hours for p in perm)
    if total_burn <= 1e-9:
        return None
    worked_idx = tuple(idx for idx, p in enumerate(perm) if cid in support_drains_by_t[p])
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
    triple: tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime],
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
) -> tuple[tuple[Any, ...], tuple[int, int, int], set[str], list[str]]:
    """Build a canonical 6-permutation cache key for an exact 3-period cyclic MILP subproblem."""
    all_var_cids: set[str] = set()
    for t in range(3):
        for tpl in templates:
            for tc in teams_by_t[t][tpl.key]:
                all_var_cids.update(tc.op_ids)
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
    shared_cids = all_var_cids | gladiia_cids | faction_sup_cids

    period_fp: list[tuple[Any, ...]] = []
    for t in range(3):
        reg_t = triple[t]
        locked_cross = tuple(sorted(_collect_locked_stationed_names(reg_t) & _LOCKED_CROSS_ROOM_NAMES))
        has_gladiia = any(
            any(sk.buff_id == "control_mp_aegir1[000]" for sk in op.skills_for_room("CONTROL"))
            for op in reg_t.cc_ops
        )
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
    best_perm: tuple[int, int, int] = (0, 1, 2)
    for perm in permutations((0, 1, 2)):
        p_fps = tuple(period_fp[p] for p in perm)
        shared_sup_fp = tuple(
            (cid, tuple(round(support_drains_by_t[p].get(cid, -1.0), 4) for p in perm))
            for cid in shared_sup_cids
        )
        pure_sup_patterns: list[tuple[tuple[int, ...], int]] = []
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
    """Optimize a 3-period cyclic full-base schedule (e.g. 3x12h or 3x8h) with exact 20-slot Dorm cap."""
    if shift_hours <= 0:
        raise ValueError("shift_hours must be > 0.")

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
    demanded_dorm_holders = _discover_dorm_token_ops(owned_ops, demand=demand)
    n_dh = len(demanded_dorm_holders)
    best_eval: FullCyclicEvaluation | None = None
    office_def_cfg = facs_cfg.get("office")
    rec_def_cfg = facs_cfg.get("reception")
    single_period_score_cache: dict[tuple[Any, ...], float] = {}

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
            tm = {
                tpl.key: generate_room_teams_full(
                    owned_ops,
                    tpl.representative,
                    reg_t.tokens,
                    effective_config,
                    syn_flags,
                    excluded_ids=reg_t.reserved_ids,
                    duration_hours=shift_hours,
                    max_teams=60,
                    max_candidates=28,
                    regime_elite_facs=reg_t.regime_elite_facs,
                    regime_sui_facs=reg_t.regime_sui_facs,
                    cap_window_hours=shift_hours,
                    eval_cache=eval_cache,
                )
                for tpl in templates
            }
            ckey = _build_fast_period_key(reg_t, tm)
            if ckey in single_period_score_cache or ckey in pending:
                continue
            ex = {
                tpl.key: _compute_stage2_team_extras(
                    tm[tpl.key],
                    tpl.representative,
                    reg_t.tokens,
                    effective_config,
                    duration_hours=shift_hours,
                    regime_elite_facs=reg_t.regime_elite_facs,
                    regime_sui_facs=reg_t.regime_sui_facs,
                    cap_window_hours=shift_hours,
                )
                for tpl in templates
            }
            pending[ckey] = (ckey, reg_t, tm, ex)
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
        tm = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg_t.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg_t.reserved_ids,
                duration_hours=shift_hours,
                max_teams=60,
                max_candidates=28,
                regime_elite_facs=reg_t.regime_elite_facs,
                regime_sui_facs=reg_t.regime_sui_facs,
                cap_window_hours=shift_hours,
                eval_cache=eval_cache,
            )
            for tpl in templates
        }
        ckey = _build_fast_period_key(reg_t, tm)
        cached_sc = single_period_score_cache.get(ckey)
        if cached_sc is not None:
            return cached_sc
        ex = {
            tpl.key: _compute_stage2_team_extras(
                tm[tpl.key],
                tpl.representative,
                reg_t.tokens,
                effective_config,
                duration_hours=shift_hours,
                regime_elite_facs=reg_t.regime_elite_facs,
                regime_sui_facs=reg_t.regime_sui_facs,
                cap_window_hours=shift_hours,
            )
            for tpl in templates
        }
        _ck, sc_t = _eval_fast_period_task((ckey, reg_t, tm, ex))
        single_period_score_cache[ckey] = sc_t
        return sc_t

    seen_triple_sigs: set[tuple[Any, ...]] = set()
    max_morale_cfg = float(effective_config["morale"]["max_morale"])
    dorm_gain_per_period_cfg = dorm_rec * shift_hours
    collected_entries: list[
        tuple[
            tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime],
            list[dict[str, float]],
            tuple[Any, ...],
            tuple[int, int, int],
            list[str],
        ]
    ] = []
    unique_milp_tasks: dict[tuple[Any, ...], dict[str, Any]] = {}
    milp_cache: dict[
        tuple[Any, ...],
        tuple[
            tuple[int, int, int],
            list[dict[str, tuple[OwnedOperator, ...]]],
            list[set[str]],
            dict[tuple[tuple[int, ...], int], list[tuple[int, ...]]],
            list[dict[str, tuple[OwnedOperator, ...]]],
        ]
        | None,
    ] = {}

    for reg_idx, reg_main in enumerate(shortlist):
        target_k = 2 if reg_idx < 2 else 1
        caps_for_reg = list(
            dict.fromkeys(
                c
                for c in ((n_dh, 2, 0) if reg_idx < 2 else (n_dh, 0))
                if 0 <= c <= n_dh
            )
        )
        winning_cc_pairs: list[tuple[frozenset[str], frozenset[str]]] | None = None
        for holder_cap in caps_for_reg:
            k_keep = (
                target_k
                if (reg_idx < 2 and (winning_cc_pairs is None or holder_cap == 0))
                else 1
            )
            triples = _build_cyclic_support_triples(
                reg_main,
                owned_ops,
                effective_config,
                shift_hours=shift_hours,
                allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                max_dorm_holders=holder_cap,
                max_alt_variants=None,
            )
            feasible_entries: list[
                tuple[
                    tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime],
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
                    _compute_regime_support_drains(reg_t, effective_config, shift_hours) for reg_t in triple
                ]
                dorm_free_cap_by_t = [
                    max(0, total_dorm_slots - sum(len(ops) for ops in reg_t.dorm_token_ops.values()))
                    for reg_t in triple
                ]

                # Fast pre-MILP Dorm-slot pigeonhole feasibility check (fixed support + prod only)
                all_sids = {cid for sd in support_drains_by_t for cid in sd}
                forced_support_rest = [0, 0, 0]
                flex_support_rest = 0
                for cid in all_sids:
                    worked_t = [t for t in range(3) if cid in support_drains_by_t[t]]
                    total_burn = sum(shift_hours * support_drains_by_t[t][cid] for t in worked_t)
                    if len(worked_t) == 2 and total_burn > 1e-9:
                        off_t = 3 - worked_t[0] - worked_t[1]
                        forced_support_rest[off_t] += 1
                    elif len(worked_t) == 1 and total_burn > 1e-9:
                        flex_support_rest += 1

                free_after_forced = [dorm_free_cap_by_t[t] - forced_support_rest[t] for t in range(3)]
                if any(f < 0 for f in free_after_forced):
                    continue
                tp_max_slots = max(
                    (int(tp["max_operators"]) for tp in facs_cfg.get("trading_posts", [])),
                    default=0,
                )
                has_solo_tp_op = any(
                    sk.buff_id == "trade_ord_pepe[000]" for op in owned_ops for sk in op.trading_skills
                )
                # A 1-op Pepe TP saves (tp_max_slots - 1) working slots on up to 2 shifts = up to (tp_max_slots - 1) rest slots
                solo_tp_rest_savings = max(0, tp_max_slots - 1) if has_solo_tp_op else 0
                eff_prod_slots = min(prod_slots, len(owned_ops))
                min_prod_rest_needed = max(0, int(math.ceil(1.5 * eff_prod_slots)) - solo_tp_rest_savings)
                if (
                    eff_prod_slots > 0
                    and dorm_rec * shift_hours > 1e-9
                    and sum(free_after_forced) - flex_support_rest < min_prod_rest_needed
                ):
                    continue
                feasible_entries.append((triple, tsig, support_drains_by_t, dorm_free_cap_by_t))

            if len(feasible_entries) > k_keep:
                if winning_cc_pairs is None:
                    _prewarm_single_period_scores(
                        [r for entry in feasible_entries for r in (entry[0][1], entry[0][2])]
                    )
                    scored_entries = [
                        (_score_single_period_fast(entry[0][1]) + _score_single_period_fast(entry[0][2]), entry)
                        for entry in feasible_entries
                    ]
                    scored_entries.sort(key=lambda x: -x[0])
                    selected_entries: list[
                        tuple[
                            tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime],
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
                        cc_pair_sig = (
                            _cc_only_token_signature(entry[0][1]),
                            _cc_only_token_signature(entry[0][2]),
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
                    winning_cc_pairs = [
                        (
                            frozenset(o.char_id for o in entry[0][1].cc_ops),
                            frozenset(o.char_id for o in entry[0][2].cc_ops),
                        )
                        for entry in selected_entries
                    ]
                    selected_entries = selected_entries[:k_keep]
                else:
                    matched_entries = [
                        entry
                        for entry in feasible_entries
                        if (
                            frozenset(o.char_id for o in entry[0][1].cc_ops),
                            frozenset(o.char_id for o in entry[0][2].cc_ops),
                        )
                        in winning_cc_pairs
                    ]
                    matched_entries.sort(
                        key=lambda entry: winning_cc_pairs.index(
                            (
                                frozenset(o.char_id for o in entry[0][1].cc_ops),
                                frozenset(o.char_id for o in entry[0][2].cc_ops),
                            )
                        )
                    )
                    selected_entries = matched_entries[:k_keep] if matched_entries else feasible_entries[:k_keep]
            else:
                selected_entries = feasible_entries

            for triple, tsig, support_drains_by_t, dorm_free_cap_by_t in selected_entries:
                if tsig in seen_triple_sigs:
                    continue
                seen_triple_sigs.add(tsig)

                teams_by_t: list[dict[str, list[TeamCandidate]]] = []
                extras_by_t: list[dict[str, dict[frozenset[str], Stage2TeamExtras]]] = []
                op_drains_by_t: list[dict[str, dict[frozenset[str], tuple[float, ...]]]] = []
                free_power_by_t: list[list[SupportPowerCand]] = []
                free_power_slots_by_t: list[list[str]] = []
                free_office_by_t: list[list[SupportOfficeCand]] = []
                free_rec_by_t: list[list[SupportReceptionCand]] = []

                for reg_t in triple:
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
                    )
                    free_power_slots_by_t.append(fp_ids)
                    free_power_by_t.append(pc)
                    free_office_by_t.append(oc)
                    free_rec_by_t.append(rc)

                m_key, m_perm, shared_cids, pure_sup_cids = _build_cyclic_milp_cache_key(
                    triple=triple,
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
                )
                collected_entries.append((triple, support_drains_by_t, m_key, m_perm, pure_sup_cids))
                if m_key not in unique_milp_tasks:
                    unique_milp_tasks[m_key] = {
                        "triple": triple,
                        "teams_by_t": teams_by_t,
                        "extras_by_t": extras_by_t,
                        "op_drains_by_t": op_drains_by_t,
                        "support_drains_by_t": support_drains_by_t,
                        "dorm_free_cap_by_t": dorm_free_cap_by_t,
                        "free_power_by_t": free_power_by_t,
                        "free_power_slots_by_t": free_power_slots_by_t,
                        "free_office_by_t": free_office_by_t,
                        "free_rec_by_t": free_rec_by_t,
                        "m_perm": m_perm,
                        "shared_cids": shared_cids,
                        "pure_sup_cids": pure_sup_cids,
                    }

    # Phase B: solve all unique cyclic MILPs (in parallel across CPU cores when workers > 1)
    def _run_unique_task(
        item: tuple[tuple[Any, ...], dict[str, Any]],
    ) -> tuple[
        tuple[Any, ...],
        tuple[
            tuple[int, int, int],
            list[dict[str, tuple[OwnedOperator, ...]]],
            list[set[str]],
            dict[tuple[tuple[int, ...], int], list[tuple[int, ...]]],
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
            time_limit_ms=30000,
            free_power_by_t=task["free_power_by_t"],
            free_power_slots_by_t=task["free_power_slots_by_t"],
            free_office_by_t=task["free_office_by_t"],
            free_rec_by_t=task["free_rec_by_t"],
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
        c_pure_rest_by_pat: dict[tuple[tuple[int, ...], int], list[tuple[int, ...]]] = {}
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
            rest_idx_tuple = tuple(i for i in range(3) if cid in rest_by_t[t_perm[i]])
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
        src_to_dst = {cached_perm[i]: m_perm[i] for i in range(3)}
        prod_assigns = [{} for _ in range(3)]
        sup_assigns = [{} for _ in range(3)]
        rest_by_t = [set() for _ in range(3)]
        for t_src in range(3):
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
        for t in range(3):
            reg_t = triple[t]
            prod_t = prod_assigns[t]
            sup_t = sup_assigns[t]
            other_work_ids = {
                op.char_id
                for t2 in range(3)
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
                reg_t, prod_t, rest_by_t[t], owned_ops, effective_config, extra_support=sup_t
            )
            full_shifts.append(packed_t)

        full_shifts = _backfill_cyclic_free_support(
            full_shifts,
            triple,
            owned_ops,
            effective_config,
            shift_hours=shift_hours,
            drone_lmd_value=drone_lmd_value,
        )

        full_shifts = _backfill_cyclic_cc(
            full_shifts,
            owned_ops,
            effective_config,
            shift_hours=shift_hours,
            drone_lmd_value=drone_lmd_value,
            triple=triple,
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
            [empty, empty, empty],
            shift_hours=shift_hours,
            config=effective_config,
            drone_lmd_value=drone_lmd_value,
            sim_cycles=10,
        )
    return best_eval
