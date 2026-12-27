"""Cyclic 3-shift full-base MILP optimizer with 20-slot Dormitory cap and 10-cycle verification."""

from __future__ import annotations

import math
from typing import Any

from ortools.linear_solver import pywraplp

from src.evaluator import (
    FullCyclicEvaluation,
    build_full_base_context,
    compute_room_drains,
    evaluate_control_center,
    evaluate_full_cyclic_schedule,
    evaluate_full_shift,
    evaluate_office,
    evaluate_power_plant,
    evaluate_reception,
)
from src.full_base_optimizer import (
    CCPowerRegime,
    Stage2TeamExtras,
    _add_stage2_cross_room_terms,
    _build_local_team_context,
    _build_shift_b_stage2_regimes,
    _clean_full_base_context,
    _collect_stage1_syn_flags,
    _compute_stage2_team_extras,
    _discover_dorm_token_ops,
    _discover_office_op,
    _discover_reception_ops,
    _evaluate_stage2_regime,
    _has_tf_skill,
    _make_dummy_dorm_op,
    _op_drone_score,
    _pack_dormitories,
    _pad_cc_ops,
    _pick_power_preset,
    _single_shift_score,
    _solve_milp_model_stage2,
    generate_room_teams_full,
    generate_stage2_regimes,
)
from src.optimizer import (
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
    OPERATION_PLATFORM_NAMES,
    BaseTokens,
    parse_control_skill,
    parse_office_skill,
    parse_reception_skill,
)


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
        ev = evaluate_reception(reception_def, reg.reception_ops, base_ctx, config)
        for op, d in zip(ev.operators, ev.drains_per_hour):
            drains[op.char_id] = d
    return drains


def _pick_staggered_reception(
    pool: list[OwnedOperator],
    rec_slots: int,
    prefer_names: tuple[str, ...],
    exclude_ids: set[str],
) -> tuple[tuple[OwnedOperator, ...], tuple[OwnedOperator, ...], tuple[OwnedOperator, ...]]:
    """Build 3 Reception rosters, rotating 3 ops 2-on/1-off when rec_slots == 2."""
    if rec_slots <= 0:
        return ((), (), ())
    avail = [op for op in pool if op.char_id not in exclude_ids and op.skills_for_room("MEETING")]
    if not avail:
        return ((), (), ())

    def _rec_key(op: OwnedOperator) -> tuple[bool, bool, float, int, str]:
        infos = [parse_reception_skill(sk) for sk in op.skills_for_room("MEETING")]
        has_bad_drain = any(i.self_drain_mod > 0 for i in infos)
        spd = sum(i.clue_speed_pct for i in infos)
        return (has_bad_drain, _has_tf_skill(op), -spd, -op.rarity, op.name)

    chosen: list[OwnedOperator] = []
    used: set[str] = set()
    by_name = {op.name: op for op in avail}
    need_total = 3 if rec_slots == 2 else min(len(avail), max(rec_slots * 2, rec_slots))
    for nm in prefer_names:
        if len(chosen) >= need_total:
            break
        op = by_name.get(nm)
        if op is not None and op.char_id not in used and not _has_tf_skill(op):
            chosen.append(op)
            used.add(op.char_id)
    for op in sorted(avail, key=_rec_key):
        if len(chosen) >= need_total:
            break
        if op.char_id not in used and not _has_tf_skill(op):
            chosen.append(op)
            used.add(op.char_id)
    if len(chosen) < need_total:
        for op in sorted(avail, key=_rec_key):
            if len(chosen) >= need_total:
                break
            if op.char_id not in used:
                chosen.append(op)
                used.add(op.char_id)

    if rec_slots == 2 and len(chosen) >= 3:
        r0, r1, r2 = chosen[0], chosen[1], chosen[2]
        return ((r0, r1), (r1, r2), (r2, r0))
    if len(chosen) >= 2 * rec_slots:
        a = tuple(chosen[:rec_slots])
        b = tuple(chosen[rec_slots : 2 * rec_slots])
        return (a, a, b)
    a = tuple(chosen[:rec_slots])
    return (a, a, ())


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


def _build_cyclic_support_triple(
    reg_main: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float,
    allow_immortal_cc_reuse: bool = True,
    max_dorm_holders: int | None = None,
) -> tuple[CCPowerRegime, CCPowerRegime, CCPowerRegime]:
    """Build a 3-period support triple (reg_0, reg_1, reg_2) with valid staggered rest."""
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

    all_dorm_holders = _discover_dorm_token_ops(owned_ops)
    holder_cap = assumed_dorm_count if max_dorm_holders is None else min(assumed_dorm_count, max(0, max_dorm_holders))
    active_dorm = all_dorm_holders[:holder_cap] if total_dorm_slots > 0 else []
    active_dorm_ids = {op.char_id for op in active_dorm}

    work_pool = [op for op in owned_ops if op.char_id not in active_dorm_ids]
    is_immortal = allow_immortal_cc_reuse and reg_main.cc_max_drain == 0.0 and len(reg_main.cc_ops) > 0

    cc_slots = int(cc_def["max_operators"]) if cc_def else 0
    cc_main = tuple(op for op in reg_main.cc_ops if op.char_id not in active_dorm_ids)
    if is_immortal:
        cc_0 = cc_main
        cc_1 = cc_main
        cc_2 = cc_main
        off_tag_main = "whisperain_pi"
    else:
        alt_regs = _build_shift_b_stage2_regimes(reg_main, owned_ops, config, allow_immortal_cc_reuse=False)
        cc_2_raw = alt_regs[0].cc_ops if alt_regs else ()
        cc_main_ids = {op.char_id for op in cc_main}
        alt_disjoint = [op for op in cc_2_raw if op.char_id not in active_dorm_ids and op.char_id not in cc_main_ids]
        if len(cc_main) >= 4 and len(alt_disjoint) >= 2:
            # 3/2/2 stagger keeps synergy core in P0+P1 and limits forced CC resters to [2, 2, 3]
            core_3 = cc_main[:3]
            flex_2 = cc_main[3:]
            core_has_global = any(
                parse_control_skill(sk).global_tp_eff > 0
                or parse_control_skill(sk).global_fac_eff > 0
                or parse_control_skill(sk).special_tag == "lgd_global_fac_3"
                for op in core_3
                for sk in op.skills_for_room("CONTROL")
            )
            if core_has_global:
                # Deprioritize redundant global TP/Fac ops in alt_2 so Babel/Karlan synergy ops enter P1
                def _alt_key(op: OwnedOperator) -> tuple[bool, bool, bool, str]:
                    infos = [parse_control_skill(sk) for sk in op.skills_for_room("CONTROL")]
                    is_global_only = any(i.global_tp_eff > 0 or i.global_fac_eff > 0 for i in infos) and not any(
                        i.special_tag in ("wisadel_babel", "mlynar_business", "gnosis_karlan", "reignfrost_karlan")
                        for i in infos
                    )
                    is_synergy = op.name == "Civilight Eterna" or any(
                        i.special_tag in ("wisadel_babel", "mlynar_business", "gnosis_karlan", "reignfrost_karlan")
                        for i in infos
                    )
                    is_drain_red = any(i.cc_all_drain_mod < 0 for i in infos)
                    return (is_global_only, not is_synergy, not is_drain_red, op.name)

                alt_disjoint.sort(key=_alt_key)

            alt_2 = tuple(alt_disjoint[:2])
            alt_rest = list(alt_disjoint[2:])
            alt_rest.sort(
                key=lambda o: (
                    not any(
                        parse_control_skill(sk).global_tp_eff > 0
                        or parse_control_skill(sk).global_fac_eff > 0
                        for sk in o.skills_for_room("CONTROL")
                    ),
                    o.name,
                )
            )
            alt_extra = tuple(alt_rest[: max(0, cc_slots - len(flex_2) - len(alt_2))])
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
                        | {op.char_id for op in reg_main.office_ops}
                    ),
                )
            else:
                cc_2 = tuple(cc_2_base[:cc_slots])
        else:
            cc_0 = cc_main
            cc_1 = cc_main
            cc_2 = tuple(alt_disjoint)
        off_tag_main = ""
        for op in reg_main.office_ops:
            for sk in op.skills_for_room("HIRE"):
                tag = parse_office_skill(sk).special_tag
                if tag in ("whisperain_pi", "mulberry_wp", "bassline_sr"):
                    off_tag_main = tag
                    break

    cc_0_ids = {op.char_id for op in cc_0}
    cc_1_ids = {op.char_id for op in cc_1}
    cc_2_ids = {op.char_id for op in cc_2}

    # Office: main in P0 & P1, disjoint low-drain alt in P2
    off_0 = tuple(op for op in reg_main.office_ops if op.char_id not in active_dorm_ids and op.char_id not in cc_0_ids)
    if office_def and not off_0:
        off_0 = _ensure_single_office_alt(work_pool, cc_0_ids | cc_1_ids, off_tag_main)
    off_1 = tuple(op for op in off_0 if op.char_id not in cc_1_ids)
    off_01_ids = {op.char_id for op in off_0} | {op.char_id for op in off_1}
    off_2 = _ensure_single_office_alt(work_pool, cc_2_ids | off_01_ids) if office_def else ()

    off_0_ids = {op.char_id for op in off_0}
    off_1_ids = {op.char_id for op in off_1}
    off_2_ids = {op.char_id for op in off_2}

    # Reception: rotate 3 ops 2-on/1-off when rec_slots == 2
    rec_prefs = tuple(op.name for op in reg_main.reception_ops) or ("Laios", "Iana", "Ch'en the Dawnstreak")
    rec_excl = cc_0_ids | cc_1_ids | cc_2_ids | off_0_ids | off_1_ids | off_2_ids
    rec_0, rec_1, rec_2 = _pick_staggered_reception(work_pool, rec_slots, rec_prefs, rec_excl) if reception_def else ((), (), ())

    # Power: stagger across P0/P1/P2 while keeping Lancet-2 for Eunectes in P0/P1
    p_excl_0 = cc_0_ids | off_0_ids | {op.char_id for op in rec_0}
    p_excl_1 = cc_1_ids | off_1_ids | {op.char_id for op in rec_1}
    p_excl_2 = cc_2_ids | off_2_ids | {op.char_id for op in rec_2}
    pa_0, pa_1, pa_2 = _pick_staggered_power(
        work_pool, power_list, reg_main.power_assignments, p_excl_0, p_excl_1, p_excl_2, is_immortal
    )

    regs: list[CCPowerRegime] = []
    for t, (cc_t, pa_t, off_t, rec_t) in enumerate(
        ((cc_0, pa_0, off_0, rec_0), (cc_1, pa_1, off_1, rec_1), (cc_2, pa_2, off_2, rec_2))
    ):
        regs.append(
            _evaluate_stage2_regime(
                f"{reg_main.name}_c{t}",
                cc_t,
                pa_t,
                off_t,
                rec_t,
                active_dorm,
                assumed_dorm_count,
                config,
            )
        )

    # Check whether any fixed support op burns too much morale for its assigned periods
    # (e.g., low dorm recovery configs): drop its last worked period cleanly.
    max_morale = float(config["morale"]["max_morale"])
    dorm_rec = float(config["morale"]["dorm_recovery_per_hour"])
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
        regs[t] = _evaluate_stage2_regime(
            rt.name,
            tuple(op for op in rt.cc_ops if op.char_id not in drop_ids),
            {
                pid: tuple(op for op in ops if op.char_id not in drop_ids)
                for pid, ops in rt.power_assignments.items()
            },
            tuple(op for op in rt.office_ops if op.char_id not in drop_ids),
            tuple(op for op in rt.reception_ops if op.char_id not in drop_ids),
            active_dorm,
            assumed_dorm_count,
            config,
        )

    return (regs[0], regs[1], regs[2])


def _solve_cyclic_milp_model(
    shift_hours: float,
    templates: list[RoomTemplate],
    teams_by_t: list[dict[str, list[TeamCandidate]]],
    extras_by_t: list[dict[str, dict[frozenset[str], Stage2TeamExtras]]],
    op_drains_by_t: list[dict[str, dict[frozenset[str], tuple[float, ...]]]],
    support_drains_by_t: list[dict[str, float]],
    dorm_free_cap_by_t: list[int],
    config: dict[str, Any],
    gold_mode: str,
    time_limit_ms: int = 6000,
) -> tuple[list[dict[str, tuple[OwnedOperator, ...]]], list[set[str]]] | None:
    """Solve 3-period cyclic MILP with exact per-op morale budgets and 20-slot Dorm cap."""
    num_shifts = len(teams_by_t)
    tpl_by_key = {t.key: t for t in templates}
    all_fids = [fid for tpl in templates for fid in tpl.facility_ids]
    morale_cfg = config["morale"]
    max_morale = float(morale_cfg["max_morale"])
    dorm_rec = float(morale_cfg["dorm_recovery_per_hour"])
    dorm_gain_per_period = dorm_rec * shift_hours

    def _build_and_solve(ratio_override: float | None = None) -> tuple[
        list[dict[str, tuple[OwnedOperator, ...]]],
        list[set[str]],
        float,
        float,
        float,
    ] | None:
        solver = _create_milp_solver()
        solver.SetTimeLimit(time_limit_ms)

        vars_by_t: list[dict[str, list[tuple[TeamCandidate, Any]]]] = []
        op_work_vars: dict[tuple[str, int], list[Any]] = {}
        op_drain_terms: dict[tuple[str, int], list[tuple[float, Any]]] = {}
        all_prod_cids: set[str] = set()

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
                        all_prod_cids.add(cid)
                        op_work_vars.setdefault((cid, t), []).append(v)
                        op_drain_terms.setdefault((cid, t), []).append((d_val * shift_hours, v))
                solver.Add(solver.Sum([v for _, v in rlist]) == tpl.required_count)
                rvars[k] = rlist
            vars_by_t.append(rvars)

        all_support_cids = {cid for sd in support_drains_by_t for cid in sd}
        all_cids = all_prod_cids | all_support_cids

        rest_vars: dict[tuple[str, int], Any] = {}
        dorm_usage_by_t: list[list[Any]] = [[] for _ in range(num_shifts)]

        for cid in all_cids:
            # Skip fixed 0-drain support ops (e.g., immortal R6 CC)
            fixed_drain_total = sum(support_drains_by_t[t].get(cid, 0.0) * shift_hours for t in range(num_shifts))
            has_prod = any((cid, t) in op_work_vars for t in range(num_shifts))
            if not has_prod and fixed_drain_total <= 1e-9:
                continue

            total_burn_terms: list[Any] = []
            total_rec_terms: list[Any] = []
            for t in range(num_shifts):
                is_fixed = cid in support_drains_by_t[t]
                w_vars = op_work_vars.get((cid, t), [])
                if is_fixed:
                    # Fixed support op works in period t (cannot also rest or work in TP/Fac)
                    if w_vars:
                        return None
                    d_fix = support_drains_by_t[t][cid] * shift_hours
                    if d_fix > 0:
                        total_burn_terms.append(d_fix)
                else:
                    r_var = solver.BoolVar(f"r_{cid}_{t}")
                    rest_vars[(cid, t)] = r_var
                    dorm_usage_by_t[t].append(r_var)
                    total_rec_terms.append(dorm_gain_per_period * r_var)
                    if w_vars:
                        solver.Add(solver.Sum(w_vars) + r_var <= 1)
                        for d_coeff, xv in op_drain_terms.get((cid, t), []):
                            if d_coeff > 0:
                                total_burn_terms.append(d_coeff * xv)

            if total_burn_terms:
                burn_expr = solver.Sum(total_burn_terms)
                # Infinite-horizon cyclic balance: morale burned per cycle <= morale recovered in Dorms
                if total_rec_terms:
                    solver.Add(burn_expr <= solver.Sum(total_rec_terms))
                else:
                    solver.Add(burn_expr <= 1e-9)
                # No intra-cycle depletion below 0 morale
                solver.Add(burn_expr <= max_morale + 1e-6)

        for t in range(num_shifts):
            if dorm_usage_by_t[t]:
                solver.Add(solver.Sum(dorm_usage_by_t[t]) <= dorm_free_cap_by_t[t])

        lmd_terms: list[Any] = []
        gold_prod_terms: list[Any] = []
        gold_lmd_eq_terms: list[Any] = []
        gold_cons_terms: list[Any] = []
        exp_terms: list[Any] = []
        sw = 1.0 / num_shifts

        for t in range(num_shifts):
            rvars = vars_by_t[t]
            for pairs in rvars.values():
                for tc, v in pairs:
                    if tc.lmd_per_hour > 0:
                        lmd_terms.append((sw * tc.lmd_per_hour) * v)
                    if tc.gold_prod_per_hour > 0:
                        gold_prod_terms.append((sw * tc.gold_prod_per_hour) * v)
                    if tc.gold_lmd_equiv_per_hour > 0:
                        gold_lmd_eq_terms.append((sw * tc.gold_lmd_equiv_per_hour) * v)
                    if tc.gold_cons_per_hour > 0:
                        gold_cons_terms.append((sw * tc.gold_cons_per_hour) * v)
                    if tc.exp_per_hour > 0:
                        exp_terms.append((sw * tc.exp_per_hour) * v)

            x_lmd, x_gcons, x_exp = _add_shift_cross_room_terms(solver, f"c{t}", rvars, tpl_by_key, sw)
            lmd_terms.extend(x_lmd)
            gold_cons_terms.extend(x_gcons)
            exp_terms.extend(x_exp)

            s2_lmd, s2_gp, s2_gl, s2_gc, s2_exp = _add_stage2_cross_room_terms(
                solver, f"c{t}", rvars, extras_by_t[t], sw
            )
            lmd_terms.extend(s2_lmd)
            gold_prod_terms.extend(s2_gp)
            gold_lmd_eq_terms.extend(s2_gl)
            gold_cons_terms.extend(s2_gc)
            exp_terms.extend(s2_exp)

        weights = config["economics"]["weights"]
        w_tr = float(weights["trading_lmd"])
        w_gold = float(weights["factory_gold_lmd_equiv"])
        w_exp = float(weights["factory_exp"])
        lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])

        lmd_expr = solver.Sum(lmd_terms) if lmd_terms else 0.0
        g_prod_expr = solver.Sum(gold_prod_terms) if gold_prod_terms else 0.0
        g_lmd_eq_expr = solver.Sum(gold_lmd_eq_terms) if gold_lmd_eq_terms else 0.0
        g_cons_expr = solver.Sum(gold_cons_terms) if gold_cons_terms else 0.0
        exp_expr = solver.Sum(exp_terms) if exp_terms else 0.0

        if gold_mode == "balanced":
            eff_lmd = solver.NumVar(0.0, 50_000.0, "eff_lmd")
            solver.Add(eff_lmd <= lmd_expr)
            ratio = ratio_override if ratio_override is not None else lmd_per_gold
            solver.Add(eff_lmd <= ratio * g_prod_expr)

            surplus_gold = solver.NumVar(0.0, 500.0, "surplus_gold")
            has_surplus = solver.BoolVar("has_surplus")
            big_m = 200.0
            solver.Add(surplus_gold <= g_prod_expr - g_cons_expr + big_m * (1.0 - has_surplus))
            solver.Add(surplus_gold <= big_m * has_surplus)

            solver.Maximize(
                w_gold * (eff_lmd + 0.05 * lmd_per_gold * surplus_gold) + w_exp * exp_expr
            )
        else:
            solver.Maximize(w_tr * lmd_expr + w_gold * g_lmd_eq_expr + w_exp * exp_expr)

        status = solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            return None

        out_assigns: list[dict[str, tuple[OwnedOperator, ...]]] = []
        rest_by_t: list[set[str]] = [set() for _ in range(num_shifts)]
        for t in range(num_shifts):
            prod_t: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}
            for tpl in templates:
                k = tpl.key
                chosen = [tc for tc, v in vars_by_t[t][k] if v.solution_value() > 0.5]
                chosen.sort(key=lambda tc: (-tc.primary_value, tc.max_drain))
                for fid, tc in zip(tpl.facility_ids, chosen):
                    prod_t[fid] = tc.operators
            out_assigns.append(prod_t)

        for (cid, t), r_var in rest_vars.items():
            if r_var.solution_value() > 0.5:
                rest_by_t[t].add(cid)

        lmd_val = float(lmd_expr.solution_value()) if hasattr(lmd_expr, "solution_value") else float(lmd_expr)
        gp_val = float(g_prod_expr.solution_value()) if hasattr(g_prod_expr, "solution_value") else float(g_prod_expr)
        gc_val = float(g_cons_expr.solution_value()) if hasattr(g_cons_expr, "solution_value") else float(g_cons_expr)
        return out_assigns, rest_by_t, lmd_val, gp_val, gc_val

    res = _build_and_solve(ratio_override=None)
    if res is None:
        return None
    out_assigns, rest_by_t, lmd_val, gp_val, gc_val = res

    if gold_mode == "balanced" and gc_val > gp_val + 1e-6 and gc_val > 1e-6:
        res2 = _build_and_solve(ratio_override=lmd_val / gc_val)
        if res2 is not None:
            out_assigns, rest_by_t = res2[0], res2[1]

    return out_assigns, rest_by_t


def _pack_cyclic_period_assignment(
    reg: CCPowerRegime,
    prod_assign: dict[str, tuple[OwnedOperator, ...]],
    rest_ids: set[str],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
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


def optimize_cyclic_three_shifts(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float = 12.0,
    gold_mode: str = "uncapped",
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    allow_immortal_cc_reuse: bool = True,
    max_regimes: int = 6,
) -> FullCyclicEvaluation:
    """Optimize a 3-period cyclic full-base schedule (e.g. 3x12h or 3x8h) with exact 20-slot Dorm cap."""
    if shift_hours <= 0:
        raise ValueError("shift_hours must be > 0.")
    if gold_mode not in ("uncapped", "balanced"):
        raise ValueError(f"Unknown gold_mode '{gold_mode}'. Use 'uncapped' or 'balanced'.")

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
    syn_flags = _collect_stage1_syn_flags(owned_ops)
    dorm_list = effective_config["facilities"].get("dormitories", [])
    total_dorm_slots = sum(int(d["max_operators"]) for d in dorm_list)

    # Phase 1: score Stage 2 regimes at shift_hours and shortlist top 3 (+ immortal R6 if enabled)
    regimes_a = generate_stage2_regimes(owned_ops, effective_config, max_regimes=max_regimes)
    scored_regimes: list[tuple[float, CCPowerRegime]] = []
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
                max_teams=70,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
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
            )
            for tpl in templates
        }
        solved = _solve_milp_model_stage2(
            templates,
            teams_fast,
            teams_fast,
            extras_fast,
            extras_fast,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=False,
            time_limit_ms=2000,
        )
        prod_a = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
        used = set(reg.reserved_ids) | {op.char_id for ops in prod_a.values() for op in ops}
        prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used)
        full_a = _pack_cyclic_period_assignment(reg, prod_a, set(), owned_ops, effective_config)
        ev_fast = evaluate_full_shift(full_a, effective_config, duration_hours=shift_hours)
        sc = _single_shift_score(ev_fast, effective_config, gold_mode, drone_lmd_value)
        scored_regimes.append((sc, reg))

    scored_regimes.sort(key=lambda x: -x[0])
    shortlist: list[CCPowerRegime] = []
    shortlist_names: set[str] = set()
    for _sc, r in scored_regimes:
        if len(shortlist) >= 3:
            break
        shortlist.append(r)
        shortlist_names.add(r.name)
    if allow_immortal_cc_reuse:
        for _sc, r in scored_regimes:
            if r.name.startswith("r6_immortal") and r.name not in shortlist_names:
                shortlist.append(r)
                shortlist_names.add(r.name)
                break

    # Cache team generation, extras, and per-op drains per unique (tokens, reserved_ids, elite_facs, sui_facs)
    team_cache: dict[
        tuple[BaseTokens, frozenset[str], int, int],
        tuple[
            dict[str, list[TeamCandidate]],
            dict[str, dict[frozenset[str], Stage2TeamExtras]],
            dict[str, dict[frozenset[str], tuple[float, ...]]],
        ],
    ] = {}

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
                max_teams=80,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
            )
            for tpl in templates
        }
        extras = {
            tpl.key: _compute_stage2_team_extras(
                teams[tpl.key],
                tpl.representative,
                reg.tokens,
                effective_config,
                duration_hours=shift_hours,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
            )
            for tpl in templates
        }
        drains = {
            tpl.key: _compute_team_op_drains(
                teams[tpl.key],
                tpl.representative,
                reg.tokens,
                effective_config,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
            )
            for tpl in templates
        }
        val = (teams, extras, drains)
        team_cache[ckey] = val  # type: ignore[index]
        return val

    prod_slots = sum(int(f["max_operators"]) for f in facilities_ordered)
    dorm_rec = float(effective_config["morale"]["dorm_recovery_per_hour"])
    best_eval: FullCyclicEvaluation | None = None

    for reg_main in shortlist:
        for holder_cap in (None, 3, 2, 0):
            triple = _build_cyclic_support_triple(
                reg_main,
                owned_ops,
                effective_config,
                shift_hours=shift_hours,
                allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                max_dorm_holders=holder_cap,
            )
            support_drains_by_t = [
                _compute_regime_support_drains(reg_t, effective_config, shift_hours) for reg_t in triple
            ]
            dorm_free_cap_by_t = [
                max(0, total_dorm_slots - sum(len(ops) for ops in reg_t.dorm_token_ops.values()))
                for reg_t in triple
            ]

            # Fast pre-MILP Dorm-slot pigeonhole feasibility check (avoids wasted SCIP timeouts)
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
            if (
                prod_slots > 0
                and dorm_rec * shift_hours > 1e-9
                and sum(free_after_forced) - flex_support_rest < int(math.ceil(1.5 * prod_slots))
            ):
                continue

            teams_by_t: list[dict[str, list[TeamCandidate]]] = []
            extras_by_t: list[dict[str, dict[frozenset[str], Stage2TeamExtras]]] = []
            op_drains_by_t: list[dict[str, dict[frozenset[str], tuple[float, ...]]]] = []

            for reg_t in triple:
                tm, ex, dr = _get_period_data(reg_t)
                teams_by_t.append(tm)
                extras_by_t.append(ex)
                op_drains_by_t.append(dr)

            solved = _solve_cyclic_milp_model(
                shift_hours=shift_hours,
                templates=templates,
                teams_by_t=teams_by_t,
                extras_by_t=extras_by_t,
                op_drains_by_t=op_drains_by_t,
                support_drains_by_t=support_drains_by_t,
                dorm_free_cap_by_t=dorm_free_cap_by_t,
                config=effective_config,
                gold_mode=gold_mode,
                time_limit_ms=4500,
            )
            if solved is None:
                continue

            prod_assigns, rest_by_t = solved
            full_shifts: list[dict[str, tuple[OwnedOperator, ...]]] = []
            for t in range(3):
                reg_t = triple[t]
                prod_t = prod_assigns[t]
                other_prod_ids = {
                    op.char_id
                    for t2 in range(3)
                    if t2 != t
                    for ops in prod_assigns[t2].values()
                    for op in ops
                }
                used_t = (
                    set(reg_t.reserved_ids)
                    | set(rest_by_t[t])
                    | other_prod_ids
                    | {op.char_id for ops in prod_t.values() for op in ops}
                )
                prod_t = _fill_partial_rooms(prod_t, facilities_ordered, owned_ops, used_t)
                full_shifts.append(
                    _pack_cyclic_period_assignment(reg_t, prod_t, rest_by_t[t], owned_ops, effective_config)
                )

            ev = evaluate_full_cyclic_schedule(
                full_shifts,
                shift_hours=shift_hours,
                config=effective_config,
                gold_mode=gold_mode,
                drone_lmd_value=drone_lmd_value,
                sim_cycles=10,
            )
            if ev.steady_state_feasible and (
                best_eval is None or ev.objective_per_hour > best_eval.objective_per_hour + 1e-6
            ):
                best_eval = ev
            # If full dorm-holder allocation succeeded, skip lower fallback caps
            if ev.steady_state_feasible:
                break

    if best_eval is None:
        empty = {f["id"]: () for f in facilities_ordered}
        return evaluate_full_cyclic_schedule(
            [empty, empty, empty],
            shift_hours=shift_hours,
            config=effective_config,
            gold_mode=gold_mode,
            drone_lmd_value=drone_lmd_value,
            sim_cycles=10,
        )
    return best_eval
