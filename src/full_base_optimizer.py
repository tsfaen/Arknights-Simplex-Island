"""Hybrid regime + exact MILP optimizer for Control Center, Power, Trading Posts, and Factories."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any

from src.evaluator import (
    FullCyclicEvaluation,
    FullShiftEvaluation,
    FullTwoShiftEvaluation,
    RoomEvaluation,
    build_full_base_context,
    evaluate_control_center,
    evaluate_factory,
    evaluate_full_shift,
    evaluate_full_two_shift_schedule,
    evaluate_office,
    evaluate_optimal_drone_allocation,
    evaluate_power_plant,
    evaluate_reception,
    evaluate_trading_post,
)
from src.optimizer import (
    TIME_VARYING_BUFF_IDS,
    RoomTemplate,
    TeamCandidate,
    _add_shift_cross_room_terms,
    _collect_roster_synergy_flags,
    _create_milp_solver,
    _fac_priority_weight,
    _fill_partial_rooms,
    _group_room_templates,
    _is_special_operator,
    _solve_milp_model,
    apply_focus_weights,
)
from src.roster import OwnedOperator
from src.skills import (
    DURIN_OPERATOR_NAMES,
    FACTORY_CAPACITY_MODS,
    KNIGHT_OPERATOR_NAMES,
    OPERATION_PLATFORM_NAMES,
    PINUS_SYLVESTRIS_BUFF_IDS,
    TRADING_ORDER_LIMIT_MODS,
    TRADING_TIME_VARYING_BUFF_IDS,
    BaseContext,
    BaseTokens,
    is_alter_operator,
    parse_control_skill,
    parse_dorm_skill,
    parse_office_skill,
    parse_power_skill,
    parse_reception_skill,
    reception_operator_innate_pct,
    skill_applies_to_product,
)

STAGE1_TIME_VARYING_BUFF_IDS: frozenset[str] = TIME_VARYING_BUFF_IDS | TRADING_TIME_VARYING_BUFF_IDS | frozenset({
    "manu_prod_cost_min[001]",  # Mechanist: 'I overslept' (avg +10%*(T-12)/T for T>12h)
})

ROBOT_PRIORITY_ORDER: tuple[str, ...] = (
    "'Justice Knight'",
    "Lancet-2",
    "GALLUS²",
    "Friston-3",
    "PhonoR-0",
    "CONFESS-47",
    "THRM-EX",
    "Castle-3",
)

FULL_BASE_SPECIAL_BUFF_PREFIXES: tuple[str, ...] = (
    # Trading Post non-scalar, token, order-limit, and facility-scaling skills
    "trade_ord_closure",
    "trade_ord_pepe",
    "trade_ord_line_durin",
    "trade_ord_spd&dorm&lv",
    "trade_ord_spd&meet",
    "trade_ord_spd_bd",
    "trade_ord_spd&limit&bd",
    "trade_cost&bd2",
    "trade_ord_limit&trade&lv",
    # Factory non-scalar, token, capacity, and facility-scaling skills
    "manu_token_prod_spd",
    "manu_prod_spd_bd",
    "manu_prod_spd&limit&bd",
    "manu_formula_spd&cost_bd",
    "manu_formula_spd&dorm&lv",
    "manu_prod_spd_train&lv",
    "manu_prod_cost_min",
    "manu_prod_bd",
)


@dataclass(frozen=True)
class CCPowerRegime:
    """One fixed Control Center + Power Plant assignment with precomputed BaseTokens."""

    name: str
    cc_ops: tuple[OwnedOperator, ...]
    power_assignments: dict[str, tuple[OwnedOperator, ...]]
    tokens: BaseTokens
    cc_max_drain: float
    power_max_drain: float
    drone_rate_per_hour: float
    reserved_ids: frozenset[str]
    regime_elite_facs: int = 0
    regime_sui_facs: int = 0
    office_ops: tuple[OwnedOperator, ...] = ()
    reception_ops: tuple[OwnedOperator, ...] = ()
    dorm_token_ops: dict[str, tuple[OwnedOperator, ...]] = field(default_factory=dict)
    assumed_dorm_count: int = 0
    support_max_drain: float = 0.0

    @property
    def combined_max_drain(self) -> float:
        return max(self.cc_max_drain, self.power_max_drain, self.support_max_drain)


def _has_tf_skill(op: OwnedOperator) -> bool:
    return bool(op.trading_skills or op.factory_skills)


def _op_drone_score(op: OwnedOperator) -> float:
    return sum(parse_power_skill(sk).drone_speed_pct for sk in op.skills_for_room("POWER"))


def _eval_power_op_score(
    op: OwnedOperator,
    p_def: dict[str, Any],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float = 12.0,
) -> tuple[float, float]:
    """Return exact (drone_speed_pct, drain_per_hour) via evaluate_power_plant."""
    ev = evaluate_power_plant(p_def, (op,), base_ctx, config, duration_hours=duration_hours)
    return (ev.efficiency_pct, ev.max_drain_per_hour)


def _owned_token_demand(pool: list[OwnedOperator]) -> set[str]:
    """Return token categories ('pi', 'sr', 'mm', 'wp') actually consumed by any operator in pool."""
    demand: set[str] = set()
    for op in pool:
        for sk in op.active_skills:
            bid = sk.buff_id
            if bid in ("manu_prod_spd_bd[000]", "manu_prod_spd_bd[010]"):
                demand.add("pi")
            elif bid in ("trade_ord_spd_bd[000]", "trade_ord_spd_bd[010]"):
                demand.add("pi")
                demand.add("sr")
            elif bid in ("trade_ord_spd_bd[100]", "manu_prod_spd_bd[400]", "meet_spd_bd[001]"):
                demand.add("mm")
            elif bid == "meet_spd_ext&P[000]":
                demand.add("fiammetta")
            elif bid in (
                "trade_ord_spd_bd_n2[000]",
                "manu_prod_spd_bd[300]",
                "manu_prod_spd_bd[200]",
                "manu_prod_spd_bd[201]",
            ):
                demand.add("wp")
    return demand


def _schedule_rank_key(ev: FullTwoShiftEvaluation | FullCyclicEvaluation) -> tuple[float, float, float, float]:
    """Lexicographic key: primary objective, then drone rate, HR Office speed, and Reception speed."""
    if isinstance(ev, FullTwoShiftEvaluation):
        shifts_w = [
            (ev.shift_a_hours / ev.cycle_hours, ev.shift_a),
            (ev.shift_b_hours / ev.cycle_hours, ev.shift_b),
        ]
    else:
        w = 1.0 / len(ev.shifts)
        shifts_w = [(w, sh) for sh in ev.shifts]
    avg_off = sum(
        wt * r.efficiency_pct
        for wt, sh in shifts_w
        for r in sh.rooms.values()
        if r.room_type == "HIRE"
    )
    avg_rec = sum(
        wt * r.efficiency_pct
        for wt, sh in shifts_w
        for r in sh.rooms.values()
        if r.room_type == "MEETING"
    )
    return (
        round(ev.objective_per_hour, 2),
        round(ev.avg_drone_rate_per_hour, 3),
        round(avg_off, 2),
        round(avg_rec, 2),
    )


def _op_cc_recovery_score(op: OwnedOperator) -> float:
    score = 0.0
    for sk in op.skills_for_room("CONTROL"):
        info = parse_control_skill(sk)
        if info.cc_all_drain_mod < 0:
            score += -info.cc_all_drain_mod * 10.0
        if info.special_tag in ("rainbow_cc_rec", "gnosis_cc_rec", "hung_lda_cc_rec", "chen_lgd_cc_rec", "rosa_ursus_cc_rec", "alt_cc_rec"):
            score += 0.5
        if info.self_drain_mod > 0:
            score -= info.self_drain_mod * 2.0
        if info.other_room_drain_mod < 0:
            score += -info.other_room_drain_mod * 5.0
    return score


def _pick_power_preset(
    pool: list[OwnedOperator],
    power_list: list[dict[str, Any]],
    mode: str,
    exclude_ids: set[str] | None = None,
    *,
    config: dict[str, Any] | None = None,
    base_ctx: BaseContext | None = None,
    duration_hours: float = 12.0,
) -> dict[str, tuple[OwnedOperator, ...]] | None:
    """Build a Power Plant assignment matching one named Power archetype."""
    num_pp = len(power_list)
    if num_pp == 0:
        return {}
    excl = exclude_ids or set()
    avail = [op for op in pool if op.char_id not in excl]
    if not avail:
        return None
    by_name = {op.name: op for op in avail}

    score_cache: dict[str, float] = {}

    def _drone_val(op: OwnedOperator) -> float:
        cached = score_cache.get(op.char_id)
        if cached is not None:
            return cached
        if config is not None and base_ctx is not None:
            val, _d = _eval_power_op_score(op, power_list[0], base_ctx, config, duration_hours=duration_hours)
        else:
            val = _op_drone_score(op)
        score_cache[op.char_id] = val
        return val

    def _top_drone(candidates: list[OwnedOperator], count: int, used: set[str]) -> list[OwnedOperator]:
        ranked = sorted(
            (op for op in candidates if op.char_id not in used),
            key=lambda o: (-_drone_val(o), _has_tf_skill(o), -o.rarity, o.name),
        )
        return ranked[:count]

    chosen: list[OwnedOperator] = []
    used: set[str] = set()

    if mode == "max_drone":
        chosen = _top_drone(avail, num_pp, used)
    elif mode == "eunectes_lancet":
        lancet = by_name.get("Lancet-2")
        if lancet is None:
            return None
        chosen.append(lancet)
        used.add(lancet.char_id)
        # Prefer 'Justice Knight' next if available, then top non-TP/Fac drone ops
        if len(chosen) < num_pp and "'Justice Knight'" in by_name:
            jk = by_name["'Justice Knight'"]
            if jk.char_id not in used:
                chosen.append(jk)
                used.add(jk.char_id)
        if len(chosen) < num_pp:
            chosen.extend(_top_drone(avail, num_pp - len(chosen), used))
    elif mode == "eunectes_lancet_drone":
        lancet = by_name.get("Lancet-2")
        if lancet is None:
            return None
        chosen.append(lancet)
        used.add(lancet.char_id)
        if len(chosen) < num_pp:
            chosen.extend(_top_drone(avail, num_pp - len(chosen), used))
    elif mode == "eunectes_lancet_robots":
        lancet = by_name.get("Lancet-2")
        if lancet is None:
            return None
        chosen.append(lancet)
        used.add(lancet.char_id)
        for rname in ROBOT_PRIORITY_ORDER:
            if len(chosen) >= num_pp:
                break
            op = by_name.get(rname)
            if op is not None and op.char_id not in used:
                chosen.append(op)
                used.add(op.char_id)
        if len(chosen) < num_pp:
            chosen.extend(_top_drone(avail, num_pp - len(chosen), used))
    elif mode == "greyy_alt_pp":
        greyy = by_name.get("Greyy the Lightningbearer")
        if greyy is None:
            return None
        chosen.append(greyy)
        used.add(greyy.char_id)
        non_bots = [op for op in avail if op.name not in OPERATION_PLATFORM_NAMES]
        chosen.extend(_top_drone(non_bots, num_pp - len(chosen), used))
    elif mode == "all_robots":
        bots_found = 0
        for rname in ROBOT_PRIORITY_ORDER:
            if len(chosen) >= num_pp:
                break
            op = by_name.get(rname)
            if op is not None and op.char_id not in used:
                chosen.append(op)
                used.add(op.char_id)
                bots_found += 1
        if bots_found < 2:
            return None
        if len(chosen) < num_pp:
            chosen.extend(_top_drone(avail, num_pp - len(chosen), used))
    elif mode == "justice_knight_drone":
        jk = by_name.get("'Justice Knight'")
        if jk is None:
            return None
        chosen.append(jk)
        used.add(jk.char_id)
        chosen.extend(_top_drone(avail, num_pp - len(chosen), used))
    else:
        return None

    return {
        p_def["id"]: ((chosen[idx],) if idx < len(chosen) else ())
        for idx, p_def in enumerate(power_list)
    }


def _pad_cc_ops(
    core: list[OwnedOperator],
    pool: list[OwnedOperator],
    cc_slots: int,
    forbidden_ids: set[str],
    allow_tf_fillers: bool = False,
) -> tuple[OwnedOperator, ...]:
    """Pad a CC core up to cc_slots using low-drain CC fillers that avoid stealing TP/Factory stars."""
    chosen: list[OwnedOperator] = []
    used: set[str] = set(forbidden_ids)
    for op in core:
        if len(chosen) >= cc_slots:
            break
        if op.char_id not in used:
            chosen.append(op)
            used.add(op.char_id)

    if len(chosen) < cc_slots:
        fillers = [
            op
            for op in pool
            if op.char_id not in used
            and op.skills_for_room("CONTROL")
            and (allow_tf_fillers or not _has_tf_skill(op))
            and not any(
                parse_control_skill(sk).special_tag in ("gladiia_tide", "ela_cc_drain_others", "kirin_yato_felvine", "zima_alt_ursus_clue")
                or parse_control_skill(sk).self_drain_mod > 0
                or parse_control_skill(sk).cc_all_drain_mod > 0
                for sk in op.skills_for_room("CONTROL")
            )
        ]
        fillers.sort(
            key=lambda o: (-_op_cc_recovery_score(o), _has_tf_skill(o), -o.rarity, o.name)
        )
        for op in fillers:
            if len(chosen) >= cc_slots:
                break
            chosen.append(op)
            used.add(op.char_id)

    return tuple(chosen)


def _evaluate_regime(
    name: str,
    cc_ops: tuple[OwnedOperator, ...],
    power_assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
) -> CCPowerRegime:
    facs = config["facilities"]
    assignments: dict[str, tuple[OwnedOperator, ...]] = {}
    cc_def = facs.get("control_center")
    if cc_def:
        assignments[cc_def["id"]] = cc_ops
    assignments.update(power_assignments)

    base_ctx = build_full_base_context(assignments, config, duration_hours=24.0)
    cc_max_drain = 0.0
    if cc_def and cc_ops:
        cc_ev = evaluate_control_center(cc_def, cc_ops, base_ctx, config)
        cc_max_drain = cc_ev.max_drain_per_hour

    power_max_drain = 0.0
    for p_def in facs.get("power_plants", []):
        p_ops = power_assignments.get(p_def["id"], ())
        if p_ops:
            p_ev = evaluate_power_plant(p_def, p_ops, base_ctx, config)
            power_max_drain = max(power_max_drain, p_ev.max_drain_per_hour)

    num_pp = len(facs.get("power_plants", []))
    drone_rate = num_pp * 10.0 * (1.0 + base_ctx.tokens.drone_speed_bonus_pct / 100.0)
    reserved = frozenset(
        op.char_id
        for ops in assignments.values()
        for op in ops
    )
    return CCPowerRegime(
        name=name,
        cc_ops=cc_ops,
        power_assignments=power_assignments,
        tokens=base_ctx.tokens,
        cc_max_drain=cc_max_drain,
        power_max_drain=power_max_drain,
        drone_rate_per_hour=drone_rate,
        reserved_ids=reserved,
        regime_elite_facs=base_ctx.num_elite_facilities,
        regime_sui_facs=base_ctx.num_sui_facilities,
    )


def _token_signature(reg: CCPowerRegime) -> tuple[Any, ...]:
    t = reg.tokens
    return (
        round(t.cc_global_tp_eff, 2),
        round(t.cc_global_fac_eff, 2),
        round(t.cc_global_gold_eff, 2),
        round(t.cc_blacksteel_fac_eff, 2),
        round(t.cc_pinus_exp_eff, 2),
        round(t.cc_pinus_gold_eff, 2),
        round(t.cc_knight_fac_eff, 2),
        round(t.cc_glasgow_tp_eff, 2),
        round(t.cc_siracusa_tp_eff, 2),
        round(t.cc_kjerag_tp_eff, 2),
        t.cc_kjerag_tp_limit,
        round(t.cc_kjerag_3op_tp_eff, 2),
        t.cc_hoederer_tp_limit,
        round(t.cc_innate_drain_mod, 3),
        round(t.cc_other_room_drain_mod, 3),
        round(t.cc_support_room_drain_mod, 3),
        round(t.gladiia_cc_rate, 1),
        round(t.wild_mane_fac_eff, 2),
        t.effective_power_plants,
        t.power_operation_platforms,
        t.felvine,
        t.ursus_beverage,
        t.worldly_plight,
        t.perception_info,
        round(reg.cc_max_drain, 3),
        round(reg.power_max_drain, 3),
        round(reg.drone_rate_per_hour, 2),
    )


def _stage2_token_signature(reg: CCPowerRegime) -> tuple[Any, ...]:
    t = reg.tokens
    return _token_signature(reg) + (
        t.soundless_resonance,
        t.monster_meal,
        t.passion,
        t.intelligence_reserve,
        round(t.cc_dorm_all_rec, 3),
        round(t.cc_dorm_elite_rec, 3),
        round(t.cc_hire_speed_pct, 2),
        t.cc_saileach_hire_active,
        round(t.cc_clue_speed_pct, 2),
        round(t.cc_ines_clue_speed_pct, 2),
        round(t.office_clue_speed_pct, 2),
        round(t.drone_speed_bonus_pct, 2),
        t.office_extra_slots,
        t.blacksteel_in_base,
        t.rhine_in_base,
        t.durin_in_base,
        t.minos_in_base,
        t.wandering_medics_in_base,
        t.sui_non_dorm,
        t.abyssal_in_base,
        t.abyssal_non_dorm,
        t.gladiia_cc_active,
        round(reg.support_max_drain, 3),
        reg.assumed_dorm_count,
        reg.regime_elite_facs,
        reg.regime_sui_facs,
    )


def _cc_only_token_signature(reg: CCPowerRegime) -> tuple[Any, ...]:
    t = reg.tokens
    return (
        round(t.cc_global_tp_eff, 2),
        round(t.cc_global_fac_eff, 2),
        round(t.cc_global_gold_eff, 2),
        round(t.cc_blacksteel_fac_eff, 2),
        round(t.cc_pinus_exp_eff, 2),
        round(t.cc_pinus_gold_eff, 2),
        round(t.cc_knight_fac_eff, 2),
        round(t.cc_glasgow_tp_eff, 2),
        round(t.cc_siracusa_tp_eff, 2),
        round(t.cc_kjerag_tp_eff, 2),
        t.cc_kjerag_tp_limit,
        round(t.cc_kjerag_3op_tp_eff, 2),
        t.cc_hoederer_tp_limit,
        round(t.cc_innate_drain_mod, 3),
        round(t.cc_other_room_drain_mod, 3),
        round(t.cc_support_room_drain_mod, 3),
        round(t.gladiia_cc_rate, 1),
        t.felvine,
        t.ursus_beverage,
        t.worldly_plight,
        t.passion,
    )


def _discover_cc_groups(pool: list[OwnedOperator]) -> dict[str, list[OwnedOperator]]:
    """Discover Control Center archetype operator groups strictly from skill tags, buff_ids, and factions."""
    groups: dict[str, list[OwnedOperator]] = {
        "babel": [],
        "mlynar": [],
        "karlan": [],
        "eunectes": [],
        "pudding": [],
        "greyy_alt": [],
        "fac_factions": [],
        "tp_factions": [],
        "soubo": [],
        "sui": [],
        "ave_mujica": [],
        "rainbow": [],
        "wild_mane": [],
        "abyssal": [],
    }
    wild_mane_targets: list[str] = []
    for op in pool:
        for sk in op.skills_for_room("POWER"):
            pinfo = parse_power_skill(sk)
            if pinfo.special_tag == "justice_knight_wild_mane" and sk.description:
                wild_mane_targets.append(sk.description)

    def _add(key: str, op: OwnedOperator) -> None:
        if all(existing.char_id != op.char_id for existing in groups[key]):
            groups[key].append(op)

    for op in pool:
        ctrl_skills = op.skills_for_room("CONTROL")
        pwr_skills = op.skills_for_room("POWER")
        ctrl_tags = {parse_control_skill(sk).special_tag for sk in ctrl_skills}
        ctrl_bids = [sk.buff_id for sk in ctrl_skills]
        pwr_tags = {parse_power_skill(sk).special_tag for sk in pwr_skills}
        pwr_bids = [sk.buff_id for sk in pwr_skills]

        if (
            ctrl_tags & {"wisadel_babel", "wisadel_conspirator", "civilight_amiya_rec"}
            or any(b.startswith(("control_mp_expand_double", "control_meeting&ord", "control_mp_cost_double")) for b in ctrl_bids)
        ):
            _add("babel", op)
        if "mlynar_business" in ctrl_tags or any(b.startswith("control_mp_lonely") for b in ctrl_bids):
            _add("mlynar", op)
        if (
            ctrl_tags & {"gnosis_karlan", "reignfrost_karlan"}
            or any(b == "control_tra_limit&spd[000]" or b.startswith("control_tra_limit&spd3") for b in ctrl_bids)
        ):
            _add("karlan", op)
        if "eunectes_power_bot" in ctrl_tags or any(b.startswith("control_pow_bot") for b in ctrl_bids):
            _add("eunectes", op)
        if "pudding_overclock" in ctrl_tags or any(b.startswith("control_token_prod_spd[") for b in ctrl_bids):
            _add("pudding", op)
        if (
            pwr_tags & {"greyy_power_count", "greyy_max_drone"}
            or any(b.startswith(("power_count", "power_rec_drone")) for b in pwr_bids)
        ):
            _add("greyy_alt", op)
        if (
            ctrl_tags & {"flametail_pinus", "viviana_knight", "jessica_alt_blacksteel"}
            or any(b.startswith(("control_mp_psk", "control_prod_fraction", "control_bd_spd")) for b in ctrl_bids)
        ):
            _add("fac_factions", op)
        if (
            ctrl_tags & {"delphine_glasgow", "umiri_siracusa"}
            or any(b.startswith(("control_tra_limit&spd[010]", "control_tra_limit&spd2")) for b in ctrl_bids)
        ):
            _add("tp_factions", op)
        if (
            ctrl_tags & {"rathalos_felvine", "kirin_yato_felvine", "soubo_global_tp_7", "soubo_global_fac_2"}
            or any(b.startswith(("control_mp_bd2", "control_mp_cost&bd2[010]", "control_token_tra_spd", "control_token_prod_spd2")) for b in ctrl_bids)
        ):
            _add("soubo", op)
        if ctrl_tags & {
            "chongyue_wp",
            "chongyue_solitary",
            "ling_morale_bd",
            "ling_sui_reset",
            "dusk_wp",
            "dusk_pi",
        }:
            _add("sui", op)
        if (
            op.team_id == "mujica"
            or any("passion" in t for t in ctrl_tags)
            or any(
                b.startswith((
                    "control_mp_cost&trade",
                    "control_mp_bd&trade",
                    "control_dorm_bd",
                    "control_hire_spd&bd",
                    "control_meeting_spd&bd",
                    "control_prod_bd_spd",
                    "control_mp_cost&bd3",
                    "control_mp_cost_reset",
                    "control_mp&meet_spd",
                ))
                for b in ctrl_bids
            )
        ):
            _add("ave_mujica", op)
        if ctrl_tags & {"rainbow_cc_rec", "ela_cc_drain_others", "ash_intel", "tachanka_ursus_beverage"} or (
            op.team_id == "rainbow" and bool(ctrl_skills)
        ):
            _add("rainbow", op)
        if wild_mane_targets and any(op.name in desc for desc in wild_mane_targets):
            _add("wild_mane", op)
        if "gladiia_group_hunt" in ctrl_tags or any(b.startswith("control_mp_aegir2") for b in ctrl_bids):
            _add("abyssal", op)

    # Deterministic ordering within each discovered group (drain-reducing / higher-rarity anchors first)
    groups["babel"].sort(
        key=lambda o: (
            -max((max(0.0, -parse_control_skill(sk).other_room_drain_mod) for sk in o.skills_for_room("CONTROL")), default=0.0),
            -o.rarity,
            o.name,
        )
    )
    groups["rainbow"].sort(
        key=lambda o: (
            0
            if any(
                parse_control_skill(sk).special_tag in ("rainbow_cc_rec", "ela_cc_drain_others")
                for sk in o.skills_for_room("CONTROL")
            )
            else 1,
            -o.rarity,
            o.name,
        )
    )
    for k in (
        "mlynar",
        "karlan",
        "eunectes",
        "pudding",
        "greyy_alt",
        "fac_factions",
        "tp_factions",
        "soubo",
        "sui",
        "ave_mujica",
        "wild_mane",
        "abyssal",
    ):
        groups[k].sort(key=lambda o: (-o.rarity, o.name))
    return groups


def generate_cc_power_regimes(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    forbidden_ids: frozenset[str] = frozenset(),
    max_regimes: int | None = None,
) -> list[CCPowerRegime]:
    """Generate distinct high-value Control Center + Power Plant synergy regimes."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    power_list = facs.get("power_plants", [])
    cc_slots = int(cc_def["max_operators"]) if cc_def else 0

    pool = [op for op in owned_ops if op.char_id not in forbidden_ids]
    groups = _discover_cc_groups(pool)

    # Power Plant presets
    power_presets: dict[str, dict[str, tuple[OwnedOperator, ...]]] = {}
    for mode in (
        "max_drone",
        "eunectes_lancet",
        "eunectes_lancet_drone",
        "eunectes_lancet_robots",
        "greyy_alt_pp",
        "all_robots",
        "justice_knight_drone",
    ):
        pa = _pick_power_preset(pool, power_list, mode)
        if pa is not None:
            power_presets[mode] = pa

    if not power_presets and power_list:
        power_presets["empty"] = {p["id"]: () for p in power_list}
    elif not power_list:
        power_presets["none"] = {}

    default_pwr_key = "max_drone" if "max_drone" in power_presets else next(iter(power_presets))

    def _global_pair() -> list[OwnedOperator]:
        influence = len(facs["trading_posts"]) + len(power_list)
        territory = len(facs["factories"])

        tp_candidates: list[tuple[float, OwnedOperator]] = []
        fac_candidates: list[tuple[float, OwnedOperator]] = []
        lgd_fac3_ops: list[OwnedOperator] = []

        for op in pool:
            best_tp = 0.0
            best_fac = 0.0
            has_lgd_fac3 = False
            for sk in op.skills_for_room("CONTROL"):
                info = parse_control_skill(sk)
                if info.global_tp_eff > best_tp:
                    best_tp = info.global_tp_eff
                if info.global_fac_eff > best_fac:
                    best_fac = info.global_fac_eff
                if info.special_tag == "wang_expedience":
                    if influence >= territory:
                        best_tp = max(best_tp, 7.0)
                    else:
                        best_fac = max(best_fac, 2.0)
                if info.special_tag == "lgd_global_fac_3":
                    has_lgd_fac3 = True
            if best_tp > 0:
                tp_candidates.append((best_tp, op))
            if best_fac > 0:
                fac_candidates.append((best_fac, op))
            if has_lgd_fac3:
                lgd_fac3_ops.append(op)

        def _rank_key(item: tuple[float, OwnedOperator]) -> tuple[float, bool, float, int, str]:
            pct, op = item
            return (-pct, _has_tf_skill(op), -_op_cc_recovery_score(op), -op.rarity, op.name)

        tp_candidates.sort(key=_rank_key)
        fac_candidates.sort(key=_rank_key)
        tp_ids = {op.char_id for _p, op in tp_candidates}

        if lgd_fac3_ops:
            anchor = sorted(lgd_fac3_ops, key=lambda o: (_has_tf_skill(o), -_op_cc_recovery_score(o), -o.rarity, o.name))[0]
            other_lgd = [op for op in pool if op.group_id == "lgd" and op.char_id != anchor.char_id]
            if other_lgd:
                # Prefer an LGD partner that also brings global TP eff (e.g. Swire)
                other_lgd.sort(
                    key=lambda o: (o.char_id not in tp_ids, _has_tf_skill(o), -_op_cc_recovery_score(o), -o.rarity, o.name)
                )
                partner = other_lgd[0]
                chosen_lgd = [anchor, partner]
                if partner.char_id not in tp_ids:
                    for _p, tp_op in tp_candidates:
                        if tp_op.char_id not in {anchor.char_id, partner.char_id}:
                            chosen_lgd.append(tp_op)
                            break
                return chosen_lgd

        chosen_gp: list[OwnedOperator] = []
        used_gp: set[str] = set()
        if tp_candidates:
            op_tp = tp_candidates[0][1]
            chosen_gp.append(op_tp)
            used_gp.add(op_tp.char_id)
        for _p, op_fac in fac_candidates:
            if op_fac.char_id not in used_gp:
                chosen_gp.append(op_fac)
                break
        return chosen_gp

    # (regime_name, cc_core, preferred_power_keys, priority_keep)
    cc_specs: list[tuple[str, list[OwnedOperator], list[str], bool]] = []

    gp = _global_pair()
    babel = groups["babel"] or groups["mlynar"]
    karlan = groups["karlan"]
    fac_f = [
        op
        for op in groups["fac_factions"]
        if not any(
            parse_control_skill(sk).special_tag == "jessica_alt_blacksteel"
            for sk in op.skills_for_room("CONTROL")
        )
    ]

    if gp or babel:
        cc_specs.append(("global_babel", gp + babel, [default_pwr_key], True))
    if groups["mlynar"]:
        cc_specs.append(("mlynar_smileys", groups["mlynar"] + gp, [default_pwr_key], False))
    if gp:
        cc_specs.append(("global_no_babel", gp + fac_f, [default_pwr_key], False))
    if karlan:
        cc_specs.append(("karlan_global", karlan + gp + groups["mlynar"], [default_pwr_key], True))
        if babel:
            cc_specs.append(("karlan_babel", karlan + babel + gp[:1], [default_pwr_key], True))
    if groups["eunectes"]:
        eun_pwr_keys = [k for k in ("eunectes_lancet_drone", "eunectes_lancet_robots", "eunectes_lancet") if k in power_presets]
        if not eun_pwr_keys:
            eun_pwr_keys = [default_pwr_key]
        eun_anchor = groups["eunectes"][:1]
        eun_core_a = eun_anchor + gp + karlan[:1]
        cc_specs.append(("automation_eunectes", eun_core_a, eun_pwr_keys, True))
        if groups["pudding"]:
            cc_specs.append(("automation_eunectes_pudding", eun_anchor + groups["pudding"][:1] + gp, eun_pwr_keys, True))
        if babel:
            cc_specs.append(("automation_eunectes_babel", eun_anchor + babel + gp, eun_pwr_keys, False))
    if groups["greyy_alt"] and "greyy_alt_pp" in power_presets:
        cc_specs.append(("greyy_alt_global", gp + babel, ["greyy_alt_pp"], True))
        if karlan:
            cc_specs.append(("greyy_alt_karlan", karlan + gp, ["greyy_alt_pp"], False))
    if groups["pudding"] and "all_robots" in power_presets:
        cc_specs.append(("automation_pudding", groups["pudding"][:1] + gp + fac_f, ["all_robots"], True))
    if groups["fac_factions"]:
        cc_specs.append(("factory_factions", groups["fac_factions"] + gp, [default_pwr_key], False))
    if "justice_knight_drone" in power_presets and groups["wild_mane"]:
        cc_specs.append(("wild_mane_jk", gp + babel, ["justice_knight_drone"], False))
    if groups["tp_factions"]:
        cc_specs.append(("tp_factions", groups["tp_factions"] + karlan[:1] + gp, [default_pwr_key], False))
    if len(groups["soubo"]) >= 2:
        cc_specs.append(("soubo_felvine", groups["soubo"] + gp + karlan[:1], [default_pwr_key], False))
    if groups["sui"]:
        cc_specs.append(("sui_wp", groups["sui"] + gp, [default_pwr_key], False))
    if groups["abyssal"] and any(
        op.group_id == "abyssal"
        and not is_alter_operator(op.char_id)
        and all(op.char_id != g.char_id for g in groups["abyssal"])
        for op in pool
    ):
        cc_specs.append(("abyssal_gladiia", groups["abyssal"] + gp, [default_pwr_key], False))
    r6 = groups["rainbow"]
    if len(r6) >= 4:
        cc_specs.append(("r6_immortal", r6, [default_pwr_key], True))
    cc_specs.append(("minimal_clean", [], [default_pwr_key], True))

    candidates: list[tuple[bool, CCPowerRegime]] = []
    seen_assign: set[tuple[frozenset[str], frozenset[str]]] = set()

    for rname, core, pkeys, keep_flag in cc_specs:
        for pk in pkeys:
            pa = power_presets[pk]
            pwr_ids = {op.char_id for ops in pa.values() for op in ops}
            # Skip if a required core op conflicts with this power preset
            cc_core_disjoint = [op for op in core if op.char_id not in pwr_ids]
            if cc_slots > 0:
                cc_ops = _pad_cc_ops(cc_core_disjoint, pool, cc_slots, pwr_ids)
            else:
                cc_ops = ()
            sig = (frozenset(op.char_id for op in cc_ops), frozenset(pwr_ids))
            if sig in seen_assign:
                continue
            seen_assign.add(sig)
            reg_name = f"{rname}__{pk}" if len(pkeys) > 1 or pk != default_pwr_key else rname
            reg = _evaluate_regime(reg_name, cc_ops, pa, config)
            candidates.append((keep_flag, reg))

    # Deduplicate by exact token signature, keeping lowest combined drain then highest drone rate
    best_by_tok: dict[tuple[Any, ...], tuple[bool, CCPowerRegime]] = {}
    for keep_flag, reg in candidates:
        tsig = _token_signature(reg)
        prev = best_by_tok.get(tsig)
        if prev is None:
            best_by_tok[tsig] = (keep_flag, reg)
        else:
            prev_keep, prev_reg = prev
            better = (
                reg.combined_max_drain < prev_reg.combined_max_drain - 1e-6
                or (
                    abs(reg.combined_max_drain - prev_reg.combined_max_drain) <= 1e-6
                    and reg.drone_rate_per_hour > prev_reg.drone_rate_per_hour + 1e-6
                )
            )
            if better:
                best_by_tok[tsig] = (keep_flag or prev_keep, reg)
            elif keep_flag and not prev_keep:
                best_by_tok[tsig] = (True, prev_reg)

    all_regs = list(best_by_tok.values())

    def _heuristic_rank(item: tuple[bool, CCPowerRegime]) -> tuple[float, float, float]:
        keep_flag, r = item
        t = r.tokens
        syn_score = (
            t.cc_global_tp_eff
            + t.cc_global_fac_eff * 2.5
            + (12.0 if t.cc_kjerag_tp_limit > 0 else 0.0)
            + (8.0 if t.effective_power_plants > len(power_list) else 0.0)
            + (-t.cc_other_room_drain_mod * 40.0)
            + (10.0 if r.cc_max_drain == 0.0 and len(r.cc_ops) > 0 else 0.0)
            + (4.0 if keep_flag else 0.0)
        )
        return (-syn_score, r.combined_max_drain, -r.drone_rate_per_hour)

    all_regs.sort(key=_heuristic_rank)
    if max_regimes is None:
        return [r for _kf, r in all_regs]

    # Always preserve key archetype representatives within max_regimes
    chosen: list[CCPowerRegime] = []
    chosen_names: set[str] = set()
    for must_prefix in ("r6_immortal", "minimal_clean", "karlan_", "automation_eunectes", "global_babel"):
        for _kf, r in all_regs:
            if r.name.startswith(must_prefix) and r.name not in chosen_names:
                chosen.append(r)
                chosen_names.add(r.name)
                break
    for _kf, r in all_regs:
        if len(chosen) >= max_regimes:
            break
        if r.name not in chosen_names:
            chosen.append(r)
            chosen_names.add(r.name)

    return chosen[:max_regimes]


def _is_stage1_special_operator(
    op: OwnedOperator,
    room_type: str,
    product: str,
    tokens: BaseTokens,
    syn_flags: dict[str, bool],
) -> bool:
    if _is_special_operator(op, room_type, product, syn_flags):
        return True
    if room_type == "TRADING":
        if any(sk.buff_id.startswith(FULL_BASE_SPECIAL_BUFF_PREFIXES) for sk in op.trading_skills):
            return True
        if tokens.cc_kjerag_tp_limit > 0 and op.nation_id == "kjerag":
            return True
        if tokens.cc_glasgow_tp_eff > 0 and op.group_id == "glasgow":
            return True
        if tokens.cc_siracusa_tp_eff > 0 and op.nation_id == "siracusa":
            return True
        if tokens.cc_hoederer_tp_limit > 0 and op.name == "Hoederer":
            return True
        if op.name in DURIN_OPERATOR_NAMES and syn_flags.get("need_pozemka"):
            return True
    else:
        for sk in op.factory_skills:
            if not skill_applies_to_product(sk.targets, product):
                continue
            if sk.buff_id.startswith(FULL_BASE_SPECIAL_BUFF_PREFIXES):
                return True
            if sk.buff_id.startswith("manu_prod_spd&power"):
                return True
        if tokens.cc_pinus_exp_eff != 0 and op.group_id == "pinus":
            return True
        if tokens.cc_knight_fac_eff > 0 and op.name in KNIGHT_OPERATOR_NAMES:
            return True
        if tokens.cc_blacksteel_fac_eff > 0 and op.group_id == "blacksteel" and not is_alter_operator(op.char_id):
            return True
        if tokens.wild_mane_fac_eff > 0 and op.name == "Wild Mane":
            return True
        if op.group_id == "rhine" and not is_alter_operator(op.char_id) and product == "F_GOLD" and syn_flags.get("need_nasti"):
            return True
        if (
            tokens.gladiia_cc_rate > 0.0
            and op.group_id == "abyssal"
            and not is_alter_operator(op.char_id)
        ):
            return True
        if op.name in DURIN_OPERATOR_NAMES and syn_flags.get("need_pozemka"):
            return True
    return False


def _skill_structure_synergy_bonus(
    op: OwnedOperator,
    room_type: str,
    product: str,
    slots: int,
    tokens: BaseTokens,
    syn_flags: dict[str, bool],
) -> float:
    """Data-driven synergy potential from parsed skill mechanics (zero hardcoded operator names)."""
    bonus = 0.0
    if room_type == "TRADING":
        for sk in op.trading_skills:
            bid = sk.buff_id
            if bid.startswith("trade_ord_vodfox"):
                bonus += 45.0 * max(0, slots - 1)
            elif bid.startswith("trade_ord_long"):
                bonus += 35.0
            elif bid.startswith("trade_ord_spd_variable"):
                bonus += 50.0
            elif bid.startswith("trade_ord_spd&share"):
                bonus += 15.0 * max(0, slots - 1)
            elif bid.startswith("trade_ord_spd&cost_P"):
                bonus += 65.0
            elif bid.startswith((
                "trade_ord_spd&multiPar",
                "trade_ord_spd_par",
                "trade_ord_spd&par",
                "trade_ord_spd&gold",
                "trade_ord_line_gold",
                "trade_ord_line_durin",
            )):
                bonus += 35.0
            elif bid.startswith(("trade_ord_spd_bd_n1", "trade_ord_spd_bd_n2")) and tokens.dorm_operators_count > 0:
                bonus += 40.0
            if bid in TRADING_ORDER_LIMIT_MODS and TRADING_ORDER_LIMIT_MODS[bid] > 0:
                bonus += 3.0 * TRADING_ORDER_LIMIT_MODS[bid]
        if tokens.cc_kjerag_tp_limit > 0 and op.nation_id == "kjerag":
            bonus += 25.0
        if (
            (op.name in ("Exusiai", "Exusiai the New Covenant") and syn_flags.get("need_exusiai"))
            or (op.name == "Texas" and syn_flags.get("need_texas"))
            or (op.name == "Lappland" and syn_flags.get("need_lappland"))
            or (op.name == "Vigil" and syn_flags.get("need_vigil"))
            or (op.name == "Siege" and syn_flags.get("need_siege_or_glasgow"))
            or (op.name == "Gummy" and syn_flags.get("need_gummy"))
            or (op.name == "Ines" and syn_flags.get("need_ines"))
            or (op.name == "W" and syn_flags.get("need_w"))
            or (op.name == "Ulpianus" and syn_flags.get("need_ulpianus"))
        ):
            bonus += 30.0
    else:
        for sk in op.factory_skills:
            if not skill_applies_to_product(sk.targets, product):
                continue
            bid = sk.buff_id
            if bid.startswith("manu_prod_spd_variable"):
                bonus += 45.0
            elif bid.startswith((
                "manu_skill_change",
                "manu_skill_spd1",
                "manu_skill_limit",
                "manu_prod_spd&manu",
            )):
                bonus += 30.0
            elif bid.startswith(("manu_prod_spd_double", "manu_formula_spd_P")):
                bonus += 35.0
            elif bid.startswith("manu_prod_spd_bd_n1") and tokens.dorm_operators_count > 0:
                bonus += 40.0
            elif bid in PINUS_SYLVESTRIS_BUFF_IDS and tokens.cc_pinus_exp_eff != 0:
                bonus += 15.0
            if bid in FACTORY_CAPACITY_MODS and FACTORY_CAPACITY_MODS[bid] > 0:
                bonus += 2.0 * FACTORY_CAPACITY_MODS[bid]
        if tokens.gladiia_cc_rate > 0.0 and op.group_id == "abyssal" and not is_alter_operator(op.char_id):
            bonus += 3.0 * tokens.gladiia_cc_rate
        if (
            (op.name == "Warmy" and syn_flags.get("need_warmy"))
            or (op.name == "Tragodia" and syn_flags.get("need_tragodia"))
            or (op.name == "Ines" and syn_flags.get("need_ines"))
            or (op.name == "W" and syn_flags.get("need_w"))
            or (op.name == "Ulpianus" and syn_flags.get("need_ulpianus"))
            or (op.name == "Vigil" and syn_flags.get("need_vigil"))
        ):
            bonus += 30.0
    return bonus


def _estimate_op_candidate_potential(
    op: OwnedOperator,
    facility: dict[str, Any],
    clean_ctx: BaseContext | None,
    config: dict[str, Any] | None,
    syn_flags: dict[str, bool],
    duration_hours: float = 24.0,
) -> float:
    """Rank special candidates by exact solo evaluator output + skill-structure synergy potential."""
    room_type = facility["room_type"]
    product = facility.get("product", "LMD")
    slots = int(facility["max_operators"])
    tokens = clean_ctx.tokens if clean_ctx is not None else BaseTokens(full_base_active=True)

    if clean_ctx is not None and config is not None:
        local_ctx = _build_local_team_context(facility, (op,), clean_ctx)
        if room_type == "TRADING":
            tp_cfg = config["economics"]["trading_post_base"][str(int(facility["level"]))]
            order_probs = {int(k): float(v) for k, v in tp_cfg["order_probs"].items()}
            base_hours = {int(k): float(v) for k, v in tp_cfg["base_hours"].items()}
            lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
            exp_lmd = sum(p * bars * lmd_per_gold for bars, p in order_probs.items())
            exp_hr = sum(p * base_hours[bars] for bars, p in order_probs.items())
            base_lmd_hr = (exp_lmd / exp_hr) if exp_hr > 0 else 1.0
            ev = evaluate_trading_post(facility, (op,), local_ctx, config, duration_hours=duration_hours)
            solo_pct = ((ev.lmd_per_hour / base_lmd_hr) - 1.0) * 100.0
        else:
            ev = evaluate_factory(facility, (op,), local_ctx, config, duration_hours=duration_hours)
            solo_pct = ev.efficiency_pct
    else:
        solo_pct = _solo_eff_estimate(op, room_type, product, tokens)

    return solo_pct + _skill_structure_synergy_bonus(op, room_type, product, slots, tokens, syn_flags)


def _solo_eff_estimate(
    op: OwnedOperator,
    room_type: str,
    product: str,
    tokens: BaseTokens,
) -> float:
    eff = 0.0
    if room_type == "TRADING":
        for sk in op.trading_skills:
            eff += sk.base_efficiency
        if op.nation_id == "kjerag":
            eff += tokens.cc_kjerag_tp_eff + tokens.cc_kjerag_tp_limit * 3.0
        if op.group_id == "glasgow":
            eff += tokens.cc_glasgow_tp_eff
        if op.nation_id == "siracusa":
            eff += tokens.cc_siracusa_tp_eff
    else:
        for sk in op.factory_skills:
            if skill_applies_to_product(sk.targets, product):
                eff += sk.base_efficiency
        if op.group_id == "pinus":
            eff += tokens.cc_pinus_gold_eff if product == "F_GOLD" else tokens.cc_pinus_exp_eff
        if op.name in KNIGHT_OPERATOR_NAMES:
            eff += tokens.cc_knight_fac_eff
        if op.group_id == "blacksteel" and not is_alter_operator(op.char_id):
            eff += tokens.cc_blacksteel_fac_eff
    return eff


def select_candidates_for_facility_full(
    owned_ops: list[OwnedOperator],
    facility: dict[str, Any],
    tokens: BaseTokens,
    syn_flags: dict[str, bool],
    excluded_ids: frozenset[str] = frozenset(),
    max_candidates: int = 40,
    config: dict[str, Any] | None = None,
    duration_hours: float = 24.0,
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
) -> list[OwnedOperator]:
    """Select synergy/token-boosted operators plus top scalar operators, excluding CC/Power ops."""
    room_type = facility["room_type"]
    product = facility.get("product", "LMD")
    slots = int(facility["max_operators"])
    # Slightly wider pool for 1- or 2-slot rooms (C(n,1) and C(n,2) are cheap)
    eff_cap = max_candidates if slots >= 3 else max(max_candidates, 46)
    clean_ctx = (
        _clean_full_base_context(
            config, tokens, regime_elite_facs=regime_elite_facs, regime_sui_facs=regime_sui_facs
        )
        if config is not None
        else None
    )

    specials: list[OwnedOperator] = []
    single_scalars: list[tuple[float, OwnedOperator]] = []
    universal_scalars: list[tuple[float, OwnedOperator]] = []
    fillers: list[OwnedOperator] = []

    for op in owned_ops:
        if op.char_id in excluded_ids:
            continue
        if _is_stage1_special_operator(op, room_type, product, tokens, syn_flags):
            specials.append(op)
            continue

        eff_sum = _solo_eff_estimate(op, room_type, product, tokens)
        has_relevant = False
        is_universal = False
        for sk in op.skills_for_room(room_type):
            if room_type == "MANUFACTURE" and not skill_applies_to_product(sk.targets, product):
                continue
            has_relevant = True
            if room_type == "MANUFACTURE" and (
                not sk.targets or ("F_GOLD" in sk.targets and "F_EXP" in sk.targets)
            ):
                is_universal = True

        if has_relevant and eff_sum > 0:
            if room_type == "MANUFACTURE" and is_universal:
                universal_scalars.append((eff_sum, op))
            else:
                single_scalars.append((eff_sum, op))
        else:
            fillers.append(op)

    # Sort specials purely by exact solo evaluator output + skill-structure synergy potential
    specials.sort(
        key=lambda op: (
            -_estimate_op_candidate_potential(
                op, facility, clean_ctx, config, syn_flags, duration_hours=duration_hours
            ),
            -op.rarity,
            op.name,
        )
    )
    single_scalars.sort(key=lambda x: (-x[0], -x[1].rarity, x[1].name))
    universal_scalars.sort(key=lambda x: (-x[0], -x[1].rarity, x[1].name))

    chosen: list[OwnedOperator] = []
    seen: set[str] = set()

    # Reserve room for top scalars even when specials list is long
    spec_limit = max(20, eff_cap - 8) if len(specials) > eff_cap - 6 else len(specials)
    for op in specials[:spec_limit]:
        chosen.append(op)
        seen.add(op.char_id)

    for _, op in single_scalars:
        if len(chosen) >= eff_cap:
            break
        if op.char_id not in seen:
            chosen.append(op)
            seen.add(op.char_id)

    for _, op in universal_scalars:
        if len(chosen) >= eff_cap:
            break
        if op.char_id not in seen:
            chosen.append(op)
            seen.add(op.char_id)

    # Always ensure at least 2 fillers are available for Automation/small rosters;
    # prefer operators with no skills in the opposite production room so they don't starve cross-room specialists.
    other_room = "MANUFACTURE" if room_type == "TRADING" else "TRADING"
    fillers.sort(key=lambda o: (bool(o.skills_for_room(other_room)), o.name))
    filler_added = 0
    for op in fillers:
        if filler_added >= 2 and len(chosen) >= min(len(owned_ops) - len(excluded_ids), eff_cap):
            break
        if op.char_id not in seen:
            chosen.append(op)
            seen.add(op.char_id)
            filler_added += 1

    return chosen


def _clean_full_base_context(
    config: dict[str, Any],
    tokens: BaseTokens,
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
) -> BaseContext:
    tp_list = config["facilities"]["trading_posts"]
    fac_list = config["facilities"]["factories"]
    num_gold = sum(1 for f in fac_list if f["product"] == "F_GOLD")
    return BaseContext(
        num_trading_posts=len(tp_list),
        num_gold_factories=num_gold,
        num_recipe_types=len({f["product"] for f in fac_list}),
        stationed_names=frozenset(),
        trading_post_names=frozenset(),
        num_elite_facilities=regime_elite_facs,
        num_sui_facilities=regime_sui_facs,
        num_houei_in_trading=0,
        total_gold_production_lines=num_gold,
        tokens=tokens,
    )


def _build_local_team_context(
    facility: dict[str, Any],
    combo: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
) -> BaseContext:
    """Build exact per-team BaseContext (single source of truth for value and drain helpers)."""
    room_type = facility["room_type"]
    combo_names = frozenset(op.name for op in combo)
    tok = base_ctx.tokens
    combo_elite_facs = base_ctx.num_elite_facilities + (1 if any(op.group_id == "elite" for op in combo) else 0)
    combo_sui_facs = base_ctx.num_sui_facilities + (1 if any(op.group_id == "sui" for op in combo) else 0)
    combo_houei_tp = (
        sum(
            1
            for op in combo
            if any(sk.buff_id == "trade_ord_spd&limit_tag[000]" for sk in op.trading_skills)
        )
        if room_type == "TRADING"
        else 0
    )

    combo_bs = sum(1 for op in combo if op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
    combo_rhine = sum(1 for op in combo if op.group_id == "rhine" and not is_alter_operator(op.char_id))
    combo_durin = sum(1 for op in combo if op.name in DURIN_OPERATOR_NAMES)
    combo_sui = sum(1 for op in combo if op.group_id == "sui")
    combo_ah_fac = (
        sum(1 for op in combo if op.group_id == "abyssal" and not is_alter_operator(op.char_id))
        if room_type == "MANUFACTURE"
        else 0
    )

    local_pi = tok.perception_info
    local_wp = tok.worldly_plight
    local_ebenholz = tok.ebenholz_converts_pi
    if tok.dorm_operators_count > 0:
        if room_type == "MANUFACTURE":
            if any(sk.buff_id == "manu_prod_spd_bd_n1[000]" for op in combo for sk in op.factory_skills):
                local_pi += tok.dorm_operators_count
        elif room_type == "TRADING":
            if any(sk.buff_id == "trade_ord_spd_bd_n1[000]" for op in combo for sk in op.trading_skills):
                local_pi += tok.dorm_operators_count
                local_ebenholz = True
            if any(sk.buff_id == "trade_ord_spd_bd_n2[000]" for op in combo for sk in op.trading_skills):
                local_wp += tok.dorm_operators_count

    if (
        combo_bs > 0
        or combo_rhine > 0
        or combo_durin > 0
        or combo_sui > 0
        or combo_ah_fac > 0
        or local_pi != tok.perception_info
        or local_wp != tok.worldly_plight
        or local_ebenholz != tok.ebenholz_converts_pi
    ):
        local_tok = replace(
            tok,
            blacksteel_in_base=tok.blacksteel_in_base + combo_bs,
            rhine_in_base=tok.rhine_in_base + combo_rhine,
            durin_in_base=tok.durin_in_base + combo_durin,
            sui_non_dorm=tok.sui_non_dorm + combo_sui,
            abyssal_in_facs=tok.abyssal_in_facs + combo_ah_fac,
            perception_info=local_pi,
            worldly_plight=local_wp,
            ebenholz_converts_pi=local_ebenholz,
        )
    else:
        local_tok = tok
    local_gold_lines = base_ctx.total_gold_production_lines
    if room_type == "TRADING":
        # Kirara (trade_ord_line_gold) counts only actual Gold Factories, not Pozëmka's Durin lines
        actual_gold_factories = base_ctx.num_gold_factories
        durin_gold_lines = 0
        for op in combo:
            if any(sk.buff_id == "trade_ord_line_durin[010]" for sk in op.trading_skills):
                durin_gold_lines += min(4, local_tok.durin_in_base)
        extra_local_gold = 0
        for op in combo:
            for sk in op.trading_skills:
                if sk.buff_id == "trade_ord_line_gold[000]":
                    extra_local_gold += (actual_gold_factories // 4) * 2
                elif sk.buff_id == "trade_ord_line_gold[010]":
                    extra_local_gold += (actual_gold_factories // 2) * 2
        local_gold_lines = base_ctx.total_gold_production_lines + durin_gold_lines + extra_local_gold

    return BaseContext(
        num_trading_posts=base_ctx.num_trading_posts,
        num_gold_factories=base_ctx.num_gold_factories,
        num_recipe_types=base_ctx.num_recipe_types,
        stationed_names=combo_names,
        trading_post_names=combo_names if room_type == "TRADING" else frozenset(),
        num_elite_facilities=combo_elite_facs,
        num_sui_facilities=combo_sui_facs,
        num_houei_in_trading=combo_houei_tp,
        total_gold_production_lines=local_gold_lines,
        avg_orders_queued=base_ctx.avg_orders_queued,
        tokens=local_tok,
    )


def _evaluate_team_candidate_full(
    facility: dict[str, Any],
    combo: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float,
    cap_window_hours: float | None = None,
) -> TeamCandidate:
    weights = config["economics"]["weights"]
    room_type = facility["room_type"]
    local_ctx = _build_local_team_context(facility, combo, base_ctx)
    combo_names = local_ctx.stationed_names
    local_tok = local_ctx.tokens

    if room_type == "TRADING":
        ev: RoomEvaluation = evaluate_trading_post(
            facility, combo, local_ctx, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
        )
        primary_val = float(weights["trading_lmd"]) * ev.lmd_per_hour
        has_tv = any(
            sk.buff_id in TRADING_TIME_VARYING_BUFF_IDS
            for op in combo
            for sk in op.trading_skills
        )
    else:
        ev = evaluate_factory(
            facility, combo, local_ctx, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
        )
        if ev.product == "F_GOLD":
            primary_val = float(weights["factory_gold_lmd_equiv"]) * ev.gold_lmd_equiv_per_hour
        else:
            primary_val = float(weights["factory_exp"]) * ev.exp_per_hour
        has_tv = any(
            sk.buff_id in STAGE1_TIME_VARYING_BUFF_IDS and skill_applies_to_product(sk.targets, ev.product)
            for op in combo
            for sk in op.factory_skills
        )

    adds_two_gold = False
    zima_gummy_delta_exp = 0.0
    gold_line_delta_lmd = 0.0
    gold_line_delta_gold = 0.0
    ines_delta_lmd = 0.0
    ines_delta_gold = 0.0
    w_delta_lmd = 0.0
    w_delta_gold = 0.0
    ulpianus_delta_lmd = 0.0
    ulpianus_delta_gold = 0.0
    vigil_delta_lmd = 0.0
    vigil_delta_gold = 0.0

    if room_type == "TRADING":
        skill_ids = {sk.buff_id for op in combo for sk in op.trading_skills}
        if "trade_ord_line_gold[010]" in skill_ids and base_ctx.num_gold_factories >= 2:
            adds_two_gold = True
        if skill_ids & {"trade_ord_spd&gold[000]", "trade_ord_spd&gold[010]", "trade_ord_spd&gold[100]"}:
            ctx_gl = BaseContext(
                num_trading_posts=local_ctx.num_trading_posts,
                num_gold_factories=local_ctx.num_gold_factories,
                num_recipe_types=local_ctx.num_recipe_types,
                stationed_names=local_ctx.stationed_names,
                trading_post_names=local_ctx.trading_post_names,
                num_elite_facilities=local_ctx.num_elite_facilities,
                num_sui_facilities=local_ctx.num_sui_facilities,
                num_houei_in_trading=local_ctx.num_houei_in_trading,
                total_gold_production_lines=local_ctx.total_gold_production_lines + 2,
                avg_orders_queued=base_ctx.avg_orders_queued,
                tokens=local_tok,
            )
            ev_gl = evaluate_trading_post(
                facility, combo, ctx_gl, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
            )
            gold_line_delta_lmd = max(0.0, ev_gl.lmd_per_hour - ev.lmd_per_hour)
            gold_line_delta_gold = max(0.0, ev_gl.gold_consumed_per_hour - ev.gold_consumed_per_hour)

        def _partner_delta(partner_set: frozenset[str]) -> tuple[float, float]:
            ctx_p = BaseContext(
                num_trading_posts=local_ctx.num_trading_posts,
                num_gold_factories=local_ctx.num_gold_factories,
                num_recipe_types=local_ctx.num_recipe_types,
                stationed_names=local_ctx.stationed_names | partner_set,
                trading_post_names=local_ctx.trading_post_names,
                num_elite_facilities=local_ctx.num_elite_facilities,
                num_sui_facilities=local_ctx.num_sui_facilities,
                num_houei_in_trading=local_ctx.num_houei_in_trading,
                total_gold_production_lines=local_ctx.total_gold_production_lines,
                avg_orders_queued=local_ctx.avg_orders_queued,
                tokens=local_tok,
            )
            ev_p = evaluate_trading_post(
                facility, combo, ctx_p, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
            )
            return (
                max(0.0, ev_p.lmd_per_hour - ev.lmd_per_hour),
                max(0.0, ev_p.gold_consumed_per_hour - ev.gold_consumed_per_hour),
            )

        if (skill_ids & {"trade_ord_par&per[000]", "trade_ord_par&per[001]"}) and "Ines" not in combo_names:
            ines_delta_lmd, ines_delta_gold = _partner_delta(frozenset({"Ines"}))
        if "trade_ord_par&per[001]" in skill_ids and "W" not in combo_names:
            w_delta_lmd, w_delta_gold = _partner_delta(frozenset({"W"}))
        if (skill_ids & {"trade_ord_spd_ext[000]", "trade_ord_spd_ext[001]"}) and "Ulpianus" not in combo_names:
            ulpianus_delta_lmd, ulpianus_delta_gold = _partner_delta(frozenset({"Ulpianus"}))
        if (skill_ids & {"trade_ord_spd_ext[020]", "trade_ord_spd_ext[021]"}) and "Vigil" not in combo_names:
            vigil_delta_lmd, vigil_delta_gold = _partner_delta(frozenset({"Vigil"}))
    elif facility.get("product") == "F_EXP":
        skill_ids = {sk.buff_id for op in combo for sk in op.factory_skills}
        if "manu_formula_spd_P[000]" in skill_ids:
            ctx_g = BaseContext(
                num_trading_posts=local_ctx.num_trading_posts,
                num_gold_factories=local_ctx.num_gold_factories,
                num_recipe_types=local_ctx.num_recipe_types,
                stationed_names=local_ctx.stationed_names,
                trading_post_names=frozenset({"Gummy"}),
                num_elite_facilities=local_ctx.num_elite_facilities,
                num_sui_facilities=local_ctx.num_sui_facilities,
                num_houei_in_trading=local_ctx.num_houei_in_trading,
                total_gold_production_lines=local_ctx.total_gold_production_lines,
                avg_orders_queued=local_ctx.avg_orders_queued,
                tokens=local_tok,
            )
            ev_g = evaluate_factory(
                facility, combo, ctx_g, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
            )
            zima_gummy_delta_exp = max(0.0, ev_g.exp_per_hour - ev.exp_per_hour)

    return TeamCandidate(
        operators=combo,
        op_ids=frozenset(op.char_id for op in combo),
        max_drain=ev.max_drain_per_hour,
        lmd_per_hour=ev.lmd_per_hour,
        gold_prod_per_hour=ev.gold_produced_per_hour,
        gold_lmd_equiv_per_hour=ev.gold_lmd_equiv_per_hour,
        gold_cons_per_hour=ev.gold_consumed_per_hour,
        exp_per_hour=ev.exp_per_hour,
        primary_value=primary_val,
        has_time_varying=has_tv,
        has_gummy=(room_type == "TRADING" and "Gummy" in combo_names),
        has_ines=("Ines" in combo_names),
        has_w=("W" in combo_names),
        has_ulpianus=("Ulpianus" in combo_names),
        has_vigil=("Vigil" in combo_names),
        adds_two_gold_lines=adds_two_gold,
        zima_gummy_delta_exp=zima_gummy_delta_exp,
        gold_line_delta_lmd=gold_line_delta_lmd,
        gold_line_delta_gold_cons=gold_line_delta_gold,
        ines_delta_lmd=ines_delta_lmd,
        ines_delta_gold_cons=ines_delta_gold,
        w_delta_lmd=w_delta_lmd,
        w_delta_gold_cons=w_delta_gold,
        ulpianus_delta_lmd=ulpianus_delta_lmd,
        ulpianus_delta_gold_cons=ulpianus_delta_gold,
        vigil_delta_lmd=vigil_delta_lmd,
        vigil_delta_gold_cons=vigil_delta_gold,
        drone_lmd_per_drone=ev.drone_lmd_per_drone,
        drone_gold_per_drone=ev.drone_gold_per_drone,
    )


def generate_room_teams_full(
    owned_ops: list[OwnedOperator],
    facility: dict[str, Any],
    tokens: BaseTokens,
    config: dict[str, Any],
    syn_flags: dict[str, bool],
    excluded_ids: frozenset[str] = frozenset(),
    duration_hours: float = 24.0,
    max_teams: int = 140,
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
    max_candidates: int | None = None,
    cap_window_hours: float | None = None,
) -> list[TeamCandidate]:
    """Generate candidate teams for one room template under fixed CC/Power BaseTokens."""
    cand_kwargs: dict[str, Any] = {
        "excluded_ids": excluded_ids,
        "config": config,
        "duration_hours": duration_hours,
        "regime_elite_facs": regime_elite_facs,
        "regime_sui_facs": regime_sui_facs,
    }
    if max_candidates is not None:
        cand_kwargs["max_candidates"] = max_candidates
    candidates = select_candidates_for_facility_full(
        owned_ops,
        facility,
        tokens,
        syn_flags,
        **cand_kwargs,
    )
    slots = int(facility["max_operators"])
    team_size = min(slots, len(candidates))
    if team_size == 0:
        return [
            TeamCandidate(
                operators=(),
                op_ids=frozenset(),
                max_drain=0.0,
                lmd_per_hour=0.0,
                gold_prod_per_hour=0.0,
                gold_lmd_equiv_per_hour=0.0,
                gold_cons_per_hour=0.0,
                exp_per_hour=0.0,
                primary_value=0.0,
            )
        ]

    clean_ctx = _clean_full_base_context(
        config, tokens, regime_elite_facs=regime_elite_facs, regime_sui_facs=regime_sui_facs
    )
    scored: list[TeamCandidate] = [
        _evaluate_team_candidate_full(
            facility, combo, clean_ctx, config, duration_hours, cap_window_hours=cap_window_hours
        )
        for combo in combinations(candidates, team_size)
    ]
    other_room = "MANUFACTURE" if facility["room_type"] == "TRADING" else "TRADING"
    scored.sort(
        key=lambda t: (
            -t.primary_value,
            t.max_drain,
            sum(1 for o in t.operators if o.skills_for_room(other_room)),
        )
    )

    if len(scored) <= max_teams:
        return scored

    kept: dict[frozenset[str], TeamCandidate] = {}

    def _add_with_quota(pool: list[TeamCandidate], limit: int, max_per_op: int) -> None:
        op_counts: dict[str, int] = {}
        added = 0
        for t in pool:
            if t.op_ids in kept:
                continue
            if any(op_counts.get(cid, 0) >= max_per_op for cid in t.op_ids):
                continue
            kept[t.op_ids] = t
            for cid in t.op_ids:
                op_counts[cid] = op_counts.get(cid, 0) + 1
            added += 1
            if added >= limit:
                break

    _add_with_quota(scored, limit=100, max_per_op=20)

    by_drain: dict[float, list[TeamCandidate]] = {}
    for t in scored:
        by_drain.setdefault(round(t.max_drain, 2), []).append(t)
    for bucket_teams in by_drain.values():
        _add_with_quota(bucket_teams, limit=8, max_per_op=4)

    if facility.get("product") == "F_GOLD":
        by_gold = sorted(scored, key=lambda t: (-t.gold_prod_per_hour, t.max_drain))
        _add_with_quota(by_gold, limit=15, max_per_op=6)
    elif facility["room_type"] == "TRADING":
        by_lmd_per_gold = sorted(
            scored,
            key=lambda t: (-(t.lmd_per_hour / max(t.gold_cons_per_hour, 1e-6)), -t.lmd_per_hour),
        )
        _add_with_quota(by_lmd_per_gold, limit=15, max_per_op=6)

    cross_teams = [t for t in scored if t.has_cross_room_feature]
    _add_with_quota(cross_teams, limit=12, max_per_op=5)

    tv_teams = [t for t in scored if t.has_time_varying]
    _add_with_quota(tv_teams, limit=8, max_per_op=4)

    result = list(kept.values())
    result.sort(key=lambda t: (-t.primary_value, t.max_drain))
    return result


def _reevaluate_teams_full(
    teams: list[TeamCandidate],
    facility: dict[str, Any],
    tokens: BaseTokens,
    config: dict[str, Any],
    duration_hours: float,
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
    cap_window_hours: float | None = None,
    force_all: bool = False,
) -> list[TeamCandidate]:
    if not force_all and not any(t.has_time_varying for t in teams):
        return teams
    clean_ctx = _clean_full_base_context(
        config, tokens, regime_elite_facs=regime_elite_facs, regime_sui_facs=regime_sui_facs
    )
    return [
        _evaluate_team_candidate_full(
            facility, t.operators, clean_ctx, config, duration_hours, cap_window_hours=cap_window_hours
        )
        if (force_all or t.has_time_varying)
        else t
        for t in teams
    ]


def _collect_stage1_syn_flags(owned_ops: list[OwnedOperator]) -> dict[str, bool]:
    flags = _collect_roster_synergy_flags(owned_ops)
    all_buffs = {sk.buff_id for op in owned_ops for sk in op.active_skills}
    flags["need_pozemka"] = "trade_ord_line_durin[010]" in all_buffs
    flags["need_nasti"] = "manu_formula_spd&cost_bd[100]" in all_buffs
    return flags


def _merge_regime_and_prod(
    regime: CCPowerRegime,
    prod_assignments: dict[str, tuple[OwnedOperator, ...]],
    config: dict[str, Any],
) -> dict[str, tuple[OwnedOperator, ...]]:
    out = dict(prod_assignments)
    cc_def = config["facilities"].get("control_center")
    if cc_def:
        out[cc_def["id"]] = regime.cc_ops
    for pid, pops in regime.power_assignments.items():
        out[pid] = pops
    return out


def _single_shift_score(
    ev: FullShiftEvaluation,
    config: dict[str, Any],
    gold_mode: str,
    drone_lmd_value: float,
) -> float:
    weights = config["economics"]["weights"]
    drone_bonus = (
        evaluate_optimal_drone_allocation([ev], [1.0], config, gold_mode)[0]
        if drone_lmd_value > 0.0
        else 0.0
    )
    if gold_mode == "balanced":
        eff_lmd = ev.trading_lmd_per_hour
        if ev.gold_consumed_per_hour > ev.gold_produced_per_hour and ev.gold_consumed_per_hour > 1e-9:
            eff_lmd *= ev.gold_produced_per_hour / ev.gold_consumed_per_hour
        surplus = max(0.0, ev.gold_produced_per_hour - ev.gold_consumed_per_hour)
        tie = 0.05 * float(config["economics"]["lmd_per_gold_bar"]) * surplus
        return (
            float(weights["factory_gold_lmd_equiv"]) * (eff_lmd + tie)
            + float(weights["factory_exp"]) * ev.exp_per_hour
            + drone_bonus
        )
    return ev.instant_value_per_hour + drone_bonus


def _add_milp_drone_valuation_terms(
    solver: Any,
    shift_tag: str,
    rvars: dict[str, list[tuple[TeamCandidate, Any]]],
    tpl_by_key: dict[str, RoomTemplate],
    pwr_vars: list[tuple[SupportPowerCand, Any]],
    reg_t: CCPowerRegime | None,
    config: dict[str, Any],
    sw: float,
    gold_mode: str,
    drone_lmd_value: float,
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]:
    """Couple Power Plant drone output to actual staffed TP/Factory drone yields inside MILP."""
    lmd_terms: list[Any] = []
    gold_prod_terms: list[Any] = []
    gold_cons_terms: list[Any] = []
    exp_terms: list[Any] = []
    drone_val_terms: list[Any] = []
    if drone_lmd_value <= 0.0 or reg_t is None or sw <= 0.0:
        return lmd_terms, gold_prod_terms, gold_cons_terms, exp_terms, drone_val_terms

    econ = config["economics"]
    facs = config["facilities"]
    weights = econ["weights"]
    w_tr = float(weights["trading_lmd"])
    w_gold = float(weights["factory_gold_lmd_equiv"])
    w_exp = float(weights["factory_exp"])
    lmd_per_gold = float(econ["lmd_per_gold_bar"])
    power_list = facs.get("power_plants", [])
    has_gold_fac = any(f.get("product") == "F_GOLD" for f in facs.get("factories", []))
    gold_pd = (0.05 * float(econ["gold_factory_base_bars_per_hour"])) if has_gold_fac else 0.0
    exp_base_map = econ["exp_factory_base_exp_per_hour"]
    exp_facs = [f for f in facs.get("factories", []) if f.get("product") != "F_GOLD"]
    exp_pd = (
        max(0.05 * float(exp_base_map[str(int(f["level"]))]) for f in exp_facs)
        if exp_facs
        else 0.0
    )
    tp_list = facs.get("trading_posts", [])

    d_expr = reg_t.drone_rate_per_hour + (
        solver.Sum([pc.drone_delta * vp for pc, vp in pwr_vars]) if pwr_vars else 0.0
    )
    d_max = max(reg_t.drone_rate_per_hour + 50.0, 10.0 * len(power_list) * 1.6)

    if gold_mode != "balanced":
        base_cands: list[float] = []
        if has_gold_fac:
            base_cands.append(w_gold * gold_pd * lmd_per_gold)
        if exp_facs:
            base_cands.append(w_exp * exp_pd)
        for tp in tp_list:
            tp_cfg = econ["trading_post_base"][str(int(tp["level"]))]
            probs = tp_cfg["order_probs"]
            hrs = tp_cfg["base_hours"]
            e_lmd = sum(float(p) * int(b) * lmd_per_gold for b, p in probs.items())
            e_hr = sum(float(p) * float(hrs[b]) for b, p in probs.items())
            if e_hr > 0:
                base_cands.append(w_tr * 0.05 * (e_lmd / e_hr))
        v_base = max(base_cands, default=0.0)
        drone_val_terms.append((sw * v_base) * d_expr)

        tiers: dict[float, list[Any]] = {}
        for k, pairs in rvars.items():
            if tpl_by_key[k].representative["room_type"] != "TRADING":
                continue
            for tc, x in pairs:
                dv_q = round(w_tr * tc.drone_lmd_per_drone - v_base, 2)
                if dv_q > 0.01:
                    tiers.setdefault(dv_q, []).append(x)
        if tiers:
            y_tiers: list[Any] = []
            d_tiers: list[Any] = []
            for t_idx, (dv_q, t_vars) in enumerate(sorted(tiers.items(), reverse=True)):
                y_t = solver.NumVar(0.0, 1.0, f"{shift_tag}_dr_yu_{t_idx}")
                d_t = solver.NumVar(0.0, d_max, f"{shift_tag}_dr_du_{t_idx}")
                solver.Add(y_t <= solver.Sum(t_vars))
                solver.Add(d_t <= d_max * y_t)
                y_tiers.append(y_t)
                d_tiers.append(d_t)
                drone_val_terms.append((sw * dv_q) * d_t)
            solver.Add(solver.Sum(y_tiers) <= 1.0)
            solver.Add(solver.Sum(d_tiers) <= d_expr)
        return lmd_terms, gold_prod_terms, gold_cons_terms, exp_terms, drone_val_terms

    # Balanced Gold mode: route shift drones across Gold Fac, EXP Fac, vanilla TP, and boosted TP tiers
    alloc_vars: list[Any] = []
    if has_gold_fac:
        d_gold = solver.NumVar(0.0, d_max, f"{shift_tag}_dr_bg")
        alloc_vars.append(d_gold)
        gold_prod_terms.append((sw * gold_pd) * d_gold)
    if exp_facs:
        d_exp = solver.NumVar(0.0, d_max, f"{shift_tag}_dr_be")
        alloc_vars.append(d_exp)
        exp_terms.append((sw * exp_pd) * d_exp)

    best_van_lmd_pd = 0.0
    best_van_gold_pd = 0.0
    for tp in tp_list:
        tp_cfg = econ["trading_post_base"][str(int(tp["level"]))]
        probs = tp_cfg["order_probs"]
        hrs = tp_cfg["base_hours"]
        e_lmd = sum(float(p) * int(b) * lmd_per_gold for b, p in probs.items())
        e_gold = sum(float(p) * int(b) for b, p in probs.items())
        e_hr = sum(float(p) * float(hrs[b]) for b, p in probs.items())
        if e_hr > 0 and 0.05 * (e_lmd / e_hr) > best_van_lmd_pd:
            best_van_lmd_pd = 0.05 * (e_lmd / e_hr)
            best_van_gold_pd = 0.05 * (e_gold / e_hr)
    if tp_list and best_van_lmd_pd > 0.0:
        d_tp_base = solver.NumVar(0.0, d_max, f"{shift_tag}_dr_btp0")
        alloc_vars.append(d_tp_base)
        lmd_terms.append((sw * best_van_lmd_pd) * d_tp_base)
        gold_cons_terms.append((sw * best_van_gold_pd) * d_tp_base)

    tp_tiers: dict[tuple[float, float], list[Any]] = {}
    for k, pairs in rvars.items():
        if tpl_by_key[k].representative["room_type"] != "TRADING":
            continue
        for tc, x in pairs:
            lq = round(tc.drone_lmd_per_drone, 2)
            gq = round(tc.drone_gold_per_drone, 4)
            if lq > best_van_lmd_pd + 0.01:
                tp_tiers.setdefault((lq, gq), []).append(x)
    for t_idx, ((lq, gq), t_vars) in enumerate(sorted(tp_tiers.items(), reverse=True)):
        d_t = solver.NumVar(0.0, d_max, f"{shift_tag}_dr_btp_{t_idx}")
        solver.Add(d_t <= d_max * solver.Sum(t_vars))
        alloc_vars.append(d_t)
        lmd_terms.append((sw * lq) * d_t)
        gold_cons_terms.append((sw * gq) * d_t)

    if alloc_vars:
        solver.Add(solver.Sum(alloc_vars) <= d_expr)
    return lmd_terms, gold_prod_terms, gold_cons_terms, exp_terms, drone_val_terms


def optimize_full_shift_stage1(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    duration_hours: float = 24.0,
    gold_mode: str = "uncapped",
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    max_regimes: int = 16,
) -> FullShiftEvaluation:
    """Find the best single-shift assignment across Control Center, Power, TP, and Factories."""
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
    regimes = generate_cc_power_regimes(owned_ops, effective_config, max_regimes=max_regimes)

    best_eval: FullShiftEvaluation | None = None
    best_score = -1.0

    for reg in regimes:
        teams_by_tpl = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg.reserved_ids,
                duration_hours=duration_hours,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
            )
            for tpl in templates
        }
        solved = _solve_milp_model(
            templates,
            teams_by_tpl,
            teams_by_tpl,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=False,
        )
        prod_assign = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
        used = set(reg.reserved_ids) | {op.char_id for ops in prod_assign.values() for op in ops}
        prod_assign = _fill_partial_rooms(prod_assign, facilities_ordered, owned_ops, used)
        full_assign = _merge_regime_and_prod(reg, prod_assign, effective_config)
        ev = evaluate_full_shift(full_assign, effective_config, duration_hours=duration_hours)
        sc = _single_shift_score(ev, effective_config, gold_mode, drone_lmd_value)
        if best_eval is None or sc > best_score + 1e-6:
            best_eval = ev
            best_score = sc

    if best_eval is None:
        return evaluate_full_shift({}, effective_config, duration_hours=duration_hours)
    return best_eval


def _build_shift_b_regimes(
    reg_a: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    allow_immortal_cc_reuse: bool,
) -> list[CCPowerRegime]:
    facs = config["facilities"]
    power_list = facs.get("power_plants", [])

    if allow_immortal_cc_reuse and reg_a.cc_max_drain == 0.0 and len(reg_a.cc_ops) > 0:
        pool_b = [op for op in owned_ops if op.char_id not in reg_a.reserved_ids]
        pa_b = _pick_power_preset(pool_b, power_list, "max_drone")
        if pa_b is None:
            pa_b = {p["id"]: () for p in power_list}
        reg_b = _evaluate_regime(f"{reg_a.name}_immortal_b", reg_a.cc_ops, pa_b, config)
        return [reg_b]

    b_regs = generate_cc_power_regimes(
        owned_ops, config, forbidden_ids=reg_a.reserved_ids, max_regimes=8
    )
    if not b_regs:
        empty_pwr = {p["id"]: () for p in power_list}
        return [_evaluate_regime("empty_b", (), empty_pwr, config)]

    # Prefer Shift B regimes with strong globals and low drain
    def _b_rank(r: CCPowerRegime) -> tuple[float, float, float]:
        t = r.tokens
        sc = (
            t.cc_global_tp_eff
            + t.cc_global_fac_eff * 2.5
            + (8.0 if t.cc_kjerag_tp_limit > 0 else 0.0)
            + (6.0 if t.effective_power_plants > len(power_list) else 0.0)
            + (-t.cc_other_room_drain_mod * 20.0)
        )
        return (-sc, r.combined_max_drain, -r.drone_rate_per_hour)

    b_regs.sort(key=_b_rank)
    return b_regs[:1]


def optimize_two_shifts_stage1(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    mode: str = "cycle_avg",
    gold_mode: str = "uncapped",
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    allow_immortal_cc_reuse: bool = True,
    max_regimes: int = 12,
) -> FullTwoShiftEvaluation:
    """Jointly optimize two rotating shifts across Control Center, Power, TP, and Factories."""
    if mode not in ("cycle_avg", "greedy_shift_a"):
        raise ValueError(f"Unknown mode '{mode}'. Use 'cycle_avg' or 'greedy_shift_a'.")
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

    max_morale = float(effective_config["morale"]["max_morale"])
    dorm_rec = float(effective_config["morale"]["dorm_recovery_per_hour"])
    t_b = max_morale / dorm_rec

    # Phase 1: generate Shift A regimes and shortlist top distinct options via fast 24h MILP
    regimes_a = generate_cc_power_regimes(owned_ops, effective_config, max_regimes=max_regimes)
    scored_regimes: list[tuple[float, CCPowerRegime]] = []
    for reg in regimes_a:
        teams_a_fast = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg.reserved_ids,
                duration_hours=24.0,
                max_teams=100,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=12.0,
            )
            for tpl in templates
        }
        solved = _solve_milp_model(
            templates,
            teams_a_fast,
            teams_a_fast,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=False,
            time_limit_ms=2500,
        )
        prod_a = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
        used = set(reg.reserved_ids) | {op.char_id for ops in prod_a.values() for op in ops}
        prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used)
        ev_fast = evaluate_full_shift(
            _merge_regime_and_prod(reg, prod_a, effective_config),
            effective_config,
            24.0,
            cap_window_hours=12.0,
        )
        # Weight slightly by expected Shift A length so Babel drain-reduction regimes make the shortlist
        d_est = max(ev_fast.max_production_drain_per_hour, reg.combined_max_drain, 0.25)
        t_a_est = max_morale / d_est
        w_a_est = t_a_est / (t_a_est + t_b)
        rank_sc = _single_shift_score(ev_fast, effective_config, gold_mode, drone_lmd_value) * (0.5 + 0.5 * w_a_est)
        scored_regimes.append((rank_sc, reg))

    scored_regimes.sort(key=lambda x: -x[0])
    shortlist: list[CCPowerRegime] = []
    shortlist_names: set[str] = set()
    for _sc, r in scored_regimes:
        if len(shortlist) >= 4:
            break
        shortlist.append(r)
        shortlist_names.add(r.name)
    # Preserve r6_immortal when immortal CC reuse is enabled (max 5 total)
    if allow_immortal_cc_reuse:
        for _sc, r in scored_regimes:
            if r.name.startswith("r6_immortal") and r.name not in shortlist_names:
                shortlist.append(r)
                shortlist_names.add(r.name)
                break

    # Phase 2: solve exact two-shift cycle for each shortlisted (Shift A, Shift B) regime pair
    best_eval: FullTwoShiftEvaluation | None = None

    for reg_a in shortlist:
        b_regimes = _build_shift_b_regimes(reg_a, owned_ops, effective_config, allow_immortal_cc_reuse)
        for reg_b in b_regimes:
            prod_excluded = reg_a.reserved_ids | reg_b.reserved_ids
            teams_a_base = {
                tpl.key: generate_room_teams_full(
                    owned_ops,
                    tpl.representative,
                    reg_a.tokens,
                    effective_config,
                    syn_flags,
                    excluded_ids=prod_excluded,
                    duration_hours=24.0,
                    regime_elite_facs=reg_a.regime_elite_facs,
                    regime_sui_facs=reg_a.regime_sui_facs,
                    cap_window_hours=12.0,
                )
                for tpl in templates
            }
            teams_b_base = {
                tpl.key: generate_room_teams_full(
                    owned_ops,
                    tpl.representative,
                    reg_b.tokens,
                    effective_config,
                    syn_flags,
                    excluded_ids=prod_excluded,
                    duration_hours=t_b,
                    regime_elite_facs=reg_b.regime_elite_facs,
                    regime_sui_facs=reg_b.regime_sui_facs,
                    cap_window_hours=min(t_b, 12.0),
                )
                for tpl in templates
            }

            if mode == "greedy_shift_a":
                solved_a = _solve_milp_model(
                    templates,
                    teams_a_base,
                    teams_b_base,
                    w_a=1.0,
                    w_b=0.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    solve_a=True,
                    solve_b=False,
                    time_limit_ms=2500,
                )
                prod_a = solved_a[0] if solved_a else {f["id"]: () for f in facilities_ordered}
                used_a = set(prod_excluded) | {op.char_id for ops in prod_a.values() for op in ops}
                prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
                shift_a_full = _merge_regime_and_prod(reg_a, prod_a, effective_config)
                empty_b_full = _merge_regime_and_prod(reg_b, {f["id"]: () for f in facilities_ordered}, effective_config)
                init_ev = evaluate_full_two_shift_schedule(
                    shift_a_full,
                    empty_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                max_b_drain = min(max_morale / t_b, (dorm_rec * init_ev.shift_a_hours) / t_b)
                if reg_b.combined_max_drain > max_b_drain + 1e-6:
                    continue
                teams_b_feas = {
                    k: [t for t in opts if t.max_drain <= max_b_drain + 1e-6]
                    for k, opts in teams_b_base.items()
                }
                solved_b = _solve_milp_model(
                    templates,
                    teams_a_base,
                    teams_b_feas,
                    w_a=0.0,
                    w_b=1.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    forbidden_a=frozenset(op.char_id for ops in prod_a.values() for op in ops),
                    solve_a=False,
                    solve_b=True,
                    time_limit_ms=2500,
                )
                prod_b = solved_b[1] if solved_b else {f["id"]: () for f in facilities_ordered}
                used_all = set(used_a) | {op.char_id for ops in prod_b.values() for op in ops}
                prod_b = _fill_partial_rooms(prod_b, facilities_ordered, owned_ops, used_all)
                shift_b_full = _merge_regime_and_prod(reg_b, prod_b, effective_config)
                ev = evaluate_full_two_shift_schedule(
                    shift_a_full,
                    shift_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if ev.steady_state_feasible and (
                    best_eval is None or ev.objective_per_hour > best_eval.objective_per_hour + 1e-6
                ):
                    best_eval = ev
                continue

            # cycle_avg mode: sweep attainable Shift A drain caps for this (reg_a, reg_b) pair
            if mode == "greedy_shift_a":
                solved_a = _solve_milp_model_stage2(
                    templates,
                    teams_a_base,
                    teams_b_base,
                    extras_a_base,
                    extras_b_base,
                    w_a=1.0,
                    w_b=0.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    solve_a=True,
                    solve_b=False,
                    time_limit_ms=2500,
                )
                prod_a = solved_a[0] if solved_a else {f["id"]: () for f in facilities_ordered}
                used_a = set(prod_excluded) | {op.char_id for ops in prod_a.values() for op in ops}
                prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
                shift_a_init = _merge_stage2_assignment(reg_a, prod_a, owned_ops, effective_config)
                empty_b_full = _merge_stage2_assignment(
                    reg_b, {f["id"]: () for f in facilities_ordered}, owned_ops, effective_config
                )
                init_ev = evaluate_full_two_shift_schedule(
                    shift_a_init,
                    empty_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                max_b_drain = min(max_morale / t_b, (dorm_rec * init_ev.shift_a_hours) / t_b)
                if reg_b.combined_max_drain > max_b_drain + 1e-6:
                    continue
                teams_b_feas = {
                    k: [t for t in opts if t.max_drain <= max_b_drain + 1e-6]
                    for k, opts in teams_b_base.items()
                }
                solved_b = _solve_milp_model_stage2(
                    templates,
                    teams_a_base,
                    teams_b_feas,
                    extras_a_base,
                    extras_b_base,
                    w_a=0.0,
                    w_b=1.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    forbidden_a=frozenset(op.char_id for ops in prod_a.values() for op in ops),
                    solve_a=False,
                    solve_b=True,
                    time_limit_ms=2500,
                )
                prod_b = solved_b[1] if solved_b else {f["id"]: () for f in facilities_ordered}
                used_all = set(used_a) | {op.char_id for ops in prod_b.values() for op in ops}
                prod_b = _fill_partial_rooms(prod_b, facilities_ordered, owned_ops, used_all)

                work_a_ops = [op for ops in prod_a.values() for op in ops] + list(reg_a.cc_ops) + list(reg_a.office_ops) + list(reg_a.reception_ops) + [op for ops in reg_a.power_assignments.values() for op in ops]
                work_b_ops = [op for ops in prod_b.values() for op in ops] + list(reg_b.cc_ops) + list(reg_b.office_ops) + list(reg_b.reception_ops) + [op for ops in reg_b.power_assignments.values() for op in ops]

                shift_a_full = _merge_stage2_assignment(reg_a, prod_a, owned_ops, effective_config, preferred_dorm_fillers=work_b_ops)
                shift_b_full = _merge_stage2_assignment(reg_b, prod_b, owned_ops, effective_config, preferred_dorm_fillers=work_a_ops)
                ev = evaluate_full_two_shift_schedule(
                    shift_a_full,
                    shift_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if ev.steady_state_feasible and (
                    best_eval is None or ev.objective_per_hour > best_eval.objective_per_hour + 1e-6
                ):
                    best_eval = ev
                continue

            raw_caps = sorted({
                round(max(t.max_drain, reg_a.combined_max_drain), 2)
                for opts in teams_a_base.values()
                for t in opts
                if max(t.max_drain, reg_a.combined_max_drain) > 0
            })
            min_prod_cap = max(
                (min((round(t.max_drain, 2) for t in opts if t.max_drain > 0), default=0.90) for opts in teams_a_base.values()),
                default=0.90,
            )
            min_viable_cap = max(min_prod_cap, round(reg_a.combined_max_drain, 2))
            drain_caps = [d for d in raw_caps if d >= min_viable_cap - 1e-6]
            if not drain_caps:
                drain_caps = [max(min_viable_cap, 1.0)]

            for d_cap in drain_caps:
                t_a = max_morale / d_cap
                w_a = t_a / (t_a + t_b)
                w_b = t_b / (t_a + t_b)
                max_b_drain = min(max_morale / t_b, (dorm_rec * t_a) / t_b)
                if reg_b.combined_max_drain > max_b_drain + 1e-6:
                    continue

                teams_a_cap: dict[str, list[TeamCandidate]] = {}
                teams_b_cap: dict[str, list[TeamCandidate]] = {}
                feasible_cap = True
                for tpl in templates:
                    k = tpl.key
                    opts_a = [t for t in teams_a_base[k] if t.max_drain <= d_cap + 1e-6]
                    cap_a = min(t_a, 12.0)
                    if abs(t_a - 24.0) > 0.5 or abs(cap_a - 12.0) > 1e-6:
                        opts_a = _reevaluate_teams_full(
                            opts_a,
                            tpl.representative,
                            reg_a.tokens,
                            effective_config,
                            t_a,
                            regime_elite_facs=reg_a.regime_elite_facs,
                            regime_sui_facs=reg_a.regime_sui_facs,
                            cap_window_hours=cap_a,
                            force_all=(abs(cap_a - 12.0) > 1e-6),
                        )
                    opts_b = [t for t in teams_b_base[k] if t.max_drain <= max_b_drain + 1e-6]
                    if len(opts_a) < tpl.required_count or len(opts_b) < tpl.required_count:
                        feasible_cap = False
                        break
                    teams_a_cap[k] = opts_a
                    teams_b_cap[k] = opts_b

                if not feasible_cap:
                    continue

                solved = _solve_milp_model(
                    templates,
                    teams_a_cap,
                    teams_b_cap,
                    w_a=w_a,
                    w_b=w_b,
                    config=effective_config,
                    gold_mode=gold_mode,
                    solve_a=True,
                    solve_b=True,
                    time_limit_ms=2500,
                )
                if solved is None:
                    continue

                prod_a, prod_b = solved
                used_a = set(prod_excluded) | {op.char_id for ops in prod_a.values() for op in ops}
                prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
                used_all = set(used_a) | {op.char_id for ops in prod_b.values() for op in ops}
                prod_b = _fill_partial_rooms(prod_b, facilities_ordered, owned_ops, used_all)

                ev = evaluate_full_two_shift_schedule(
                    _merge_regime_and_prod(reg_a, prod_a, effective_config),
                    _merge_regime_and_prod(reg_b, prod_b, effective_config),
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if not ev.steady_state_feasible:
                    continue
                if best_eval is None or ev.objective_per_hour > best_eval.objective_per_hour + 1e-6:
                    best_eval = ev

    if best_eval is None:
        empty = {f["id"]: () for f in facilities_ordered}
        return evaluate_full_two_shift_schedule(
            empty,
            empty,
            effective_config,
            gold_mode=gold_mode,
            drone_lmd_value=drone_lmd_value,
            allow_immortal_cc_reuse=allow_immortal_cc_reuse,
        )

    return best_eval


# ---------------------------------------------------------------------------
# Stage 2: Office, Reception & Dormitory token chains + honest dorm packing
# ---------------------------------------------------------------------------

_DORM_TOKEN_TAGS: frozenset[str] = frozenset({
    "iris_pi",
    "czerny_pi",
    "senshi_monster_meal",
    "virtuosa_sr",
})


def _make_dummy_dorm_op(idx: int) -> OwnedOperator:
    return OwnedOperator(
        char_id=f"__dorm_dummy_{idx}",
        name=f"Dorm Filler {idx}",
        rarity=1,
        profession="",
        nation_id="",
        group_id="",
        team_id="",
        elite=0,
        level=1,
        max_morale=24.0,
        active_skills=(),
        sub_profession="",
    )


def _pack_dormitories(
    dorm_list: list[dict[str, Any]],
    dedicated_ops: list[OwnedOperator],
    filler_ops: list[OwnedOperator],
    max_total_override: int | None = None,
) -> dict[str, tuple[OwnedOperator, ...]]:
    """Place dedicated dorm token holders in highest-level dorms first, then pack real fillers."""
    if not dorm_list:
        return {}
    sorted_dorms = sorted(dorm_list, key=lambda d: (-int(d["level"]), d["id"]))
    buckets: dict[str, list[OwnedOperator]] = {d["id"]: [] for d in dorm_list}
    placed: set[str] = set()
    total_cap = sum(int(d["max_operators"]) for d in dorm_list)
    if max_total_override is not None:
        total_cap = min(total_cap, max(0, max_total_override))
    total_placed = 0

    for op in dedicated_ops:
        if op.char_id in placed or total_placed >= total_cap:
            continue
        for d in sorted_dorms:
            did = d["id"]
            if len(buckets[did]) < int(d["max_operators"]):
                buckets[did].append(op)
                placed.add(op.char_id)
                total_placed += 1
                break

    for op in filler_ops:
        if total_placed >= total_cap:
            break
        if op.char_id in placed:
            continue
        for d in sorted_dorms:
            did = d["id"]
            if len(buckets[did]) < int(d["max_operators"]):
                buckets[did].append(op)
                placed.add(op.char_id)
                total_placed += 1
                break

    return {d["id"]: tuple(buckets[d["id"]]) for d in dorm_list}


_DORM_TOKEN_TO_DEMAND: dict[str, str] = {
    "iris_pi": "pi",
    "czerny_pi": "pi",
    "senshi_monster_meal": "mm",
    "virtuosa_sr": "sr",
    "fiammetta_swap": "fiammetta",
}


def _discover_dorm_token_ops(
    pool: list[OwnedOperator],
    demand: set[str] | None = None,
) -> list[OwnedOperator]:
    """Discover dedicated Dormitory token producers data-driven from parsed skills."""
    found: list[OwnedOperator] = []
    seen: set[str] = set()
    # Priority order: PI scalers, Monster Meal, Soundless Resonance, and Fiammetta
    tag_order = {"iris_pi": 0, "czerny_pi": 1, "senshi_monster_meal": 2, "virtuosa_sr": 3, "fiammetta_swap": 4}
    ranked: list[tuple[int, OwnedOperator]] = []
    for op in pool:
        if op.char_id in seen:
            continue
        best_rank = 99
        for sk in op.skills_for_room("DORMITORY"):
            tag = parse_dorm_skill(sk).special_tag
            if tag in tag_order:
                if demand is not None and _DORM_TOKEN_TO_DEMAND[tag] not in demand:
                    continue
                best_rank = min(best_rank, tag_order[tag])
        if best_rank < 99:
            ranked.append((best_rank, op))
            seen.add(op.char_id)
    ranked.sort(key=lambda x: (x[0], x[1].name))
    for _r, op in ranked:
        found.append(op)
    return found


def _discover_office_op(
    pool: list[OwnedOperator],
    preferred_tag: str,
    exclude_ids: set[str],
    *,
    base_ctx: BaseContext | None = None,
    config: dict[str, Any] | None = None,
    max_drain: float | None = None,
) -> tuple[OwnedOperator, ...]:
    """Pick an Office operator matching preferred_tag, else exact-evaluated best speed within drain."""
    avail = [op for op in pool if op.char_id not in exclude_ids and op.skills_for_room("HIRE")]
    if not avail:
        return ()
    if preferred_tag:
        matching = [
            op
            for op in avail
            if any(parse_office_skill(sk).special_tag == preferred_tag for sk in op.skills_for_room("HIRE"))
        ]
        if matching:
            return (matching[0],)

    office_def = config["facilities"].get("office") if config is not None else None
    if office_def is not None and base_ctx is not None:
        scored: list[tuple[Any, OwnedOperator]] = []
        for op in avail:
            ev = evaluate_office(office_def, (op,), base_ctx, config)
            d = ev.max_drain_per_hour
            spd = ev.efficiency_pct
            if max_drain is not None:
                over = d > max_drain + 1e-6
                key: Any = (over, _has_tf_skill(op), -spd, d, -op.rarity, op.name)
            else:
                key = (d > 1.0 + 1e-6, _has_tf_skill(op), -spd, d, -op.rarity, op.name)
            scored.append((key, op))
        scored.sort(key=lambda x: x[0])
        return (scored[0][1],)

    # Fallback without config/context: avoid extra drain, prefer non-TP/Factory, highest speed
    def _off_key(op: OwnedOperator) -> tuple[bool, bool, float, float, int, str]:
        d_mod = sum(parse_office_skill(sk).self_drain_mod for sk in op.skills_for_room("HIRE"))
        spd = sum(parse_office_skill(sk).contact_speed_pct for sk in op.skills_for_room("HIRE"))
        return (d_mod > 1e-6, _has_tf_skill(op), -spd, d_mod, -op.rarity, op.name)

    avail.sort(key=_off_key)
    return (avail[0],)


def _reception_synergy_pairs(pool: list[OwnedOperator]) -> list[tuple[OwnedOperator, OwnedOperator]]:
    """Build explicit pair-synergy Reception teams (Suzuran/Vulpisfoglia, Typhon/Valarqvin, Sami, Blacksteel)."""
    by_name = {op.name: op for op in pool}
    pairs: list[tuple[OwnedOperator, OwnedOperator]] = []
    seen: set[frozenset[str]] = set()

    def _add_pair(a: OwnedOperator, b: OwnedOperator) -> None:
        if a.char_id == b.char_id:
            return
        k = frozenset((a.char_id, b.char_id))
        if k not in seen:
            seen.add(k)
            pairs.append((a, b))

    for n1, n2 in (("Vulpisfoglia", "Suzuran"), ("Valarqvin", "Typhon")):
        if n1 in by_name and n2 in by_name:
            _add_pair(by_name[n1], by_name[n2])

    sami_ops = [op for op in pool if op.nation_id == "sami"]
    if "Typhon" in by_name:
        for s in sami_ops:
            _add_pair(by_name["Typhon"], s)
    bs_ops = [op for op in pool if op.group_id == "blacksteel" and not is_alter_operator(op.char_id)]
    if "Surfer" in by_name:
        for b in bs_ops:
            _add_pair(by_name["Surfer"], b)
    return pairs


def _discover_reception_ops(
    pool: list[OwnedOperator],
    max_ops: int,
    exclude_ids: set[str],
    prefer_names: tuple[str, ...] = (),
    *,
    base_ctx: BaseContext | None = None,
    config: dict[str, Any] | None = None,
    max_drain: float | None = None,
    duration_hours: float = 24.0,
) -> tuple[OwnedOperator, ...]:
    """Pick up to max_ops Reception operators maximizing exact clue speed without hurting drain/production."""
    if max_ops <= 0:
        return ()
    avail = [op for op in pool if op.char_id not in exclude_ids and op.skills_for_room("MEETING")]
    if len(avail) < 6:
        seen_ids = {op.char_id for op in avail}
        extras = sorted(
            (op for op in pool if op.char_id not in exclude_ids and op.char_id not in seen_ids),
            key=lambda o: (-reception_operator_innate_pct(o.rarity, o.elite), _has_tf_skill(o), -o.rarity, o.name),
        )
        avail.extend(extras[: 6 - len(avail)])
    if not avail:
        return ()

    rec_def = config["facilities"].get("reception") if config is not None else None
    if rec_def is not None and base_ctx is not None and not prefer_names:
        non_tf = [op for op in avail if not _has_tf_skill(op)]
        search_pool = non_tf if len(non_tf) >= max_ops else avail

        def _solo_score(op: OwnedOperator) -> tuple[bool, float, float, int, str]:
            ev = evaluate_reception(rec_def, (op,), base_ctx, config, duration_hours=duration_hours)
            bad = ev.max_drain_per_hour > (max_drain + 1e-6 if max_drain is not None else 1.0 + 1e-6)
            return (bad, -ev.efficiency_pct, ev.max_drain_per_hour, -op.rarity, op.name)

        ranked_solo = sorted(search_pool, key=_solo_score)
        cands: list[tuple[OwnedOperator, ...]] = [(op,) for op in ranked_solo[:14]]
        if max_ops >= 2:
            top_slice = ranked_solo[:14]
            for a, b in combinations(top_slice, 2):
                cands.append((a, b))
            for a, b in _reception_synergy_pairs(search_pool):
                cands.append((a, b))
        seen_c: set[frozenset[str]] = set()
        best_key: tuple[Any, ...] | None = None
        best_team: tuple[OwnedOperator, ...] = ()
        for team in cands:
            if len(team) > max_ops:
                continue
            sig = frozenset(op.char_id for op in team)
            if sig in seen_c:
                continue
            seen_c.add(sig)
            ev = evaluate_reception(rec_def, team, base_ctx, config, duration_hours=duration_hours)
            over = ev.max_drain_per_hour > (max_drain + 1e-6 if max_drain is not None else 1.0 + 1e-6)
            key = (over, -ev.efficiency_pct, -len(team), ev.max_drain_per_hour, tuple(sorted(op.name for op in team)))
            if best_key is None or key < best_key:
                best_key = key
                best_team = team
        return best_team

    chosen: list[OwnedOperator] = []
    used: set[str] = set()
    by_name = {op.name: op for op in avail}
    for nm in prefer_names:
        if len(chosen) >= max_ops:
            break
        op = by_name.get(nm)
        if op is not None and op.char_id not in used and not _has_tf_skill(op):
            chosen.append(op)
            used.add(op.char_id)

    def _rec_key(op: OwnedOperator) -> tuple[bool, bool, float, int, str]:
        infos = [parse_reception_skill(sk) for sk in op.skills_for_room("MEETING")]
        has_bad_drain = any(i.self_drain_mod > 0 for i in infos)
        spd = reception_operator_innate_pct(op.rarity, op.elite) + sum(
            27.5 if i.special_tag == "ines_ramp" else i.clue_speed_pct for i in infos
        )
        return (has_bad_drain, _has_tf_skill(op), -spd, -op.rarity, op.name)

    for op in sorted(avail, key=_rec_key):
        if len(chosen) >= max_ops:
            break
        if op.char_id not in used:
            chosen.append(op)
            used.add(op.char_id)
    return tuple(chosen)


def _evaluate_stage2_regime(
    name: str,
    cc_ops: tuple[OwnedOperator, ...],
    power_assignments: dict[str, tuple[OwnedOperator, ...]],
    office_ops: tuple[OwnedOperator, ...],
    reception_ops: tuple[OwnedOperator, ...],
    dorm_dedicated: list[OwnedOperator],
    assumed_dorm_count: int,
    config: dict[str, Any],
    duration_hours: float = 24.0,
    op_start_morale: dict[str, float] | None = None,
) -> CCPowerRegime:
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    dorm_list = facs.get("dormitories", [])

    # Build temporary dorm packing with exact assumed_dorm_count (dummy ops carry no faction tags)
    dummy_count = max(0, assumed_dorm_count - len(dorm_dedicated))
    dummies = [_make_dummy_dorm_op(i) for i in range(dummy_count)]
    temp_dorms = _pack_dormitories(dorm_list, dorm_dedicated, dummies, max_total_override=assumed_dorm_count)
    actual_dorm_count = sum(len(v) for v in temp_dorms.values())

    real_dorm_token_ops: dict[str, tuple[OwnedOperator, ...]] = {
        did: tuple(op for op in ops if not op.char_id.startswith("__dorm_dummy_"))
        for did, ops in temp_dorms.items()
    }

    assignments: dict[str, tuple[OwnedOperator, ...]] = {}
    if cc_def:
        assignments[cc_def["id"]] = cc_ops
    assignments.update(power_assignments)
    if office_def:
        assignments[office_def["id"]] = office_ops
    if reception_def:
        assignments[reception_def["id"]] = reception_ops
    assignments.update(temp_dorms)

    base_ctx = build_full_base_context(
        assignments,
        config,
        duration_hours=duration_hours,
        op_start_morale=op_start_morale,
    )
    cc_max_drain = evaluate_control_center(cc_def, cc_ops, base_ctx, config).max_drain_per_hour if (cc_def and cc_ops) else 0.0
    power_max_drain = 0.0
    for p_def in facs.get("power_plants", []):
        p_ops = power_assignments.get(p_def["id"], ())
        if p_ops:
            power_max_drain = max(
                power_max_drain,
                evaluate_power_plant(p_def, p_ops, base_ctx, config, duration_hours=duration_hours).max_drain_per_hour,
            )
    support_max_drain = 0.0
    if office_def and office_ops:
        support_max_drain = max(
            support_max_drain,
            evaluate_office(office_def, office_ops, base_ctx, config).max_drain_per_hour,
        )
    if reception_def and reception_ops:
        support_max_drain = max(
            support_max_drain,
            evaluate_reception(reception_def, reception_ops, base_ctx, config, duration_hours=duration_hours).max_drain_per_hour,
        )

    num_pp = len(facs.get("power_plants", []))
    drone_rate = num_pp * 10.0 * (1.0 + base_ctx.tokens.drone_speed_bonus_pct / 100.0)

    # reserved_ids includes ALL working-room ops (CC, Power, Office, Reception) plus dedicated dorm holders
    # so no production room can ever steal them during MILP solving.
    reserved: set[str] = set()
    for ops in (cc_ops, office_ops, reception_ops):
        for op in ops:
            reserved.add(op.char_id)
    for ops in power_assignments.values():
        for op in ops:
            reserved.add(op.char_id)
    for ops in real_dorm_token_ops.values():
        for op in ops:
            reserved.add(op.char_id)

    return CCPowerRegime(
        name=name,
        cc_ops=cc_ops,
        power_assignments=power_assignments,
        tokens=base_ctx.tokens,
        cc_max_drain=cc_max_drain,
        power_max_drain=power_max_drain,
        drone_rate_per_hour=drone_rate,
        reserved_ids=frozenset(reserved),
        regime_elite_facs=base_ctx.num_elite_facilities,
        regime_sui_facs=base_ctx.num_sui_facilities,
        office_ops=office_ops,
        reception_ops=reception_ops,
        dorm_token_ops=real_dorm_token_ops,
        assumed_dorm_count=actual_dorm_count,
        support_max_drain=support_max_drain,
    )


def generate_stage2_regimes(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    forbidden_ids: frozenset[str] = frozenset(),
    reusable_dorm_ops: list[OwnedOperator] | None = None,
    max_regimes: int | None = None,
) -> list[CCPowerRegime]:
    """Generate high-synergy full-base regimes covering CC, Power, Office, Reception, and Dorm tokens."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    power_list = facs.get("power_plants", [])
    dorm_list = facs.get("dormitories", [])
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    cc_slots = int(cc_def["max_operators"]) if cc_def else 0
    rec_slots = int(reception_def["max_operators"]) if reception_def else 0
    total_dorm_slots = sum(int(d["max_operators"]) for d in dorm_list)

    # Working slots = TP + Fac + CC + Power + Office + Reception
    total_working_slots = (
        sum(int(f["max_operators"]) for f in facs["trading_posts"])
        + sum(int(f["max_operators"]) for f in facs["factories"])
        + cc_slots
        + len(power_list)
        + (int(office_def["max_operators"]) if office_def else 0)
        + rec_slots
    )
    # Honest dorm occupancy bound (never fabricate phantom dorm operators on small rosters)
    assumed_dorm_count = min(total_dorm_slots, max(0, len(owned_ops) - total_working_slots))

    pool = [op for op in owned_ops if op.char_id not in forbidden_ids]
    by_name = {op.name: op for op in pool}

    # Discover dedicated dorm token holders from reusable_dorm_ops (if any) + pool
    dorm_search_pool = list(pool)
    if reusable_dorm_ops:
        seen_dp = {op.char_id for op in dorm_search_pool}
        for op in reusable_dorm_ops:
            if op.char_id not in seen_dp:
                dorm_search_pool.append(op)
    demand = _owned_token_demand(pool)
    dorm_token_holders = _discover_dorm_token_ops(dorm_search_pool, demand=demand)
    dorm_token_ids = {op.char_id for op in dorm_token_holders}
    # Cap dedicated dorm holders to assumed_dorm_count so tiny rosters stay honest
    active_dorm_holders = dorm_token_holders[:assumed_dorm_count] if total_dorm_slots > 0 else []
    active_dorm_ids = {op.char_id for op in active_dorm_holders}

    # Work pool excludes active_dorm_holders so they stay cleanly in Dormitories
    work_pool = [op for op in pool if op.char_id not in active_dorm_ids]
    work_groups = _discover_cc_groups(work_pool)

    # Power presets from work_pool using exact evaluator scoring (captures Philae/Spuria/etc.)
    total_dorm_levels = sum(int(d["level"]) for d in dorm_list)
    pwr_eval_ctx = _clean_full_base_context(
        config,
        BaseTokens(
            full_base_active=True,
            num_power_plants=len(power_list),
            total_dorm_levels=total_dorm_levels,
        ),
    )
    power_presets: dict[str, dict[str, tuple[OwnedOperator, ...]]] = {}
    for mode in ("max_drone", "eunectes_lancet_drone", "eunectes_lancet_robots", "greyy_alt_pp", "all_robots"):
        pa = _pick_power_preset(work_pool, power_list, mode, config=config, base_ctx=pwr_eval_ctx)
        if pa is not None:
            power_presets[mode] = pa
    if not power_presets and power_list:
        power_presets["empty"] = {p["id"]: () for p in power_list}
    elif not power_list:
        power_presets["none"] = {}
    default_pwr = "max_drone" if "max_drone" in power_presets else next(iter(power_presets))

    # Inherit all distinct CC+Power cores on work_pool without heuristic pre-truncation
    s1_regs = generate_cc_power_regimes(work_pool, config, max_regimes=None)

    sui = work_groups["sui"]
    eunectes = work_groups["eunectes"][:1]
    ave_mujica = work_groups["ave_mujica"]
    has_bassline = any(
        any(parse_office_skill(sk).special_tag == "bassline_sr" for sk in op.skills_for_room("HIRE"))
        for op in work_pool
    )

    eun_pwr = next((k for k in ("eunectes_lancet_drone", "eunectes_lancet_robots") if k in power_presets), default_pwr)

    # (name, cc_core, pwr_key, office_tag, rec_prefs, use_dorm_tokens)
    specs: list[tuple[str, list[OwnedOperator], str, str, tuple[str, ...], bool]] = []
    # Also retain explicit Stage 1 archetype pairing (name, cc_ops, pa, off_tag, rec_prefs, use_dt)
    inherited_specs: list[tuple[str, tuple[OwnedOperator, ...], dict[str, tuple[OwnedOperator, ...]], str, tuple[str, ...], bool]] = []

    top_eun_sr: CCPowerRegime | None = None
    top_karlan_sr: CCPowerRegime | None = None
    has_sui_in_s1 = False

    for sr in s1_regs:
        if sr.name.startswith("sui_wp"):
            has_sui_in_s1 = True
            off_tag = "mulberry_wp" if "wp" in demand else ""
        elif sr.name.startswith("minimal_clean"):
            off_tag = ""
        else:
            off_tag = "whisperain_pi" if "pi" in demand else ""
        rec_prefs: tuple[str, ...] = ()

        inherited_specs.append((sr.name, sr.cc_ops, sr.power_assignments, off_tag, rec_prefs, bool(active_dorm_holders)))
        if top_eun_sr is None and sr.name.startswith("automation_eunectes"):
            top_eun_sr = sr
        if top_karlan_sr is None and sr.name.startswith("karlan_"):
            top_karlan_sr = sr

    # Ensure WP (Mulberry + Sui) is always represented even if Stage 1 ranked sui_wp outside top 8
    if sui and not has_sui_in_s1 and "wp" in demand:
        base_global_cc = next(
            (list(sr.cc_ops) for sr in s1_regs if sr.name.startswith(("global_babel", "global_no_babel"))),
            [],
        )
        specs.append(("wp_sui_mulberry", sui + base_global_cc, default_pwr, "mulberry_wp", (), bool(active_dorm_holders)))
    if sui and eunectes and "wp" in demand:
        base_global_cc = next(
            (list(sr.cc_ops) for sr in s1_regs if sr.name.startswith(("global_babel", "global_no_babel"))),
            [],
        )
        specs.append(("wp_eunectes_mulberry", sui + eunectes + base_global_cc[:2], eun_pwr, "mulberry_wp", (), bool(active_dorm_holders)))

    # SR Universe (Bassline + Virtuosa) paired with top automation_eunectes / karlan
    if has_bassline and "sr" in demand:
        if top_eun_sr is not None:
            inherited_specs.append(("sr_bassline_eunectes", top_eun_sr.cc_ops, top_eun_sr.power_assignments, "bassline_sr", (), bool(active_dorm_holders)))
        if top_karlan_sr is not None:
            inherited_specs.append(("sr_bassline_karlan", top_karlan_sr.cc_ops, top_karlan_sr.power_assignments, "bassline_sr", (), bool(active_dorm_holders)))

    # Ave Mujica Passion
    if len(ave_mujica) >= 3:
        pi_tag = "whisperain_pi" if "pi" in demand else ""
        specs.append(("ave_mujica_passion", ave_mujica, default_pwr, pi_tag, (), bool(active_dorm_holders)))

    # Clean fallback
    if not any(sr.name.startswith("minimal_clean") for sr in s1_regs):
        specs.append(("minimal_clean_support", [], default_pwr, "", (), len(active_dorm_holders) > 0))

    built: list[CCPowerRegime] = []
    seen_assign: set[tuple[Any, ...]] = set()

    def _register_stage2_spec(
        rname: str,
        cc_ops: tuple[OwnedOperator, ...],
        pa: dict[str, tuple[OwnedOperator, ...]],
        off_tag: str,
        rec_prefs: tuple[str, ...],
        use_dt: bool,
    ) -> None:
        pwr_ids = {op.char_id for ops in pa.values() for op in ops}
        used_so_far = set(pwr_ids) | {op.char_id for op in cc_ops}
        dt_list = active_dorm_holders if use_dt else []
        prelim_assign: dict[str, tuple[OwnedOperator, ...]] = dict(pa)
        if cc_def:
            prelim_assign[cc_def["id"]] = cc_ops
        if dt_list and dorm_list:
            prelim_assign.update(_pack_dormitories(dorm_list, dt_list, []))
        prelim_ctx = build_full_base_context(prelim_assign, config)
        office_ops = _discover_office_op(work_pool, off_tag, used_so_far, base_ctx=prelim_ctx, config=config) if office_def else ()
        used_so_far.update(op.char_id for op in office_ops)
        if office_def and office_ops:
            prelim_assign[office_def["id"]] = office_ops
            prelim_ctx = build_full_base_context(prelim_assign, config)
        rec_ops = _discover_reception_ops(work_pool, rec_slots, used_so_far, prefer_names=rec_prefs, base_ctx=prelim_ctx, config=config) if reception_def else ()
        dt_list = active_dorm_holders if use_dt else []
        sig = (
            frozenset(op.char_id for op in cc_ops),
            frozenset(pwr_ids),
            frozenset(op.char_id for op in office_ops),
            frozenset(op.char_id for op in rec_ops),
            frozenset(op.char_id for op in dt_list),
        )
        if sig in seen_assign:
            return
        seen_assign.add(sig)
        built.append(
            _evaluate_stage2_regime(
                rname, cc_ops, pa, office_ops, rec_ops, dt_list, assumed_dorm_count, config
            )
        )

    for rname, cc_ops, pa, off_tag, rec_prefs, use_dt in inherited_specs:
        _register_stage2_spec(rname, cc_ops, pa, off_tag, rec_prefs, use_dt)

    for rname, core, pkey, off_tag, rec_prefs, use_dt in specs:
        pa = power_presets[pkey]
        pwr_ids = {op.char_id for ops in pa.values() for op in ops}
        cc_ops = _pad_cc_ops([op for op in core if op.char_id not in pwr_ids], work_pool, cc_slots, pwr_ids) if cc_slots > 0 else ()
        _register_stage2_spec(rname, cc_ops, pa, off_tag, rec_prefs, use_dt)

    # Deduplicate by exact token + support-drain signature, keeping lowest combined drain then highest drone rate
    best_by_tok: dict[tuple[Any, ...], CCPowerRegime] = {}
    for reg in built:
        tsig = _stage2_token_signature(reg)
        prev_reg = best_by_tok.get(tsig)
        if prev_reg is None:
            best_by_tok[tsig] = reg
        else:
            better = (
                reg.combined_max_drain < prev_reg.combined_max_drain - 1e-6
                or (
                    abs(reg.combined_max_drain - prev_reg.combined_max_drain) <= 1e-6
                    and reg.drone_rate_per_hour > prev_reg.drone_rate_per_hour + 1e-6
                )
            )
            if better:
                best_by_tok[tsig] = reg
    built = list(best_by_tok.values())

    # Rank by estimated combined production power + drain efficiency
    def _s2_rank(r: CCPowerRegime) -> tuple[float, float, float]:
        t = r.tokens
        sc = (
            t.cc_global_tp_eff
            + t.cc_global_fac_eff * 2.5
            + t.perception_info * 0.9
            + t.soundless_resonance * 0.5
            + t.worldly_plight * 0.8
            + t.monster_meal * 1.2
            + (12.0 if t.cc_kjerag_tp_limit > 0 else 0.0)
            + (10.0 if t.effective_power_plants > len(power_list) else 0.0)
            + (-t.cc_other_room_drain_mod * 45.0)
            + (10.0 if r.cc_max_drain == 0.0 and len(r.cc_ops) > 0 else 0.0)
        )
        return (-sc, r.combined_max_drain, -r.drone_rate_per_hour)

    built.sort(key=_s2_rank)
    if max_regimes is None:
        return built
    chosen: list[CCPowerRegime] = []
    chosen_names: set[str] = set()
    for must_prefixes in (
        ("r6_immortal",),
        ("automation_eunectes",),
        ("karlan_",),
        ("wp_sui_mulberry", "sui_wp"),
        ("sr_bassline",),
        ("minimal_clean",),
    ):
        for r in built:
            if any(r.name.startswith(p) for p in must_prefixes) and r.name not in chosen_names:
                chosen.append(r)
                chosen_names.add(r.name)
                break
    for r in built:
        if len(chosen) >= max_regimes:
            break
        if r.name not in chosen_names:
            chosen.append(r)
            chosen_names.add(r.name)
    return chosen[:max_regimes]


@dataclass(frozen=True)
class Stage2TeamExtras:
    """Exact cross-room Stage 2 token deltas for one TeamCandidate under a fixed regime."""

    has_rosmontis: bool = False
    has_ebenholz: bool = False
    has_mr_nothing: bool = False
    ros_from_eben_gold_prod: float = 0.0
    ros_from_eben_gold_lmd_eq: float = 0.0
    ros_from_eben_exp: float = 0.0
    eben_from_ros_lmd: float = 0.0
    eben_from_ros_gold_cons: float = 0.0
    wp_from_nothing_gold_prod: float = 0.0
    wp_from_nothing_gold_lmd_eq: float = 0.0
    wp_from_nothing_exp: float = 0.0

    @property
    def has_any_delta(self) -> bool:
        return (
            self.ros_from_eben_gold_prod > 0
            or self.ros_from_eben_gold_lmd_eq > 0
            or self.ros_from_eben_exp > 0
            or self.eben_from_ros_lmd > 0
            or self.eben_from_ros_gold_cons > 0
            or self.wp_from_nothing_gold_prod > 0
            or self.wp_from_nothing_gold_lmd_eq > 0
            or self.wp_from_nothing_exp > 0
        )


def _compute_stage2_team_extras(
    teams: list[TeamCandidate],
    facility: dict[str, Any],
    tokens: BaseTokens,
    config: dict[str, Any],
    duration_hours: float,
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
    cap_window_hours: float | None = None,
) -> dict[frozenset[str], Stage2TeamExtras]:
    """Compute exact Rosmontis<->Ebenholz and Mr. Nothing->WP cross-room deltas for kept teams."""
    if tokens.dorm_operators_count <= 0:
        return {}
    room_type = facility["room_type"]
    clean_ctx = _clean_full_base_context(
        config, tokens, regime_elite_facs=regime_elite_facs, regime_sui_facs=regime_sui_facs
    )
    dorm_n = tokens.dorm_operators_count
    extras: dict[frozenset[str], Stage2TeamExtras] = {}

    for tc in teams:
        combo = tc.operators
        if not combo:
            continue
        if room_type == "MANUFACTURE":
            f_bids = {sk.buff_id for op in combo for sk in op.factory_skills}
            has_ros = "manu_prod_spd_bd_n1[000]" in f_bids
            uses_pi = bool(f_bids & {"manu_prod_spd_bd[000]", "manu_prod_spd_bd[010]"})
            uses_wp = bool(f_bids & {"manu_prod_spd_bd[200]", "manu_prod_spd_bd[201]", "manu_prod_spd_bd[300]"})
            if not (has_ros or uses_pi or uses_wp):
                continue

            combo_names = frozenset(op.name for op in combo)
            combo_bs = sum(1 for op in combo if op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
            combo_rhine = sum(1 for op in combo if op.group_id == "rhine" and not is_alter_operator(op.char_id))
            combo_durin = sum(1 for op in combo if op.name in DURIN_OPERATOR_NAMES)
            combo_sui = sum(1 for op in combo if op.group_id == "sui")
            base_pi = tokens.perception_info + (dorm_n if has_ros else 0)
            base_tok = replace(
                tokens,
                blacksteel_in_base=tokens.blacksteel_in_base + combo_bs,
                rhine_in_base=tokens.rhine_in_base + combo_rhine,
                durin_in_base=tokens.durin_in_base + combo_durin,
                sui_non_dorm=tokens.sui_non_dorm + combo_sui,
                perception_info=base_pi,
            )
            combo_elite_facs = clean_ctx.num_elite_facilities + (1 if any(op.group_id == "elite" for op in combo) else 0)
            combo_sui_facs = clean_ctx.num_sui_facilities + (1 if any(op.group_id == "sui" for op in combo) else 0)

            def _eval_fac_with(tok_override: BaseTokens) -> RoomEvaluation:
                ctx_o = BaseContext(
                    num_trading_posts=clean_ctx.num_trading_posts,
                    num_gold_factories=clean_ctx.num_gold_factories,
                    num_recipe_types=clean_ctx.num_recipe_types,
                    stationed_names=combo_names,
                    trading_post_names=frozenset(),
                    num_elite_facilities=combo_elite_facs,
                    num_sui_facilities=combo_sui_facs,
                    num_houei_in_trading=0,
                    total_gold_production_lines=clean_ctx.total_gold_production_lines,
                    avg_orders_queued=clean_ctx.avg_orders_queued,
                    tokens=tok_override,
                )
                return evaluate_factory(
                    facility, combo, ctx_o, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
                )

            ros_gp = ros_gl = ros_exp = 0.0
            wp_gp = wp_gl = wp_exp = 0.0
            if uses_pi:
                ev_pi = _eval_fac_with(replace(base_tok, perception_info=base_pi + dorm_n))
                ros_gp = max(0.0, ev_pi.gold_produced_per_hour - tc.gold_prod_per_hour)
                ros_gl = max(0.0, ev_pi.gold_lmd_equiv_per_hour - tc.gold_lmd_equiv_per_hour)
                ros_exp = max(0.0, ev_pi.exp_per_hour - tc.exp_per_hour)
            if uses_wp:
                ev_wp = _eval_fac_with(replace(base_tok, worldly_plight=base_tok.worldly_plight + dorm_n))
                wp_gp = max(0.0, ev_wp.gold_produced_per_hour - tc.gold_prod_per_hour)
                wp_gl = max(0.0, ev_wp.gold_lmd_equiv_per_hour - tc.gold_lmd_equiv_per_hour)
                wp_exp = max(0.0, ev_wp.exp_per_hour - tc.exp_per_hour)

            ex = Stage2TeamExtras(
                has_rosmontis=has_ros,
                ros_from_eben_gold_prod=ros_gp,
                ros_from_eben_gold_lmd_eq=ros_gl,
                ros_from_eben_exp=ros_exp,
                wp_from_nothing_gold_prod=wp_gp,
                wp_from_nothing_gold_lmd_eq=wp_gl,
                wp_from_nothing_exp=wp_exp,
            )
            if ex.has_rosmontis or ex.has_any_delta:
                extras[tc.op_ids] = ex
        else:
            t_bids = {sk.buff_id for op in combo for sk in op.trading_skills}
            has_eben = "trade_ord_spd_bd_n1[000]" in t_bids
            has_nothing = "trade_ord_spd_bd_n2[000]" in t_bids
            uses_pi = bool(t_bids & {"trade_ord_spd_bd[000]", "trade_ord_spd_bd[010]"})
            if not (has_eben or has_nothing or uses_pi):
                continue

            eben_lmd = eben_gc = 0.0
            if uses_pi:
                combo_names = frozenset(op.name for op in combo)
                combo_bs = sum(1 for op in combo if op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
                combo_rhine = sum(1 for op in combo if op.group_id == "rhine" and not is_alter_operator(op.char_id))
                combo_durin = sum(1 for op in combo if op.name in DURIN_OPERATOR_NAMES)
                combo_sui = sum(1 for op in combo if op.group_id == "sui")
                combo_houei = sum(
                    1
                    for op in combo
                    if any(sk.buff_id == "trade_ord_spd&limit_tag[000]" for sk in op.trading_skills)
                )
                base_pi = tokens.perception_info + (dorm_n if has_eben else 0)
                base_wp = tokens.worldly_plight + (dorm_n if has_nothing else 0)
                tok_plus = replace(
                    tokens,
                    blacksteel_in_base=tokens.blacksteel_in_base + combo_bs,
                    rhine_in_base=tokens.rhine_in_base + combo_rhine,
                    durin_in_base=tokens.durin_in_base + combo_durin,
                    sui_non_dorm=tokens.sui_non_dorm + combo_sui,
                    perception_info=base_pi + dorm_n,
                    worldly_plight=base_wp,
                    ebenholz_converts_pi=True if has_eben else tokens.ebenholz_converts_pi,
                )
                actual_gold_factories = clean_ctx.num_gold_factories
                durin_gold_lines = 0
                for op in combo:
                    if any(sk.buff_id == "trade_ord_line_durin[010]" for sk in op.trading_skills):
                        durin_gold_lines += min(4, tok_plus.durin_in_base)
                extra_local_gold = 0
                for op in combo:
                    for sk in op.trading_skills:
                        if sk.buff_id == "trade_ord_line_gold[000]":
                            extra_local_gold += (actual_gold_factories // 4) * 2
                        elif sk.buff_id == "trade_ord_line_gold[010]":
                            extra_local_gold += (actual_gold_factories // 2) * 2
                local_gold_lines = clean_ctx.total_gold_production_lines + durin_gold_lines + extra_local_gold
                ctx_plus = BaseContext(
                    num_trading_posts=clean_ctx.num_trading_posts,
                    num_gold_factories=clean_ctx.num_gold_factories,
                    num_recipe_types=clean_ctx.num_recipe_types,
                    stationed_names=combo_names,
                    trading_post_names=combo_names,
                    num_elite_facilities=clean_ctx.num_elite_facilities + (1 if any(op.group_id == "elite" for op in combo) else 0),
                    num_sui_facilities=clean_ctx.num_sui_facilities + (1 if any(op.group_id == "sui" for op in combo) else 0),
                    num_houei_in_trading=combo_houei,
                    total_gold_production_lines=local_gold_lines,
                    avg_orders_queued=clean_ctx.avg_orders_queued,
                    tokens=tok_plus,
                )
                ev_plus = evaluate_trading_post(
                    facility, combo, ctx_plus, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
                )
                eben_lmd = max(0.0, ev_plus.lmd_per_hour - tc.lmd_per_hour)
                eben_gc = max(0.0, ev_plus.gold_consumed_per_hour - tc.gold_cons_per_hour)

            ex = Stage2TeamExtras(
                has_ebenholz=has_eben,
                has_mr_nothing=has_nothing,
                eben_from_ros_lmd=eben_lmd,
                eben_from_ros_gold_cons=eben_gc,
            )
            if ex.has_ebenholz or ex.has_mr_nothing or ex.has_any_delta:
                extras[tc.op_ids] = ex

    return extras


def _add_stage2_cross_room_terms(
    solver: Any,
    shift_tag: str,
    room_vars: dict[str, list[tuple[TeamCandidate, Any]]],
    extras_by_tpl: dict[str, dict[frozenset[str], Stage2TeamExtras]],
    shift_weight: float,
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]:
    """Add exact boolean AND terms for Rosmontis<->Ebenholz and Mr. Nothing->WP."""
    lmd_terms: list[Any] = []
    gold_prod_terms: list[Any] = []
    gold_lmd_eq_terms: list[Any] = []
    gold_cons_terms: list[Any] = []
    exp_terms: list[Any] = []

    if not extras_by_tpl:
        return lmd_terms, gold_prod_terms, gold_lmd_eq_terms, gold_cons_terms, exp_terms

    ros_vars: list[Any] = []
    eben_vars: list[Any] = []
    nothing_vars: list[Any] = []
    for k, pairs in room_vars.items():
        ex_map = extras_by_tpl.get(k)
        if not ex_map:
            continue
        for t, x in pairs:
            ex = ex_map.get(t.op_ids)
            if ex is None:
                continue
            if ex.has_rosmontis:
                ros_vars.append(x)
            if ex.has_ebenholz:
                eben_vars.append(x)
            if ex.has_mr_nothing:
                nothing_vars.append(x)

    def _make_pres(name: str, matching: list[Any]) -> Any | None:
        if not matching:
            return None
        # op_usage already enforces sum(matching) <= 1 for unique operators, so continuous equality stays exact {0, 1}
        v = solver.NumVar(0.0, 1.0, f"{shift_tag}_s2_pres_{name}")
        solver.Add(v == solver.Sum(matching))
        return v

    pres_ros = _make_pres("ros", ros_vars)
    pres_eben = _make_pres("eben", eben_vars)
    pres_nothing = _make_pres("nothing", nothing_vars)

    if pres_ros is None and pres_eben is None and pres_nothing is None:
        return lmd_terms, gold_prod_terms, gold_lmd_eq_terms, gold_cons_terms, exp_terms

    idx_counter = 0
    for k, pairs in room_vars.items():
        ex_map = extras_by_tpl.get(k)
        if not ex_map:
            continue
        for t, x in pairs:
            ex = ex_map.get(t.op_ids)
            if ex is None or not ex.has_any_delta:
                continue
            idx_counter += 1
            if pres_eben is not None and (ex.ros_from_eben_gold_prod > 0 or ex.ros_from_eben_gold_lmd_eq > 0 or ex.ros_from_eben_exp > 0):
                bv = solver.NumVar(0.0, 1.0, f"{shift_tag}_s2_re_{k}_{idx_counter}")
                solver.Add(bv <= x)
                solver.Add(bv <= pres_eben)
                if ex.ros_from_eben_gold_prod > 0:
                    gold_prod_terms.append((shift_weight * ex.ros_from_eben_gold_prod) * bv)
                if ex.ros_from_eben_gold_lmd_eq > 0:
                    gold_lmd_eq_terms.append((shift_weight * ex.ros_from_eben_gold_lmd_eq) * bv)
                if ex.ros_from_eben_exp > 0:
                    exp_terms.append((shift_weight * ex.ros_from_eben_exp) * bv)
            if pres_ros is not None and (ex.eben_from_ros_lmd > 0 or ex.eben_from_ros_gold_cons > 0):
                bv = solver.NumVar(0.0, 1.0, f"{shift_tag}_s2_er_{k}_{idx_counter}")
                solver.Add(bv <= x)
                solver.Add(bv <= pres_ros)
                solver.Add(bv >= x + pres_ros - 1.0)
                if ex.eben_from_ros_lmd > 0:
                    lmd_terms.append((shift_weight * ex.eben_from_ros_lmd) * bv)
                if ex.eben_from_ros_gold_cons > 0:
                    gold_cons_terms.append((shift_weight * ex.eben_from_ros_gold_cons) * bv)
            if pres_nothing is not None and (ex.wp_from_nothing_gold_prod > 0 or ex.wp_from_nothing_gold_lmd_eq > 0 or ex.wp_from_nothing_exp > 0):
                bv = solver.NumVar(0.0, 1.0, f"{shift_tag}_s2_wn_{k}_{idx_counter}")
                solver.Add(bv <= x)
                solver.Add(bv <= pres_nothing)
                if ex.wp_from_nothing_gold_prod > 0:
                    gold_prod_terms.append((shift_weight * ex.wp_from_nothing_gold_prod) * bv)
                if ex.wp_from_nothing_gold_lmd_eq > 0:
                    gold_lmd_eq_terms.append((shift_weight * ex.wp_from_nothing_gold_lmd_eq) * bv)
                if ex.wp_from_nothing_exp > 0:
                    exp_terms.append((shift_weight * ex.wp_from_nothing_exp) * bv)

    return lmd_terms, gold_prod_terms, gold_lmd_eq_terms, gold_cons_terms, exp_terms


@dataclass(frozen=True)
class SupportPowerCand:
    op: OwnedOperator
    drone_delta: float
    drain_per_hour: float
    has_elite: bool = False
    has_sui: bool = False
    blacksteel_count: int = 0
    rhine_count: int = 0
    durin_count: int = 0
    abyssal_count: int = 0
    is_operation_platform: bool = False


@dataclass(frozen=True)
class SupportOfficeCand:
    op: OwnedOperator
    contact_speed_pct: float
    drain_per_hour: float
    has_elite: bool = False
    has_sui: bool = False
    blacksteel_count: int = 0
    rhine_count: int = 0
    durin_count: int = 0
    abyssal_count: int = 0
    office_clue_speed_pct: float = 0.0


@dataclass(frozen=True)
class SupportReceptionCand:
    ops: tuple[OwnedOperator, ...]
    clue_speed_pct: float
    drains_per_hour: tuple[float, ...]
    has_elite: bool = False
    has_sui: bool = False
    blacksteel_count: int = 0
    rhine_count: int = 0
    durin_count: int = 0
    abyssal_count: int = 0


_TOKEN_OFFICE_TAG_TO_DEMAND: dict[str, str] = {
    "whisperain_pi": "pi",
    "mulberry_wp": "wp",
    "bassline_sr": "sr",
}


def _build_free_support_candidates(
    reg_t: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    shift_hours: float,
    *,
    has_free_office: bool,
    has_free_rec: bool,
    free_power_ids: list[str],
    disallow_bots_in_power: bool,
    extra_excluded_ids: frozenset[str] = frozenset(),
) -> tuple[list[SupportPowerCand], list[SupportOfficeCand], list[SupportReceptionCand]]:
    """Generate exact evaluator-scored MILP candidates for unlocked Power, Office, and Reception slots."""
    facs = config["facilities"]
    power_list = facs.get("power_plants", [])
    office_def = facs.get("office")
    rec_def = facs.get("reception")
    dorm_list = facs.get("dormitories", [])
    cc_def = facs.get("control_center")

    # Build period context matching _evaluate_stage2_regime
    dorm_dedicated = [op for ops in reg_t.dorm_token_ops.values() for op in ops]
    dummy_count = max(0, reg_t.assumed_dorm_count - len(dorm_dedicated))
    temp_dorms = _pack_dormitories(
        dorm_list,
        dorm_dedicated,
        [_make_dummy_dorm_op(i) for i in range(dummy_count)],
        max_total_override=reg_t.assumed_dorm_count,
    )
    assignments: dict[str, tuple[OwnedOperator, ...]] = {}
    if cc_def:
        assignments[cc_def["id"]] = reg_t.cc_ops
    assignments.update(reg_t.power_assignments)
    if office_def:
        assignments[office_def["id"]] = reg_t.office_ops
    if rec_def:
        assignments[rec_def["id"]] = reg_t.reception_ops
    assignments.update(temp_dorms)
    base_ctx = build_full_base_context(assignments, config, duration_hours=shift_hours)

    reserved = set(reg_t.reserved_ids) | set(extra_excluded_ids)
    avail = [op for op in owned_ops if op.char_id not in reserved]

    pwr_cands: list[SupportPowerCand] = []
    if free_power_ids and power_list:
        p_def = power_list[0]
        scored_p: list[SupportPowerCand] = []
        for op in avail:
            if not op.skills_for_room("POWER"):
                continue
            if op.name in ("Lancet-2", "Greyy the Lightningbearer"):
                continue
            if disallow_bots_in_power and op.name in OPERATION_PLATFORM_NAMES:
                continue
            eff_pct, drain = _eval_power_op_score(op, p_def, base_ctx, config, duration_hours=shift_hours)
            drone_delta = 10.0 * (eff_pct / 100.0)
            if drone_delta > 1e-6:
                scored_p.append(
                    SupportPowerCand(
                        op=op,
                        drone_delta=drone_delta,
                        drain_per_hour=drain,
                        has_elite=(op.group_id == "elite"),
                        has_sui=(op.group_id == "sui"),
                        blacksteel_count=(1 if op.group_id == "blacksteel" and not is_alter_operator(op.char_id) else 0),
                        rhine_count=(1 if op.group_id == "rhine" and not is_alter_operator(op.char_id) else 0),
                        durin_count=(1 if op.name in DURIN_OPERATOR_NAMES else 0),
                        abyssal_count=(1 if op.group_id == "abyssal" and not is_alter_operator(op.char_id) else 0),
                        is_operation_platform=(op.name in OPERATION_PLATFORM_NAMES),
                    )
                )
        scored_p.sort(key=lambda c: (-c.drone_delta, c.drain_per_hour, c.op.name))
        need_bots = (not disallow_bots_in_power) and any(
            sk.buff_id in ("manu_token_prod_spd[000]", "manu_token_prod_spd[010]")
            for op in owned_ops
            for sk in op.factory_skills
        )
        pwr_cands = [
            c
            for idx, c in enumerate(scored_p)
            if idx < 20 or c.drone_delta >= 1.5 or (need_bots and c.is_operation_platform)
        ]

    off_cands: list[SupportOfficeCand] = []
    if has_free_office and office_def is not None:
        scored_o: list[SupportOfficeCand] = []
        for op in avail:
            if not op.skills_for_room("HIRE"):
                continue
            ev_o = evaluate_office(office_def, (op,), base_ctx, config)
            if ev_o.efficiency_pct > 1e-6:
                off_clue = sum(
                    5.0 * base_ctx.tokens.office_extra_slots
                    for sk in op.skills_for_room("HIRE")
                    if sk.buff_id in (
                        "hire_spd&clue[100]",
                        "hire_spd&clue[101]",
                        "hire_spd&clue[110]",
                        "hire_spd&clue[120]",
                        "hire_spd&clue[121]",
                    )
                )
                scored_o.append(
                    SupportOfficeCand(
                        op=op,
                        contact_speed_pct=ev_o.efficiency_pct,
                        drain_per_hour=ev_o.max_drain_per_hour,
                        has_elite=(op.group_id == "elite"),
                        has_sui=(op.group_id == "sui"),
                        blacksteel_count=(1 if op.group_id == "blacksteel" and not is_alter_operator(op.char_id) else 0),
                        rhine_count=(1 if op.group_id == "rhine" and not is_alter_operator(op.char_id) else 0),
                        durin_count=(1 if op.name in DURIN_OPERATOR_NAMES else 0),
                        abyssal_count=(1 if op.group_id == "abyssal" and not is_alter_operator(op.char_id) else 0),
                        office_clue_speed_pct=off_clue,
                    )
                )
        scored_o.sort(key=lambda c: (-c.contact_speed_pct, c.drain_per_hour, c.op.name))
        off_cands = scored_o[:20]

    rec_cands: list[SupportReceptionCand] = []
    if has_free_rec and rec_def is not None:
        rec_slots = int(rec_def["max_operators"])
        meet_ops = [op for op in avail if op.skills_for_room("MEETING")]
        if len(meet_ops) < 6:
            seen_ids = {op.char_id for op in meet_ops}
            extras = sorted(
                (op for op in avail if op.char_id not in seen_ids),
                key=lambda o: (-reception_operator_innate_pct(o.rarity, o.elite), _has_tf_skill(o), -o.rarity, o.name),
            )
            meet_ops.extend(extras[: 6 - len(meet_ops)])
        solo_scored: list[tuple[float, float, OwnedOperator]] = []
        for op in meet_ops:
            ev_r = evaluate_reception(rec_def, (op,), base_ctx, config, duration_hours=shift_hours)
            solo_scored.append((ev_r.efficiency_pct, ev_r.max_drain_per_hour, op))
        solo_scored.sort(key=lambda x: (-x[0], x[1], x[2].name))
        top_meet = [x[2] for x in solo_scored[:10]]
        raw_teams: list[tuple[OwnedOperator, ...]] = [(op,) for op in top_meet]
        if rec_slots >= 2:
            for a, b in combinations(top_meet, 2):
                raw_teams.append((a, b))
            for a, b in _reception_synergy_pairs(meet_ops):
                raw_teams.append((a, b))
        seen_r: set[frozenset[str]] = set()
        scored_r: list[SupportReceptionCand] = []
        for team in raw_teams:
            if len(team) > rec_slots:
                continue
            sig = frozenset(op.char_id for op in team)
            if sig in seen_r:
                continue
            seen_r.add(sig)
            ev_r = evaluate_reception(rec_def, team, base_ctx, config, duration_hours=shift_hours)
            if ev_r.efficiency_pct > 1e-6:
                scored_r.append(
                    SupportReceptionCand(
                        ops=team,
                        clue_speed_pct=ev_r.efficiency_pct,
                        drains_per_hour=ev_r.drains_per_hour,
                        has_elite=any(o.group_id == "elite" for o in team),
                        has_sui=any(o.group_id == "sui" for o in team),
                        blacksteel_count=sum(1 for o in team if o.group_id == "blacksteel" and not is_alter_operator(o.char_id)),
                        rhine_count=sum(1 for o in team if o.group_id == "rhine" and not is_alter_operator(o.char_id)),
                        durin_count=sum(1 for o in team if o.name in DURIN_OPERATOR_NAMES),
                        abyssal_count=sum(1 for o in team if o.group_id == "abyssal" and not is_alter_operator(o.char_id)),
                    )
                )
        scored_r.sort(key=lambda c: (-c.clue_speed_pct, max(c.drains_per_hour, default=0.0), tuple(sorted(o.name for o in c.ops))))
        rec_cands = scored_r[:35]

    return pwr_cands, off_cands, rec_cands


def _collect_locked_stationed_names(reg_t: CCPowerRegime) -> frozenset[str]:
    names = {op.name for op in reg_t.cc_ops}
    for p_ops in reg_t.power_assignments.values():
        names.update(op.name for op in p_ops)
    names.update(op.name for op in reg_t.office_ops)
    names.update(op.name for op in reg_t.reception_ops)
    return frozenset(names)


def _add_support_faction_terms(
    solver: Any,
    shift_tag: str,
    rvars: dict[str, list[tuple[TeamCandidate, Any]]],
    tpl_by_key: dict[str, RoomTemplate],
    pwr_vars: list[tuple[SupportPowerCand, Any]],
    off_vars: list[tuple[SupportOfficeCand, Any]],
    rec_vars: list[tuple[SupportReceptionCand, Any]],
    reg_t: CCPowerRegime,
    config: dict[str, Any],
    shift_hours: float,
    sw: float,
    gold_mode: str,
    n_free_power_slots: int,
    w_drone: float = 0.05,
    cap_window_hours: float | None = None,
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any], list[Any]]:
    """Couple cross-room faction tags, Durin/Pozëmka/Tuye lines, Muelsyse Rhine, and Gladiia AH across rooms."""
    lmd_terms: list[Any] = []
    gold_prod_terms: list[Any] = []
    gold_lmd_eq_terms: list[Any] = []
    gold_cons_terms: list[Any] = []
    exp_terms: list[Any] = []
    sec_terms: list[Any] = []

    # Exact zero-op consumer scan: only build coupling expressions for attributes actually consumed in this shift
    need_elite = False
    need_sui = False
    need_bs = False
    need_rh_fac = False
    need_rh_pp = any(
        any(sk.buff_id == "power_rec_rhine[000]" for sk in pc.op.skills_for_room("POWER"))
        for pc, _ in pwr_vars
    )
    need_poz_or_tuye = False
    need_ah_fac = False
    need_bot_fac = False
    for k, pairs in rvars.items():
        rt = tpl_by_key[k].representative["room_type"]
        prod = tpl_by_key[k].representative.get("product", "LMD")
        if rt == "TRADING":
            for tc, _ in pairs:
                for op in tc.operators:
                    for sk in op.trading_skills:
                        bid = sk.buff_id
                        if bid == "trade_ord_spd&tag[010]":
                            need_elite = True
                        elif bid == "trade_ord_spd&tag[020]":
                            need_sui = True
                        elif bid in ("trade_ord_line_durin[010]", "trade_ord_spd&gold[010]", "trade_ord_spd&gold[000]"):
                            need_poz_or_tuye = True
        else:
            for tc, _ in pairs:
                if prod == "F_GOLD":
                    for op in tc.operators:
                        for sk in op.factory_skills:
                            if sk.buff_id == "manu_formula_spd&cost_bd[000]":
                                need_bs = True
                            elif sk.buff_id == "manu_formula_spd&cost_bd[100]":
                                need_rh_fac = True
                            elif sk.buff_id in ("manu_token_prod_spd[000]", "manu_token_prod_spd[010]"):
                                need_bot_fac = True
                if reg_t.tokens.gladiia_cc_rate > 0.0 and any(
                    op.group_id == "abyssal" and not is_alter_operator(op.char_id) for op in tc.operators
                ):
                    need_ah_fac = True
    need_rh = need_rh_fac or need_rh_pp
    if not (need_elite or need_sui or need_bs or need_rh or need_poz_or_tuye or need_ah_fac or need_bot_fac):
        return lmd_terms, gold_prod_terms, gold_lmd_eq_terms, gold_cons_terms, exp_terms, sec_terms

    elite_room_vars: list[Any] = []
    sui_room_vars: list[Any] = []
    bs_terms: list[Any] = []
    rh_terms: list[Any] = []
    durin_terms: list[Any] = []
    ah_fac_terms: list[Any] = []
    bot_vars: list[Any] = []
    poz_tp_vars: list[Any] = []
    elite_upper = 0
    sui_upper = 0

    for pc, vp in pwr_vars:
        if need_elite and pc.has_elite:
            elite_room_vars.append(vp)
        if need_sui and pc.has_sui:
            sui_room_vars.append(vp)
        if need_bs and pc.blacksteel_count > 0:
            bs_terms.append(pc.blacksteel_count * vp)
        if need_rh and pc.rhine_count > 0:
            rh_terms.append(pc.rhine_count * vp)
        if need_poz_or_tuye and pc.durin_count > 0:
            durin_terms.append(pc.durin_count * vp)
        if need_bot_fac and pc.is_operation_platform:
            bot_vars.append(vp)
    if need_elite and any(pc.has_elite for pc, _ in pwr_vars):
        elite_upper += max(0, n_free_power_slots)
    if need_sui and any(pc.has_sui for pc, _ in pwr_vars):
        sui_upper += max(0, n_free_power_slots)

    for oc, vo in off_vars:
        if need_elite and oc.has_elite:
            elite_room_vars.append(vo)
        if need_sui and oc.has_sui:
            sui_room_vars.append(vo)
        if need_bs and oc.blacksteel_count > 0:
            bs_terms.append(oc.blacksteel_count * vo)
        if need_rh and oc.rhine_count > 0:
            rh_terms.append(oc.rhine_count * vo)
        if need_poz_or_tuye and oc.durin_count > 0:
            durin_terms.append(oc.durin_count * vo)
    if need_elite and any(oc.has_elite for oc, _ in off_vars):
        elite_upper += 1
    if need_sui and any(oc.has_sui for oc, _ in off_vars):
        sui_upper += 1

    for rc, vr in rec_vars:
        if need_elite and rc.has_elite:
            elite_room_vars.append(vr)
        if need_sui and rc.has_sui:
            sui_room_vars.append(vr)
        if need_bs and rc.blacksteel_count > 0:
            bs_terms.append(rc.blacksteel_count * vr)
        if need_rh and rc.rhine_count > 0:
            rh_terms.append(rc.rhine_count * vr)
        if need_poz_or_tuye and rc.durin_count > 0:
            durin_terms.append(rc.durin_count * vr)
    if need_elite and any(rc.has_elite for rc, _ in rec_vars):
        elite_upper += 1
    if need_sui and any(rc.has_sui for rc, _ in rec_vars):
        sui_upper += 1

    # Also collect production room contributions (never double-counting reg_t.tokens.*)
    for k, pairs in rvars.items():
        tpl = tpl_by_key[k]
        rt = tpl.representative["room_type"]
        k_has_el = False
        k_has_sui = False
        for tc, x in pairs:
            if need_elite and any(op.group_id == "elite" for op in tc.operators):
                elite_room_vars.append(x)
                k_has_el = True
            if need_sui and any(op.group_id == "sui" for op in tc.operators):
                sui_room_vars.append(x)
                k_has_sui = True
            if need_bs:
                c_bs = sum(1 for op in tc.operators if op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
                if c_bs > 0:
                    bs_terms.append(c_bs * x)
            if need_rh:
                c_rh = sum(1 for op in tc.operators if op.group_id == "rhine" and not is_alter_operator(op.char_id))
                if c_rh > 0:
                    rh_terms.append(c_rh * x)
            if need_poz_or_tuye:
                c_du = sum(1 for op in tc.operators if op.name in DURIN_OPERATOR_NAMES)
                if c_du > 0:
                    durin_terms.append(c_du * x)
                if rt == "TRADING" and any(sk.buff_id == "trade_ord_line_durin[010]" for op in tc.operators for sk in op.trading_skills):
                    poz_tp_vars.append(x)
            if need_ah_fac and rt == "MANUFACTURE":
                c_ah = sum(1 for op in tc.operators if op.group_id == "abyssal" and not is_alter_operator(op.char_id))
                if c_ah > 0:
                    ah_fac_terms.append(c_ah * x)
        if k_has_el:
            elite_upper += tpl.required_count
        if k_has_sui:
            sui_upper += tpl.required_count

    s_elite = solver.Sum(elite_room_vars) if elite_room_vars else None
    s_sui = solver.Sum(sui_room_vars) if sui_room_vars else None
    s_bs = solver.Sum(bs_terms) if bs_terms else None
    s_rh = solver.Sum(rh_terms) if rh_terms else None
    s_ah_fac = solver.Sum(ah_fac_terms) if ah_fac_terms else None
    s_bot = solver.Sum(bot_vars) if bot_vars else None

    d_lines_var: Any | None = None
    if poz_tp_vars:
        pres_poz = solver.NumVar(0.0, 1.0, f"{shift_tag}_pres_poz")
        solver.Add(pres_poz == solver.Sum(poz_tp_vars))
        total_durin = reg_t.tokens.durin_in_base + (solver.Sum(durin_terms) if durin_terms else 0.0)
        d_lines_var = solver.IntVar(0, 4, f"{shift_tag}_durin_lines")
        solver.Add(d_lines_var <= 4 * pres_poz)
        solver.Add(d_lines_var <= total_durin)

    clean_ctx = _clean_full_base_context(
        config,
        reg_t.tokens,
        regime_elite_facs=reg_t.regime_elite_facs,
        regime_sui_facs=reg_t.regime_sui_facs,
    )
    z_idx = 0

    # Couple Muelsyse in free Power Plants with Rhine Lab ops across ALL rooms
    if s_rh is not None:
        rem_rh_pp = max(0, 5 - reg_t.tokens.rhine_in_base)
        if rem_rh_pp > 0:
            for pc, vp in pwr_vars:
                if not any(sk.buff_id == "power_rec_rhine[000]" for sk in pc.op.skills_for_room("POWER")):
                    continue
                z_idx += 1
                z = solver.NumVar(0.0, float(rem_rh_pp), f"{shift_tag}_sf_mly_rh_{z_idx}")
                solver.Add(z <= float(rem_rh_pp) * vp)
                solver.Add(z <= s_rh - float(pc.rhine_count) * vp)
                sec_terms.append((sw * w_drone * 0.30) * z)

    for k, pairs in rvars.items():
        facility = tpl_by_key[k].representative
        room_type = facility["room_type"]
        product = facility.get("product", "LMD")
        if room_type == "TRADING":
            for tc, x in pairs:
                t_bids = {sk.buff_id for op in tc.operators for sk in op.trading_skills}
                has_mantra = s_elite is not None and "trade_ord_spd&tag[010]" in t_bids
                has_tarax = s_sui is not None and "trade_ord_spd&tag[020]" in t_bids
                has_poz_line = d_lines_var is not None and "trade_ord_line_durin[010]" in t_bids
                has_tuye_e2 = d_lines_var is not None and "trade_ord_spd&gold[010]" in t_bids
                has_tuye_e0 = d_lines_var is not None and "trade_ord_spd&gold[000]" in t_bids
                if not (has_mantra or has_tarax or has_poz_line or has_tuye_e2 or has_tuye_e0):
                    continue
                local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                ev0 = evaluate_trading_post(
                    facility, tc.operators, local_ctx, config, duration_hours=shift_hours, cap_window_hours=cap_window_hours
                )

                if has_mantra and s_elite is not None:
                    self_el = 1 if any(op.group_id == "elite" for op in tc.operators) else 0
                    rem = max(0, 10 - local_ctx.num_elite_facilities)
                    if rem > 0:
                        ev1 = evaluate_trading_post(
                            facility,
                            tc.operators,
                            replace(local_ctx, num_elite_facilities=local_ctx.num_elite_facilities + 1),
                            config,
                            duration_hours=shift_hours,
                            cap_window_hours=cap_window_hours,
                        )
                        dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                        dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                        if dlmd > 1e-6:
                            z_idx += 1
                            z = solver.NumVar(0.0, float(rem), f"{shift_tag}_sf_el_{k}_{z_idx}")
                            solver.Add(z <= float(rem) * x)
                            other_el = s_elite - (float(self_el) * x if self_el else 0.0)
                            solver.Add(z <= other_el)
                            if gold_mode == "balanced" and dgc > 1e-6 and elite_upper <= rem:
                                solver.Add(z >= other_el - float(elite_upper) * (1.0 - x))
                            lmd_terms.append((sw * dlmd) * z)
                            if dgc > 1e-6:
                                gold_cons_terms.append((sw * dgc) * z)

                if has_tarax and s_sui is not None:
                    self_sui = 1 if any(op.group_id == "sui" for op in tc.operators) else 0
                    rem = max(0, 5 - local_ctx.num_sui_facilities)
                    if rem > 0:
                        ev1 = evaluate_trading_post(
                            facility,
                            tc.operators,
                            replace(local_ctx, num_sui_facilities=local_ctx.num_sui_facilities + 1),
                            config,
                            duration_hours=shift_hours,
                            cap_window_hours=cap_window_hours,
                        )
                        dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                        dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                        if dlmd > 1e-6:
                            z_idx += 1
                            z = solver.NumVar(0.0, float(rem), f"{shift_tag}_sf_su_{k}_{z_idx}")
                            solver.Add(z <= float(rem) * x)
                            other_sui = s_sui - (float(self_sui) * x if self_sui else 0.0)
                            solver.Add(z <= other_sui)
                            if gold_mode == "balanced" and dgc > 1e-6 and sui_upper <= rem:
                                solver.Add(z >= other_sui - float(sui_upper) * (1.0 - x))
                            lmd_terms.append((sw * dlmd) * z)
                            if dgc > 1e-6:
                                gold_cons_terms.append((sw * dgc) * z)

                if d_lines_var is not None and (has_poz_line or has_tuye_e2 or has_tuye_e0):
                    if has_poz_line:
                        self_du = sum(1 for op in tc.operators if op.name in DURIN_OPERATOR_NAMES)
                        local_d = min(4, reg_t.tokens.durin_in_base + self_du)
                        rem_d = max(0, 4 - local_d)
                        if rem_d > 0:
                            extra_d_expr = d_lines_var - float(local_d) * x
                            z_idx += 1
                            z_d = solver.NumVar(0.0, float(rem_d), f"{shift_tag}_sf_pd_{k}_{z_idx}")
                            solver.Add(z_d <= float(rem_d) * x)
                            solver.Add(z_d <= extra_d_expr)
                            # Exact marginal for Pozëmka (+5%/line); if Tuye is also in this TP, separate Tuye's step jump
                            ev_p1 = evaluate_trading_post(
                                facility,
                                tc.operators,
                                replace(local_ctx, total_gold_production_lines=local_ctx.total_gold_production_lines + 1),
                                config,
                                duration_hours=shift_hours,
                                cap_window_hours=cap_window_hours,
                            )
                            ev_p2 = evaluate_trading_post(
                                facility,
                                tc.operators,
                                replace(local_ctx, total_gold_production_lines=local_ctx.total_gold_production_lines + 2),
                                config,
                                duration_hours=shift_hours,
                                cap_window_hours=cap_window_hours,
                            )
                            if has_tuye_e2:
                                # When local_lines is odd, +1 crosses even threshold (+20%); when even, +1 gives +5%
                                if (local_ctx.total_gold_production_lines % 2) == 0:
                                    dlmd_poz1 = max(0.0, ev_p1.lmd_per_hour - ev0.lmd_per_hour)
                                    dgc_poz1 = max(0.0, ev_p1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                                else:
                                    dlmd_poz1 = max(0.0, ev_p2.lmd_per_hour - ev_p1.lmd_per_hour)
                                    dgc_poz1 = max(0.0, ev_p2.gold_consumed_per_hour - ev_p1.gold_consumed_per_hour)
                                dlmd_tuye = max(0.0, (ev_p2.lmd_per_hour - ev0.lmd_per_hour) - 2.0 * dlmd_poz1)
                                dgc_tuye = max(0.0, (ev_p2.gold_consumed_per_hour - ev0.gold_consumed_per_hour) - 2.0 * dgc_poz1)
                                lmd_terms.append((sw * dlmd_poz1) * z_d)
                                if dgc_poz1 > 1e-6:
                                    gold_cons_terms.append((sw * dgc_poz1) * z_d)
                                if dlmd_tuye > 1e-6:
                                    z_idx += 1
                                    ts = solver.IntVar(0, 2, f"{shift_tag}_sf_pt2_{k}_{z_idx}")
                                    solver.Add(ts <= 2 * x)
                                    solver.Add(2 * ts <= z_d + (local_ctx.total_gold_production_lines % 2))
                                    lmd_terms.append((sw * dlmd_tuye) * ts)
                                    if dgc_tuye > 1e-6:
                                        gold_cons_terms.append((sw * dgc_tuye) * ts)
                            elif has_tuye_e0:
                                ev_p4 = evaluate_trading_post(
                                    facility,
                                    tc.operators,
                                    replace(local_ctx, total_gold_production_lines=local_ctx.total_gold_production_lines + 4),
                                    config,
                                    duration_hours=shift_hours,
                                    cap_window_hours=cap_window_hours,
                                )
                                dlmd_poz1 = max(0.0, ev_p1.lmd_per_hour - ev0.lmd_per_hour)
                                dgc_poz1 = max(0.0, ev_p1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                                if (local_ctx.total_gold_production_lines % 4) == 3:
                                    dlmd_poz1 = max(0.0, ev_p2.lmd_per_hour - ev_p1.lmd_per_hour)
                                    dgc_poz1 = max(0.0, ev_p2.gold_consumed_per_hour - ev_p1.gold_consumed_per_hour)
                                dlmd_tuye = max(0.0, (ev_p4.lmd_per_hour - ev0.lmd_per_hour) - 4.0 * dlmd_poz1)
                                dgc_tuye = max(0.0, (ev_p4.gold_consumed_per_hour - ev0.gold_consumed_per_hour) - 4.0 * dgc_poz1)
                                lmd_terms.append((sw * dlmd_poz1) * z_d)
                                if dgc_poz1 > 1e-6:
                                    gold_cons_terms.append((sw * dgc_poz1) * z_d)
                                if dlmd_tuye > 1e-6:
                                    z_idx += 1
                                    ts = solver.IntVar(0, 1, f"{shift_tag}_sf_pt4_{k}_{z_idx}")
                                    solver.Add(ts <= x)
                                    solver.Add(4 * ts <= z_d + (local_ctx.total_gold_production_lines % 4))
                                    lmd_terms.append((sw * dlmd_tuye) * ts)
                                    if dgc_tuye > 1e-6:
                                        gold_cons_terms.append((sw * dgc_tuye) * ts)
                            else:
                                dlmd_1 = max(0.0, ev_p1.lmd_per_hour - ev0.lmd_per_hour)
                                dgc_1 = max(0.0, ev_p1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                                if dlmd_1 > 1e-6:
                                    lmd_terms.append((sw * dlmd_1) * z_d)
                                if dgc_1 > 1e-6:
                                    gold_cons_terms.append((sw * dgc_1) * z_d)
                    else:
                        # Cross-TP Tuye boosted by Pozëmka stationed in a DIFFERENT Trading Post
                        if has_tuye_e2:
                            ev_p2 = evaluate_trading_post(
                                facility,
                                tc.operators,
                                replace(local_ctx, total_gold_production_lines=local_ctx.total_gold_production_lines + 2),
                                config,
                                duration_hours=shift_hours,
                                cap_window_hours=cap_window_hours,
                            )
                            dlmd_step = max(0.0, ev_p2.lmd_per_hour - ev0.lmd_per_hour)
                            dgc_step = max(0.0, ev_p2.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                            if dlmd_step > 1e-6:
                                z_idx += 1
                                ts = solver.IntVar(0, 2, f"{shift_tag}_sf_xt2_{k}_{z_idx}")
                                solver.Add(ts <= 2 * x)
                                solver.Add(2 * ts <= d_lines_var + (local_ctx.total_gold_production_lines % 2))
                                lmd_terms.append((sw * dlmd_step) * ts)
                                if dgc_step > 1e-6:
                                    gold_cons_terms.append((sw * dgc_step) * ts)
                        elif has_tuye_e0:
                            ev_p4 = evaluate_trading_post(
                                facility,
                                tc.operators,
                                replace(local_ctx, total_gold_production_lines=local_ctx.total_gold_production_lines + 4),
                                config,
                                duration_hours=shift_hours,
                                cap_window_hours=cap_window_hours,
                            )
                            dlmd_step = max(0.0, ev_p4.lmd_per_hour - ev0.lmd_per_hour)
                            dgc_step = max(0.0, ev_p4.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                            if dlmd_step > 1e-6:
                                z_idx += 1
                                ts = solver.IntVar(0, 1, f"{shift_tag}_sf_xt4_{k}_{z_idx}")
                                solver.Add(ts <= x)
                                solver.Add(4 * ts <= d_lines_var + (local_ctx.total_gold_production_lines % 4))
                                lmd_terms.append((sw * dlmd_step) * ts)
                                if dgc_step > 1e-6:
                                    gold_cons_terms.append((sw * dgc_step) * ts)
        else:
            for tc, x in pairs:
                f_bids = {sk.buff_id for op in tc.operators for sk in op.factory_skills}
                has_bs_sk = product == "F_GOLD" and s_bs is not None and "manu_formula_spd&cost_bd[000]" in f_bids
                has_rh_sk = product == "F_GOLD" and s_rh is not None and "manu_formula_spd&cost_bd[100]" in f_bids
                has_bot_sk = product == "F_GOLD" and s_bot is not None and bool(
                    f_bids & {"manu_token_prod_spd[000]", "manu_token_prod_spd[010]"}
                )
                has_zero_others = any(b.startswith(("manu_prod_spd&power", "manu_prod_spd&manu")) for b in f_bids)
                c_ah = (
                    sum(1 for op in tc.operators if op.group_id == "abyssal" and not is_alter_operator(op.char_id))
                    if (s_ah_fac is not None and reg_t.tokens.gladiia_cc_rate > 0.0 and not has_zero_others)
                    else 0
                )
                if not (has_bs_sk or has_rh_sk or has_bot_sk or c_ah > 0):
                    continue
                local_ctx = _build_local_team_context(facility, tc.operators, clean_ctx)
                ev0 = evaluate_factory(
                    facility, tc.operators, local_ctx, config, duration_hours=shift_hours, cap_window_hours=cap_window_hours
                )
                if has_bot_sk and s_bot is not None and not has_zero_others:
                    rem_bots = max(0, len(config["facilities"].get("power_plants", [])) - local_ctx.tokens.power_operation_platforms)
                    if rem_bots > 0:
                        tok1 = replace(local_ctx.tokens, power_operation_platforms=local_ctx.tokens.power_operation_platforms + 1)
                        ev1 = evaluate_factory(
                            facility,
                            tc.operators,
                            replace(local_ctx, tokens=tok1),
                            config,
                            duration_hours=shift_hours,
                            cap_window_hours=cap_window_hours,
                        )
                        d_gp = max(0.0, ev1.gold_produced_per_hour - ev0.gold_produced_per_hour)
                        d_gl = max(0.0, ev1.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                        if d_gp > 1e-6 or d_gl > 1e-6:
                            z_idx += 1
                            z = solver.NumVar(0.0, float(rem_bots), f"{shift_tag}_sf_bot_{k}_{z_idx}")
                            solver.Add(z <= float(rem_bots) * x)
                            solver.Add(z <= s_bot)
                            if d_gp > 1e-6:
                                gold_prod_terms.append((sw * d_gp) * z)
                            if d_gl > 1e-6:
                                gold_lmd_eq_terms.append((sw * d_gl) * z)
                if has_bs_sk and s_bs is not None:
                    self_bs = sum(1 for op in tc.operators if op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
                    rem_bs = max(0, 3 - local_ctx.tokens.blacksteel_in_base)
                    if rem_bs > 0:
                        tok1 = replace(local_ctx.tokens, blacksteel_in_base=local_ctx.tokens.blacksteel_in_base + 1)
                        ev1 = evaluate_factory(
                            facility,
                            tc.operators,
                            replace(local_ctx, tokens=tok1),
                            config,
                            duration_hours=shift_hours,
                            cap_window_hours=cap_window_hours,
                        )
                        d_gp = max(0.0, ev1.gold_produced_per_hour - ev0.gold_produced_per_hour)
                        d_gl = max(0.0, ev1.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                        if d_gp > 1e-6 or d_gl > 1e-6:
                            z_idx += 1
                            z = solver.NumVar(0.0, float(rem_bs), f"{shift_tag}_sf_bs_{k}_{z_idx}")
                            solver.Add(z <= float(rem_bs) * x)
                            solver.Add(z <= s_bs - (float(self_bs) * x if self_bs else 0.0))
                            if d_gp > 1e-6:
                                gold_prod_terms.append((sw * d_gp) * z)
                            if d_gl > 1e-6:
                                gold_lmd_eq_terms.append((sw * d_gl) * z)
                if has_rh_sk and s_rh is not None:
                    self_rh = sum(1 for op in tc.operators if op.group_id == "rhine" and not is_alter_operator(op.char_id))
                    rem_rh = max(0, 5 - local_ctx.tokens.rhine_in_base)
                    if rem_rh > 0:
                        tok1 = replace(local_ctx.tokens, rhine_in_base=local_ctx.tokens.rhine_in_base + 1)
                        ev1 = evaluate_factory(
                            facility,
                            tc.operators,
                            replace(local_ctx, tokens=tok1),
                            config,
                            duration_hours=shift_hours,
                            cap_window_hours=cap_window_hours,
                        )
                        d_gp = max(0.0, ev1.gold_produced_per_hour - ev0.gold_produced_per_hour)
                        d_gl = max(0.0, ev1.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                        if d_gp > 1e-6 or d_gl > 1e-6:
                            z_idx += 1
                            z = solver.NumVar(0.0, float(rem_rh), f"{shift_tag}_sf_rh_{k}_{z_idx}")
                            solver.Add(z <= float(rem_rh) * x)
                            solver.Add(z <= s_rh - (float(self_rh) * x if self_rh else 0.0))
                            if d_gp > 1e-6:
                                gold_prod_terms.append((sw * d_gp) * z)
                            if d_gl > 1e-6:
                                gold_lmd_eq_terms.append((sw * d_gl) * z)
                if c_ah > 0 and s_ah_fac is not None:
                    rate = reg_t.tokens.gladiia_cc_rate
                    max_room = 9.0 * rate
                    rem_other_ah = max(0, int((max_room - float(c_ah * c_ah) * rate) // (float(c_ah) * rate)))
                    if rem_other_ah > 0:
                        tok1 = replace(local_ctx.tokens, abyssal_in_facs=c_ah + 1)
                        ev1 = evaluate_factory(
                            facility,
                            tc.operators,
                            replace(local_ctx, tokens=tok1),
                            config,
                            duration_hours=shift_hours,
                            cap_window_hours=cap_window_hours,
                        )
                        d_gp = max(0.0, ev1.gold_produced_per_hour - ev0.gold_produced_per_hour)
                        d_gl = max(0.0, ev1.gold_lmd_equiv_per_hour - ev0.gold_lmd_equiv_per_hour)
                        d_exp = max(0.0, ev1.exp_per_hour - ev0.exp_per_hour)
                        if d_gp > 1e-6 or d_gl > 1e-6 or d_exp > 1e-6:
                            z_idx += 1
                            z = solver.NumVar(0.0, float(rem_other_ah), f"{shift_tag}_sf_ah_{k}_{z_idx}")
                            solver.Add(z <= float(rem_other_ah) * x)
                            solver.Add(z <= s_ah_fac - float(c_ah) * x)
                            if d_gp > 1e-6:
                                gold_prod_terms.append((sw * d_gp) * z)
                            if d_gl > 1e-6:
                                gold_lmd_eq_terms.append((sw * d_gl) * z)
                            if d_exp > 1e-6:
                                exp_terms.append((sw * d_exp) * z)

    return lmd_terms, gold_prod_terms, gold_lmd_eq_terms, gold_cons_terms, exp_terms, sec_terms


def _strip_unlocked_support(
    reg: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    demand: set[str],
) -> CCPowerRegime:
    """Keep only CC, demanded-token Office, dorm token holders, and token-locked Power ops fixed."""
    facs = config["facilities"]
    power_list = facs.get("power_plants", [])
    has_wild_mane = any(op.name == "Wild Mane" for op in owned_ops)
    is_eff_pp_boosted = reg.tokens.effective_power_plants > len(power_list)
    has_pudding_in_cc = any(
        parse_control_skill(sk).special_tag == "pudding_overclock"
        for op in reg.cc_ops
        for sk in op.skills_for_room("CONTROL")
    )

    locked_off = tuple(
        op
        for op in reg.office_ops
        if any(
            (tag := parse_office_skill(sk).special_tag) in _TOKEN_OFFICE_TAG_TO_DEMAND
            and _TOKEN_OFFICE_TAG_TO_DEMAND[tag] in demand
            for sk in op.skills_for_room("HIRE")
        )
    )

    locked_pa: dict[str, tuple[OwnedOperator, ...]] = {}
    for p_def in power_list:
        pid = p_def["id"]
        kept: list[OwnedOperator] = []
        for op in reg.power_assignments.get(pid, ()):
            has_greyy_tag = any(
                parse_power_skill(sk).special_tag in ("greyy_power_count", "greyy_max_drone")
                for sk in op.skills_for_room("POWER")
            )
            if op.name == "Lancet-2" and is_eff_pp_boosted:
                kept.append(op)
            elif op.name == "Greyy the Lightningbearer" or has_greyy_tag:
                kept.append(op)
            elif op.name == "'Justice Knight'" and has_wild_mane:
                kept.append(op)
            elif (
                op.name in OPERATION_PLATFORM_NAMES
                and (
                    (has_pudding_in_cc and reg.tokens.power_operation_platforms >= 2)
                    or (
                        is_eff_pp_boosted
                        and reg.name.startswith((
                            "automation_eunectes",
                            "wp_eunectes",
                            "sr_bassline_eunectes",
                            "automation_pudding",
                        ))
                    )
                )
            ):
                kept.append(op)
        locked_pa[pid] = tuple(kept)

    dorm_dedicated = [op for ops in reg.dorm_token_ops.values() for op in ops]
    return _evaluate_stage2_regime(
        reg.name,
        reg.cc_ops,
        locked_pa,
        locked_off,
        (),
        dorm_dedicated,
        reg.assumed_dorm_count,
        config,
    )


def _solve_milp_model_stage2(
    templates: list[RoomTemplate],
    teams_a_by_tpl: dict[str, list[TeamCandidate]],
    teams_b_by_tpl: dict[str, list[TeamCandidate]],
    extras_a_by_tpl: dict[str, dict[frozenset[str], Stage2TeamExtras]],
    extras_b_by_tpl: dict[str, dict[frozenset[str], Stage2TeamExtras]],
    w_a: float,
    w_b: float,
    config: dict[str, Any],
    gold_mode: str,
    forbidden_a: frozenset[str] = frozenset(),
    solve_a: bool = True,
    solve_b: bool = True,
    time_limit_ms: int = 5000,
    free_power_a: list[SupportPowerCand] | None = None,
    free_power_slots_a: list[str] | None = None,
    free_office_a: list[SupportOfficeCand] | None = None,
    free_rec_a: list[SupportReceptionCand] | None = None,
    free_power_b: list[SupportPowerCand] | None = None,
    free_power_slots_b: list[str] | None = None,
    free_office_b: list[SupportOfficeCand] | None = None,
    free_rec_b: list[SupportReceptionCand] | None = None,
    drone_lmd_value: float = 0.0,
    reg_a: CCPowerRegime | None = None,
    reg_b: CCPowerRegime | None = None,
    duration_a: float = 24.0,
    duration_b: float = 12.0,
    return_support: bool = False,
) -> (
    tuple[dict[str, tuple[OwnedOperator, ...]], dict[str, tuple[OwnedOperator, ...]]]
    | tuple[
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
    ]
    | None
):
    """Solve single-shift or joint two-shift MILP with Stage 2 cross-room tokens and optional free support."""
    if not extras_a_by_tpl and not extras_b_by_tpl and not return_support and reg_a is None and reg_b is None:
        return _solve_milp_model(
            templates,
            teams_a_by_tpl,
            teams_b_by_tpl,
            w_a=w_a,
            w_b=w_b,
            config=config,
            gold_mode=gold_mode,
            forbidden_a=forbidden_a,
            solve_a=solve_a,
            solve_b=solve_b,
            time_limit_ms=time_limit_ms,
        )

    from ortools.linear_solver import pywraplp

    tpl_by_key = {t.key: t for t in templates}
    all_fids = [fid for tpl in templates for fid in tpl.facility_ids]
    office_def = config["facilities"].get("office")
    rec_def = config["facilities"].get("reception")

    def _build_and_solve(ratio_override: float | None = None) -> tuple[
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
        float,
        float,
        float,
    ] | None:
        solver = _create_milp_solver()
        pass_limit_ms = max(10000, time_limit_ms // 2) if (gold_mode == "balanced" and solve_a and solve_b) else time_limit_ms
        solver.SetTimeLimit(pass_limit_ms)

        vars_a: dict[str, list[tuple[TeamCandidate, Any]]] = {}
        vars_b: dict[str, list[tuple[TeamCandidate, Any]]] = {}
        pwr_vars_a: list[tuple[SupportPowerCand, Any]] = []
        off_vars_a: list[tuple[SupportOfficeCand, Any]] = []
        rec_vars_a: list[tuple[SupportReceptionCand, Any]] = []
        pwr_vars_b: list[tuple[SupportPowerCand, Any]] = []
        off_vars_b: list[tuple[SupportOfficeCand, Any]] = []
        rec_vars_b: list[tuple[SupportReceptionCand, Any]] = []
        op_usage: dict[str, list[Any]] = {}

        def _add_support_vars(
            tag: str,
            fp_cands: list[SupportPowerCand] | None,
            fp_slots: list[str] | None,
            fo_cands: list[SupportOfficeCand] | None,
            fr_cands: list[SupportReceptionCand] | None,
            excl_ids: frozenset[str],
        ) -> tuple[
            list[tuple[SupportPowerCand, Any]],
            list[tuple[SupportOfficeCand, Any]],
            list[tuple[SupportReceptionCand, Any]],
        ]:
            pv: list[tuple[SupportPowerCand, Any]] = []
            ov: list[tuple[SupportOfficeCand, Any]] = []
            rv: list[tuple[SupportReceptionCand, Any]] = []
            if fp_cands and fp_slots:
                for idx, pc in enumerate(fp_cands):
                    if pc.op.char_id in excl_ids:
                        continue
                    vp = solver.BoolVar(f"{tag}_p_{idx}")
                    pv.append((pc, vp))
                    op_usage.setdefault(pc.op.char_id, []).append(vp)
                if pv:
                    solver.Add(solver.Sum([vp for _, vp in pv]) <= len(fp_slots))
            if fo_cands and office_def is not None:
                for idx, oc in enumerate(fo_cands):
                    if oc.op.char_id in excl_ids:
                        continue
                    vo = solver.BoolVar(f"{tag}_o_{idx}")
                    ov.append((oc, vo))
                    op_usage.setdefault(oc.op.char_id, []).append(vo)
                if ov:
                    solver.Add(solver.Sum([vo for _, vo in ov]) <= 1)
            if fr_cands and rec_def is not None:
                for idx, rc in enumerate(fr_cands):
                    if any(op.char_id in excl_ids for op in rc.ops):
                        continue
                    vr = solver.BoolVar(f"{tag}_rc_{idx}")
                    rv.append((rc, vr))
                    for op in rc.ops:
                        op_usage.setdefault(op.char_id, []).append(vr)
                if rv:
                    solver.Add(solver.Sum([vr for _, vr in rv]) <= 1)
            return pv, ov, rv

        for tpl in templates:
            k = tpl.key
            req = tpl.required_count
            if solve_a:
                opts_a = [t for t in teams_a_by_tpl[k] if t.op_ids.isdisjoint(forbidden_a)]
                if len(opts_a) < req:
                    return None
                rlist_a: list[tuple[TeamCandidate, Any]] = []
                for idx, t in enumerate(opts_a):
                    v = solver.BoolVar(f"a_{k}_{idx}")
                    rlist_a.append((t, v))
                    for cid in t.op_ids:
                        op_usage.setdefault(cid, []).append(v)
                solver.Add(sum(v for _, v in rlist_a) == req)
                vars_a[k] = rlist_a

            if solve_b:
                opts_b = [t for t in teams_b_by_tpl[k] if t.op_ids.isdisjoint(forbidden_a)]
                if len(opts_b) < req:
                    return None
                rlist_b: list[tuple[TeamCandidate, Any]] = []
                for idx, t in enumerate(opts_b):
                    v = solver.BoolVar(f"b_{k}_{idx}")
                    rlist_b.append((t, v))
                    for cid in t.op_ids:
                        op_usage.setdefault(cid, []).append(v)
                solver.Add(sum(v for _, v in rlist_b) == req)
                vars_b[k] = rlist_b

        if solve_a:
            pwr_vars_a, off_vars_a, rec_vars_a = _add_support_vars(
                "a", free_power_a, free_power_slots_a, free_office_a, free_rec_a, forbidden_a
            )
        if solve_b:
            pwr_vars_b, off_vars_b, rec_vars_b = _add_support_vars(
                "b", free_power_b, free_power_slots_b, free_office_b, free_rec_b, forbidden_a
            )

        for usage_vars in op_usage.values():
            if len(usage_vars) > 1:
                solver.Add(sum(usage_vars) <= 1)

        lmd_terms: list[Any] = []
        gold_prod_terms: list[Any] = []
        gold_lmd_eq_terms: list[Any] = []
        gold_cons_terms: list[Any] = []
        exp_terms: list[Any] = []
        sec_terms: list[Any] = []
        drone_val_terms: list[Any] = []
        w_drone = drone_lmd_value if drone_lmd_value > 0 else 0.05
        w_office = 0.005
        w_rec = 0.005

        for shift_tag, rvars, ex_map, sw, pv, ov, rv, fp_slots, reg_t, dur_t in (
            ("a", vars_a, extras_a_by_tpl, w_a, pwr_vars_a, off_vars_a, rec_vars_a, free_power_slots_a, reg_a, duration_a),
            ("b", vars_b, extras_b_by_tpl, w_b, pwr_vars_b, off_vars_b, rec_vars_b, free_power_slots_b, reg_b, duration_b),
        ):
            if not rvars or sw <= 0:
                continue
            for pairs in rvars.values():
                for t, v in pairs:
                    if t.lmd_per_hour > 0:
                        lmd_terms.append((sw * t.lmd_per_hour) * v)
                    if t.gold_prod_per_hour > 0:
                        gold_prod_terms.append((sw * t.gold_prod_per_hour) * v)
                    if t.gold_lmd_equiv_per_hour > 0:
                        gold_lmd_eq_terms.append((sw * t.gold_lmd_equiv_per_hour) * v)
                    if t.gold_cons_per_hour > 0:
                        gold_cons_terms.append((sw * t.gold_cons_per_hour) * v)
                    if t.exp_per_hour > 0:
                        exp_terms.append((sw * t.exp_per_hour) * v)

            if drone_lmd_value > 0.0 and reg_t is not None:
                dl_t, dgp_t, dgc_t, de_t, dv_t = _add_milp_drone_valuation_terms(
                    solver, shift_tag, rvars, tpl_by_key, pv, reg_t, config, sw, gold_mode, drone_lmd_value
                )
                lmd_terms.extend(dl_t)
                gold_prod_terms.extend(dgp_t)
                gold_cons_terms.extend(dgc_t)
                exp_terms.extend(de_t)
                drone_val_terms.extend(dv_t)
            else:
                for pc, vp in pv:
                    sec_terms.append((sw * w_drone * pc.drone_delta) * vp)
            for oc, vo in ov:
                sec_terms.append((sw * (w_office * oc.contact_speed_pct + w_rec * oc.office_clue_speed_pct + 0.0005)) * vo)
            for rc, vr in rv:
                sec_terms.append((sw * (w_rec * rc.clue_speed_pct + 0.0005)) * vr)

            extra_st_vars: dict[str, list[Any]] = {}
            for pc, vp in pv:
                extra_st_vars.setdefault(pc.op.name, []).append(vp)
            for oc, vo in ov:
                extra_st_vars.setdefault(oc.op.name, []).append(vo)
            for rc, vr in rv:
                for op in rc.ops:
                    extra_st_vars.setdefault(op.name, []).append(vr)
            locked_st = _collect_locked_stationed_names(reg_t) if reg_t is not None else frozenset()

            x_lmd, x_gcons, x_exp = _add_shift_cross_room_terms(
                solver,
                shift_tag,
                rvars,
                tpl_by_key,
                sw,
                extra_stationed_vars=extra_st_vars,
                locked_stationed_names=locked_st,
            )
            lmd_terms.extend(x_lmd)
            gold_cons_terms.extend(x_gcons)
            exp_terms.extend(x_exp)

            s2_lmd, s2_gp, s2_gl, s2_gc, s2_exp = _add_stage2_cross_room_terms(
                solver, shift_tag, rvars, ex_map, sw
            )
            lmd_terms.extend(s2_lmd)
            gold_prod_terms.extend(s2_gp)
            gold_lmd_eq_terms.extend(s2_gl)
            gold_cons_terms.extend(s2_gc)
            exp_terms.extend(s2_exp)

            if reg_t is not None:
                sf_lmd, sf_gp, sf_gl, sf_gc, sf_exp, sf_sec = _add_support_faction_terms(
                    solver=solver,
                    shift_tag=shift_tag,
                    rvars=rvars,
                    tpl_by_key=tpl_by_key,
                    pwr_vars=pv,
                    off_vars=ov,
                    rec_vars=rv,
                    reg_t=reg_t,
                    config=config,
                    shift_hours=dur_t,
                    sw=sw,
                    gold_mode=gold_mode,
                    n_free_power_slots=len(fp_slots) if fp_slots else 0,
                    w_drone=w_drone,
                    cap_window_hours=min(dur_t, 12.0),
                )
                lmd_terms.extend(sf_lmd)
                gold_prod_terms.extend(sf_gp)
                gold_lmd_eq_terms.extend(sf_gl)
                gold_cons_terms.extend(sf_gc)
                exp_terms.extend(sf_exp)
                sec_terms.extend(sf_sec)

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
        sec_expr = solver.Sum(sec_terms) if sec_terms else 0.0
        drone_val_expr = solver.Sum(drone_val_terms) if drone_val_terms else 0.0

        if gold_mode == "balanced" and solve_a and solve_b:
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
                w_gold * (eff_lmd + 0.05 * lmd_per_gold * surplus_gold) + w_exp * exp_expr + drone_val_expr + sec_expr
            )
        else:
            solver.Maximize(w_tr * lmd_expr + w_gold * g_lmd_eq_expr + w_exp * exp_expr + drone_val_expr + sec_expr)

        status = solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            return None

        out_a: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}
        out_b: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}
        sup_a: dict[str, tuple[OwnedOperator, ...]] = {}
        sup_b: dict[str, tuple[OwnedOperator, ...]] = {}

        for tpl in templates:
            k = tpl.key
            if k in vars_a:
                chosen_a = [t for t, v in vars_a[k] if v.solution_value() > 0.5]
                chosen_a.sort(key=lambda t: (-t.primary_value, t.max_drain))
                for fid, tc in zip(tpl.facility_ids, chosen_a):
                    out_a[fid] = tc.operators
            if k in vars_b:
                chosen_b = [t for t, v in vars_b[k] if v.solution_value() > 0.5]
                chosen_b.sort(key=lambda t: (-t.primary_value, t.max_drain))
                for fid, tc in zip(tpl.facility_ids, chosen_b):
                    out_b[fid] = tc.operators

        for pv, ov, rv, fp_slots, sup_out in (
            (pwr_vars_a, off_vars_a, rec_vars_a, free_power_slots_a, sup_a),
            (pwr_vars_b, off_vars_b, rec_vars_b, free_power_slots_b, sup_b),
        ):
            if fp_slots and pv:
                chosen_p = [pc for pc, vp in pv if vp.solution_value() > 0.5]
                chosen_p.sort(key=lambda pc: (-pc.drone_delta, pc.drain_per_hour, pc.op.name))
                for pid, pc in zip(fp_slots, chosen_p):
                    sup_out[pid] = (pc.op,)
            if office_def and ov:
                chosen_o = [oc for oc, vo in ov if vo.solution_value() > 0.5]
                if chosen_o:
                    sup_out[office_def["id"]] = (chosen_o[0].op,)
            if rec_def and rv:
                chosen_r = [rc for rc, vr in rv if vr.solution_value() > 0.5]
                if chosen_r:
                    sup_out[rec_def["id"]] = chosen_r[0].ops

        lmd_val = float(lmd_expr.solution_value()) if hasattr(lmd_expr, "solution_value") else float(lmd_expr)
        gp_val = float(g_prod_expr.solution_value()) if hasattr(g_prod_expr, "solution_value") else float(g_prod_expr)
        gc_val = float(g_cons_expr.solution_value()) if hasattr(g_cons_expr, "solution_value") else float(g_cons_expr)
        return out_a, out_b, sup_a, sup_b, lmd_val, gp_val, gc_val

    res = _build_and_solve(ratio_override=None)
    if res is None:
        return None
    out_a, out_b, sup_a, sup_b, lmd_val, gp_val, gc_val = res

    if gold_mode == "balanced" and solve_a and solve_b and gc_val > gp_val + 1e-6 and gc_val > 1e-6:
        res2 = _build_and_solve(ratio_override=lmd_val / gc_val)
        if res2 is not None:
            out_a, out_b, sup_a, sup_b = res2[0], res2[1], res2[2], res2[3]

    if return_support:
        return out_a, out_b, sup_a, sup_b
    return out_a, out_b


def _merge_stage2_assignment(
    regime: CCPowerRegime,
    prod_assignments: dict[str, tuple[OwnedOperator, ...]],
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    preferred_dorm_fillers: list[OwnedOperator] | None = None,
    extra_support: dict[str, tuple[OwnedOperator, ...]] | None = None,
) -> dict[str, tuple[OwnedOperator, ...]]:
    """Merge CC, Power, Office, Reception, TP/Factory, and honest real-operator Dorm packing."""
    facs = config["facilities"]
    out = _merge_regime_and_prod(regime, prod_assignments, config)
    office_def = facs.get("office")
    if office_def:
        out[office_def["id"]] = regime.office_ops
    reception_def = facs.get("reception")
    if reception_def:
        out[reception_def["id"]] = regime.reception_ops
    if extra_support:
        for sid, s_ops in extra_support.items():
            if s_ops:
                out[sid] = s_ops

    dorm_list = facs.get("dormitories", [])
    if dorm_list:
        working_ids = {op.char_id for ops in out.values() for op in ops}
        dedicated = [op for ops in regime.dorm_token_ops.values() for op in ops if op.char_id not in working_ids]
        dedicated_ids = {op.char_id for op in dedicated}
        fillers: list[OwnedOperator] = []
        seen_fill: set[str] = set()
        for src_list in (preferred_dorm_fillers or [], owned_ops):
            for op in src_list:
                if op.char_id not in working_ids and op.char_id not in dedicated_ids and op.char_id not in seen_fill:
                    fillers.append(op)
                    seen_fill.add(op.char_id)
        packed_dorms = _pack_dormitories(dorm_list, dedicated, fillers)
        out.update(packed_dorms)
    return out


def optimize_full_shift_stage2(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    duration_hours: float = 24.0,
    gold_mode: str = "uncapped",
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    max_regimes: int | None = None,
) -> FullShiftEvaluation:
    """Optimize a single shift across CC, Power, Office, Reception, Dormitories, TP, and Factories."""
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
    regimes = generate_stage2_regimes(owned_ops, effective_config, max_regimes=max_regimes)

    best_eval: FullShiftEvaluation | None = None
    best_score = -1.0

    for reg in regimes:
        teams_by_tpl = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg.reserved_ids,
                duration_hours=duration_hours,
                max_teams=120,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
            )
            for tpl in templates
        }
        extras_by_tpl = {
            tpl.key: _compute_stage2_team_extras(
                teams_by_tpl[tpl.key],
                tpl.representative,
                reg.tokens,
                effective_config,
                duration_hours=duration_hours,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
            )
            for tpl in templates
        }
        solved = _solve_milp_model_stage2(
            templates,
            teams_by_tpl,
            teams_by_tpl,
            extras_by_tpl,
            extras_by_tpl,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=False,
            time_limit_ms=2500,
        )
        prod_assign = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
        used = set(reg.reserved_ids) | {op.char_id for ops in prod_assign.values() for op in ops}
        prod_assign = _fill_partial_rooms(prod_assign, facilities_ordered, owned_ops, used)
        full_assign = _merge_stage2_assignment(reg, prod_assign, owned_ops, effective_config)
        ev = evaluate_full_shift(full_assign, effective_config, duration_hours=duration_hours)
        sc = _single_shift_score(ev, effective_config, gold_mode, drone_lmd_value)
        if best_eval is None or sc > best_score + 1e-6:
            best_eval = ev
            best_score = sc

    if best_eval is None:
        return evaluate_full_shift({}, effective_config, duration_hours=duration_hours)
    return best_eval


def _build_shift_b_stage2_regimes(
    reg_a: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    allow_immortal_cc_reuse: bool,
    max_shift_b: int | None = None,
) -> list[CCPowerRegime]:
    facs = config["facilities"]
    power_list = facs.get("power_plants", [])
    office_def = facs.get("office")
    reception_def = facs.get("reception")
    dorm_holders_a = [op for ops in reg_a.dorm_token_ops.values() for op in ops]
    dorm_holder_ids_a = {op.char_id for op in dorm_holders_a}

    # Working-room ids from Shift A stay forbidden in Shift B (except immortal 0-drain CC)
    working_a_ids = set(reg_a.reserved_ids) - dorm_holder_ids_a

    if allow_immortal_cc_reuse and reg_a.cc_max_drain == 0.0 and len(reg_a.cc_ops) > 0:
        pool_b = [op for op in owned_ops if op.char_id not in working_a_ids and op.char_id not in dorm_holder_ids_a]
        demand = _owned_token_demand(owned_ops)
        dorm_list = facs.get("dormitories", [])
        total_dorm_levels = sum(int(d["level"]) for d in dorm_list)
        pwr_ctx = _clean_full_base_context(
            config,
            BaseTokens(
                full_base_active=True,
                num_power_plants=len(power_list),
                total_dorm_levels=total_dorm_levels,
            ),
        )
        pa_b = _pick_power_preset(pool_b, power_list, "max_drone", config=config, base_ctx=pwr_ctx) or {p["id"]: () for p in power_list}
        used_b = {op.char_id for ops in pa_b.values() for op in ops}
        prelim_b: dict[str, tuple[OwnedOperator, ...]] = dict(pa_b)
        cc_def = facs.get("control_center")
        if cc_def:
            prelim_b[cc_def["id"]] = reg_a.cc_ops
        if dorm_holders_a and dorm_list:
            prelim_b.update(_pack_dormitories(dorm_list, dorm_holders_a, []))
        prelim_ctx_b = build_full_base_context(prelim_b, config)
        off_tag_b = "whisperain_pi" if "pi" in demand else ""
        off_b = _discover_office_op(pool_b, off_tag_b, used_b, base_ctx=prelim_ctx_b, config=config) if office_def else ()
        used_b.update(op.char_id for op in off_b)
        if office_def and off_b:
            prelim_b[office_def["id"]] = off_b
            prelim_ctx_b = build_full_base_context(prelim_b, config)
        rec_b = _discover_reception_ops(pool_b, int(reception_def["max_operators"]), used_b, base_ctx=prelim_ctx_b, config=config) if reception_def else ()
        reg_b = _evaluate_stage2_regime(
            f"{reg_a.name}_immortal_b",
            reg_a.cc_ops,
            pa_b,
            off_b,
            rec_b,
            dorm_holders_a,
            reg_a.assumed_dorm_count,
            config,
        )
        return [reg_b]

    b_regs = generate_stage2_regimes(
        owned_ops,
        config,
        forbidden_ids=frozenset(working_a_ids),
        reusable_dorm_ops=dorm_holders_a,
        max_regimes=None,
    )
    if not b_regs:
        return [
            _evaluate_stage2_regime(
                "empty_b",
                (),
                {p["id"]: () for p in power_list},
                (),
                (),
                dorm_holders_a,
                reg_a.assumed_dorm_count,
                config,
            )
        ]

    # Rank Shift B regimes prioritizing Karlan/Greyy power synergies & global buffs
    def _b2_rank(r: CCPowerRegime) -> tuple[bool, bool, float, float, float]:
        t = r.tokens
        token_sc = (
            t.perception_info * 0.9
            + t.soundless_resonance * 0.5
            + t.worldly_plight * 0.8
            + t.monster_meal * 1.2
        )
        return (
            not (t.cc_kjerag_tp_limit > 0),
            not (t.effective_power_plants > len(power_list)),
            -(t.cc_global_tp_eff + t.cc_global_fac_eff * 2.5 + token_sc * 0.05),
            r.combined_max_drain,
            -r.drone_rate_per_hour,
        )

    b_regs.sort(key=_b2_rank)
    if max_shift_b is None:
        return b_regs
    return b_regs[:max_shift_b]


def _refine_two_shift_support(
    shift_a: dict[str, tuple[OwnedOperator, ...]],
    shift_b: dict[str, tuple[OwnedOperator, ...]],
    reg_a: CCPowerRegime,
    reg_b: CCPowerRegime,
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    *,
    gold_mode: str,
    drone_lmd_value: float,
    allow_immortal_cc_reuse: bool,
) -> FullTwoShiftEvaluation:
    """Upgrade non-token Office, Reception, and Power slots using spare ops without hurting primary/morale."""
    facs = config["facilities"]
    office_def = facs.get("office")
    rec_def = facs.get("reception")
    power_list = facs.get("power_plants", [])
    dorm_list = facs.get("dormitories", [])
    dorm_ids = {d["id"] for d in dorm_list}
    demand = _owned_token_demand(owned_ops)

    cur_a = dict(shift_a)
    cur_b = dict(shift_b)
    best_ev = evaluate_full_two_shift_schedule(
        cur_a,
        cur_b,
        config,
        gold_mode=gold_mode,
        drone_lmd_value=drone_lmd_value,
        allow_immortal_cc_reuse=allow_immortal_cc_reuse,
    )
    if not best_ev.steady_state_feasible:
        return best_ev

    max_morale = float(config["morale"]["max_morale"])
    dorm_rec = float(config["morale"]["dorm_recovery_per_hour"])
    t_a = best_ev.shift_a_hours
    t_b = best_ev.shift_b_hours
    max_a_drain = max_morale / t_a if t_a > 1e-6 else 1.0
    max_b_drain = min(max_morale / t_b, (dorm_rec * t_a) / t_b) if t_b > 1e-6 else 1.0

    def _is_locked_office(ops: tuple[OwnedOperator, ...]) -> bool:
        for op in ops:
            for sk in op.skills_for_room("HIRE"):
                tag = parse_office_skill(sk).special_tag
                if (tag == "whisperain_pi" and "pi" in demand) or (
                    tag == "mulberry_wp" and "wp" in demand
                ) or (tag == "bassline_sr" and "sr" in demand):
                    return True
        return False

    def _is_locked_power_op(op: OwnedOperator, reg: CCPowerRegime) -> bool:
        if op.name in ("Lancet-2", "Greyy the Lightningbearer"):
            return True
        if op.name == "'Justice Knight'" and any(o.name == "Wild Mane" for o in owned_ops):
            return True
        if op.name in OPERATION_PLATFORM_NAMES and reg.tokens.effective_power_plants > len(power_list):
            return True
        return False

    def _work_ids(s_map: dict[str, tuple[OwnedOperator, ...]]) -> set[str]:
        return {op.char_id for fid, ops in s_map.items() if fid not in dorm_ids for op in ops}

    for is_a, target_map, other_map, reg, max_d in (
        (True, cur_a, cur_b, reg_a, max_a_drain),
        (False, cur_b, cur_a, reg_b, max_b_drain),
    ):
        # 1. Refine HR Office if not token-locked
        if office_def:
            oid = office_def["id"]
            cur_off = target_map.get(oid, ())
            if not _is_locked_office(cur_off):
                excl = (_work_ids(target_map) - {op.char_id for op in cur_off}) | _work_ids(other_map) | {
                    op.char_id for ops in reg.dorm_token_ops.values() for op in ops
                }
                ctx = build_full_base_context(target_map, config, duration_hours=t_a if is_a else t_b)
                cand_off = _discover_office_op(owned_ops, "", excl, base_ctx=ctx, config=config, max_drain=max_d)
                if cand_off and {o.char_id for o in cand_off} != {o.char_id for o in cur_off}:
                    trial_map = dict(target_map)
                    trial_map[oid] = cand_off
                    trial_ev = evaluate_full_two_shift_schedule(
                        trial_map if is_a else cur_a,
                        cur_b if is_a else trial_map,
                        config,
                        gold_mode=gold_mode,
                        drone_lmd_value=drone_lmd_value,
                        allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                    )
                    if trial_ev.steady_state_feasible and _schedule_rank_key(trial_ev) > _schedule_rank_key(best_ev):
                        target_map[oid] = cand_off
                        best_ev = trial_ev

        # 2. Refine Reception Room
        if rec_def:
            rid = rec_def["id"]
            cur_rec = target_map.get(rid, ())
            excl = (_work_ids(target_map) - {op.char_id for op in cur_rec}) | _work_ids(other_map) | {
                op.char_id for ops in reg.dorm_token_ops.values() for op in ops
            }
            ctx = build_full_base_context(target_map, config, duration_hours=t_a if is_a else t_b)
            cand_rec = _discover_reception_ops(
                owned_ops, int(rec_def["max_operators"]), excl, base_ctx=ctx, config=config, max_drain=max_d
            )
            if cand_rec and {o.char_id for o in cand_rec} != {o.char_id for o in cur_rec}:
                trial_map = dict(target_map)
                trial_map[rid] = cand_rec
                trial_ev = evaluate_full_two_shift_schedule(
                    trial_map if is_a else cur_a,
                    cur_b if is_a else trial_map,
                    config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if trial_ev.steady_state_feasible and _schedule_rank_key(trial_ev) > _schedule_rank_key(best_ev):
                    target_map[rid] = cand_rec
                    best_ev = trial_ev

        # 3. Refine non-token Power Plant slots
        has_greyy = any(
            op.name == "Greyy the Lightningbearer" for p in power_list for op in target_map.get(p["id"], ())
        )
        for p_def in power_list:
            pid = p_def["id"]
            cur_p = target_map.get(pid, ())
            if any(_is_locked_power_op(op, reg) for op in cur_p):
                continue
            excl = (_work_ids(target_map) - {op.char_id for op in cur_p}) | _work_ids(other_map) | {
                op.char_id for ops in reg.dorm_token_ops.values() for op in ops
            }
            dur = t_a if is_a else t_b
            ctx = build_full_base_context(target_map, config, duration_hours=dur)
            cur_score = evaluate_power_plant(p_def, cur_p, ctx, config, duration_hours=dur).efficiency_pct if cur_p else 0.0
            best_p_op: OwnedOperator | None = None
            best_p_sc = cur_score
            for op in owned_ops:
                if op.char_id in excl or not op.skills_for_room("POWER"):
                    continue
                if has_greyy and op.name in OPERATION_PLATFORM_NAMES:
                    continue
                if op.name in ("Lancet-2", "Greyy the Lightningbearer"):
                    continue
                sc, d = _eval_power_op_score(op, p_def, ctx, config, duration_hours=dur)
                if d <= max_d + 1e-6 and sc > best_p_sc + 1e-6:
                    best_p_sc = sc
                    best_p_op = op
            if best_p_op is not None:
                trial_map = dict(target_map)
                trial_map[pid] = (best_p_op,)
                trial_ev = evaluate_full_two_shift_schedule(
                    trial_map if is_a else cur_a,
                    cur_b if is_a else trial_map,
                    config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if trial_ev.steady_state_feasible and _schedule_rank_key(trial_ev) > _schedule_rank_key(best_ev):
                    target_map[pid] = (best_p_op,)
                    best_ev = trial_ev

    return best_ev


def optimize_two_shifts_stage2(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    mode: str = "cycle_avg",
    gold_mode: str = "uncapped",
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    allow_immortal_cc_reuse: bool = True,
    max_regimes: int | None = None,
) -> FullTwoShiftEvaluation:
    """Jointly optimize two rotating shifts across CC, Power, Office, Reception, Dorms, TP, and Factories."""
    if mode not in ("cycle_avg", "greedy_shift_a"):
        raise ValueError(f"Unknown mode '{mode}'. Use 'cycle_avg' or 'greedy_shift_a'.")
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
    demand = _owned_token_demand(owned_ops)
    facs_cfg = effective_config["facilities"]
    power_list_cfg = facs_cfg.get("power_plants", [])
    office_def_cfg = facs_cfg.get("office")
    rec_def_cfg = facs_cfg.get("reception")

    max_morale = float(effective_config["morale"]["max_morale"])
    dorm_rec = float(effective_config["morale"]["dorm_recovery_per_hour"])
    t_b = max_morale / dorm_rec

    # Phase 1: score all distinct full-base CC+Power archetypes via 24h MILP and shortlist top 4 (+ immortal R6)
    regimes_a = generate_stage2_regimes(owned_ops, effective_config, max_regimes=max_regimes)
    scored_regimes: list[tuple[float, CCPowerRegime]] = []
    for reg in regimes_a:
        teams_a_fast = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                syn_flags,
                excluded_ids=reg.reserved_ids,
                duration_hours=24.0,
                max_teams=90,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=12.0,
            )
            for tpl in templates
        }
        extras_a_fast = {
            tpl.key: _compute_stage2_team_extras(
                teams_a_fast[tpl.key],
                tpl.representative,
                reg.tokens,
                effective_config,
                duration_hours=24.0,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=12.0,
            )
            for tpl in templates
        }
        solved = _solve_milp_model_stage2(
            templates,
            teams_a_fast,
            teams_a_fast,
            extras_a_fast,
            extras_a_fast,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=False,
            time_limit_ms=8000,
        )
        prod_a = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
        used = set(reg.reserved_ids) | {op.char_id for ops in prod_a.values() for op in ops}
        prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used)
        ev_fast = evaluate_full_shift(
            _merge_stage2_assignment(reg, prod_a, owned_ops, effective_config),
            effective_config,
            24.0,
            cap_window_hours=12.0,
        )
        d_est = max(ev_fast.max_production_drain_per_hour, reg.combined_max_drain, 0.25)
        t_a_est = max_morale / d_est
        w_a_est = t_a_est / (t_a_est + t_b)
        rank_sc = _single_shift_score(ev_fast, effective_config, gold_mode, drone_lmd_value) * (0.5 + 0.5 * w_a_est)
        scored_regimes.append((rank_sc, reg))

    scored_regimes.sort(key=lambda x: -x[0])
    shortlist: list[CCPowerRegime] = []
    shortlist_names: set[str] = set()
    for _sc, r in scored_regimes:
        if len(shortlist) >= 4:
            break
        shortlist.append(r)
        shortlist_names.add(r.name)
    if allow_immortal_cc_reuse:
        for _sc, r in scored_regimes:
            if r.name.startswith("r6_immortal") and r.name not in shortlist_names:
                shortlist.append(r)
                shortlist_names.add(r.name)
                break

    # Phase 2: joint two-shift MILP across shortlisted regimes
    best_eval: FullTwoShiftEvaluation | None = None

    for reg_idx, reg_a in enumerate(shortlist):
        all_b_regimes = _build_shift_b_stage2_regimes(
            reg_a,
            owned_ops,
            effective_config,
            allow_immortal_cc_reuse,
            max_shift_b=None,
        )
        if len(all_b_regimes) > 1:
            max_b_cap = max_morale / t_b
            feasible_b = [rb for rb in all_b_regimes if rb.combined_max_drain <= max_b_cap + 1e-6]
            if not feasible_b:
                feasible_b = all_b_regimes
            scored_b: list[tuple[float, CCPowerRegime]] = []
            for rb in feasible_b:
                prod_excl_b = reg_a.reserved_ids | rb.reserved_ids
                teams_b_fast = {
                    tpl.key: generate_room_teams_full(
                        owned_ops,
                        tpl.representative,
                        rb.tokens,
                        effective_config,
                        syn_flags,
                        excluded_ids=prod_excl_b,
                        duration_hours=t_b,
                        max_teams=90,
                        regime_elite_facs=rb.regime_elite_facs,
                        regime_sui_facs=rb.regime_sui_facs,
                        cap_window_hours=min(t_b, 12.0),
                    )
                    for tpl in templates
                }
                extras_b_fast = {
                    tpl.key: _compute_stage2_team_extras(
                        teams_b_fast[tpl.key],
                        tpl.representative,
                        rb.tokens,
                        effective_config,
                        duration_hours=t_b,
                        regime_elite_facs=rb.regime_elite_facs,
                        regime_sui_facs=rb.regime_sui_facs,
                        cap_window_hours=min(t_b, 12.0),
                    )
                    for tpl in templates
                }
                solved_b_fast = _solve_milp_model_stage2(
                    templates,
                    teams_b_fast,
                    teams_b_fast,
                    extras_b_fast,
                    extras_b_fast,
                    w_a=1.0,
                    w_b=0.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    solve_a=True,
                    solve_b=False,
                    time_limit_ms=4000,
                )
                prod_b_fast = solved_b_fast[0] if solved_b_fast else {f["id"]: () for f in facilities_ordered}
                used_b_fast = set(prod_excl_b) | {op.char_id for ops in prod_b_fast.values() for op in ops}
                prod_b_fast = _fill_partial_rooms(prod_b_fast, facilities_ordered, owned_ops, used_b_fast)
                ev_b_fast = evaluate_full_shift(
                    _merge_stage2_assignment(rb, prod_b_fast, owned_ops, effective_config),
                    effective_config,
                    t_b,
                    cap_window_hours=min(t_b, 12.0),
                )
                sc_b = _single_shift_score(ev_b_fast, effective_config, gold_mode, drone_lmd_value)
                scored_b.append((sc_b, rb))

            scored_b.sort(key=lambda x: -x[0])
            max_b_keep = 3 if reg_idx < 2 else 2
            b_regimes: list[CCPowerRegime] = []
            seen_b_cc: set[tuple[Any, ...]] = set()
            chosen_b_ids: set[int] = set()
            for _sc_b, rb in scored_b:
                if len(b_regimes) >= max_b_keep:
                    break
                cc_sig = _cc_only_token_signature(rb)
                if cc_sig not in seen_b_cc:
                    seen_b_cc.add(cc_sig)
                    b_regimes.append(rb)
                    chosen_b_ids.add(id(rb))
            if len(b_regimes) < max_b_keep:
                for _sc_b, rb in scored_b:
                    if len(b_regimes) >= max_b_keep:
                        break
                    if id(rb) not in chosen_b_ids:
                        b_regimes.append(rb)
                        chosen_b_ids.add(id(rb))
        else:
            b_regimes = all_b_regimes
        for reg_b in b_regimes:
            reg_a_work = _strip_unlocked_support(reg_a, owned_ops, effective_config, demand)
            reg_b_work = _strip_unlocked_support(reg_b, owned_ops, effective_config, demand)
            prod_excluded = reg_a_work.reserved_ids | reg_b_work.reserved_ids
            teams_a_base = {
                tpl.key: generate_room_teams_full(
                    owned_ops,
                    tpl.representative,
                    reg_a_work.tokens,
                    effective_config,
                    syn_flags,
                    excluded_ids=prod_excluded,
                    duration_hours=24.0,
                    max_teams=140,
                    regime_elite_facs=reg_a_work.regime_elite_facs,
                    regime_sui_facs=reg_a_work.regime_sui_facs,
                    cap_window_hours=12.0,
                )
                for tpl in templates
            }
            teams_b_base = {
                tpl.key: generate_room_teams_full(
                    owned_ops,
                    tpl.representative,
                    reg_b_work.tokens,
                    effective_config,
                    syn_flags,
                    excluded_ids=prod_excluded,
                    duration_hours=t_b,
                    max_teams=140,
                    regime_elite_facs=reg_b_work.regime_elite_facs,
                    regime_sui_facs=reg_b_work.regime_sui_facs,
                    cap_window_hours=min(t_b, 12.0),
                )
                for tpl in templates
            }
            extras_a_base = {
                tpl.key: _compute_stage2_team_extras(
                    teams_a_base[tpl.key],
                    tpl.representative,
                    reg_a_work.tokens,
                    effective_config,
                    duration_hours=24.0,
                    regime_elite_facs=reg_a_work.regime_elite_facs,
                    regime_sui_facs=reg_a_work.regime_sui_facs,
                    cap_window_hours=12.0,
                )
                for tpl in templates
            }
            extras_b_base = {
                tpl.key: _compute_stage2_team_extras(
                    teams_b_base[tpl.key],
                    tpl.representative,
                    reg_b_work.tokens,
                    effective_config,
                    duration_hours=t_b,
                    regime_elite_facs=reg_b_work.regime_elite_facs,
                    regime_sui_facs=reg_b_work.regime_sui_facs,
                    cap_window_hours=min(t_b, 12.0),
                )
                for tpl in templates
            }

            free_pwr_slots_a = [p["id"] for p in power_list_cfg if not reg_a_work.power_assignments.get(p["id"])]
            free_pwr_slots_b = [p["id"] for p in power_list_cfg if not reg_b_work.power_assignments.get(p["id"])]
            has_greyy_a = any(
                op.name == "Greyy the Lightningbearer"
                for ops in reg_a_work.power_assignments.values()
                for op in ops
            )
            has_greyy_b = any(
                op.name == "Greyy the Lightningbearer"
                for ops in reg_b_work.power_assignments.values()
                for op in ops
            )
            pwr_a_base, off_a_base, rec_a_base = _build_free_support_candidates(
                reg_a_work,
                owned_ops,
                effective_config,
                24.0,
                has_free_office=bool(office_def_cfg and not reg_a_work.office_ops),
                has_free_rec=bool(rec_def_cfg and not reg_a_work.reception_ops),
                free_power_ids=free_pwr_slots_a,
                disallow_bots_in_power=has_greyy_a,
                extra_excluded_ids=prod_excluded,
            )
            pwr_b_base, off_b_base, rec_b_base = _build_free_support_candidates(
                reg_b_work,
                owned_ops,
                effective_config,
                t_b,
                has_free_office=bool(office_def_cfg and not reg_b_work.office_ops),
                has_free_rec=bool(rec_def_cfg and not reg_b_work.reception_ops),
                free_power_ids=free_pwr_slots_b,
                disallow_bots_in_power=has_greyy_b,
                extra_excluded_ids=prod_excluded,
            )

            if mode == "greedy_shift_a":
                solved_a = _solve_milp_model_stage2(
                    templates,
                    teams_a_base,
                    teams_b_base,
                    extras_a_base,
                    extras_b_base,
                    w_a=1.0,
                    w_b=0.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    solve_a=True,
                    solve_b=False,
                    time_limit_ms=2500,
                    free_power_a=pwr_a_base,
                    free_power_slots_a=free_pwr_slots_a,
                    free_office_a=off_a_base,
                    free_rec_a=rec_a_base,
                    drone_lmd_value=drone_lmd_value,
                    reg_a=reg_a_work,
                    duration_a=24.0,
                    return_support=True,
                )
                if solved_a:
                    prod_a, _pb_unused, sup_a, _sb_unused = solved_a
                else:
                    prod_a = {f["id"]: () for f in facilities_ordered}
                    sup_a = {}
                sup_a_ids = {op.char_id for ops in sup_a.values() for op in ops}
                used_a = set(prod_excluded) | sup_a_ids | {op.char_id for ops in prod_a.values() for op in ops}
                prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
                shift_a_init = _merge_stage2_assignment(
                    reg_a_work, prod_a, owned_ops, effective_config, extra_support=sup_a
                )
                empty_b_full = _merge_stage2_assignment(
                    reg_b_work, {f["id"]: () for f in facilities_ordered}, owned_ops, effective_config
                )
                init_ev = evaluate_full_two_shift_schedule(
                    shift_a_init,
                    empty_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                max_b_drain = min(max_morale / t_b, (dorm_rec * init_ev.shift_a_hours) / t_b)
                if reg_b_work.combined_max_drain > max_b_drain + 1e-6:
                    continue
                teams_b_feas = {
                    k: [t for t in opts if t.max_drain <= max_b_drain + 1e-6]
                    for k, opts in teams_b_base.items()
                }
                pwr_b_feas = [c for c in pwr_b_base if c.drain_per_hour <= max_b_drain + 1e-6]
                off_b_feas = [c for c in off_b_base if c.drain_per_hour <= max_b_drain + 1e-6]
                rec_b_feas = [c for c in rec_b_base if max(c.drains_per_hour, default=0.0) <= max_b_drain + 1e-6]
                forbid_b = frozenset({op.char_id for ops in prod_a.values() for op in ops} | sup_a_ids)
                solved_b = _solve_milp_model_stage2(
                    templates,
                    teams_a_base,
                    teams_b_feas,
                    extras_a_base,
                    extras_b_base,
                    w_a=0.0,
                    w_b=1.0,
                    config=effective_config,
                    gold_mode=gold_mode,
                    forbidden_a=forbid_b,
                    solve_a=False,
                    solve_b=True,
                    time_limit_ms=2500,
                    free_power_b=pwr_b_feas,
                    free_power_slots_b=free_pwr_slots_b,
                    free_office_b=off_b_feas,
                    free_rec_b=rec_b_feas,
                    drone_lmd_value=drone_lmd_value,
                    reg_b=reg_b_work,
                    duration_b=t_b,
                    return_support=True,
                )
                if solved_b:
                    _pa_unused, prod_b, _sa_unused, sup_b = solved_b
                else:
                    prod_b = {f["id"]: () for f in facilities_ordered}
                    sup_b = {}
                sup_b_ids = {op.char_id for ops in sup_b.values() for op in ops}
                used_all = set(used_a) | sup_b_ids | {op.char_id for ops in prod_b.values() for op in ops}
                prod_b = _fill_partial_rooms(prod_b, facilities_ordered, owned_ops, used_all)

                work_a_ops = (
                    [op for ops in prod_a.values() for op in ops]
                    + list(reg_a_work.cc_ops)
                    + list(reg_a_work.office_ops)
                    + list(reg_a_work.reception_ops)
                    + [op for ops in reg_a_work.power_assignments.values() for op in ops]
                    + [op for ops in sup_a.values() for op in ops]
                )
                work_b_ops = (
                    [op for ops in prod_b.values() for op in ops]
                    + list(reg_b_work.cc_ops)
                    + list(reg_b_work.office_ops)
                    + list(reg_b_work.reception_ops)
                    + [op for ops in reg_b_work.power_assignments.values() for op in ops]
                    + [op for ops in sup_b.values() for op in ops]
                )

                shift_a_full = _merge_stage2_assignment(
                    reg_a_work, prod_a, owned_ops, effective_config, preferred_dorm_fillers=work_b_ops, extra_support=sup_a
                )
                shift_b_full = _merge_stage2_assignment(
                    reg_b_work, prod_b, owned_ops, effective_config, preferred_dorm_fillers=work_a_ops, extra_support=sup_b
                )
                ev = evaluate_full_two_shift_schedule(
                    shift_a_full,
                    shift_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if not ev.steady_state_feasible:
                    continue
                ev = _refine_two_shift_support(
                    shift_a_full,
                    shift_b_full,
                    reg_a_work,
                    reg_b_work,
                    owned_ops,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if best_eval is None or _schedule_rank_key(ev) > _schedule_rank_key(best_eval):
                    best_eval = ev
                continue

            raw_caps = sorted({
                round(max(t.max_drain, reg_a_work.combined_max_drain), 2)
                for opts in teams_a_base.values()
                for t in opts
                if max(t.max_drain, reg_a_work.combined_max_drain) > 0
            })
            min_prod_cap = max(
                (min((round(t.max_drain, 2) for t in opts if t.max_drain > 0), default=0.90) for opts in teams_a_base.values()),
                default=0.90,
            )
            min_viable_cap = max(min_prod_cap, round(reg_a_work.combined_max_drain, 2))
            drain_caps = [d for d in raw_caps if d >= min_viable_cap - 1e-6] or [max(min_viable_cap, 1.0)]

            for d_cap in drain_caps:
                t_a = max_morale / d_cap
                w_a = t_a / (t_a + t_b)
                w_b = t_b / (t_a + t_b)
                max_b_drain = min(max_morale / t_b, (dorm_rec * t_a) / t_b)
                if reg_b_work.combined_max_drain > max_b_drain + 1e-6:
                    continue

                teams_a_cap: dict[str, list[TeamCandidate]] = {}
                teams_b_cap: dict[str, list[TeamCandidate]] = {}
                feasible_cap = True
                for tpl in templates:
                    k = tpl.key
                    opts_a = [t for t in teams_a_base[k] if t.max_drain <= d_cap + 1e-6]
                    cap_a = min(t_a, 12.0)
                    if abs(t_a - 24.0) > 0.5 or abs(cap_a - 12.0) > 1e-6:
                        opts_a = _reevaluate_teams_full(
                            opts_a,
                            tpl.representative,
                            reg_a_work.tokens,
                            effective_config,
                            t_a,
                            regime_elite_facs=reg_a_work.regime_elite_facs,
                            regime_sui_facs=reg_a_work.regime_sui_facs,
                            cap_window_hours=cap_a,
                            force_all=(abs(cap_a - 12.0) > 1e-6),
                        )
                    opts_b = [t for t in teams_b_base[k] if t.max_drain <= max_b_drain + 1e-6]
                    if len(opts_a) < tpl.required_count or len(opts_b) < tpl.required_count:
                        feasible_cap = False
                        break
                    teams_a_cap[k] = opts_a
                    teams_b_cap[k] = opts_b

                if not feasible_cap:
                    continue

                pwr_a_cap = [c for c in pwr_a_base if c.drain_per_hour <= d_cap + 1e-6]
                off_a_cap = [c for c in off_a_base if c.drain_per_hour <= d_cap + 1e-6]
                rec_a_cap = [c for c in rec_a_base if max(c.drains_per_hour, default=0.0) <= d_cap + 1e-6]
                pwr_b_cap = [c for c in pwr_b_base if c.drain_per_hour <= max_b_drain + 1e-6]
                off_b_cap = [c for c in off_b_base if c.drain_per_hour <= max_b_drain + 1e-6]
                rec_b_cap = [c for c in rec_b_base if max(c.drains_per_hour, default=0.0) <= max_b_drain + 1e-6]

                solved = _solve_milp_model_stage2(
                    templates,
                    teams_a_cap,
                    teams_b_cap,
                    extras_a_base,
                    extras_b_base,
                    w_a=w_a,
                    w_b=w_b,
                    config=effective_config,
                    gold_mode=gold_mode,
                    solve_a=True,
                    solve_b=True,
                    time_limit_ms=30000,
                    free_power_a=pwr_a_cap,
                    free_power_slots_a=free_pwr_slots_a,
                    free_office_a=off_a_cap,
                    free_rec_a=rec_a_cap,
                    free_power_b=pwr_b_cap,
                    free_power_slots_b=free_pwr_slots_b,
                    free_office_b=off_b_cap,
                    free_rec_b=rec_b_cap,
                    drone_lmd_value=drone_lmd_value,
                    reg_a=reg_a_work,
                    reg_b=reg_b_work,
                    duration_a=t_a,
                    duration_b=t_b,
                    return_support=True,
                )
                if solved is None:
                    continue

                prod_a, prod_b, sup_a, sup_b = solved
                sup_a_ids = {op.char_id for ops in sup_a.values() for op in ops}
                sup_b_ids = {op.char_id for ops in sup_b.values() for op in ops}
                used_a = set(prod_excluded) | sup_a_ids | sup_b_ids | {op.char_id for ops in prod_a.values() for op in ops}
                prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
                used_all = set(used_a) | {op.char_id for ops in prod_b.values() for op in ops}
                prod_b = _fill_partial_rooms(prod_b, facilities_ordered, owned_ops, used_all)

                work_a_ops = (
                    [op for ops in prod_a.values() for op in ops]
                    + list(reg_a_work.cc_ops)
                    + list(reg_a_work.office_ops)
                    + list(reg_a_work.reception_ops)
                    + [op for ops in reg_a_work.power_assignments.values() for op in ops]
                    + [op for ops in sup_a.values() for op in ops]
                )
                work_b_ops = (
                    [op for ops in prod_b.values() for op in ops]
                    + list(reg_b_work.cc_ops)
                    + list(reg_b_work.office_ops)
                    + list(reg_b_work.reception_ops)
                    + [op for ops in reg_b_work.power_assignments.values() for op in ops]
                    + [op for ops in sup_b.values() for op in ops]
                )

                shift_a_full = _merge_stage2_assignment(
                    reg_a_work, prod_a, owned_ops, effective_config, preferred_dorm_fillers=work_b_ops, extra_support=sup_a
                )
                shift_b_full = _merge_stage2_assignment(
                    reg_b_work, prod_b, owned_ops, effective_config, preferred_dorm_fillers=work_a_ops, extra_support=sup_b
                )

                ev = evaluate_full_two_shift_schedule(
                    shift_a_full,
                    shift_b_full,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if not ev.steady_state_feasible:
                    continue
                ev = _refine_two_shift_support(
                    shift_a_full,
                    shift_b_full,
                    reg_a_work,
                    reg_b_work,
                    owned_ops,
                    effective_config,
                    gold_mode=gold_mode,
                    drone_lmd_value=drone_lmd_value,
                    allow_immortal_cc_reuse=allow_immortal_cc_reuse,
                )
                if best_eval is None or _schedule_rank_key(ev) > _schedule_rank_key(best_eval):
                    best_eval = ev

    if best_eval is None:
        empty = {f["id"]: () for f in facilities_ordered}
        return evaluate_full_two_shift_schedule(
            empty,
            empty,
            effective_config,
            gold_mode=gold_mode,
            drone_lmd_value=drone_lmd_value,
            allow_immortal_cc_reuse=allow_immortal_cc_reuse,
        )

    return best_eval
