"""Hybrid regime + exact MILP optimizer for Control Center, Power, Trading Posts, and Factories."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any

from src.evaluator import (
    FullShiftEvaluation,
    FullTwoShiftEvaluation,
    RoomEvaluation,
    build_full_base_context,
    evaluate_control_center,
    evaluate_factory,
    evaluate_full_shift,
    evaluate_full_two_shift_schedule,
    evaluate_power_plant,
    evaluate_trading_post,
)
from src.optimizer import (
    TIME_VARYING_BUFF_IDS,
    RoomTemplate,
    TeamCandidate,
    _collect_roster_synergy_flags,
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
    KNIGHT_OPERATOR_NAMES,
    OPERATION_PLATFORM_NAMES,
    BaseContext,
    BaseTokens,
    parse_control_skill,
    parse_power_skill,
    skill_applies_to_product,
)

STAGE1_TIME_VARYING_BUFF_IDS: frozenset[str] = TIME_VARYING_BUFF_IDS | frozenset({
    "manu_prod_cost_min[001]",  # Mechanist: 'I overslept' (>=12h session -> +10%)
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

R6_NAMES: tuple[str, ...] = ("Ash", "Blitz", "Frost", "Tachanka", "Ela")

STAGE1_EXTRA_TP_OPS: frozenset[str] = frozenset({
    "Hoederer",
    "Closure",
    "Pepe",
    "Pozëmka",
    "Archetto",
    "Vigil",
    "Mitm",
    "Terra Research Commission",
    "Mr. Nothing",
    "Wind Chimes",
    "Ebenholz",
    "Chilchuck",
})

STAGE1_EXTRA_FAC_OPS: frozenset[str] = frozenset({
    "Wild Mane",
    "Alanna",
    "Minimalist",
    "Nasti",
    "Viy",
    "Mechanist",
    "Narantuya",
    "Terra Research Commission",
    "Shu",
    "Jieyun",
    "Fuze",
    "Marcille",
    "Weedy",
    "Eunectes",
    "Passenger",
    "Windflit",
    "Vermeil",
    "Bubble",
    "Rosmontis",
})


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

    @property
    def combined_max_drain(self) -> float:
        return max(self.cc_max_drain, self.power_max_drain)


def _has_tf_skill(op: OwnedOperator) -> bool:
    return bool(op.trading_skills or op.factory_skills)


def _op_drone_score(op: OwnedOperator) -> float:
    return sum(parse_power_skill(sk).drone_speed_pct for sk in op.skills_for_room("POWER"))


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

    def _top_drone(candidates: list[OwnedOperator], count: int, used: set[str]) -> list[OwnedOperator]:
        ranked = sorted(
            (op for op in candidates if op.char_id not in used),
            key=lambda o: (-_op_drone_score(o), _has_tf_skill(o), -o.rarity, o.name),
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
        round(t.cc_other_room_drain_mod, 3),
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


def generate_cc_power_regimes(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    forbidden_ids: frozenset[str] = frozenset(),
    max_regimes: int = 16,
) -> list[CCPowerRegime]:
    """Generate distinct high-value Control Center + Power Plant synergy regimes."""
    facs = config["facilities"]
    cc_def = facs.get("control_center")
    power_list = facs.get("power_plants", [])
    cc_slots = int(cc_def["max_operators"]) if cc_def else 0

    pool = [op for op in owned_ops if op.char_id not in forbidden_ids]
    by_name = {op.name: op for op in pool}

    def _named(*names: str) -> list[OwnedOperator]:
        out: list[OwnedOperator] = []
        seen: set[str] = set()
        for nm in names:
            op = by_name.get(nm)
            if op is not None and op.char_id not in seen:
                out.append(op)
                seen.add(op.char_id)
        return out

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
    babel = _named("Wiš'adel", "Civilight Eterna")
    if not babel:
        babel = _named("Młynar")
    karlan = _named("Gnosis", "SilverAsh the Reignfrost")

    if gp or babel:
        cc_specs.append(("global_babel", gp + babel, [default_pwr_key], True))
    if gp:
        fac_f = _named("Flametail", "Viviana")
        cc_specs.append(("global_no_babel", gp + fac_f, [default_pwr_key], False))
    if karlan:
        cc_specs.append(("karlan_global", karlan + gp + _named("Młynar"), [default_pwr_key], True))
        if babel:
            cc_specs.append(("karlan_babel", karlan + babel + gp[:1], [default_pwr_key], True))
    if "Eunectes" in by_name:
        eun_pwr_keys = [k for k in ("eunectes_lancet_drone", "eunectes_lancet_robots", "eunectes_lancet") if k in power_presets]
        if not eun_pwr_keys:
            eun_pwr_keys = [default_pwr_key]
        eun_core_a = _named("Eunectes") + gp + karlan[:1]
        cc_specs.append(("automation_eunectes", eun_core_a, eun_pwr_keys, True))
        if "Pudding" in by_name:
            cc_specs.append(("automation_eunectes_pudding", _named("Eunectes", "Pudding") + gp, eun_pwr_keys, True))
        if babel:
            cc_specs.append(("automation_eunectes_babel", _named("Eunectes") + babel + gp, eun_pwr_keys, False))
    if "Greyy the Lightningbearer" in by_name and "greyy_alt_pp" in power_presets:
        cc_specs.append(("greyy_alt_global", gp + babel, ["greyy_alt_pp"], True))
        if karlan:
            cc_specs.append(("greyy_alt_karlan", karlan + gp, ["greyy_alt_pp"], False))
    if "Pudding" in by_name and "all_robots" in power_presets:
        cc_specs.append(("automation_pudding", _named("Pudding") + gp + _named("Flametail", "Viviana"), ["all_robots"], True))
    if "Flametail" in by_name or "Viviana" in by_name or "Jessica the Liberated" in by_name:
        cc_specs.append(("factory_factions", _named("Flametail", "Viviana", "Jessica the Liberated") + gp, [default_pwr_key], False))
    if "justice_knight_drone" in power_presets and "Wild Mane" in by_name:
        cc_specs.append(("wild_mane_jk", gp + babel, ["justice_knight_drone"], False))
    if "Delphine" in by_name or "Umiri Yahata" in by_name:
        cc_specs.append(("tp_factions", _named("Delphine", "Umiri Yahata") + karlan[:1] + gp, [default_pwr_key], False))
    if "Rathalos S Noir Corne" in by_name and "Kirin R Yato" in by_name:
        cc_specs.append(("soubo_felvine", _named("Rathalos S Noir Corne", "Kirin R Yato") + gp + karlan[:1], [default_pwr_key], False))
    if "Chongyue" in by_name or "Ling" in by_name or "Dusk" in by_name:
        cc_specs.append(("sui_wp", _named("Chongyue", "Ling", "Dusk") + gp, [default_pwr_key], False))
    r6 = _named(*R6_NAMES)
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
        if op.name in STAGE1_EXTRA_TP_OPS:
            return True
        if tokens.cc_kjerag_tp_limit > 0 and op.nation_id == "kjerag":
            return True
        if tokens.cc_glasgow_tp_eff > 0 and op.group_id == "glasgow":
            return True
        if tokens.cc_siracusa_tp_eff > 0 and op.nation_id == "siracusa":
            return True
        if op.name in DURIN_OPERATOR_NAMES and syn_flags.get("need_pozemka"):
            return True
    else:
        if op.name in STAGE1_EXTRA_FAC_OPS:
            return True
        if tokens.cc_pinus_exp_eff != 0 and op.group_id == "pinus":
            return True
        if tokens.cc_knight_fac_eff > 0 and op.name in KNIGHT_OPERATOR_NAMES:
            return True
        if tokens.cc_blacksteel_fac_eff > 0 and op.group_id == "blacksteel":
            return True
        if op.group_id == "rhine" and product == "F_GOLD" and syn_flags.get("need_nasti"):
            return True
        if any(sk.buff_id.startswith("manu_prod_spd&power") for sk in op.factory_skills):
            return True
    return False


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
        if op.group_id == "blacksteel":
            eff += tokens.cc_blacksteel_fac_eff
    return eff


def select_candidates_for_facility_full(
    owned_ops: list[OwnedOperator],
    facility: dict[str, Any],
    tokens: BaseTokens,
    syn_flags: dict[str, bool],
    excluded_ids: frozenset[str] = frozenset(),
    max_candidates: int = 34,
) -> list[OwnedOperator]:
    """Select synergy/token-boosted operators plus top scalar operators, excluding CC/Power ops."""
    room_type = facility["room_type"]
    product = facility.get("product", "LMD")
    slots = int(facility["max_operators"])
    # Slightly wider pool for 1- or 2-slot rooms (C(n,1) and C(n,2) are cheap)
    eff_cap = max_candidates if slots >= 3 else max(max_candidates, 42)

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

    # Sort specials so if the owned roster is huge (e.g. all 421 E2 ops), highest-value specials stay first
    def _special_priority(op: OwnedOperator) -> tuple[float, int, str]:
        base = _solo_eff_estimate(op, room_type, product, tokens)
        bonus = 0.0
        if op.name in (
            "Shamare", "Proviso", "Tequila", "Degenbrecher", "Texas", "Lappland", "Exusiai",
            "SilverAsh", "Cliffheart", "Pramanix", "Gummy", "Vigil", "Closure", "Pepe", "Pozëmka",
            "Weedy", "Eunectes", "Vermeil", "Bubble", "Vulcan", "Waai Fu", "Alanna", "Wild Mane",
            "Purestream", "Mechanist", "Viy", "Nasti", "Minimalist", "Archetto", "Narantuya",
            "Zima the Raging Tide", "Ceobe", "Aroma", "Totter", "Ines", "W", "Ulpianus",
            "Terra Research Commission", "Hoederer",
        ):
            bonus += 100.0
        if room_type == "TRADING" and tokens.cc_kjerag_tp_limit > 0 and op.nation_id == "kjerag":
            bonus += 80.0
        if room_type == "MANUFACTURE" and any(sk.buff_id.startswith("manu_prod_spd&power") for sk in op.factory_skills):
            bonus += 90.0
        return (-(base + bonus), -op.rarity, op.name)

    specials.sort(key=_special_priority)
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

    # Always ensure at least 2 fillers are available for Automation/small rosters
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


def _evaluate_team_candidate_full(
    facility: dict[str, Any],
    combo: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float,
) -> TeamCandidate:
    weights = config["economics"]["weights"]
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

    local_tok = replace(
        tok,
        blacksteel_in_base=tok.blacksteel_in_base + sum(1 for op in combo if op.group_id == "blacksteel"),
        rhine_in_base=tok.rhine_in_base + sum(1 for op in combo if op.group_id == "rhine"),
        durin_in_base=tok.durin_in_base + sum(1 for op in combo if op.name in DURIN_OPERATOR_NAMES),
        sui_non_dorm=tok.sui_non_dorm + sum(1 for op in combo if op.group_id == "sui"),
    )
    local_gold_lines = base_ctx.total_gold_production_lines
    if room_type == "TRADING":
        base_local_gold = local_gold_lines
        for op in combo:
            if any(sk.buff_id == "trade_ord_line_durin[010]" for sk in op.trading_skills):
                base_local_gold += min(4, local_tok.durin_in_base)
        extra_local_gold = 0
        for _ in range(2):
            cur_lines = base_local_gold + extra_local_gold
            extra_local_gold = 0
            for op in combo:
                for sk in op.trading_skills:
                    if sk.buff_id == "trade_ord_line_gold[000]":
                        extra_local_gold += (cur_lines // 4) * 2
                    elif sk.buff_id == "trade_ord_line_gold[010]":
                        extra_local_gold += (cur_lines // 2) * 2
        local_gold_lines = base_local_gold + extra_local_gold

    local_ctx = BaseContext(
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

    if room_type == "TRADING":
        ev: RoomEvaluation = evaluate_trading_post(facility, combo, local_ctx, config)
        primary_val = float(weights["trading_lmd"]) * ev.lmd_per_hour
        has_tv = False
    else:
        ev = evaluate_factory(facility, combo, local_ctx, config, duration_hours=duration_hours)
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
    ines_or_w_delta_lmd = 0.0
    ines_or_w_delta_gold = 0.0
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
            ev_gl = evaluate_trading_post(facility, combo, ctx_gl, config)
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
            ev_p = evaluate_trading_post(facility, combo, ctx_p, config)
            return (
                max(0.0, ev_p.lmd_per_hour - ev.lmd_per_hour),
                max(0.0, ev_p.gold_consumed_per_hour - ev.gold_consumed_per_hour),
            )

        if "trade_ord_par&per[000]" in skill_ids and "Ines" not in combo_names:
            ines_delta_lmd, ines_delta_gold = _partner_delta(frozenset({"Ines"}))
        if "trade_ord_par&per[001]" in skill_ids and not (combo_names & {"Ines", "W"}):
            ines_or_w_delta_lmd, ines_or_w_delta_gold = _partner_delta(frozenset({"Ines"}))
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
            ev_g = evaluate_factory(facility, combo, ctx_g, config, duration_hours=duration_hours)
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
        ines_or_w_delta_lmd=ines_or_w_delta_lmd,
        ines_or_w_delta_gold_cons=ines_or_w_delta_gold,
        ulpianus_delta_lmd=ulpianus_delta_lmd,
        ulpianus_delta_gold_cons=ulpianus_delta_gold,
        vigil_delta_lmd=vigil_delta_lmd,
        vigil_delta_gold_cons=vigil_delta_gold,
    )


def generate_room_teams_full(
    owned_ops: list[OwnedOperator],
    facility: dict[str, Any],
    tokens: BaseTokens,
    config: dict[str, Any],
    syn_flags: dict[str, bool],
    excluded_ids: frozenset[str] = frozenset(),
    duration_hours: float = 24.0,
    max_teams: int = 130,
    regime_elite_facs: int = 0,
    regime_sui_facs: int = 0,
) -> list[TeamCandidate]:
    """Generate candidate teams for one room template under fixed CC/Power BaseTokens."""
    candidates = select_candidates_for_facility_full(
        owned_ops, facility, tokens, syn_flags, excluded_ids=excluded_ids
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
        _evaluate_team_candidate_full(facility, combo, clean_ctx, config, duration_hours)
        for combo in combinations(candidates, team_size)
    ]
    scored.sort(key=lambda t: (-t.primary_value, t.max_drain))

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

    _add_with_quota(scored, limit=80, max_per_op=18)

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
) -> list[TeamCandidate]:
    if facility["room_type"] == "TRADING" or not any(t.has_time_varying for t in teams):
        return teams
    clean_ctx = _clean_full_base_context(
        config, tokens, regime_elite_facs=regime_elite_facs, regime_sui_facs=regime_sui_facs
    )
    return [
        _evaluate_team_candidate_full(facility, t.operators, clean_ctx, config, duration_hours)
        if t.has_time_varying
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
    if gold_mode == "balanced":
        eff_lmd = ev.trading_lmd_per_hour
        if ev.gold_consumed_per_hour > ev.gold_produced_per_hour and ev.gold_consumed_per_hour > 1e-9:
            eff_lmd *= ev.gold_produced_per_hour / ev.gold_consumed_per_hour
        surplus = max(0.0, ev.gold_produced_per_hour - ev.gold_consumed_per_hour)
        tie = 0.05 * float(config["economics"]["lmd_per_gold_bar"]) * surplus
        return (
            float(weights["factory_gold_lmd_equiv"]) * (eff_lmd + tie)
            + float(weights["factory_exp"]) * ev.exp_per_hour
            + drone_lmd_value * ev.drone_rate_per_hour
        )
    return ev.instant_value_per_hour + drone_lmd_value * ev.drone_rate_per_hour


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
        ev_fast = evaluate_full_shift(_merge_regime_and_prod(reg, prod_a, effective_config), effective_config, 24.0)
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
                    if abs(t_a - 24.0) > 0.5:
                        opts_a = _reevaluate_teams_full(
                            opts_a,
                            tpl.representative,
                            reg_a.tokens,
                            effective_config,
                            t_a,
                            regime_elite_facs=reg_a.regime_elite_facs,
                            regime_sui_facs=reg_a.regime_sui_facs,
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
