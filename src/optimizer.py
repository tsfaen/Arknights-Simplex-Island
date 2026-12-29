"""Two-shift (Shift A / Shift B) exact MILP optimizer for Simplex Island."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

from ortools.linear_solver import pywraplp

from src.evaluator import (
    RoomEvaluation,
    TwoShiftEvaluation,
    evaluate_factory,
    evaluate_trading_post,
    evaluate_two_shift_schedule,
)
from src.roster import OwnedOperator
from src.skills import (
    BaseContext,
    ROOM_DRAIN_MODS,
    SELF_DRAIN_MODS,
    TRADING_TIME_VARYING_BUFF_IDS,
    skill_applies_to_product,
)

SPECIAL_BUFF_PREFIXES: tuple[str, ...] = (
    "trade_ord_law",
    "trade_ord_against",
    "trade_ord_long",
    "trade_ord_vodfox",
    "trade_ord_wt&cost",
    "trade_ord_spd&wt",
    "trade_ord_limit_diff",
    "trade_ord_limit_count",
    "trade_ord_spd_variable",
    "trade_ord_spd&share",
    "trade_ord_spd_par",
    "trade_ord_spd&par",
    "trade_ord_spd&multiPar",
    "trade_ord_spd&cost_P",
    "trade_ord_limit&cost_P",
    "trade_ord_line_gold",
    "trade_ord_spd&gold",
    "trade_ord_spd&limit_tag",
    "trade_ord_spd_ext",
    "trade_ord_par&per",
    "trade_ord_spd&tag",
    "manu_prod_spd_variable",
    "manu_skill_change",
    "manu_skill_spd1",
    "manu_skill_limit",
    "manu_prod_spd&trade",
    "manu_prod_spd&manu",
    "manu_prod_spd&power",
    "manu_prod_spd_double",
    "manu_formula_spd_P",
    "manu_formula_spd&bd",
    "manu_prod_spd&fraction",
    "manu_prod_spd_addition",
    "manu_prod_spd_reduce",
    "manu_cost",
)

TIME_VARYING_BUFF_IDS: frozenset[str] = frozenset({
    "manu_prod_spd_addition[030]",
    "manu_prod_spd_addition[031]",
    "manu_prod_spd_addition[040]",
    "manu_prod_spd_addition[041]",
    "manu_prod_spd_addition[100]",
    "manu_prod_spd_reduce[000]",
}) | TRADING_TIME_VARYING_BUFF_IDS

DEFAULT_FOCUS_PRESETS: dict[str, dict[str, float]] = {
    "parity": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 1.0,
        "factory_exp": 1.0,
    },
    "gold": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 4.0,
        "factory_exp": 1.0,
    },
    "exp": {
        "trading_lmd": 1.0,
        "factory_gold_lmd_equiv": 1.0,
        "factory_exp": 4.0,
    },
}


@dataclass(frozen=True)
class RoomTemplate:
    """Identical facilities grouped together to eliminate symmetric MILP swaps."""

    key: str
    facility_ids: tuple[str, ...]
    representative: dict[str, Any]

    @property
    def required_count(self) -> int:
        return len(self.facility_ids)


@dataclass(frozen=True)
class TeamCandidate:
    """Pre-evaluated candidate team for a room template at a specific shift duration."""

    operators: tuple[OwnedOperator, ...]
    op_ids: frozenset[str]
    max_drain: float
    lmd_per_hour: float
    gold_prod_per_hour: float
    gold_lmd_equiv_per_hour: float
    gold_cons_per_hour: float
    exp_per_hour: float
    primary_value: float
    has_time_varying: bool = False
    # Cross-room interaction flags / exact incremental deltas
    has_gummy: bool = False
    has_ines: bool = False
    has_w: bool = False
    has_ulpianus: bool = False
    has_vigil: bool = False
    adds_two_gold_lines: bool = False
    zima_gummy_delta_exp: float = 0.0
    gold_line_delta_lmd: float = 0.0
    gold_line_delta_gold_cons: float = 0.0
    ines_delta_lmd: float = 0.0
    ines_delta_gold_cons: float = 0.0
    w_delta_lmd: float = 0.0
    w_delta_gold_cons: float = 0.0
    ulpianus_delta_lmd: float = 0.0
    ulpianus_delta_gold_cons: float = 0.0
    vigil_delta_lmd: float = 0.0
    vigil_delta_gold_cons: float = 0.0
    drone_lmd_per_drone: float = 0.0
    drone_gold_per_drone: float = 0.0

    @property
    def has_cross_room_feature(self) -> bool:
        return (
            self.has_gummy
            or self.has_ines
            or self.has_w
            or self.has_ulpianus
            or self.has_vigil
            or self.adds_two_gold_lines
            or self.zima_gummy_delta_exp > 0
            or self.gold_line_delta_lmd > 0
            or self.ines_delta_lmd > 0
            or self.w_delta_lmd > 0
            or self.ulpianus_delta_lmd > 0
            or self.vigil_delta_lmd > 0
        )


def apply_focus_weights(config: dict[str, Any], focus: str) -> dict[str, Any]:
    """Return a shallow-copied config with economics.weights set for the requested focus preset."""
    if focus not in DEFAULT_FOCUS_PRESETS:
        raise ValueError(f"Unknown focus '{focus}'. Use 'parity', 'gold', or 'exp'.")
    presets = config["economics"].get("focus_presets", DEFAULT_FOCUS_PRESETS)
    chosen_weights = dict(presets.get(focus, DEFAULT_FOCUS_PRESETS[focus]))
    new_config = dict(config)
    new_econ = dict(config["economics"])
    new_econ["weights"] = chosen_weights
    new_config["economics"] = new_econ
    return new_config


def _fac_priority_weight(facility: dict[str, Any], weights: dict[str, float]) -> float:
    if facility["room_type"] == "TRADING":
        return float(weights["trading_lmd"])
    if facility.get("product") == "F_GOLD":
        return float(weights["factory_gold_lmd_equiv"])
    return float(weights["factory_exp"])


def _group_room_templates(
    facilities: list[dict[str, Any]],
) -> list[RoomTemplate]:
    """Group identical facilities (same room_type, level, product, max_operators) into templates."""
    groups: dict[tuple[str, int, str, int], list[dict[str, Any]]] = {}
    for fac in facilities:
        sig = (
            str(fac["room_type"]),
            int(fac["level"]),
            str(fac.get("product", "LMD")),
            int(fac["max_operators"]),
        )
        groups.setdefault(sig, []).append(fac)

    templates: list[RoomTemplate] = []
    for _sig, fac_list in groups.items():
        rep = fac_list[0]
        templates.append(
            RoomTemplate(
                key=rep["id"],
                facility_ids=tuple(f["id"] for f in fac_list),
                representative=rep,
            )
        )
    return templates


def _collect_roster_synergy_flags(owned_ops: list[OwnedOperator]) -> dict[str, bool]:
    """Detect which synergy-triggering skills actually exist in the owned roster."""
    all_buffs = {sk.buff_id for op in owned_ops for sk in op.active_skills}
    return {
        "need_exusiai": bool(all_buffs & {"trade_ord_limit&cost_P[010]", "trade_ord_spd&multiPar[100]"}),
        "need_texas": bool(all_buffs & {"trade_ord_limit&cost_P[000]", "trade_ord_limit&cost_P[001]"}),
        "need_lappland": "trade_ord_spd&cost_P[000]" in all_buffs,
        "need_vigil": bool(all_buffs & {"trade_ord_limit&cost_P[020]", "trade_ord_spd_ext[020]", "trade_ord_spd_ext[021]"}),
        "need_siege_or_glasgow": bool(all_buffs & {"trade_ord_spd_par[000]", "trade_ord_spd&par[001]"}),
        "need_laterano": "trade_ord_spd_par[001]" in all_buffs,
        "need_gummy": "manu_formula_spd_P[000]" in all_buffs,
        "need_ines": bool(all_buffs & {"trade_ord_par&per[000]", "trade_ord_par&per[001]"}),
        "need_w": "trade_ord_par&per[001]" in all_buffs,
        "need_ulpianus": bool(all_buffs & {"trade_ord_spd_ext[000]", "trade_ord_spd_ext[001]"}),
        "need_warmy": "manu_prod_spd_double[000]" in all_buffs,
        "need_tragodia": "manu_prod_spd_double[100]" in all_buffs,
        "need_student": "manu_formula_spd&bd[001]" in all_buffs,
        "need_reserve1": "manu_prod_spd&fraction[000]" in all_buffs,
    }


def _is_special_operator(
    op: OwnedOperator,
    room_type: str,
    product: str,
    syn_flags: dict[str, bool],
) -> bool:
    if room_type == "TRADING":
        if (
            (op.name in ("Exusiai", "Exusiai the New Covenant") and syn_flags["need_exusiai"])
            or (op.name == "Texas" and syn_flags["need_texas"])
            or (op.name == "Lappland" and syn_flags["need_lappland"])
            or (op.name == "Vigil" and syn_flags["need_vigil"])
            or (op.name == "Siege" and syn_flags["need_siege_or_glasgow"])
            or (op.name == "Gummy" and syn_flags["need_gummy"])
            or (op.name == "Ines" and syn_flags["need_ines"])
            or (op.name == "W" and syn_flags["need_w"])
            or (op.name == "Ulpianus" and syn_flags["need_ulpianus"])
        ):
            return True
        if op.group_id == "glasgow" and syn_flags["need_siege_or_glasgow"]:
            return True
        if op.nation_id == "laterano" and syn_flags["need_laterano"] and bool(op.trading_skills):
            return True
    else:
        if (
            (op.name == "Warmy" and syn_flags["need_warmy"])
            or (op.name == "Tragodia" and syn_flags["need_tragodia"])
            or (op.name == "Ines" and syn_flags["need_ines"])
            or (op.name == "W" and syn_flags["need_w"])
            or (op.name == "Ulpianus" and syn_flags["need_ulpianus"])
            or (op.name == "Vigil" and syn_flags["need_vigil"])
        ):
            return True
        if op.team_id == "student" and syn_flags["need_student"] and product == "F_EXP":
            return True
        if op.team_id == "reserve1" and syn_flags["need_reserve1"]:
            return True

    for sk in op.skills_for_room(room_type):
        if room_type == "MANUFACTURE" and not skill_applies_to_product(sk.targets, product):
            continue
        bid = sk.buff_id
        if bid in ROOM_DRAIN_MODS or bid in SELF_DRAIN_MODS or bid == "manu_cost_all[000]":
            return True
        if any(bid.startswith(p) for p in SPECIAL_BUFF_PREFIXES):
            return True
        if "limit" in bid:
            return True
    return False


def select_candidates_for_facility(
    owned_ops: list[OwnedOperator],
    facility: dict[str, Any],
    syn_flags: dict[str, bool] | None = None,
) -> list[OwnedOperator]:
    """Select all active special/synergy operators plus top pure-scalar operators for a facility."""
    if syn_flags is None:
        syn_flags = _collect_roster_synergy_flags(owned_ops)

    room_type = facility["room_type"]
    product = facility.get("product", "LMD")

    specials: list[OwnedOperator] = []
    single_scalars: list[tuple[float, OwnedOperator]] = []
    universal_scalars: list[tuple[float, OwnedOperator]] = []
    fillers: list[OwnedOperator] = []

    for op in owned_ops:
        if _is_special_operator(op, room_type, product, syn_flags):
            specials.append(op)
            continue

        eff_sum = 0.0
        has_relevant_skill = False
        is_universal = False
        for sk in op.skills_for_room(room_type):
            if room_type == "MANUFACTURE" and not skill_applies_to_product(sk.targets, product):
                continue
            has_relevant_skill = True
            eff_sum += sk.base_efficiency
            if room_type == "MANUFACTURE" and (
                not sk.targets or ("F_GOLD" in sk.targets and "F_EXP" in sk.targets)
            ):
                is_universal = True

        if has_relevant_skill and eff_sum > 0:
            if room_type == "MANUFACTURE" and is_universal:
                universal_scalars.append((eff_sum, op))
            else:
                single_scalars.append((eff_sum, op))
        else:
            fillers.append(op)

    single_scalars.sort(key=lambda x: (-x[0], -x[1].rarity, x[1].name))
    universal_scalars.sort(key=lambda x: (-x[0], -x[1].rarity, x[1].name))

    chosen: list[OwnedOperator] = list(specials)
    seen = {op.char_id for op in chosen}

    if room_type == "TRADING":
        for _, op in single_scalars[:14]:
            if op.char_id not in seen:
                chosen.append(op)
                seen.add(op.char_id)
    else:
        for _, op in single_scalars[:14]:
            if op.char_id not in seen:
                chosen.append(op)
                seen.add(op.char_id)
        for _, op in universal_scalars[:20]:
            if op.char_id not in seen:
                chosen.append(op)
                seen.add(op.char_id)

    min_needed = min(len(owned_ops), 36)
    for op in fillers:
        if len(chosen) >= min_needed:
            break
        if op.char_id not in seen:
            chosen.append(op)
            seen.add(op.char_id)

    return chosen


def _evaluate_team_candidate(
    facility: dict[str, Any],
    combo: tuple[OwnedOperator, ...],
    base_ctx: BaseContext,
    config: dict[str, Any],
    duration_hours: float,
    cap_window_hours: float | None = None,
) -> TeamCandidate:
    """Evaluate a team with clean context and record exact incremental cross-room deltas."""
    weights = config["economics"]["weights"]
    room_type = facility["room_type"]
    combo_names = frozenset(op.name for op in combo)

    local_ctx = BaseContext(
        num_trading_posts=base_ctx.num_trading_posts,
        num_gold_factories=base_ctx.num_gold_factories,
        num_recipe_types=base_ctx.num_recipe_types,
        stationed_names=combo_names,
        trading_post_names=combo_names if room_type == "TRADING" else frozenset(),
        num_elite_facilities=0,
        num_sui_facilities=0,
        num_houei_in_trading=0,
        total_gold_production_lines=base_ctx.total_gold_production_lines,
        avg_orders_queued=base_ctx.avg_orders_queued,
    )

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
            sk.buff_id in TIME_VARYING_BUFF_IDS and skill_applies_to_product(sk.targets, ev.product)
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
                num_elite_facilities=0,
                num_sui_facilities=0,
                num_houei_in_trading=0,
                total_gold_production_lines=base_ctx.total_gold_production_lines + 2,
                avg_orders_queued=base_ctx.avg_orders_queued,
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
                num_elite_facilities=0,
                num_sui_facilities=0,
                num_houei_in_trading=0,
                total_gold_production_lines=local_ctx.total_gold_production_lines,
                avg_orders_queued=local_ctx.avg_orders_queued,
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
                num_elite_facilities=0,
                num_sui_facilities=0,
                num_houei_in_trading=0,
                total_gold_production_lines=local_ctx.total_gold_production_lines,
                avg_orders_queued=local_ctx.avg_orders_queued,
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
    )


def _clean_base_context(config: dict[str, Any]) -> BaseContext:
    tp_list = config["facilities"]["trading_posts"]
    fac_list = config["facilities"]["factories"]
    num_gold = sum(1 for f in fac_list if f["product"] == "F_GOLD")
    return BaseContext(
        num_trading_posts=len(tp_list),
        num_gold_factories=num_gold,
        num_recipe_types=len({f["product"] for f in fac_list}),
        stationed_names=frozenset(),
        trading_post_names=frozenset(),
        num_elite_facilities=0,
        num_sui_facilities=0,
        num_houei_in_trading=0,
        total_gold_production_lines=num_gold,
    )


def generate_room_teams(
    owned_ops: list[OwnedOperator],
    facility: dict[str, Any],
    config: dict[str, Any],
    duration_hours: float = 24.0,
    max_teams: int = 240,
    syn_flags: dict[str, bool] | None = None,
    cap_window_hours: float | None = None,
) -> list[TeamCandidate]:
    """Generate starvation-free candidate teams for one room template."""
    candidates = select_candidates_for_facility(owned_ops, facility, syn_flags=syn_flags)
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

    clean_ctx = _clean_base_context(config)
    scored: list[TeamCandidate] = [
        _evaluate_team_candidate(facility, combo, clean_ctx, config, duration_hours, cap_window_hours=cap_window_hours)
        for combo in combinations(candidates, team_size)
    ]
    scored.sort(key=lambda t: (-t.primary_value, t.max_drain))

    if len(scored) <= max_teams:
        return scored

    kept: dict[frozenset[str], TeamCandidate] = {}

    def _add_with_quota(
        pool: list[TeamCandidate],
        limit: int,
        max_per_op: int,
    ) -> None:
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

    _add_with_quota(scored, limit=160, max_per_op=28)

    by_drain: dict[float, list[TeamCandidate]] = {}
    for t in scored:
        by_drain.setdefault(round(t.max_drain, 2), []).append(t)
    for bucket_teams in by_drain.values():
        _add_with_quota(bucket_teams, limit=12, max_per_op=6)

    if facility.get("product") == "F_GOLD":
        by_gold = sorted(scored, key=lambda t: (-t.gold_prod_per_hour, t.max_drain))
        _add_with_quota(by_gold, limit=25, max_per_op=10)
    elif facility["room_type"] == "TRADING":
        by_lmd_per_gold = sorted(
            scored,
            key=lambda t: (-(t.lmd_per_hour / max(t.gold_cons_per_hour, 1e-6)), -t.lmd_per_hour),
        )
        _add_with_quota(by_lmd_per_gold, limit=25, max_per_op=10)

    cross_teams = [t for t in scored if t.has_cross_room_feature]
    _add_with_quota(cross_teams, limit=25, max_per_op=8)

    tv_teams = [t for t in scored if t.has_time_varying]
    _add_with_quota(tv_teams, limit=15, max_per_op=6)

    result = list(kept.values())
    result.sort(key=lambda t: (-t.primary_value, t.max_drain))
    return result


def reevaluate_teams_for_duration(
    teams: list[TeamCandidate],
    facility: dict[str, Any],
    config: dict[str, Any],
    duration_hours: float,
    cap_window_hours: float | None = None,
    force_all: bool = False,
) -> list[TeamCandidate]:
    """Cheaply re-evaluate only time-varying teams at exact shift duration (e.g. T_A or T_B)."""
    if not force_all and not any(t.has_time_varying for t in teams):
        return teams
    clean_ctx = _clean_base_context(config)
    updated: list[TeamCandidate] = []
    for t in teams:
        if force_all or t.has_time_varying:
            updated.append(
                _evaluate_team_candidate(
                    facility, t.operators, clean_ctx, config, duration_hours, cap_window_hours=cap_window_hours
                )
            )
        else:
            updated.append(t)
    return updated


def _add_shift_cross_room_terms(
    solver: pywraplp.Solver,
    shift_tag: str,
    room_vars: dict[str, list[tuple[TeamCandidate, Any]]],
    tpl_by_key: dict[str, RoomTemplate],
    shift_weight: float,
    extra_stationed_vars: dict[str, list[Any]] | None = None,
    locked_stationed_names: frozenset[str] = frozenset(),
) -> tuple[list[Any], list[Any], list[Any]]:
    """Create exact linear indicator expressions for cross-room buffs in one shift."""
    lmd_terms: list[Any] = []
    gold_cons_terms: list[Any] = []
    exp_terms: list[Any] = []

    def _make_presence_var(name: str, matching_vars: list[Any]) -> Any | None:
        if not matching_vars:
            return None
        v = solver.BoolVar(f"{shift_tag}_pres_{name}")
        solver.Add(sum(matching_vars) >= v)
        for mv in matching_vars:
            solver.Add(v >= mv)
        return v

    extra = extra_stationed_vars or {}
    tp_keys = {k for k, tpl in tpl_by_key.items() if tpl.representative["room_type"] == "TRADING"}
    gummy_tp_vars = [x for k in tp_keys if k in room_vars for t, x in room_vars[k] if t.has_gummy]
    ines_vars = [x for pairs in room_vars.values() for t, x in pairs if t.has_ines] + list(extra.get("Ines", ()))
    w_vars = [x for pairs in room_vars.values() for t, x in pairs if t.has_w] + list(extra.get("W", ()))
    ulp_vars = [x for pairs in room_vars.values() for t, x in pairs if t.has_ulpianus] + list(extra.get("Ulpianus", ()))
    vigil_vars = [x for pairs in room_vars.values() for t, x in pairs if t.has_vigil] + list(extra.get("Vigil", ()))
    extra_gl_vars = [x for k in tp_keys if k in room_vars for t, x in room_vars[k] if t.adds_two_gold_lines]

    ines_locked = "Ines" in locked_stationed_names
    w_locked = "W" in locked_stationed_names
    ulp_locked = "Ulpianus" in locked_stationed_names
    vigil_locked = "Vigil" in locked_stationed_names

    pres_gummy = _make_presence_var("gummy", gummy_tp_vars)
    pres_ines = None if ines_locked else _make_presence_var("ines", ines_vars)
    pres_w = None if w_locked else _make_presence_var("w", w_vars)
    pres_ulp = None if ulp_locked else _make_presence_var("ulp", ulp_vars)
    pres_vigil = None if vigil_locked else _make_presence_var("vigil", vigil_vars)
    pres_extra_gl = _make_presence_var("extra_gl", extra_gl_vars)

    def _add_pair_bonus(
        tag: str,
        team_var: Any,
        pres_var: Any | None,
        lmd_delta: float = 0.0,
        gold_delta: float = 0.0,
        exp_delta: float = 0.0,
        is_locked: bool = False,
    ) -> None:
        if (not is_locked and pres_var is None) or (lmd_delta <= 0 and gold_delta <= 0 and exp_delta <= 0):
            return
        if is_locked:
            if lmd_delta > 0:
                lmd_terms.append((shift_weight * lmd_delta) * team_var)
            if gold_delta > 0:
                gold_cons_terms.append((shift_weight * gold_delta) * team_var)
            if exp_delta > 0:
                exp_terms.append((shift_weight * exp_delta) * team_var)
            return
        bv = solver.BoolVar(f"{shift_tag}_x_{tag}")
        solver.Add(bv <= team_var)
        solver.Add(bv <= pres_var)
        if lmd_delta > 0:
            lmd_terms.append((shift_weight * lmd_delta) * bv)
        if gold_delta > 0:
            gold_cons_terms.append((shift_weight * gold_delta) * bv)
        if exp_delta > 0:
            exp_terms.append((shift_weight * exp_delta) * bv)

    idx_counter = 0
    for k, pairs in room_vars.items():
        for t, x in pairs:
            idx_counter += 1
            if t.zima_gummy_delta_exp > 0:
                _add_pair_bonus(f"zima_{k}_{idx_counter}", x, pres_gummy, exp_delta=t.zima_gummy_delta_exp)
            if t.gold_line_delta_lmd > 0 or t.gold_line_delta_gold_cons > 0:
                _add_pair_bonus(
                    f"gl_{k}_{idx_counter}",
                    x,
                    pres_extra_gl,
                    lmd_delta=t.gold_line_delta_lmd,
                    gold_delta=t.gold_line_delta_gold_cons,
                )
            if t.ines_delta_lmd > 0 or t.ines_delta_gold_cons > 0:
                _add_pair_bonus(
                    f"ines_{k}_{idx_counter}",
                    x,
                    pres_ines,
                    lmd_delta=t.ines_delta_lmd,
                    gold_delta=t.ines_delta_gold_cons,
                    is_locked=ines_locked,
                )
            if t.w_delta_lmd > 0 or t.w_delta_gold_cons > 0:
                _add_pair_bonus(
                    f"w_{k}_{idx_counter}",
                    x,
                    pres_w,
                    lmd_delta=t.w_delta_lmd,
                    gold_delta=t.w_delta_gold_cons,
                    is_locked=w_locked,
                )
            if t.ulpianus_delta_lmd > 0 or t.ulpianus_delta_gold_cons > 0:
                _add_pair_bonus(
                    f"ulp_{k}_{idx_counter}",
                    x,
                    pres_ulp,
                    lmd_delta=t.ulpianus_delta_lmd,
                    gold_delta=t.ulpianus_delta_gold_cons,
                    is_locked=ulp_locked,
                )
            if t.vigil_delta_lmd > 0 or t.vigil_delta_gold_cons > 0:
                _add_pair_bonus(
                    f"vigil_{k}_{idx_counter}",
                    x,
                    pres_vigil,
                    lmd_delta=t.vigil_delta_lmd,
                    gold_delta=t.vigil_delta_gold_cons,
                    is_locked=vigil_locked,
                )

    return lmd_terms, gold_cons_terms, exp_terms


def _create_milp_solver() -> pywraplp.Solver:
    for name in ("SCIP", "CBC", "HIGHS"):
        solver = pywraplp.Solver.CreateSolver(name)
        if solver is not None:
            return solver
    raise RuntimeError("No OR-Tools MILP solver backend (SCIP, CBC, HIGHS) is available.")


def _solve_milp_model(
    templates: list[RoomTemplate],
    teams_a_by_tpl: dict[str, list[TeamCandidate]],
    teams_b_by_tpl: dict[str, list[TeamCandidate]],
    w_a: float,
    w_b: float,
    config: dict[str, Any],
    gold_mode: str,
    forbidden_a: frozenset[str] = frozenset(),
    solve_a: bool = True,
    solve_b: bool = True,
    time_limit_ms: int = 5000,
) -> tuple[dict[str, tuple[OwnedOperator, ...]], dict[str, tuple[OwnedOperator, ...]]] | None:
    """Solve single-shift or joint two-shift exact MILP set-packing model."""
    tpl_by_key = {t.key: t for t in templates}
    all_fids = [fid for tpl in templates for fid in tpl.facility_ids]

    def _build_and_solve(ratio_override: float | None = None) -> tuple[
        dict[str, tuple[OwnedOperator, ...]],
        dict[str, tuple[OwnedOperator, ...]],
        float,
        float,
        float,
    ] | None:
        solver = _create_milp_solver()
        solver.SetTimeLimit(time_limit_ms)

        vars_a: dict[str, list[tuple[TeamCandidate, Any]]] = {}
        vars_b: dict[str, list[tuple[TeamCandidate, Any]]] = {}
        op_usage: dict[str, list[Any]] = {}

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

        for usage_vars in op_usage.values():
            if len(usage_vars) > 1:
                solver.Add(sum(usage_vars) <= 1)

        lmd_terms: list[Any] = []
        gold_prod_terms: list[Any] = []
        gold_lmd_eq_terms: list[Any] = []
        gold_cons_terms: list[Any] = []
        exp_terms: list[Any] = []

        for shift_tag, rvars, sw in (("a", vars_a, w_a), ("b", vars_b, w_b)):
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

            x_lmd, x_gcons, x_exp = _add_shift_cross_room_terms(solver, shift_tag, rvars, tpl_by_key, sw)
            lmd_terms.extend(x_lmd)
            gold_cons_terms.extend(x_gcons)
            exp_terms.extend(x_exp)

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
                w_gold * (eff_lmd + 0.05 * lmd_per_gold * surplus_gold) + w_exp * exp_expr
            )
        else:
            solver.Maximize(w_tr * lmd_expr + w_gold * g_lmd_eq_expr + w_exp * exp_expr)

        status = solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            return None

        out_a: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}
        out_b: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}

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

        lmd_val = float(lmd_expr.solution_value()) if hasattr(lmd_expr, "solution_value") else float(lmd_expr)
        gp_val = float(g_prod_expr.solution_value()) if hasattr(g_prod_expr, "solution_value") else float(g_prod_expr)
        gc_val = float(g_cons_expr.solution_value()) if hasattr(g_cons_expr, "solution_value") else float(g_cons_expr)
        return out_a, out_b, lmd_val, gp_val, gc_val

    res = _build_and_solve(ratio_override=None)
    if res is None:
        return None
    out_a, out_b, lmd_val, gp_val, gc_val = res

    if gold_mode == "balanced" and solve_a and solve_b and gc_val > gp_val + 1e-6 and gc_val > 1e-6:
        res2 = _build_and_solve(ratio_override=lmd_val / gc_val)
        if res2 is not None:
            out_a, out_b = res2[0], res2[1]

    return out_a, out_b


def _fill_partial_rooms(
    assignments: dict[str, tuple[OwnedOperator, ...]],
    facilities: list[dict[str, Any]],
    available_ops: list[OwnedOperator],
    used_ids: set[str],
) -> dict[str, tuple[OwnedOperator, ...]]:
    """Fill any under-capacity rooms if unused operators remain (small roster fallback)."""
    out = dict(assignments)
    remaining = [op for op in available_ops if op.char_id not in used_ids]
    for fac in facilities:
        fid = fac["id"]
        cap = int(fac["max_operators"])
        cur = list(out.get(fid, ()))
        while len(cur) < cap and remaining:
            op = remaining.pop(0)
            cur.append(op)
            used_ids.add(op.char_id)
        out[fid] = tuple(cur)
    return out


def optimize_two_shifts(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    mode: str = "cycle_avg",
    gold_mode: str = "uncapped",
    focus: str = "parity",
) -> TwoShiftEvaluation:
    """Find provably optimal Shift A and Shift B assignments across all 7 stations using MILP.

    Modes:
      - 'cycle_avg': Jointly optimizes Shift A and Shift B to maximize full cycle output/hr.
      - 'greedy_shift_a': Maximizes Shift A instantaneous output first, then optimizes Shift B.
    Focus presets:
      - 'parity': Balanced 1:1 weighting between Gold LMD-equiv and EXP.
      - 'gold': Prioritizes Pure Gold production over EXP (4:1).
      - 'exp': Prioritizes Battle Record (EXP) production over Pure Gold (4:1).
    """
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
    syn_flags = _collect_roster_synergy_flags(owned_ops)

    max_morale = float(effective_config["morale"]["max_morale"])
    dorm_rec = float(effective_config["morale"]["dorm_recovery_per_hour"])
    t_b = max_morale / dorm_rec

    # Generate teams ONCE per unique room template at 24h (cap window 12h), then cheaply re-evaluate
    teams_base = {
        tpl.key: generate_room_teams(
            owned_ops,
            tpl.representative,
            effective_config,
            duration_hours=24.0,
            syn_flags=syn_flags,
            cap_window_hours=12.0,
        )
        for tpl in templates
    }
    cap_b = min(t_b, 12.0)
    teams_b_all = {
        tpl.key: reevaluate_teams_for_duration(
            teams_base[tpl.key],
            tpl.representative,
            effective_config,
            t_b,
            cap_window_hours=cap_b,
            force_all=(abs(cap_b - 12.0) > 1e-6),
        )
        for tpl in templates
    }

    if mode == "greedy_shift_a":
        solved_a = _solve_milp_model(
            templates,
            teams_base,
            teams_b_all,
            w_a=1.0,
            w_b=0.0,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=False,
        )
        shift_a = solved_a[0] if solved_a else {f["id"]: () for f in facilities_ordered}
        used_a = {op.char_id for ops in shift_a.values() for op in ops}
        shift_a = _fill_partial_rooms(shift_a, facilities_ordered, owned_ops, used_a)

        init_eval = evaluate_two_shift_schedule(
            shift_a, {f["id"]: () for f in facilities_ordered}, effective_config, gold_mode
        )
        max_b_drain = min(max_morale / t_b, (dorm_rec * init_eval.shift_a_hours) / t_b)
        teams_b_feasible = {
            k: [t for t in opts if t.max_drain <= max_b_drain + 1e-6]
            for k, opts in teams_b_all.items()
        }
        solved_b = _solve_milp_model(
            templates,
            teams_base,
            teams_b_feasible,
            w_a=0.0,
            w_b=1.0,
            config=effective_config,
            gold_mode=gold_mode,
            forbidden_a=frozenset(used_a),
            solve_a=False,
            solve_b=True,
        )
        shift_b = solved_b[1] if solved_b else {f["id"]: () for f in facilities_ordered}
        used_all = set(used_a) | {op.char_id for ops in shift_b.values() for op in ops}
        shift_b = _fill_partial_rooms(shift_b, facilities_ordered, owned_ops, used_all)
        return evaluate_two_shift_schedule(shift_a, shift_b, effective_config, gold_mode=gold_mode)

    # cycle_avg mode: sweep attainable Shift A drain caps, solving Shift A + B jointly via MILP
    raw_caps = sorted({
        round(t.max_drain, 2)
        for opts in teams_base.values()
        for t in opts
        if t.max_drain > 0
    })
    min_viable_cap = max(
        (min((round(t.max_drain, 2) for t in opts if t.max_drain > 0), default=0.90) for opts in teams_base.values()),
        default=0.90,
    )
    drain_caps = [d for d in raw_caps if d >= min_viable_cap - 1e-6]
    if not drain_caps:
        drain_caps = [1.0]

    best_eval: TwoShiftEvaluation | None = None

    for d_cap in drain_caps:
        t_a = max_morale / d_cap
        w_a = t_a / (t_a + t_b)
        w_b = t_b / (t_a + t_b)
        max_b_drain = min(max_morale / t_b, (dorm_rec * t_a) / t_b)

        teams_a_cap = {}
        teams_b_cap = {}
        feasible_cap = True

        for tpl in templates:
            k = tpl.key
            opts_a = [t for t in teams_base[k] if t.max_drain <= d_cap + 1e-6]
            cap_a = min(t_a, 12.0)
            if abs(t_a - 24.0) > 0.5 or abs(cap_a - 12.0) > 1e-6:
                opts_a = reevaluate_teams_for_duration(
                    opts_a,
                    tpl.representative,
                    effective_config,
                    t_a,
                    cap_window_hours=cap_a,
                    force_all=(abs(cap_a - 12.0) > 1e-6),
                )
            opts_b = [t for t in teams_b_all[k] if t.max_drain <= max_b_drain + 1e-6]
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
        )
        if solved is None:
            continue

        shift_a, shift_b = solved
        used_a = {op.char_id for ops in shift_a.values() for op in ops}
        shift_a = _fill_partial_rooms(shift_a, facilities_ordered, owned_ops, used_a)
        used_all = set(used_a) | {op.char_id for ops in shift_b.values() for op in ops}
        shift_b = _fill_partial_rooms(shift_b, facilities_ordered, owned_ops, used_all)

        ev = evaluate_two_shift_schedule(shift_a, shift_b, effective_config, gold_mode=gold_mode)
        if not ev.steady_state_feasible:
            continue
        if best_eval is None or ev.objective_per_hour > best_eval.objective_per_hour + 1e-6:
            best_eval = ev

    if best_eval is None:
        empty = {f["id"]: () for f in facilities_ordered}
        return evaluate_two_shift_schedule(empty, empty, effective_config, gold_mode=gold_mode)

    return best_eval
