"""Two-shift (Shift A / Shift B) exact MILP optimizer for Simplex Island."""

from __future__ import annotations

from dataclasses import dataclass, replace
import datetime
from itertools import combinations
import math
from typing import Any

from ortools.linear_solver import pywraplp

try:
    from ortools.math_opt.python import mathopt
    _HAS_MATH_OPT = True
except ImportError:
    mathopt = None
    _HAS_MATH_OPT = False

from src.evaluator import (
    EXCESS_TP_LMD_TIEBREAK,
    RoomEvaluation,
    TwoShiftEvaluation,
    evaluate_factory,
    evaluate_trading_post,
    evaluate_two_shift_schedule,
    uses_balanced_gold,
)
from src.roster import OwnedOperator
from src.skills import (
    BaseContext,
    DURIN_OPERATOR_NAMES,
    HOUEI_HUNTING_SQUAD_NAMES,
    ROOM_DRAIN_MODS,
    RosterPartnerRequirements,
    SELF_DRAIN_MODS,
    TRADING_TIME_VARYING_BUFF_IDS,
    collect_roster_partner_requirements,
    skill_applies_to_product,
)


def _kirara_extra_gold_lines(skill_ids: set[str], num_gold_factories: int) -> int:
    """Return extra Pure Gold production lines granted by Kirara based on actual Gold Factories."""
    if "trade_ord_line_gold[010]" in skill_ids:
        return (num_gold_factories // 2) * 2
    if "trade_ord_line_gold[000]" in skill_ids:
        return (num_gold_factories // 4) * 2
    return 0

SPECIAL_BUFF_PREFIXES: tuple[str, ...] = (
    "trade_ord_law",
    "trade_ord_against",
    "trade_ord_long",
    "trade_ord_closure",
    "trade_ord_pepe",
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
    "trade_ord_line_durin",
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
    adds_gold_lines: int = 0
    zima_gummy_delta_exp: float = 0.0
    gold_line_delta_lmd: float = 0.0
    gold_line_delta_gold_cons: float = 0.0
    gold_line_4_delta_lmd: float = 0.0
    gold_line_4_delta_gold_cons: float = 0.0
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
    other_room_skill_count: int = 0

    def with_max_drain(self, max_drain: float) -> TeamCandidate:
        obj = object.__new__(TeamCandidate)
        d = self.__dict__.copy()
        d["max_drain"] = max_drain
        obj.__dict__.update(d)
        return obj

    @property
    def adds_two_gold_lines(self) -> bool:
        return self.adds_gold_lines > 0

    @property
    def has_cross_room_feature(self) -> bool:
        return (
            self.has_gummy
            or self.has_ines
            or self.has_w
            or self.has_ulpianus
            or self.has_vigil
            or self.adds_gold_lines > 0
            or self.zima_gummy_delta_exp > 1e-9
            or self.gold_line_delta_lmd > 1e-9
            or self.gold_line_4_delta_lmd > 1e-9
            or self.ines_delta_lmd > 1e-9
            or self.w_delta_lmd > 1e-9
            or self.ulpianus_delta_lmd > 1e-9
            or self.vigil_delta_lmd > 1e-9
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


def _is_special_operator(
    op: OwnedOperator,
    room_type: str,
    product: str,
    partner_reqs: RosterPartnerRequirements,
) -> bool:
    if partner_reqs.matches_operator(op, room_type, product):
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
    partner_reqs: RosterPartnerRequirements | None = None,
) -> list[OwnedOperator]:
    """Select all active special/synergy operators plus top pure-scalar operators for a facility."""
    if partner_reqs is None:
        partner_reqs = collect_roster_partner_requirements(owned_ops)

    room_type = facility["room_type"]
    product = facility.get("product", "LMD")

    specials: list[OwnedOperator] = []
    single_scalars: list[tuple[float, OwnedOperator]] = []
    universal_scalars: list[tuple[float, OwnedOperator]] = []
    fillers: list[OwnedOperator] = []

    for op in owned_ops:
        if _is_special_operator(op, room_type, product, partner_reqs):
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
    combo_elite_facs = 1 if any(op.group_id == "elite" for op in combo) else 0
    combo_sui_facs = 1 if any(op.group_id == "sui" for op in combo) else 0
    combo_houei_tp = (
        sum(1 for op in combo if op.name in HOUEI_HUNTING_SQUAD_NAMES)
        if room_type == "TRADING"
        else 0
    )
    local_gold_lines = base_ctx.total_gold_production_lines
    adds_gold_lines = 0
    skill_ids_tr: set[str] = set()
    if room_type == "TRADING":
        skill_ids_tr = {sk.buff_id for op in combo for sk in op.trading_skills}
        combo_durin = sum(1 for op in combo if op.name in DURIN_OPERATOR_NAMES)
        durin_gold_lines = min(4, combo_durin) if "trade_ord_line_durin[010]" in skill_ids_tr else 0
        adds_gold_lines = _kirara_extra_gold_lines(skill_ids_tr, base_ctx.num_gold_factories)
        local_gold_lines = base_ctx.total_gold_production_lines + durin_gold_lines + adds_gold_lines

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

    zima_gummy_delta_exp = 0.0
    gold_line_delta_lmd = 0.0
    gold_line_delta_gold = 0.0
    gold_line_4_delta_lmd = 0.0
    gold_line_4_delta_gold = 0.0
    ines_delta_lmd = 0.0
    ines_delta_gold = 0.0
    w_delta_lmd = 0.0
    w_delta_gold = 0.0
    ulpianus_delta_lmd = 0.0
    ulpianus_delta_gold = 0.0
    vigil_delta_lmd = 0.0
    vigil_delta_gold = 0.0

    def _clean_delta(val: float) -> float:
        return val if val > 1e-9 else 0.0

    if room_type == "TRADING":
        skill_ids = skill_ids_tr
        if (
            adds_gold_lines == 0
            and skill_ids & {"trade_ord_spd&gold[000]", "trade_ord_spd&gold[010]", "trade_ord_spd&gold[100]"}
        ):
            def _gold_line_delta(extra_lines: int) -> tuple[float, float]:
                ctx_gl = replace(local_ctx, total_gold_production_lines=local_ctx.total_gold_production_lines + extra_lines)
                ev_gl = evaluate_trading_post(
                    facility, combo, ctx_gl, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
                )
                return (
                    _clean_delta(ev_gl.lmd_per_hour - ev.lmd_per_hour),
                    _clean_delta(ev_gl.gold_consumed_per_hour - ev.gold_consumed_per_hour),
                )

            if base_ctx.num_gold_factories >= 2:
                gold_line_delta_lmd, gold_line_delta_gold = _gold_line_delta(2)
            if base_ctx.num_gold_factories >= 4:
                gold_line_4_delta_lmd, gold_line_4_delta_gold = _gold_line_delta(4)

        def _partner_delta(partner_set: frozenset[str]) -> tuple[float, float]:
            ctx_p = replace(local_ctx, stationed_names=local_ctx.stationed_names | partner_set)
            ev_p = evaluate_trading_post(
                facility, combo, ctx_p, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
            )
            return (
                _clean_delta(ev_p.lmd_per_hour - ev.lmd_per_hour),
                _clean_delta(ev_p.gold_consumed_per_hour - ev.gold_consumed_per_hour),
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
            ctx_g = replace(local_ctx, trading_post_names=frozenset({"Gummy"}))
            ev_g = evaluate_factory(
                facility, combo, ctx_g, config, duration_hours=duration_hours, cap_window_hours=cap_window_hours
            )
            zima_gummy_delta_exp = _clean_delta(ev_g.exp_per_hour - ev.exp_per_hour)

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
        adds_gold_lines=adds_gold_lines,
        zima_gummy_delta_exp=zima_gummy_delta_exp,
        gold_line_delta_lmd=gold_line_delta_lmd,
        gold_line_delta_gold_cons=gold_line_delta_gold,
        gold_line_4_delta_lmd=gold_line_4_delta_lmd,
        gold_line_4_delta_gold_cons=gold_line_4_delta_gold,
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
    partner_reqs: RosterPartnerRequirements | None = None,
    cap_window_hours: float | None = None,
) -> list[TeamCandidate]:
    """Generate starvation-free candidate teams for one room template."""
    candidates = select_candidates_for_facility(owned_ops, facility, partner_reqs=partner_reqs)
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
    # Efficiency-immune Trading operators (e.g. Pepe) produce full output solo and save teammate + Dorm slots
    if facility["room_type"] == "TRADING" and team_size > 1:
        for op in candidates:
            if any(sk.buff_id == "trade_ord_pepe[000]" for sk in op.trading_skills):
                scored.append(
                    _evaluate_team_candidate(
                        facility, (op,), clean_ctx, config, duration_hours, cap_window_hours=cap_window_hours
                    )
                )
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
        lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
        zero_gold = sorted(
            (t for t in scored if t.gold_cons_per_hour <= 1e-9 and t.lmd_per_hour > 1e-9),
            key=lambda t: (len(t.operators), t.max_drain, -t.lmd_per_hour),
        )
        _add_with_quota(zero_gold, limit=8, max_per_op=4)

        by_premium = sorted(
            (
                t
                for t in scored
                if t.gold_cons_per_hour > 1e-9 and (t.lmd_per_hour - lmd_per_gold * t.gold_cons_per_hour) > 1e-6
            ),
            key=lambda t: (
                -(t.lmd_per_hour - lmd_per_gold * t.gold_cons_per_hour),
                -t.lmd_per_hour,
                t.max_drain,
            ),
        )
        _add_with_quota(by_premium, limit=24, max_per_op=8)

        by_ratio = sorted(
            (
                t
                for t in scored
                if t.gold_cons_per_hour > 1e-9 and (t.lmd_per_hour / t.gold_cons_per_hour) > lmd_per_gold + 1.0
            ),
            key=lambda t: (-round(t.lmd_per_hour / t.gold_cons_per_hour, 1), -t.lmd_per_hour, t.max_drain),
        )
        _add_with_quota(by_ratio, limit=12, max_per_op=4)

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


class BalancedGoldAccumulator:
    """Collects paired `(var, lmd_coeff, gcons_coeff)` TP streams for exact single-pass balanced-Gold LP."""

    def __init__(self, lmd_per_gold: float) -> None:
        self.lmd_per_gold = float(lmd_per_gold)
        self.lmd_terms: list[Any] = []
        self.gold_cons_terms: list[Any] = []
        self.free_lmd_terms: list[Any] = []
        self.premium_streams: list[tuple[Any, float, float]] = []

    def add_stream(self, var: Any, lmd_coeff: float, gcons_coeff: float) -> None:
        if lmd_coeff <= 1e-9 and gcons_coeff <= 1e-9:
            return
        if lmd_coeff > 1e-9:
            self.lmd_terms.append(lmd_coeff * var)
        if gcons_coeff > 1e-9:
            self.gold_cons_terms.append(gcons_coeff * var)
            prem = lmd_coeff - self.lmd_per_gold * gcons_coeff
            if prem > 1e-6:
                self.premium_streams.append((var, gcons_coeff, prem))
        elif lmd_coeff > 1e-9:
            # Zero-Gold order stream (e.g. Pepe): unconditionally realized even in Gold deficit
            self.free_lmd_terms.append(lmd_coeff * var)

    def build_objective_expr(
        self,
        solver: Any,
        g_prod_expr: Any,
        w_gold: float,
    ) -> Any:
        """Build exact single-pass linear balanced-Gold objective (0 extra binaries, 0 Big-M)."""
        lmd_expr = solver.Sum(self.lmd_terms) if self.lmd_terms else 0.0
        g_cons_expr = solver.Sum(self.gold_cons_terms) if self.gold_cons_terms else 0.0
        free_lmd_expr = solver.Sum(self.free_lmd_terms) if self.free_lmd_terms else 0.0

        gold_sold = solver.NumVar(0.0, solver.infinity(), "gold_sold")
        solver.Add(gold_sold <= g_prod_expr)
        solver.Add(gold_sold <= g_cons_expr)

        prem_used_terms: list[Any] = []
        prem_gold_terms: list[Any] = []
        for idx, (var, g_c, p_c) in enumerate(self.premium_streams):
            if hasattr(var, "upper_bound"):
                ub = float(var.upper_bound)
            elif hasattr(var, "ub"):
                ub = float(var.ub())
            else:
                ub = 1.0
            u = solver.NumVar(0.0, ub, f"prem_u_{idx}")
            solver.Add(u <= var)
            prem_gold_terms.append(g_c * u)
            prem_used_terms.append(p_c * u)

        if prem_gold_terms:
            solver.Add(solver.Sum(prem_gold_terms) <= gold_sold)

        prem_used_expr = solver.Sum(prem_used_terms) if prem_used_terms else 0.0
        eff_lmd = free_lmd_expr + self.lmd_per_gold * gold_sold + prem_used_expr
        surplus_gold = g_prod_expr - gold_sold

        return w_gold * (
            (1.0 - EXCESS_TP_LMD_TIEBREAK) * eff_lmd
            + EXCESS_TP_LMD_TIEBREAK * lmd_expr
            + 0.05 * self.lmd_per_gold * surplus_gold
        )


def _add_shift_cross_room_terms(
    solver: Any,
    shift_tag: str,
    room_vars: dict[str, list[tuple[TeamCandidate, Any]]],
    tpl_by_key: dict[str, RoomTemplate],
    shift_weight: float,
    extra_stationed_vars: dict[str, list[Any]] | None = None,
    locked_stationed_names: frozenset[str] = frozenset(),
    gold_acc: BalancedGoldAccumulator | None = None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Create exact linear indicator expressions for cross-room buffs in one shift."""
    lmd_terms: list[Any] = []
    gold_cons_terms: list[Any] = []
    exp_terms: list[Any] = []

    def _make_presence_var(name: str, matching_vars: list[Any]) -> Any | None:
        if not matching_vars:
            return None
        v = solver.BoolVar(f"{shift_tag}_pres_{name}")
        solver.Add(solver.Sum(matching_vars) >= v)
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
    extra_gl_2_vars = [x for k in tp_keys if k in room_vars for t, x in room_vars[k] if t.adds_gold_lines == 2]
    extra_gl_4_vars = [x for k in tp_keys if k in room_vars for t, x in room_vars[k] if t.adds_gold_lines == 4]

    ines_locked = "Ines" in locked_stationed_names
    w_locked = "W" in locked_stationed_names
    ulp_locked = "Ulpianus" in locked_stationed_names
    vigil_locked = "Vigil" in locked_stationed_names

    pres_gummy = _make_presence_var("gummy", gummy_tp_vars)
    pres_ines = None if ines_locked else _make_presence_var("ines", ines_vars)
    pres_w = None if w_locked else _make_presence_var("w", w_vars)
    pres_ulp = None if ulp_locked else _make_presence_var("ulp", ulp_vars)
    pres_vigil = None if vigil_locked else _make_presence_var("vigil", vigil_vars)
    pres_extra_gl_2 = _make_presence_var("extra_gl2", extra_gl_2_vars)
    pres_extra_gl_4 = _make_presence_var("extra_gl4", extra_gl_4_vars)

    def _add_pair_bonus(
        tag: str,
        team_var: Any,
        pres_var: Any | None,
        lmd_delta: float = 0.0,
        gold_delta: float = 0.0,
        exp_delta: float = 0.0,
        is_locked: bool = False,
    ) -> None:
        if (not is_locked and pres_var is None) or (lmd_delta <= 1e-9 and gold_delta <= 1e-9 and exp_delta <= 1e-9):
            return
        if is_locked:
            if gold_acc is not None and (lmd_delta > 1e-9 or gold_delta > 1e-9):
                gold_acc.add_stream(team_var, shift_weight * lmd_delta, shift_weight * gold_delta)
            else:
                if lmd_delta > 1e-9:
                    lmd_terms.append((shift_weight * lmd_delta) * team_var)
                if gold_delta > 1e-9:
                    gold_cons_terms.append((shift_weight * gold_delta) * team_var)
            if exp_delta > 1e-9:
                exp_terms.append((shift_weight * exp_delta) * team_var)
            return
        bv = solver.NumVar(0.0, 1.0, f"{shift_tag}_x_{tag}")
        solver.Add(bv <= team_var)
        solver.Add(bv <= pres_var)
        if gold_delta > 1e-9:
            solver.Add(bv >= team_var + pres_var - 1.0)
        if gold_acc is not None and (lmd_delta > 1e-9 or gold_delta > 1e-9):
            gold_acc.add_stream(bv, shift_weight * lmd_delta, shift_weight * gold_delta)
        else:
            if lmd_delta > 1e-9:
                lmd_terms.append((shift_weight * lmd_delta) * bv)
            if gold_delta > 1e-9:
                gold_cons_terms.append((shift_weight * gold_delta) * bv)
        if exp_delta > 1e-9:
            exp_terms.append((shift_weight * exp_delta) * bv)

    idx_counter = 0
    for k, pairs in room_vars.items():
        for t, x in pairs:
            idx_counter += 1
            if t.zima_gummy_delta_exp > 1e-9:
                _add_pair_bonus(f"zima_{k}_{idx_counter}", x, pres_gummy, exp_delta=t.zima_gummy_delta_exp)
            if t.gold_line_delta_lmd > 1e-9 or t.gold_line_delta_gold_cons > 1e-9:
                _add_pair_bonus(
                    f"gl2_{k}_{idx_counter}",
                    x,
                    pres_extra_gl_2,
                    lmd_delta=t.gold_line_delta_lmd,
                    gold_delta=t.gold_line_delta_gold_cons,
                )
            if t.gold_line_4_delta_lmd > 1e-9 or t.gold_line_4_delta_gold_cons > 1e-9:
                _add_pair_bonus(
                    f"gl4_{k}_{idx_counter}",
                    x,
                    pres_extra_gl_4,
                    lmd_delta=t.gold_line_4_delta_lmd,
                    gold_delta=t.gold_line_4_delta_gold_cons,
                )
            if t.ines_delta_lmd > 1e-9 or t.ines_delta_gold_cons > 1e-9:
                _add_pair_bonus(
                    f"ines_{k}_{idx_counter}",
                    x,
                    pres_ines,
                    lmd_delta=t.ines_delta_lmd,
                    gold_delta=t.ines_delta_gold_cons,
                    is_locked=ines_locked,
                )
            if t.w_delta_lmd > 1e-9 or t.w_delta_gold_cons > 1e-9:
                _add_pair_bonus(
                    f"w_{k}_{idx_counter}",
                    x,
                    pres_w,
                    lmd_delta=t.w_delta_lmd,
                    gold_delta=t.w_delta_gold_cons,
                    is_locked=w_locked,
                )
            if t.ulpianus_delta_lmd > 1e-9 or t.ulpianus_delta_gold_cons > 1e-9:
                _add_pair_bonus(
                    f"ulp_{k}_{idx_counter}",
                    x,
                    pres_ulp,
                    lmd_delta=t.ulpianus_delta_lmd,
                    gold_delta=t.ulpianus_delta_gold_cons,
                    is_locked=ulp_locked,
                )
            if t.vigil_delta_lmd > 1e-9 or t.vigil_delta_gold_cons > 1e-9:
                _add_pair_bonus(
                    f"vigil_{k}_{idx_counter}",
                    x,
                    pres_vigil,
                    lmd_delta=t.vigil_delta_lmd,
                    gold_delta=t.vigil_delta_gold_cons,
                    is_locked=vigil_locked,
                )

    return lmd_terms, gold_cons_terms, exp_terms


def _add_standalone_faction_terms(
    solver: pywraplp.Solver,
    shift_tag: str,
    rvars: dict[str, list[tuple[TeamCandidate, Any]]],
    tpl_by_key: dict[str, RoomTemplate],
    config: dict[str, Any],
    shift_hours: float,
    sw: float,
    cap_window_hours: float | None = None,
    gold_acc: BalancedGoldAccumulator | None = None,
) -> tuple[list[Any], list[Any]]:
    """Couple cross-room Elite/Sui/Houei/Durin/Pozëmka/Tuye synergies for standalone TP+Factory MILP."""
    lmd_terms: list[Any] = []
    gold_cons_terms: list[Any] = []

    need_elite = False
    need_sui = False
    need_houei = False
    need_poz_or_tuye = False
    for k, pairs in rvars.items():
        if tpl_by_key[k].representative["room_type"] != "TRADING":
            continue
        for tc, _ in pairs:
            for op in tc.operators:
                for sk in op.trading_skills:
                    bid = sk.buff_id
                    if bid == "trade_ord_spd&tag[010]":
                        need_elite = True
                    elif bid == "trade_ord_spd&tag[020]":
                        need_sui = True
                    elif bid == "trade_ord_spd&limit_tag[000]":
                        need_houei = True
                    elif bid in ("trade_ord_line_durin[010]", "trade_ord_spd&gold[000]", "trade_ord_spd&gold[010]"):
                        need_poz_or_tuye = True

    if not (need_elite or need_sui or need_houei or need_poz_or_tuye):
        return lmd_terms, gold_cons_terms

    elite_room_vars: list[Any] = []
    sui_room_vars: list[Any] = []
    houei_tp_terms: list[Any] = []
    durin_terms: list[Any] = []
    poz_tp_vars: list[Any] = []
    elite_upper = 0
    sui_upper = 0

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
            if need_houei and rt == "TRADING":
                c_h = sum(1 for op in tc.operators if op.name in HOUEI_HUNTING_SQUAD_NAMES)
                if c_h > 0:
                    houei_tp_terms.append(c_h * x)
            if need_poz_or_tuye:
                c_du = sum(1 for op in tc.operators if op.name in DURIN_OPERATOR_NAMES)
                if c_du > 0:
                    durin_terms.append(c_du * x)
                if rt == "TRADING" and any(
                    sk.buff_id == "trade_ord_line_durin[010]"
                    for op in tc.operators
                    for sk in op.trading_skills
                ):
                    poz_tp_vars.append(x)
        if k_has_el:
            elite_upper += tpl.required_count
        if k_has_sui:
            sui_upper += tpl.required_count

    s_elite = solver.Sum(elite_room_vars) if elite_room_vars else None
    s_sui = solver.Sum(sui_room_vars) if sui_room_vars else None
    s_houei_tp = solver.Sum(houei_tp_terms) if houei_tp_terms else None

    d_lines_var: Any | None = None
    if poz_tp_vars:
        pres_poz = solver.NumVar(0.0, 1.0, f"{shift_tag}_st_pres_poz")
        solver.Add(pres_poz == solver.Sum(poz_tp_vars))
        total_durin = solver.Sum(durin_terms) if durin_terms else 0.0
        d_lines_var = solver.IntVar(0, 4, f"{shift_tag}_st_durin_lines")
        solver.Add(d_lines_var <= 4 * pres_poz)
        solver.Add(d_lines_var <= total_durin)

    clean_ctx = _clean_base_context(config)
    bal_gold = uses_balanced_gold(config)
    z_idx = 0

    def _emit_tp(var: Any, dlmd: float, dgc: float) -> None:
        if gold_acc is not None:
            gold_acc.add_stream(var, sw * dlmd, sw * dgc)
        else:
            if dlmd > 1e-9:
                lmd_terms.append((sw * dlmd) * var)
            if dgc > 1e-9:
                gold_cons_terms.append((sw * dgc) * var)

    for k, pairs in rvars.items():
        facility = tpl_by_key[k].representative
        if facility["room_type"] != "TRADING":
            continue
        for tc, x in pairs:
            t_bids = {sk.buff_id for op in tc.operators for sk in op.trading_skills}
            has_mantra = s_elite is not None and "trade_ord_spd&tag[010]" in t_bids
            has_tarax = s_sui is not None and "trade_ord_spd&tag[020]" in t_bids
            has_houei = s_houei_tp is not None and "trade_ord_spd&limit_tag[000]" in t_bids
            has_poz_line = d_lines_var is not None and "trade_ord_line_durin[010]" in t_bids
            has_tuye_e2 = d_lines_var is not None and "trade_ord_spd&gold[010]" in t_bids
            has_tuye_e0 = d_lines_var is not None and "trade_ord_spd&gold[000]" in t_bids
            if not (has_mantra or has_tarax or has_houei or has_poz_line or has_tuye_e2 or has_tuye_e0):
                continue

            combo_names = frozenset(op.name for op in tc.operators)
            self_el = 1 if any(op.group_id == "elite" for op in tc.operators) else 0
            self_sui = 1 if any(op.group_id == "sui" for op in tc.operators) else 0
            self_h = sum(1 for op in tc.operators if op.name in HOUEI_HUNTING_SQUAD_NAMES)
            self_du = sum(1 for op in tc.operators if op.name in DURIN_OPERATOR_NAMES)
            durin_gl = min(4, self_du) if "trade_ord_line_durin[010]" in t_bids else 0
            kirara_gl = _kirara_extra_gold_lines(t_bids, clean_ctx.num_gold_factories)
            local_ctx = BaseContext(
                num_trading_posts=clean_ctx.num_trading_posts,
                num_gold_factories=clean_ctx.num_gold_factories,
                num_recipe_types=clean_ctx.num_recipe_types,
                stationed_names=combo_names,
                trading_post_names=combo_names,
                num_elite_facilities=self_el,
                num_sui_facilities=self_sui,
                num_houei_in_trading=self_h,
                total_gold_production_lines=clean_ctx.total_gold_production_lines + durin_gl + kirara_gl,
                avg_orders_queued=clean_ctx.avg_orders_queued,
            )
            ev0 = evaluate_trading_post(
                facility, tc.operators, local_ctx, config, duration_hours=shift_hours, cap_window_hours=cap_window_hours
            )

            if has_mantra and s_elite is not None:
                rem = max(0, 10 - self_el)
                if rem > 0:
                    ev1 = evaluate_trading_post(
                        facility,
                        tc.operators,
                        replace(local_ctx, num_elite_facilities=self_el + 1),
                        config,
                        duration_hours=shift_hours,
                        cap_window_hours=cap_window_hours,
                    )
                    dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                    dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                    if dlmd > 1e-6:
                        z_idx += 1
                        z = solver.NumVar(0.0, float(rem), f"{shift_tag}_st_el_{k}_{z_idx}")
                        solver.Add(z <= float(rem) * x)
                        other_el = s_elite - (float(self_el) * x if self_el else 0.0)
                        solver.Add(z <= other_el)
                        if bal_gold and dgc > 1e-6 and elite_upper <= rem:
                            solver.Add(z >= other_el - float(elite_upper) * (1.0 - x))
                        _emit_tp(z, dlmd, dgc)

            if has_tarax and s_sui is not None:
                rem = max(0, 5 - self_sui)
                if rem > 0:
                    ev1 = evaluate_trading_post(
                        facility,
                        tc.operators,
                        replace(local_ctx, num_sui_facilities=self_sui + 1),
                        config,
                        duration_hours=shift_hours,
                        cap_window_hours=cap_window_hours,
                    )
                    dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                    dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                    if dlmd > 1e-6:
                        z_idx += 1
                        z = solver.NumVar(0.0, float(rem), f"{shift_tag}_st_su_{k}_{z_idx}")
                        solver.Add(z <= float(rem) * x)
                        other_sui = s_sui - (float(self_sui) * x if self_sui else 0.0)
                        solver.Add(z <= other_sui)
                        if bal_gold and dgc > 1e-6 and sui_upper <= rem:
                            solver.Add(z >= other_sui - float(sui_upper) * (1.0 - x))
                        _emit_tp(z, dlmd, dgc)

            if has_houei and s_houei_tp is not None:
                houei_upper = len(HOUEI_HUNTING_SQUAD_NAMES)
                rem_h = max(0, houei_upper - self_h)
                if rem_h > 0:
                    ev1 = evaluate_trading_post(
                        facility,
                        tc.operators,
                        replace(local_ctx, num_houei_in_trading=self_h + 1),
                        config,
                        duration_hours=shift_hours,
                        cap_window_hours=cap_window_hours,
                    )
                    dlmd = max(0.0, ev1.lmd_per_hour - ev0.lmd_per_hour)
                    dgc = max(0.0, ev1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                    if dlmd > 1e-6:
                        z_idx += 1
                        z = solver.NumVar(0.0, float(rem_h), f"{shift_tag}_st_ho_{k}_{z_idx}")
                        solver.Add(z <= float(rem_h) * x)
                        other_h = s_houei_tp - (float(self_h) * x if self_h else 0.0)
                        solver.Add(z <= other_h)
                        if bal_gold and dgc > 1e-6:
                            solver.Add(z >= other_h - float(houei_upper) * (1.0 - x))
                        _emit_tp(z, dlmd, dgc)

            if d_lines_var is not None and (has_poz_line or has_tuye_e2 or has_tuye_e0):
                if has_poz_line:
                    local_d = min(4, self_du)
                    rem_d = max(0, 4 - local_d)
                    if rem_d > 0:
                        extra_d_expr = d_lines_var - float(local_d) * x
                        z_idx += 1
                        z_d = solver.NumVar(0.0, float(rem_d), f"{shift_tag}_st_pd_{k}_{z_idx}")
                        solver.Add(z_d <= float(rem_d) * x)
                        solver.Add(z_d <= extra_d_expr)
                        if bal_gold:
                            solver.Add(z_d >= extra_d_expr - 4.0 * (1.0 - x))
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
                            par = local_ctx.total_gold_production_lines % 2
                            if par == 0:
                                dlmd_poz1 = max(0.0, ev_p1.lmd_per_hour - ev0.lmd_per_hour)
                                dgc_poz1 = max(0.0, ev_p1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                            else:
                                dlmd_poz1 = max(0.0, ev_p2.lmd_per_hour - ev_p1.lmd_per_hour)
                                dgc_poz1 = max(0.0, ev_p2.gold_consumed_per_hour - ev_p1.gold_consumed_per_hour)
                            dlmd_tuye = max(0.0, (ev_p2.lmd_per_hour - ev0.lmd_per_hour) - 2.0 * dlmd_poz1)
                            dgc_tuye = max(0.0, (ev_p2.gold_consumed_per_hour - ev0.gold_consumed_per_hour) - 2.0 * dgc_poz1)
                            _emit_tp(z_d, dlmd_poz1, dgc_poz1)
                            if dlmd_tuye > 1e-6:
                                z_idx += 1
                                ts = solver.IntVar(0, 2, f"{shift_tag}_st_pt2_{k}_{z_idx}")
                                solver.Add(ts <= 2 * x)
                                solver.Add(2 * ts <= z_d + par)
                                if bal_gold and dgc_tuye > 1e-6:
                                    solver.Add(2 * ts >= z_d + par - 1 - 4.0 * (1.0 - x))
                                _emit_tp(ts, dlmd_tuye, dgc_tuye)
                        elif has_tuye_e0:
                            rem4 = local_ctx.total_gold_production_lines % 4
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
                            if rem4 == 3:
                                dlmd_poz1 = max(0.0, ev_p2.lmd_per_hour - ev_p1.lmd_per_hour)
                                dgc_poz1 = max(0.0, ev_p2.gold_consumed_per_hour - ev_p1.gold_consumed_per_hour)
                            dlmd_tuye = max(0.0, (ev_p4.lmd_per_hour - ev0.lmd_per_hour) - 4.0 * dlmd_poz1)
                            dgc_tuye = max(0.0, (ev_p4.gold_consumed_per_hour - ev0.gold_consumed_per_hour) - 4.0 * dgc_poz1)
                            _emit_tp(z_d, dlmd_poz1, dgc_poz1)
                            if dlmd_tuye > 1e-6:
                                z_idx += 1
                                ts = solver.IntVar(0, 1, f"{shift_tag}_st_pt4_{k}_{z_idx}")
                                solver.Add(ts <= x)
                                solver.Add(4 * ts <= z_d + rem4)
                                if bal_gold and dgc_tuye > 1e-6:
                                    solver.Add(4 * ts >= z_d + rem4 - 3 - 4.0 * (1.0 - x))
                                _emit_tp(ts, dlmd_tuye, dgc_tuye)
                        else:
                            dlmd_1 = max(0.0, ev_p1.lmd_per_hour - ev0.lmd_per_hour)
                            dgc_1 = max(0.0, ev_p1.gold_consumed_per_hour - ev0.gold_consumed_per_hour)
                            if dlmd_1 > 1e-6:
                                _emit_tp(z_d, dlmd_1, dgc_1)
                else:
                    if has_tuye_e2:
                        par = local_ctx.total_gold_production_lines % 2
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
                            ts = solver.IntVar(0, 2, f"{shift_tag}_st_xt2_{k}_{z_idx}")
                            solver.Add(ts <= 2 * x)
                            solver.Add(2 * ts <= d_lines_var + par)
                            if bal_gold and dgc_step > 1e-6:
                                solver.Add(2 * ts >= d_lines_var + par - 1 - float(4 + par) * (1.0 - x))
                            _emit_tp(ts, dlmd_step, dgc_step)
                    elif has_tuye_e0:
                        rem4 = local_ctx.total_gold_production_lines % 4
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
                            ts = solver.IntVar(0, 1, f"{shift_tag}_st_xt4_{k}_{z_idx}")
                            solver.Add(ts <= x)
                            solver.Add(4 * ts <= d_lines_var + rem4)
                            if bal_gold and dgc_step > 1e-6:
                                solver.Add(4 * ts >= d_lines_var + rem4 - 3 - float(4 + rem4) * (1.0 - x))
                            _emit_tp(ts, dlmd_step, dgc_step)

    return lmd_terms, gold_cons_terms


class _ObjectiveProxy:
    def __init__(self, value: float) -> None:
        self._value = value

    def Value(self) -> float:
        return self._value


class _MathOptMilpSolver:
    """Thread-safe OR-Tools MathOpt wrapper using HiGHS (parallel=off) with automatic GSCIP fallback."""

    def __init__(self, relative_gap_tolerance: float = 0.0) -> None:
        self._model = mathopt.Model(name="simplex_island_milp")
        self._rel_gap = float(relative_gap_tolerance)
        self._time_limit_ms = 30000
        self._infeasible_const = False
        self._var_values: dict[Any, float] = {}
        self._obj_value = 0.0
        self.last_backend = ""

    def infinity(self) -> float:
        return math.inf

    def BoolVar(self, name: str) -> Any:
        return self._model.add_binary_variable(name=name)

    def IntVar(self, lb: float, ub: float, name: str) -> Any:
        return self._model.add_integer_variable(lb=float(lb), ub=float(ub), name=name)

    def NumVar(self, lb: float, ub: float, name: str) -> Any:
        return self._model.add_variable(lb=float(lb), ub=float(ub), name=name)

    def Sum(self, exprs: Any) -> Any:
        items = list(exprs)
        if not items:
            return 0.0
        return mathopt.fast_sum(items)

    def Add(self, constraint: Any) -> Any:
        if isinstance(constraint, bool):
            if not constraint:
                self._infeasible_const = True
            return None
        return self._model.add_linear_constraint(constraint)

    def Maximize(self, expr: Any) -> None:
        self._model.maximize(expr)

    def SetTimeLimit(self, time_limit_ms: int) -> None:
        self._time_limit_ms = max(1, int(time_limit_ms))

    def value(self, var: Any) -> float:
        return float(self._var_values.get(var, 0.0))

    def Objective(self) -> _ObjectiveProxy:
        return _ObjectiveProxy(self._obj_value)

    def Solve(self) -> int:
        if self._infeasible_const:
            self.last_backend = "CONST"
            return pywraplp.Solver.INFEASIBLE

        tlim = datetime.timedelta(milliseconds=self._time_limit_ms)
        # 1) Primary backend: HiGHS with parallel='off' for thread-safety in ThreadPoolExecutor
        try:
            params_h = mathopt.SolveParameters(
                time_limit=tlim,
                relative_gap_tolerance=self._rel_gap,
            )
            params_h.highs.string_options["parallel"] = "off"
            res = mathopt.solve(self._model, mathopt.SolverType.HIGHS, params=params_h)
            if res.termination.reason == mathopt.TerminationReason.INFEASIBLE:
                self.last_backend = "HIGHS"
                return pywraplp.Solver.INFEASIBLE
            if res.has_primal_feasible_solution():
                self._var_values = res.variable_values()
                self._obj_value = float(res.objective_value())
                self.last_backend = "HIGHS"
                if res.termination.reason == mathopt.TerminationReason.OPTIMAL:
                    return pywraplp.Solver.OPTIMAL
                return pywraplp.Solver.FEASIBLE
        except Exception:
            pass

        # 2) Automatic fallback: GSCIP (handles rare HiGHS 1.12 Repair LP / kError edge cases)
        params_s = mathopt.SolveParameters(
            time_limit=tlim,
            relative_gap_tolerance=self._rel_gap,
        )
        res = mathopt.solve(self._model, mathopt.SolverType.GSCIP, params=params_s)
        self.last_backend = "GSCIP"
        if res.has_primal_feasible_solution():
            self._var_values = res.variable_values()
            self._obj_value = float(res.objective_value())
            if res.termination.reason == mathopt.TerminationReason.OPTIMAL:
                return pywraplp.Solver.OPTIMAL
            return pywraplp.Solver.FEASIBLE
        if res.termination.reason == mathopt.TerminationReason.INFEASIBLE:
            return pywraplp.Solver.INFEASIBLE
        return pywraplp.Solver.ABNORMAL


class _PywraplpMilpAdapter:
    """Fallback adapter around pywraplp.Solver when ortools.math_opt is unavailable."""

    def __init__(self, solver: pywraplp.Solver, backend: str) -> None:
        self._solver = solver
        self.last_backend = backend

    def __getattr__(self, name: str) -> Any:
        return getattr(self._solver, name)

    def value(self, var: Any) -> float:
        return float(var.solution_value())


def _create_milp_solver(relative_gap_tolerance: float = 0.0) -> Any:
    if _HAS_MATH_OPT:
        return _MathOptMilpSolver(relative_gap_tolerance=relative_gap_tolerance)
    for name in ("SCIP", "CBC", "HIGHS"):
        solver = pywraplp.Solver.CreateSolver(name)
        if solver is not None:
            return _PywraplpMilpAdapter(solver, name)
    raise RuntimeError("No OR-Tools MILP solver backend (math_opt, SCIP, CBC, HIGHS) is available.")


def _solve_milp_model(
    templates: list[RoomTemplate],
    teams_a_by_tpl: dict[str, list[TeamCandidate]],
    teams_b_by_tpl: dict[str, list[TeamCandidate]],
    w_a: float,
    w_b: float,
    config: dict[str, Any],
    forbidden_a: frozenset[str] = frozenset(),
    solve_a: bool = True,
    solve_b: bool = True,
    time_limit_ms: int = 5000,
    duration_a: float = 24.0,
    duration_b: float = 12.0,
) -> tuple[dict[str, tuple[OwnedOperator, ...]], dict[str, tuple[OwnedOperator, ...]]] | None:
    """Solve single-shift or joint two-shift exact MILP set-packing model."""
    tpl_by_key = {t.key: t for t in templates}
    all_fids = [fid for tpl in templates for fid in tpl.facility_ids]

    weights = config["economics"]["weights"]
    w_tr = float(weights["trading_lmd"])
    w_gold = float(weights["factory_gold_lmd_equiv"])
    w_exp = float(weights["factory_exp"])
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])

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
            solver.Add(solver.Sum([v for _, v in rlist_a]) == req)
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
            solver.Add(solver.Sum([v for _, v in rlist_b]) == req)
            vars_b[k] = rlist_b

    for usage_vars in op_usage.values():
        if len(usage_vars) > 1:
            solver.Add(solver.Sum(usage_vars) <= 1)

    gold_acc = BalancedGoldAccumulator(lmd_per_gold)
    gold_prod_terms: list[Any] = []
    gold_lmd_eq_terms: list[Any] = []
    exp_terms: list[Any] = []

    for shift_tag, rvars, sw, dur_t in (("a", vars_a, w_a, duration_a), ("b", vars_b, w_b, duration_b)):
        if not rvars or sw <= 0:
            continue
        for pairs in rvars.values():
            for t, v in pairs:
                if t.lmd_per_hour > 1e-9 or t.gold_cons_per_hour > 1e-9:
                    gold_acc.add_stream(v, sw * t.lmd_per_hour, sw * t.gold_cons_per_hour)
                if t.gold_prod_per_hour > 1e-9:
                    gold_prod_terms.append((sw * t.gold_prod_per_hour) * v)
                if t.gold_lmd_equiv_per_hour > 1e-9:
                    gold_lmd_eq_terms.append((sw * t.gold_lmd_equiv_per_hour) * v)
                if t.exp_per_hour > 1e-9:
                    exp_terms.append((sw * t.exp_per_hour) * v)

        _add_standalone_faction_terms(
            solver,
            shift_tag,
            rvars,
            tpl_by_key,
            config,
            shift_hours=dur_t,
            sw=sw,
            cap_window_hours=min(dur_t, 12.0),
            gold_acc=gold_acc,
        )

        _, _, x_exp = _add_shift_cross_room_terms(
            solver, shift_tag, rvars, tpl_by_key, sw, gold_acc=gold_acc
        )
        exp_terms.extend(x_exp)

    g_prod_expr = solver.Sum(gold_prod_terms) if gold_prod_terms else 0.0
    g_lmd_eq_expr = solver.Sum(gold_lmd_eq_terms) if gold_lmd_eq_terms else 0.0
    exp_expr = solver.Sum(exp_terms) if exp_terms else 0.0

    if uses_balanced_gold(config):
        bal_gold_expr = gold_acc.build_objective_expr(solver, g_prod_expr, w_gold)
        solver.Maximize(bal_gold_expr + w_exp * exp_expr)
    else:
        lmd_expr = solver.Sum(gold_acc.lmd_terms) if gold_acc.lmd_terms else 0.0
        solver.Maximize(w_tr * lmd_expr + w_gold * g_lmd_eq_expr + w_exp * exp_expr)

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return None

    out_a: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}
    out_b: dict[str, tuple[OwnedOperator, ...]] = {fid: () for fid in all_fids}

    for tpl in templates:
        k = tpl.key
        if k in vars_a:
            chosen_a = [t for t, v in vars_a[k] if solver.value(v) > 0.5]
            chosen_a.sort(key=lambda t: (-t.primary_value, t.max_drain))
            for fid, tc in zip(tpl.facility_ids, chosen_a):
                out_a[fid] = tc.operators
        if k in vars_b:
            chosen_b = [t for t, v in vars_b[k] if solver.value(v) > 0.5]
            chosen_b.sort(key=lambda t: (-t.primary_value, t.max_drain))
            for fid, tc in zip(tpl.facility_ids, chosen_b):
                out_b[fid] = tc.operators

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
        if fac["room_type"] == "TRADING" and any(
            sk.buff_id == "trade_ord_pepe[000]" for op in cur for sk in op.trading_skills
        ):
            # Efficiency-immune TP operator (Pepe) gains 0 output from teammates; do not burn filler morale/Dorms
            out[fid] = tuple(cur)
            continue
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
    partner_reqs = collect_roster_partner_requirements(owned_ops)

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
            partner_reqs=partner_reqs,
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
            solve_a=True,
            solve_b=False,
        )
        shift_a = solved_a[0] if solved_a else {f["id"]: () for f in facilities_ordered}
        used_a = {op.char_id for ops in shift_a.values() for op in ops}
        shift_a = _fill_partial_rooms(shift_a, facilities_ordered, owned_ops, used_a)

        init_eval = evaluate_two_shift_schedule(
            shift_a, {f["id"]: () for f in facilities_ordered}, effective_config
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
            forbidden_a=frozenset(used_a),
            solve_a=False,
            solve_b=True,
        )
        shift_b = solved_b[1] if solved_b else {f["id"]: () for f in facilities_ordered}
        used_all = set(used_a) | {op.char_id for ops in shift_b.values() for op in ops}
        shift_b = _fill_partial_rooms(shift_b, facilities_ordered, owned_ops, used_all)
        return evaluate_two_shift_schedule(shift_a, shift_b, effective_config)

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
            solve_a=True,
            solve_b=True,
            duration_a=t_a,
            duration_b=t_b,
        )
        if solved is None:
            continue

        shift_a, shift_b = solved
        used_a = {op.char_id for ops in shift_a.values() for op in ops}
        shift_a = _fill_partial_rooms(shift_a, facilities_ordered, owned_ops, used_a)
        used_all = set(used_a) | {op.char_id for ops in shift_b.values() for op in ops}
        shift_b = _fill_partial_rooms(shift_b, facilities_ordered, owned_ops, used_all)

        ev = evaluate_two_shift_schedule(shift_a, shift_b, effective_config)
        if not ev.steady_state_feasible:
            continue
        if best_eval is None or ev.objective_per_hour > best_eval.objective_per_hour + 1e-6:
            best_eval = ev

    if best_eval is None:
        empty = {f["id"]: () for f in facilities_ordered}
        return evaluate_two_shift_schedule(empty, empty, effective_config)

    return best_eval
