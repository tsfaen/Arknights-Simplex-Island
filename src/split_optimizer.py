"""Opt-in Auto Gold/EXP Factory Split optimizer.

Enumerates every unique multiset partition of the user's configured Factory levels
into Pure Gold (F_GOLD) and Battle Records (F_EXP) assignments, screens large layouts
via fast exact MILP solves, and runs the full exact optimizer on the top finalists
plus the user's initial split so auto-split can never score worse than manual input.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.evaluator import (
    FullCyclicEvaluation,
    FullTwoShiftEvaluation,
    TwoShiftEvaluation,
    compute_drone_value,
    evaluate_full_shift,
    evaluate_optimal_drone_allocation,
    evaluate_shift,
)
from src.full_base_optimizer import (
    CCPowerRegime,
    _compute_stage2_team_extras,
    _merge_stage2_assignment,
    _solve_milp_model_stage2,
    generate_room_teams_full,
    generate_stage2_regimes,
    optimize_two_shifts_stage2,
)
from src.layout import (
    enumerate_factory_splits,
    extract_layout_levels,
    rebuild_config_with_factory_split,
)
from src.optimizer import (
    _fill_partial_rooms,
    _group_room_templates,
    _solve_milp_model,
    apply_focus_weights,
    generate_room_teams,
    optimize_two_shifts,
)
from src.roster import OwnedOperator
from src.skills import collect_roster_partner_requirements


@dataclass(frozen=True)
class AutoSplitResult:
    """Winning result and metadata returned by optimize_with_auto_factory_split."""

    evaluation: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation
    config: dict[str, Any]
    drone_lmd_value: float
    tested_splits: int
    full_solved_splits: int
    initial_split: tuple[tuple[int, ...], tuple[int, ...]]
    chosen_split: tuple[tuple[int, ...], tuple[int, ...]]


def _split_key(gold_levels: list[int], exp_levels: list[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (tuple(sorted(gold_levels, reverse=True)), tuple(sorted(exp_levels, reverse=True)))


def _format_split(split: tuple[tuple[int, ...], tuple[int, ...]]) -> str:
    g_s = ",".join(str(x) for x in split[0]) if split[0] else "none"
    e_s = ",".join(str(x) for x in split[1]) if split[1] else "none"
    return f"Gold [{g_s}] | EXP [{e_s}]"


def _balanced_or_uncapped_score(
    tp_lmd: float,
    gold_prod: float,
    gold_cons: float,
    exp_hr: float,
    config: dict[str, Any],
    gold_mode: str,
) -> float:
    weights = config["economics"]["weights"]
    if gold_mode == "balanced":
        eff_lmd = tp_lmd
        if gold_cons > gold_prod and gold_cons > 1e-9:
            eff_lmd = tp_lmd * (gold_prod / gold_cons)
        surplus = max(0.0, gold_prod - gold_cons)
        tie = 0.05 * float(config["economics"]["lmd_per_gold_bar"]) * surplus
        return float(weights["factory_gold_lmd_equiv"]) * (eff_lmd + tie) + float(weights["factory_exp"]) * exp_hr
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
    return (
        float(weights["trading_lmd"]) * tp_lmd
        + float(weights["factory_gold_lmd_equiv"]) * gold_prod * lmd_per_gold
        + float(weights["factory_exp"]) * exp_hr
    )


def _select_screen_regimes(regimes: list[CCPowerRegime]) -> list[CCPowerRegime]:
    """Select baseline + at most 1 highest-token regime for fast unbiased screening."""
    if not regimes:
        return []
    selected: list[CCPowerRegime] = []
    baseline = next((r for r in regimes if r.name == "baseline"), None)
    if baseline is not None:
        selected.append(baseline)
    else:
        selected.append(regimes[0])

    def _token_sum(reg: CCPowerRegime) -> int:
        tok = reg.tokens
        return (
            tok.perception_info
            + tok.worldly_plight
            + tok.soundless_resonance
            + tok.monster_meal
            + tok.felvine
            + tok.ursus_beverage
        )

    best_tok = max(regimes, key=_token_sum)
    if _token_sum(best_tok) > 0 and best_tok.name != selected[0].name:
        selected.append(best_tok)
    return selected


def _screen_split_tp_factory(
    owned_ops: list[OwnedOperator],
    cand_cfg: dict[str, Any],
    gold_mode: str,
    focus: str,
) -> float:
    effective_config = apply_focus_weights(cand_cfg, focus)
    partner_reqs = collect_roster_partner_requirements(owned_ops)
    facilities_ordered = list(effective_config["facilities"]["trading_posts"]) + list(
        effective_config["facilities"]["factories"]
    )
    templates = _group_room_templates(facilities_ordered)
    teams_by_tpl = {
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
        time_limit_ms=1500,
    )
    assign = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
    used = {op.char_id for ops in assign.values() for op in ops}
    assign = _fill_partial_rooms(assign, facilities_ordered, owned_ops, used)
    sh_ev = evaluate_shift(assign, effective_config, duration_hours=24.0, cap_window_hours=12.0)
    return _balanced_or_uncapped_score(
        sh_ev.trading_lmd_per_hour,
        sh_ev.gold_produced_per_hour,
        sh_ev.gold_consumed_per_hour,
        sh_ev.exp_per_hour,
        effective_config,
        gold_mode,
    )


def _screen_split_full_base(
    owned_ops: list[OwnedOperator],
    cand_cfg: dict[str, Any],
    screen_regimes: list[CCPowerRegime],
    shift_hours: float,
    gold_mode: str,
    focus: str,
    drone_val: float,
) -> float:
    effective_config = apply_focus_weights(cand_cfg, focus)
    partner_reqs = collect_roster_partner_requirements(owned_ops)
    facilities_ordered = list(effective_config["facilities"]["trading_posts"]) + list(
        effective_config["facilities"]["factories"]
    )
    templates = _group_room_templates(facilities_ordered)
    if not screen_regimes:
        return 0.0

    best_score = -1e18
    for reg in screen_regimes:
        teams_by_tpl = {
            tpl.key: generate_room_teams_full(
                owned_ops,
                tpl.representative,
                reg.tokens,
                effective_config,
                partner_reqs=partner_reqs,
                excluded_ids=reg.reserved_ids,
                duration_hours=shift_hours,
                regime_elite_facs=reg.regime_elite_facs,
                regime_sui_facs=reg.regime_sui_facs,
                cap_window_hours=shift_hours,
            )
            for tpl in templates
        }
        extras_by_tpl = {
            tpl.key: _compute_stage2_team_extras(
                teams_by_tpl[tpl.key],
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

        solved = _solve_milp_model_stage2(
            templates,
            teams_by_tpl,
            teams_by_tpl,
            extras_by_tpl,
            extras_by_tpl,
            w_a=0.5,
            w_b=0.5,
            config=effective_config,
            gold_mode=gold_mode,
            solve_a=True,
            solve_b=True,
            time_limit_ms=2500,
            drone_lmd_value=drone_val,
            reg_a=reg,
            reg_b=reg,
            duration_a=shift_hours,
            duration_b=shift_hours,
        )
        if solved is not None:
            prod_a, prod_b = solved[0], solved[1]
            used_a = set(reg.reserved_ids) | {op.char_id for ops in prod_a.values() for op in ops}
            prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
            used_b = set(reg.reserved_ids) | {op.char_id for ops in prod_b.values() for op in ops}
            prod_b = _fill_partial_rooms(prod_b, facilities_ordered, owned_ops, used_b)
            full_a = _merge_stage2_assignment(reg, prod_a, owned_ops, effective_config)
            full_b = _merge_stage2_assignment(reg, prod_b, owned_ops, effective_config)
            ev_a = evaluate_full_shift(
                full_a, effective_config, duration_hours=shift_hours, cap_window_hours=shift_hours
            )
            ev_b = evaluate_full_shift(
                full_b, effective_config, duration_hours=shift_hours, cap_window_hours=shift_hours
            )
            avg_lmd = 0.5 * (ev_a.trading_lmd_per_hour + ev_b.trading_lmd_per_hour)
            avg_gp = 0.5 * (ev_a.gold_produced_per_hour + ev_b.gold_produced_per_hour)
            avg_gc = 0.5 * (ev_a.gold_consumed_per_hour + ev_b.gold_consumed_per_hour)
            avg_exp = 0.5 * (ev_a.exp_per_hour + ev_b.exp_per_hour)
            sc = _balanced_or_uncapped_score(avg_lmd, avg_gp, avg_gc, avg_exp, effective_config, gold_mode)
            if drone_val > 0.0:
                sc += evaluate_optimal_drone_allocation(
                    [ev_a, ev_b], [0.5, 0.5], effective_config, gold_mode=gold_mode
                )[0]
        else:
            solved_1 = _solve_milp_model_stage2(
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
                drone_lmd_value=drone_val,
                reg_a=reg,
                reg_b=reg,
                duration_a=shift_hours,
                duration_b=shift_hours,
            )
            prod_a = solved_1[0] if solved_1 is not None else {f["id"]: () for f in facilities_ordered}
            used_a = set(reg.reserved_ids) | {op.char_id for ops in prod_a.values() for op in ops}
            prod_a = _fill_partial_rooms(prod_a, facilities_ordered, owned_ops, used_a)
            full_a = _merge_stage2_assignment(reg, prod_a, owned_ops, effective_config)
            ev_a = evaluate_full_shift(
                full_a, effective_config, duration_hours=shift_hours, cap_window_hours=shift_hours
            )
            sc = _balanced_or_uncapped_score(
                ev_a.trading_lmd_per_hour,
                ev_a.gold_produced_per_hour,
                ev_a.gold_consumed_per_hour,
                ev_a.exp_per_hour,
                effective_config,
                gold_mode,
            )
            if drone_val > 0.0:
                sc += evaluate_optimal_drone_allocation(
                    [ev_a], [1.0], effective_config, gold_mode=gold_mode
                )[0]

        if sc > best_score:
            best_score = sc
    return best_score


def optimize_with_auto_factory_split(
    owned_ops: list[OwnedOperator],
    config: dict[str, Any],
    scope: str = "full_base",
    schedule: str = "3x12h",
    mode: str = "cycle_avg",
    gold_mode: str = "uncapped",
    focus: str = "parity",
    value_drones: bool = False,
    max_full_solves: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> AutoSplitResult:
    """Find the optimal Gold/EXP partition of configured Factory levels for the active objective."""
    _tp_lvs, init_gold, init_exp = extract_layout_levels(config)
    init_key = _split_key(init_gold, init_exp)
    all_fac_levels = sorted(init_gold + init_exp, reverse=True)
    splits = enumerate_factory_splits(all_fac_levels)

    limit = max_full_solves if max_full_solves is not None else (6 if scope == "tp_factory" else 3)
    limit = max(1, int(limit))

    if len(splits) <= limit:
        finalists = list(splits)
    else:
        screen_shift_hours = 8.0 if schedule == "3x8h" else 12.0
        screen_regimes: list[CCPowerRegime] = []
        if scope == "full_base":
            if progress_cb is not None:
                progress_cb("Preparing regimes to screen Factory splits...")
            screen_regimes = _select_screen_regimes(generate_stage2_regimes(owned_ops, config))

        scored_splits: list[tuple[float, int, tuple[list[int], list[int]]]] = []
        for idx, (g_lvs, e_lvs) in enumerate(splits, start=1):
            ckey = _split_key(g_lvs, e_lvs)
            if progress_cb is not None:
                progress_cb(f"Screening split {idx}/{len(splits)}: {_format_split(ckey)}...")
            cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs)
            if scope == "tp_factory":
                sc = _screen_split_tp_factory(owned_ops, cand_cfg, gold_mode=gold_mode, focus=focus)
            else:
                d_val = (
                    compute_drone_value(cand_cfg, focus=focus, gold_mode=gold_mode)
                    if value_drones
                    else 0.0
                )
                sc = _screen_split_full_base(
                    owned_ops,
                    cand_cfg,
                    screen_regimes,
                    shift_hours=screen_shift_hours,
                    gold_mode=gold_mode,
                    focus=focus,
                    drone_val=d_val,
                )
            scored_splits.append((sc, 1 if ckey == init_key else 0, (g_lvs, e_lvs)))

        scored_splits.sort(key=lambda item: (item[0], item[1]), reverse=True)
        finalists = [item[2] for item in scored_splits[:limit]]
        finalist_keys = {_split_key(g, e) for g, e in finalists}
        if init_key not in finalist_keys:
            finalists.append((list(init_key[0]), list(init_key[1])))

    best_rank: tuple[int, float, int] | None = None
    best_ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation | None = None
    best_cfg: dict[str, Any] = config
    best_drone_val = 0.0
    best_key = init_key

    for idx, (g_lvs, e_lvs) in enumerate(finalists, start=1):
        ckey = _split_key(g_lvs, e_lvs)
        if progress_cb is not None:
            progress_cb(f"Solving finalist {idx}/{len(finalists)}: {_format_split(ckey)}...")
        cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs)
        drone_val = (
            compute_drone_value(cand_cfg, focus=focus, gold_mode=gold_mode)
            if (scope == "full_base" and value_drones)
            else 0.0
        )

        ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation
        if scope == "tp_factory":
            ev = optimize_two_shifts(owned_ops, cand_cfg, mode=mode, gold_mode=gold_mode, focus=focus)
        elif schedule == "2shift":
            ev = optimize_two_shifts_stage2(
                owned_ops,
                cand_cfg,
                mode=mode,
                gold_mode=gold_mode,
                focus=focus,
                drone_lmd_value=drone_val,
            )
        else:
            shift_hours = 12.0 if schedule == "3x12h" else 8.0
            ev = optimize_cyclic_three_shifts(
                owned_ops,
                cand_cfg,
                shift_hours=shift_hours,
                gold_mode=gold_mode,
                focus=focus,
                drone_lmd_value=drone_val,
            )

        feasible = (
            ev.fully_sustainable
            if isinstance(ev, FullTwoShiftEvaluation)
            else ev.steady_state_feasible
        )
        rank = (1 if feasible else 0, round(ev.objective_per_hour, 6), 1 if ckey == init_key else 0)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_ev = ev
            best_cfg = cand_cfg
            best_drone_val = drone_val
            best_key = ckey

    assert best_ev is not None
    return AutoSplitResult(
        evaluation=best_ev,
        config=best_cfg,
        drone_lmd_value=best_drone_val,
        tested_splits=len(splits),
        full_solved_splits=len(finalists),
        initial_split=init_key,
        chosen_split=best_key,
    )
