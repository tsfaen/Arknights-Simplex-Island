"""Opt-in Auto Gold/EXP Factory Split optimizer.

Enumerates every unique multiset partition of the user's configured Factory levels
into Pure Gold (F_GOLD) and Battle Records (F_EXP) assignments, screens large layouts
via fast exact MILP solves, and runs the full exact optimizer on the top finalists
plus the user's initial split so auto-split can never score worse than manual input.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from typing import Any

from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.evaluator import (
    EXCESS_TP_LMD_TIEBREAK,
    FullCyclicEvaluation,
    FullTwoShiftEvaluation,
    TwoShiftEvaluation,
    compute_drone_value,
    evaluate_full_shift,
    evaluate_optimal_drone_allocation,
    evaluate_shift,
    uses_balanced_gold,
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


def _score_production(
    tp_lmd: float,
    gold_prod: float,
    gold_cons: float,
    exp_hr: float,
    config: dict[str, Any],
) -> float:
    weights = config["economics"]["weights"]
    if uses_balanced_gold(config):
        eff_lmd = tp_lmd
        if gold_cons > gold_prod and gold_cons > 1e-9:
            eff_lmd = tp_lmd * (gold_prod / gold_cons)
        excess = max(0.0, tp_lmd - eff_lmd)
        surplus = max(0.0, gold_prod - gold_cons)
        tie = 0.05 * float(config["economics"]["lmd_per_gold_bar"]) * surplus
        return (
            float(weights["factory_gold_lmd_equiv"]) * (eff_lmd + EXCESS_TP_LMD_TIEBREAK * excess + tie)
            + float(weights["factory_exp"]) * exp_hr
        )
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
    return (
        float(weights["trading_lmd"]) * tp_lmd
        + float(weights["factory_gold_lmd_equiv"]) * gold_prod * lmd_per_gold
        + float(weights["factory_exp"]) * exp_hr
    )


def _select_screen_regimes(regimes: list[CCPowerRegime]) -> list[CCPowerRegime]:
    """Select the top-ranked regime plus at most 1 highest-token regime for fast unbiased screening."""
    if not regimes:
        return []
    selected: list[CCPowerRegime] = [regimes[0]]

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
    if _token_sum(best_tok) > 0 and id(best_tok) != id(selected[0]):
        selected.append(best_tok)
    return selected


def _screen_split_tp_factory(
    owned_ops: list[OwnedOperator],
    cand_cfg: dict[str, Any],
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
        solve_a=True,
        solve_b=False,
        time_limit_ms=1500,
    )
    assign = solved[0] if solved else {f["id"]: () for f in facilities_ordered}
    used = {op.char_id for ops in assign.values() for op in ops}
    assign = _fill_partial_rooms(assign, facilities_ordered, owned_ops, used)
    sh_ev = evaluate_shift(assign, effective_config, duration_hours=24.0, cap_window_hours=12.0)
    return _score_production(
        sh_ev.trading_lmd_per_hour,
        sh_ev.gold_produced_per_hour,
        sh_ev.gold_consumed_per_hour,
        sh_ev.exp_per_hour,
        effective_config,
    )


def _screen_split_full_base(
    owned_ops: list[OwnedOperator],
    cand_cfg: dict[str, Any],
    screen_regimes: list[CCPowerRegime],
    shift_hours: float,
    focus: str,
    drone_val: float,
    eval_cache: dict[tuple[Any, ...], Any] | None = None,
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
    if eval_cache is None:
        eval_cache = {}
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
                eval_cache=eval_cache,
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
            sc = _score_production(avg_lmd, avg_gp, avg_gc, avg_exp, effective_config)
            if drone_val > 0.0:
                sc += evaluate_optimal_drone_allocation(
                    [ev_a, ev_b], [0.5, 0.5], effective_config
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
            sc = _score_production(
                ev_a.trading_lmd_per_hour,
                ev_a.gold_produced_per_hour,
                ev_a.gold_consumed_per_hour,
                ev_a.exp_per_hour,
                effective_config,
            )
            if drone_val > 0.0:
                sc += evaluate_optimal_drone_allocation(
                    [ev_a], [1.0], effective_config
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
    focus: str = "parity",
    value_drones: bool = True,
    max_full_solves: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
    max_workers: int | None = None,
) -> AutoSplitResult:
    """Find the optimal Gold/EXP partition of configured Factory levels for the active objective."""
    _tp_lvs, init_gold, init_exp = extract_layout_levels(config)
    init_key = _split_key(init_gold, init_exp)
    all_fac_levels = sorted(init_gold + init_exp, reverse=True)
    splits = enumerate_factory_splits(all_fac_levels)

    limit = max_full_solves if max_full_solves is not None else (6 if scope == "tp_factory" else 3)
    limit = max(1, int(limit))
    avail_cores = max(1, (os.cpu_count() or 1) - 1)
    total_workers = (
        max(1, int(max_workers))
        if max_workers is not None
        else max(1, min(12, avail_cores))
    )
    shared_eval_cache: dict[tuple[Any, ...], Any] = {}

    if len(splits) <= limit:
        finalists = list(splits)
    else:
        screen_shift_hours = 8.0 if schedule == "3x8h" else 12.0
        screen_regimes: list[CCPowerRegime] = []
        if scope == "full_base":
            if progress_cb is not None:
                progress_cb("Preparing regimes to screen Factory splits...")
            screen_regimes = _select_screen_regimes(generate_stage2_regimes(owned_ops, config))

        scored_splits: list[tuple[float, int, int, tuple[list[int], list[int]]]] = []
        if total_workers > 1 and len(splits) > 1:
            cache_seed = dict(shared_eval_cache)

            def _screen_one(
                idx: int, g_lvs: list[int], e_lvs: list[int]
            ) -> tuple[int, float, tuple[tuple[int, ...], tuple[int, ...]], tuple[list[int], list[int]], dict[tuple[Any, ...], Any]]:
                ckey = _split_key(g_lvs, e_lvs)
                cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs)
                local_cache = dict(cache_seed)
                if scope == "tp_factory":
                    sc = _screen_split_tp_factory(owned_ops, cand_cfg, focus=focus)
                else:
                    d_val = compute_drone_value(cand_cfg, focus=focus) if value_drones else 0.0
                    sc = _screen_split_full_base(
                        owned_ops,
                        cand_cfg,
                        screen_regimes,
                        shift_hours=screen_shift_hours,
                        focus=focus,
                        drone_val=d_val,
                        eval_cache=local_cache,
                    )
                return idx, sc, ckey, (g_lvs, e_lvs), local_cache

            scr_workers = min(total_workers, len(splits))
            if progress_cb is not None:
                progress_cb(f"Screening {len(splits)} Factory splits in parallel...")
            with ThreadPoolExecutor(max_workers=scr_workers) as ex:
                futs = [ex.submit(_screen_one, idx, g_lvs, e_lvs) for idx, (g_lvs, e_lvs) in enumerate(splits)]
                done = 0
                for fut in as_completed(futs):
                    idx, sc, ckey, sp_pair, local_cache = fut.result()
                    shared_eval_cache.update(local_cache)
                    scored_splits.append((sc, 1 if ckey == init_key else 0, -idx, sp_pair))
                    done += 1
                    if progress_cb is not None:
                        progress_cb(f"Screening Factory splits ({done}/{len(splits)} complete)...")
        else:
            for idx, (g_lvs, e_lvs) in enumerate(splits):
                ckey = _split_key(g_lvs, e_lvs)
                if progress_cb is not None:
                    progress_cb(f"Screening split {idx + 1}/{len(splits)}: {_format_split(ckey)}...")
                cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs)
                if scope == "tp_factory":
                    sc = _screen_split_tp_factory(owned_ops, cand_cfg, focus=focus)
                else:
                    d_val = compute_drone_value(cand_cfg, focus=focus) if value_drones else 0.0
                    sc = _screen_split_full_base(
                        owned_ops,
                        cand_cfg,
                        screen_regimes,
                        shift_hours=screen_shift_hours,
                        focus=focus,
                        drone_val=d_val,
                        eval_cache=shared_eval_cache,
                    )
                scored_splits.append((sc, 1 if ckey == init_key else 0, -idx, (g_lvs, e_lvs)))

        scored_splits.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        finalists = [item[3] for item in scored_splits[:limit]]
        finalist_keys = {_split_key(g, e) for g, e in finalists}
        if init_key not in finalist_keys:
            finalists.append((list(init_key[0]), list(init_key[1])))

    fin_workers = min(len(finalists), total_workers)
    inner_workers = max(1, total_workers // fin_workers)
    eval_cache_seed = dict(shared_eval_cache)

    def _solve_finalist(
        idx: int, g_lvs: list[int], e_lvs: list[int]
    ) -> tuple[
        int,
        tuple[tuple[int, ...], tuple[int, ...]],
        dict[str, Any],
        float,
        TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation,
    ]:
        ckey = _split_key(g_lvs, e_lvs)
        cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs)
        drone_val = (
            compute_drone_value(cand_cfg, focus=focus)
            if (scope == "full_base" and value_drones)
            else 0.0
        )
        local_cache = dict(eval_cache_seed)
        ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation
        if scope == "tp_factory":
            ev = optimize_two_shifts(owned_ops, cand_cfg, mode=mode, focus=focus)
        elif schedule == "2shift":
            ev = optimize_two_shifts_stage2(
                owned_ops,
                cand_cfg,
                mode=mode,
                focus=focus,
                drone_lmd_value=drone_val,
                eval_cache=local_cache,
            )
        else:
            shift_hours = 12.0 if schedule == "3x12h" else 8.0
            ev = optimize_cyclic_three_shifts(
                owned_ops,
                cand_cfg,
                shift_hours=shift_hours,
                focus=focus,
                drone_lmd_value=drone_val,
                eval_cache=local_cache,
                max_workers=inner_workers,
            )
        return idx, ckey, cand_cfg, drone_val, ev

    solved_finalists: list[
        tuple[
            int,
            tuple[tuple[int, ...], tuple[int, ...]],
            dict[str, Any],
            float,
            TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation,
        ]
    ] = []
    if fin_workers > 1:
        if progress_cb is not None:
            progress_cb(f"Solving {len(finalists)} finalists in parallel...")
        with ThreadPoolExecutor(max_workers=fin_workers) as ex:
            futs = [ex.submit(_solve_finalist, idx, g_lvs, e_lvs) for idx, (g_lvs, e_lvs) in enumerate(finalists)]
            done = 0
            for fut in as_completed(futs):
                solved_finalists.append(fut.result())
                done += 1
                if progress_cb is not None:
                    progress_cb(f"Solving finalists in parallel ({done}/{len(finalists)} complete)...")
        solved_finalists.sort(key=lambda item: item[0])
    else:
        for idx, (g_lvs, e_lvs) in enumerate(finalists):
            ckey = _split_key(g_lvs, e_lvs)
            if progress_cb is not None:
                progress_cb(f"Solving finalist {idx + 1}/{len(finalists)}: {_format_split(ckey)}...")
            solved_finalists.append(_solve_finalist(idx, g_lvs, e_lvs))

    best_rank: tuple[int, float, int] | None = None
    best_ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation | None = None
    best_cfg: dict[str, Any] = config
    best_drone_val = 0.0
    best_key = init_key

    for _idx, ckey, cand_cfg, drone_val, ev in solved_finalists:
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
