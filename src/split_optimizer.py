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

from src.cyclic_optimizer import CYCLIC_SCHEDULES, optimize_cyclic_shifts, parse_cyclic_schedule
from src.evaluator import (
    FullCyclicEvaluation,
    FullShiftEvaluation,
    FullTwoShiftEvaluation,
    ShiftEvaluation,
    TwoShiftEvaluation,
    compute_drone_value,
    evaluate_full_shift,
    evaluate_optimal_drone_allocation,
    evaluate_shift,
    extract_tp_streams,
    score_balanced_gold_objective,
    uses_balanced_gold,
)
from src.full_base_optimizer import (
    CCPowerRegime,
    _compute_stage2_team_extras,
    _merge_stage2_assignment,
    _solve_milp_model_stage2,
    _token_signature,
    generate_room_teams_full,
    generate_stage2_regimes,
    optimize_two_shifts_stage2,
)
from src.layout import (
    FAC_CAPACITY,
    enumerate_factory_splits,
    enumerate_power_neutral_tp_variants,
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
    initial_tp_levels: tuple[int, ...] = ()
    chosen_tp_levels: tuple[int, ...] = ()
    explore_lv2_tp_variants: bool = False


def _split_key(gold_levels: list[int], exp_levels: list[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return (tuple(sorted(gold_levels, reverse=True)), tuple(sorted(exp_levels, reverse=True)))


def _format_split(split: tuple[tuple[int, ...], tuple[int, ...]]) -> str:
    g_s = ",".join(str(x) for x in split[0]) if split[0] else "none"
    e_s = ",".join(str(x) for x in split[1]) if split[1] else "none"
    return f"Gold [{g_s}] | EXP [{e_s}]"


def _score_production(
    shifts: list[ShiftEvaluation] | list[FullShiftEvaluation],
    shift_weights: list[float],
    config: dict[str, Any],
) -> float:
    avg_tp_lmd = sum(wt * sh.trading_lmd_per_hour for sh, wt in zip(shifts, shift_weights))
    avg_gp = sum(wt * sh.gold_produced_per_hour for sh, wt in zip(shifts, shift_weights))
    avg_exp = sum(wt * sh.exp_per_hour for sh, wt in zip(shifts, shift_weights))
    if uses_balanced_gold(config):
        tp_streams = extract_tp_streams(shifts, shift_weights, config)
        return score_balanced_gold_objective(tp_streams, avg_gp, avg_exp, config)
    weights = config["economics"]["weights"]
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
    return (
        float(weights["trading_lmd"]) * avg_tp_lmd
        + float(weights["factory_gold_lmd_equiv"]) * avg_gp * lmd_per_gold
        + float(weights["factory_exp"]) * avg_exp
    )


def _format_layout_choice(
    tp_levels: tuple[int, ...] | list[int],
    split: tuple[tuple[int, ...], tuple[int, ...]],
    include_tp: bool,
) -> str:
    base = _format_split(split)
    if not include_tp:
        return base
    tp_s = ",".join(str(x) for x in tp_levels) if tp_levels else "none"
    return f"TP [{tp_s}] | {base}"


def _select_screen_regimes(
    regimes: list[CCPowerRegime],
    max_selected: int = 4,
) -> list[CCPowerRegime]:
    """Select up to max_selected diverse BaseTokens archetypes for unbiased split screening."""
    if not regimes or max_selected <= 0:
        return []
    selected: list[CCPowerRegime] = [regimes[0]]
    selected_ids: set[int] = {id(regimes[0])}
    selected_sigs: set[tuple[Any, ...]] = {_token_signature(regimes[0])}

    def _try_add(score_fn: Callable[[CCPowerRegime], float]) -> None:
        if len(selected) >= max_selected:
            return
        candidates = [(score_fn(r), r) for r in regimes if id(r) not in selected_ids]
        if not candidates:
            return
        best_sc, best_r = max(candidates, key=lambda item: item[0])
        if best_sc > 1e-9:
            selected.append(best_r)
            selected_ids.add(id(best_r))
            selected_sigs.add(_token_signature(best_r))

    def _token_sum(reg: CCPowerRegime) -> float:
        tok = reg.tokens
        return float(
            tok.perception_info
            + tok.worldly_plight
            + tok.soundless_resonance
            + tok.monster_meal
            + tok.felvine
            + tok.ursus_beverage
        )

    min_eff_pp = min(r.tokens.effective_power_plants for r in regimes)

    def _auto_score(reg: CCPowerRegime) -> float:
        tok = reg.tokens
        return (
            (tok.effective_power_plants - min_eff_pp) * 15.0
            + tok.power_operation_platforms * 8.0
            + tok.wild_mane_fac_eff
        )

    def _fac_faction_score(reg: CCPowerRegime) -> float:
        tok = reg.tokens
        return (
            max(0.0, tok.cc_pinus_exp_eff)
            + max(0.0, tok.cc_pinus_gold_eff)
            + tok.cc_blacksteel_fac_eff
            + tok.cc_knight_fac_eff
            + tok.gladiia_cc_rate * 2.0
        )

    def _tp_faction_score(reg: CCPowerRegime) -> float:
        tok = reg.tokens
        return (
            tok.cc_kjerag_tp_limit * 3.0
            + tok.cc_kjerag_3op_tp_eff
            + tok.cc_glasgow_tp_eff
            + tok.cc_siracusa_tp_eff
            + tok.cc_hoederer_tp_limit * 3.0
        )

    _try_add(_token_sum)
    _try_add(_auto_score)
    _try_add(_fac_faction_score)
    _try_add(_tp_faction_score)

    target_min = min(3, max_selected, len(regimes))
    if len(selected) < target_min:
        for r in regimes:
            if len(selected) >= target_min:
                break
            rsig = _token_signature(r)
            if id(r) not in selected_ids and rsig not in selected_sigs:
                selected.append(r)
                selected_ids.add(id(r))
                selected_sigs.add(rsig)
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
    return _score_production([sh_ev], [1.0], effective_config)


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
            sc = _score_production([ev_a, ev_b], [0.5, 0.5], effective_config)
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
            sc = _score_production([ev_a], [1.0], effective_config)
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
    explore_lv2_tp_variants: bool = False,
) -> AutoSplitResult:
    """Find the optimal Gold/EXP Factory partition (and optional power-neutral Lv.2 TP variants)."""
    init_tp, init_gold, init_exp = extract_layout_levels(config)
    init_tp_key = tuple(sorted(init_tp, reverse=True))
    init_key = _split_key(init_gold, init_exp)
    init_full_key = (init_tp_key, init_key[0], init_key[1])

    candidates: list[tuple[list[int], list[int], list[int]]] = []
    seen_candidates: set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = set()
    if explore_lv2_tp_variants:
        for tp_lvs, fac_lvs in enumerate_power_neutral_tp_variants(config):
            tp_tup = tuple(sorted(tp_lvs, reverse=True))
            for g_lvs, e_lvs in enumerate_factory_splits(fac_lvs):
                fkey = (tp_tup, tuple(g_lvs), tuple(e_lvs))
                if fkey not in seen_candidates:
                    seen_candidates.add(fkey)
                    candidates.append((list(tp_tup), g_lvs, e_lvs))
    else:
        all_fac_levels = sorted(init_gold + init_exp, reverse=True)
        for g_lvs, e_lvs in enumerate_factory_splits(all_fac_levels):
            fkey = (init_tp_key, tuple(g_lvs), tuple(e_lvs))
            if fkey not in seen_candidates:
                seen_candidates.add(fkey)
                candidates.append((list(init_tp), g_lvs, e_lvs))

    default_limit = 6 if scope == "tp_factory" else (4 if explore_lv2_tp_variants else 3)
    limit = max_full_solves if max_full_solves is not None else default_limit
    limit = max(1, int(limit))
    avail_cores = max(1, (os.cpu_count() or 1) - 1)
    total_workers = (
        max(1, int(max_workers))
        if max_workers is not None
        else max(1, min(12, avail_cores))
    )
    shared_eval_cache: dict[tuple[Any, ...], Any] = {}

    if len(candidates) <= limit:
        finalists = list(candidates)
    else:
        screen_shift_hours = CYCLIC_SCHEDULES[schedule][1] if schedule in CYCLIC_SCHEDULES else 12.0
        screen_regimes: list[CCPowerRegime] = []
        if scope == "full_base":
            if progress_cb is not None:
                label = "layouts" if explore_lv2_tp_variants else "Factory splits"
                progress_cb(f"Preparing regimes to screen {label}...")
            screen_regimes = _select_screen_regimes(generate_stage2_regimes(owned_ops, config))

        # Pre-warm unique Factory templates on the main thread so parallel workers share cached evaluations
        if scope == "full_base" and total_workers > 1 and len(candidates) > 1 and screen_regimes:
            warm_cfg = apply_focus_weights(config, focus)
            warm_partner_reqs = collect_roster_partner_requirements(owned_ops)
            unique_fac_tpls = sorted(
                {
                    (int(lv), prod)
                    for _tp_lvs, g_lvs, e_lvs in candidates
                    for prod, lvs in (("F_GOLD", g_lvs), ("F_EXP", e_lvs))
                    for lv in lvs
                }
            )
            for lv, prod in unique_fac_tpls:
                fac_rep = {
                    "id": f"warm_{prod}_{lv}",
                    "name": f"Warm {prod} Lv{lv}",
                    "room_type": "MANUFACTURE",
                    "level": lv,
                    "max_operators": lv,
                    "output_capacity": FAC_CAPACITY[lv],
                    "product": prod,
                }
                for reg in screen_regimes:
                    generate_room_teams_full(
                        owned_ops,
                        fac_rep,
                        reg.tokens,
                        warm_cfg,
                        partner_reqs=warm_partner_reqs,
                        excluded_ids=reg.reserved_ids,
                        duration_hours=screen_shift_hours,
                        regime_elite_facs=reg.regime_elite_facs,
                        regime_sui_facs=reg.regime_sui_facs,
                        cap_window_hours=screen_shift_hours,
                        eval_cache=shared_eval_cache,
                    )

        scored_splits: list[tuple[float, int, int, tuple[list[int], list[int], list[int]]]] = []
        if total_workers > 1 and len(candidates) > 1:
            cache_seed = dict(shared_eval_cache)

            def _screen_one(
                idx: int, tp_lvs: list[int], g_lvs: list[int], e_lvs: list[int]
            ) -> tuple[
                int,
                float,
                tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
                tuple[list[int], list[int], list[int]],
                dict[tuple[Any, ...], Any],
            ]:
                tp_tup = tuple(sorted(tp_lvs, reverse=True))
                sp_key = _split_key(g_lvs, e_lvs)
                fkey = (tp_tup, sp_key[0], sp_key[1])
                cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs, tp_levels=tp_lvs)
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
                return idx, sc, fkey, (tp_lvs, g_lvs, e_lvs), local_cache

            scr_workers = min(total_workers, len(candidates))
            if progress_cb is not None:
                label = "layouts" if explore_lv2_tp_variants else "Factory splits"
                progress_cb(f"Screening {len(candidates)} {label} in parallel...")
            with ThreadPoolExecutor(max_workers=scr_workers) as ex:
                futs = [
                    ex.submit(_screen_one, idx, tp_lvs, g_lvs, e_lvs)
                    for idx, (tp_lvs, g_lvs, e_lvs) in enumerate(candidates)
                ]
                done = 0
                for fut in as_completed(futs):
                    idx, sc, fkey, sp_tup, local_cache = fut.result()
                    shared_eval_cache.update(local_cache)
                    scored_splits.append((sc, 1 if fkey == init_full_key else 0, -idx, sp_tup))
                    done += 1
                    if progress_cb is not None:
                        label = "layouts" if explore_lv2_tp_variants else "Factory splits"
                        progress_cb(f"Screening {label} ({done}/{len(candidates)} complete)...")
        else:
            for idx, (tp_lvs, g_lvs, e_lvs) in enumerate(candidates):
                tp_tup = tuple(sorted(tp_lvs, reverse=True))
                sp_key = _split_key(g_lvs, e_lvs)
                fkey = (tp_tup, sp_key[0], sp_key[1])
                if progress_cb is not None:
                    progress_cb(
                        f"Screening {idx + 1}/{len(candidates)}: "
                        f"{_format_layout_choice(tp_tup, sp_key, explore_lv2_tp_variants)}..."
                    )
                cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs, tp_levels=tp_lvs)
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
                scored_splits.append((sc, 1 if fkey == init_full_key else 0, -idx, (tp_lvs, g_lvs, e_lvs)))

        scored_splits.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        finalists = [item[3] for item in scored_splits[:limit]]
        finalist_keys = {
            (tuple(sorted(tp, reverse=True)), _split_key(g, e)[0], _split_key(g, e)[1])
            for tp, g, e in finalists
        }
        if init_full_key not in finalist_keys:
            finalists.append((list(init_tp), list(init_gold), list(init_exp)))

    fin_workers = min(len(finalists), total_workers)
    inner_workers = max(1, total_workers // fin_workers)
    eval_cache_seed = dict(shared_eval_cache)

    def _solve_finalist(
        idx: int, tp_lvs: list[int], g_lvs: list[int], e_lvs: list[int]
    ) -> tuple[
        int,
        tuple[int, ...],
        tuple[tuple[int, ...], tuple[int, ...]],
        dict[str, Any],
        float,
        TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation,
    ]:
        tp_tup = tuple(sorted(tp_lvs, reverse=True))
        ckey = _split_key(g_lvs, e_lvs)
        cand_cfg = rebuild_config_with_factory_split(config, g_lvs, e_lvs, tp_levels=tp_lvs)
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
            num_shifts, shift_hours = parse_cyclic_schedule(schedule)
            ev = optimize_cyclic_shifts(
                owned_ops,
                cand_cfg,
                shift_hours=shift_hours,
                num_shifts=num_shifts,
                focus=focus,
                drone_lmd_value=drone_val,
                eval_cache=local_cache,
                max_workers=inner_workers,
            )
        return idx, tp_tup, ckey, cand_cfg, drone_val, ev

    solved_finalists: list[
        tuple[
            int,
            tuple[int, ...],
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
            futs = [
                ex.submit(_solve_finalist, idx, tp_lvs, g_lvs, e_lvs)
                for idx, (tp_lvs, g_lvs, e_lvs) in enumerate(finalists)
            ]
            done = 0
            for fut in as_completed(futs):
                solved_finalists.append(fut.result())
                done += 1
                if progress_cb is not None:
                    progress_cb(f"Solving finalists in parallel ({done}/{len(finalists)} complete)...")
        solved_finalists.sort(key=lambda item: item[0])
    else:
        for idx, (tp_lvs, g_lvs, e_lvs) in enumerate(finalists):
            tp_tup = tuple(sorted(tp_lvs, reverse=True))
            ckey = _split_key(g_lvs, e_lvs)
            if progress_cb is not None:
                progress_cb(
                    f"Solving finalist {idx + 1}/{len(finalists)}: "
                    f"{_format_layout_choice(tp_tup, ckey, explore_lv2_tp_variants)}..."
                )
            solved_finalists.append(_solve_finalist(idx, tp_lvs, g_lvs, e_lvs))

    best_rank: tuple[int, float, int] | None = None
    best_ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation | None = None
    best_cfg: dict[str, Any] = config
    best_drone_val = 0.0
    best_tp_key = init_tp_key
    best_key = init_key

    for _idx, tp_tup, ckey, cand_cfg, drone_val, ev in solved_finalists:
        feasible = (
            ev.fully_sustainable
            if isinstance(ev, FullTwoShiftEvaluation)
            else ev.steady_state_feasible
        )
        is_init = 1 if (tp_tup, ckey[0], ckey[1]) == init_full_key else 0
        rank = (1 if feasible else 0, round(ev.objective_per_hour, 6), is_init)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_ev = ev
            best_cfg = cand_cfg
            best_drone_val = drone_val
            best_tp_key = tp_tup
            best_key = ckey

    assert best_ev is not None
    return AutoSplitResult(
        evaluation=best_ev,
        config=best_cfg,
        drone_lmd_value=best_drone_val,
        tested_splits=len(candidates),
        full_solved_splits=len(finalists),
        initial_split=init_key,
        chosen_split=best_key,
        initial_tp_levels=init_tp_key,
        chosen_tp_levels=best_tp_key,
        explore_lv2_tp_variants=explore_lv2_tp_variants,
    )
