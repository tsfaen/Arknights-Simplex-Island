"""CLI entrypoint for Simplex Island."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from convert_krooster import convert_krooster_to_csv
from src.evaluator import ShiftEvaluation, TwoShiftEvaluation
from src.layout import (
    LAYOUT_PRESETS,
    apply_layout_preset,
    build_layout_config,
    extract_layout_levels,
    format_layout_summary,
    parse_level_list,
)
from src.optimizer import optimize_two_shifts
from src.roster import OwnedOperator, generate_roster_template, load_roster

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "base_config.json"
DEFAULT_DB = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _format_op_list(ops: tuple[OwnedOperator, ...], drains: tuple[float, ...]) -> str:
    if not ops:
        return "(empty)"
    return ", ".join(f"{op.name} [E{op.elite}] ({d:.2f}/hr)" for op, d in zip(ops, drains))


def _print_shift_table(title: str, shift: ShiftEvaluation, config: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    all_facs = list(config["facilities"]["trading_posts"]) + list(config["facilities"]["factories"])
    for fac in all_facs:
        fid = fac["id"]
        r = shift.rooms[fid]
        if r.room_type == "TRADING":
            out_str = f"{r.lmd_per_hour:,.1f} LMD/hr ({r.gold_consumed_per_hour:.2f} Gold/hr)"
        elif r.product == "F_GOLD":
            out_str = f"{r.gold_produced_per_hour:.2f} Gold/hr ({r.gold_lmd_equiv_per_hour:,.1f} LMD-eq/hr)"
        else:
            out_str = f"{r.exp_per_hour:,.1f} EXP/hr"

        print(
            f"  {fac['name']:<30} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
            f"| Eff: {r.efficiency_pct:+6.1f}% | {out_str:<36} "
            f"| Ops: {_format_op_list(r.operators, r.drains_per_hour)}"
        )


def _eval_to_dict(
    ev: TwoShiftEvaluation,
    config: dict[str, Any],
    focus: str = "parity",
) -> dict[str, Any]:
    all_facs = list(config["facilities"]["trading_posts"]) + list(config["facilities"]["factories"])

    def serialize_shift(sh: ShiftEvaluation) -> dict[str, Any]:
        rooms_out = {}
        for fac in all_facs:
            fid = fac["id"]
            r = sh.rooms[fid]
            rooms_out[fid] = {
                "name": fac["name"],
                "room_type": r.room_type,
                "level": r.level,
                "product": r.product,
                "efficiency_pct": r.efficiency_pct,
                "lmd_per_hour": round(r.lmd_per_hour, 2),
                "gold_consumed_per_hour": round(r.gold_consumed_per_hour, 4),
                "gold_produced_per_hour": round(r.gold_produced_per_hour, 4),
                "exp_per_hour": round(r.exp_per_hour, 2),
                "operators": [
                    {
                        "name": op.name,
                        "char_id": op.char_id,
                        "elite": op.elite,
                        "drain_per_hour": d,
                    }
                    for op, d in zip(r.operators, r.drains_per_hour)
                ],
            }
        return {
            "max_drain_per_hour": sh.max_drain_per_hour,
            "trading_lmd_per_hour": round(sh.trading_lmd_per_hour, 2),
            "gold_consumed_per_hour": round(sh.gold_consumed_per_hour, 4),
            "gold_produced_per_hour": round(sh.gold_produced_per_hour, 4),
            "exp_per_hour": round(sh.exp_per_hour, 2),
            "rooms": rooms_out,
        }

    return {
        "layout": format_layout_summary(config),
        "focus": focus,
        "timing": {
            "shift_a_hours": round(ev.shift_a_hours, 3),
            "shift_b_hours": round(ev.shift_b_hours, 3),
            "cycle_hours": round(ev.cycle_hours, 3),
            "shift_a_uptime_pct": round(100.0 * ev.shift_a_hours / ev.cycle_hours, 2),
            "bottleneck_operators_shift_a": list(ev.bottleneck_operators_a),
            "steady_state_feasible": ev.steady_state_feasible,
            "max_shift_b_morale_used": round(ev.max_shift_b_morale_used, 2),
        },
        "cycle_averages": {
            "trading_lmd_per_hour": round(ev.avg_trading_lmd_per_hour, 2),
            "trading_lmd_per_day": round(ev.avg_trading_lmd_per_hour * 24.0, 1),
            "gold_produced_per_hour": round(ev.avg_gold_produced_per_hour, 4),
            "gold_consumed_per_hour": round(ev.avg_gold_consumed_per_hour, 4),
            "net_gold_per_day": round(ev.avg_net_gold_per_hour * 24.0, 2),
            "exp_per_hour": round(ev.avg_exp_per_hour, 2),
            "exp_per_day": round(ev.avg_exp_per_hour * 24.0, 1),
            "objective_per_hour": round(ev.objective_per_hour, 2),
        },
        "shift_a": serialize_shift(ev.shift_a),
        "shift_b": serialize_shift(ev.shift_b),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simplex Island — Exact 2-shift base optimizer."
    )
    parser.add_argument("--roster", type=Path, help="Path to owned operators roster (.csv or .json).")
    parser.add_argument(
        "--krooster-url",
        type=str,
        help="Public Krooster profile URL (e.g. https://krooster.com/u/<username>) to fetch, convert, and optimize.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to base_config.json.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to operators_base_skills.json.")
    parser.add_argument(
        "--preset",
        choices=tuple(LAYOUT_PRESETS.keys()),
        help="Base layout preset (default: 252_max_right). Use --tp-levels, --gold-levels, and --exp-levels to configure a custom base.",
    )
    parser.add_argument(
        "--tp-levels",
        type=str,
        help="Comma-separated Trading Post levels (e.g. '3,3' or '3,2' or 'none').",
    )
    parser.add_argument(
        "--gold-levels",
        type=str,
        help="Comma-separated Pure Gold Factory levels (e.g. '3,3' or 'none').",
    )
    parser.add_argument(
        "--exp-levels",
        type=str,
        help="Comma-separated EXP Factory levels (e.g. '3,2,2' or 'none').",
    )
    parser.add_argument(
        "--mode",
        choices=("cycle_avg", "greedy_shift_a"),
        default="cycle_avg",
        help="Optimization mode: 'cycle_avg' (maximize 24h average) or 'greedy_shift_a' (best Shift A first).",
    )
    parser.add_argument(
        "--gold-mode",
        choices=("uncapped", "balanced"),
        default="uncapped",
        help="'uncapped' assumes gold reserves/drones cover deficits; 'balanced' penalizes TP LMD if gold runs dry.",
    )
    parser.add_argument(
        "--focus",
        choices=("parity", "gold", "exp"),
        default="parity",
        help="Production Focus: 'parity' (default 1:1), 'gold' (prioritize Pure Gold), or 'exp' (prioritize EXP).",
    )
    parser.add_argument("--dorm-recovery", type=float, help="Override dorm recovery rate (morale/hr).")
    parser.add_argument("--output", type=Path, help="Optional JSON path to save full optimization output.")
    parser.add_argument(
        "--generate-template",
        type=Path,
        help="Generate a roster CSV template at the given path and exit.",
    )
    parser.add_argument(
        "--default-owned",
        action="store_true",
        help="When generating a template, mark all operators as owned=true at max elite.",
    )
    parser.add_argument(
        "--only-tf",
        action="store_true",
        help="When generating a template, include only operators with Trading or Factory skills.",
    )
    parser.add_argument(
        "--show-skills",
        action="store_true",
        help="Print resolved active Trading/Factory skills for each operator in --roster.",
    )

    args = parser.parse_args(argv)

    if args.generate_template:
        count = generate_roster_template(
            db_path=args.db,
            output_csv=args.generate_template,
            default_owned=args.default_owned,
            only_trading_factory=args.only_tf,
        )
        print(f"Generated roster template with {count} operators at: {args.generate_template}")
        return 0

    if args.krooster_url:
        target_csv = args.roster or (PROJECT_ROOT / "config" / "my_roster.csv")
        written, skipped = convert_krooster_to_csv(args.krooster_url, target_csv, args.db)
        print(f"Fetched & converted {written} owned operators from {args.krooster_url} -> {target_csv} (skipped {skipped})")
        args.roster = target_csv

    if not args.roster:
        parser.error("--roster or --krooster-url is required unless --generate-template is specified.")

    with args.config.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if args.preset:
        config = apply_layout_preset(config, args.preset)

    if args.tp_levels is not None or args.gold_levels is not None or args.exp_levels is not None:
        cur_tp, cur_gold, cur_exp = extract_layout_levels(config)
        tp_lvs = parse_level_list(args.tp_levels) if args.tp_levels is not None else cur_tp
        gold_lvs = parse_level_list(args.gold_levels) if args.gold_levels is not None else cur_gold
        exp_lvs = parse_level_list(args.exp_levels) if args.exp_levels is not None else cur_exp
        config = build_layout_config(config, tp_lvs, gold_lvs, exp_lvs)

    if args.dorm_recovery is not None:
        config["morale"]["dorm_recovery_per_hour"] = float(args.dorm_recovery)

    owned_ops = load_roster(args.roster, args.db)
    print(f"Loaded {len(owned_ops)} owned operators from {args.roster}")

    if args.show_skills:
        print("\n=== Resolved Active Trading/Factory Skills ===")
        for op in sorted(owned_ops, key=lambda o: (-o.rarity, o.name)):
            tf = [s for s in op.active_skills if s.room_type in ("TRADING", "MANUFACTURE")]
            if not tf:
                continue
            sk_str = " ; ".join(f"[{s.room_type}] {s.buff_name}: {s.description}" for s in tf)
            print(f"  {op.name} (E{op.elite} Lv{op.level}): {sk_str}")

    ev = optimize_two_shifts(
        owned_ops, config, mode=args.mode, gold_mode=args.gold_mode, focus=args.focus
    )

    print(
        f"\n=== {format_layout_summary(config)} Two-Shift Summary (mode={args.mode}, gold_mode={args.gold_mode}, focus={args.focus}) ==="
    )
    print(
        f"  Shift A duration : {ev.shift_a_hours:.2f} hr "
        f"({100.0 * ev.shift_a_hours / ev.cycle_hours:.1f}% of cycle) "
        f"| Bottleneck: {', '.join(ev.bottleneck_operators_a) or 'None'}"
    )
    print(
        f"  Shift B duration : {ev.shift_b_hours:.2f} hr "
        f"(dorm recovery @ {config['morale']['dorm_recovery_per_hour']}/hr) "
        f"| Max Shift B morale drained: {ev.max_shift_b_morale_used:.2f}/24.0 "
        f"| Steady-state OK: {ev.steady_state_feasible}"
    )
    print(f"  Full Cycle Time  : {ev.cycle_hours:.2f} hr")
    print(
        f"\n  Cycle-Weighted Daily Production (24h average):"
        f"\n    Trading Post LMD : {ev.avg_trading_lmd_per_hour * 24.0:,.0f} LMD/day ({ev.avg_trading_lmd_per_hour:,.1f}/hr)"
        f"\n    Pure Gold Made   : {ev.avg_gold_produced_per_hour * 24.0:.2f} bars/day ({ev.avg_gold_produced_per_hour:.2f}/hr, {ev.avg_gold_lmd_equiv_per_hour * 24.0:,.0f} LMD-eq/day)"
        f"\n    Pure Gold Used   : {ev.avg_gold_consumed_per_hour * 24.0:.2f} bars/day (Net: {ev.avg_net_gold_per_hour * 24.0:+.2f} bars/day)"
        f"\n    Battle Records   : {ev.avg_exp_per_hour * 24.0:,.0f} EXP/day ({ev.avg_exp_per_hour:,.1f}/hr)"
        f"\n    Combined Score   : {ev.objective_per_hour:,.1f} value/hr"
    )

    _print_shift_table(f"Shift A (Run for {ev.shift_a_hours:.2f} hr)", ev.shift_a, config)
    _print_shift_table(f"Shift B (Run for {ev.shift_b_hours:.2f} hr)", ev.shift_b, config)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(_eval_to_dict(ev, config, focus=args.focus), f, indent=2)
        print(f"\nSaved full JSON schedule to: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
