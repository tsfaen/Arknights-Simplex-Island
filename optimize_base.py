"""CLI entrypoint for Simplex Island."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from convert_krooster import convert_krooster_to_csv
from src.cyclic_optimizer import CYCLIC_SCHEDULES, optimize_cyclic_shifts, parse_cyclic_schedule
from src.evaluator import (
    FullCyclicEvaluation,
    FullShiftEvaluation,
    FullTwoShiftEvaluation,
    ShiftEvaluation,
    TwoShiftEvaluation,
    compute_drone_value,
)
from src.full_base_optimizer import optimize_two_shifts_stage2
from src.layout import (
    LAYOUT_PRESETS,
    apply_layout_preset,
    build_full_base_config,
    build_layout_config,
    extract_layout_levels,
    format_layout_summary,
    parse_level_list,
)
from src.optimizer import optimize_two_shifts
from src.roster import OwnedOperator, generate_roster_template, load_roster
from src.skills import DORM_RECOVERY_BY_LEVEL
from src.split_optimizer import optimize_with_auto_factory_split

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "base_config.json"
DEFAULT_DB = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _parse_dorm_levels(spec: str) -> list[int]:
    """Parse comma-separated Dormitory levels (1..5, or 'none' -> [])."""
    text = spec.strip().lower()
    if text in ("", "none", "0"):
        return []
    levels: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        lv = int(token)
        if lv not in (1, 2, 3, 4, 5):
            raise ValueError(f"Invalid Dormitory level '{token}'. Each level must be 1..5.")
        levels.append(lv)
    return levels


def _ordered_full_facilities(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all modeled facilities in in-game RIIC overview order."""
    facs = config["facilities"]
    ordered: list[dict[str, Any]] = []
    if facs.get("control_center"):
        ordered.append(facs["control_center"])
    if facs.get("reception"):
        ordered.append(facs["reception"])
    ordered.extend(facs.get("factories", []))
    ordered.extend(facs.get("trading_posts", []))
    ordered.extend(facs.get("power_plants", []))
    if facs.get("office"):
        ordered.append(facs["office"])
    ordered.extend(facs.get("dormitories", []))
    return ordered


def _format_op_list(
    ops: tuple[OwnedOperator, ...],
    drains: tuple[float, ...],
    include_drain: bool = True,
) -> str:
    if not ops:
        return "(empty)"
    if not include_drain:
        return ", ".join(f"{op.name} [E{op.elite}]" for op in ops)
    return ", ".join(f"{op.name} [E{op.elite}] ({d:.2f}/hr)" for op, d in zip(ops, drains))


def _format_room_output(r: Any, drone_rate_per_hour: float = 0.0, num_power_plants: int = 1) -> tuple[str, str]:
    """Return (efficiency_str, output_str) for any RoomEvaluation."""
    cap_tag = f" [CAP {r.hours_to_cap:.1f}h]" if getattr(r, "capped_by_storage", False) else ""
    if r.room_type == "TRADING":
        return f"{r.efficiency_pct:+6.1f}%", f"{r.lmd_per_hour:,.1f} LMD/hr ({r.gold_consumed_per_hour:.2f} Gold/hr){cap_tag}"
    if r.room_type == "MANUFACTURE":
        if r.product == "F_GOLD":
            return f"{r.efficiency_pct:+6.1f}%", f"{r.gold_produced_per_hour:.2f} Gold/hr ({r.gold_lmd_equiv_per_hour:,.1f} LMD-eq/hr){cap_tag}"
        return f"{r.efficiency_pct:+6.1f}%", f"{r.exp_per_hour:,.1f} EXP/hr{cap_tag}"
    if r.room_type == "POWER":
        room_drone = 10.0 * (1.0 + r.efficiency_pct / 100.0)
        return f"{r.efficiency_pct:+6.1f}%", f"{room_drone:.1f} drones/hr"
    if r.room_type == "DORMITORY":
        return "   —   ", "Resting / Token Holder"
    if r.room_type == "CONTROL":
        return f"{r.efficiency_pct:+6.1f}%" if r.efficiency_pct else "   —   ", "Global & Synergy Buffs"
    if r.room_type == "HIRE":
        return f"{r.efficiency_pct:+6.1f}%" if r.efficiency_pct else "   —   ", "Recruitment / Base Tokens"
    if r.room_type == "MEETING":
        return f"{r.efficiency_pct:+6.1f}%" if r.efficiency_pct else "   —   ", "Clue Speed / Base Tokens"
    return "   —   ", f"{drone_rate_per_hour:.1f} drones/hr" if num_power_plants and r.room_type == "POWER" else "—"


def _print_shift_table(title: str, shift: ShiftEvaluation, config: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    all_facs = list(config["facilities"]["trading_posts"]) + list(config["facilities"]["factories"])
    for fac in all_facs:
        fid = fac["id"]
        r = shift.rooms[fid]
        eff_str, out_str = _format_room_output(r)
        print(
            f"  {fac['name']:<30} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
            f"| Eff: {eff_str} | {out_str:<36} "
            f"| Ops: {_format_op_list(r.operators, r.drains_per_hour)}"
        )


def _print_full_shift_table(title: str, shift: FullShiftEvaluation, config: dict[str, Any]) -> None:
    tok = shift.tokens
    print(f"\n=== {title} ===")
    print(
        f"  Tokens: PI={tok.perception_info} | WP={tok.worldly_plight} | SR={tok.soundless_resonance} "
        f"| MM={tok.monster_meal} | Felvine={tok.felvine} | Dorms={tok.dorm_operators_count} "
        f"| Drones={shift.drone_rate_per_hour:.1f}/hr"
    )
    all_facs = _ordered_full_facilities(config)
    num_pp = len(config["facilities"].get("power_plants", []))
    for fac in all_facs:
        fid = fac["id"]
        if fid not in shift.rooms:
            continue
        r = shift.rooms[fid]
        eff_str, out_str = _format_room_output(r, shift.drone_rate_per_hour, num_pp)
        is_dorm = r.room_type == "DORMITORY"
        print(
            f"  {fac['name']:<30} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
            f"| Eff: {eff_str} | {out_str:<36} "
            f"| Ops: {_format_op_list(r.operators, r.drains_per_hour, include_drain=not is_dorm)}"
        )


def _serialize_room_map(
    rooms: dict[str, Any],
    facs_list: list[dict[str, Any]],
) -> dict[str, Any]:
    rooms_out: dict[str, Any] = {}
    for fac in facs_list:
        fid = fac["id"]
        if fid not in rooms:
            continue
        r = rooms[fid]
        entry: dict[str, Any] = {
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
        if r.room_type in ("TRADING", "MANUFACTURE"):
            entry["capped_by_storage"] = bool(getattr(r, "capped_by_storage", False))
            htc = getattr(r, "hours_to_cap", 0.0)
            if isinstance(htc, (int, float)) and htc > 0.0 and htc != float("inf"):
                entry["hours_to_cap"] = round(htc, 2)
        rooms_out[fid] = entry
    return rooms_out


def _eval_to_dict(
    ev: TwoShiftEvaluation,
    config: dict[str, Any],
    focus: str = "parity",
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> dict[str, Any]:
    all_facs = list(config["facilities"]["trading_posts"]) + list(config["facilities"]["factories"])

    def serialize_shift(sh: ShiftEvaluation) -> dict[str, Any]:
        return {
            "max_drain_per_hour": sh.max_drain_per_hour,
            "trading_lmd_per_hour": round(sh.trading_lmd_per_hour, 2),
            "gold_consumed_per_hour": round(sh.gold_consumed_per_hour, 4),
            "gold_produced_per_hour": round(sh.gold_produced_per_hour, 4),
            "exp_per_hour": round(sh.exp_per_hour, 2),
            "rooms": _serialize_room_map(sh.rooms, all_facs),
        }

    return {
        "scope": "tp_factory",
        "schedule": "2shift",
        "layout": format_layout_summary(config),
        "focus": focus,
        "auto_factory_split": bool(auto_factory_split),
        "explore_lv2_tp_variants": bool(explore_lv2_tp_variants),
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


def _serialize_full_shift(sh: FullShiftEvaluation, all_facs: list[dict[str, Any]]) -> dict[str, Any]:
    tok = sh.tokens
    return {
        "max_production_drain_per_hour": sh.max_production_drain_per_hour,
        "max_cc_drain_per_hour": sh.max_cc_drain_per_hour,
        "trading_lmd_per_hour": round(sh.trading_lmd_per_hour, 2),
        "gold_consumed_per_hour": round(sh.gold_consumed_per_hour, 4),
        "gold_produced_per_hour": round(sh.gold_produced_per_hour, 4),
        "exp_per_hour": round(sh.exp_per_hour, 2),
        "drone_rate_per_hour": round(sh.drone_rate_per_hour, 2),
        "tokens": {
            "perception_info": tok.perception_info,
            "worldly_plight": tok.worldly_plight,
            "soundless_resonance": tok.soundless_resonance,
            "monster_meal": tok.monster_meal,
            "felvine": tok.felvine,
            "ursus_beverage": tok.ursus_beverage,
            "dorm_operators_count": tok.dorm_operators_count,
        },
        "rooms": _serialize_room_map(sh.rooms, all_facs),
    }


def _drone_cycle_average_fields(ev: FullTwoShiftEvaluation | FullCyclicEvaluation) -> dict[str, Any]:
    is_cyclic = isinstance(ev, FullCyclicEvaluation)
    allocs: list[dict[str, Any]] = []
    for s in ev.drone_allocations:
        item: dict[str, Any] = {
            "target": s.target,
            "share_pct": round(s.share_pct, 1),
            "drones_per_day": round(s.drones_per_hour * 24.0, 1),
            "output_per_day": round(s.output_per_day, 2 if s.output_unit == "bars/d" else 1),
            "output_unit": s.output_unit,
        }
        if is_cyclic:
            item["drones_per_shift"] = round(s.drones_per_hour * ev.shift_hours, 1)
        allocs.append(item)
    return {
        "drone_rate_per_hour": round(ev.avg_drone_rate_per_hour, 2),
        "drone_bonus_per_hour": round(ev.drone_bonus_per_hour, 2),
        "drone_target_summary": ev.drone_target_summary,
        "drone_allocations": allocs,
        "drone_lmd_per_day": round(ev.drone_lmd_per_hour * 24.0, 1),
        "drone_gold_produced_per_day": round(ev.drone_gold_produced_per_hour * 24.0, 2),
        "drone_gold_consumed_per_day": round(ev.drone_gold_consumed_per_hour * 24.0, 2),
        "drone_exp_per_day": round(ev.drone_exp_per_hour * 24.0, 1),
        "total_trading_lmd_per_day": round(ev.total_trading_lmd_per_hour * 24.0, 1),
        "total_gold_produced_per_day": round(ev.total_gold_produced_per_hour * 24.0, 2),
        "total_gold_consumed_per_day": round(ev.total_gold_consumed_per_hour * 24.0, 2),
        "total_net_gold_per_day": round(ev.total_net_gold_per_hour * 24.0, 2),
        "total_exp_per_day": round(ev.total_exp_per_hour * 24.0, 1),
        "objective_per_hour": round(ev.objective_per_hour, 2),
    }


def _format_cli_production_block(
    ev: FullTwoShiftEvaluation | FullCyclicEvaluation,
    config: dict[str, Any],
    drone_val: float,
) -> str:
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
    tot_lmd_hr = ev.total_trading_lmd_per_hour
    tot_gp_hr = ev.total_gold_produced_per_hour
    tot_gc_hr = ev.total_gold_consumed_per_hour
    tot_net_day = ev.total_net_gold_per_hour * 24.0
    if abs(tot_net_day) < 0.005:
        tot_net_day = 0.0
    tot_exp_hr = ev.total_exp_per_hour
    tot_gp_lmd_eq_day = (
        tot_gp_hr * lmd_per_gold * 24.0
        if ev.drone_gold_produced_per_hour > 1e-6
        else ev.avg_gold_lmd_equiv_per_hour * 24.0
    )
    lmd_split = (
        f" | {ev.avg_trading_lmd_per_hour * 24.0:,.0f} base + {ev.drone_lmd_per_hour * 24.0:,.0f} drones"
        if ev.drone_lmd_per_hour > 1e-6
        else ""
    )
    gp_split = (
        f" | {ev.avg_gold_produced_per_hour * 24.0:.2f} base + {ev.drone_gold_produced_per_hour * 24.0:.2f} drones"
        if ev.drone_gold_produced_per_hour > 1e-6
        else ""
    )
    gc_split = (
        f" | {ev.avg_gold_consumed_per_hour * 24.0:.2f} base + {ev.drone_gold_consumed_per_hour * 24.0:.2f} drones"
        if ev.drone_gold_consumed_per_hour > 1e-6
        else ""
    )
    exp_split = (
        f" | {ev.avg_exp_per_hour * 24.0:,.0f} base + {ev.drone_exp_per_hour * 24.0:,.0f} drones"
        if ev.drone_exp_per_hour > 1e-6
        else ""
    )
    is_cyclic = isinstance(ev, FullCyclicEvaluation)
    per_shift_str = (
        f" | ~{ev.avg_drone_rate_per_hour * ev.shift_hours:.0f} per {ev.shift_hours:.0f}h shift"
        if is_cyclic
        else ""
    )
    if drone_val > 0.0 and ev.drone_allocations:
        split_lines = ["\n    Drone Split      :"]
        for s in ev.drone_allocations:
            out_str = f"{s.output_per_day:.1f}" if s.output_unit == "bars/d" else f"{s.output_per_day:,.0f}"
            shift_part = (
                f" (~{s.drones_per_hour * ev.shift_hours:.0f}/shift)"
                if is_cyclic
                else ""
            )
            split_lines.append(
                f"\n      - {s.target:<18}: {s.share_pct:3.0f}%  |  ~{s.drones_per_hour * 24.0:3.0f} drones/day{shift_part}  →  +{out_str} {s.output_unit}"
            )
        drone_block = "".join(split_lines)
    elif drone_val > 0.0 and ev.drone_target_summary:
        drone_block = f"\n    Drone Allocation : {ev.drone_target_summary}"
    else:
        drone_block = ""
    return (
        f"\n  Cycle-Weighted Daily Production (24h average):"
        f"\n    Trading Post LMD : {tot_lmd_hr * 24.0:,.0f} LMD/day ({tot_lmd_hr:,.1f}/hr{lmd_split})"
        f"\n    Pure Gold Made   : {tot_gp_hr * 24.0:.2f} bars/day ({tot_gp_hr:.2f}/hr, {tot_gp_lmd_eq_day:,.0f} LMD-eq/day{gp_split})"
        f"\n    Pure Gold Used   : {tot_gc_hr * 24.0:.2f} bars/day (Net: {tot_net_day:+.2f} bars/day{gc_split})"
        f"\n    Battle Records   : {tot_exp_hr * 24.0:,.0f} EXP/day ({tot_exp_hr:,.1f}/hr{exp_split})"
        f"\n    Drones Generated : {ev.avg_drone_rate_per_hour * 24.0:,.1f} drones/day ({ev.avg_drone_rate_per_hour:.1f}/hr{per_shift_str})"
        + drone_block
        + f"\n    Combined Score   : {ev.objective_per_hour:,.1f} value/hr"
    )


def _full_eval_to_dict(
    ev: FullTwoShiftEvaluation,
    config: dict[str, Any],
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> dict[str, Any]:
    all_facs = _ordered_full_facilities(config)
    return {
        "scope": "full_base",
        "schedule": "2shift",
        "layout": format_layout_summary(config),
        "power": config.get("power"),
        "focus": focus,
        "auto_factory_split": bool(auto_factory_split),
        "explore_lv2_tp_variants": bool(explore_lv2_tp_variants),
        "value_drones": drone_lmd_value > 0.0,
        "allow_tp_drones": bool(config.get("economics", {}).get("allow_tp_drones", True)),
        "drone_lmd_value": round(drone_lmd_value, 3),
        "timing": {
            "shift_a_hours": round(ev.shift_a_hours, 3),
            "shift_b_hours": round(ev.shift_b_hours, 3),
            "cycle_hours": round(ev.cycle_hours, 3),
            "shift_a_uptime_pct": round(100.0 * ev.shift_a_hours / ev.cycle_hours, 2),
            "bottleneck_operators_shift_a": list(ev.bottleneck_operators_a),
            "steady_state_feasible": ev.steady_state_feasible,
            "max_shift_b_morale_used": round(ev.max_shift_b_morale_used, 2),
            "shift_a_draining_ops": ev.shift_a_draining_ops,
            "shift_b_draining_ops": ev.shift_b_draining_ops,
            "dorm_capacity": ev.dorm_capacity,
            "dorm_capacity_feasible": ev.dorm_capacity_feasible,
            "fully_sustainable": ev.fully_sustainable,
        },
        "cycle_averages": {
            "trading_lmd_per_hour": round(ev.avg_trading_lmd_per_hour, 2),
            "trading_lmd_per_day": round(ev.avg_trading_lmd_per_hour * 24.0, 1),
            "gold_produced_per_hour": round(ev.avg_gold_produced_per_hour, 4),
            "gold_consumed_per_hour": round(ev.avg_gold_consumed_per_hour, 4),
            "net_gold_per_day": round(ev.avg_net_gold_per_hour * 24.0, 2),
            "exp_per_hour": round(ev.avg_exp_per_hour, 2),
            "exp_per_day": round(ev.avg_exp_per_hour * 24.0, 1),
            **_drone_cycle_average_fields(ev),
        },
        "shift_a": _serialize_full_shift(ev.shift_a, all_facs),
        "shift_b": _serialize_full_shift(ev.shift_b, all_facs),
    }


def _cyclic_eval_to_dict(
    ev: FullCyclicEvaluation,
    config: dict[str, Any],
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> dict[str, Any]:
    all_facs = _ordered_full_facilities(config)
    return {
        "scope": "full_base",
        "schedule": f"{ev.num_shifts}x{int(ev.shift_hours)}h",
        "layout": format_layout_summary(config),
        "power": config.get("power"),
        "focus": focus,
        "auto_factory_split": bool(auto_factory_split),
        "explore_lv2_tp_variants": bool(explore_lv2_tp_variants),
        "value_drones": drone_lmd_value > 0.0,
        "allow_tp_drones": bool(config.get("economics", {}).get("allow_tp_drones", True)),
        "drone_lmd_value": round(drone_lmd_value, 3),
        "timing": {
            "num_shifts": ev.num_shifts,
            "shift_hours": round(ev.shift_hours, 3),
            "cycle_hours": round(ev.cycle_hours, 3),
            "steady_state_feasible": ev.steady_state_feasible,
            "min_morale_seen": round(ev.min_morale_seen, 3),
            "max_dorm_used": ev.max_dorm_used,
            "dorm_capacity": ev.dorm_capacity,
            "morale_violations": list(ev.morale_violations),
        },
        "cycle_averages": {
            "trading_lmd_per_hour": round(ev.avg_trading_lmd_per_hour, 2),
            "trading_lmd_per_day": round(ev.avg_trading_lmd_per_hour * 24.0, 1),
            "gold_produced_per_hour": round(ev.avg_gold_produced_per_hour, 4),
            "gold_consumed_per_hour": round(ev.avg_gold_consumed_per_hour, 4),
            "net_gold_per_day": round(ev.avg_net_gold_per_hour * 24.0, 2),
            "exp_per_hour": round(ev.avg_exp_per_hour, 2),
            "exp_per_day": round(ev.avg_exp_per_hour * 24.0, 1),
            **_drone_cycle_average_fields(ev),
        },
        "shifts": [_serialize_full_shift(sh, all_facs) for sh in ev.shifts],
    }


def _serialize_any_eval(
    ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation,
    config: dict[str, Any],
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> dict[str, Any]:
    if isinstance(ev, FullCyclicEvaluation):
        return _cyclic_eval_to_dict(
            ev,
            config,
            focus=focus,
            drone_lmd_value=drone_lmd_value,
            auto_factory_split=auto_factory_split,
            explore_lv2_tp_variants=explore_lv2_tp_variants,
        )
    if isinstance(ev, FullTwoShiftEvaluation):
        return _full_eval_to_dict(
            ev,
            config,
            focus=focus,
            drone_lmd_value=drone_lmd_value,
            auto_factory_split=auto_factory_split,
            explore_lv2_tp_variants=explore_lv2_tp_variants,
        )
    return _eval_to_dict(
        ev,
        config,
        focus=focus,
        auto_factory_split=auto_factory_split,
        explore_lv2_tp_variants=explore_lv2_tp_variants,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Simplex Island — Exact full-base and cyclic multi-shift RIIC optimizer."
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
        "--scope",
        choices=("full_base", "tp_factory"),
        default="full_base",
        help="Optimization scope: 'full_base' (default: CC, Power, Office, Reception, Dorms, TP, Fac) or 'tp_factory'.",
    )
    parser.add_argument(
        "--schedule",
        choices=("2shift", *CYCLIC_SCHEDULES.keys()),
        default=None,
        help="Shift schedule: '3x12h' (cyclic 36h, default for full_base), '3x8h' (24h), '4x6h' (24h), '4x8h' (32h), '4x12h' (48h), or '2shift' (default for tp_factory).",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(LAYOUT_PRESETS.keys()),
        help="Base layout preset (default: 252_max_right). Use --tp-levels, --gold-levels, and --exp-levels for a custom base.",
    )
    parser.add_argument("--tp-levels", type=str, help="Comma-separated Trading Post levels (e.g. '3,3' or 'none').")
    parser.add_argument("--gold-levels", type=str, help="Comma-separated Pure Gold Factory levels (e.g. '3,3' or 'none').")
    parser.add_argument("--exp-levels", type=str, help="Comma-separated EXP Factory levels (e.g. '3,2,2' or 'none').")
    parser.add_argument("--power-levels", type=str, help="Comma-separated Power Plant levels (e.g. '3,3' or '3,3,3').")
    parser.add_argument("--dorm-levels", type=str, help="Comma-separated Dormitory levels 1..5 (e.g. '1,1,1,1' or '5,5,5,5').")
    parser.add_argument("--office-level", type=int, choices=(1, 2, 3), default=3, help="HR Office level (1-3).")
    parser.add_argument("--reception-level", type=int, choices=(1, 2, 3), default=3, help="Reception Room level (1-3).")
    parser.add_argument("--workshop-level", type=int, choices=(1, 2, 3), default=3, help="Workshop level (1-3).")
    parser.add_argument("--training-level", type=int, choices=(1, 2, 3), default=3, help="Training Room level (1-3).")
    parser.add_argument(
        "--mode",
        choices=("cycle_avg", "greedy_shift_a"),
        default="cycle_avg",
        help="2-shift optimization mode: 'cycle_avg' or 'greedy_shift_a'.",
    )
    parser.add_argument(
        "--focus",
        choices=("exp", "lean_exp", "parity", "lean_gold", "gold"),
        default="lean_gold",
        help="Production Focus: 'exp' (4:1 EXP), 'lean_exp' (2:1 EXP), 'parity' (1:1), 'lean_gold' (default: 2:1 LMD/Gold), or 'gold' (4:1 LMD/Gold).",
    )
    parser.add_argument(
        "--value-drones",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Price Power Plant drones into the optimization objective (3 min = 0.05 hr of base production per drone; on by default for full_base, disable with --no-value-drones).",
    )
    parser.add_argument(
        "--drone-target",
        choices=("all", "factories"),
        default="factories",
        help="Where valued drones may be spent: 'factories' (default: cover Gold deficit, then send leftover drones to EXP) or 'all' (Gold/EXP Factories and Trading Posts).",
    )
    parser.add_argument(
        "--auto-factory-split",
        action="store_true",
        default=False,
        help="Search all unique Gold/EXP assignments of your configured Factory levels to maximize the active objective (off by default).",
    )
    parser.add_argument(
        "--explore-lv2-tp-variants",
        action="store_true",
        default=False,
        help="Requires --auto-factory-split. Explore bidirectional power-neutral Lv.2 <-> Lv.3 Trading Post and Factory level variants within the existing Power budget without altering Power Plants, Dormitories, or right-side rooms.",
    )
    parser.add_argument("--dorm-recovery", type=float, help="Override dorm recovery rate (morale/hr).")
    parser.add_argument("--output", type=Path, help="Optional JSON path to save full optimization output.")
    parser.add_argument("--generate-template", type=Path, help="Generate a roster CSV template at the given path and exit.")
    parser.add_argument("--default-owned", action="store_true", help="When generating a template, mark all operators owned at max elite.")
    parser.add_argument("--only-tf", action="store_true", help="When generating a template, include only Trading/Factory operators.")
    parser.add_argument("--show-skills", action="store_true", help="Print resolved active Trading/Factory skills for each operator in --roster.")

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

    if args.schedule is None:
        args.schedule = "3x12h" if args.scope == "full_base" else "2shift"

    if args.scope == "tp_factory" and args.schedule != "2shift":
        parser.error("Cyclic schedules ('3x12h', '3x8h', '4x6h', '4x8h', '4x12h') require --scope full_base.")

    if args.explore_lv2_tp_variants and not args.auto_factory_split:
        parser.error("--explore-lv2-tp-variants requires --auto-factory-split.")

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

    cur_tp, cur_gold, cur_exp = extract_layout_levels(config)
    tp_lvs = parse_level_list(args.tp_levels) if args.tp_levels is not None else cur_tp
    gold_lvs = parse_level_list(args.gold_levels) if args.gold_levels is not None else cur_gold
    exp_lvs = parse_level_list(args.exp_levels) if args.exp_levels is not None else cur_exp

    if args.scope == "full_base":
        power_lvs = parse_level_list(args.power_levels) if args.power_levels is not None else None
        dorm_lvs = _parse_dorm_levels(args.dorm_levels) if args.dorm_levels is not None else [1, 1, 1, 1]
        config = build_full_base_config(
            config,
            tp_lvs,
            gold_lvs,
            exp_lvs,
            power_levels=power_lvs,
            dorm_levels=dorm_lvs,
            office_level=args.office_level,
            reception_level=args.reception_level,
            workshop_level=args.workshop_level,
            training_level=args.training_level,
        )
        pwr = config["power"]
        if not pwr["is_valid"]:
            print(
                f"WARNING: Base power budget exceeded ({pwr['power_used']}/{pwr['power_supply']}, "
                f"surplus {pwr['power_surplus']})."
            )
    elif args.tp_levels is not None or args.gold_levels is not None or args.exp_levels is not None:
        config = build_layout_config(config, tp_lvs, gold_lvs, exp_lvs)

    if args.dorm_recovery is not None:
        config["morale"]["dorm_recovery_per_hour"] = float(args.dorm_recovery)
    elif args.scope == "full_base" and args.dorm_levels is not None:
        dorm_lvs_active = [int(d["level"]) for d in config["facilities"].get("dormitories", [])]
        if dorm_lvs_active:
            config["morale"]["dorm_recovery_per_hour"] = round(
                sum(DORM_RECOVERY_BY_LEVEL[lv] for lv in dorm_lvs_active) / len(dorm_lvs_active),
                2,
            )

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

    config.setdefault("economics", {})["allow_tp_drones"] = args.drone_target == "all"

    split_res = None
    if args.auto_factory_split:
        split_res = optimize_with_auto_factory_split(
            owned_ops,
            config,
            scope=args.scope,
            schedule=args.schedule,
            mode=args.mode,
            focus=args.focus,
            value_drones=args.value_drones,
            explore_lv2_tp_variants=args.explore_lv2_tp_variants,
        )
        ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation = split_res.evaluation
        config = split_res.config
        drone_val = split_res.drone_lmd_value
    else:
        drone_val = (
            compute_drone_value(config, focus=args.focus)
            if (args.scope == "full_base" and args.value_drones)
            else 0.0
        )

    drone_tag = (
        (
            f", value_drones=on/factories_only ({drone_val:.2f}/drone)"
            if not config.get("economics", {}).get("allow_tp_drones", True)
            else f", value_drones=on ({drone_val:.2f}/drone)"
        )
        if drone_val > 0.0
        else ""
    )
    split_tag = (
        ", auto_factory_split=on, lv2_tp_variants=on"
        if (args.auto_factory_split and args.explore_lv2_tp_variants)
        else (", auto_factory_split=on" if args.auto_factory_split else "")
    )

    def _split_line() -> str:
        if split_res is None:
            return ""
        g_s = ",".join(str(x) for x in split_res.chosen_split[0]) if split_res.chosen_split[0] else "none"
        e_s = ",".join(str(x) for x in split_res.chosen_split[1]) if split_res.chosen_split[1] else "none"
        if split_res.explore_lv2_tp_variants:
            tp_s = ",".join(str(x) for x in split_res.chosen_tp_levels) if split_res.chosen_tp_levels else "none"
            return (
                f"  Auto Factory Split: TP [{tp_s}] | Gold [{g_s}] | EXP [{e_s}] "
                f"(best of {split_res.tested_splits} unique layouts)\n"
            )
        return f"  Auto Factory Split: Gold [{g_s}] | EXP [{e_s}] (best of {split_res.tested_splits} unique splits)\n"

    if args.scope == "tp_factory":
        if split_res is None:
            ev = optimize_two_shifts(
                owned_ops, config, mode=args.mode, focus=args.focus
            )
        print(
            f"\n=== {format_layout_summary(config)} Two-Shift Summary (scope=tp_factory, mode={args.mode}, focus={args.focus}{split_tag}) ==="
        )
        if split_res is not None:
            print(_split_line(), end="")
        print(
            f"  Shift A duration : {ev.shift_a_hours:.2f} hr ({100.0 * ev.shift_a_hours / ev.cycle_hours:.1f}% of cycle) "
            f"| Bottleneck: {', '.join(ev.bottleneck_operators_a) or 'None'}"
        )
        print(
            f"  Shift B duration : {ev.shift_b_hours:.2f} hr (dorm recovery @ {config['morale']['dorm_recovery_per_hour']}/hr) "
            f"| Max Shift B morale drained: {ev.max_shift_b_morale_used:.2f}/24.0 | Steady-state OK: {ev.steady_state_feasible}"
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
    elif args.schedule == "2shift":
        if split_res is None:
            ev = optimize_two_shifts_stage2(
                owned_ops, config, mode=args.mode, focus=args.focus, drone_lmd_value=drone_val
            )
        pwr = config["power"]
        print(
            f"\n=== {format_layout_summary(config)} Full-Base Two-Shift Summary "
            f"(Power {pwr['power_used']}/{pwr['power_supply']}, mode={args.mode}, focus={args.focus}{drone_tag}{split_tag}) ==="
        )
        if split_res is not None:
            print(_split_line(), end="")
        print(
            f"  Shift A duration : {ev.shift_a_hours:.2f} hr ({100.0 * ev.shift_a_hours / ev.cycle_hours:.1f}% of cycle) "
            f"| Bottleneck: {', '.join(ev.bottleneck_operators_a) or 'None'}"
        )
        dorm_status = (
            "OK"
            if ev.dorm_capacity_feasible
            else "OVERFLOW — use --schedule 3x12h, 3x8h, 4x6h, 4x8h, or 4x12h for 20-slot sustainability"
        )
        print(
            f"  Shift B duration : {ev.shift_b_hours:.2f} hr (dorm recovery @ {config['morale']['dorm_recovery_per_hour']}/hr) "
            f"| Max Shift B morale drained: {ev.max_shift_b_morale_used:.2f}/24.0 | Morale Timing OK: {ev.steady_state_feasible}"
        )
        print(f"  Dorm Beds Needed : {ev.peak_draining_ops}/{ev.dorm_capacity} ({dorm_status})")
        print(f"  Full Cycle Time  : {ev.cycle_hours:.2f} hr")
        print(_format_cli_production_block(ev, config, drone_val))
        _print_full_shift_table(f"Shift A (Run for {ev.shift_a_hours:.2f} hr)", ev.shift_a, config)
        _print_full_shift_table(f"Shift B (Run for {ev.shift_b_hours:.2f} hr)", ev.shift_b, config)
    else:
        num_shifts, shift_hours = parse_cyclic_schedule(args.schedule)
        if split_res is None:
            ev = optimize_cyclic_shifts(
                owned_ops,
                config,
                shift_hours=shift_hours,
                num_shifts=num_shifts,
                focus=args.focus,
                drone_lmd_value=drone_val,
            )
        pwr = config["power"]
        print(
            f"\n=== {format_layout_summary(config)} Cyclic {ev.num_shifts}×{int(ev.shift_hours)}h Summary "
            f"(Power {pwr['power_used']}/{pwr['power_supply']}, focus={args.focus}{drone_tag}{split_tag}) ==="
        )
        if split_res is not None:
            print(_split_line(), end="")
        print(
            f"  Cycle Structure  : {ev.num_shifts}×{ev.shift_hours:.0f}h ({ev.cycle_hours:.0f}h cycle) "
            f"| 10-Cycle Steady-State OK: {ev.steady_state_feasible} "
            f"| Min Morale: {ev.min_morale_seen:.2f}/24.0 "
            f"| Dorms: {ev.max_dorm_used}/{ev.dorm_capacity}"
        )
        if ev.morale_violations:
            print(f"  Violations       : {', '.join(ev.morale_violations)}")
        print(_format_cli_production_block(ev, config, drone_val))
        for idx, sh in enumerate(ev.shifts, start=1):
            _print_full_shift_table(
                f"Shift {idx} ({ev.shift_hours:.0f} hr | {sh.instant_value_per_hour:,.1f} value/hr)", sh, config
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(
                _serialize_any_eval(
                    ev,
                    config,
                    focus=args.focus,
                    drone_lmd_value=drone_val,
                    auto_factory_split=args.auto_factory_split,
                    explore_lv2_tp_variants=args.explore_lv2_tp_variants,
                ),
                f,
                indent=2,
            )
        print(f"\nSaved full JSON schedule to: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
