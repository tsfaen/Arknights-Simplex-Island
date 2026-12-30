"""Desktop GUI for Simplex Island.

Allows entering a public Krooster profile URL (or username / local CSV/JSON file),
defaulting to a 2-5-2 Max Right base layout with custom facility configuration
(Trading Posts, Factories, Power Plants, Dormitories, and right-side rooms),
running either Full Base (2-Shift, 3x12h, 3x8h, 4x6h, 4x8h, or 4x12h cyclic) or TP+Factory-only MILP
optimization, and viewing KPI metrics, per-shift station tables, and a copyable report.
"""

from __future__ import annotations

import ctypes
import json
import queue
import re
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from convert_krooster import convert_krooster_to_csv
from optimize_base import (
    _format_op_list,
    _format_room_output,
    _ordered_full_facilities,
    _serialize_any_eval,
)
from src.cyclic_optimizer import optimize_cyclic_shifts, parse_cyclic_schedule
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
    DEFAULT_LAYOUT_KEY,
    LAYOUT_PRESETS,
    build_full_base_config,
    build_layout_config,
    format_layout_summary,
    validate_base_power,
)
from src.optimizer import optimize_two_shifts
from src.profile_store import ProfileStore, derive_profile_name
from src.roster import OwnedOperator, load_roster
from src.skills import DORM_RECOVERY_BY_LEVEL, parse_dorm_skill
from src.split_optimizer import optimize_with_auto_factory_split

NEW_PROFILE_LABEL = "(New / Unsaved)"


def get_app_paths() -> tuple[Path, Path]:
    """Return (bundle_dir, runtime_dir) supporting both source and PyInstaller .exe."""
    if getattr(sys, "frozen", False):
        bundle_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        runtime_dir = Path(sys.executable).resolve().parent
    else:
        bundle_dir = Path(__file__).resolve().parent
        runtime_dir = bundle_dir
    return bundle_dir, runtime_dir


def resolve_resource(rel_path: str) -> Path:
    """Prefer external file next to executable if present, else bundled resource."""
    bundle_dir, runtime_dir = get_app_paths()
    ext_candidate = runtime_dir / rel_path
    if ext_candidate.exists():
        return ext_candidate
    return bundle_dir / rel_path


def normalize_krooster_input(raw: str) -> tuple[str, bool]:
    """Return (normalized_source, is_krooster_url_or_json_to_convert).

    Accepts:
      - Full URL: https://krooster.com/u/<username>
      - Domain URL without scheme: krooster.com/u/<username>
      - Bare Krooster username: <username> (if no local file with that path exists)
      - Local file path (.csv or .json)
    """
    text = raw.strip()
    if not text:
        raise ValueError("Please enter a Krooster profile link, username, or local file path.")

    if text.startswith(("http://", "https://")):
        return text, True

    if text.lower().startswith(("krooster.com/", "www.krooster.com/")):
        return f"https://{text}", True

    local_path = Path(text)
    if local_path.exists():
        if local_path.suffix.lower() == ".json":
            with local_path.open("r", encoding="utf-8-sig") as f:
                sample = json.load(f)
            if isinstance(sample, dict):
                return str(local_path), True
        return str(local_path), False

    if "/" not in text and "\\" not in text and "." not in text:
        return f"https://krooster.com/u/{text}", True

    raise FileNotFoundError(f"Could not find local file or valid Krooster URL: {text}")


SCHEDULE_CHOICES: tuple[tuple[str, str, str], ...] = (
    ("Full Base — 3×12h Cyclic (Default)", "full_base", "3x12h"),
    ("Full Base — 3×8h Cyclic (24h)", "full_base", "3x8h"),
    ("Full Base — 4×6h Cyclic (24h)", "full_base", "4x6h"),
    ("Full Base — 4×8h Cyclic (32h)", "full_base", "4x8h"),
    ("Full Base — 4×12h Cyclic (48h)", "full_base", "4x12h"),
    ("Full Base — 2-Shift Rotation", "full_base", "2shift"),
    ("TP + Factory Only — 2-Shift", "tp_factory", "2shift"),
)
LABEL_TO_SCHEDULE_CHOICE: dict[str, tuple[str, str]] = {
    label: (scope, schedule) for label, scope, schedule in SCHEDULE_CHOICES
}

FOCUS_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Max EXP (4:1)", "exp"),
    ("Lean EXP (2:1)", "lean_exp"),
    ("Parity (1:1)", "parity"),
    ("Lean LMD (2:1)", "lean_gold"),
    ("Max LMD (4:1)", "gold"),
)
DEFAULT_FOCUS_INDEX: int = 3  # "lean_gold" — Lean LMD (2:1)
LABEL_TO_FOCUS: dict[str, str] = {label: key for label, key in FOCUS_OPTIONS}
FOCUS_KEY_TO_INDEX: dict[str, int] = {key: idx for idx, (_lbl, key) in enumerate(FOCUS_OPTIONS)}

DRONE_MODE_OPTIONS: tuple[tuple[str, bool, bool], ...] = (
    ("Factories Only (Default)", True, False),
    ("All Rooms", True, True),
    ("Off", False, True),
)
LABEL_TO_DRONE_MODE: dict[str, tuple[bool, bool]] = {
    label: (val_drones, allow_tp) for label, val_drones, allow_tp in DRONE_MODE_OPTIONS
}


def _avg_dorm_recovery(dorm_levels: list[int]) -> float:
    if not dorm_levels:
        return 2.0
    return round(sum(DORM_RECOVERY_BY_LEVEL[int(lv)] for lv in dorm_levels) / len(dorm_levels), 2)


DORM_PINNED_TAG_LABELS: dict[str, str] = {
    "iris_pi": "PI",
    "czerny_pi": "PI",
    "senshi_monster_meal": "MM",
    "virtuosa_sr": "SR",
}


def get_dorm_pinned_tag(op: OwnedOperator) -> str | None:
    """Return the token label ('PI', 'MM', 'SR') if op is a pinned Dormitory token holder."""
    for sk in op.skills_for_room("DORMITORY"):
        tag = parse_dorm_skill(sk).special_tag
        if tag in DORM_PINNED_TAG_LABELS:
            return DORM_PINNED_TAG_LABELS[tag]
    return None


def _format_dorm_ops_report(ops: tuple[OwnedOperator, ...]) -> str:
    if not ops:
        return "(empty)"
    parts: list[str] = []
    for op in ops:
        lbl = get_dorm_pinned_tag(op)
        if lbl is not None:
            parts.append(f"{op.name} [E{op.elite}] [PINNED:{lbl}]")
        else:
            parts.append(f"{op.name} [E{op.elite}]")
    return ", ".join(parts)


def format_ops_cell(
    ops: tuple[OwnedOperator, ...],
    drains: tuple[float, ...],
    include_drain: bool = True,
) -> str:
    if not ops:
        return "(empty)"
    if not include_drain:
        return ",  ".join(f"{op.name} [E{op.elite}]" for op in ops)
    return ",  ".join(f"{op.name} [E{op.elite}] ({d:.2f}/hr)" for op, d in zip(ops, drains))


def _token_line(shift: FullShiftEvaluation) -> str:
    tok = shift.tokens
    return (
        f"PI={tok.perception_info} | WP={tok.worldly_plight} | SR={tok.soundless_resonance} | "
        f"MM={tok.monster_meal} | Felvine={tok.felvine} | Dorms={tok.dorm_operators_count} | "
        f"Drones={shift.drone_rate_per_hour:.1f}/hr"
    )


def _count_reused_prod_ops(ev: FullCyclicEvaluation, config: dict[str, Any]) -> int:
    prod_ids = {f["id"] for f in config["facilities"]["trading_posts"]} | {
        f["id"] for f in config["facilities"]["factories"]
    }
    periods_by_op: dict[str, set[int]] = {}
    for t, s_ev in enumerate(ev.shifts):
        for fid in prod_ids:
            if fid in s_ev.rooms:
                for op in s_ev.rooms[fid].operators:
                    periods_by_op.setdefault(op.char_id, set()).add(t)
    return sum(1 for ps in periods_by_op.values() if len(ps) >= 2)


def build_text_report(
    source_desc: str,
    owned_count: int,
    ev: TwoShiftEvaluation,
    config: dict[str, Any],
    mode: str,
    focus: str = "parity",
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> str:
    split_tag = (
        ", auto_factory_split=on, lv2_tp_variants=on"
        if (auto_factory_split and explore_lv2_tp_variants)
        else (", auto_factory_split=on" if auto_factory_split else "")
    )
    lines: list[str] = []
    lines.append(f"Source           : {source_desc} ({owned_count} owned operators)")
    lines.append(f"Base Layout      : {format_layout_summary(config)}")
    lines.append(
        f"Settings         : scope=tp_factory, schedule=2shift, mode={mode}, "
        f"focus={focus}{split_tag}, dorm_recovery={config['morale']['dorm_recovery_per_hour']}/hr"
    )
    lines.append("")
    lines.append("=== Rotation Timing ===")
    lines.append(
        f"  Shift A        : {ev.shift_a_hours:.2f} hr ({100.0 * ev.shift_a_hours / ev.cycle_hours:.1f}% uptime)"
    )
    lines.append(f"  Bottleneck(s)  : {', '.join(ev.bottleneck_operators_a) or 'None'}")
    lines.append(
        f"  Shift B        : {ev.shift_b_hours:.2f} hr (Max Shift B morale used: {ev.max_shift_b_morale_used:.2f}/24.0 | Sustainable: {ev.steady_state_feasible})"
    )
    lines.append(f"  Full Cycle     : {ev.cycle_hours:.2f} hr")
    lines.append("")
    lines.append("=== 24h Cycle-Weighted Production ===")
    lines.append(f"  Trading LMD    : {ev.avg_trading_lmd_per_hour * 24.0:,.0f} LMD/day ({ev.avg_trading_lmd_per_hour:,.1f}/hr)")
    lines.append(
        f"  Pure Gold Made : {ev.avg_gold_produced_per_hour * 24.0:.2f} bars/day ({ev.avg_gold_produced_per_hour:.2f}/hr, {ev.avg_gold_lmd_equiv_per_hour * 24.0:,.0f} LMD-eq/day)"
    )
    lines.append(
        f"  Pure Gold Used : {ev.avg_gold_consumed_per_hour * 24.0:.2f} bars/day (Net: {ev.avg_net_gold_per_hour * 24.0:+.2f} bars/day)"
    )
    lines.append(f"  Battle Records : {ev.avg_exp_per_hour * 24.0:,.0f} EXP/day ({ev.avg_exp_per_hour:,.1f}/hr)")
    lines.append(f"  Combined Score : {ev.objective_per_hour:,.1f} value/hr")

    all_facs = list(config["facilities"]["factories"]) + list(config["facilities"]["trading_posts"])
    for label, sh, hrs in (
        ("Shift A", ev.shift_a, ev.shift_a_hours),
        ("Shift B", ev.shift_b, ev.shift_b_hours),
    ):
        lines.append("")
        lines.append(f"=== {label} ({hrs:.2f} hr) ===")
        for fac in all_facs:
            r = sh.rooms[fac["id"]]
            eff_str, out_str = _format_room_output(r)
            lines.append(
                f"  {fac['name']:<28} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
                f"| {eff_str} | {out_str:<34} | {_format_op_list(r.operators, r.drains_per_hour)}"
            )

    return "\n".join(lines)


def _format_net_gold(val: float, decimals: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-decimals)):
        val = 0.0
    return f"{val:+.{decimals}f}"


def _format_drone_banner(
    ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation,
) -> str:
    if not isinstance(ev, (FullCyclicEvaluation, FullTwoShiftEvaluation)):
        return ""
    if not ev.drone_allocations:
        return "Drone Split: Off (drones not factored into optimization)"
    d_day = ev.avg_drone_rate_per_hour * 24.0
    is_cyclic = isinstance(ev, FullCyclicEvaluation)
    items: list[str] = []
    for s in ev.drone_allocations:
        out_str = f"{s.output_per_day:.1f}" if s.output_unit == "bars/d" else f"{s.output_per_day:,.0f}"
        if is_cyclic:
            items.append(
                f"{s.target} {s.share_pct:.0f}% (~{s.drones_per_hour * 24.0:.0f}/d · "
                f"~{s.drones_per_hour * ev.shift_hours:.0f}/shift → +{out_str} {s.output_unit})"
            )
        else:
            items.append(
                f"{s.target} {s.share_pct:.0f}% (~{s.drones_per_hour * 24.0:.0f}/d → +{out_str} {s.output_unit})"
            )
    if is_cyclic:
        d_shift = ev.avg_drone_rate_per_hour * ev.shift_hours
        return f"Drone Split ({d_day:.0f}/day · ~{d_shift:.0f} per {ev.shift_hours:.0f}h shift):   " + "   |   ".join(items)
    return f"Drone Split ({d_day:.0f}/day):   " + "   |   ".join(items)


def _format_production_summary_lines(
    ev: FullTwoShiftEvaluation | FullCyclicEvaluation,
    config: dict[str, Any],
    drone_lmd_value: float,
    indent: str = "  ",
    label_width: int = 15,
    drone_label: str = "Drone Target",
    lmd_label: str = "Trading LMD",
) -> list[str]:
    lmd_per_gold = float(config["economics"]["lmd_per_gold_bar"])
    tot_lmd_hr = ev.total_trading_lmd_per_hour
    tot_gp_hr = ev.total_gold_produced_per_hour
    tot_gc_hr = ev.total_gold_consumed_per_hour
    tot_net_day = ev.total_net_gold_per_hour * 24.0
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

    lines = [
        f"{indent}{lmd_label:<{label_width}}: {tot_lmd_hr * 24.0:,.0f} LMD/day ({tot_lmd_hr:,.1f}/hr{lmd_split})",
        f"{indent}{'Pure Gold Made':<{label_width}}: {tot_gp_hr * 24.0:.2f} bars/day ({tot_gp_hr:.2f}/hr, {tot_gp_lmd_eq_day:,.0f} LMD-eq/day{gp_split})",
        f"{indent}{'Pure Gold Used':<{label_width}}: {tot_gc_hr * 24.0:.2f} bars/day (Net: {_format_net_gold(tot_net_day, 2)} bars/day{gc_split})",
        f"{indent}{'Battle Records':<{label_width}}: {tot_exp_hr * 24.0:,.0f} EXP/day ({tot_exp_hr:,.1f}/hr{exp_split})",
        f"{indent}{'Drones Made':<{label_width}}: {ev.avg_drone_rate_per_hour * 24.0:,.1f} drones/day ({ev.avg_drone_rate_per_hour:.1f}/hr{per_shift_str})",
    ]
    if drone_lmd_value > 0.0 and ev.drone_allocations:
        lines.append(f"{indent}{'Drone Split':<{label_width}}:")
        for s in ev.drone_allocations:
            out_str = f"{s.output_per_day:.1f}" if s.output_unit == "bars/d" else f"{s.output_per_day:,.0f}"
            shift_part = (
                f" (~{s.drones_per_hour * ev.shift_hours:.0f}/shift)"
                if is_cyclic
                else ""
            )
            lines.append(
                f"{indent}  - {s.target:<18}: {s.share_pct:3.0f}%  |  ~{s.drones_per_hour * 24.0:3.0f} drones/day{shift_part}  →  +{out_str} {s.output_unit}"
            )
    elif drone_lmd_value > 0.0 and ev.drone_target_summary:
        lines.append(f"{indent}{drone_label:<{label_width}}: {ev.drone_target_summary}")
    lines.append(f"{indent}{'Combined Score':<{label_width}}: {ev.objective_per_hour:,.1f} value/hr")
    return lines


def build_full_text_report(
    source_desc: str,
    owned_count: int,
    ev: FullTwoShiftEvaluation,
    config: dict[str, Any],
    mode: str,
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> str:
    pwr = config.get("power") or validate_base_power(config)
    pwr_status = "OK" if pwr["is_valid"] else f"OVER by {-pwr['power_surplus']}"
    drone_tag = (
        (
            f", value_drones=on/factories_only ({drone_lmd_value:.2f}/drone)"
            if not config.get("economics", {}).get("allow_tp_drones", True)
            else f", value_drones=on ({drone_lmd_value:.2f}/drone)"
        )
        if drone_lmd_value > 0.0
        else ""
    )
    split_tag = (
        ", auto_factory_split=on, lv2_tp_variants=on"
        if (auto_factory_split and explore_lv2_tp_variants)
        else (", auto_factory_split=on" if auto_factory_split else "")
    )
    lines: list[str] = []
    lines.append(f"Source           : {source_desc} ({owned_count} owned operators)")
    lines.append(f"Base Layout      : {format_layout_summary(config)}")
    lines.append(f"Power Budget     : {pwr['power_used']}/{pwr['power_supply']} ({pwr_status})")
    lines.append(
        f"Settings         : scope=full_base, schedule=2shift, mode={mode}, "
        f"focus={focus}{drone_tag}{split_tag}, dorm_recovery={config['morale']['dorm_recovery_per_hour']}/hr"
    )
    lines.append("")
    lines.append("=== Rotation Timing ===")
    lines.append(
        f"  Shift A        : {ev.shift_a_hours:.2f} hr ({100.0 * ev.shift_a_hours / ev.cycle_hours:.1f}% uptime)"
    )
    lines.append(f"  Bottleneck(s)  : {', '.join(ev.bottleneck_operators_a) or 'None'}")
    dorm_status = (
        "OK"
        if ev.dorm_capacity_feasible
        else "OVERFLOW — switch to 3×12h or 3×8h Cyclic for 20-slot sustainability"
    )
    lines.append(
        f"  Shift B        : {ev.shift_b_hours:.2f} hr (Max Shift B morale used: {ev.max_shift_b_morale_used:.2f}/24.0 | Morale Timing OK: {ev.steady_state_feasible})"
    )
    lines.append(f"  Dorm Beds Needed: {ev.peak_draining_ops}/{ev.dorm_capacity} ({dorm_status})")
    lines.append(f"  Full Cycle     : {ev.cycle_hours:.2f} hr")
    lines.append("")
    lines.append("=== 24h Cycle-Weighted Production ===")
    lines.extend(_format_production_summary_lines(ev, config, drone_lmd_value))

    all_facs = _ordered_full_facilities(config)
    num_pp = len(config["facilities"].get("power_plants", []))
    for label, sh, hrs in (
        ("Shift A", ev.shift_a, ev.shift_a_hours),
        ("Shift B", ev.shift_b, ev.shift_b_hours),
    ):
        lines.append("")
        lines.append(f"=== {label} ({hrs:.2f} hr | {sh.instant_value_per_hour:,.1f} value/hr) ===")
        lines.append(f"  Tokens: {_token_line(sh)}")
        for fac in all_facs:
            fid = fac["id"]
            if fid not in sh.rooms:
                continue
            r = sh.rooms[fid]
            eff_str, out_str = _format_room_output(r, sh.drone_rate_per_hour, num_pp)
            is_dorm = r.room_type == "DORMITORY"
            ops_str = _format_dorm_ops_report(r.operators) if is_dorm else _format_op_list(r.operators, r.drains_per_hour)
            lines.append(
                f"  {fac['name']:<28} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
                f"| {eff_str} | {out_str:<34} | {ops_str}"
            )

    return "\n".join(lines)


def build_cyclic_text_report(
    source_desc: str,
    owned_count: int,
    ev: FullCyclicEvaluation,
    config: dict[str, Any],
    focus: str = "parity",
    drone_lmd_value: float = 0.0,
    auto_factory_split: bool = False,
    explore_lv2_tp_variants: bool = False,
) -> str:
    pwr = config.get("power") or validate_base_power(config)
    pwr_status = "OK" if pwr["is_valid"] else f"OVER by {-pwr['power_surplus']}"
    reused_count = _count_reused_prod_ops(ev, config)
    drone_tag = (
        (
            f", value_drones=on/factories_only ({drone_lmd_value:.2f}/drone)"
            if not config.get("economics", {}).get("allow_tp_drones", True)
            else f", value_drones=on ({drone_lmd_value:.2f}/drone)"
        )
        if drone_lmd_value > 0.0
        else ""
    )
    split_tag = (
        ", auto_factory_split=on, lv2_tp_variants=on"
        if (auto_factory_split and explore_lv2_tp_variants)
        else (", auto_factory_split=on" if auto_factory_split else "")
    )
    lines: list[str] = []
    lines.append(f"Source           : {source_desc} ({owned_count} owned operators)")
    lines.append(f"Base Layout      : {format_layout_summary(config)}")
    lines.append(f"Power Budget     : {pwr['power_used']}/{pwr['power_supply']} ({pwr_status})")
    lines.append(
        f"Settings         : scope=full_base, schedule={ev.num_shifts}x{int(ev.shift_hours)}h, "
        f"focus={focus}{drone_tag}{split_tag}, dorm_recovery={config['morale']['dorm_recovery_per_hour']}/hr"
    )
    lines.append("")
    lines.append("=== Cyclic Rotation Summary ===")
    lines.append(
        f"  Structure      : {ev.num_shifts} × {ev.shift_hours:.0f} hr ({ev.cycle_hours:.0f} hr cycle)"
    )
    lines.append(
        f"  10-Cycle Check : {'PASS (Sustainable)' if ev.steady_state_feasible else 'FAIL (See Violations)'} "
        f"| Min Morale: {ev.min_morale_seen:.2f}/24.0 | Dorms: {ev.max_dorm_used}/{ev.dorm_capacity}"
    )
    lines.append(f"  Reused Prod Ops: {reused_count} operator(s) working >= 2 shifts")
    if ev.morale_violations:
        lines.append(f"  Violations     : {', '.join(ev.morale_violations)}")
    lines.append("")
    lines.append("=== 24h Cycle-Weighted Production ===")
    lines.extend(_format_production_summary_lines(ev, config, drone_lmd_value))

    all_facs = _ordered_full_facilities(config)
    num_pp = len(config["facilities"].get("power_plants", []))
    for idx, sh in enumerate(ev.shifts, start=1):
        lines.append("")
        lines.append(f"=== Shift {idx} ({ev.shift_hours:.0f} hr | {sh.instant_value_per_hour:,.1f} value/hr) ===")
        lines.append(f"  Tokens: {_token_line(sh)}")
        for fac in all_facs:
            fid = fac["id"]
            if fid not in sh.rooms:
                continue
            r = sh.rooms[fid]
            eff_str, out_str = _format_room_output(r, sh.drone_rate_per_hour, num_pp)
            is_dorm = r.room_type == "DORMITORY"
            ops_str = _format_dorm_ops_report(r.operators) if is_dorm else _format_op_list(r.operators, r.drains_per_hour)
            lines.append(
                f"  {fac['name']:<28} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
                f"| {eff_str} | {out_str:<34} | {ops_str}"
            )

    return "\n".join(lines)


class BaseConfigDialog(tk.Toplevel):
    """Modal dialog for configuring production rooms, Power Plants, Dorms, and right-side levels."""

    def __init__(
        self,
        parent: OptimizerApp,
        tp_levels: list[int],
        gold_levels: list[int],
        exp_levels: list[int],
        power_levels: list[int],
        dorm_levels: list[int],
        office_level: int = 3,
        reception_level: int = 3,
        workshop_level: int = 3,
        training_level: int = 3,
        auto_factory_split: bool = False,
        explore_lv2_tp_variants: bool = False,
    ) -> None:
        super().__init__(parent)
        self.title("Configure Base Layout & Facility Levels")
        ico_path = resolve_resource("assets/closure.ico")
        if ico_path.exists():
            try:
                self.iconbitmap(str(ico_path))
            except Exception:  # noqa: BLE001
                pass
        self.configure(bg=parent.BG_DARK)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self.result: (
            tuple[list[int], list[int], list[int], list[int], list[int], int, int, int, int, bool, bool] | None
        ) = None
        self._tp_levels = list(tp_levels)
        self._gold_levels = list(gold_levels)
        self._exp_levels = list(exp_levels)
        self._power_levels = list(power_levels)
        self._dorm_levels = list(dorm_levels) if dorm_levels else [1, 1, 1, 1]
        self._power_manual = False

        self.tp_count_var = tk.IntVar(value=len(self._tp_levels))
        self.gold_count_var = tk.IntVar(value=len(self._gold_levels))
        self.exp_count_var = tk.IntVar(value=len(self._exp_levels))
        self.power_count_var = tk.IntVar(value=len(self._power_levels))
        self.office_var = tk.IntVar(value=office_level)
        self.reception_var = tk.IntVar(value=reception_level)
        self.workshop_var = tk.IntVar(value=workshop_level)
        self.training_var = tk.IntVar(value=training_level)
        self.auto_split_var = tk.BooleanVar(value=auto_factory_split)
        self.lv2_tp_var = tk.BooleanVar(value=bool(explore_lv2_tp_variants and auto_factory_split))
        self.summary_var = tk.StringVar()

        self._tp_level_vars: list[tk.IntVar] = []
        self._gold_level_vars: list[tk.IntVar] = []
        self._exp_level_vars: list[tk.IntVar] = []
        self._power_level_vars: list[tk.IntVar] = []
        self._dorm_level_vars: list[tk.IntVar] = [tk.IntVar(value=lv) for lv in self._dorm_levels[:4]]
        while len(self._dorm_level_vars) < 4:
            self._dorm_level_vars.append(tk.IntVar(value=1))

        outer = ttk.Frame(self, style="Panel.TFrame", padding=(18, 16))
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(outer, text="Custom Base Configuration", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Configure production facilities, Power Plants, Dormitories (Lv.1-5), and right-side rooms.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 10))

        counts_frame = ttk.Frame(outer, style="Panel.TFrame")
        counts_frame.pack(fill="x", pady=(0, 8))
        self._make_count_ctrl(counts_frame, 0, "Trading Posts:", self.tp_count_var, 0, 4, self._on_prod_count_changed)
        self._make_count_ctrl(counts_frame, 1, "Gold Factories:", self.gold_count_var, 0, 6, self._on_prod_count_changed)
        self._make_count_ctrl(counts_frame, 2, "EXP Factories:", self.exp_count_var, 0, 6, self._on_prod_count_changed)

        self.levels_frame = ttk.Frame(outer, style="Card.TFrame", padding=(14, 10))
        self.levels_frame.pack(fill="x", pady=(0, 10))

        # Auto Gold/EXP Factory Split Card
        split_card = ttk.Frame(outer, style="Card.TFrame", padding=(14, 10))
        split_card.pack(fill="x", pady=(0, 10))
        ttk.Checkbutton(
            split_card,
            text="Auto-optimize Gold/EXP Factory Split (tests unique Gold/EXP assignments of configured Factory levels)",
            variable=self.auto_split_var,
            command=self._sync_split_controls,
            style="Card.TCheckbutton",
        ).pack(anchor="w")
        self.lv2_tp_chk = ttk.Checkbutton(
            split_card,
            text="Also explore Power-Neutral TP/Factory Level Variants (trade Lv.2 ↔ Lv.3 TP and Factory levels within your Power budget)",
            variable=self.lv2_tp_var,
            style="Card.TCheckbutton",
        )
        self.lv2_tp_chk.pack(anchor="w", padx=(22, 0), pady=(4, 0))
        self._sync_split_controls()
        ttk.Label(
            split_card,
            text="Note: Searches unique Gold vs. EXP assignments without altering Power Plants or right-side rooms. Enabling this will substantially increase optimization runtime.",
            style="CardSub.TLabel",
            foreground=parent.GOLD,
            wraplength=600,
        ).pack(anchor="w", pady=(4, 0))

        # Support Facilities & Power Card
        support_card = ttk.Frame(outer, style="Card.TFrame", padding=(14, 10))
        support_card.pack(fill="x", pady=(0, 10))

        pwr_header = ttk.Frame(support_card, style="Card.TFrame")
        pwr_header.pack(fill="x", pady=(0, 6))
        ttk.Label(pwr_header, text="Power Plants:", style="CardTitle.TLabel", width=16).pack(side="left")
        pwr_cb = ttk.Combobox(
            pwr_header,
            values=(0, 1, 2, 3),
            textvariable=self.power_count_var,
            width=4,
            state="readonly",
        )
        pwr_cb.pack(side="left", padx=(0, 10))
        pwr_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_power_count_changed())
        self.power_levels_box = ttk.Frame(pwr_header, style="Card.TFrame")
        self.power_levels_box.pack(side="left")

        dorm_row = ttk.Frame(support_card, style="Card.TFrame")
        dorm_row.pack(fill="x", pady=4)
        ttk.Label(dorm_row, text="Dormitories:", style="CardTitle.TLabel", width=16).pack(side="left")
        for idx, dvar in enumerate(self._dorm_level_vars, start=1):
            ttk.Label(dorm_row, text=f"#{idx} Lv.", style="CardSub.TLabel").pack(side="left", padx=(6, 2))
            cb = ttk.Combobox(dorm_row, values=(1, 2, 3, 4, 5), width=3, state="readonly", textvariable=dvar)
            cb.pack(side="left", padx=(0, 8))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._update_summary())

        right_row = ttk.Frame(support_card, style="Card.TFrame")
        right_row.pack(fill="x", pady=4)
        ttk.Label(right_row, text="Right-Side Rooms:", style="CardTitle.TLabel", width=16).pack(side="left")
        for label, var in (
            ("Office", self.office_var),
            ("Reception", self.reception_var),
            ("Workshop", self.workshop_var),
            ("Training", self.training_var),
        ):
            ttk.Label(right_row, text=f"{label} Lv.", style="CardSub.TLabel").pack(side="left", padx=(6, 2))
            cb = ttk.Combobox(right_row, values=(1, 2, 3), width=3, state="readonly", textvariable=var)
            cb.pack(side="left", padx=(0, 8))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._update_summary())

        self.summary_label = ttk.Label(outer, textvariable=self.summary_var, style="Banner.TLabel")
        self.summary_label.pack(anchor="w", pady=(0, 10))

        btn_row = ttk.Frame(outer, style="Panel.TFrame")
        btn_row.pack(fill="x")
        ttk.Button(
            btn_row,
            text="Reset to 2-5-2 Max Right",
            style="Secondary.TButton",
            command=self._reset_default,
        ).pack(side="left")
        ttk.Button(btn_row, text="Cancel", style="Secondary.TButton", command=self.destroy).pack(side="right")
        ttk.Button(btn_row, text="Apply Layout", style="Accent.TButton", command=self._apply).pack(
            side="right", padx=(0, 8)
        )

        self._rebuild_level_rows()
        self._rebuild_power_rows()

    def _make_count_ctrl(
        self,
        parent: ttk.Frame,
        col: int,
        label: str,
        var: tk.IntVar,
        min_v: int,
        max_v: int,
        cmd: Any,
    ) -> None:
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.grid(row=0, column=col, sticky="w", padx=(0 if col == 0 else 14, 0))
        ttk.Label(box, text=label, style="Panel.TLabel").pack(side="left", padx=(0, 6))
        cb = ttk.Combobox(
            box,
            values=tuple(range(min_v, max_v + 1)),
            textvariable=var,
            width=4,
            state="readonly",
        )
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: cmd())

    def _sync_vars(self, cur_vars: list[tk.IntVar], cached: list[int], target_len: int) -> list[tk.IntVar]:
        vals = [v.get() for v in cur_vars]
        for i, val in enumerate(vals):
            if i < len(cached):
                cached[i] = val
            else:
                cached.append(val)
        while len(cached) < target_len:
            cached.append(3)
        return [tk.IntVar(value=cached[i]) for i in range(target_len)]

    def _on_prod_count_changed(self) -> None:
        if not self._power_manual:
            total_prod = self.tp_count_var.get() + self.gold_count_var.get() + self.exp_count_var.get()
            self.power_count_var.set(min(3, max(0, 9 - total_prod)))
        self._rebuild_level_rows()
        self._rebuild_power_rows()

    def _on_power_count_changed(self) -> None:
        self._power_manual = True
        self._rebuild_power_rows()

    def _rebuild_level_rows(self) -> None:
        self._tp_level_vars = self._sync_vars(self._tp_level_vars, self._tp_levels, self.tp_count_var.get())
        self._gold_level_vars = self._sync_vars(self._gold_level_vars, self._gold_levels, self.gold_count_var.get())
        self._exp_level_vars = self._sync_vars(self._exp_level_vars, self._exp_levels, self.exp_count_var.get())

        for child in self.levels_frame.winfo_children():
            child.destroy()

        sections = (
            ("Trading Posts", self._tp_level_vars),
            ("Pure Gold Factories", self._gold_level_vars),
            ("EXP Factories", self._exp_level_vars),
        )
        for title, vars_list in sections:
            row = ttk.Frame(self.levels_frame, style="Card.TFrame")
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=f"{title}:", style="CardTitle.TLabel", width=20).pack(side="left")
            if not vars_list:
                ttk.Label(row, text="(None)", style="CardSub.TLabel").pack(side="left")
                continue
            for idx, lvar in enumerate(vars_list, start=1):
                ttk.Label(row, text=f"#{idx} Lv.", style="CardSub.TLabel").pack(side="left", padx=(6, 2))
                cb = ttk.Combobox(row, values=(1, 2, 3), width=3, state="readonly", textvariable=lvar)
                cb.pack(side="left", padx=(0, 8))
                cb.bind("<<ComboboxSelected>>", lambda _e: self._update_summary())

        self._update_summary()

    def _rebuild_power_rows(self) -> None:
        self._power_level_vars = self._sync_vars(self._power_level_vars, self._power_levels, self.power_count_var.get())
        for child in self.power_levels_box.winfo_children():
            child.destroy()
        if not self._power_level_vars:
            ttk.Label(self.power_levels_box, text="(None)", style="CardSub.TLabel").pack(side="left")
        else:
            for idx, pvar in enumerate(self._power_level_vars, start=1):
                ttk.Label(self.power_levels_box, text=f"#{idx} Lv.", style="CardSub.TLabel").pack(
                    side="left", padx=(4, 2)
                )
                cb = ttk.Combobox(self.power_levels_box, values=(1, 2, 3), width=3, state="readonly", textvariable=pvar)
                cb.pack(side="left", padx=(0, 8))
                cb.bind("<<ComboboxSelected>>", lambda _e: self._update_summary())
        self._update_summary()

    def _current_tuple(self) -> tuple[list[int], list[int], list[int], list[int], list[int], int, int, int, int]:
        return (
            [int(v.get()) for v in self._tp_level_vars],
            [int(v.get()) for v in self._gold_level_vars],
            [int(v.get()) for v in self._exp_level_vars],
            [int(v.get()) for v in self._power_level_vars],
            [int(v.get()) for v in self._dorm_level_vars],
            int(self.office_var.get()),
            int(self.reception_var.get()),
            int(self.workshop_var.get()),
            int(self.training_var.get()),
        )

    def _update_summary(self) -> None:
        if not self._tp_level_vars and not self._gold_level_vars and not self._exp_level_vars:
            self.summary_var.set("Configure at least one Trading Post or Factory.")
            return
        tp, gold, exp, pwr_lvs, dorm_lvs, off_lv, rec_lv, wrk_lv, trn_lv = self._current_tuple()
        total_prod = len(tp) + len(gold) + len(exp)
        total_slots = sum(tp) + sum(gold) + sum(exp)
        cfg_tmp = build_full_base_config(
            {},
            tp,
            gold,
            exp,
            power_levels=pwr_lvs,
            dorm_levels=dorm_lvs,
            office_level=off_lv,
            reception_level=rec_lv,
            workshop_level=wrk_lv,
            training_level=trn_lv,
        )
        pinfo = cfg_tmp["power"]
        avg_rec = _avg_dorm_recovery(dorm_lvs)
        p_txt = (
            f"Power: {pinfo['power_used']}/{pinfo['power_supply']} (Valid)"
            if pinfo["is_valid"]
            else f"Power: {pinfo['power_used']}/{pinfo['power_supply']} (Over by {-pinfo['power_surplus']}!)"
        )
        grid_warn = "  [>9 left-side rooms]" if total_prod + len(pwr_lvs) > 9 else ""
        self.summary_var.set(
            f"{len(tp)}-{len(gold) + len(exp)}-{len(pwr_lvs)}  |  {total_slots} prod slots/shift  |  "
            f"{p_txt}  |  Avg Dorm Rec: {avg_rec:.2f}/hr{grid_warn}"
        )
        self.summary_label.configure(
            foreground=self.master.GREEN if pinfo["is_valid"] else self.master.RED  # type: ignore[attr-defined]
        )

    def _sync_split_controls(self) -> None:
        if self.auto_split_var.get():
            self.lv2_tp_chk.configure(state="normal")
        else:
            self.lv2_tp_var.set(False)
            self.lv2_tp_chk.configure(state="disabled")

    def _reset_default(self) -> None:
        _lbl, def_tp, def_gold, def_exp = LAYOUT_PRESETS[DEFAULT_LAYOUT_KEY]
        self._tp_levels = list(def_tp)
        self._gold_levels = list(def_gold)
        self._exp_levels = list(def_exp)
        self._power_levels = [3, 3]
        self._dorm_levels = [1, 1, 1, 1]
        self._power_manual = False

        self._tp_level_vars = []
        self._gold_level_vars = []
        self._exp_level_vars = []
        self._power_level_vars = []

        self.tp_count_var.set(len(self._tp_levels))
        self.gold_count_var.set(len(self._gold_levels))
        self.exp_count_var.set(len(self._exp_levels))
        self.power_count_var.set(len(self._power_levels))
        for dvar in self._dorm_level_vars:
            dvar.set(1)
        self.office_var.set(3)
        self.reception_var.set(3)
        self.workshop_var.set(3)
        self.training_var.set(3)
        self.auto_split_var.set(False)
        self.lv2_tp_var.set(False)
        self._sync_split_controls()

        self._rebuild_level_rows()
        self._rebuild_power_rows()

    def _apply(self) -> None:
        tp, gold, exp, pwr_lvs, dorm_lvs, off_lv, rec_lv, wrk_lv, trn_lv = self._current_tuple()
        if not (tp or gold or exp):
            messagebox.showerror("Invalid Layout", "Configure at least one Trading Post or Factory.", parent=self)
            return
        auto_sp = bool(self.auto_split_var.get())
        self.result = (
            tp,
            gold,
            exp,
            pwr_lvs,
            dorm_lvs,
            off_lv,
            rec_lv,
            wrk_lv,
            trn_lv,
            auto_sp,
            bool(auto_sp and self.lv2_tp_var.get()),
        )
        self.destroy()


class OptimizerApp(tk.Tk):
    """Main Tkinter GUI window for Simplex Island."""

    BG_DARK = "#12151c"
    BG_PANEL = "#1b202b"
    BG_CARD = "#232a38"
    FG_PRIMARY = "#eef2f7"
    FG_MUTED = "#9aa5b8"
    ACCENT = "#3b82f6"
    ACCENT_HOVER = "#2563eb"
    GOLD = "#f59e0b"
    ORANGE = "#ff922b"
    CYAN = "#38bdf8"
    GREEN = "#22c55e"
    RED = "#ef4444"

    def __init__(self) -> None:
        super().__init__()
        self.title("Simplex Island")
        self._apply_window_icon()
        self.geometry("1280x860")
        self.minsize(1060, 740)
        self.configure(bg=self.BG_DARK)

        self._result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._last_eval: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation | None = None
        self._last_config: dict[str, Any] | None = None
        self._last_focus: str = "gold"
        self._last_drone_lmd_value: float = 0.0
        self._last_auto_factory_split: bool = False
        self._last_explore_lv2_tp_variants: bool = False
        self._running = False
        self._profile_store = ProfileStore(get_app_paths()[1] / "profiles")
        self._profile_label_to_name: dict[str, str] = {}

        # Active layout configuration (defaults to consensus 2-5-2 Max Right)
        _lbl, def_tp, def_gold, def_exp = LAYOUT_PRESETS[DEFAULT_LAYOUT_KEY]
        self._tp_levels: list[int] = list(def_tp)
        self._gold_levels: list[int] = list(def_gold)
        self._exp_levels: list[int] = list(def_exp)
        self._power_levels: list[int] = [3, 3]
        self._dorm_levels: list[int] = [1, 1, 1, 1]
        self._office_level: int = 3
        self._reception_level: int = 3
        self._workshop_level: int = 3
        self._training_level: int = 3
        self._auto_factory_split: bool = False
        self._explore_lv2_tp_variants: bool = False

        self._configure_styles()
        self._build_layout()
        self._refresh_layout_subtitle()
        self._refresh_profile_dropdown(select_last=True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_window_icon(self) -> None:
        png_path = resolve_resource("assets/closure.png")
        ico_path = resolve_resource("assets/closure.ico")
        if png_path.exists():
            try:
                self._icon_photo = tk.PhotoImage(file=str(png_path))
                self.iconphoto(True, self._icon_photo)
            except Exception:  # noqa: BLE001
                pass
        if ico_path.exists():
            try:
                self.iconbitmap(default=str(ico_path))
                self.iconbitmap(str(ico_path))
            except Exception:  # noqa: BLE001
                pass

    def _on_close(self) -> None:
        self._running = False
        try:
            self.progress.stop()
        except Exception:  # noqa: BLE001
            pass
        self.destroy()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=self.BG_DARK, foreground=self.FG_PRIMARY, font=("Segoe UI", 10))
        style.configure("Panel.TFrame", background=self.BG_PANEL)
        style.configure("Card.TFrame", background=self.BG_CARD)
        style.configure("Dark.TFrame", background=self.BG_DARK)

        style.configure("Title.TLabel", background=self.BG_PANEL, foreground=self.FG_PRIMARY, font=("Segoe UI Semibold", 15))
        style.configure("Subtitle.TLabel", background=self.BG_PANEL, foreground=self.FG_MUTED, font=("Segoe UI", 9))
        style.configure("Panel.TLabel", background=self.BG_PANEL, foreground=self.FG_PRIMARY, font=("Segoe UI", 10))
        style.configure(
            "Panel.TCheckbutton",
            background=self.BG_PANEL,
            foreground=self.FG_PRIMARY,
            font=("Segoe UI", 10),
        )
        style.map(
            "Panel.TCheckbutton",
            background=[("active", self.BG_PANEL), ("disabled", self.BG_PANEL)],
            foreground=[("disabled", "#64748b")],
        )
        style.configure(
            "Card.TCheckbutton",
            background=self.BG_CARD,
            foreground=self.FG_PRIMARY,
            font=("Segoe UI", 9),
        )
        style.map(
            "Card.TCheckbutton",
            background=[("active", self.BG_CARD), ("disabled", self.BG_CARD)],
            foreground=[("disabled", "#64748b")],
        )
        style.configure("Section.TLabel", background=self.BG_DARK, foreground=self.FG_PRIMARY, font=("Segoe UI Semibold", 10))
        style.configure("Banner.TLabel", background=self.BG_PANEL, foreground=self.GOLD, font=("Segoe UI", 9))

        style.configure("CardTitle.TLabel", background=self.BG_CARD, foreground=self.FG_MUTED, font=("Segoe UI", 9))
        style.configure("CardValue.TLabel", background=self.BG_CARD, foreground=self.FG_PRIMARY, font=("Segoe UI Semibold", 14))
        style.configure("CardSub.TLabel", background=self.BG_CARD, foreground=self.FG_MUTED, font=("Segoe UI", 9))

        style.configure(
            "Accent.TButton",
            background=self.ACCENT,
            foreground="#ffffff",
            borderwidth=0,
            focusthickness=0,
            padding=(16, 8),
            font=("Segoe UI Semibold", 10),
        )
        style.map(
            "Accent.TButton",
            background=[("active", self.ACCENT_HOVER), ("disabled", "#374151")],
            foreground=[("disabled", "#9ca3af")],
        )

        style.configure(
            "Secondary.TButton",
            background=self.BG_CARD,
            foreground=self.FG_PRIMARY,
            borderwidth=1,
            padding=(10, 7),
            font=("Segoe UI", 9),
        )
        style.map("Secondary.TButton", background=[("active", "#2e3748")])

        style.configure(
            "TEntry",
            fieldbackground=self.BG_CARD,
            foreground=self.FG_PRIMARY,
            insertcolor=self.FG_PRIMARY,
            bordercolor="#334155",
            padding=6,
        )
        style.configure(
            "TCombobox",
            fieldbackground=self.BG_CARD,
            background=self.BG_CARD,
            foreground=self.FG_PRIMARY,
            arrowcolor=self.FG_PRIMARY,
            padding=5,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", self.BG_CARD), ("disabled", "#171c26")],
            foreground=[("readonly", self.FG_PRIMARY), ("disabled", "#64748b")],
            selectbackground=[("readonly", self.BG_CARD)],
            selectforeground=[("readonly", self.FG_PRIMARY)],
        )
        style.configure(
            "TSpinbox",
            fieldbackground=self.BG_CARD,
            background=self.BG_CARD,
            foreground=self.FG_PRIMARY,
            arrowcolor=self.FG_PRIMARY,
            insertcolor=self.FG_PRIMARY,
            bordercolor="#334155",
            padding=5,
        )
        style.map(
            "TSpinbox",
            fieldbackground=[("readonly", self.BG_CARD), ("disabled", "#171c26")],
            foreground=[("readonly", self.FG_PRIMARY), ("disabled", "#64748b")],
            selectbackground=[("readonly", self.BG_CARD)],
            selectforeground=[("readonly", self.FG_PRIMARY)],
        )
        style.configure(
            "Focus.Horizontal.TScale",
            background=self.BG_PANEL,
            troughcolor="#252c3b",
            bordercolor="#334155",
            lightcolor="#3b82f6",
            darkcolor="#2563eb",
        )
        style.map(
            "Focus.Horizontal.TScale",
            background=[("active", self.ACCENT_HOVER), ("pressed", self.ACCENT)],
        )

        style.configure("TNotebook", background=self.BG_DARK, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=self.BG_PANEL,
            foreground=self.FG_MUTED,
            padding=(14, 7),
            font=("Segoe UI Semibold", 10),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.ACCENT)],
            foreground=[("selected", "#ffffff")],
        )

        style.configure(
            "Treeview",
            background=self.BG_PANEL,
            fieldbackground=self.BG_PANEL,
            foreground=self.FG_PRIMARY,
            rowheight=28,
            borderwidth=0,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background=self.BG_CARD,
            foreground=self.FG_PRIMARY,
            font=("Segoe UI Semibold", 9),
            padding=(8, 6),
            borderwidth=0,
        )
        style.map("Treeview", background=[("selected", "#2b4c7e")], foreground=[("selected", "#ffffff")])

    def _build_layout(self) -> None:
        top = ttk.Frame(self, style="Panel.TFrame", padding=(18, 14))
        top.pack(fill="x", padx=14, pady=(12, 8))

        header_row = ttk.Frame(top, style="Panel.TFrame")
        header_row.pack(fill="x")
        ttk.Label(header_row, text="Simplex Island", style="Title.TLabel").pack(side="left")
        self.layout_summary_var = tk.StringVar(value="")
        ttk.Label(header_row, textvariable=self.layout_summary_var, style="Subtitle.TLabel").pack(
            side="left", pady=(4, 0)
        )

        self.status_var = tk.StringVar(value="Ready — paste a Krooster link, username, or browse a local CSV/JSON file.")
        ttk.Label(header_row, textvariable=self.status_var, style="Subtitle.TLabel").pack(side="right")

        # Saved Profile Row
        profile_row = ttk.Frame(top, style="Panel.TFrame")
        profile_row.pack(fill="x", pady=(10, 2))

        ttk.Label(profile_row, text="Saved Profile:", style="Panel.TLabel").pack(side="left", padx=(0, 8))
        self.profile_var = tk.StringVar(value=NEW_PROFILE_LABEL)
        self.profile_cb = ttk.Combobox(
            profile_row,
            textvariable=self.profile_var,
            values=(NEW_PROFILE_LABEL,),
            state="readonly",
            width=42,
        )
        self.profile_cb.pack(side="left", padx=(0, 8))
        self.profile_cb.bind("<<ComboboxSelected>>", self._on_profile_selected)

        self.sync_btn = ttk.Button(
            profile_row,
            text="Sync from Krooster",
            style="Secondary.TButton",
            command=self.start_sync_profile,
        )
        self.sync_btn.pack(side="left", padx=(0, 6))

        self.delete_profile_btn = ttk.Button(
            profile_row,
            text="Delete",
            style="Secondary.TButton",
            command=self._delete_selected_profile,
            state="disabled",
        )
        self.delete_profile_btn.pack(side="left")

        # Input Row
        input_row = ttk.Frame(top, style="Panel.TFrame")
        input_row.pack(fill="x", pady=(6, 6))

        ttk.Label(input_row, text="Krooster Link / Roster:", style="Panel.TLabel").pack(side="left", padx=(0, 8))
        self.url_var = tk.StringVar(value="")
        self.url_var.trace_add("write", lambda *_a: self._update_profile_action_states())
        url_entry = ttk.Entry(input_row, textvariable=self.url_var, font=("Segoe UI", 10))
        url_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        url_entry.bind("<Return>", lambda _e: self.start_optimization())

        ttk.Button(input_row, text="Browse File...", style="Secondary.TButton", command=self._browse_file).pack(
            side="left", padx=(0, 8)
        )

        self.run_btn = ttk.Button(
            input_row, text="Optimize", style="Accent.TButton", command=self.start_optimization
        )
        self.run_btn.pack(side="left", padx=(0, 6))

        self.export_btn = ttk.Button(
            input_row, text="Export JSON...", style="Secondary.TButton", command=self._export_json, state="disabled"
        )
        self.export_btn.pack(side="left")

        # Options Row 1: Schedule (combined Scope + Schedule), Focus, Value Drones
        opt_row = ttk.Frame(top, style="Panel.TFrame")
        opt_row.pack(fill="x", pady=(4, 0))

        ttk.Label(opt_row, text="Schedule:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.schedule_var = tk.StringVar(value=SCHEDULE_CHOICES[0][0])
        self.schedule_cb = ttk.Combobox(
            opt_row,
            textvariable=self.schedule_var,
            values=tuple(label for label, _, _ in SCHEDULE_CHOICES),
            state="readonly",
            width=34,
        )
        self.schedule_cb.pack(side="left", padx=(0, 14))
        self.schedule_cb.bind("<<ComboboxSelected>>", self._on_schedule_choice_selected)

        ttk.Label(opt_row, text="Focus:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        ttk.Label(
            opt_row,
            text="EXP",
            style="Panel.TLabel",
            foreground=self.CYAN,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", padx=(0, 4))
        self._focus_index: int = DEFAULT_FOCUS_INDEX
        self.focus_idx_var = tk.DoubleVar(value=float(DEFAULT_FOCUS_INDEX))
        self.focus_var = tk.StringVar(value=FOCUS_OPTIONS[DEFAULT_FOCUS_INDEX][0])
        self.focus_scale = ttk.Scale(
            opt_row,
            from_=0,
            to=len(FOCUS_OPTIONS) - 1,
            orient="horizontal",
            length=115,
            variable=self.focus_idx_var,
            command=self._on_focus_slider_changed,
            style="Focus.Horizontal.TScale",
        )
        self.focus_scale.pack(side="left", padx=(0, 4))
        self.focus_scale.bind("<ButtonRelease-1>", self._snap_focus_slider)
        self.focus_scale.bind("<KeyRelease>", self._snap_focus_slider)
        ttk.Label(
            opt_row,
            text="LMD",
            style="Panel.TLabel",
            foreground=self.GOLD,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", padx=(0, 6))
        self.focus_readout_lbl = ttk.Label(
            opt_row,
            textvariable=self.focus_var,
            style="Panel.TLabel",
            font=("Segoe UI Semibold", 9),
            width=15,
            anchor="w",
            foreground=self._focus_readout_color(DEFAULT_FOCUS_INDEX),
        )
        self.focus_readout_lbl.pack(side="left", padx=(0, 14))

        ttk.Label(opt_row, text="Drones:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.drone_mode_var = tk.StringVar(value=DRONE_MODE_OPTIONS[0][0])
        self.drone_mode_cb = ttk.Combobox(
            opt_row,
            textvariable=self.drone_mode_var,
            values=tuple(label for label, _, _ in DRONE_MODE_OPTIONS),
            state="readonly",
            width=23,
        )
        self.drone_mode_cb.pack(side="left")

        self.progress = ttk.Progressbar(opt_row, mode="indeterminate", length=140)
        self.progress.pack(side="right")

        # Options Row 2: Configure Base..., Live Power Budget, Dorm Recovery, Auto Split status
        layout_row = ttk.Frame(top, style="Panel.TFrame")
        layout_row.pack(fill="x", pady=(8, 0))

        ttk.Button(
            layout_row,
            text="Configure Base...",
            style="Secondary.TButton",
            command=self._open_custom_layout_dialog,
        ).pack(side="left", padx=(0, 14))

        self.power_badge_var = tk.StringVar(value="")
        self.power_badge_lbl = ttk.Label(layout_row, textvariable=self.power_badge_var, style="Panel.TLabel")
        self.power_badge_lbl.pack(side="left", padx=(0, 20))

        ttk.Label(layout_row, text="Dorm Recovery (morale/hr):", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.dorm_var = tk.StringVar(value="2.0")
        ttk.Entry(layout_row, textvariable=self.dorm_var, width=7).pack(side="left")

        self.auto_split_badge_var = tk.StringVar(value="")
        self.auto_split_badge_lbl = ttk.Label(
            layout_row,
            textvariable=self.auto_split_badge_var,
            style="Panel.TLabel",
            foreground=self.GOLD,
        )
        self.auto_split_badge_lbl.pack(side="left", padx=(16, 0))

        # KPI Cards Row
        cards_frame = ttk.Frame(self, style="Dark.TFrame")
        cards_frame.pack(fill="x", padx=14, pady=(0, 8))
        for col in range(5):
            cards_frame.columnconfigure(col, weight=1, uniform="kpi")

        self.kpi_lmd = self._make_kpi_card(cards_frame, 0, "TRADING POST LMD", "—", "— / hr", self.GOLD)
        self.kpi_exp = self._make_kpi_card(cards_frame, 1, "BATTLE RECORDS (EXP)", "—", "— / hr", self.CYAN)
        self.kpi_gold = self._make_kpi_card(cards_frame, 2, "PURE GOLD BALANCE", "—", "Made vs Used", self.GREEN)
        self.kpi_shift_a = self._make_kpi_card(cards_frame, 3, "CYCLE TIMING", "—", "Full cycle", self.FG_PRIMARY)
        self.kpi_shift_b = self._make_kpi_card(cards_frame, 4, "SUSTAINABILITY", "—", "Morale / Dorms", self.FG_PRIMARY)

        # Status / Bottleneck & Drone Split Banner
        banner_frame = ttk.Frame(self, style="Panel.TFrame", padding=(14, 7))
        banner_frame.pack(fill="x", padx=14, pady=(0, 8))
        self.bottleneck_var = tk.StringVar(value="Run an optimization to view shift details, tokens, and sustainability checks.")
        ttk.Label(banner_frame, textvariable=self.bottleneck_var, style="Banner.TLabel").pack(anchor="w")
        self.drone_banner_var = tk.StringVar(value="")
        ttk.Label(
            banner_frame,
            textvariable=self.drone_banner_var,
            style="Banner.TLabel",
            foreground=self.CYAN,
            font=("Segoe UI Semibold", 9),
        ).pack(anchor="w", pady=(2, 0))

        # Notebook Tabs: Spacious Per-Shift Tabs + Full Text Report
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        self.shift_tabs: list[ttk.Frame] = []
        self.shift_headers: list[tk.StringVar] = []
        self.shift_trees: list[ttk.Treeview] = []
        for default_title in ("  Shift 1  ", "  Shift 2  ", "  Shift 3  ", "  Shift 4  "):
            tab = ttk.Frame(self.notebook, style="Dark.TFrame", padding=(6, 8))
            hdr_var = tk.StringVar(value=f"{default_title.strip()} — Run optimization to populate.")
            ttk.Label(tab, textvariable=hdr_var, style="Section.TLabel").pack(anchor="w", pady=(0, 6))
            tree, container = self._create_shift_tree(tab)
            container.pack(fill="both", expand=True)
            self.notebook.add(tab, text=default_title)
            self.shift_tabs.append(tab)
            self.shift_headers.append(hdr_var)
            self.shift_trees.append(tree)
        self.notebook.hide(self.shift_tabs[3])

        report_tab = ttk.Frame(self.notebook, style="Dark.TFrame", padding=(6, 8))
        self.notebook.add(report_tab, text="  Full Text Report  ")

        report_toolbar = ttk.Frame(report_tab, style="Dark.TFrame")
        report_toolbar.pack(fill="x", pady=(0, 6))
        ttk.Button(
            report_toolbar,
            text="Copy Report to Clipboard",
            style="Secondary.TButton",
            command=self._copy_report,
        ).pack(side="right")

        self.report_text = tk.Text(
            report_tab,
            bg=self.BG_PANEL,
            fg=self.FG_PRIMARY,
            insertbackground=self.FG_PRIMARY,
            font=("Consolas", 10),
            relief="flat",
            padx=12,
            pady=10,
            wrap="none",
        )
        self.report_text.tag_configure("dorm_pinned", foreground=self.ORANGE)
        self.report_text.pack(fill="both", expand=True)

    def _make_kpi_card(
        self,
        parent: ttk.Frame,
        col: int,
        title: str,
        val: str,
        sub: str,
        val_color: str,
    ) -> tuple[tk.StringVar, tk.StringVar, ttk.Label]:
        card = ttk.Frame(parent, style="Card.TFrame", padding=(14, 10))
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
        ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
        val_var = tk.StringVar(value=val)
        val_lbl = ttk.Label(card, textvariable=val_var, style="CardValue.TLabel", foreground=val_color)
        val_lbl.pack(anchor="w", pady=(3, 2))
        sub_var = tk.StringVar(value=sub)
        ttk.Label(card, textvariable=sub_var, style="CardSub.TLabel").pack(anchor="w")
        return val_var, sub_var, val_lbl

    def _create_shift_tree(self, parent: ttk.Frame) -> tuple[ttk.Treeview, ttk.Frame]:
        container = ttk.Frame(parent, style="Dark.TFrame")
        cols = ("facility", "level_slots", "efficiency", "output", "operators")
        tree = ttk.Treeview(container, columns=cols, show="headings", height=12)
        tree.heading("facility", text="Station", anchor="w")
        tree.heading("level_slots", text="Level (Slots)", anchor="center")
        tree.heading("efficiency", text="Efficiency", anchor="e")
        tree.heading("output", text="Hourly Production / Role", anchor="w")
        tree.heading("operators", text="Assigned Operators [Elite] (Morale Drain/hr)", anchor="w")

        tree.column("facility", width=215, minwidth=170, stretch=False, anchor="w")
        tree.column("level_slots", width=112, minwidth=102, stretch=False, anchor="center")
        tree.column("efficiency", width=90, minwidth=80, stretch=False, anchor="e")
        tree.column("output", width=245, minwidth=200, stretch=False, anchor="w")
        tree.column("operators", width=560, minwidth=340, stretch=True, anchor="w")

        tree.tag_configure("prod", background="#1d2432", foreground=self.FG_PRIMARY)
        tree.tag_configure("support", background="#18202c", foreground="#cbd5e1")
        tree.tag_configure("dorm", background="#151b25", foreground="#94a3b8")
        tree.tag_configure("dorm_pinned", background="#241c15", foreground=self.ORANGE)

        vsb = ttk.Scrollbar(container, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        return tree, container

    def _focus_readout_color(self, idx: int) -> str:
        if idx in (0, 1):
            return self.CYAN
        if idx == 2:
            return self.FG_PRIMARY
        return self.GOLD

    def _on_focus_slider_changed(self, raw_val: str) -> None:
        idx = max(0, min(len(FOCUS_OPTIONS) - 1, int(round(float(raw_val)))))
        self._focus_index = idx
        self.focus_var.set(FOCUS_OPTIONS[idx][0])
        if hasattr(self, "focus_readout_lbl"):
            self.focus_readout_lbl.configure(foreground=self._focus_readout_color(idx))

    def _snap_focus_slider(self, _event: Any = None) -> None:
        self.focus_idx_var.set(float(self._focus_index))

    def _on_schedule_choice_selected(self, _event: Any = None) -> None:
        scope, _schedule = LABEL_TO_SCHEDULE_CHOICE.get(self.schedule_var.get(), ("full_base", "3x12h"))
        self.drone_mode_cb.configure(state="disabled" if scope == "tp_factory" else "readonly")
        self._refresh_layout_subtitle()

    def _refresh_layout_subtitle(self) -> None:
        tp_s = ",".join(str(x) for x in self._tp_levels) if self._tp_levels else "none"
        g_s = ",".join(str(x) for x in self._gold_levels) if self._gold_levels else "none"
        e_s = ",".join(str(x) for x in self._exp_levels) if self._exp_levels else "none"
        num_tp = len(self._tp_levels)
        num_fac = len(self._gold_levels) + len(self._exp_levels)
        num_pow = len(self._power_levels)
        if self._auto_factory_split and self._explore_lv2_tp_variants:
            split_suffix = "  |  Auto Split + TP Levels"
            badge_txt = "Auto Split + TP/Fac Levels: ON"
        elif self._auto_factory_split:
            split_suffix = "  |  Auto Split"
            badge_txt = "Auto Gold/EXP Split: ON"
        else:
            split_suffix = ""
            badge_txt = ""
        self.layout_summary_var.set(
            f"  |  {num_tp}-{num_fac}-{num_pow}  (TP [{tp_s}], Gold [{g_s}], EXP [{e_s}]){split_suffix}"
        )
        self.auto_split_badge_var.set(badge_txt)
        cfg_tmp = build_full_base_config(
            {},
            self._tp_levels,
            self._gold_levels,
            self._exp_levels,
            power_levels=self._power_levels,
            dorm_levels=self._dorm_levels,
            office_level=self._office_level,
            reception_level=self._reception_level,
            workshop_level=self._workshop_level,
            training_level=self._training_level,
        )
        pinfo = cfg_tmp["power"]
        if pinfo["is_valid"]:
            self.power_badge_var.set(f"Power: {pinfo['power_used']}/{pinfo['power_supply']} (OK)")
            self.power_badge_lbl.configure(foreground=self.GREEN)
        else:
            self.power_badge_var.set(
                f"Power: {pinfo['power_used']}/{pinfo['power_supply']} (Over by {-pinfo['power_surplus']}!)"
            )
            self.power_badge_lbl.configure(foreground=self.RED)

    def _open_custom_layout_dialog(self) -> None:
        prev_avg = _avg_dorm_recovery(self._dorm_levels)
        dlg = BaseConfigDialog(
            self,
            self._tp_levels,
            self._gold_levels,
            self._exp_levels,
            self._power_levels,
            self._dorm_levels,
            office_level=self._office_level,
            reception_level=self._reception_level,
            workshop_level=self._workshop_level,
            training_level=self._training_level,
            auto_factory_split=self._auto_factory_split,
            explore_lv2_tp_variants=self._explore_lv2_tp_variants,
        )
        self.wait_window(dlg)
        if dlg.result is not None:
            (
                self._tp_levels,
                self._gold_levels,
                self._exp_levels,
                self._power_levels,
                self._dorm_levels,
                self._office_level,
                self._reception_level,
                self._workshop_level,
                self._training_level,
                self._auto_factory_split,
                self._explore_lv2_tp_variants,
            ) = dlg.result
            # Auto-update Dorm Recovery if the user hadn't customized it away from the previous layout's average
            try:
                cur_rec = float(self.dorm_var.get().strip())
                if abs(cur_rec - prev_avg) < 1e-6:
                    self.dorm_var.set(f"{_avg_dorm_recovery(self._dorm_levels):.2f}".rstrip("0").rstrip(".") if _avg_dorm_recovery(self._dorm_levels) != 2.0 else "2.0")
            except ValueError:
                pass
            self._refresh_layout_subtitle()

    def _selected_profile_name(self) -> str | None:
        return self._profile_label_to_name.get(self.profile_var.get())

    def _is_krooster_source(self, raw: str) -> bool:
        text = raw.strip().lower()
        if not text:
            return False
        if text.startswith(("http://", "https://", "krooster.com/", "www.krooster.com/")):
            return True
        if Path(raw.strip()).exists():
            return False
        return "/" not in text and "\\" not in text and "." not in text

    def _update_profile_action_states(self) -> None:
        sel_name = self._selected_profile_name()
        self.delete_profile_btn.configure(state="normal" if (sel_name and not self._running) else "disabled")
        can_sync = not self._running and self._is_krooster_source(self.url_var.get())
        self.sync_btn.configure(state="normal" if can_sync else "disabled")

    def _refresh_profile_dropdown(
        self,
        select_name: str | None = None,
        select_last: bool = False,
    ) -> None:
        profiles = self._profile_store.list_profiles()
        self._profile_label_to_name.clear()
        labels: list[str] = [NEW_PROFILE_LABEL]
        name_to_label: dict[str, str] = {}
        for entry in profiles:
            pname = str(entry["name"])
            label = f"{pname} ({entry['operator_count']} ops — {entry['updated_at']})"
            labels.append(label)
            self._profile_label_to_name[label] = pname
            name_to_label[pname.lower()] = label
        self.profile_cb.configure(values=tuple(labels))

        chosen_entry: dict[str, Any] | None = None
        if select_name:
            chosen_entry = self._profile_store.get_profile(select_name)
        elif select_last:
            chosen_entry = self._profile_store.get_last_profile()

        if chosen_entry is not None and chosen_entry["name"].lower() in name_to_label:
            self.profile_var.set(name_to_label[chosen_entry["name"].lower()])
            self.url_var.set(str(chosen_entry.get("source", "")))
            if select_last:
                self.status_var.set(
                    f"Loaded saved profile '{chosen_entry['name']}' "
                    f"({chosen_entry['operator_count']} ops, synced {chosen_entry['updated_at']}) "
                    f"— click Optimize or Sync from Krooster."
                )
        else:
            self.profile_var.set(NEW_PROFILE_LABEL)
        self._update_profile_action_states()

    def _on_profile_selected(self, _event: Any = None) -> None:
        sel_name = self._selected_profile_name()
        if not sel_name:
            self._profile_store.set_last_profile(None)
            self._update_profile_action_states()
            return
        entry = self._profile_store.get_profile(sel_name)
        if entry is None:
            self._refresh_profile_dropdown()
            return
        self.url_var.set(str(entry.get("source", "")))
        self._profile_store.set_last_profile(entry["name"])
        self.status_var.set(
            f"Selected saved profile '{entry['name']}' "
            f"({entry['operator_count']} ops, synced {entry['updated_at']})."
        )
        self._update_profile_action_states()

    def _delete_selected_profile(self) -> None:
        if self._running:
            return
        sel_name = self._selected_profile_name()
        if not sel_name:
            return
        if not messagebox.askyesno("Delete Saved Profile", f"Delete locally cached profile '{sel_name}'?", parent=self):
            return
        self._profile_store.delete_profile(sel_name)
        self.url_var.set("")
        self._refresh_profile_dropdown(select_last=False)
        self.status_var.set(f"Deleted saved profile '{sel_name}'.")

    def start_sync_profile(self) -> None:
        if self._running:
            return
        raw_source = self.url_var.get().strip()
        if not raw_source:
            messagebox.showerror("Missing Source", "Enter a Krooster profile link or username to sync.", parent=self)
            return
        sel_name = self._selected_profile_name()
        self._running = True
        self.run_btn.configure(state="disabled")
        self.sync_btn.configure(state="disabled")
        self.delete_profile_btn.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Syncing profile from Krooster...")

        worker = threading.Thread(
            target=self._worker_sync_profile,
            args=(raw_source, sel_name),
            daemon=True,
        )
        worker.start()
        self.after(80, self._poll_worker)

    def _worker_sync_profile(self, raw_source: str, preferred_name: str | None) -> None:
        try:
            db_path = resolve_resource("data/operators_base_skills.json")
            _, runtime_dir = get_app_paths()
            source, needs_convert = normalize_krooster_input(raw_source)
            if not needs_convert:
                raise ValueError("Sync from Krooster requires a Krooster URL, username, or local Krooster JSON export.")
            tmp_csv = runtime_dir / "config" / "my_roster.csv"
            convert_krooster_to_csv(source, tmp_csv, db_path)
            owned_ops = load_roster(tmp_csv, db_path)
            if not owned_ops:
                raise ValueError("No owned operators were found in the provided Krooster profile.")
            existing = self._profile_store.find_by_source(source)
            profile_name = preferred_name or (existing["name"] if existing else derive_profile_name(source))
            entry = self._profile_store.save_profile(profile_name, source, tmp_csv, len(owned_ops))
            self._result_queue.put(("sync_ok", entry))
        except Exception as exc:  # noqa: BLE001
            self._result_queue.put(("sync_err", str(exc)))

    def _browse_file(self) -> None:
        _, runtime_dir = get_app_paths()
        path = filedialog.askopenfilename(
            initialdir=str(runtime_dir),
            title="Select Krooster JSON or Roster CSV/JSON",
            filetypes=[("Roster / Krooster files", "*.csv *.json"), ("All files", "*.*")],
        )
        if path:
            self.url_var.set(path)
            self.profile_var.set(NEW_PROFILE_LABEL)
            self._update_profile_action_states()

    def start_optimization(self) -> None:
        if self._running:
            return

        raw_source = self.url_var.get()
        try:
            dorm_rate = float(self.dorm_var.get().strip())
            if dorm_rate <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Invalid Dorm Recovery", "Dorm recovery rate must be a positive number (e.g. 2.0 or 3.5)."
            )
            return

        scope, schedule = LABEL_TO_SCHEDULE_CHOICE.get(self.schedule_var.get(), ("full_base", "3x12h"))
        mode = "cycle_avg"
        focus = LABEL_TO_FOCUS.get(self.focus_var.get(), FOCUS_OPTIONS[DEFAULT_FOCUS_INDEX][1])
        raw_val_drones, allow_tp_drones = LABEL_TO_DRONE_MODE.get(self.drone_mode_var.get(), (True, False))
        value_drones = bool(raw_val_drones) and scope == "full_base"
        auto_factory_split = self._auto_factory_split
        explore_lv2_tp_variants = bool(auto_factory_split and self._explore_lv2_tp_variants)
        selected_profile = self._selected_profile_name()
        layout_params = (
            list(self._tp_levels),
            list(self._gold_levels),
            list(self._exp_levels),
            list(self._power_levels),
            list(self._dorm_levels),
            self._office_level,
            self._reception_level,
            self._workshop_level,
            self._training_level,
        )

        self._running = True
        self.run_btn.configure(state="disabled")
        self.sync_btn.configure(state="disabled")
        self.delete_profile_btn.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Starting optimization...")

        worker = threading.Thread(
            target=self._worker_run,
            args=(
                raw_source,
                selected_profile,
                scope,
                schedule,
                mode,
                dorm_rate,
                focus,
                value_drones,
                allow_tp_drones,
                auto_factory_split,
                explore_lv2_tp_variants,
                layout_params,
            ),
            daemon=True,
        )
        worker.start()
        self.after(80, self._poll_worker)

    def _worker_run(
        self,
        raw_source: str,
        selected_profile: str | None,
        scope: str,
        schedule: str,
        mode: str,
        dorm_rate: float,
        focus: str,
        value_drones: bool,
        allow_tp_drones: bool,
        auto_factory_split: bool,
        explore_lv2_tp_variants: bool,
        layout_params: tuple[list[int], list[int], list[int], list[int], list[int], int, int, int, int],
    ) -> None:
        try:
            (tp_lvs, gold_lvs, exp_lvs, pwr_lvs, dorm_lvs, off_lv, rec_lv, wrk_lv, trn_lv) = layout_params
            config_path = resolve_resource("config/base_config.json")
            db_path = resolve_resource("data/operators_base_skills.json")
            _, runtime_dir = get_app_paths()

            with config_path.open("r", encoding="utf-8") as f:
                base_config = json.load(f)

            if scope == "full_base":
                config = build_full_base_config(
                    base_config,
                    tp_lvs,
                    gold_lvs,
                    exp_lvs,
                    power_levels=pwr_lvs,
                    dorm_levels=dorm_lvs,
                    office_level=off_lv,
                    reception_level=rec_lv,
                    workshop_level=wrk_lv,
                    training_level=trn_lv,
                )
            else:
                config = build_layout_config(base_config, tp_lvs, gold_lvs, exp_lvs)
            config["morale"]["dorm_recovery_per_hour"] = dorm_rate
            config.setdefault("economics", {})["allow_tp_drones"] = bool(allow_tp_drones)

            source, needs_convert = normalize_krooster_input(raw_source)
            cached = (
                self._profile_store.get_profile(selected_profile) if selected_profile else None
            )
            if cached is None or cached.get("source", "").strip().rstrip("/").lower() != source.strip().rstrip("/").lower():
                cached = self._profile_store.find_by_source(source)

            if cached is not None:
                roster_path = self._profile_store.get_csv_path(cached)
                owned_ops = load_roster(roster_path, db_path)
                if not owned_ops:
                    raise ValueError(f"Cached profile '{cached['name']}' contains no owned operators.")
                self._profile_store.set_last_profile(cached["name"])
                active_profile_name = str(cached["name"])
                self._result_queue.put(
                    ("status", f"Using cached profile '{active_profile_name}' ({len(owned_ops)} ops)...")
                )
            else:
                if needs_convert:
                    self._result_queue.put(("status", "Fetching roster from Krooster..."))
                    out_csv = runtime_dir / "config" / "my_roster.csv"
                    convert_krooster_to_csv(source, out_csv, db_path)
                    roster_path = out_csv
                else:
                    self._result_queue.put(("status", "Loading local roster..."))
                    roster_path = Path(source)

                owned_ops = load_roster(roster_path, db_path)
                if not owned_ops:
                    raise ValueError("No owned operators were found in the provided profile/file.")

                profile_name = selected_profile or derive_profile_name(source)
                saved = self._profile_store.save_profile(profile_name, source, roster_path, len(owned_ops))
                active_profile_name = str(saved["name"])

            if auto_factory_split:
                split_res = optimize_with_auto_factory_split(
                    owned_ops,
                    config,
                    scope=scope,
                    schedule=schedule,
                    mode=mode,
                    focus=focus,
                    value_drones=value_drones,
                    explore_lv2_tp_variants=explore_lv2_tp_variants,
                    progress_cb=lambda msg: self._result_queue.put(("status", msg)),
                )
                ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation = split_res.evaluation
                config = split_res.config
                drone_val = split_res.drone_lmd_value
                if scope == "tp_factory":
                    report = build_text_report(
                        source,
                        len(owned_ops),
                        ev,  # type: ignore[arg-type]
                        config,
                        mode,
                        focus=focus,
                        auto_factory_split=True,
                        explore_lv2_tp_variants=explore_lv2_tp_variants,
                    )
                elif schedule == "2shift":
                    report = build_full_text_report(
                        source,
                        len(owned_ops),
                        ev,  # type: ignore[arg-type]
                        config,
                        mode,
                        focus=focus,
                        drone_lmd_value=drone_val,
                        auto_factory_split=True,
                        explore_lv2_tp_variants=explore_lv2_tp_variants,
                    )
                else:
                    report = build_cyclic_text_report(
                        source,
                        len(owned_ops),
                        ev,  # type: ignore[arg-type]
                        config,
                        focus=focus,
                        drone_lmd_value=drone_val,
                        auto_factory_split=True,
                        explore_lv2_tp_variants=explore_lv2_tp_variants,
                    )
            else:
                drone_val = (
                    compute_drone_value(config, focus=focus)
                    if (scope == "full_base" and value_drones)
                    else 0.0
                )
                if scope == "tp_factory":
                    self._result_queue.put(("status", "Solving TP + Factory Only (2-shift)..."))
                    ev = optimize_two_shifts(
                        owned_ops, config, mode=mode, focus=focus
                    )
                    report = build_text_report(source, len(owned_ops), ev, config, mode, focus=focus)
                elif schedule == "2shift":
                    self._result_queue.put(("status", "Solving Full Base (2-shift)..."))
                    ev = optimize_two_shifts_stage2(
                        owned_ops, config, mode=mode, focus=focus, drone_lmd_value=drone_val
                    )
                    report = build_full_text_report(
                        source, len(owned_ops), ev, config, mode, focus=focus, drone_lmd_value=drone_val
                    )
                else:
                    num_shifts, shift_hours = parse_cyclic_schedule(schedule)
                    self._result_queue.put(
                        ("status", f"Solving Full Base ({num_shifts}×{int(shift_hours)}h cyclic)...")
                    )
                    ev = optimize_cyclic_shifts(
                        owned_ops,
                        config,
                        shift_hours=shift_hours,
                        num_shifts=num_shifts,
                        focus=focus,
                        drone_lmd_value=drone_val,
                    )
                    report = build_cyclic_text_report(
                        source, len(owned_ops), ev, config, focus=focus, drone_lmd_value=drone_val
                    )

            self._result_queue.put(
                (
                    "ok",
                    (
                        source,
                        len(owned_ops),
                        ev,
                        config,
                        report,
                        focus,
                        drone_val,
                        auto_factory_split,
                        explore_lv2_tp_variants,
                        active_profile_name,
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001
            self._result_queue.put(("err", str(exc)))

    def _poll_worker(self) -> None:
        while True:
            try:
                status, payload = self._result_queue.get_nowait()
            except queue.Empty:
                if self._running:
                    self.after(80, self._poll_worker)
                return

            if status == "status":
                self.status_var.set(payload)
                continue

            self._running = False
            self.progress.stop()
            self.run_btn.configure(state="normal")

            if status == "sync_ok":
                entry = payload
                self._refresh_profile_dropdown(select_name=entry["name"])
                self.status_var.set(
                    f"Synced '{entry['name']}' ({entry['operator_count']} ops) from Krooster."
                )
                return

            if status == "sync_err":
                self._update_profile_action_states()
                self.status_var.set("Error syncing from Krooster.")
                messagebox.showerror("Krooster Sync Failed", payload)
                return

            if status == "err":
                self._update_profile_action_states()
                self.status_var.set("Error during optimization.")
                messagebox.showerror("Optimization Failed", payload)
                return

            (
                source,
                owned_count,
                ev,
                config,
                report,
                focus,
                drone_val,
                auto_factory_split,
                explore_lv2_tp_variants,
                active_profile_name,
            ) = payload
            self._last_eval = ev
            self._last_config = config
            self._last_focus = focus
            self._last_drone_lmd_value = drone_val
            self._last_auto_factory_split = auto_factory_split
            self._last_explore_lv2_tp_variants = explore_lv2_tp_variants
            self.export_btn.configure(state="normal")
            self._refresh_profile_dropdown(select_name=active_profile_name)
            self._populate_results(source, owned_count, ev, config, report)
            return

    def _populate_results(
        self,
        source: str,
        owned_count: int,
        ev: TwoShiftEvaluation | FullTwoShiftEvaluation | FullCyclicEvaluation,
        config: dict[str, Any],
        report: str,
    ) -> None:
        self.status_var.set(f"Optimized {owned_count} owned operators from {source}")
        self.drone_banner_var.set(_format_drone_banner(ev))

        if isinstance(ev, (FullCyclicEvaluation, FullTwoShiftEvaluation)):
            self.kpi_lmd[0].set(f"{ev.total_trading_lmd_per_hour * 24.0:,.0f} LMD/day")
            if ev.drone_lmd_per_hour > 1e-6:
                self.kpi_lmd[1].set(
                    f"{ev.avg_trading_lmd_per_hour * 24.0:,.0f} base + {ev.drone_lmd_per_hour * 24.0:,.0f} drones"
                )
            else:
                self.kpi_lmd[1].set(f"{ev.total_trading_lmd_per_hour:,.1f} LMD/hr")

            self.kpi_exp[0].set(f"{ev.total_exp_per_hour * 24.0:,.0f} EXP/day")
            if ev.drone_exp_per_hour > 1e-6:
                self.kpi_exp[1].set(
                    f"{ev.avg_exp_per_hour * 24.0:,.0f} base + {ev.drone_exp_per_hour * 24.0:,.0f} drones"
                )
            else:
                self.kpi_exp[1].set(f"{ev.total_exp_per_hour:,.1f} EXP/hr")

            net_gold_day = ev.total_net_gold_per_hour * 24.0
            incl_drones = (
                " (incl. drones)"
                if (ev.drone_gold_produced_per_hour > 1e-6 or ev.drone_gold_consumed_per_hour > 1e-6)
                else ""
            )
            self.kpi_gold[0].set(f"{_format_net_gold(net_gold_day, 1)} bars/day")
            self.kpi_gold[1].set(
                f"Made {ev.total_gold_produced_per_hour * 24.0:.1f} vs Used {ev.total_gold_consumed_per_hour * 24.0:.1f}/day{incl_drones}"
            )
            self.kpi_gold[2].configure(foreground=self.GREEN if net_gold_day >= -0.05 else self.GOLD)
        else:
            self.kpi_lmd[0].set(f"{ev.avg_trading_lmd_per_hour * 24.0:,.0f} LMD/day")
            self.kpi_lmd[1].set(f"{ev.avg_trading_lmd_per_hour:,.1f} LMD/hr")

            self.kpi_exp[0].set(f"{ev.avg_exp_per_hour * 24.0:,.0f} EXP/day")
            self.kpi_exp[1].set(f"{ev.avg_exp_per_hour:,.1f} EXP/hr")

            net_gold_day = ev.avg_net_gold_per_hour * 24.0
            self.kpi_gold[0].set(f"{_format_net_gold(net_gold_day, 1)} bars/day")
            self.kpi_gold[1].set(
                f"Made {ev.avg_gold_produced_per_hour * 24.0:.1f} vs Used {ev.avg_gold_consumed_per_hour * 24.0:.1f}/day"
            )
            self.kpi_gold[2].configure(foreground=self.GREEN if net_gold_day >= -0.05 else self.GOLD)

        if isinstance(ev, FullCyclicEvaluation):
            self.kpi_shift_a[0].set(f"{ev.num_shifts} × {ev.shift_hours:.0f} hr ({ev.cycle_hours:.0f}h)")
            self.kpi_shift_a[1].set(f"Drones: {ev.avg_drone_rate_per_hour:.1f}/hr | {_count_reused_prod_ops(ev, config)} reused")

            feas_txt = "10-Cycle OK" if ev.steady_state_feasible else "Violation!"
            self.kpi_shift_b[0].set(feas_txt)
            self.kpi_shift_b[1].set(f"Dorms: {ev.max_dorm_used}/{ev.dorm_capacity} | Min morale: {ev.min_morale_seen:.1f}")
            self.kpi_shift_b[2].configure(foreground=self.GREEN if ev.steady_state_feasible else self.RED)

            if ev.morale_violations:
                self.bottleneck_var.set(f"Violations: {', '.join(ev.morale_violations[:3])}")
            else:
                self.bottleneck_var.set(
                    f"Cyclic {ev.num_shifts}×{ev.shift_hours:.0f}h Verified  |  "
                    f"Score: {ev.objective_per_hour:,.1f} value/hr  |  "
                    f"Dorms: {ev.max_dorm_used}/{ev.dorm_capacity}  |  "
                    f"Min morale seen: {ev.min_morale_seen:.2f}/24.0"
                )

            for idx in range(len(self.shift_tabs)):
                if idx < ev.num_shifts:
                    self.notebook.tab(self.shift_tabs[idx], state="normal", text=f"  Shift {idx + 1}  ")
                else:
                    self.notebook.hide(self.shift_tabs[idx])
            for idx, sh in enumerate(ev.shifts):
                self.shift_headers[idx].set(
                    f"Shift {idx + 1} ({ev.shift_hours:.0f} hr | {sh.instant_value_per_hour:,.1f} value/hr)  —  {_token_line(sh)}"
                )
                self._fill_full_tree(self.shift_trees[idx], sh, config)
        else:
            uptime_pct = 100.0 * ev.shift_a_hours / ev.cycle_hours
            self.kpi_shift_a[0].set(f"{ev.shift_a_hours:.2f} hr ({uptime_pct:.1f}%)")
            if isinstance(ev, FullTwoShiftEvaluation):
                self.kpi_shift_a[1].set(f"Cycle: {ev.cycle_hours:.2f} hr | Drones: {ev.avg_drone_rate_per_hour:.1f}/hr")
            else:
                self.kpi_shift_a[1].set(f"Full cycle: {ev.cycle_hours:.2f} hr")

            b_str = ", ".join(ev.bottleneck_operators_a) or "None"
            if isinstance(ev, FullTwoShiftEvaluation):
                if not ev.steady_state_feasible:
                    self.kpi_shift_b[0].set(f"{ev.shift_b_hours:.2f} hr (Fatigue Warning!)")
                    self.kpi_shift_b[1].set(
                        f"Max B drain: {ev.max_shift_b_morale_used:.1f}/24 | Dorms: {ev.peak_draining_ops}/{ev.dorm_capacity}"
                    )
                    self.kpi_shift_b[2].configure(foreground=self.RED)
                    self.bottleneck_var.set(f"Shift A Fatigue Bottleneck(s):  {b_str}")
                elif not ev.dorm_capacity_feasible:
                    self.kpi_shift_b[0].set(f"Dorm Overflow ({ev.peak_draining_ops}/{ev.dorm_capacity})")
                    self.kpi_shift_b[1].set(
                        f"Shift B: {ev.shift_b_hours:.2f} hr | Max B drain: {ev.max_shift_b_morale_used:.1f}/24"
                    )
                    self.kpi_shift_b[2].configure(foreground=self.GOLD)
                    self.bottleneck_var.set(
                        f"2-Shift Dorm Overflow: {ev.peak_draining_ops} draining ops > {ev.dorm_capacity} Dorm slots "
                        f"(use 3×12h or 3×8h Cyclic for 20-slot sustainability)  |  Shift A Bottleneck(s): {b_str}"
                    )
                else:
                    self.kpi_shift_b[0].set(f"{ev.shift_b_hours:.2f} hr (Sustainable)")
                    self.kpi_shift_b[1].set(
                        f"Max B drain: {ev.max_shift_b_morale_used:.1f}/24 | Dorms: {ev.peak_draining_ops}/{ev.dorm_capacity}"
                    )
                    self.kpi_shift_b[2].configure(foreground=self.GREEN)
                    self.bottleneck_var.set(f"Shift A Fatigue Bottleneck(s):  {b_str}")
            else:
                feas_txt = "Sustainable" if ev.steady_state_feasible else "Fatigue Warning!"
                self.kpi_shift_b[0].set(f"{ev.shift_b_hours:.2f} hr ({feas_txt})")
                self.kpi_shift_b[1].set(f"Max B drain: {ev.max_shift_b_morale_used:.1f} / 24.0 morale")
                self.kpi_shift_b[2].configure(foreground=self.GREEN if ev.steady_state_feasible else self.RED)
                self.bottleneck_var.set(f"Shift A Fatigue Bottleneck(s):  {b_str}")

            self.notebook.hide(self.shift_tabs[2])
            self.notebook.hide(self.shift_tabs[3])
            self.notebook.tab(self.shift_tabs[0], text="  Shift A  ")
            self.notebook.tab(self.shift_tabs[1], text="  Shift B  ")

            if isinstance(ev, FullTwoShiftEvaluation):
                self.shift_headers[0].set(
                    f"Shift A ({ev.shift_a_hours:.2f} hr | {uptime_pct:.1f}% | {ev.shift_a.instant_value_per_hour:,.1f} value/hr)  —  {_token_line(ev.shift_a)}"
                )
                self.shift_headers[1].set(
                    f"Shift B ({ev.shift_b_hours:.2f} hr | {ev.shift_b.instant_value_per_hour:,.1f} value/hr)  —  {_token_line(ev.shift_b)}"
                )
                self._fill_full_tree(self.shift_trees[0], ev.shift_a, config)
                self._fill_full_tree(self.shift_trees[1], ev.shift_b, config)
            else:
                self.shift_headers[0].set(
                    f"Shift A — Best Teams (Run for {ev.shift_a_hours:.2f} hr | {uptime_pct:.1f}% of cycle)"
                )
                self.shift_headers[1].set(
                    f"Shift B — Rotation Teams (Run for {ev.shift_b_hours:.2f} hr while Shift A recovers in Dorms)"
                )
                self._fill_tree(self.shift_trees[0], ev.shift_a, config)
                self._fill_tree(self.shift_trees[1], ev.shift_b, config)

        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", report)
        pinned_re = re.compile(r"[^,|]+?\[E\d+\] \[PINNED:[A-Z]+\]")
        for line_no, line in enumerate(report.splitlines(), start=1):
            for match in pinned_re.finditer(line):
                raw_span = match.group(0)
                start_col = match.start() + (len(raw_span) - len(raw_span.lstrip()))
                self.report_text.tag_add("dorm_pinned", f"{line_no}.{start_col}", f"{line_no}.{match.end()}")

    def _fill_tree(self, tree: ttk.Treeview, shift: ShiftEvaluation, config: dict[str, Any]) -> None:
        for item in tree.get_children():
            tree.delete(item)
        all_facs = list(config["facilities"]["factories"]) + list(config["facilities"]["trading_posts"])
        for fac in all_facs:
            r = shift.rooms[fac["id"]]
            eff_str, out_str = _format_room_output(r)
            tree.insert(
                "",
                "end",
                values=(
                    fac["name"],
                    f"Lv.{r.level} ({len(r.operators)}/{fac['max_operators']})",
                    eff_str.strip(),
                    out_str,
                    format_ops_cell(r.operators, r.drains_per_hour),
                ),
                tags=("prod",),
            )

    def _fill_full_tree(self, tree: ttk.Treeview, shift: FullShiftEvaluation, config: dict[str, Any]) -> None:
        for item in tree.get_children():
            tree.delete(item)
        all_facs = _ordered_full_facilities(config)
        num_pp = len(config["facilities"].get("power_plants", []))
        for fac in all_facs:
            fid = fac["id"]
            if fid not in shift.rooms:
                continue
            r = shift.rooms[fid]
            eff_str, out_str = _format_room_output(r, shift.drone_rate_per_hour, num_pp)
            if r.room_type == "DORMITORY":
                pinned_ops: list[tuple[OwnedOperator, str]] = []
                resting_ops: list[OwnedOperator] = []
                for op in r.operators:
                    lbl = get_dorm_pinned_tag(op)
                    if lbl is not None:
                        pinned_ops.append((op, lbl))
                    else:
                        resting_ops.append(op)
                if pinned_ops:
                    tok_summary = "/".join(dict.fromkeys(lbl for _, lbl in pinned_ops))
                    pinned_cell = ",  ".join(f"{op.name} [E{op.elite}] [{lbl}]" for op, lbl in pinned_ops)
                    pinned_station = f"{fac['name']} (Pinned)" if resting_ops else fac["name"]
                    tree.insert(
                        "",
                        "end",
                        values=(
                            pinned_station,
                            f"Lv.{r.level} ({len(pinned_ops)}/{fac['max_operators']})",
                            "—",
                            f"Pinned Token Holder ({tok_summary})",
                            pinned_cell,
                        ),
                        tags=("dorm_pinned",),
                    )
                    if resting_ops:
                        tree.insert(
                            "",
                            "end",
                            values=(
                                f"{fac['name']} (Rest)",
                                f"Lv.{r.level} ({len(resting_ops)}/{fac['max_operators']})",
                                "—",
                                "Resting (Auto-assign OK)",
                                format_ops_cell(tuple(resting_ops), (), include_drain=False),
                            ),
                            tags=("dorm",),
                        )
                else:
                    tree.insert(
                        "",
                        "end",
                        values=(
                            fac["name"],
                            f"Lv.{r.level} ({len(r.operators)}/{fac['max_operators']})",
                            "—",
                            "Resting (Auto-assign OK)",
                            format_ops_cell(r.operators, r.drains_per_hour, include_drain=False),
                        ),
                        tags=("dorm",),
                    )
                continue
            tag = "prod" if r.room_type in ("TRADING", "MANUFACTURE") else "support"
            tree.insert(
                "",
                "end",
                values=(
                    fac["name"],
                    f"Lv.{r.level} ({len(r.operators)}/{fac['max_operators']})",
                    eff_str.strip(),
                    out_str,
                    format_ops_cell(r.operators, r.drains_per_hour, include_drain=True),
                ),
                tags=(tag,),
            )

    def _copy_report(self) -> None:
        content = self.report_text.get("1.0", "end-1c")
        if not content.strip():
            return
        self.clipboard_clear()
        self.clipboard_append(content)
        self.status_var.set("Copied full text report to clipboard.")

    def _export_json(self) -> None:
        if self._last_eval is None or self._last_config is None:
            return
        _, runtime_dir = get_app_paths()
        default_name = (
            f"schedule_{self._last_eval.num_shifts}x{int(self._last_eval.shift_hours)}h.json"
            if isinstance(self._last_eval, FullCyclicEvaluation)
            else "schedule_2shift.json"
        )
        path = filedialog.asksaveasfilename(
            initialdir=str(runtime_dir),
            defaultextension=".json",
            initialfile=default_name,
            title="Export Schedule JSON",
            filetypes=[("JSON files", "*.json")],
        )
        if path:
            with Path(path).open("w", encoding="utf-8") as f:
                json.dump(
                    _serialize_any_eval(
                        self._last_eval,
                        self._last_config,
                        focus=self._last_focus,
                        drone_lmd_value=self._last_drone_lmd_value,
                        auto_factory_split=self._last_auto_factory_split,
                        explore_lv2_tp_variants=self._last_explore_lv2_tp_variants,
                    ),
                    f,
                    indent=2,
                )
            self.status_var.set(f"Saved JSON schedule to {path}")


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SimplexIsland.DesktopApp.1")
    except Exception:  # noqa: BLE001
        pass

    app = OptimizerApp()
    if "--self-test" in sys.argv:
        from ortools.linear_solver import pywraplp

        if (
            pywraplp.Solver.CreateSolver("SCIP")
            or pywraplp.Solver.CreateSolver("CBC")
            or pywraplp.Solver.CreateSolver("HIGHS")
        ) is None:
            sys.exit(3)
        # Ensure full-base, cyclic optimizer, split optimizer, and profile store modules are bundled and importable
        if (
            optimize_two_shifts_stage2 is None
            or optimize_cyclic_shifts is None
            or optimize_with_auto_factory_split is None
            or ProfileStore is None
        ):
            sys.exit(4)
        cfg = resolve_resource("config/base_config.json")
        db = resolve_resource("data/operators_base_skills.json")
        ico = resolve_resource("assets/closure.ico")
        png = resolve_resource("assets/closure.png")
        if not (cfg.exists() and db.exists() and ico.exists() and png.exists()):
            sys.exit(2)
        app.after(600, app._on_close)
    app.mainloop()


if __name__ == "__main__":
    main()
