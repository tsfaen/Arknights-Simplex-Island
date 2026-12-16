"""Desktop GUI for Simplex Island.

Allows entering a public Krooster profile URL (or username / local CSV/JSON file),
defaulting to a 2-5-2 Max Right base layout with custom facility configuration
(Lv.1-3 Trading Posts and Factories), running the converter and MILP two-shift solver,
and viewing KPI metrics, Shift A & Shift B station tables, and a copyable report.
"""

from __future__ import annotations

import ctypes
import json
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from convert_krooster import convert_krooster_to_csv
from optimize_base import _eval_to_dict
from src.evaluator import ShiftEvaluation, TwoShiftEvaluation
from src.layout import (
    DEFAULT_LAYOUT_KEY,
    LAYOUT_PRESETS,
    build_layout_config,
    format_layout_summary,
)
from src.optimizer import optimize_two_shifts
from src.roster import OwnedOperator, load_roster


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
        # Local .csv is already in optimizer format; local .json may be Krooster export or roster list
        if local_path.suffix.lower() == ".json":
            with local_path.open("r", encoding="utf-8-sig") as f:
                sample = json.load(f)
            if isinstance(sample, dict):
                return str(local_path), True
        return str(local_path), False

    # Treat bare identifier without path separators/extensions as a Krooster username
    if "/" not in text and "\\" not in text and "." not in text:
        return f"https://krooster.com/u/{text}", True

    raise FileNotFoundError(f"Could not find local file or valid Krooster URL: {text}")


LAYOUT_OPTIONS: tuple[tuple[str, str], ...] = tuple(
    (label, key) for key, (label, _tp, _g, _e) in LAYOUT_PRESETS.items()
) + (("Configure...", "custom"),)
LABEL_TO_LAYOUT: dict[str, str] = {label: key for label, key in LAYOUT_OPTIONS}

FOCUS_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Parity (Default)", "parity"),
    ("Gold Focus", "gold"),
    ("EXP Focus", "exp"),
)
LABEL_TO_FOCUS: dict[str, str] = {label: key for label, key in FOCUS_OPTIONS}


def format_ops_cell(ops: tuple[OwnedOperator, ...], drains: tuple[float, ...]) -> str:
    if not ops:
        return "(empty)"
    return ",  ".join(f"{op.name} [E{op.elite}] ({d:.2f}/hr)" for op, d in zip(ops, drains))


def build_text_report(
    source_desc: str,
    owned_count: int,
    ev: TwoShiftEvaluation,
    config: dict[str, Any],
    mode: str,
    gold_mode: str,
    focus: str = "parity",
) -> str:
    lines: list[str] = []
    lines.append(f"Source           : {source_desc} ({owned_count} owned operators)")
    lines.append(f"Base Layout      : {format_layout_summary(config)}")
    lines.append(
        f"Settings         : mode={mode}, gold_mode={gold_mode}, focus={focus}, "
        f"dorm_recovery={config['morale']['dorm_recovery_per_hour']}/hr"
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

    all_facs = list(config["facilities"]["trading_posts"]) + list(config["facilities"]["factories"])
    for label, sh, hrs in (
        ("Shift A", ev.shift_a, ev.shift_a_hours),
        ("Shift B", ev.shift_b, ev.shift_b_hours),
    ):
        lines.append("")
        lines.append(f"=== {label} ({hrs:.2f} hr) ===")
        for fac in all_facs:
            r = sh.rooms[fac["id"]]
            if r.room_type == "TRADING":
                out_str = f"{r.lmd_per_hour:,.1f} LMD/hr ({r.gold_consumed_per_hour:.2f} Gold/hr)"
            elif r.product == "F_GOLD":
                out_str = f"{r.gold_produced_per_hour:.2f} Gold/hr ({r.gold_lmd_equiv_per_hour:,.1f} LMD-eq/hr)"
            else:
                out_str = f"{r.exp_per_hour:,.1f} EXP/hr"
            lines.append(
                f"  {fac['name']:<28} | Lv{r.level} ({len(r.operators)}/{fac['max_operators']}) "
                f"| {r.efficiency_pct:+6.1f}% | {out_str:<34} | {format_ops_cell(r.operators, r.drains_per_hour)}"
            )

    return "\n".join(lines)


class BaseConfigDialog(tk.Toplevel):
    """Modal dialog for configuring custom facility counts and Lv.1/2/3 levels."""

    def __init__(
        self,
        parent: OptimizerApp,
        tp_levels: list[int],
        gold_levels: list[int],
        exp_levels: list[int],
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

        self.result: tuple[list[int], list[int], list[int]] | None = None
        self._tp_levels = list(tp_levels)
        self._gold_levels = list(gold_levels)
        self._exp_levels = list(exp_levels)

        self.tp_count_var = tk.IntVar(value=len(self._tp_levels))
        self.gold_count_var = tk.IntVar(value=len(self._gold_levels))
        self.exp_count_var = tk.IntVar(value=len(self._exp_levels))
        self.summary_var = tk.StringVar()

        self._tp_level_vars: list[tk.IntVar] = []
        self._gold_level_vars: list[tk.IntVar] = []
        self._exp_level_vars: list[tk.IntVar] = []

        outer = ttk.Frame(self, style="Panel.TFrame", padding=(18, 16))
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        ttk.Label(outer, text="Custom Production Facilities", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Set facility counts and individual room levels (Lv.1 = 1 slot, Lv.2 = 2 slots, Lv.3 = 3 slots).",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        counts_frame = ttk.Frame(outer, style="Panel.TFrame")
        counts_frame.pack(fill="x", pady=(0, 10))
        for col in range(3):
            counts_frame.columnconfigure(col, weight=1)

        self._make_count_ctrl(counts_frame, 0, "Trading Posts:", self.tp_count_var, 0, 4)
        self._make_count_ctrl(counts_frame, 1, "Gold Factories:", self.gold_count_var, 0, 6)
        self._make_count_ctrl(counts_frame, 2, "EXP Factories:", self.exp_count_var, 0, 6)

        self.levels_frame = ttk.Frame(outer, style="Card.TFrame", padding=(14, 10))
        self.levels_frame.pack(fill="x", pady=(0, 10))

        ttk.Label(outer, textvariable=self.summary_var, style="Banner.TLabel").pack(anchor="w", pady=(0, 10))

        btn_row = ttk.Frame(outer, style="Panel.TFrame")
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="Cancel", style="Secondary.TButton", command=self.destroy).pack(side="right")
        ttk.Button(btn_row, text="Apply Layout", style="Accent.TButton", command=self._apply).pack(
            side="right", padx=(0, 8)
        )

        self._rebuild_level_rows()

    def _make_count_ctrl(
        self,
        parent: ttk.Frame,
        col: int,
        label: str,
        var: tk.IntVar,
        min_v: int,
        max_v: int,
    ) -> None:
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.grid(row=0, column=col, sticky="w", padx=(0 if col == 0 else 14, 0))
        ttk.Label(box, text=label, style="Panel.TLabel").pack(side="left", padx=(0, 6))
        sb = ttk.Spinbox(
            box,
            from_=min_v,
            to=max_v,
            textvariable=var,
            width=4,
            state="readonly",
            command=self._rebuild_level_rows,
        )
        sb.pack(side="left")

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
        for row_idx, (title, vars_list) in enumerate(sections):
            row = ttk.Frame(self.levels_frame, style="Card.TFrame")
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=f"{title}:", style="CardTitle.TLabel", width=20).pack(side="left")
            if not vars_list:
                ttk.Label(row, text="(None)", style="CardSub.TLabel").pack(side="left")
                continue
            for idx, lvar in enumerate(vars_list, start=1):
                ttk.Label(row, text=f"#{idx} Lv.", style="CardSub.TLabel").pack(side="left", padx=(6, 2))
                cb = ttk.Combobox(
                    row,
                    values=(1, 2, 3),
                    width=3,
                    state="readonly",
                    textvariable=lvar,
                )
                cb.pack(side="left", padx=(0, 8))
                cb.bind("<<ComboboxSelected>>", lambda _e: self._update_summary())

        self._update_summary()

    def _update_summary(self) -> None:
        tp = [int(v.get()) for v in self._tp_level_vars]
        gold = [int(v.get()) for v in self._gold_level_vars]
        exp = [int(v.get()) for v in self._exp_level_vars]
        total_rooms = len(tp) + len(gold) + len(exp)
        total_slots = sum(tp) + sum(gold) + sum(exp)
        power_est = max(0, 9 - total_rooms)
        warn = "  [Note: >9 total rooms exceeds standard 9-slot left-side grid]" if total_rooms > 9 else ""
        self.summary_var.set(
            f"Summary: {len(tp)}-{len(gold) + len(exp)}-{power_est}  |  "
            f"{total_rooms} stations, {total_slots} operator slots/shift{warn}"
        )

    def _apply(self) -> None:
        tp = [int(v.get()) for v in self._tp_level_vars]
        gold = [int(v.get()) for v in self._gold_level_vars]
        exp = [int(v.get()) for v in self._exp_level_vars]
        if not (tp or gold or exp):
            messagebox.showerror("Invalid Layout", "Configure at least one Trading Post or Factory.", parent=self)
            return
        self.result = (tp, gold, exp)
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
    CYAN = "#38bdf8"
    GREEN = "#22c55e"
    RED = "#ef4444"

    def __init__(self) -> None:
        super().__init__()
        self.title("Simplex Island")
        self._apply_window_icon()
        self.geometry("1260x850")
        self.minsize(1040, 720)
        self.configure(bg=self.BG_DARK)

        self._result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._last_eval: TwoShiftEvaluation | None = None
        self._last_config: dict[str, Any] | None = None
        self._last_focus: str = "parity"
        self._running = False

        # Active layout configuration (defaults to consensus 2-5-2 Max Right)
        _lbl, def_tp, def_gold, def_exp = LAYOUT_PRESETS[DEFAULT_LAYOUT_KEY]
        self._tp_levels: list[int] = list(def_tp)
        self._gold_levels: list[int] = list(def_gold)
        self._exp_levels: list[int] = list(def_exp)
        self._layout_key: str = DEFAULT_LAYOUT_KEY

        self._configure_styles()
        self._build_layout()
        self._refresh_layout_subtitle()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_window_icon(self) -> None:
        """Set the Closure icon on title bar, taskbar, Alt-Tab, and child dialogs."""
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
        style.configure("Section.TLabel", background=self.BG_DARK, foreground=self.FG_PRIMARY, font=("Segoe UI Semibold", 11))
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
            fieldbackground=[("readonly", self.BG_CARD)],
            foreground=[("readonly", self.FG_PRIMARY)],
            selectbackground=[("readonly", self.BG_CARD)],
            selectforeground=[("readonly", self.FG_PRIMARY)],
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
            rowheight=29,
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
        # Top Header & Controls Panel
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

        # Input Row
        input_row = ttk.Frame(top, style="Panel.TFrame")
        input_row.pack(fill="x", pady=(12, 6))

        ttk.Label(input_row, text="Krooster Link / Roster:", style="Panel.TLabel").pack(side="left", padx=(0, 8))
        self.url_var = tk.StringVar(value="")
        url_entry = ttk.Entry(input_row, textvariable=self.url_var, font=("Segoe UI", 10))
        url_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        url_entry.bind("<Return>", lambda _e: self.start_optimization())

        ttk.Button(
            input_row,
            text="Browse File...",
            style="Secondary.TButton",
            command=self._browse_file,
        ).pack(side="left", padx=(0, 8))

        self.run_btn = ttk.Button(
            input_row,
            text="Fetch & Optimize",
            style="Accent.TButton",
            command=self.start_optimization,
        )
        self.run_btn.pack(side="left", padx=(0, 6))

        self.export_btn = ttk.Button(
            input_row,
            text="Export JSON...",
            style="Secondary.TButton",
            command=self._export_json,
            state="disabled",
        )
        self.export_btn.pack(side="left")

        # Options Row
        opt_row = ttk.Frame(top, style="Panel.TFrame")
        opt_row.pack(fill="x", pady=(4, 0))

        ttk.Label(opt_row, text="Mode:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.mode_var = tk.StringVar(value="cycle_avg")
        mode_cb = ttk.Combobox(
            opt_row,
            textvariable=self.mode_var,
            values=("cycle_avg", "greedy_shift_a"),
            state="readonly",
            width=16,
        )
        mode_cb.pack(side="left", padx=(0, 18))

        ttk.Label(opt_row, text="Gold Balance:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.gold_mode_var = tk.StringVar(value="uncapped")
        gold_cb = ttk.Combobox(
            opt_row,
            textvariable=self.gold_mode_var,
            values=("uncapped", "balanced"),
            state="readonly",
            width=14,
        )
        gold_cb.pack(side="left", padx=(0, 18))

        ttk.Label(opt_row, text="Focus:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.focus_var = tk.StringVar(value=FOCUS_OPTIONS[0][0])
        focus_cb = ttk.Combobox(
            opt_row,
            textvariable=self.focus_var,
            values=tuple(label for label, _ in FOCUS_OPTIONS),
            state="readonly",
            width=16,
        )
        focus_cb.pack(side="left", padx=(0, 18))

        ttk.Label(opt_row, text="Dorm Recovery (morale/hr):", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.dorm_var = tk.StringVar(value="2.0")
        ttk.Entry(opt_row, textvariable=self.dorm_var, width=7).pack(side="left", padx=(0, 18))

        self.progress = ttk.Progressbar(opt_row, mode="indeterminate", length=180)
        self.progress.pack(side="right")

        # Base Layout Row
        layout_row = ttk.Frame(top, style="Panel.TFrame")
        layout_row.pack(fill="x", pady=(8, 0))

        ttk.Label(layout_row, text="Base Layout:", style="Panel.TLabel").pack(side="left", padx=(0, 6))
        self.layout_var = tk.StringVar(value=LAYOUT_OPTIONS[0][0])
        layout_cb = ttk.Combobox(
            layout_row,
            textvariable=self.layout_var,
            values=tuple(label for label, _ in LAYOUT_OPTIONS),
            state="readonly",
            width=30,
        )
        layout_cb.pack(side="left", padx=(0, 8))
        layout_cb.bind("<<ComboboxSelected>>", self._on_layout_selected)

        ttk.Button(
            layout_row,
            text="Configure Base...",
            style="Secondary.TButton",
            command=self._open_custom_layout_dialog,
        ).pack(side="left")

        # KPI Cards Row
        cards_frame = ttk.Frame(self, style="Dark.TFrame")
        cards_frame.pack(fill="x", padx=14, pady=(0, 8))
        for col in range(5):
            cards_frame.columnconfigure(col, weight=1, uniform="kpi")

        self.kpi_lmd = self._make_kpi_card(cards_frame, 0, "TRADING POST LMD", "—", "— / hr", self.GOLD)
        self.kpi_exp = self._make_kpi_card(cards_frame, 1, "BATTLE RECORDS (EXP)", "—", "— / hr", self.CYAN)
        self.kpi_gold = self._make_kpi_card(cards_frame, 2, "PURE GOLD BALANCE", "—", "Made vs Used", self.GREEN)
        self.kpi_shift_a = self._make_kpi_card(cards_frame, 3, "SHIFT A UPTIME", "—", "Run until first fatigue", self.FG_PRIMARY)
        self.kpi_shift_b = self._make_kpi_card(cards_frame, 4, "SHIFT B RECOVERY", "—", "Dorm recovery window", self.FG_PRIMARY)

        # Bottleneck Banner
        banner_frame = ttk.Frame(self, style="Panel.TFrame", padding=(14, 7))
        banner_frame.pack(fill="x", padx=14, pady=(0, 8))
        self.bottleneck_var = tk.StringVar(value="Shift A Fatigue Bottleneck: —")
        ttk.Label(banner_frame, textvariable=self.bottleneck_var, style="Banner.TLabel").pack(side="left")

        # Notebook Tabs: Visual Shift Tables vs Full Text Report
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        tables_tab = ttk.Frame(self.notebook, style="Dark.TFrame", padding=(4, 8))
        report_tab = ttk.Frame(self.notebook, style="Dark.TFrame", padding=(4, 8))
        self.notebook.add(tables_tab, text="  Shift A & Shift B Assignments  ")
        self.notebook.add(report_tab, text="  Full Text Report  ")

        # Shift A Table
        self.shift_a_label_var = tk.StringVar(value="Shift A — Best Teams (Run Until First Operator Fatigues)")
        ttk.Label(tables_tab, textvariable=self.shift_a_label_var, style="Section.TLabel").pack(anchor="w", pady=(2, 4))
        self.tree_a, frame_a = self._create_shift_tree(tables_tab)
        frame_a.pack(fill="both", expand=True, pady=(0, 10))

        # Shift B Table
        self.shift_b_label_var = tk.StringVar(value="Shift B — Rotation Teams (Run Until Shift A Recovers in Dorms)")
        ttk.Label(tables_tab, textvariable=self.shift_b_label_var, style="Section.TLabel").pack(anchor="w", pady=(2, 4))
        self.tree_b, frame_b = self._create_shift_tree(tables_tab)
        frame_b.pack(fill="both", expand=True)

        # Text Report Tab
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
        tree = ttk.Treeview(container, columns=cols, show="headings", height=7)
        tree.heading("facility", text="Station", anchor="w")
        tree.heading("level_slots", text="Level (Slots)", anchor="center")
        tree.heading("efficiency", text="Efficiency", anchor="e")
        tree.heading("output", text="Hourly Production", anchor="w")
        tree.heading("operators", text="Assigned Operators [Elite] (Morale Drain/hr)", anchor="w")

        tree.column("facility", width=210, minwidth=170, stretch=False, anchor="w")
        tree.column("level_slots", width=95, minwidth=85, stretch=False, anchor="center")
        tree.column("efficiency", width=95, minwidth=85, stretch=False, anchor="e")
        tree.column("output", width=250, minwidth=210, stretch=False, anchor="w")
        tree.column("operators", width=520, minwidth=340, stretch=True, anchor="w")

        vsb = ttk.Scrollbar(container, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        return tree, container

    def _refresh_layout_subtitle(self) -> None:
        tp_s = ",".join(str(x) for x in self._tp_levels) if self._tp_levels else "none"
        g_s = ",".join(str(x) for x in self._gold_levels) if self._gold_levels else "none"
        e_s = ",".join(str(x) for x in self._exp_levels) if self._exp_levels else "none"
        num_tp = len(self._tp_levels)
        num_fac = len(self._gold_levels) + len(self._exp_levels)
        num_pow = max(0, 9 - num_tp - num_fac)
        self.layout_summary_var.set(
            f"  |  {num_tp}-{num_fac}-{num_pow}  (TP [{tp_s}], Gold [{g_s}], EXP [{e_s}])"
        )

    def _on_layout_selected(self, _event: Any = None) -> None:
        key = LABEL_TO_LAYOUT.get(self.layout_var.get(), "custom")
        if key == "custom":
            self._open_custom_layout_dialog()
            return
        _lbl, tp_lvs, gold_lvs, exp_lvs = LAYOUT_PRESETS[key]
        self._layout_key = key
        self._tp_levels = list(tp_lvs)
        self._gold_levels = list(gold_lvs)
        self._exp_levels = list(exp_lvs)
        self._refresh_layout_subtitle()

    def _open_custom_layout_dialog(self) -> None:
        dlg = BaseConfigDialog(self, self._tp_levels, self._gold_levels, self._exp_levels)
        self.wait_window(dlg)
        if dlg.result is not None:
            self._tp_levels, self._gold_levels, self._exp_levels = dlg.result
            self._layout_key = "custom"
            self.layout_var.set("Configure...")
            self._refresh_layout_subtitle()
        elif self._layout_key != "custom":
            for label, k in LAYOUT_OPTIONS:
                if k == self._layout_key:
                    self.layout_var.set(label)
                    break

    def _browse_file(self) -> None:
        _, runtime_dir = get_app_paths()
        path = filedialog.askopenfilename(
            initialdir=str(runtime_dir),
            title="Select Krooster JSON or Roster CSV/JSON",
            filetypes=[("Roster / Krooster files", "*.csv *.json"), ("All files", "*.*")],
        )
        if path:
            self.url_var.set(path)

    def start_optimization(self) -> None:
        if self._running:
            return

        raw_source = self.url_var.get()
        try:
            dorm_rate = float(self.dorm_var.get().strip())
            if dorm_rate <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Dorm Recovery", "Dorm recovery rate must be a positive number (e.g. 2.0 or 3.5).")
            return

        mode = self.mode_var.get()
        gold_mode = self.gold_mode_var.get()
        focus = LABEL_TO_FOCUS.get(self.focus_var.get(), "parity")
        tp_levels = list(self._tp_levels)
        gold_levels = list(self._gold_levels)
        exp_levels = list(self._exp_levels)

        self._running = True
        self.run_btn.configure(state="disabled")
        self.progress.start(12)
        self.status_var.set("Fetching roster and running two-shift optimizer...")

        worker = threading.Thread(
            target=self._worker_run,
            args=(raw_source, mode, gold_mode, dorm_rate, focus, tp_levels, gold_levels, exp_levels),
            daemon=True,
        )
        worker.start()
        self.after(80, self._poll_worker)

    def _worker_run(
        self,
        raw_source: str,
        mode: str,
        gold_mode: str,
        dorm_rate: float,
        focus: str,
        tp_levels: list[int],
        gold_levels: list[int],
        exp_levels: list[int],
    ) -> None:
        try:
            config_path = resolve_resource("config/base_config.json")
            db_path = resolve_resource("data/operators_base_skills.json")
            _, runtime_dir = get_app_paths()

            with config_path.open("r", encoding="utf-8") as f:
                base_config = json.load(f)
            config = build_layout_config(base_config, tp_levels, gold_levels, exp_levels)
            config["morale"]["dorm_recovery_per_hour"] = dorm_rate

            source, needs_convert = normalize_krooster_input(raw_source)
            if needs_convert:
                out_csv = runtime_dir / "config" / "my_roster.csv"
                convert_krooster_to_csv(source, out_csv, db_path)
                roster_path = out_csv
            else:
                roster_path = Path(source)

            owned_ops = load_roster(roster_path, db_path)
            if not owned_ops:
                raise ValueError("No owned operators were found in the provided profile/file.")

            ev = optimize_two_shifts(owned_ops, config, mode=mode, gold_mode=gold_mode, focus=focus)
            report = build_text_report(source, len(owned_ops), ev, config, mode, gold_mode, focus=focus)
            self._result_queue.put(("ok", (source, len(owned_ops), ev, config, report, focus)))
        except Exception as exc:  # noqa: BLE001
            self._result_queue.put(("err", str(exc)))

    def _poll_worker(self) -> None:
        try:
            status, payload = self._result_queue.get_nowait()
        except queue.Empty:
            if self._running:
                self.after(80, self._poll_worker)
            return

        self._running = False
        self.progress.stop()
        self.run_btn.configure(state="normal")

        if status == "err":
            self.status_var.set("Error during optimization.")
            messagebox.showerror("Optimization Failed", payload)
            return

        source, owned_count, ev, config, report, focus = payload
        self._last_eval = ev
        self._last_config = config
        self._last_focus = focus
        self.export_btn.configure(state="normal")
        self._populate_results(source, owned_count, ev, config, report)

    def _populate_results(
        self,
        source: str,
        owned_count: int,
        ev: TwoShiftEvaluation,
        config: dict[str, Any],
        report: str,
    ) -> None:
        self.status_var.set(f"Optimized {owned_count} owned operators from {source}")

        # KPI cards
        self.kpi_lmd[0].set(f"{ev.avg_trading_lmd_per_hour * 24.0:,.0f} LMD/day")
        self.kpi_lmd[1].set(f"{ev.avg_trading_lmd_per_hour:,.1f} LMD/hr")

        self.kpi_exp[0].set(f"{ev.avg_exp_per_hour * 24.0:,.0f} EXP/day")
        self.kpi_exp[1].set(f"{ev.avg_exp_per_hour:,.1f} EXP/hr")

        net_gold_day = ev.avg_net_gold_per_hour * 24.0
        self.kpi_gold[0].set(f"{net_gold_day:+.1f} bars/day")
        self.kpi_gold[1].set(
            f"Made {ev.avg_gold_produced_per_hour * 24.0:.1f} vs Used {ev.avg_gold_consumed_per_hour * 24.0:.1f}/day"
        )
        self.kpi_gold[2].configure(foreground=self.GREEN if net_gold_day >= -0.05 else self.GOLD)

        uptime_pct = 100.0 * ev.shift_a_hours / ev.cycle_hours
        self.kpi_shift_a[0].set(f"{ev.shift_a_hours:.2f} hr ({uptime_pct:.1f}%)")
        self.kpi_shift_a[1].set(f"Full cycle: {ev.cycle_hours:.2f} hr")

        feas_txt = "Sustainable" if ev.steady_state_feasible else "Fatigue Warning!"
        self.kpi_shift_b[0].set(f"{ev.shift_b_hours:.2f} hr ({feas_txt})")
        self.kpi_shift_b[1].set(f"Max B drain: {ev.max_shift_b_morale_used:.1f} / 24.0 morale")
        self.kpi_shift_b[2].configure(foreground=self.GREEN if ev.steady_state_feasible else self.RED)

        b_str = ", ".join(ev.bottleneck_operators_a) or "None"
        self.bottleneck_var.set(f"Shift A Fatigue Bottleneck(s):  {b_str}")

        self.shift_a_label_var.set(
            f"Shift A — Best Teams (Run for {ev.shift_a_hours:.2f} hr | {uptime_pct:.1f}% of cycle)"
        )
        self.shift_b_label_var.set(
            f"Shift B — Rotation Teams (Run for {ev.shift_b_hours:.2f} hr while Shift A recovers in Dorms)"
        )

        self._fill_tree(self.tree_a, ev.shift_a, config)
        self._fill_tree(self.tree_b, ev.shift_b, config)

        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", report)

    def _fill_tree(self, tree: ttk.Treeview, shift: ShiftEvaluation, config: dict[str, Any]) -> None:
        for item in tree.get_children():
            tree.delete(item)

        all_facs = list(config["facilities"]["trading_posts"]) + list(config["facilities"]["factories"])
        for fac in all_facs:
            r = shift.rooms[fac["id"]]
            if r.room_type == "TRADING":
                out_str = f"{r.lmd_per_hour:,.1f} LMD/hr  ({r.gold_consumed_per_hour:.2f} Gold/hr)"
            elif r.product == "F_GOLD":
                out_str = f"{r.gold_produced_per_hour:.2f} Gold/hr  ({r.gold_lmd_equiv_per_hour:,.0f} LMD-eq/hr)"
            else:
                out_str = f"{r.exp_per_hour:,.1f} EXP/hr"

            tree.insert(
                "",
                "end",
                values=(
                    fac["name"],
                    f"Lv.{r.level} ({len(r.operators)}/{fac['max_operators']})",
                    f"{r.efficiency_pct:+.1f}%",
                    out_str,
                    format_ops_cell(r.operators, r.drains_per_hour),
                ),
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
        path = filedialog.asksaveasfilename(
            initialdir=str(runtime_dir),
            defaultextension=".json",
            initialfile="schedule_252.json",
            title="Export Two-Shift Schedule JSON",
            filetypes=[("JSON files", "*.json")],
        )
        if path:
            with Path(path).open("w", encoding="utf-8") as f:
                json.dump(_eval_to_dict(self._last_eval, self._last_config, focus=self._last_focus), f, indent=2)
            self.status_var.set(f"Saved JSON schedule to {path}")


def main() -> None:
    # Enable crisp High-DPI rendering on Windows
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass

    # Ensure Windows taskbar groups and renders the app's Closure icon rather than Tk's default feather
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
