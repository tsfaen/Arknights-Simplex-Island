"""Opt-in 421-op all-E2 full-roster benchmark and integration suite.

Skipped during default `python -m unittest discover -s tests` so everyday tests stay fast.
Run explicitly with either:
  - `python tests/test_full_roster_benchmarks.py`
  - `RUN_FULL_BENCHMARKS=1 python -m unittest -v tests.test_full_roster_benchmarks`
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.evaluator import evaluate_full_cyclic_schedule
from src.full_base_optimizer import optimize_two_shifts_stage2
from src.layout import build_full_base_config
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills
from src.skills import parse_office_skill

CONFIG_PATH = PROJECT_ROOT / "config" / "base_config.json"
DB_PATH = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _all_e2_roster(db: dict[str, dict[str, Any]]) -> list[OwnedOperator]:
    ops: list[OwnedOperator] = []
    for cid, o in db.items():
        rarity = int(o["rarity"])
        max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
        skills = resolve_active_skills(o["base_skills"], elite=max_elite, level=30)
        ops.append(
            OwnedOperator(
                char_id=cid,
                name=o["name"],
                rarity=rarity,
                profession=o["profession"],
                nation_id=o.get("nation_id", ""),
                group_id=o.get("group_id", ""),
                team_id=o.get("team_id", ""),
                elite=max_elite,
                level=30,
                max_morale=float(o.get("max_morale", 24.0)),
                active_skills=skills,
                sub_profession=o.get("sub_profession", ""),
            )
        )
    return ops


@unittest.skipUnless(
    os.environ.get("RUN_FULL_BENCHMARKS") == "1" or __name__ == "__main__",
    "Slow 421-op full-roster benchmarks skipped by default. Run with RUN_FULL_BENCHMARKS=1 or `python tests/test_full_roster_benchmarks.py`.",
)
class FullRosterBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cls.base_config = json.load(f)
        cls.db = load_operator_db(DB_PATH)
        cls.all_ops = _all_e2_roster(cls.db)
        cls.cfg_252 = build_full_base_config(
            cls.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2, 1],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        cls.cfg_243 = build_full_base_config(
            cls.base_config,
            tp_levels=[3, 3],
            gold_levels=[3, 3],
            exp_levels=[3, 3],
            power_levels=[3, 3, 3],
            dorm_levels=[5, 5, 5, 5],
        )
        cls.cfg_243["morale"] = dict(cls.base_config["morale"], dorm_recovery_per_hour=3.5)
        cls._stage2_2shift_cache: dict[tuple[str, str, str, str], Any] = {}
        cls._cyclic_cache: dict[tuple[str, float, str, str], Any] = {}

    @classmethod
    def _cfg(cls, label: str) -> dict[str, Any]:
        return cls.cfg_252 if label == "2-5-2" else cls.cfg_243

    @classmethod
    def _get_stage2_2shift(
        cls,
        label: str,
        mode: str = "cycle_avg",
        gold_mode: str = "uncapped",
        focus: str = "parity",
    ) -> Any:
        key = (label, mode, gold_mode, focus)
        if key not in cls._stage2_2shift_cache:
            cls._stage2_2shift_cache[key] = optimize_two_shifts_stage2(
                cls.all_ops, cls._cfg(label), mode=mode, gold_mode=gold_mode, focus=focus
            )
        return cls._stage2_2shift_cache[key]

    @classmethod
    def _get_cyclic(
        cls,
        label: str,
        shift_hours: float,
        gold_mode: str = "uncapped",
        focus: str = "parity",
    ) -> Any:
        key = (label, shift_hours, gold_mode, focus)
        if key not in cls._cyclic_cache:
            cls._cyclic_cache[key] = optimize_cyclic_three_shifts(
                cls.all_ops, cls._cfg(label), shift_hours=shift_hours, gold_mode=gold_mode, focus=focus
            )
        return cls._cyclic_cache[key]

    def test_stage2_dorm_disjointness_on_full_243(self) -> None:
        dorm_defs = self.cfg_243["facilities"]["dormitories"]
        power_ids = [p["id"] for p in self.cfg_243["facilities"]["power_plants"]]
        res = self._get_stage2_2shift("2-4-3", mode="cycle_avg", gold_mode="uncapped")
        self.assertTrue(res.steady_state_feasible)
        active_ids = (
            {f["id"] for f in self.cfg_243["facilities"]["trading_posts"]}
            | {f["id"] for f in self.cfg_243["facilities"]["factories"]}
            | set(power_ids)
            | {"control", "office", "reception"}
        )
        for sh_label, sh in (("A", res.shift_a), ("B", res.shift_b)):
            work_ids = {op.char_id for fid in active_ids for op in sh.rooms[fid].operators}
            dorm_ids: set[str] = set()
            for d_def in dorm_defs:
                d_ops = sh.rooms[d_def["id"]].operators
                self.assertLessEqual(len(d_ops), int(d_def["max_operators"]), msg=f"Shift {sh_label} {d_def['id']} over cap")
                for op in d_ops:
                    self.assertNotIn(op.char_id, work_ids, msg=f"Shift {sh_label}: {op.name} in both work and dorm")
                    self.assertNotIn(op.char_id, dorm_ids, msg=f"Shift {sh_label}: {op.name} duplicated in dorms")
                    dorm_ids.add(op.char_id)

    def test_stage2_greedy_shift_a_and_low_drain_office(self) -> None:
        ev_cycle = self._get_stage2_2shift("2-4-3", mode="cycle_avg", gold_mode="uncapped")
        ev_greedy = self._get_stage2_2shift("2-4-3", mode="greedy_shift_a", gold_mode="uncapped")

        self.assertTrue(ev_cycle.steady_state_feasible)
        self.assertTrue(ev_greedy.steady_state_feasible)
        self.assertGreaterEqual(
            ev_greedy.shift_a.instant_value_per_hour + 1e-6,
            ev_cycle.shift_a.instant_value_per_hour,
        )
        # Shift B (6.86h on 2-4-3 Lv.5 Dorms) has ample morale headroom: if HR Office holds a
        # production-token generator (PI/WP/SR), accept >= +20%; otherwise expect >= +45% speed.
        off_b = ev_cycle.shift_b.rooms["office"]
        has_token_office = any(
            parse_office_skill(sk).special_tag in ("whisperain_pi", "mulberry_wp", "bassline_sr")
            for op in off_b.operators
            for sk in op.skills_for_room("HIRE")
        )
        min_eff = 20.0 if has_token_office else 45.0
        self.assertGreaterEqual(off_b.efficiency_pct, min_eff)
        self.assertLessEqual(off_b.max_drain_per_hour * ev_cycle.shift_b_hours, 24.0 + 1e-6)

    def test_cyclic_3x12h_and_3x8h_performance_and_honest_20_dorm_cap(self) -> None:
        for label, min_obj in (
            ("2-5-2", 5680.0),
            ("2-4-3", 5450.0),
        ):
            for sh in (12.0, 8.0):
                c3 = self._get_cyclic(label, sh, gold_mode="uncapped")
                self.assertTrue(c3.steady_state_feasible, f"{label} 3x{sh:.0f}h must be steady-state feasible: {c3.morale_violations}")
                self.assertLessEqual(c3.max_dorm_used, 20)
                self.assertGreaterEqual(c3.min_morale_seen, -1e-6)
                self.assertGreater(
                    c3.objective_per_hour,
                    min_obj,
                    f"{label} 3x{sh:.0f}h ({c3.objective_per_hour:.1f}) must beat floor ({min_obj:.1f})",
                )
                peak = max(se.instant_value_per_hour for se in c3.shifts)
                if label == "2-5-2" and sh == 12.0:
                    self.assertGreaterEqual(c3.objective_per_hour, 5730.0)
                    self.assertGreaterEqual(peak, 5880.0)
                elif label == "2-4-3":
                    self.assertGreaterEqual(peak, 5650.0)
                    if sh == 12.0:
                        self.assertGreaterEqual(c3.objective_per_hour, 5530.0)
                    else:
                        self.assertGreaterEqual(c3.objective_per_hour, 5490.0)

    def test_cyclic_3shift_20_cycle_morale_and_dorm_cap_invariants(self) -> None:
        dorm_defs = self.cfg_243["facilities"]["dormitories"]
        dorm_cap = sum(int(d["max_operators"]) for d in dorm_defs)
        for sh in (12.0, 8.0):
            ev = self._get_cyclic("2-4-3", sh, gold_mode="uncapped")
            self.assertTrue(ev.steady_state_feasible, f"3x{sh:.0f}h infeasible: {ev.morale_violations}")
            self.assertGreaterEqual(ev.min_morale_seen, -1e-6)
            self.assertLessEqual(ev.max_dorm_used, dorm_cap)

            raw_shifts = [
                {fid: room.operators for fid, room in s_ev.rooms.items()}
                for s_ev in ev.shifts
            ]
            ev20 = evaluate_full_cyclic_schedule(raw_shifts, shift_hours=sh, config=self.cfg_243, sim_cycles=20)
            self.assertTrue(ev20.steady_state_feasible, f"3x{sh:.0f}h failed 20-cycle check: {ev20.morale_violations}")
            self.assertGreaterEqual(ev20.min_morale_seen, -1e-6)

            for t, s_ev in enumerate(ev.shifts):
                seen_t: set[str] = set()
                for fid, room in s_ev.rooms.items():
                    for op in room.operators:
                        self.assertNotIn(op.char_id, seen_t, f"3x{sh:.0f}h shift {t}: duplicate {op.name} in {fid}")
                        seen_t.add(op.char_id)

    def test_cyclic_enables_operator_reuse_across_shifts_and_facilities(self) -> None:
        ev = self._get_cyclic("2-5-2", 12.0, gold_mode="uncapped")
        self.assertTrue(ev.steady_state_feasible)
        prod_ids = {f["id"] for f in self.cfg_252["facilities"]["trading_posts"]} | {
            f["id"] for f in self.cfg_252["facilities"]["factories"]
        }
        periods_by_op: dict[str, set[int]] = {}
        for t, s_ev in enumerate(ev.shifts):
            for fid in prod_ids:
                for op in s_ev.rooms[fid].operators:
                    periods_by_op.setdefault(op.char_id, set()).add(t)
        reused_ops = [cid for cid, ps in periods_by_op.items() if len(ps) >= 2]
        self.assertGreaterEqual(len(reused_ops), 4, "Cyclic 3-shift schedule should reuse top production operators across >=2 periods")

    def test_cyclic_low_recovery_staggered_support_drops_cleanly(self) -> None:
        cfg_15 = dict(self.cfg_252, morale=dict(self.cfg_252["morale"], dorm_recovery_per_hour=1.5))
        ev = optimize_cyclic_three_shifts(self.all_ops, cfg_15, shift_hours=12.0, gold_mode="uncapped")
        self.assertTrue(ev.steady_state_feasible, f"2-5-2 dorm_rec=1.5/hr failed: {ev.morale_violations}")
        self.assertLessEqual(ev.max_dorm_used, 20)
        self.assertGreaterEqual(ev.min_morale_seen, -1e-6)
        self.assertGreater(ev.objective_per_hour, 4500.0)


if __name__ == "__main__":
    os.environ["RUN_FULL_BENCHMARKS"] = "1"
    unittest.main()
