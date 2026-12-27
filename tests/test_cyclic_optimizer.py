"""Unit and integration tests for cyclic 3-shift full-base optimization and 20-slot Dormitory cap."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.evaluator import evaluate_full_cyclic_schedule
from src.layout import build_full_base_config
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "base_config.json"
DB_PATH = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _make_op(db: dict[str, dict], name: str, elite: int = 2, level: int = 30) -> OwnedOperator:
    for cid, o in db.items():
        if o["name"] == name:
            rarity = int(o["rarity"])
            max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
            eff_elite = min(elite, max_elite)
            skills = resolve_active_skills(o["base_skills"], elite=eff_elite, level=level)
            return OwnedOperator(
                char_id=cid,
                name=o["name"],
                rarity=rarity,
                profession=o["profession"],
                nation_id=o.get("nation_id", ""),
                group_id=o.get("group_id", ""),
                team_id=o.get("team_id", ""),
                elite=eff_elite,
                level=level,
                max_morale=float(o.get("max_morale", 24.0)),
                active_skills=skills,
                sub_profession=o.get("sub_profession", ""),
            )
    raise KeyError(name)


def _all_e2_roster(db: dict[str, dict]) -> list[OwnedOperator]:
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


class CyclicOptimizerTests(unittest.TestCase):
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

    def test_cyclic_10_cycle_simulator_catches_secular_drift_and_intra_cycle_depletion(self) -> None:
        op = _make_op(self.db, "Proviso")
        cfg_low = dict(self.cfg_252, morale=dict(self.cfg_252["morale"], dorm_recovery_per_hour=1.0))

        # 1. Works 2x12h (24h drain = 24.0), rests 1x12h (recovers 12.0 < 24.0) -> secular drift + depletion!
        s_work = {"tp_1": (op,)}
        s_rest = {"dorm_1": (op,)}
        ev_drift = evaluate_full_cyclic_schedule([s_work, s_work, s_rest], shift_hours=12.0, config=cfg_low, sim_cycles=10)
        self.assertFalse(ev_drift.steady_state_feasible)
        self.assertTrue(any("morale" in v or "drift" in v for v in ev_drift.morale_violations))

        # 2. Works 1x12h (drain = 12.0), never put in Dorm -> secular drift even without hitting 0 in cycle 0!
        s_idle: dict[str, tuple[OwnedOperator, ...]] = {}
        ev_benched = evaluate_full_cyclic_schedule([s_work, s_idle, s_idle], shift_hours=12.0, config=self.cfg_252, sim_cycles=10)
        self.assertFalse(ev_benched.steady_state_feasible)
        self.assertGreater(len(ev_benched.morale_violations), 0)

        # 3. Same operator in work AND dorm in same period -> illegal!
        ev_dup = evaluate_full_cyclic_schedule([{"tp_1": (op,), "dorm_1": (op,)}, s_rest, s_rest], shift_hours=8.0, config=self.cfg_252)
        self.assertFalse(ev_dup.steady_state_feasible)

        # 4. Works 2x8h (drain = 16.0), rests 1x8h (recovers 16.0 at 2.0/hr) -> exact steady state!
        ev_ok = evaluate_full_cyclic_schedule([s_work, s_work, s_rest], shift_hours=8.0, config=self.cfg_252, sim_cycles=10)
        self.assertTrue(ev_ok.steady_state_feasible)
        self.assertGreaterEqual(ev_ok.min_morale_seen, -1e-6)

        # 5. sim_cycles < 2 must raise ValueError rather than falsely reporting secular drift
        with self.assertRaises(ValueError):
            evaluate_full_cyclic_schedule([s_work, s_rest, s_work], shift_hours=8.0, config=self.cfg_252, sim_cycles=1)

    def test_cyclic_3x12h_and_3x8h_performance_and_honest_20_dorm_cap(self) -> None:
        # Honest 20-slot Dormitory cap vs TP+Factory-only baseline (2-5-2: 5469.7, 2-4-3: 5283.1)
        for cfg, label, min_obj in (
            (self.cfg_252, "2-5-2", 5680.0),
            (self.cfg_243, "2-4-3", 5450.0),
        ):
            for sh in (12.0, 8.0):
                c3 = optimize_cyclic_three_shifts(self.all_ops, cfg, shift_hours=sh, gold_mode="uncapped")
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
                    self.assertGreaterEqual(c3.objective_per_hour, 5725.0)
                    self.assertGreaterEqual(peak, 5900.0)
                elif label == "2-4-3":
                    self.assertTrue(all(se.tokens.monster_meal == 5 for se in c3.shifts))
                    self.assertGreaterEqual(peak, 5650.0)

    def test_cyclic_enables_operator_reuse_across_shifts_and_facilities(self) -> None:
        ev = optimize_cyclic_three_shifts(self.all_ops, self.cfg_252, shift_hours=12.0, gold_mode="uncapped")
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

    def test_cyclic_balanced_gold_and_focus_modes(self) -> None:
        ev_bal = optimize_cyclic_three_shifts(self.all_ops, self.cfg_252, shift_hours=12.0, gold_mode="balanced", focus="parity")
        ev_gold = optimize_cyclic_three_shifts(self.all_ops, self.cfg_252, shift_hours=12.0, gold_mode="uncapped", focus="gold")
        ev_exp = optimize_cyclic_three_shifts(self.all_ops, self.cfg_252, shift_hours=12.0, gold_mode="uncapped", focus="exp")

        self.assertTrue(ev_bal.steady_state_feasible)
        self.assertTrue(ev_gold.steady_state_feasible)
        self.assertTrue(ev_exp.steady_state_feasible)
        self.assertGreater(ev_gold.avg_gold_produced_per_hour, ev_exp.avg_gold_produced_per_hour)
        self.assertGreater(ev_exp.avg_exp_per_hour, ev_gold.avg_exp_per_hour)

    def test_cyclic_small_roster_and_low_dorm_recovery_fallback(self) -> None:
        # Small 45-op roster with low dorm recovery (1.2/hr)
        small_ops = self.all_ops[:45]
        cfg_low = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[2],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg_low["morale"] = dict(self.base_config["morale"], dorm_recovery_per_hour=1.2)
        ev = optimize_cyclic_three_shifts(small_ops, cfg_low, shift_hours=8.0, gold_mode="uncapped")
        self.assertTrue(ev.steady_state_feasible, f"Small low-rec roster failed: {ev.morale_violations}")
        self.assertLessEqual(ev.max_dorm_used, ev.dorm_capacity)
        self.assertGreaterEqual(ev.min_morale_seen, -1e-6)

    def test_cyclic_low_recovery_staggered_support_drops_cleanly(self) -> None:
        cfg_15 = dict(self.cfg_252, morale=dict(self.cfg_252["morale"], dorm_recovery_per_hour=1.5))
        ev = optimize_cyclic_three_shifts(self.all_ops, cfg_15, shift_hours=12.0, gold_mode="uncapped")
        self.assertTrue(ev.steady_state_feasible, f"2-5-2 dorm_rec=1.5/hr failed: {ev.morale_violations}")
        self.assertLessEqual(ev.max_dorm_used, 20)
        self.assertGreaterEqual(ev.min_morale_seen, -1e-6)
        self.assertGreater(ev.objective_per_hour, 4500.0)


if __name__ == "__main__":
    unittest.main()
