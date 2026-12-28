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
        cls._cached_252_12h = None

    @classmethod
    def _get_252_12h(cls):
        if cls._cached_252_12h is None:
            cls._cached_252_12h = optimize_cyclic_three_shifts(
                cls.all_ops, cls.cfg_252, shift_hours=12.0, gold_mode="uncapped"
            )
        return cls._cached_252_12h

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
                if label == "2-5-2" and sh == 12.0:
                    c3 = self._get_252_12h()
                else:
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
                    self.assertGreaterEqual(c3.objective_per_hour, 5730.0)
                    self.assertGreaterEqual(peak, 5880.0)
                elif label == "2-4-3":
                    self.assertTrue(all(se.tokens.monster_meal == 5 for se in c3.shifts))
                    self.assertGreaterEqual(peak, 5650.0)
                    if sh == 12.0:
                        self.assertGreaterEqual(c3.objective_per_hour, 5530.0)
                    else:
                        self.assertGreaterEqual(c3.objective_per_hour, 5490.0)

    def test_cyclic_enables_operator_reuse_across_shifts_and_facilities(self) -> None:
        ev = self._get_252_12h()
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

    def test_cyclic_office_prefers_speed_over_drain_when_no_sr_demand(self) -> None:
        from src.full_base_optimizer import _owned_token_demand

        # Build a clean small roster with Bassline (+30%, -0.25/hr), Orchid (+40%), Eyjafjalla (+45%),
        # Provence (+45% pure Office), and zero SR/PI/MM/WP token consumers.
        named = [
            _make_op(self.db, "Bassline", elite=2),
            _make_op(self.db, "Orchid", elite=1),
            _make_op(self.db, "Eyjafjalla", elite=2),
            _make_op(self.db, "Provence", elite=2),
        ]
        used = {o.char_id for o in named}
        fillers: list[OwnedOperator] = []
        for op in self.all_ops:
            if op.char_id in used:
                continue
            if op.active_skills and any(
                s.buff_id
                in (
                    "manu_prod_spd_bd[000]",
                    "manu_prod_spd_bd[010]",
                    "trade_ord_spd_bd[000]",
                    "trade_ord_spd_bd[010]",
                    "trade_ord_spd_bd[100]",
                    "manu_prod_spd_bd[400]",
                    "trade_ord_spd_bd_n2[000]",
                    "manu_prod_spd_bd[300]",
                    "manu_prod_spd_bd[200]",
                    "manu_prod_spd_bd[201]",
                )
                for s in op.active_skills
            ):
                continue
            if op.skills_for_room("HIRE"):
                continue
            fillers.append(op)
            if len(fillers) >= 35:
                break
        roster = named + fillers
        self.assertEqual(_owned_token_demand(roster), set())

        cfg_small = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[1, 1, 1, 1]
        )
        ev = optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0)
        self.assertTrue(ev.steady_state_feasible, f"Violations: {ev.morale_violations}")
        office_effs = [sh.rooms["office"].efficiency_pct for sh in ev.shifts]
        office_names = [op.name for sh in ev.shifts for op in sh.rooms["office"].operators]
        self.assertTrue(
            all(eff >= 40.0 for eff in office_effs),
            f"Expected >= +40% HR Office speed in all shifts, got {office_effs} ({office_names})",
        )
        self.assertNotIn("Bassline", office_names)

    def test_cyclic_reception_does_not_hardcode_iana(self) -> None:
        named = [
            _make_op(self.db, "Iana", elite=2),
            _make_op(self.db, "Vulpisfoglia", elite=2),
            _make_op(self.db, "Suzuran", elite=2),
            _make_op(self.db, "Astesia", elite=2),
            _make_op(self.db, "Gitano", elite=1),
        ]
        used = {o.char_id for o in named}
        fillers = [op for op in self.all_ops if op.char_id not in used and not op.skills_for_room("MEETING")][:35]
        # Exclude R6 CC operators so Intelligence Reserve == 0
        fillers = [op for op in fillers if op.name not in ("Ash", "Blitz", "Frost", "Tachanka", "Ela", "Doc", "Fuze")]
        roster = named + fillers
        cfg_small = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[1, 1, 1, 1]
        )
        ev = optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0)
        self.assertTrue(ev.steady_state_feasible, f"Violations: {ev.morale_violations}")
        rec_names = [op.name for sh in ev.shifts for op in sh.rooms["reception"].operators]
        self.assertNotIn("Iana", rec_names, f"Iana (+5% w/o R6) must not be picked over stronger ops: {rec_names}")

    def test_power_eval_ranks_scaling_philae_and_spuria_above_static_15(self) -> None:
        from src.full_base_optimizer import _clean_full_base_context, _eval_power_op_score
        from src.skills import BaseTokens

        ctx_243 = _clean_full_base_context(
            self.cfg_243,
            BaseTokens(full_base_active=True, num_power_plants=3, total_dorm_levels=20),
        )
        p_def = self.cfg_243["facilities"]["power_plants"][0]
        philae = _make_op(self.db, "Philae", elite=2)
        spuria = _make_op(self.db, "Spuria", elite=2)
        pudding = _make_op(self.db, "Pudding", elite=2)

        ph_eff, _ = _eval_power_op_score(philae, p_def, ctx_243, self.cfg_243, duration_hours=12.0)
        sp_eff, sp_d = _eval_power_op_score(spuria, p_def, ctx_243, self.cfg_243, duration_hours=12.0)
        pu_eff, _ = _eval_power_op_score(pudding, p_def, ctx_243, self.cfg_243, duration_hours=12.0)
        self.assertAlmostEqual(ph_eff, 20.0, places=2)
        self.assertGreater(sp_eff, pu_eff)
        self.assertLess(sp_d, 1.0)

    def test_no_unneeded_dorm_token_pinning_when_demand_empty(self) -> None:
        from src.full_base_optimizer import _discover_dorm_token_ops, _owned_token_demand

        named = [
            _make_op(self.db, "Senshi", elite=2),
            _make_op(self.db, "Iris", elite=2),
        ]
        used = {o.char_id for o in named}
        fillers = [
            op
            for op in self.all_ops
            if op.char_id not in used
            and not any(
                s.buff_id
                in (
                    "manu_prod_spd_bd[000]",
                    "manu_prod_spd_bd[010]",
                    "trade_ord_spd_bd[000]",
                    "trade_ord_spd_bd[010]",
                    "trade_ord_spd_bd[100]",
                    "manu_prod_spd_bd[400]",
                )
                for s in op.active_skills
            )
        ][:35]
        roster = named + fillers
        demand = _owned_token_demand(roster)
        self.assertEqual(demand, set())
        self.assertEqual(_discover_dorm_token_ops(roster, demand=demand), [])

    def test_cyclic_alt_extra_prefers_higher_marginal_global_buff(self) -> None:
        from src.cyclic_optimizer import _estimate_cc_extra_value

        ascalon = _make_op(self.db, "Ascalon", elite=2)   # +7% Global TP
        kaltsit = _make_op(self.db, "Kal'tsit", elite=2)  # +2% Global Factory
        swire = _make_op(self.db, "Swire", elite=2)       # +7% Global TP

        # When both +7% Global TP and +2% Global Factory are missing on 2-4-3, +7% TP wins
        val_tp_missing = _estimate_cc_extra_value([], ascalon, self.cfg_243)
        val_fac_missing = _estimate_cc_extra_value([], kaltsit, self.cfg_243)
        self.assertGreater(
            val_tp_missing,
            val_fac_missing,
            f"Expected +7% Global TP ({val_tp_missing:.2f}) > +2% Global Factory ({val_fac_missing:.2f}) on 2-4-3",
        )

        # When +7% Global TP (Swire) is already active, +2% Global Factory beats redundant +7% TP
        val_tp_dup = _estimate_cc_extra_value([swire], ascalon, self.cfg_243)
        val_fac_needed = _estimate_cc_extra_value([swire], kaltsit, self.cfg_243)
        self.assertGreater(
            val_fac_needed,
            val_tp_dup,
            f"Expected +2% Global Factory ({val_fac_needed:.2f}) > redundant +7% Global TP ({val_tp_dup:.2f})",
        )

    def test_cyclic_repads_cc_when_high_drain_cc_op_drops_second_shift(self) -> None:
        named = [
            _make_op(self.db, "Jessica the Liberated", elite=2),
            _make_op(self.db, "Ascalon", elite=2),
            _make_op(self.db, "Mon3tr", elite=2),
            _make_op(self.db, "Raidian", elite=1),
            _make_op(self.db, "Heavyrain", elite=0),
            _make_op(self.db, "Dobermann", elite=0),
            _make_op(self.db, "Scavenger", elite=0),
            _make_op(self.db, "Amiya", elite=2),
            _make_op(self.db, "Swire", elite=2),
            _make_op(self.db, "Kal'tsit", elite=2),
        ]
        used = {o.char_id for o in named}
        # Fill to a compact ~55-op roster without R6 immortal CC so Jessica enters Shift 1 CC
        r6 = {"Ash", "Blitz", "Frost", "Tachanka", "Ela", "Doc", "Fuze"}
        fillers = [op for op in self.all_ops if op.char_id not in used and op.name not in r6][:45]
        roster = named + fillers
        ev = optimize_cyclic_three_shifts(roster, self.cfg_252, shift_hours=12.0, gold_mode="uncapped")
        self.assertTrue(ev.steady_state_feasible, f"Violations: {ev.morale_violations}")
        cc_counts = [len(sh.rooms["control"].operators) for sh in ev.shifts]
        self.assertEqual(cc_counts, [5, 5, 5], f"Expected all 3 CC shifts full (5/5), got {cc_counts}")


if __name__ == "__main__":
    unittest.main()
