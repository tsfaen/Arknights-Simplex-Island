"""Tests for opt-in Auto Gold/EXP Factory Split enumeration and optimization."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.evaluator import compute_drone_value
from src.layout import (
    build_full_base_config,
    build_layout_config,
    enumerate_factory_splits,
    enumerate_power_neutral_tp_variants,
    rebuild_config_with_factory_split,
)
from src.full_base_optimizer import generate_stage2_regimes
from src.optimizer import optimize_two_shifts
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills
from src.split_optimizer import _select_screen_regimes, optimize_with_auto_factory_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "base_config.json"
DB_PATH = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _make_op_from_db(db: dict[str, dict], name: str) -> OwnedOperator:
    for cid, entry in db.items():
        if entry["name"] == name:
            rarity = int(entry["rarity"])
            max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
            skills = resolve_active_skills(entry["base_skills"], elite=max_elite, level=30)
            return OwnedOperator(
                char_id=cid,
                name=entry["name"],
                rarity=rarity,
                profession=entry["profession"],
                nation_id=entry.get("nation_id", ""),
                group_id=entry.get("group_id", ""),
                team_id=entry.get("team_id", ""),
                elite=max_elite,
                level=30,
                max_morale=float(entry.get("max_morale", 24.0)),
                active_skills=skills,
                sub_profession=entry.get("sub_profession", ""),
            )
    raise AssertionError(f"Operator '{name}' not found in database.")


class SplitOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cls.base_config = json.load(f)
        cls.db = load_operator_db(DB_PATH)

    def _build_small_ops(self, names: list[str]) -> list[OwnedOperator]:
        ops = [_make_op_from_db(self.db, nm) for nm in names]
        return ops

    def test_enumerate_factory_splits_counts_and_uniqueness(self) -> None:
        cases = [
            ([], 1),
            ([3, 2], 4),
            ([3, 3, 3, 3], 5),
            ([3, 3, 2, 2, 1], 18),
        ]
        for levels, expected_count in cases:
            splits = enumerate_factory_splits(levels)
            self.assertEqual(len(splits), expected_count)
            seen = set()
            expected_sorted = sorted(levels, reverse=True)
            for g_lvs, e_lvs in splits:
                self.assertEqual(g_lvs, sorted(g_lvs, reverse=True))
                self.assertEqual(e_lvs, sorted(e_lvs, reverse=True))
                self.assertEqual(sorted(g_lvs + e_lvs, reverse=True), expected_sorted)
                key = (tuple(g_lvs), tuple(e_lvs))
                self.assertNotIn(key, seen)
                seen.add(key)
        # Zero-Gold and zero-EXP extremes are included without bias
        splits_243 = enumerate_factory_splits([3, 3, 3, 3])
        self.assertIn(([3, 3, 3, 3], []), splits_243)
        self.assertIn(([], [3, 3, 3, 3]), splits_243)

    def test_rebuild_config_preserves_right_side_and_dorm_recovery(self) -> None:
        cfg_full = build_full_base_config(
            self.base_config,
            tp_levels=[2, 3],
            gold_levels=[3, 2],
            exp_levels=[3, 2, 1],
            power_levels=[3, 2],
            dorm_levels=[5, 4, 3, 2],
            office_level=2,
            reception_level=1,
            workshop_level=2,
            training_level=1,
            control_level=4,
            layout_name="CustomTest",
        )
        cfg_full["morale"]["dorm_recovery_per_hour"] = 3.75
        cfg_full["ignore_external_facility_buffs"] = True

        rebuilt = rebuild_config_with_factory_split(cfg_full, [3, 3, 2], [2, 1])
        self.assertEqual(rebuilt["layout_name"], "CustomTest")
        self.assertEqual(rebuilt["morale"]["dorm_recovery_per_hour"], 3.75)
        self.assertTrue(rebuilt["ignore_external_facility_buffs"])
        self.assertEqual(rebuilt["power"], cfg_full["power"])
        self.assertEqual(
            [p["level"] for p in rebuilt["facilities"]["power_plants"]], [3, 2]
        )
        self.assertEqual(
            [d["level"] for d in rebuilt["facilities"]["dormitories"]], [5, 4, 3, 2]
        )
        self.assertEqual(rebuilt["facilities"]["office"]["level"], 2)
        self.assertEqual(rebuilt["facilities"]["reception"]["level"], 1)
        self.assertEqual(rebuilt["facilities"]["workshop"]["level"], 2)
        self.assertEqual(rebuilt["facilities"]["training"]["level"], 1)
        self.assertEqual(rebuilt["facilities"]["control_center"]["level"], 4)
        self.assertEqual(
            [f["level"] for f in rebuilt["facilities"]["factories"] if f["product"] == "F_GOLD"],
            [3, 3, 2],
        )
        self.assertEqual(
            [f["level"] for f in rebuilt["facilities"]["factories"] if f["product"] == "F_EXP"],
            [2, 1],
        )
        self.assertEqual(rebuilt["summary"]["total_factories"], 5)
        self.assertEqual(rebuilt["summary"]["total_factory_slots"], 11)

        cfg_tf = build_layout_config(self.base_config, [3, 2], [2, 2], [3])
        cfg_tf["morale"]["dorm_recovery_per_hour"] = 2.5
        rebuilt_tf = rebuild_config_with_factory_split(cfg_tf, [3], [2, 2])
        self.assertNotIn("control_center", rebuilt_tf["facilities"])
        self.assertEqual(rebuilt_tf["morale"]["dorm_recovery_per_hour"], 2.5)
        self.assertEqual(
            [tp["level"] for tp in rebuilt_tf["facilities"]["trading_posts"]], [3, 2]
        )
        self.assertEqual(
            [f["level"] for f in rebuilt_tf["facilities"]["factories"] if f["product"] == "F_GOLD"],
            [3],
        )
        self.assertEqual(
            [f["level"] for f in rebuilt_tf["facilities"]["factories"] if f["product"] == "F_EXP"],
            [2, 2],
        )

    def test_auto_split_tp_factory_focus_exp_switches_from_all_gold(self) -> None:
        ops = self._build_small_ops(
            [
                "Exusiai",
                "Lemuen",
                "Texas",
                "Lappland",
                "Vermeil",
                "Beanstalk",
                "Cuora",
                "Popukar",
                "Vigna",
                "Fang",
                "Jessica",
                "Vanilla",
                "Steward",
                "Perfumer",
                "Mechanist",
                "Noir Corne",
                "Spot",
                "Haze",
                "Gravel",
                "Purestream",
            ]
        )
        cfg = build_layout_config(self.base_config, tp_levels=[2], gold_levels=[3, 3], exp_levels=[])
        base_ev = optimize_two_shifts(ops, cfg, mode="cycle_avg", focus="exp")

        res = optimize_with_auto_factory_split(
            ops,
            cfg,
            scope="tp_factory",
            schedule="2shift",
            mode="cycle_avg",
            focus="exp",
        )
        self.assertEqual(res.tested_splits, 3)
        self.assertEqual(res.full_solved_splits, 3)
        self.assertEqual(res.initial_split, ((3, 3), ()))
        self.assertEqual(res.chosen_split, ((), (3, 3)))
        self.assertGreater(res.evaluation.objective_per_hour, base_ev.objective_per_hour)

    def test_auto_split_never_worse_than_initial_and_improves_balanced_gold(self) -> None:
        ops = self._build_small_ops(
            [
                "Proviso",
                "Tequila",
                "Shamare",
                "Bibeak",
                "Jaye",
                "Purestream",
                "Gravel",
                "Haze",
                "Jessica",
                "Vanilla",
                "Spot",
                "Ptilopsis",
                "Nasti",
                "Vermeil",
                "Beanstalk",
                "Cuora",
                "Popukar",
                "Vigna",
                "Fang",
                "Steward",
                "Perfumer",
                "Mechanist",
                "Noir Corne",
            ]
        )
        cfg = build_layout_config(self.base_config, tp_levels=[3], gold_levels=[], exp_levels=[3, 3, 2])
        base_ev = optimize_two_shifts(ops, cfg, mode="cycle_avg", focus="parity")

        res = optimize_with_auto_factory_split(
            ops,
            cfg,
            scope="tp_factory",
            schedule="2shift",
            mode="cycle_avg",
            focus="parity",
        )
        self.assertEqual(res.tested_splits, 6)
        self.assertTrue(len(res.chosen_split[0]) >= 1)
        self.assertGreater(res.evaluation.objective_per_hour, base_ev.objective_per_hour)

    def test_auto_split_full_base_cyclic_and_value_drones(self) -> None:
        # Compact 2-factory layout: all splits solved directly
        compact_names = [
            "Amiya", "Dobermann", "Scavenger", "Heavyrain", "Raidian",
            "Greyy", "Goldenglow", "Lucilla", "Ethan", "Ch'en",
            "Proviso", "Quartz", "Exusiai", "Lemuen", "Closure",
            "Purestream", "Gravel", "Vanilla", "Jessica", "Haze",
            "Spot", "Vermeil", "Beanstalk", "Cuora", "Popukar",
            "Vigna", "Fang", "Steward", "Perfumer", "Mechanist",
            "Noir Corne", "Texas", "Lappland", "Mousse", "Gummy",
            "12F", "Rope", "Shirayuki", "Yato", "Kroos",
        ]
        ops = self._build_small_ops(compact_names)

        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        dv_base = compute_drone_value(cfg_small, focus="parity")
        base_ev = optimize_cyclic_three_shifts(
            ops, cfg_small, shift_hours=12.0, focus="parity", drone_lmd_value=dv_base
        )
        res_small = optimize_with_auto_factory_split(
            ops,
            cfg_small,
            scope="full_base",
            schedule="3x12h",
            focus="parity",
            value_drones=True,
        )
        self.assertEqual(res_small.tested_splits, 3)
        self.assertEqual(res_small.full_solved_splits, 3)
        self.assertGreaterEqual(
            res_small.evaluation.objective_per_hour, base_ev.objective_per_hour - 1e-6
        )

        # Larger 4-factory layout with max_full_solves=2 exercises screening + initial split guarantee
        cfg_screen = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3],
            exp_levels=[2, 2, 1],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        dv_scr = compute_drone_value(cfg_screen, focus="exp")
        base_scr_ev = optimize_cyclic_three_shifts(
            ops, cfg_screen, shift_hours=12.0, focus="exp", drone_lmd_value=dv_scr
        )
        progress_msgs: list[str] = []
        res_screen = optimize_with_auto_factory_split(
            ops,
            cfg_screen,
            scope="full_base",
            schedule="3x12h",
            focus="exp",
            value_drones=True,
            max_full_solves=2,
            progress_cb=progress_msgs.append,
        )
        self.assertEqual(res_screen.tested_splits, 12)
        self.assertIn(res_screen.full_solved_splits, (2, 3))
        self.assertTrue(any("Screening" in msg for msg in progress_msgs))
        self.assertGreaterEqual(
            res_screen.evaluation.objective_per_hour, base_scr_ev.objective_per_hour - 1e-6
        )

    def test_auto_split_never_drops_exp_to_zero_under_parity(self) -> None:
        ops = self._build_small_ops(
            [
                "Proviso", "Tequila", "Shamare", "Bibeak", "Exusiai", "Lemuen",
                "Texas", "Lappland", "Closure", "Mousse", "Quartz", "Vina Victoria",
                "Purestream", "Gravel", "Vanilla", "Jessica", "Haze", "Spot",
                "Ptilopsis", "Nasti", "Vermeil", "Beanstalk", "Cuora", "Popukar",
                "Vigna", "Fang", "Steward", "Perfumer", "Mechanist", "Noir Corne",
            ]
        )
        cfg = build_layout_config(self.base_config, tp_levels=[2, 3], gold_levels=[3, 3], exp_levels=[3, 2, 2])
        res = optimize_with_auto_factory_split(
            ops,
            cfg,
            scope="tp_factory",
            schedule="2shift",
            mode="cycle_avg",
            focus="parity",
        )
        self.assertGreaterEqual(len(res.chosen_split[0]), 1)
        self.assertGreaterEqual(len(res.chosen_split[1]), 1)

    def test_select_screen_regimes_diverse_archetypes(self) -> None:
        all_ops = [_make_op_from_db(self.db, o["name"]) for o in self.db.values()]
        cfg_252 = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2, 1],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        regs_full = generate_stage2_regimes(all_ops, cfg_252)
        chosen_full = _select_screen_regimes(regs_full)
        self.assertEqual(len(chosen_full), 4)
        self.assertEqual(len({id(r) for r in chosen_full}), 4)
        min_pp = min(r.tokens.effective_power_plants for r in regs_full)
        self.assertTrue(
            any(
                r.tokens.effective_power_plants > min_pp or r.tokens.power_operation_platforms > 0
                for r in chosen_full
            )
        )
        self.assertTrue(
            any(
                max(0.0, r.tokens.cc_pinus_exp_eff) + r.tokens.cc_blacksteel_fac_eff + r.tokens.cc_knight_fac_eff > 0
                for r in chosen_full
            )
        )
        self.assertTrue(
            any(
                r.tokens.cc_kjerag_tp_limit + r.tokens.cc_glasgow_tp_eff + r.tokens.cc_siracusa_tp_eff > 0
                for r in chosen_full
            )
        )

        # Tokenless / smaller roster still selects multiple distinct archetypes including factory factions
        small_ops = self._build_small_ops(
            [
                "Jessica the Liberated", "Ascalon", "Mon3tr", "Raidian", "Heavyrain",
                "Dobermann", "Scavenger", "Kestrel", "Amiya", "Purestream", "Gravel",
            ]
        )
        regs_small = generate_stage2_regimes(small_ops, cfg_252)
        chosen_small = _select_screen_regimes(regs_small)
        self.assertGreaterEqual(len(chosen_small), 2)
        self.assertTrue(any(r.tokens.cc_blacksteel_fac_eff > 0 for r in chosen_small))

    def test_enumerate_power_neutral_tp_variants(self) -> None:
        cfg_252 = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2, 1],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        variants = enumerate_power_neutral_tp_variants(cfg_252)
        self.assertEqual(
            variants,
            [
                ([3, 3], [3, 3, 2, 2, 1]),
                ([3, 3], [3, 2, 2, 2, 2]),
                ([3, 2], [3, 3, 3, 2, 1]),
                ([3, 2], [3, 3, 2, 2, 2]),
                ([2, 2], [3, 3, 3, 3, 1]),
                ([2, 2], [3, 3, 3, 2, 2]),
            ],
        )
        for tp_lvs, fac_lvs in variants:
            rebuilt = rebuild_config_with_factory_split(
                cfg_252, fac_lvs[:3], fac_lvs[3:], tp_levels=tp_lvs
            )
            self.assertTrue(rebuilt["power"]["is_valid"])
            self.assertEqual(
                [p["level"] for p in rebuilt["facilities"]["power_plants"]], [3, 3]
            )
            self.assertEqual(
                [d["level"] for d in rebuilt["facilities"]["dormitories"]], [1, 1, 1, 1]
            )
            self.assertEqual(rebuilt["facilities"]["reception"]["level"], 3)
            self.assertEqual(rebuilt["facilities"]["office"]["level"], 3)

        # Bidirectional invariance: starting from TP [3,3], TP [3,2], or TP [2,2] at 530/540 (Reception Lv.2)
        # must enumerate the exact same 5 Pareto-optimal (TP, Factory) combinations.
        cfg_tp33 = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2],
            exp_levels=[3, 3, 2],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
            reception_level=2,
        )
        cfg_tp32 = build_full_base_config(
            self.base_config,
            tp_levels=[3, 2],
            gold_levels=[2, 2],
            exp_levels=[3, 3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
            reception_level=2,
        )
        cfg_tp22 = build_full_base_config(
            self.base_config,
            tp_levels=[2, 2],
            gold_levels=[3, 2],
            exp_levels=[3, 3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
            reception_level=2,
        )
        v33 = enumerate_power_neutral_tp_variants(cfg_tp33)
        v32 = enumerate_power_neutral_tp_variants(cfg_tp32)
        v22 = enumerate_power_neutral_tp_variants(cfg_tp22)
        s33 = {(tuple(t), tuple(f)) for t, f in v33}
        s32 = {(tuple(t), tuple(f)) for t, f in v32}
        s22 = {(tuple(t), tuple(f)) for t, f in v22}
        self.assertEqual(len(s33), 5)
        self.assertEqual(s33, s32)
        self.assertEqual(s33, s22)
        self.assertEqual(v33[0], ([3, 3], [3, 3, 2, 2, 2]))
        self.assertEqual(v32[0], ([3, 2], [3, 3, 3, 2, 2]))
        self.assertEqual(v22[0], ([2, 2], [3, 3, 3, 3, 2]))
        for tp_lvs, fac_lvs in v33:
            rebuilt = rebuild_config_with_factory_split(
                cfg_tp33, fac_lvs[:2], fac_lvs[2:], tp_levels=tp_lvs
            )
            self.assertTrue(rebuilt["power"]["is_valid"])
            self.assertLessEqual(rebuilt["power"]["power_used"], 540)
            self.assertEqual(
                [p["level"] for p in rebuilt["facilities"]["power_plants"]], [3, 3]
            )
            self.assertEqual(
                [d["level"] for d in rebuilt["facilities"]["dormitories"]], [1, 1, 1, 1]
            )
            self.assertEqual(rebuilt["facilities"]["reception"]["level"], 2)
            self.assertEqual(rebuilt["facilities"]["office"]["level"], 3)

        # All-Lv.3 2-4-3 layout cannot upgrade any factory
        cfg_243 = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[3, 3],
            exp_levels=[3, 3],
            power_levels=[3, 3, 3],
            dorm_levels=[5, 5, 5, 5],
        )
        self.assertEqual(
            enumerate_power_neutral_tp_variants(cfg_243),
            [([3, 3], [3, 3, 3, 3])],
        )

        # tp_factory mode (no control center) still enumerates cleanly with 0 base surplus
        cfg_tf = build_layout_config(self.base_config, [3, 3], [2, 2, 1], [3, 3])
        self.assertEqual(enumerate_power_neutral_tp_variants(cfg_tf), variants)

    def test_auto_split_explore_lv2_tp_variants_respects_power_and_initial(self) -> None:
        compact_names = [
            "Amiya", "Dobermann", "Scavenger", "Heavyrain", "Raidian",
            "Greyy", "Goldenglow", "Lucilla", "Ethan", "Ch'en",
            "Proviso", "Quartz", "Exusiai", "Lemuen", "Closure",
            "Purestream", "Gravel", "Vanilla", "Jessica", "Haze",
            "Spot", "Vermeil", "Beanstalk", "Cuora", "Popukar",
            "Vigna", "Fang", "Steward", "Perfumer", "Mechanist",
            "Noir Corne", "Texas", "Lappland", "Mousse", "Gummy",
            "12F", "Rope", "Shirayuki", "Lava", "Kroos",
        ]
        ops = self._build_small_ops(compact_names)
        cfg_252 = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2, 1],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        dv_base = compute_drone_value(cfg_252, focus="parity")
        base_ev = optimize_cyclic_three_shifts(
            ops, cfg_252, shift_hours=12.0, focus="parity", drone_lmd_value=dv_base
        )
        res = optimize_with_auto_factory_split(
            ops,
            cfg_252,
            scope="full_base",
            schedule="3x12h",
            focus="parity",
            value_drones=True,
            max_full_solves=2,
            explore_lv2_tp_variants=True,
        )
        self.assertTrue(res.explore_lv2_tp_variants)
        self.assertEqual(res.initial_tp_levels, (3, 3))
        self.assertGreater(res.tested_splits, 18)
        self.assertTrue(res.config["power"]["is_valid"])
        self.assertEqual(res.config["facilities"]["reception"]["level"], 3)
        self.assertEqual(res.config["facilities"]["office"]["level"], 3)
        self.assertEqual(
            [p["level"] for p in res.config["facilities"]["power_plants"]], [3, 3]
        )
        self.assertGreaterEqual(
            res.evaluation.objective_per_hour, base_ev.objective_per_hour - 1e-6
        )


if __name__ == "__main__":
    unittest.main()
