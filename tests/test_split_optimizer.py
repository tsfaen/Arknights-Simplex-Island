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
    rebuild_config_with_factory_split,
)
from src.optimizer import optimize_two_shifts
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills
from src.split_optimizer import optimize_with_auto_factory_split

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
        self.assertTrue(any("Screening split" in msg for msg in progress_msgs))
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


if __name__ == "__main__":
    unittest.main()
