"""Headless tests for CLI flags/JSON serialization and GUI helper functions."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import gui_app
import optimize_base
from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.full_base_optimizer import optimize_two_shifts_stage2
from src.layout import build_full_base_config, build_layout_config
from src.optimizer import optimize_two_shifts
from src.profile_store import ProfileStore, derive_profile_name
from src.roster import load_operator_db, load_roster

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "base_config.json"
DB_PATH = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _write_small_roster_csv(path: Path, count: int = 35) -> None:
    db = load_operator_db(DB_PATH)
    rows: list[dict[str, str]] = []
    for cid, o in list(db.items())[:count]:
        rarity = int(o["rarity"])
        max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
        rows.append(
            {
                "char_id": cid,
                "name": o["name"],
                "owned": "true",
                "elite": str(max_elite),
                "level": "30",
            }
        )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["char_id", "name", "owned", "elite", "level"])
        writer.writeheader()
        writer.writerows(rows)


class CliAndGuiHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cls.base_config = json.load(f)
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.roster_csv = cls.tmp_path / "small_roster.csv"
        _write_small_roster_csv(cls.roster_csv, count=35)
        cls.owned_ops = load_roster(cls.roster_csv, DB_PATH)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_cli_tp_factory_and_full_base_modes(self) -> None:
        out_tf = self.tmp_path / "tf.json"
        rc_tf = optimize_base.main(
            ["--roster", str(self.roster_csv), "--scope", "tp_factory", "--output", str(out_tf)]
        )
        self.assertEqual(rc_tf, 0)
        data_tf = json.loads(out_tf.read_text(encoding="utf-8"))
        self.assertEqual(data_tf["scope"], "tp_factory")
        self.assertEqual(data_tf["schedule"], "2shift")
        self.assertIn("shift_a", data_tf)
        self.assertIn("shift_b", data_tf)

        out_fb = self.tmp_path / "fb_default.json"
        rc_fb_def = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "full_base",
                "--tp-levels",
                "2",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--power-levels",
                "3",
                "--dorm-levels",
                "1,1,1,1",
                "--output",
                str(out_fb),
            ]
        )
        self.assertEqual(rc_fb_def, 0)
        data_fb_def = json.loads(out_fb.read_text(encoding="utf-8"))
        self.assertEqual(data_fb_def["scope"], "full_base")
        self.assertEqual(data_fb_def["schedule"], "3x12h")
        self.assertEqual(len(data_fb_def["shifts"]), 3)
        self.assertIn("max_dorm_used", data_fb_def["timing"])

        out_fb_2s = self.tmp_path / "fb_2shift.json"
        rc_fb = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "full_base",
                "--schedule",
                "2shift",
                "--tp-levels",
                "2",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--power-levels",
                "3",
                "--dorm-levels",
                "1,1,1,1",
                "--output",
                str(out_fb_2s),
            ]
        )
        self.assertEqual(rc_fb, 0)
        data_fb = json.loads(out_fb_2s.read_text(encoding="utf-8"))
        self.assertEqual(data_fb["scope"], "full_base")
        self.assertEqual(data_fb["schedule"], "2shift")
        self.assertIn("tokens", data_fb["shift_a"])
        self.assertIn("power", data_fb)
        self.assertIn("dorm_capacity", data_fb["timing"])
        self.assertIn("dorm_capacity_feasible", data_fb["timing"])
        self.assertIn("fully_sustainable", data_fb["timing"])

        out_c3 = self.tmp_path / "fb_3x12h.json"
        rc_c3 = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "full_base",
                "--schedule",
                "3x12h",
                "--tp-levels",
                "2",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--power-levels",
                "3",
                "--dorm-levels",
                "1,1,1,1",
                "--output",
                str(out_c3),
            ]
        )
        self.assertEqual(rc_c3, 0)
        data_c3 = json.loads(out_c3.read_text(encoding="utf-8"))
        self.assertEqual(data_c3["scope"], "full_base")
        self.assertEqual(data_c3["schedule"], "3x12h")
        self.assertEqual(len(data_c3["shifts"]), 3)
        self.assertIn("max_dorm_used", data_c3["timing"])

    def test_gui_pure_helpers_and_reports(self) -> None:
        self.assertEqual(gui_app.SCHEDULE_CHOICES[0][1:], ("full_base", "3x12h"))
        self.assertEqual(len(gui_app.SCHEDULE_CHOICES), 7)
        sched_keys = {s for _, _, s in gui_app.SCHEDULE_CHOICES}
        self.assertTrue({"4x6h", "4x8h", "4x12h"}.issubset(sched_keys))
        self.assertEqual(
            gui_app.FOCUS_OPTIONS,
            (
                ("Max EXP (4:1)", "exp"),
                ("Lean EXP (2:1)", "lean_exp"),
                ("Parity (1:1)", "parity"),
                ("Lean LMD (2:1)", "lean_gold"),
                ("Max LMD (4:1)", "gold"),
            ),
        )
        self.assertEqual(
            gui_app.FOCUS_OPTIONS[gui_app.DEFAULT_FOCUS_INDEX],
            ("Lean LMD (2:1)", "lean_gold"),
        )

        url, needs_conv = gui_app.normalize_krooster_input("sample_user")
        self.assertEqual(url, "https://krooster.com/u/sample_user")
        self.assertTrue(needs_conv)

        local_src, local_conv = gui_app.normalize_krooster_input(str(self.roster_csv))
        self.assertEqual(local_src, str(self.roster_csv))
        self.assertFalse(local_conv)

        cfg_tf = build_layout_config(self.base_config, [2], [2], [2])
        ev_tf = optimize_two_shifts(self.owned_ops, cfg_tf)
        rep_tf = gui_app.build_text_report("test", len(self.owned_ops), ev_tf, cfg_tf, "cycle_avg")
        self.assertIn("scope=tp_factory", rep_tf)
        self.assertIn("Shift A", rep_tf)

        cfg_fb = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[1, 1, 1, 1]
        )
        self.assertEqual(
            [f["room_type"] for f in optimize_base._ordered_full_facilities(cfg_fb)],
            [
                "CONTROL",
                "MEETING",
                "MANUFACTURE",
                "MANUFACTURE",
                "TRADING",
                "POWER",
                "HIRE",
                "DORMITORY",
                "DORMITORY",
                "DORMITORY",
                "DORMITORY",
            ],
        )
        ev_fb = optimize_two_shifts_stage2(self.owned_ops, cfg_fb)
        self.assertEqual(ev_fb.dorm_capacity, 20)
        self.assertTrue(ev_fb.dorm_capacity_feasible)
        rep_fb = gui_app.build_full_text_report("test", len(self.owned_ops), ev_fb, cfg_fb, "cycle_avg")
        self.assertIn("scope=full_base", rep_fb)
        self.assertIn("Drones Made", rep_fb)
        self.assertIn("Power Budget", rep_fb)
        self.assertIn("Dorm Beds Needed", rep_fb)

        cfg_fb_overflow = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[1, 1]
        )
        ev_fb_ov = optimize_two_shifts_stage2(self.owned_ops, cfg_fb_overflow)
        self.assertEqual(ev_fb_ov.dorm_capacity, 10)
        self.assertGreater(ev_fb_ov.peak_draining_ops, 10)
        self.assertFalse(ev_fb_ov.dorm_capacity_feasible)
        self.assertFalse(ev_fb_ov.fully_sustainable)
        rep_fb_ov = gui_app.build_full_text_report(
            "test", len(self.owned_ops), ev_fb_ov, cfg_fb_overflow, "cycle_avg"
        )
        self.assertIn("OVERFLOW", rep_fb_ov)

        ev_c3 = optimize_cyclic_three_shifts(self.owned_ops, cfg_fb, shift_hours=12.0)
        rep_c3 = gui_app.build_cyclic_text_report("test", len(self.owned_ops), ev_c3, cfg_fb)
        self.assertIn("schedule=3x12h", rep_c3)
        self.assertIn("10-Cycle Check", rep_c3)
        self.assertIn("Shift 3", rep_c3)
        self.assertNotIn("value_drones=on", rep_c3)

        from src.evaluator import compute_drone_value
        dval = compute_drone_value(cfg_fb, focus="parity")
        ev_c3_dv = optimize_cyclic_three_shifts(
            self.owned_ops, cfg_fb, shift_hours=12.0, drone_lmd_value=dval
        )
        rep_c3_dv = gui_app.build_cyclic_text_report(
            "test", len(self.owned_ops), ev_c3_dv, cfg_fb, drone_lmd_value=dval
        )
        self.assertIn("value_drones=on", rep_c3_dv)
        self.assertIn("drones)", rep_c3_dv)
        self.assertIn("Drone Split    :", rep_c3_dv)
        self.assertIn("drones/day", rep_c3_dv)
        self.assertIn("/shift)", rep_c3_dv)
        self.assertNotIn("value/hr (", rep_c3_dv)
        self.assertNotIn("-0.00 bars/day", rep_c3_dv)
        banner_dv = gui_app._format_drone_banner(ev_c3_dv)
        self.assertIn("Drone Split (", banner_dv)
        self.assertIn("/shift", banner_dv)
        self.assertIn("Off", gui_app._format_drone_banner(ev_c3))
        self.assertEqual(gui_app._format_drone_banner(ev_tf), "")

        out_default = self.tmp_path / "dv_default.json"
        out_off = self.tmp_path / "dv_off.json"
        rc_default = optimize_base.main([
            "--roster", str(self.roster_csv),
            "--scope", "full_base",
            "--schedule", "3x12h",
            "--tp-levels", "2", "--gold-levels", "2", "--exp-levels", "2",
            "--power-levels", "3", "--dorm-levels", "1,1,1,1",
            "--output", str(out_default),
        ])
        rc_off = optimize_base.main([
            "--roster", str(self.roster_csv),
            "--scope", "full_base",
            "--schedule", "3x12h",
            "--tp-levels", "2", "--gold-levels", "2", "--exp-levels", "2",
            "--power-levels", "3", "--dorm-levels", "1,1,1,1",
            "--no-value-drones",
            "--output", str(out_off),
        ])
        self.assertEqual(rc_default, 0)
        self.assertEqual(rc_off, 0)
        d_default = json.loads(out_default.read_text(encoding="utf-8"))
        d_off = json.loads(out_off.read_text(encoding="utf-8"))
        self.assertTrue(d_default["value_drones"])
        self.assertFalse(d_default["allow_tp_drones"])
        self.assertEqual(d_default["focus"], "lean_gold")
        self.assertGreater(d_default["drone_lmd_value"], 0.0)
        self.assertFalse(d_default["auto_factory_split"])
        self.assertIsInstance(d_default["cycle_averages"]["drone_allocations"], list)
        self.assertGreater(len(d_default["cycle_averages"]["drone_allocations"]), 0)
        self.assertIn("drones_per_shift", d_default["cycle_averages"]["drone_allocations"][0])
        ca_on = d_default["cycle_averages"]
        ca_off = d_off["cycle_averages"]
        for key in (
            "drone_lmd_per_day",
            "drone_gold_produced_per_day",
            "drone_gold_consumed_per_day",
            "drone_exp_per_day",
            "total_trading_lmd_per_day",
            "total_gold_produced_per_day",
            "total_gold_consumed_per_day",
            "total_net_gold_per_day",
            "total_exp_per_day",
        ):
            self.assertIn(key, ca_on)
            self.assertIn(key, ca_off)
        self.assertAlmostEqual(
            ca_on["total_trading_lmd_per_day"],
            ca_on["trading_lmd_per_day"] + ca_on["drone_lmd_per_day"],
            delta=0.2,
        )
        self.assertAlmostEqual(
            ca_on["total_exp_per_day"],
            ca_on["exp_per_day"] + ca_on["drone_exp_per_day"],
            delta=0.2,
        )
        self.assertAlmostEqual(
            ca_on["total_net_gold_per_day"],
            ca_on["total_gold_produced_per_day"] - ca_on["total_gold_consumed_per_day"],
            delta=0.05,
        )
        self.assertEqual(ca_off["drone_lmd_per_day"], 0.0)
        self.assertEqual(ca_off["drone_gold_produced_per_day"], 0.0)
        self.assertEqual(ca_off["drone_gold_consumed_per_day"], 0.0)
        self.assertEqual(ca_off["drone_exp_per_day"], 0.0)
        self.assertAlmostEqual(ca_off["total_exp_per_day"], ca_off["exp_per_day"], delta=0.2)
        self.assertFalse(d_off["value_drones"])
        self.assertEqual(d_off["drone_lmd_value"], 0.0)
        self.assertFalse(d_off["auto_factory_split"])

        rep_c3_as = gui_app.build_cyclic_text_report(
            "test", len(self.owned_ops), ev_c3, cfg_fb, auto_factory_split=True
        )
        self.assertIn("auto_factory_split=on", rep_c3_as)

        out_lg = self.tmp_path / "focus_lean_gold.json"
        out_le = self.tmp_path / "focus_lean_exp.json"
        rc_lg = optimize_base.main([
            "--roster", str(self.roster_csv),
            "--scope", "tp_factory",
            "--tp-levels", "2", "--gold-levels", "2", "--exp-levels", "2",
            "--focus", "lean_gold",
            "--output", str(out_lg),
        ])
        rc_le = optimize_base.main([
            "--roster", str(self.roster_csv),
            "--scope", "tp_factory",
            "--tp-levels", "2", "--gold-levels", "2", "--exp-levels", "2",
            "--focus", "lean_exp",
            "--output", str(out_le),
        ])
        self.assertEqual(rc_lg, 0)
        self.assertEqual(rc_le, 0)
        self.assertEqual(json.loads(out_lg.read_text(encoding="utf-8"))["focus"], "lean_gold")
        self.assertEqual(json.loads(out_le.read_text(encoding="utf-8"))["focus"], "lean_exp")

        out_as = self.tmp_path / "as_on.json"
        rc_as = optimize_base.main([
            "--roster", str(self.roster_csv),
            "--scope", "tp_factory",
            "--tp-levels", "2", "--gold-levels", "2", "--exp-levels", "2",
            "--focus", "exp",
            "--auto-factory-split",
            "--output", str(out_as),
        ])
        self.assertEqual(rc_as, 0)
        d_as = json.loads(out_as.read_text(encoding="utf-8"))
        self.assertTrue(d_as["auto_factory_split"])

    def test_profile_store_save_lookup_sync_and_delete(self) -> None:
        self.assertEqual(derive_profile_name("https://krooster.com/u/Dokutah/"), "Dokutah")
        self.assertEqual(derive_profile_name("krooster.com/u/Amiya"), "Amiya")
        self.assertEqual(derive_profile_name("DoctorOne"), "DoctorOne")
        self.assertEqual(derive_profile_name("C:/rosters/alt_account.csv"), "alt_account")

        pdir = self.tmp_path / "profiles"
        store = ProfileStore(pdir)
        self.assertEqual(store.list_profiles(), [])
        self.assertIsNone(store.get_last_profile())

        e1 = store.save_profile("Dokutah", "https://krooster.com/u/Dokutah", self.roster_csv, 35)
        e2 = store.save_profile("Alt", str(self.roster_csv), self.roster_csv, 20)
        self.assertTrue(store.get_csv_path(e1).exists())
        self.assertTrue(store.get_csv_path(e2).exists())

        # Case-insensitive lookup and normalized URL match (with/without trailing slash)
        self.assertEqual(store.get_profile("dokutah")["name"], "Dokutah")  # type: ignore[index]
        self.assertEqual(
            store.find_by_source("https://KROOSTER.com/u/dokutah/")["name"],  # type: ignore[index]
            "Dokutah",
        )
        self.assertEqual(len(store.list_profiles()), 2)

        # Last profile persists across a new ProfileStore instance
        store.set_last_profile("Dokutah")
        store2 = ProfileStore(pdir)
        self.assertEqual(store2.get_last_profile()["name"], "Dokutah")  # type: ignore[index]

        # Re-sync / overwrite updates operator count and keeps CSV valid (even when source == dest)
        same_csv = store2.get_csv_path(e1)
        e1_upd = store2.save_profile("dokutah", "https://krooster.com/u/Dokutah", same_csv, 42)
        self.assertEqual(e1_upd["name"], "Dokutah")
        self.assertEqual(e1_upd["operator_count"], 42)
        self.assertEqual(store2.get_profile("Dokutah")["operator_count"], 42)  # type: ignore[index]

        # Delete removes both index entry and CSV file and updates last_profile
        self.assertTrue(store2.delete_profile("Dokutah"))
        self.assertIsNone(store2.get_profile("Dokutah"))
        self.assertFalse(same_csv.exists())
        self.assertEqual(store2.get_last_profile()["name"], "Alt")  # type: ignore[index]
        self.assertFalse(store2.delete_profile("NonExistent"))

    def test_dorm_pinned_tag_and_report_formatting(self) -> None:
        db = load_operator_db(DB_PATH)
        expected_labels = {
            "Iris": "PI",
            "Czerny": "PI",
            "Senshi": "MM",
            "Virtuosa": "SR",
        }
        full_csv = self.tmp_path / "full_roster_pinned.csv"
        rows: list[dict[str, str]] = []
        for cid, o in db.items():
            rarity = int(o["rarity"])
            max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
            rows.append(
                {
                    "char_id": cid,
                    "name": o["name"],
                    "owned": "true",
                    "elite": str(max_elite),
                    "level": "30",
                }
            )
        with full_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["char_id", "name", "owned", "elite", "level"])
            writer.writeheader()
            writer.writerows(rows)

        all_ops = load_roster(full_csv, DB_PATH)
        by_name = {op.name: op for op in all_ops}
        pinned_sample = []
        for name, expected_lbl in expected_labels.items():
            self.assertIn(name, by_name)
            op = by_name[name]
            self.assertEqual(gui_app.get_dorm_pinned_tag(op), expected_lbl)
            pinned_sample.append(op)

        regular_op = next(op for op in all_ops if op.name not in expected_labels and gui_app.get_dorm_pinned_tag(op) is None)
        self.assertIsNone(gui_app.get_dorm_pinned_tag(regular_op))

        formatted = gui_app._format_dorm_ops_report((*pinned_sample, regular_op))
        for name, expected_lbl in expected_labels.items():
            self.assertIn(f"{name} [E{by_name[name].elite}] [PINNED:{expected_lbl}]", formatted)
        self.assertIn(f"{regular_op.name} [E{regular_op.elite}]", formatted)
        self.assertNotIn(f"{regular_op.name} [E{regular_op.elite}] [PINNED:", formatted)
        self.assertEqual(gui_app._format_dorm_ops_report(()), "(empty)")

    def test_cli_and_report_explore_lv2_tp_variants(self) -> None:
        out_lv2 = self.tmp_path / "as_lv2.json"
        rc_ok = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "tp_factory",
                "--tp-levels",
                "3,3",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--auto-factory-split",
                "--explore-lv2-tp-variants",
                "--output",
                str(out_lv2),
            ]
        )
        self.assertEqual(rc_ok, 0)
        data = json.loads(out_lv2.read_text(encoding="utf-8"))
        self.assertTrue(data["auto_factory_split"])
        self.assertTrue(data["explore_lv2_tp_variants"])

        with self.assertRaises(SystemExit) as cm:
            optimize_base.main(
                [
                    "--roster",
                    str(self.roster_csv),
                    "--explore-lv2-tp-variants",
                ]
            )
        self.assertNotEqual(cm.exception.code, 0)

        cfg_fb = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[1, 1, 1, 1]
        )
        ev_c3 = optimize_cyclic_three_shifts(self.owned_ops, cfg_fb, shift_hours=12.0)
        rep = gui_app.build_cyclic_text_report(
            "test",
            len(self.owned_ops),
            ev_c3,
            cfg_fb,
            auto_factory_split=True,
            explore_lv2_tp_variants=True,
        )
        self.assertIn("lv2_tp_variants=on", rep)

    def test_cli_4shift_schedule_and_auto_split(self) -> None:
        from src.split_optimizer import optimize_with_auto_factory_split

        out_4x6 = self.tmp_path / "fb_4x6h.json"
        rc = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "full_base",
                "--schedule",
                "4x6h",
                "--tp-levels",
                "2",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--power-levels",
                "3",
                "--dorm-levels",
                "5,5,5,5",
                "--output",
                str(out_4x6),
            ]
        )
        self.assertEqual(rc, 0)
        data = json.loads(out_4x6.read_text(encoding="utf-8"))
        self.assertEqual(data["schedule"], "4x6h")
        self.assertEqual(len(data["shifts"]), 4)
        self.assertTrue(data["timing"]["steady_state_feasible"])

        with self.assertRaises(SystemExit) as cm:
            optimize_base.main(
                [
                    "--roster",
                    str(self.roster_csv),
                    "--scope",
                    "tp_factory",
                    "--schedule",
                    "4x8h",
                ]
            )
        self.assertNotEqual(cm.exception.code, 0)

        cfg_4 = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[5, 5, 5, 5]
        )
        cfg_4["morale"]["dorm_recovery_per_hour"] = 3.5
        sp_res = optimize_with_auto_factory_split(
            self.owned_ops,
            cfg_4,
            scope="full_base",
            schedule="4x6h",
            max_full_solves=1,
            max_workers=1,
        )
        self.assertEqual(sp_res.evaluation.num_shifts, 4)
        rep = gui_app.build_cyclic_text_report("test", len(self.owned_ops), sp_res.evaluation, sp_res.config)
        self.assertIn("schedule=4x6h", rep)
        self.assertIn("Shift 4", rep)

    def test_drone_mode_dropdown_and_cli_factories_only(self) -> None:
        self.assertEqual(
            gui_app.DRONE_MODE_OPTIONS,
            (
                ("Factories Only (Default)", True, False),
                ("All Rooms", True, True),
                ("Off", False, True),
            ),
        )
        out_fo = self.tmp_path / "fb_factories_only.json"
        rc = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "full_base",
                "--schedule",
                "3x12h",
                "--focus",
                "gold",
                "--drone-target",
                "factories",
                "--tp-levels",
                "2",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--power-levels",
                "3",
                "--dorm-levels",
                "1,1,1,1",
                "--output",
                str(out_fo),
            ]
        )
        self.assertEqual(rc, 0)
        data = json.loads(out_fo.read_text(encoding="utf-8"))
        self.assertTrue(data["value_drones"])
        self.assertFalse(data["allow_tp_drones"])
        self.assertEqual(data["cycle_averages"]["drone_lmd_per_day"], 0.0)
        self.assertNotIn("Trading Post", data["cycle_averages"]["drone_target_summary"])

        out_all = self.tmp_path / "fb_all_rooms.json"
        rc_all = optimize_base.main(
            [
                "--roster",
                str(self.roster_csv),
                "--scope",
                "full_base",
                "--schedule",
                "3x12h",
                "--drone-target",
                "all",
                "--tp-levels",
                "2",
                "--gold-levels",
                "2",
                "--exp-levels",
                "2",
                "--power-levels",
                "3",
                "--dorm-levels",
                "1,1,1,1",
                "--output",
                str(out_all),
            ]
        )
        self.assertEqual(rc_all, 0)
        data_all = json.loads(out_all.read_text(encoding="utf-8"))
        self.assertTrue(data_all["allow_tp_drones"])

        cfg_fb = build_full_base_config(
            self.base_config, [2], [2], [2], power_levels=[3], dorm_levels=[1, 1, 1, 1]
        )
        cfg_fb["economics"]["allow_tp_drones"] = False
        from src.evaluator import compute_drone_value
        dval = compute_drone_value(cfg_fb, focus="gold")
        ev = optimize_cyclic_three_shifts(self.owned_ops, cfg_fb, shift_hours=12.0, focus="gold", drone_lmd_value=dval)
        rep = gui_app.build_cyclic_text_report(
            "test", len(self.owned_ops), ev, cfg_fb, focus="gold", drone_lmd_value=dval
        )
        self.assertIn("factories_only", rep)


if __name__ == "__main__":
    unittest.main()
