"""Stage 0 unit tests: full-base skill parsers, Power validation, BaseTokens & exact simulator."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.evaluator import evaluate_full_shift
from src.layout import build_full_base_config, validate_base_power
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills
from src.skills import (
    parse_control_skill,
    parse_dorm_skill,
    parse_office_skill,
    parse_power_skill,
    parse_reception_skill,
)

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
            )
    raise KeyError(name)


class FullBaseStage0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cls.base_config = json.load(f)
        cls.db = load_operator_db(DB_PATH)
        cls.cfg_252 = build_full_base_config(
            cls.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2, 1],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
            office_level=3,
            reception_level=3,
            workshop_level=3,
            training_level=3,
        )
        cls.cfg_243 = build_full_base_config(
            cls.base_config,
            tp_levels=[3, 3],
            gold_levels=[3, 3],
            exp_levels=[3, 3],
            power_levels=[3, 3, 3],
            dorm_levels=[5, 5, 5, 5],
            office_level=3,
            reception_level=3,
            workshop_level=3,
            training_level=3,
        )

    def test_power_budget_validation(self) -> None:
        # 2-5-2 Max Right: 2x270 = 540 supply; TP(120)+Gold(70)+EXP(120)+Right(190)+Dorms(40) = 540
        p252 = validate_base_power(self.cfg_252)
        self.assertEqual(p252["power_supply"], 540)
        self.assertEqual(p252["power_used"], 540)
        self.assertEqual(p252["power_surplus"], 0)
        self.assertTrue(p252["is_valid"])

        # 2-4-3 All Max: 3x270 = 810 supply; TP(120)+Fac(240)+Right(190)+Dorms(260) = 810
        p243 = validate_base_power(self.cfg_243)
        self.assertEqual(p243["power_supply"], 810)
        self.assertEqual(p243["power_used"], 810)
        self.assertTrue(p243["is_valid"])

        # Over-budget 2-5-2 with a Lv.2 dorm -> invalid (-10)
        cfg_over = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[2, 2, 1],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[2, 1, 1, 1],
        )
        self.assertFalse(cfg_over["power"]["is_valid"])
        self.assertEqual(cfg_over["power"]["power_surplus"], -10)

    def test_all_operator_skills_parse_cleanly(self) -> None:
        counts = {"CONTROL": 0, "POWER": 0, "HIRE": 0, "MEETING": 0, "DORMITORY": 0}
        for _cid, op in self.db.items():
            rarity = int(op["rarity"])
            max_e = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
            for sk in resolve_active_skills(op["base_skills"], elite=max_e, level=30):
                if sk.room_type == "CONTROL":
                    parse_control_skill(sk)
                elif sk.room_type == "POWER":
                    parse_power_skill(sk)
                elif sk.room_type == "HIRE":
                    parse_office_skill(sk)
                elif sk.room_type == "MEETING":
                    parse_reception_skill(sk)
                elif sk.room_type == "DORMITORY":
                    parse_dorm_skill(sk)
                else:
                    continue
                counts[sk.room_type] += 1
        for rt, cnt in counts.items():
            self.assertGreater(cnt, 20, f"Expected >20 parsed skills for {rt}, got {cnt}")

    def test_gnosis_karlan_degenbrecher_reignfrost(self) -> None:
        gnosis = _make_op(self.db, "Gnosis")
        reignfrost = _make_op(self.db, "SilverAsh the Reignfrost")
        silverash = _make_op(self.db, "SilverAsh")
        cliffheart = _make_op(self.db, "Cliffheart")
        degen = _make_op(self.db, "Degenbrecher")

        assignments = {
            "control": (gnosis, reignfrost),
            "tp_1": (silverash, cliffheart, degen),
        }
        ev = evaluate_full_shift(assignments, self.cfg_252)
        tp1 = ev.rooms["tp_1"]
        # Base limits: SA(+4), CH(+4), Degen(-6); Gnosis gives each Kjerag +6 limit & -15% eff:
        # SA limit = +10, CH limit = +10, Degen limit = 0 -> total pos = 20 -> Degen variable3 = +100%
        # Eff: (20-15) + (15-15) + (25-15) + 100 (Champion's Bearing) + 10 (Reignfrost 3-Kjerag) = 125%
        self.assertEqual(tp1.effective_order_limit, 10 + 20)
        self.assertAlmostEqual(tp1.efficiency_pct, 125.0)
        # Gnosis CC recovery: base(2 ops) = 0.90 - 0.05*2 Kjerag = 0.80/hr
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[0], 0.80)

    def test_automation_robots_alanna_pudding_and_justice_knight(self) -> None:
        eunectes = _make_op(self.db, "Eunectes")
        pudding = _make_op(self.db, "Pudding")
        lancet = _make_op(self.db, "Lancet-2")
        jnight = _make_op(self.db, "'Justice Knight'")
        weedy = _make_op(self.db, "Weedy")
        alanna = _make_op(self.db, "Alanna")
        wild_mane = _make_op(self.db, "Wild Mane")
        castle = _make_op(self.db, "Castle-3")

        # 2-4-3 has 3 Power Plants; Eunectes CC + Lancet-2 Power => +2 effective Power Plants = 5
        assignments = {
            "control": (eunectes, pudding),
            "power_1": (lancet,),
            "power_2": (jnight,),
            "power_3": (castle,),
            "fac_1": (weedy, castle),  # Automation overrides Castle-3
            "fac_2": (alanna, wild_mane),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243)
        self.assertEqual(ev.tokens.effective_power_plants, 5)
        self.assertEqual(ev.tokens.power_operation_platforms, 3)
        self.assertEqual(ev.tokens.cc_global_fac_eff, 2.0)  # Pudding Overclock (>=2 robots)
        # Weedy: 15% * 5 = 75% + 2% (Pudding) = 77%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 77.0)
        # Alanna (3*10%=30%) + Wild Mane (25% Pinus) + Justice Knight (+5%) + Pudding (+2%) = 62%
        self.assertAlmostEqual(ev.rooms["fac_2"].efficiency_pct, 62.0)
        # 3 power plants -> base 30/hr * (1 + 30%/100) = 39/hr
        self.assertAlmostEqual(ev.drone_rate_per_hour, 39.0)

    def test_greyy_alt_power_count(self) -> None:
        greyy_alt = _make_op(self.db, "Greyy the Lightningbearer")
        weedy = _make_op(self.db, "Weedy")
        # 2 Power Plants in 2-5-2, no bots in other power plant -> Greyy Alter gives +1 => 3 effective PP
        ev = evaluate_full_shift({"power_1": (greyy_alt,), "fac_1": (weedy,)}, self.cfg_252)
        self.assertEqual(ev.tokens.effective_power_plants, 3)
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 45.0)

    def test_perception_information_chain(self) -> None:
        whisperain = _make_op(self.db, "Whisperain")
        iris = _make_op(self.db, "Iris")
        czerny = _make_op(self.db, "Czerny")
        rosmontis = _make_op(self.db, "Rosmontis")
        ebenholz = _make_op(self.db, "Ebenholz")

        # cfg_243 has 4x Lv.5 dorms (total_dorm_levels=20), Lv.3 office (2 extra slots)
        # Dorm ops: Iris + Czerny = 2
        # PI = Whisperain(20) + Iris(5) + Czerny(20) + Rosmontis(2) + Ebenholz(2) = 49
        assignments = {
            "office": (whisperain,),
            "dorm_1": (iris, czerny),
            "fac_3": (rosmontis,),
            "tp_1": (ebenholz,),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243)
        self.assertEqual(ev.tokens.perception_info, 49)
        self.assertAlmostEqual(ev.rooms["fac_3"].efficiency_pct, 49.0)
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 24.0)  # 49 // 2

    def test_worldly_plight_chain(self) -> None:
        chongyue = _make_op(self.db, "Chongyue")
        mulberry = _make_op(self.db, "Mulberry")
        shu = _make_op(self.db, "Shu")
        jieyun = _make_op(self.db, "Jieyun")
        mr_nothing = _make_op(self.db, "Mr. Nothing")
        wind_chimes = _make_op(self.db, "Wind Chimes")
        filler = _make_op(self.db, "12F", elite=0)

        # Over 0.001h (Ling/Chongyue start fresh):
        # Sui non-dorm: Chongyue + Shu = 2 -> Chongyue WP = 10
        # Mulberry Lv.3 office (2 extra slots) -> WP += 20
        # Mr. Nothing in TP (1 op in dorm) -> WP += 1
        # Total WP = 31
        assignments = {
            "control": (chongyue,),
            "office": (mulberry,),
            "dorm_1": (filler,),
            "fac_1": (shu,),
            "fac_2": (jieyun,),
            "tp_1": (mr_nothing, wind_chimes),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243, duration_hours=12.0)
        self.assertEqual(ev.tokens.worldly_plight, 31)
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 10.0)  # 31 // 3
        self.assertAlmostEqual(ev.rooms["fac_2"].efficiency_pct, 12.0)  # (31 // 5) * 2
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 31.0)
        # Chongyue Solitary Light: -(0.05 + 0.05*(31//20)) = -0.10 to other rooms
        # Wind Chimes E2: -0.10 - 0.02*(31//10) = -0.16 room drain
        # TP 2-op base drain 0.95 - 0.10 (Chongyue) - 0.16 (Wind Chimes) = 0.69
        self.assertAlmostEqual(ev.rooms["tp_1"].max_drain_per_hour, 0.69)

    def test_cc_non_stacking_globals_and_faction_buffs(self) -> None:
        amiya = _make_op(self.db, "Amiya")
        swire = _make_op(self.db, "Swire")
        hoshiguma2 = _make_op(self.db, "Hoshiguma the Breacher")
        kaltsit = _make_op(self.db, "Kal'tsit")
        flametail = _make_op(self.db, "Flametail")
        wild_mane = _make_op(self.db, "Wild Mane")
        shamare = _make_op(self.db, "Shamare")
        filler = _make_op(self.db, "12F", elite=0)

        # Amiya + Swire => non-stacking +7% TP (even on top of Shamare's Whispers!)
        # Hoshiguma the Breacher + Swire (both LGD) => +3% Factory (beats Kal'tsit +2%)
        # Flametail => +10% EXP / -10% Gold for Pinus Sylvestris (Wild Mane)
        assignments = {
            "control": (amiya, swire, hoshiguma2, kaltsit, flametail),
            "tp_1": (shamare, filler),
            "fac_1": (wild_mane,),  # Gold
            "fac_4": (filler,),     # EXP
        }
        ev = evaluate_full_shift(assignments, self.cfg_252)
        self.assertAlmostEqual(ev.tokens.cc_global_tp_eff, 7.0)
        self.assertAlmostEqual(ev.tokens.cc_global_fac_eff, 3.0)
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 52.0)  # 45% (Whispers) + 7% (CC)
        # Wild Mane Gold: 25% - 10% (Flametail) + 3% (LGD CC) = 18%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 18.0)
        self.assertAlmostEqual(ev.rooms["fac_4"].efficiency_pct, 3.0)

    def test_rainbow_six_cc_immortality_and_dorm_recovery(self) -> None:
        ash = _make_op(self.db, "Ash")
        blitz = _make_op(self.db, "Blitz")
        frost = _make_op(self.db, "Frost")
        tachanka = _make_op(self.db, "Tachanka")
        ela = _make_op(self.db, "Ela")
        iana = _make_op(self.db, "Iana")
        fiammetta = _make_op(self.db, "Fiammetta")
        nightingale = _make_op(self.db, "Nightingale")

        # 5 R6 ops in CC: base = 0.75, R6 rec = 5*0.05*5 = 1.25 -> net drain clamped at 0.0 (immortal)
        # Ash Intel Reserve = 5 -> Iana clue speed = 5% + 5*5% = 30%
        assignments = {
            "control": (ash, blitz, frost, tachanka, ela),
            "reception": (iana,),
            "dorm_1": (fiammetta, nightingale),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243)
        self.assertEqual(ev.max_cc_drain_per_hour, 0.0)
        self.assertEqual(ev.tokens.intelligence_reserve, 5)
        self.assertAlmostEqual(ev.rooms["reception"].efficiency_pct, 30.0)
        # Fiammetta excludes Nightingale's all-dorm +0.15/hr -> 3.5 + 2.0 = 5.5/hr (stored as -5.5)
        self.assertAlmostEqual(ev.rooms["dorm_1"].drains_per_hour[0], -5.5)
        self.assertEqual(ev.rooms["dorm_1"].product, "SWAP")

    def test_facility_level_scalers_archetto_narantuya_vigil_mitm(self) -> None:
        archetto = _make_op(self.db, "Archetto")
        narantuya = _make_op(self.db, "Narantuya")
        vigil = _make_op(self.db, "Vigil")
        mitm = _make_op(self.db, "Mitm")

        # cfg_243: total_dorm_levels=20, reception_level=3
        assignments = {
            "tp_1": (archetto, vigil, mitm),
            "fac_1": (narantuya,),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243)
        # Archetto (2*20=40%) + Vigil (25+15=40%) + Mitm (15+15=30%) = 110%
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 110.0)
        # Narantuya (1*20=20%)
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 20.0)


if __name__ == "__main__":
    unittest.main()
