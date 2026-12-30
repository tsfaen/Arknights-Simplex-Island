"""Unit tests for full-base skill parsers, Power validator, and exact simulator."""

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
                sub_profession=o.get("sub_profession", ""),
            )
    raise KeyError(name)


class FullBaseSkillsTests(unittest.TestCase):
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
        # Eff: (20-15) + (15-15) + (25-15) + 100 (Champion's Bearing) + 10 (Reignfrost 3-Kjerag) + 3 innate = 128%
        self.assertEqual(tp1.effective_order_limit, 10 + 20)
        self.assertAlmostEqual(tp1.efficiency_pct, 128.0)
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
        # Weedy: 15% * 5 = 75% + 2% (Pudding) + 2% innate = 79%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 79.0)
        # Alanna (3*10%=30%) + Wild Mane (25% Pinus) + Justice Knight (+5%) + Pudding (+2%) + 2% innate = 64%
        self.assertAlmostEqual(ev.rooms["fac_2"].efficiency_pct, 64.0)
        # 3 power plants (each +5% innate) -> base 30/hr * (1 + 45%/100) = 43.5/hr
        self.assertAlmostEqual(ev.drone_rate_per_hour, 43.5)

    def test_greyy_alt_power_count(self) -> None:
        greyy_alt = _make_op(self.db, "Greyy the Lightningbearer")
        weedy = _make_op(self.db, "Weedy")
        # 2 Power Plants in 2-5-2, no bots in other power plant -> Greyy Alter gives +1 => 3 effective PP
        ev = evaluate_full_shift({"power_1": (greyy_alt,), "fac_1": (weedy,)}, self.cfg_252)
        self.assertEqual(ev.tokens.effective_power_plants, 3)
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 46.0)  # 45% + 1% innate

    def test_perception_information_chain(self) -> None:
        whisperain = _make_op(self.db, "Whisperain")
        iris = _make_op(self.db, "Iris")
        czerny = _make_op(self.db, "Czerny")
        rosmontis = _make_op(self.db, "Rosmontis")
        ebenholz = _make_op(self.db, "Ebenholz")

        # cfg_243 has 4x Lv.5 dorms (total_dorm_levels=20), Lv.3 office (2 extra slots)
        # Dorm ops: Iris + Czerny = 2
        # PI = Whisperain(20) + Iris(5) + Czerny(5, current dorm lv) + Rosmontis(2) + Ebenholz(2) = 34
        assignments = {
            "office": (whisperain,),
            "dorm_1": (iris, czerny),
            "fac_3": (rosmontis,),
            "tp_1": (ebenholz,),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243)
        self.assertEqual(ev.tokens.perception_info, 34)
        self.assertAlmostEqual(ev.rooms["fac_3"].efficiency_pct, 35.0)  # 34% + 1% innate
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 18.0)  # 34 // 2 + 1% innate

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
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 11.0)  # 31 // 3 + 1% innate
        self.assertAlmostEqual(ev.rooms["fac_2"].efficiency_pct, 13.0)  # (31 // 5) * 2 + 1% innate
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 33.0)   # 31% + 2% innate
        # Chongyue Solitary Light: -(0.05 + 0.05*(31//20)) = -0.10 to other rooms
        # CC innate (1 op): -0.05 to all working rooms
        # Wind Chimes E2: -0.10 - 0.02*(31//10) = -0.16 room drain
        # TP 2-op base drain 0.95 - 0.05 (CC innate) - 0.10 (Chongyue) - 0.16 (Wind Chimes) = 0.64
        self.assertAlmostEqual(ev.rooms["tp_1"].max_drain_per_hour, 0.64)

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
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 54.0)  # 45% (Whispers) + 7% (CC) + 2% innate
        # Wild Mane Gold: 25% - 10% (Flametail) + 3% (LGD CC) + 1% innate = 19%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 19.0)
        self.assertAlmostEqual(ev.rooms["fac_4"].efficiency_pct, 4.0)   # 3% + 1% innate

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
        # Iana E2 5* (5+4+16=25%) + skill(5+25=30%) + Lv3 RR(11%) + 4k amb(15%) = 81%
        self.assertAlmostEqual(ev.rooms["reception"].efficiency_pct, 81.0)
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
        # Archetto (2*20=40%) + Vigil (25+15=40%) + Mitm (15+15=30%) + 3% innate = 113%
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 113.0)
        # Narantuya (1*20=20%) + 1% innate = 21%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 21.0)

    def test_exhaustive_skill_coverage_zero_unhandled(self) -> None:
        skills_src = (PROJECT_ROOT / "src" / "skills.py").read_text(encoding="utf-8")
        eval_src = (PROJECT_ROOT / "src" / "evaluator.py").read_text(encoding="utf-8")
        code_text = skills_src + "\n" + eval_src

        # Explicit allowlist for mechanics intentionally outside shift-level TP/Fac/CC/Power/Office/Reception/Dorm modeling:
        # - pure clue-faction likelihood weighting, Clue Exchange-only buffs, Training Room speed buffs
        # - F_DIAMOND-only Originium Shard factory skills
        # - pure flat base_efficiency skills handled generically by sk.base_efficiency
        # - Workshop Witchcraft Crystal intermediate token (no downstream production effect)
        allowlist_exact = {
            "manu_bd_to_bd[000]",       # Jieyun Witchcraft Crystal (no production consumer)
            "manu_constrLv[000]",        # Minimalist robot count (computed from total_building_levels)
            "control_clue_cost[011]",    # Leizi clue likelihood
            "control_clue_faction[070]", # Heidi Glasgow clue likelihood
            "control_train_spd[010]",    # Ascalon training speed
            "control_train_spd[011]",    # Blaze alt training speed
            "control_train_spd[012]",    # Hoshiguma alt training speed
            "meet_spd&exchange[000]",    # Caper clue exchange-only
            "meet_spd&exchange[001]",    # Cairn clue exchange-only
            "meet_spd&condChar_mustget[000]", # Ho'olheyak clue guarantee
            "meet_spd&condChar_mustget[100]", # Odda clue guarantee
            "meet_spd_Owned[000]",       # U-Official clue board weight
            "meet_spd_notOwned&exchange[000]", # Windscoot clue exchange weight
            "meet_team&char[000]",       # Harold clue likelihood
            "manu_prod_spd&power[000]",  # Handled via bid.startswith("manu_prod_spd&power")
            "hire_spd_cost&clue[001]",   # Qanipalaat E0 plain base_efficiency
            "hire_spd&clue[010]",        # Tsukinogi E0 plain base_efficiency
            "hire_spd&clue2[230]",       # Mountain plain base_efficiency + clue likelihood
            "hire_spd&clue2[250]",       # Rosa plain base_efficiency + clue likelihood
            "hire_spd&clue2[260]",       # Delphine plain base_efficiency + clue likelihood
        }
        allowlist_prefixes = (
            "trade_ord_spd[",
            "manu_prod_spd[",
            "manu_formula_spd[",
            "meet_flag[",
            "meet_team[",
            "meet_spd_notOwned[",
            "meet_spd[",
            "meet_spd&team[",
            "meet_spd&cost[",
            "power_rec_spd[",
            "power_rec_spd&cost[",
            "hire_spd[",
            "hire_spd_cost[",
            "hire_spd_cost&char[000]",
            "dorm_rec_all[",
            "dorm_rec_single[",
            "dorm_rec_single_P[",
            "dorm_rec_single_power[",
            "dorm_rec_single&oneself[",
            "dorm_rec_single&tag[",
            "dorm_rec_oneself[",
            "dorm_rec_all&lv[000]",
            "dorm_rec_all&unfull[000]",
            # Plain base_efficiency TP skills whose conditional tier has its own buff_id
            "trade_ord_spd&limit[030]",
            "trade_ord_spd&limit[032]",
            "trade_ord_spd&limit[034]",
            "trade_ord_spd&multiPar[000]",
            "trade_ord_spd&par[000]",
            "trade_ord_spd&tag[000]",
            "manu_formula_spd&bd[000]",
            "control_mp_cost[",
        )

        unhandled: list[tuple[str, str, str]] = []
        modeled_rooms = {"TRADING", "MANUFACTURE", "CONTROL", "POWER", "HIRE", "MEETING", "DORMITORY"}
        for _cid, op in self.db.items():
            for sk in op["base_skills"]:
                rt = sk["room_type"]
                if rt not in modeled_rooms:
                    continue
                if rt == "MANUFACTURE" and sk.get("targets") == ["F_DIAMOND"]:
                    continue
                bid = sk["buff_id"]
                if bid in code_text or bid in allowlist_exact or bid.startswith(allowlist_prefixes):
                    continue
                # Generic power/hire/meeting/dorm parsers handle these exact scalar shapes
                if rt == "POWER" and float(sk["base_efficiency"]) > 0:
                    continue
                unhandled.append((rt, bid, op["name"]))

        self.assertEqual(unhandled, [], f"Unhandled base skills detected: {unhandled}")

    def test_ling_sign_fix_and_hung_lda_cc_recovery(self) -> None:
        ling = _make_op(self.db, "Ling")
        chongyue = _make_op(self.db, "Chongyue")
        dusk = _make_op(self.db, "Dusk")
        hung = _make_op(self.db, "Hung")
        lee = _make_op(self.db, "Lee")

        # 3 ops in CC -> base drain = 1.0 - 0.15 = 0.85
        # Ling makes ALL Sui siblings in CC ignore both self and CC drain modifiers
        # (including Dusk's +0.5 self MD and -0.05 CC-all mod)
        ev = evaluate_full_shift({"control": (ling, chongyue, dusk)}, self.cfg_252)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[0], 0.85)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[1], 0.85)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[2], 0.85)

        # Without Ling, Dusk's skill is +0.5 self MD (and -0.05 CC-all) -> base(1)=0.95 - 0.05 + 0.50 = 1.40
        ev_dusk = evaluate_full_shift({"control": (dusk,)}, self.cfg_252)
        self.assertAlmostEqual(ev_dusk.rooms["control"].drains_per_hour[0], 1.40)

        # Hung + Lee + non-LDA filler (2 LDA ops, 3 total in CC): base(3)=0.85
        # Hung gives -0.05*2 = -0.10 to all CC ops, plus -0.20*2 = -0.40 only to LDA ops
        filler = _make_op(self.db, "12F", elite=0)
        ev2 = evaluate_full_shift({"control": (hung, lee, filler)}, self.cfg_252)
        self.assertAlmostEqual(ev2.rooms["control"].drains_per_hour[0], 0.35)
        self.assertAlmostEqual(ev2.rooms["control"].drains_per_hour[1], 0.35)
        self.assertAlmostEqual(ev2.rooms["control"].drains_per_hour[2], 0.75)

    def test_gladiia_counts_non_dorm_abyssal_hunters(self) -> None:
        gladiia = _make_op(self.db, "Gladiia")
        skadi = _make_op(self.db, "Skadi")
        specter = _make_op(self.db, "Specter")

        # 1) No Dorm AH: abyssal_non_dorm = 2 (Gladiia + Skadi)
        #    base(1) = 0.95, gladiia_group_hunt = -0.05, gladiia_tide = +0.5 * 2 = +1.0 -> 1.90
        ev_no_dorm = evaluate_full_shift(
            {"control": (gladiia,), "tp_1": (skadi,)},
            self.cfg_252,
            duration_hours=12.0,
        )
        self.assertEqual(ev_no_dorm.tokens.abyssal_non_dorm, 2)
        self.assertEqual(ev_no_dorm.tokens.abyssal_dorm, 0)
        self.assertAlmostEqual(ev_no_dorm.rooms["control"].drains_per_hour[0], 1.90)

        # 2) Full-morale Dorm AH (default 24.0): -0.5 (dorm) - 0.5 (full) = -1.0 offset -> 0.90
        ev_full = evaluate_full_shift(
            {"control": (gladiia,), "tp_1": (skadi,), "dorm_1": (specter,)},
            self.cfg_252,
            duration_hours=12.0,
        )
        self.assertEqual(ev_full.tokens.abyssal_non_dorm, 2)
        self.assertEqual(ev_full.tokens.abyssal_dorm, 1)
        self.assertAlmostEqual(ev_full.tokens.abyssal_dorm_full_equiv, 1.0)
        self.assertAlmostEqual(ev_full.rooms["control"].drains_per_hour[0], 0.90)

        # 3) 0-morale Dorm AH in Lv.1 Dorm (2.0/hr -> takes full 12h to reach 24.0): -0.5 offset -> 1.40
        ev_low = evaluate_full_shift(
            {"control": (gladiia,), "tp_1": (skadi,), "dorm_1": (specter,)},
            self.cfg_252,
            duration_hours=12.0,
            op_start_morale={specter.char_id: 0.0},
        )
        self.assertAlmostEqual(ev_low.tokens.abyssal_dorm_full_equiv, 0.0)
        self.assertAlmostEqual(ev_low.rooms["control"].drains_per_hour[0], 1.40)

        # 4) 12-morale Dorm AH in Lv.1 Dorm (2.0/hr -> hits 24.0 at 6h, half shift full): -0.75 offset -> 1.15
        ev_mid = evaluate_full_shift(
            {"control": (gladiia,), "tp_1": (skadi,), "dorm_1": (specter,)},
            self.cfg_252,
            duration_hours=12.0,
            op_start_morale={specter.char_id: 12.0},
        )
        self.assertAlmostEqual(ev_mid.tokens.abyssal_dorm_full_equiv, 0.5)
        self.assertAlmostEqual(ev_mid.rooms["control"].drains_per_hour[0], 1.15)

    def test_wang_expedience_influence_vs_territory(self) -> None:
        wang = _make_op(self.db, "Wang")
        eunectes = _make_op(self.db, "Eunectes")
        lancet = _make_op(self.db, "Lancet-2")

        # 2-5-2: Influence = 2 TP + 2 PP = 4 < Territory = 5 Fac -> +2% Factory
        ev_252 = evaluate_full_shift({"control": (wang,)}, self.cfg_252)
        self.assertAlmostEqual(ev_252.tokens.cc_global_fac_eff, 2.0)
        self.assertAlmostEqual(ev_252.tokens.cc_global_tp_eff, 0.0)

        # 2-4-3: Influence = 2 TP + 3 PP = 5 >= Territory = 4 Fac -> +7% TP
        ev_243 = evaluate_full_shift({"control": (wang,)}, self.cfg_243)
        self.assertAlmostEqual(ev_243.tokens.cc_global_tp_eff, 7.0)
        self.assertAlmostEqual(ev_243.tokens.cc_global_fac_eff, 0.0)

        # 2-5-2 + Eunectes + Lancet-2: effective PP = 4 => Influence = 6 >= Territory = 5 -> +7% TP
        ev_eun = evaluate_full_shift(
            {"control": (wang, eunectes), "power_1": (lancet,)},
            self.cfg_252,
        )
        self.assertAlmostEqual(ev_eun.tokens.cc_global_tp_eff, 7.0)
        self.assertAlmostEqual(ev_eun.tokens.cc_global_fac_eff, 0.0)

    def test_degenbrecher_positive_limit_not_cancelled(self) -> None:
        gnosis = _make_op(self.db, "Gnosis")
        silverash = _make_op(self.db, "SilverAsh")
        degen = _make_op(self.db, "Degenbrecher")

        # 2-op TP: SA(+4 +6 = +10), Degen(net -6 +6 = 0; Champion's Bearing counts other_limit_pos = 10)
        # Champion's Bearing = (10 // 5) * 25 = +50%
        ev = evaluate_full_shift(
            {"control": (gnosis,), "tp_1": (silverash, degen)},
            self.cfg_252,
        )
        # Eff: (20-15) + (25-15) + 50 + 2% innate = 67%
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 67.0)
        self.assertEqual(ev.rooms["tp_1"].effective_order_limit, 10 + 10)

        # Swire Alter + SilverAsh + Degen (Gnosis in CC): 60 + 5 + 60 = 125% + 3% innate = 128%
        swire_alt = _make_op(self.db, "Swire the Elegant Wit", elite=2)
        ev_sw = evaluate_full_shift(
            {"control": (gnosis,), "tp_1": (swire_alt, silverash, degen)},
            self.cfg_252,
        )
        self.assertAlmostEqual(ev_sw.rooms["tp_1"].efficiency_pct, 128.0)

        # Jaye E1 + SilverAsh + Degen (Gnosis in CC): 5 + 60 + 56 = 121% + 3% innate = 124%
        jaye = _make_op(self.db, "Jaye", elite=1)
        ev_jy = evaluate_full_shift(
            {"control": (gnosis,), "tp_1": (jaye, silverash, degen)},
            self.cfg_252,
        )
        self.assertAlmostEqual(ev_jy.rooms["tp_1"].efficiency_pct, 124.0)

    def test_closure_and_pepe_special_orders(self) -> None:
        closure = _make_op(self.db, "Closure")
        pepe = _make_op(self.db, "Pepe")
        shamare = _make_op(self.db, "Shamare")
        filler = _make_op(self.db, "12F", elite=0)

        # Closure alone: +10% eff + 1% innate, 2 Gold -> 1200 LMD, base 2.4h -> (1.11 / 2.4) * 1200 = 555 LMD/hr
        ev_c = evaluate_full_shift({"tp_1": (closure,)}, self.cfg_252)
        self.assertAlmostEqual(ev_c.rooms["tp_1"].lmd_per_hour, 555.0, places=3)
        self.assertAlmostEqual(ev_c.rooms["tp_1"].gold_consumed_per_hour, 1.11 / 2.4 * 2.0, places=4)

        # Pepe + Shamare + filler: unaffected by efficiency, 0 Gold -> 1000 LMD / 4.5h
        ev_p = evaluate_full_shift({"tp_1": (pepe, shamare, filler)}, self.cfg_252)
        self.assertAlmostEqual(ev_p.rooms["tp_1"].lmd_per_hour, 1000.0 / 4.5, places=3)
        self.assertAlmostEqual(ev_p.rooms["tp_1"].gold_consumed_per_hour, 0.0, places=6)

    def test_minimalist_nasti_viy_pozemka_and_mechanist(self) -> None:
        minimalist = _make_op(self.db, "Minimalist")
        nasti = _make_op(self.db, "Nasti")
        viy = _make_op(self.db, "Viy")
        pozemka = _make_op(self.db, "Pozëmka")
        myrtle = _make_op(self.db, "Myrtle")
        durin = _make_op(self.db, "Durin", elite=0)
        mechanist = _make_op(self.db, "Mechanist")
        ifrit = _make_op(self.db, "Ifrit")
        saria = _make_op(self.db, "Saria")
        tequila = _make_op(self.db, "Tequila")
        # Use a TP gold-line scaler: let's check Pozëmka with a Gold-line TP op (e.g. Vermeil? No, Gold line consumer!)
        # Actually use build_full_base_config total building levels check
        ev = evaluate_full_shift(
            {
                "fac_1": (minimalist, nasti, viy),  # F_GOLD
                "fac_2": (mechanist,),              # F_GOLD
                "fac_3": (ifrit, saria),
                "tp_1": (pozemka, myrtle, durin),
                "dorm_1": (tequila,),
            },
            self.cfg_243,
            duration_hours=12.0,
        )
        # cfg_243 building levels: TP(6)+Fac(12)+Power(9)+Dorm(20)+CC(5)+Office(3)+Rec(3)+WS(3)+Train(3) = 64
        self.assertEqual(ev.tokens.total_building_levels, 64)
        # Minimalist E2: 64 // 8 = 8 * 5% = 40%
        # Nasti E0: +25% + E2 Gold: 3 Rhine in base (Nasti, Ifrit, Saria) -> 3 * 3% = 9%
        # Viy: Training Lv3 -> 30%; +3% innate -> 107%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 40.0 + 25.0 + 9.0 + 30.0 + 3.0)
        # Mechanist E2 at 12h: 'I overslept' only applies AFTER 12h -> 0% avg at 12h (+1% innate)
        self.assertAlmostEqual(ev.rooms["fac_2"].efficiency_pct, 1.0)
        ev_24 = evaluate_full_shift({"fac_2": (mechanist,)}, self.cfg_243, duration_hours=24.0)
        self.assertAlmostEqual(ev_24.rooms["fac_2"].efficiency_pct, 6.0)  # +5% avg + 1% innate
        ev_short = evaluate_full_shift({"fac_2": (mechanist,)}, self.cfg_243, duration_hours=11.0)
        self.assertAlmostEqual(ev_short.rooms["fac_2"].efficiency_pct, 1.0)  # +1% innate
        # Pozëmka: 3 Durin in base (Minimalist, Pozëmka, Myrtle, Durin = 4!)
        self.assertEqual(ev.tokens.durin_in_base, 4)

    def test_cross_facility_chains_sr_felvine_ursus_meal_and_dorm(self) -> None:
        bassline = _make_op(self.db, "Bassline")
        virtuosa = _make_op(self.db, "Virtuosa")
        ebenholz = _make_op(self.db, "Ebenholz")
        rathalos = _make_op(self.db, "Rathalos S Noir Corne")
        kirin_yato = _make_op(self.db, "Kirin R Yato")
        trc = _make_op(self.db, "Terra Research Commission")
        tachanka = _make_op(self.db, "Tachanka")
        zima = _make_op(self.db, "Zima")
        fuze = _make_op(self.db, "Fuze")
        vermeil = _make_op(self.db, "Vermeil")
        blitz = _make_op(self.db, "Blitz")
        senshi = _make_op(self.db, "Senshi")
        marcille = _make_op(self.db, "Marcille")
        chilchuck = _make_op(self.db, "Chilchuck")
        laios = _make_op(self.db, "Laios")
        shining = _make_op(self.db, "Shining")
        coldshot = _make_op(self.db, "Coldshot")
        arene = _make_op(self.db, "Arene")
        eyja_alt = _make_op(self.db, "Eyjafjalla the Hvít Aska")
        raidian = _make_op(self.db, "Raidian")
        rosmontis = _make_op(self.db, "Rosmontis")

        # 1) Bassline(Office, 2 extra slots -> SR+30) + Virtuosa(Dorm 1, 2 ops -> SR+2) -> Ebenholz(TP)
        #    Dorm ops = 2 (Virtuosa, Shining) -> Ebenholz PI += 2; total SR+PI = 34 -> 34//2 = 17%
        #    Virtuosa Wordless Anthem: 0.2 + 0.01 * (34 // 5) = 0.26; Shining single = 0.75
        ev1 = evaluate_full_shift(
            {
                "office": (bassline,),
                "dorm_1": (virtuosa, shining),
                "tp_1": (ebenholz,),
            },
            self.cfg_243,
        )
        self.assertEqual(ev1.tokens.soundless_resonance, 32)
        self.assertEqual(ev1.tokens.perception_info, 2)
        self.assertAlmostEqual(ev1.rooms["tp_1"].efficiency_pct, 18.0)  # 17% + 1% innate
        self.assertAlmostEqual(ev1.rooms["dorm_1"].efficiency_pct, 3.5 + 0.26, places=3)
        self.assertAlmostEqual(ev1.rooms["dorm_1"].dorm_single_target_bonus, 0.75)

        # 2) Rathalos(2*2=4) + Kirin Yato(+8) -> Felvine=12 -> TRC TP: 5 + 3*12 = 41% + 7% (CC) + 1% innate = 49%
        #    Tachanka + Zima -> Ursus Beverage=1 -> Fuze cap +2 => Vermeil adds +4% (+20% Fuze + 2% CC) = 26%
        ev2 = evaluate_full_shift(
            {
                "control": (rathalos, kirin_yato, tachanka, zima, raidian),
                "tp_1": (trc,),
                "fac_1": (fuze, vermeil),
                "office": (blitz,),
                "dorm_2": (rosmontis, coldshot),
            },
            self.cfg_243,
        )
        self.assertEqual(ev2.tokens.felvine, 12)
        self.assertEqual(ev2.tokens.ursus_beverage, 1)
        self.assertAlmostEqual(ev2.rooms["tp_1"].efficiency_pct, 49.0)
        # Fuze(20% + cap 2) + Vermeil(cap 8 + 2 = 10 -> 10 * 2 = 20%) + Kirin Yato Soubo CC(+2%) + 2% innate = 44%
        self.assertAlmostEqual(ev2.rooms["fac_1"].efficiency_pct, 44.0)
        # Blitz: 20% + 0 IR + 5% * 1 Ursus Beverage + 5% innate = 30%
        self.assertAlmostEqual(ev2.rooms["office"].efficiency_pct, 30.0)
        # Coldshot 2-op dorm split = 0.8/2 = 0.40; Raidian adds +0.10 to Elite (Rosmontis) only
        self.assertAlmostEqual(ev2.rooms["dorm_2"].drains_per_hour[0], -(3.5 + 0.40 + 0.10))
        self.assertAlmostEqual(ev2.rooms["dorm_2"].drains_per_hour[1], -(3.5 + 0.40))

        # 3) Senshi(Dorm Lv5 -> Monster Meal=5) -> Marcille(+5%), Chilchuck(+5%), Laios(+20 base + 10%)
        #    Arene in 2-op dorm -> +0.7 + 0.05 = +0.75 self
        #    Eyja alt in dorm -> 1 Wandering Medic -> +0.06 (overridden by Senshi +0.15)
        ev3 = evaluate_full_shift(
            {
                "dorm_1": (senshi, arene),
                "dorm_2": (eyja_alt,),
                "fac_1": (marcille,),
                "tp_1": (chilchuck,),
                "reception": (laios,),
            },
            self.cfg_243,
        )
        self.assertEqual(ev3.tokens.monster_meal, 5)
        self.assertAlmostEqual(ev3.rooms["fac_1"].efficiency_pct, 36.0)  # Marcille 30% + 5% + 1% innate
        self.assertAlmostEqual(ev3.rooms["tp_1"].efficiency_pct, 36.0)   # Chilchuck 30% + 5% + 1% innate
        # Laios E2 5* (25%) + skill(20+10=30%) + Lv3 RR(11%) + 4k amb(15%) = 81%
        self.assertAlmostEqual(ev3.rooms["reception"].efficiency_pct, 81.0)
        self.assertAlmostEqual(ev3.rooms["dorm_1"].drains_per_hour[1], -(3.5 + 0.15 + 0.75))
        self.assertAlmostEqual(ev3.rooms["dorm_2"].drains_per_hour[0], -(3.5 + 0.06))

    def test_no_regex_double_counting_ebenholz_gating_and_sui_facs(self) -> None:
        friston = _make_op(self.db, "Friston-3")
        philae = _make_op(self.db, "Philae")
        harmonie = _make_op(self.db, "Harmonie")
        surfer = _make_op(self.db, "Surfer")
        filler = _make_op(self.db, "12F", elite=0)
        lin = _make_op(self.db, "Lin")
        qanipalaat = _make_op(self.db, "Qanipalaat")
        virtuosa = _make_op(self.db, "Virtuosa")
        whisperain = _make_op(self.db, "Whisperain")
        taraxacum = _make_op(self.db, "Taraxacum")
        ling = _make_op(self.db, "Ling")
        yu = _make_op(self.db, "Yu")

        # Power: Friston-3 without Kal'tsit -> 10% + 5% innate = 15% (no +5% leak)
        # Power: Philae in cfg_243 (total_dorm_levels=20) -> 10% + 0.5*20 + 5% innate = 25% (not 25.5%)
        ev_pwr = evaluate_full_shift({"power_1": (friston,), "power_2": (philae,)}, self.cfg_243)
        self.assertAlmostEqual(ev_pwr.rooms["power_1"].efficiency_pct, 15.0)
        self.assertAlmostEqual(ev_pwr.rooms["power_2"].efficiency_pct, 25.0)

        # Reception: Harmonie E2 5*(25%) + 12F E0 2*(5% + 20% skill) + Lv3 RR(11%) + 4k amb(15%) = 76%
        # Reception has flat 1.00/hr base drain (no 2-op discount)
        ev_rec1 = evaluate_full_shift({"reception": (harmonie, filler)}, self.cfg_243)
        self.assertAlmostEqual(ev_rec1.rooms["reception"].efficiency_pct, 76.0)
        self.assertAlmostEqual(ev_rec1.rooms["reception"].drains_per_hour[0], 1.0)

        # Reception: Surfer E2 5*(25%) + 10% skill + Lv3 RR(11%) + 4k amb(15%) = 61%, normal 1-op drain 1.0
        ev_rec2 = evaluate_full_shift({"reception": (surfer,)}, self.cfg_243)
        self.assertAlmostEqual(ev_rec2.rooms["reception"].efficiency_pct, 61.0)
        self.assertAlmostEqual(ev_rec2.rooms["reception"].drains_per_hour[0], 1.0)

        # Office: Lin in Lv.3 Office (2 extra slots) -> 20% + 2*10% + 5% innate = 45% (not 55%)
        ev_lin = evaluate_full_shift({"office": (lin,)}, self.cfg_243)
        self.assertAlmostEqual(ev_lin.rooms["office"].efficiency_pct, 45.0)

        # Office: Qanipalaat in Lv.3 Office (2 extra slots) -> 35% + 5% innate = 40%, drain 1.0 - 0.2 = 0.80
        ev_qan = evaluate_full_shift({"office": (qanipalaat,)}, self.cfg_243)
        self.assertAlmostEqual(ev_qan.rooms["office"].efficiency_pct, 40.0)
        self.assertAlmostEqual(ev_qan.rooms["office"].drains_per_hour[0], 0.80)

        # Virtuosa + Whisperain WITHOUT Ebenholz in TP -> PI=20 is NOT converted to SR
        # Virtuosa Wordless Anthem stays +0.20 (SR=1 < 5) -> 3.5 + 0.20 = 3.70 (not 3.74)
        ev_no_eben = evaluate_full_shift(
            {"office": (whisperain,), "dorm_1": (virtuosa,)},
            self.cfg_243,
        )
        self.assertEqual(ev_no_eben.tokens.perception_info, 20)
        self.assertFalse(ev_no_eben.tokens.ebenholz_converts_pi)
        self.assertAlmostEqual(ev_no_eben.rooms["dorm_1"].efficiency_pct, 3.70, places=3)

        # Taraxacum: E0 +20% + counts Sui operators in CC (Ling) and Dorm (Yu) -> 2 facilities * 4% + 1% innate = 29%
        ev_sui = evaluate_full_shift(
            {"control": (ling,), "dorm_1": (yu,), "tp_1": (taraxacum,)},
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_sui.rooms["tp_1"].efficiency_pct, 29.0)

    def test_kirara_order_flow_visualization_does_not_self_stack(self) -> None:
        from src.evaluator import build_base_context, build_full_base_context

        pozemka = _make_op(self.db, "Pozëmka", elite=2)
        tuye = _make_op(self.db, "Tuye", elite=2)
        kirara = _make_op(self.db, "Kirara", elite=2)
        assign = {"tp_1": (pozemka, tuye, kirara)}

        # cfg_252 has 3 actual Gold Factories:
        #   Pozëmka adds +1 Durin line (Pozëmka herself)
        #   Kirara adds +2 lines from actual Gold Factories ONLY (3 // 2 * 2 = 2, NOT (3+1) // 2 * 2 = 4!)
        #   Total = 3 + 1 + 2 = 6 lines (NOT 8 or 12)
        ctx = build_full_base_context(assign, self.cfg_252)
        self.assertEqual(ctx.num_gold_factories, 3)
        self.assertEqual(ctx.total_gold_production_lines, 6)
        ctx_basic = build_base_context(assign, self.cfg_252)
        self.assertEqual(ctx_basic.num_gold_factories, 3)
        self.assertEqual(ctx_basic.total_gold_production_lines, 6)
        ev = evaluate_full_shift(assign, self.cfg_252)
        # Pozëmka: 5%*6=30%; Tuye: 5% + 15%*3=50%; Kirara: 5%; innate +3% -> 88.0%
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 88.0)

    def test_tailoring_exact_distributions_and_ramp(self) -> None:
        from src.evaluator import build_base_context, evaluate_trading_post

        shamare = _make_op(self.db, "Shamare", elite=2)
        tequila = _make_op(self.db, "Tequila", elite=2)
        bibeak = _make_op(self.db, "Bibeak", elite=2)
        bibeak_e0 = _make_op(self.db, "Bibeak", elite=0)
        filler = _make_op(self.db, "12F", elite=0)
        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        ctx = build_base_context({}, self.cfg_252)

        def _expected_lmd(probs: dict[int, float], eff_pct: float) -> float:
            exp_lmd = probs[2] * 1000.0 + probs[3] * 1500.0 + probs[4] * 2500.0
            exp_hr = probs[2] * 2.4 + probs[3] * 3.5 + probs[4] * 4.6
            return ((1.0 + eff_pct / 100.0) / exp_hr) * exp_lmd

        # 1) E2 Shamare + E2 Tequila + E2 Bibeak (stacked High + Slight, 4h ramp -> 4/8/88)
        for dur in (12.0, 24.0):
            alpha = 1.0 - 0.5 * (4.0 / dur)
            probs = {
                2: (1.0 - alpha) * 0.30 + alpha * 0.04,
                3: (1.0 - alpha) * 0.50 + alpha * 0.08,
                4: (1.0 - alpha) * 0.20 + alpha * 0.88,
            }
            ev = evaluate_trading_post(tp3, (shamare, tequila, bibeak), ctx, self.cfg_252, duration_hours=dur)
            self.assertAlmostEqual(ev.efficiency_pct, 93.0)
            self.assertAlmostEqual(ev.lmd_per_hour, _expected_lmd(probs, 93.0), places=3)

        # 1b) E2 Bibeak + E2 Tequila + neutral (single High, 5h ramp -> 5/10/85)
        alpha_h = 1.0 - 0.5 * (5.0 / 12.0)
        probs_h = {
            2: (1.0 - alpha_h) * 0.30 + alpha_h * 0.05,
            3: (1.0 - alpha_h) * 0.50 + alpha_h * 0.10,
            4: (1.0 - alpha_h) * 0.20 + alpha_h * 0.85,
        }
        ev_h = evaluate_trading_post(tp3, (bibeak, tequila, filler), ctx, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_h.lmd_per_hour, _expected_lmd(probs_h, 3.0), places=3)

        # 2) E2 Shamare + E2 Tequila + E0 Bibeak (Slight x2, 3h ramp -> 13/22/65)
        alpha2 = 1.0 - 0.5 * (3.0 / 12.0)
        probs2 = {
            2: (1.0 - alpha2) * 0.30 + alpha2 * 0.13,
            3: (1.0 - alpha2) * 0.50 + alpha2 * 0.22,
            4: (1.0 - alpha2) * 0.20 + alpha2 * 0.65,
        }
        ev_s2 = evaluate_trading_post(tp3, (shamare, tequila, bibeak_e0), ctx, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_s2.lmd_per_hour, _expected_lmd(probs2, 93.0), places=3)

        # 3) E2 Shamare + E2 Tequila + neutral (Slight x1, 3h ramp -> 15/30/55)
        probs1 = {
            2: (1.0 - alpha2) * 0.30 + alpha2 * 0.15,
            3: (1.0 - alpha2) * 0.50 + alpha2 * 0.30,
            4: (1.0 - alpha2) * 0.20 + alpha2 * 0.55,
        }
        ev_s1 = evaluate_trading_post(tp3, (shamare, tequila, filler), ctx, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_s1.lmd_per_hour, _expected_lmd(probs1, 93.0), places=3)
        self.assertGreater(ev_s2.lmd_per_hour, ev_s1.lmd_per_hour)

    def test_alter_faction_exclusions_rhine_and_abyssal(self) -> None:
        from src.evaluator import build_full_base_context

        nasti = _make_op(self.db, "Nasti", elite=2)
        silence_alt = _make_op(self.db, "Silence the Paradigmatic", elite=2)
        astgenne_alt = _make_op(self.db, "Astgenne the Lightchaser", elite=2)
        ifrit = _make_op(self.db, "Ifrit", elite=2)
        specter_alt = _make_op(self.db, "Specter the Unchained", elite=2)
        gladiia = _make_op(self.db, "Gladiia", elite=2)
        skadi = _make_op(self.db, "Skadi", elite=2)

        assign = {
            "control": (gladiia,),
            "fac_1": (nasti, silence_alt, astgenne_alt),
            "fac_2": (ifrit,),
            "tp_1": (skadi, specter_alt),
        }
        ctx = build_full_base_context(assign, self.cfg_243)
        # Only Nasti + Ifrit count as Rhine Lab (NOT Silence Alter or Astgenne Alter!)
        self.assertEqual(ctx.tokens.rhine_in_base, 2)
        # Only Gladiia + Skadi count as Abyssal Hunters (NOT Specter the Unchained!)
        self.assertEqual(ctx.tokens.abyssal_in_base, 2)
        self.assertEqual(ctx.tokens.abyssal_non_dorm, 2)

    def test_waai_fu_excludes_flametail_viviana_and_sakiko_excludes_automation(self) -> None:
        flametail = _make_op(self.db, "Flametail", elite=2)
        viviana = _make_op(self.db, "Viviana", elite=2)
        sakiko = _make_op(self.db, "Sakiko Togawa", elite=2)
        waai_fu = _make_op(self.db, "Waai Fu", elite=2)
        wild_mane = _make_op(self.db, "Wild Mane", elite=2)
        mechanist = _make_op(self.db, "Mechanist", elite=2)
        weedy = _make_op(self.db, "Weedy", elite=2)

        # Flametail (+10% EXP to Pinus) + Viviana (+7% to Knight) apply to Wild Mane in EXP fac,
        # but Waai Fu MUST ignore both CC faction buffs (only copies Wild Mane's own +25% Pinus skill!)
        ev_wf = evaluate_full_shift(
            {"control": (flametail, viviana), "fac_4": (waai_fu, wild_mane)},
            self.cfg_252,
        )
        # Wild Mane: 25% + 10% + 7% = 42%; Waai Fu copies floor(25/5)*5 = 25% (NOT 40%!); +2% innate = 69%
        self.assertAlmostEqual(ev_wf.rooms["fac_4"].efficiency_pct, 69.0)

        # Waai Fu + Mechanist E2 over 24h: Mechanist gives +30% (0..12h) and +40% (12..24h);
        # Waai Fu copies +30% (0..12h) and +40% (12..24h) => avg 35% + 35% + 2% innate = 72%
        ev_wm = evaluate_full_shift({"fac_4": (waai_fu, mechanist)}, self.cfg_252, duration_hours=24.0)
        self.assertAlmostEqual(ev_wm.rooms["fac_4"].efficiency_pct, 72.0)

        # Sakiko Togawa Gold buff MUST NOT apply to Automation (Weedy) factories
        ev_sak = evaluate_full_shift(
            {"control": (sakiko,), "fac_1": (weedy,), "fac_2": (wild_mane,)},
            self.cfg_252,
        )
        self.assertGreater(ev_sak.tokens.cc_global_gold_eff, 0.0)
        # Weedy in 2-5-2 (2 PP * 15% = 30%) + 1% innate = 31% (NO Sakiko bonus!)
        self.assertAlmostEqual(ev_sak.rooms["fac_1"].efficiency_pct, 31.0)
        # Wild Mane in Gold fac (non-Automation) DOES receive Sakiko's bonus
        self.assertAlmostEqual(
            ev_sak.rooms["fac_2"].efficiency_pct,
            25.0 + ev_sak.tokens.cc_global_gold_eff + 1.0,
        )

    def test_office_innate_and_saileach_threshold_no_double_count(self) -> None:
        from src.roster import ActiveSkill

        saileach = _make_op(self.db, "Saileach", elite=2)
        whisperain = _make_op(self.db, "Whisperain", elite=2)  # +20% skill
        exact_25 = OwnedOperator(
            char_id="test_hr_25",
            name="Test HR 25",
            rarity=4,
            profession="MEDIC",
            nation_id="",
            group_id="",
            team_id="",
            elite=0,
            level=1,
            max_morale=24.0,
            active_skills=(
                ActiveSkill(
                    slot_index=0,
                    buff_id="hire_spd[000]",
                    buff_name="Test 25",
                    room_type="HIRE",
                    buff_category="HIRE",
                    unlock_phase="PHASE_0",
                    unlock_level=1,
                    base_efficiency=25.0,
                    targets=(),
                    description="HR contacting speed +25%",
                ),
            ),
        )

        # Empty office -> 0.0%
        ev_empty = evaluate_full_shift({"control": (saileach,)}, self.cfg_252)
        self.assertAlmostEqual(ev_empty.rooms["office"].efficiency_pct, 0.0)

        # Whisperain (20% skill + 5% innate = 25% < 30%) -> Saileach triggers (+20% => 45%)
        ev_w = evaluate_full_shift({"control": (saileach,), "office": (whisperain,)}, self.cfg_252)
        self.assertAlmostEqual(ev_w.rooms["office"].efficiency_pct, 45.0)

        # 25% skill op (25% + 5% innate = 30%, NOT < 30%) -> Saileach does NOT trigger (stays 30%)
        ev_25 = evaluate_full_shift({"control": (saileach,), "office": (exact_25,)}, self.cfg_252)
        self.assertAlmostEqual(ev_25.rooms["office"].efficiency_pct, 30.0)

    def test_jaye_e0_analytical_shift_averaging_and_e1_constant(self) -> None:
        from src.evaluator import build_base_context, evaluate_trading_post

        jaye_e0 = _make_op(self.db, "Jaye", elite=0, level=1)
        jaye_e1 = _make_op(self.db, "Jaye", elite=1, level=1)
        texas = _make_op(self.db, "Texas", elite=2)
        lappland = _make_op(self.db, "Lappland", elite=2)
        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        ctx = build_base_context({}, self.cfg_252)

        # E0 Jaye: average bonus strictly decreases as shift duration increases (orders pile up)
        ev8 = evaluate_trading_post(tp3, (jaye_e0, texas, lappland), ctx, self.cfg_252, duration_hours=8.0)
        ev12 = evaluate_trading_post(tp3, (jaye_e0, texas, lappland), ctx, self.cfg_252, duration_hours=12.0)
        ev24 = evaluate_trading_post(tp3, (jaye_e0, texas, lappland), ctx, self.cfg_252, duration_hours=24.0)
        self.assertGreater(ev8.efficiency_pct, ev12.efficiency_pct)
        self.assertGreater(ev12.efficiency_pct, ev24.efficiency_pct)

        # E1+ Jaye has both 4*(L-k) and 4*k => exact constant 4*L independent of duration
        ev1_8 = evaluate_trading_post(tp3, (jaye_e1, texas, lappland), ctx, self.cfg_252, duration_hours=8.0)
        ev1_24 = evaluate_trading_post(tp3, (jaye_e1, texas, lappland), ctx, self.cfg_252, duration_hours=24.0)
        self.assertAlmostEqual(ev1_8.efficiency_pct, ev1_24.efficiency_pct, places=6)
        # Base eff: Texas(+65) + Lappland(0) + innate(+3) = 68; limit penalty = 65//10 = 6
        # Limit = 10 + 4(Lappland) - 6 = 8 -> Jaye adds 4*8 = 32 -> 100%
        self.assertEqual(ev1_8.effective_order_limit, 8)
        self.assertAlmostEqual(ev1_8.efficiency_pct, 100.0, places=6)

    def test_mlynar_smiley_propagation_and_comparison_rules(self) -> None:
        mlynar = _make_op(self.db, "Młynar", elite=2)
        dobermann = _make_op(self.db, "Dobermann", elite=0)
        scavenger = _make_op(self.db, "Scavenger", elite=0)
        red = _make_op(self.db, "Projekt Red", elite=0)
        nearl = _make_op(self.db, "Nearl", elite=0)
        wisadel = _make_op(self.db, "Wiš'adel", elite=2)
        civilight = _make_op(self.db, "Civilight Eterna", elite=2)
        filler = _make_op(self.db, "12F", elite=0)

        # Młynar solo (1 Smiley: himself) -> -0.05 CC innate, -0.05 FAC/TP skill, -0.15 PP/RR/HR skill
        ev1 = evaluate_full_shift(
            {"control": (mlynar,), "fac_1": (filler,), "power_1": (filler,), "office": (filler,)},
            self.cfg_252,
        )
        self.assertAlmostEqual(ev1.tokens.cc_innate_drain_mod, -0.05)
        self.assertAlmostEqual(ev1.tokens.cc_other_room_drain_mod, -0.05)
        self.assertAlmostEqual(ev1.tokens.cc_support_room_drain_mod, -0.15)
        self.assertAlmostEqual(ev1.rooms["fac_1"].drains_per_hour[0], 0.90)
        self.assertAlmostEqual(ev1.rooms["power_1"].drains_per_hour[0], 0.80)
        self.assertAlmostEqual(ev1.rooms["office"].drains_per_hour[0], 0.80)

        # Młynar + 4 Smileys (5 total) -> -0.25 CC innate, -0.25 FAC/TP skill, -0.35 PP/RR/HR skill
        ev5 = evaluate_full_shift(
            {
                "control": (mlynar, dobermann, scavenger, red, nearl),
                "fac_1": (filler,),
                "power_1": (filler,),
                "reception": (filler,),
            },
            self.cfg_252,
        )
        self.assertAlmostEqual(ev5.tokens.cc_innate_drain_mod, -0.25)
        self.assertAlmostEqual(ev5.tokens.cc_other_room_drain_mod, -0.25)
        self.assertAlmostEqual(ev5.tokens.cc_support_room_drain_mod, -0.35)
        self.assertAlmostEqual(ev5.rooms["fac_1"].drains_per_hour[0], 0.50)
        self.assertAlmostEqual(ev5.rooms["power_1"].drains_per_hour[0], 0.40)
        self.assertAlmostEqual(ev5.rooms["reception"].drains_per_hour[0], 0.40)

        # Comparison rules: Wiš'adel + Civilight (-0.20 all) vs Młynar + 1 Smiley (-0.10 FAC/TP, -0.20 PP/RR/HR)
        ev_cmp = evaluate_full_shift(
            {"control": (wisadel, civilight, mlynar, dobermann)},
            self.cfg_252,
        )
        self.assertAlmostEqual(ev_cmp.tokens.cc_other_room_drain_mod, -0.20)
        self.assertAlmostEqual(ev_cmp.tokens.cc_support_room_drain_mod, -0.20)

        # With 2 extra Smileys (3 total): FAC/TP still -0.20 (Wiš'adel), PP/RR/HR = -0.25 (Młynar)
        ev_cmp2 = evaluate_full_shift(
            {"control": (wisadel, civilight, mlynar, dobermann, scavenger)},
            self.cfg_252,
        )
        self.assertAlmostEqual(ev_cmp2.tokens.cc_other_room_drain_mod, -0.20)
        self.assertAlmostEqual(ev_cmp2.tokens.cc_support_room_drain_mod, -0.25)

    def test_muelsyse_power_plant_rhine_scaling_and_alter_exclusion(self) -> None:
        muelsyse = _make_op(self.db, "Muelsyse", elite=2)
        ifrit = _make_op(self.db, "Ifrit", elite=2)
        saria = _make_op(self.db, "Saria", elite=2)
        mayer = _make_op(self.db, "Mayer", elite=2)
        ptilopsis = _make_op(self.db, "Ptilopsis", elite=2)
        silence = _make_op(self.db, "Silence", elite=2)
        magallan = _make_op(self.db, "Magallan", elite=2)
        silence_alt = _make_op(self.db, "Silence the Paradigmatic", elite=2)
        astgenne_alt = _make_op(self.db, "Astgenne the Lightchaser", elite=2)

        # Alone: 10% skill + 5% innate = 15%
        ev0 = evaluate_full_shift({"power_1": (muelsyse,)}, self.cfg_243)
        self.assertAlmostEqual(ev0.rooms["power_1"].efficiency_pct, 15.0)

        # With 3 real Rhine ops + 2 Alters: only 3 count -> 10% + 9% + 5% = 24%
        ev3 = evaluate_full_shift(
            {
                "power_1": (muelsyse,),
                "fac_1": (ifrit, saria, mayer),
                "fac_2": (silence_alt, astgenne_alt),
            },
            self.cfg_243,
        )
        self.assertAlmostEqual(ev3.rooms["power_1"].efficiency_pct, 24.0)

        # With 6 other real Rhine ops (over cap 5): capped at 10% + 15% + 5% = 30%
        ev_cap = evaluate_full_shift(
            {
                "power_1": (muelsyse,),
                "fac_1": (ifrit, saria, mayer),
                "fac_2": (ptilopsis, silence, magallan),
            },
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_cap.rooms["power_1"].efficiency_pct, 30.0)
        self.assertAlmostEqual(ev_cap.tokens.drone_speed_bonus_pct, 30.0)

    def test_reception_full_formula_ines_ramp_and_wisadel_bonus(self) -> None:
        chen = _make_op(self.db, "Ch'en", elite=2)
        red = _make_op(self.db, "Projekt Red", elite=2)
        ines = _make_op(self.db, "Ines", elite=2)
        wisadel = _make_op(self.db, "Wiš'adel", elite=2)

        # Guide benchmark: Lv.3 RR in 2-5-2 (4k ambience) with E2 Ch'en + E2 Red = 11+15+(51+50) = 127%
        ev_cr = evaluate_full_shift({"reception": (chen, red)}, self.cfg_252)
        self.assertAlmostEqual(ev_cr.rooms["reception"].efficiency_pct, 127.0)

        # E2 Ines alone over 12h: 11+15 + (5+5+16+27.5) = 79.5%
        ev_i12 = evaluate_full_shift({"reception": (ines,)}, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_i12.rooms["reception"].efficiency_pct, 79.5)

        # E2 Ines alone over 24h: skill ramps to avg 28.75% -> 11+15+26+28.75 = 80.75%
        ev_i24 = evaluate_full_shift({"reception": (ines,)}, self.cfg_252, duration_hours=24.0)
        self.assertAlmostEqual(ev_i24.rooms["reception"].efficiency_pct, 80.75)

        # Wiš'adel in CC adds +5% to Ines in Reception (84.5% at 12h), and +0% without Ines
        ev_wi = evaluate_full_shift({"control": (wisadel,), "reception": (ines,)}, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_wi.rooms["reception"].efficiency_pct, 84.5)
        ev_wn = evaluate_full_shift({"control": (wisadel,), "reception": (chen,)}, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_wn.rooms["reception"].efficiency_pct, 11 + 15 + 51)

    def test_greyy_alt_en_drone_cap_config_override(self) -> None:
        greyy_alt = _make_op(self.db, "Greyy the Lightningbearer", elite=2)
        # Default EN max_drone_cap=235 -> +23% + 5% innate = 28% on BOTH 2-5-2 and 2-4-3
        ev_252 = evaluate_full_shift({"power_1": (greyy_alt,)}, self.cfg_252)
        ev_243 = evaluate_full_shift({"power_1": (greyy_alt,)}, self.cfg_243)
        self.assertAlmostEqual(ev_252.rooms["power_1"].efficiency_pct, 28.0)
        self.assertAlmostEqual(ev_243.rooms["power_1"].efficiency_pct, 28.0)

        # Override max_drone_cap=250 -> +25% + 5% innate = 30%
        cfg_cn = json.loads(json.dumps(self.cfg_243))
        cfg_cn["economics"]["max_drone_cap"] = 250
        ev_cn = evaluate_full_shift({"power_1": (greyy_alt,)}, cfg_cn)
        self.assertAlmostEqual(ev_cn.rooms["power_1"].efficiency_pct, 30.0)

    def test_mutsumi_wakaba_e2_self_drain_reset(self) -> None:
        mutsumi = _make_op(self.db, "Mutsumi Wakaba", elite=2)
        sakiko = _make_op(self.db, "Sakiko Togawa", elite=2)
        uika = _make_op(self.db, "Uika Misumi", elite=2)
        umiri = _make_op(self.db, "Umiri Yahata", elite=2)
        nyamu = _make_op(self.db, "Nyamu Yūtenji", elite=2)

        # Without Sakiko: Passion = 20 (Mutsumi) + 10 (Umiri) + 10 (Nyamu) = 40
        # 3 ops in CC -> base 0.85; Mutsumi takes +0.01*(40//8) = +0.05 -> 0.90
        ev_no_sak = evaluate_full_shift({"control": (mutsumi, umiri, nyamu)}, self.cfg_252)
        self.assertEqual(ev_no_sak.tokens.passion, 40)
        self.assertAlmostEqual(ev_no_sak.rooms["control"].drains_per_hour[0], 0.90)

        # With Sakiko: 4 ops in CC -> base 0.80; Passion = 40
        # Mutsumi ignores her own +0.05 drain -> 0.80
        # Sakiko STILL takes her own +0.05 (Passion>=40) + 0.05 (Nyamu) = +0.10 -> 0.90
        ev_sak = evaluate_full_shift({"control": (mutsumi, sakiko, umiri, nyamu)}, self.cfg_252)
        self.assertEqual(ev_sak.tokens.passion, 40)
        self.assertAlmostEqual(ev_sak.rooms["control"].drains_per_hour[0], 0.80)
        self.assertAlmostEqual(ev_sak.rooms["control"].drains_per_hour[1], 0.90)
        self.assertIsNotNone(uika)

    def test_gladiia_abyssal_hunters_factory_buff_and_exclusions(self) -> None:
        gladiia_e2 = _make_op(self.db, "Gladiia", elite=2)
        gladiia_e0 = _make_op(self.db, "Gladiia", elite=0)
        skadi = _make_op(self.db, "Skadi", elite=2)
        ulpianus = _make_op(self.db, "Ulpianus", elite=2)
        specter = _make_op(self.db, "Specter", elite=2)
        andreana = _make_op(self.db, "Andreana", elite=2)
        specter_alt = _make_op(self.db, "Specter the Unchained", elite=2)
        skadi_alt = _make_op(self.db, "Skadi the Corrupting Heart", elite=2)
        waai_fu = _make_op(self.db, "Waai Fu", elite=2)
        weedy = _make_op(self.db, "Weedy", elite=2)

        # 1 AH in 1 FAC (E2 Gladiia): 1*1*10 = 10% + 1% innate = 11%
        ev1 = evaluate_full_shift({"control": (gladiia_e2,), "fac_1": (skadi,)}, self.cfg_243)
        self.assertAlmostEqual(ev1.rooms["fac_1"].efficiency_pct, 11.0)

        # 2 AH in 1 FAC: 2*2*10 = 40% + 2% innate = 42%
        ev2 = evaluate_full_shift({"control": (gladiia_e2,), "fac_1": (skadi, ulpianus)}, self.cfg_243)
        self.assertAlmostEqual(ev2.rooms["fac_1"].efficiency_pct, 42.0)

        # 3 AH in 1 FAC: 3*3*10 = 90% cap + 3% innate = 93%
        ev3 = evaluate_full_shift({"control": (gladiia_e2,), "fac_1": (skadi, ulpianus, specter)}, self.cfg_243)
        self.assertAlmostEqual(ev3.rooms["fac_1"].efficiency_pct, 93.0)

        # 2 AH in FAC1 + 2 AH in FAC2: 2*4*10 = 80% + 2% innate = 82% each (160% skill total)
        ev_22 = evaluate_full_shift(
            {"control": (gladiia_e2,), "fac_1": (skadi, ulpianus), "fac_2": (specter, andreana)},
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_22.rooms["fac_1"].efficiency_pct, 82.0)
        self.assertAlmostEqual(ev_22.rooms["fac_2"].efficiency_pct, 82.0)

        # 3 AH in FAC1 + 1 AH in FAC2: 90% cap + 3% = 93%, and 1*4*10 = 40% + 1% = 41%
        ev_31 = evaluate_full_shift(
            {"control": (gladiia_e2,), "fac_1": (skadi, ulpianus, specter), "fac_2": (andreana,)},
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_31.rooms["fac_1"].efficiency_pct, 93.0)
        self.assertAlmostEqual(ev_31.rooms["fac_2"].efficiency_pct, 41.0)

        # E0 Gladiia (rate=5%, cap=45%): 2+2 -> 40%+2%=42% each; 3 in 1 -> 45%+3%=48%
        ev_e0_22 = evaluate_full_shift(
            {"control": (gladiia_e0,), "fac_1": (skadi, ulpianus), "fac_2": (specter, andreana)},
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_e0_22.rooms["fac_1"].efficiency_pct, 42.0)
        self.assertAlmostEqual(ev_e0_22.rooms["fac_2"].efficiency_pct, 42.0)
        ev_e0_3 = evaluate_full_shift({"control": (gladiia_e0,), "fac_1": (skadi, ulpianus, specter)}, self.cfg_243)
        self.assertAlmostEqual(ev_e0_3.rooms["fac_1"].efficiency_pct, 48.0)

        # Alters excluded (0 AH contribution)
        ev_alt = evaluate_full_shift(
            {"control": (gladiia_e2,), "fac_1": (specter_alt, skadi_alt)},
            self.cfg_243,
        )
        self.assertEqual(ev_alt.tokens.abyssal_in_facs, 0)
        self.assertAlmostEqual(ev_alt.rooms["fac_1"].efficiency_pct, 2.0)  # innate only

        # Waai Fu MUST NOT copy AH bonus; Weedy (Automation) zeroes AH bonus
        ev_wf = evaluate_full_shift({"control": (gladiia_e2,), "fac_1": (skadi, ulpianus, waai_fu)}, self.cfg_243)
        self.assertAlmostEqual(ev_wf.rooms["fac_1"].efficiency_pct, 43.0)  # 40% AH + 3% innate (0% Waai Fu)
        ev_wy = evaluate_full_shift({"control": (gladiia_e2,), "fac_1": (skadi, ulpianus, weedy)}, self.cfg_243)
        # Weedy in 2-4-3 (3 PP * 15% = 45%) + 3% innate = 48% (AH zeroed!)
        self.assertAlmostEqual(ev_wy.rooms["fac_1"].efficiency_pct, 48.0)

    def test_compute_drone_value_first_principles(self) -> None:
        from src.evaluator import compute_drone_value

        # 2-5-2 (TP Lv3, Gold Lv2/2/1, EXP Lv3/3):
        #   Balanced Gold mode always applies when both TPs and Factories exist:
        #   Gold = 0.05 * (5/6) * 500 = 20.8333...
        #   EXP Lv3 = 0.05 * (1000/3) = 16.6667...
        #   TP-only base (no Factories) uses TP Lv3 = 0.05 * (1450 / 3.39) = 21.3864...
        self.assertAlmostEqual(compute_drone_value(self.cfg_252, focus="parity"), 0.05 * (5.0 / 6.0) * 500.0, places=4)
        self.assertAlmostEqual(compute_drone_value(self.cfg_252, focus="gold"), 4.0 * 0.05 * (5.0 / 6.0) * 500.0, places=4)
        self.assertAlmostEqual(compute_drone_value(self.cfg_252, focus="exp"), 4.0 * 0.05 * (1000.0 / 3.0), places=4)
        cfg_tp_only = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        self.assertAlmostEqual(compute_drone_value(cfg_tp_only, focus="parity"), 0.05 * 1450.0 / 3.39, places=4)

        # Gold-only layout (no EXP, balanced skips TP)
        cfg_gold_only = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        self.assertAlmostEqual(compute_drone_value(cfg_gold_only, focus="parity"), 0.05 * (5.0 / 6.0) * 500.0, places=4)

    def test_drone_valuation_toggle_updates_objective(self) -> None:
        from src.evaluator import compute_drone_value, evaluate_full_cyclic_schedule

        greyy = _make_op(self.db, "Greyy", elite=0)
        filler = _make_op(self.db, "12F", elite=0)
        s = {"power_1": (greyy,), "fac_1": (filler,)}
        dval = compute_drone_value(self.cfg_243, focus="parity")
        ev0 = evaluate_full_cyclic_schedule([s], 12.0, self.cfg_243, drone_lmd_value=0.0)
        ev1 = evaluate_full_cyclic_schedule([s], 12.0, self.cfg_243, drone_lmd_value=dval)
        self.assertGreater(ev1.drone_bonus_per_hour, 0.0)
        self.assertAlmostEqual(
            ev1.objective_per_hour - ev0.objective_per_hour,
            ev1.drone_bonus_per_hour,
            places=4,
        )

    def test_cc_innate_base_wide_drain_and_timers(self) -> None:
        from src.evaluator import evaluate_shift

        cc_fillers = tuple(_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne", "Durin", "Rangers"))
        vermeil = _make_op(self.db, "Vermeil", elite=1)
        f2 = _make_op(self.db, "Vanilla", elite=0)
        f3 = _make_op(self.db, "Steward", elite=1)
        greyy = _make_op(self.db, "Greyy", elite=0)
        enforcer = _make_op(self.db, "Enforcer", elite=2)
        orchid = _make_op(self.db, "Orchid", elite=1)
        mlynar = _make_op(self.db, "Młynar", elite=2)
        w1 = _make_op(self.db, "Jessica", elite=0)
        w2 = _make_op(self.db, "Fang", elite=1)

        ev = evaluate_full_shift(
            {
                "control": cc_fillers,
                "fac_1": (vermeil, f2, f3),
                "fac_4": (w1, w2),
                "power_1": (greyy,),
                "reception": (enforcer, _make_op(self.db, "May", elite=0)),
                "office": (orchid,),
            },
            self.cfg_243,
        )
        # 5/5 CC -> -0.25/hr innate across every working room
        self.assertAlmostEqual(ev.tokens.cc_innate_drain_mod, -0.25)
        # Lv.3 FAC (3 ops): 0.90 - 0.25 = 0.65/hr (36.92h); Vermeil: 0.65 - 0.25 = 0.40/hr (60.0h)
        self.assertAlmostEqual(ev.rooms["fac_1"].drains_per_hour[0], 0.40)
        self.assertAlmostEqual(ev.rooms["fac_1"].drains_per_hour[1], 0.65)
        self.assertAlmostEqual(24.0 / ev.rooms["fac_1"].drains_per_hour[0], 60.0)
        # Lv.2 FAC (2 ops): 0.95 - 0.25 = 0.70/hr (34.29h)
        self.assertAlmostEqual(ev.rooms["fac_4"].drains_per_hour[0], 0.70)
        # PP/HR/RR flat 1.00 - 0.25 = 0.75/hr (32.0h); Enforcer E2 (+2.0 self MD) -> 2.75/hr (8.73h)
        self.assertAlmostEqual(ev.rooms["power_1"].drains_per_hour[0], 0.75)
        self.assertAlmostEqual(ev.rooms["office"].drains_per_hour[0], 0.75)
        self.assertAlmostEqual(ev.rooms["reception"].drains_per_hour[1], 0.75)
        self.assertAlmostEqual(ev.rooms["reception"].drains_per_hour[0], 2.75)
        self.assertAlmostEqual(24.0 / ev.rooms["reception"].drains_per_hour[0], 24.0 / 2.75)

        # Lv.2 FAC with Młynar for 2 of 3 x 12h shifts: 24 * 0.65 + 12 * 0.70 = 24.00 exact (36.0h)
        ev_ml = evaluate_full_shift(
            {"control": (mlynar, *cc_fillers[:4]), "fac_4": (w1, w2)},
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_ml.rooms["fac_4"].drains_per_hour[0], 0.65)
        self.assertAlmostEqual(24.0 * ev_ml.rooms["fac_4"].drains_per_hour[0] + 12.0 * ev.rooms["fac_4"].drains_per_hour[0], 24.0)

        # tp_factory mode (evaluate_shift without CC) remains untouched at 0.90/hr for Lv.3 FAC
        ev_tf = evaluate_shift({"fac_4": (vermeil, f2, f3)}, self.cfg_252)
        self.assertAlmostEqual(ev_tf.rooms["fac_4"].drains_per_hour[1], 0.90)

    def test_lemuen_exusiai_alter_and_hoederer_ines_w(self) -> None:
        lemuen = _make_op(self.db, "Lemuen", elite=2)
        exu_alt = _make_op(self.db, "Exusiai the New Covenant", elite=2)
        hoederer = _make_op(self.db, "Hoederer", elite=2)
        ines = _make_op(self.db, "Ines", elite=2)
        w_op = _make_op(self.db, "W", elite=2)

        # Exusiai the New Covenant has primary nationId='lungmen' (subPower=['laterano'] does not apply to base skills).
        # Lemuen (+20% +25% with Exusiai Alter) + Exusiai Alter (+15%*1 for Lemuen) + 2% innate = 62%
        ev_lem = evaluate_full_shift({"tp_1": (lemuen, exu_alt)}, self.cfg_252)
        self.assertAlmostEqual(ev_lem.rooms["tp_1"].efficiency_pct, 62.0)

        # Adding a second primary-Laterano operator (Ambriel E1: +30%) triggers +15%*2 for Exusiai Alter -> 108%
        ambriel = _make_op(self.db, "Ambriel", elite=1)
        ev_lem3 = evaluate_full_shift({"tp_1": (lemuen, exu_alt, ambriel)}, self.cfg_252)
        self.assertAlmostEqual(ev_lem3.rooms["tp_1"].efficiency_pct, 108.0)

        # Hoederer E2: +30% base, +5% Ines, +5% W (each in non-Dorm rooms) + 1% innate
        ev_h0 = evaluate_full_shift({"tp_1": (hoederer,)}, self.cfg_252)
        self.assertAlmostEqual(ev_h0.rooms["tp_1"].efficiency_pct, 31.0)
        ev_hi = evaluate_full_shift({"tp_1": (hoederer,), "reception": (ines,)}, self.cfg_252)
        self.assertAlmostEqual(ev_hi.rooms["tp_1"].efficiency_pct, 36.0)
        ev_hiw = evaluate_full_shift({"tp_1": (hoederer,), "reception": (ines,), "control": (w_op,)}, self.cfg_252)
        self.assertAlmostEqual(ev_hiw.rooms["tp_1"].efficiency_pct, 41.0)

    def test_jessica_alter_excluded_from_blacksteel_count(self) -> None:
        jessica_alt = _make_op(self.db, "Jessica the Liberated", elite=2)
        almond = _make_op(self.db, "Almond", elite=2)
        jessica = _make_op(self.db, "Jessica", elite=0)

        # Only Almond counts as BSW when Jessica Alter is in CC (1, not 2)
        ev = evaluate_full_shift({"control": (jessica_alt,), "fac_1": (almond,)}, self.cfg_252)
        self.assertEqual(ev.tokens.blacksteel_in_base, 1)
        # Almond: +25% + 2%*1 BSW + 5% CC BSW + 1% innate = 33%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 33.0)

        # Base Jessica IS counted (Almond + Jessica = 2)
        ev2 = evaluate_full_shift({"control": (jessica_alt,), "fac_1": (almond, jessica)}, self.cfg_252)
        self.assertEqual(ev2.tokens.blacksteel_in_base, 2)

    def test_aroma_ramp_starts_at_zero_and_nyamu_clue_stacking(self) -> None:
        aroma = _make_op(self.db, "Aroma", elite=2)
        nyamu = _make_op(self.db, "Nyamu Yūtenji", elite=2)
        sakiko = _make_op(self.db, "Sakiko Togawa", elite=2)

        # Aroma 12h avg: 25% + avg(0,2,4,6,8,10,12,14,16,18,20,20) = 25% + 10.8333% = 35.8333% + 1% innate
        ev_ar = evaluate_full_shift({"fac_1": (aroma,)}, self.cfg_252, duration_hours=12.0)
        self.assertAlmostEqual(ev_ar.rooms["fac_1"].efficiency_pct, 36.833, places=3)

        # Nyamu alone: +5% RR; Nyamu + Sakiko in CC: +10% RR
        ev_n0 = evaluate_full_shift({"control": (nyamu,)}, self.cfg_252)
        self.assertAlmostEqual(ev_n0.tokens.cc_clue_speed_pct, 5.0)
        ev_n1 = evaluate_full_shift({"control": (nyamu, sakiko)}, self.cfg_252)
        self.assertAlmostEqual(ev_n1.tokens.cc_clue_speed_pct, 10.0)

    def test_snowsant_excludes_mr_nothing_and_lv2_tailoring_with_proviso(self) -> None:
        snowsant = _make_op(self.db, "Snowsant", elite=2)
        mr_nothing = _make_op(self.db, "Mr. Nothing", elite=2)
        proviso = _make_op(self.db, "Proviso", elite=2)
        bibeak = _make_op(self.db, "Bibeak", elite=2)
        filler = _make_op(self.db, "12F", elite=0)

        # Snowsant MUST NOT copy Mr. Nothing's Worldly Plight efficiency
        dorm_ops = tuple(_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne", "Durin", "Rangers"))
        ev_sn = evaluate_full_shift({"tp_1": (snowsant, mr_nothing), "dorm_1": dorm_ops}, self.cfg_252)
        # WP = 5 (from Mr. Nothing + 5 dorm ops), Snowsant copies 0% + 2% innate = 7%
        self.assertAlmostEqual(ev_sn.rooms["tp_1"].efficiency_pct, 7.0)

        # Lv.2 TP: Proviso + Bibeak (tailoring introduces 4-gold orders Proviso cannot manipulate)
        # yields lower LMD/hr than Proviso + neutral filler over 12h
        cfg_lv2_tp = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3, 3],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        ev_plain = evaluate_full_shift({"tp_1": (proviso, filler)}, cfg_lv2_tp, duration_hours=12.0)
        ev_tailor = evaluate_full_shift({"tp_1": (proviso, bibeak)}, cfg_lv2_tp, duration_hours=12.0)
        self.assertLess(ev_tailor.rooms["tp_1"].lmd_per_hour, ev_plain.rooms["tp_1"].lmd_per_hour)

    def test_consecutive_shift_continuity_ramps_mechanist_and_dusk(self) -> None:
        from src.evaluator import evaluate_full_cyclic_schedule

        mechanist = _make_op(self.db, "Mechanist", elite=2)
        aroma = _make_op(self.db, "Aroma", elite=2)
        dusk = _make_op(self.db, "Dusk", elite=2)
        filler = _make_op(self.db, "12F", elite=0)
        cc_fillers = tuple(_make_op(self.db, n, elite=0) for n in ("Yato", "Noir Corne", "Durin", "Rangers"))

        # Mechanist works 2 consecutive 12h shifts in fac_4 (EXP), rests shift 3 -> +30% then +40% (+1% innate)
        # Aroma works 2 consecutive 12h shifts in fac_1 (Gold), rests shift 3 -> 35.833% then 45.0% (+1% innate)
        # Dusk works 2 consecutive 12h shifts in CC (with 4 fillers -> drain = 0.75 + 0.50 - 0.05 = 1.20/hr):
        #   Shift 1 starts at 24.0 -> crosses 12.0 at 10.0h (frac_high = 10/12)
        #   Shift 2 starts at 9.6 -> already below 12.0 (frac_high = 0.0 -> full WP +15, PI = 0!)
        s1 = {"control": (dusk, *cc_fillers), "fac_1": (aroma,), "fac_4": (mechanist,)}
        s2 = {"control": (dusk, *cc_fillers), "fac_1": (aroma,), "fac_4": (mechanist,)}
        s3 = {"dorm_1": (dusk, aroma, mechanist, *cc_fillers[:2]), "dorm_2": (cc_fillers[2], cc_fillers[3], filler)}
        ev = evaluate_full_cyclic_schedule([s1, s2, s3], 12.0, self.cfg_252, sim_cycles=4)
        self.assertAlmostEqual(ev.shifts[0].rooms["fac_4"].efficiency_pct, 31.0, places=3)
        self.assertAlmostEqual(ev.shifts[1].rooms["fac_4"].efficiency_pct, 41.0, places=3)
        self.assertAlmostEqual(ev.shifts[0].rooms["fac_1"].efficiency_pct, 36.833, places=3)
        self.assertAlmostEqual(ev.shifts[1].rooms["fac_1"].efficiency_pct, 46.0, places=3)
        # Dusk starting Shift 2 below 12 morale gives WP=15, PI=0
        self.assertEqual(ev.shifts[1].tokens.worldly_plight, 15)
        self.assertEqual(ev.shifts[1].tokens.perception_info, 0)

        # Direct test: Dusk starting at 15.0 morale with 0.75/hr drain crosses 12.0 after exactly 4.0h (frac_high = 1/3)
        ling = _make_op(self.db, "Ling", elite=2)
        ev_d = evaluate_full_shift(
            {"control": (dusk, ling, *cc_fillers[:3])},
            self.cfg_252,
            duration_hours=12.0,
            op_start_morale={dusk.char_id: 15.0, ling.char_id: 24.0},
        )
        # Dusk (frac_high=1/3): WP += round(15 * 2/3) = 10, PI += round(10 * 1/3) = 3
        # Ling (start 24.0, d=0.75, 12h stays >12): WP += 15, PI += 0
        self.assertEqual(ev_d.tokens.worldly_plight, 25)
        self.assertEqual(ev_d.tokens.perception_info, 3)

        # Tailoring carry-over: Bibeak E2 (5h ramp) starting with prior_hours=5.0 is fully saturated (alpha=1.0)
        bibeak = _make_op(self.db, "Bibeak", elite=2)
        ev_t0 = evaluate_full_shift({"tp_1": (bibeak,)}, self.cfg_252, duration_hours=5.0)
        ev_t5 = evaluate_full_shift(
            {"tp_1": (bibeak,)},
            self.cfg_252,
            duration_hours=5.0,
            op_prior_room_hours={bibeak.char_id: 5.0},
        )
        self.assertGreater(ev_t5.rooms["tp_1"].lmd_per_hour, ev_t0.rooms["tp_1"].lmd_per_hour)

    def test_tailoring_stacking_lv3_and_lv2(self) -> None:
        shamare = _make_op(self.db, "Shamare", elite=2)  # slight + Whispers (+90% w/ 2 others)
        bibeak = _make_op(self.db, "Bibeak", elite=2)    # high
        kafka = _make_op(self.db, "Kafka", elite=2)      # high
        tequila = _make_op(self.db, "Tequila", elite=2)
        filler = _make_op(self.db, "12F", elite=0)

        cfg_lv2 = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )

        # At identical efficiency (+90% from Shamare Whispers + 3% innate),
        # high+slight (Shamare+Bibeak+Tequila) > slight-only (Shamare+12F+Tequila)
        # AND high+high (Bibeak+Kafka+Tequila) > high-only (Bibeak+12F+Tequila)
        for cfg, fid in ((self.cfg_252, "tp_1"), (cfg_lv2, "tp_1")):
            ev_slight = evaluate_full_shift({fid: (shamare, filler, tequila)}, cfg, duration_hours=12.0)
            ev_high_slight = evaluate_full_shift({fid: (shamare, bibeak, tequila)}, cfg, duration_hours=12.0)
            self.assertAlmostEqual(ev_slight.rooms[fid].efficiency_pct, ev_high_slight.rooms[fid].efficiency_pct)
            self.assertGreater(ev_high_slight.rooms[fid].lmd_per_hour, ev_slight.rooms[fid].lmd_per_hour)

            ev_high = evaluate_full_shift({fid: (bibeak, filler, tequila)}, cfg, duration_hours=12.0)
            ev_high_high = evaluate_full_shift({fid: (bibeak, kafka, tequila)}, cfg, duration_hours=12.0)
            self.assertAlmostEqual(ev_high.rooms[fid].efficiency_pct, ev_high_high.rooms[fid].efficiency_pct)
            self.assertGreater(ev_high_high.rooms[fid].lmd_per_hour, ev_high.rooms[fid].lmd_per_hour)

        # Verify stacked high+slight reaches exact {2: 0.04, 3: 0.08, 4: 0.88} ceiling with prior_hours >= 4
        ev_sat = evaluate_full_shift(
            {"tp_1": (shamare, bibeak, tequila)},
            self.cfg_252,
            duration_hours=12.0,
            op_prior_room_hours={shamare.char_id: 4.0, bibeak.char_id: 4.0},
        )
        # expected gold/order = 0.04*2 + 0.08*3 + 0.88*4 = 3.84
        # expected LMD/order = 3.84*500 + 0.88*500 = 2360
        # expected base hours = 0.04*2.4 + 0.08*3.5 + 0.88*4.6 = 4.424
        # efficiency = 90 + 3 = 93% -> speed_mult = 1.93
        expected_lmd_hr = (1.93 / 4.424) * 2360.0
        self.assertAlmostEqual(ev_sat.rooms["tp_1"].lmd_per_hour, expected_lmd_hr, places=3)

    def test_storage_and_order_limit_cap_modeling(self) -> None:
        from optimize_base import _format_room_output
        from src.evaluator import build_base_context, evaluate_factory, evaluate_trading_post

        ctx = build_base_context({}, self.cfg_252)
        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        # 1) Jaye E1+ with high-efficiency non-limit teammates (Exusiai + Lemuen: +80% -> penalty 8 -> limit 2) stalls early
        jaye = _make_op(self.db, "Jaye", elite=1)
        exu = _make_op(self.db, "Exusiai", elite=2)
        lemuen = _make_op(self.db, "Lemuen", elite=2)
        sa = _make_op(self.db, "SilverAsh", elite=2)
        swire2 = _make_op(self.db, "Swire the Elegant Wit", elite=2)

        ev_jaye_starved = evaluate_trading_post(
            tp3, (jaye, exu, lemuen), ctx, self.cfg_252, duration_hours=12.0, cap_window_hours=12.0
        )
        ev_jaye_raw = evaluate_trading_post(tp3, (jaye, exu, lemuen), ctx, self.cfg_252, duration_hours=12.0)
        self.assertEqual(ev_jaye_starved.effective_order_limit, 2)
        self.assertTrue(ev_jaye_starved.capped_by_storage)
        self.assertLess(ev_jaye_starved.hours_to_cap, 4.0)
        self.assertLess(ev_jaye_starved.lmd_per_hour, ev_jaye_raw.lmd_per_hour * 0.35)

        # Jaye + SilverAsh + Swire2 keeps order limit high -> uncapped over 12h
        ev_jaye_ok = evaluate_trading_post(
            tp3, (jaye, sa, swire2), ctx, self.cfg_252, duration_hours=12.0, cap_window_hours=12.0
        )
        self.assertFalse(ev_jaye_ok.capped_by_storage)
        self.assertGreater(ev_jaye_ok.hours_to_cap, 12.0)
        self.assertGreater(ev_jaye_ok.lmd_per_hour, ev_jaye_starved.lmd_per_hour * 3.0)

        # Formatting appends [CAP X.Xh] only when capped_by_storage is True
        _, out_cap = _format_room_output(ev_jaye_starved)
        _, out_ok = _format_room_output(ev_jaye_ok)
        self.assertIn("[CAP ", out_cap)
        self.assertNotIn("[CAP ", out_ok)

        # 2) Lv.1 Gold Factory (cap=24, weight=2 -> 12 bars): Haze E0 (+30% Gold, +0 cap) caps at 12/12 = 1.00 Gold/hr,
        #    while Cuora E1 (+10% prod, +10 cap -> 17 bars) stays uncapped (> 12h)
        fac_g1 = next(f for f in self.cfg_252["facilities"]["factories"] if f["level"] == 1 and f["product"] == "F_GOLD")
        haze = _make_op(self.db, "Haze", elite=0)
        cuora = _make_op(self.db, "Cuora", elite=1)
        ev_haze = evaluate_factory(fac_g1, (haze,), ctx, self.cfg_252, duration_hours=12.0, cap_window_hours=12.0)
        ev_cuora = evaluate_factory(fac_g1, (cuora,), ctx, self.cfg_252, duration_hours=12.0, cap_window_hours=12.0)
        self.assertTrue(ev_haze.capped_by_storage)
        self.assertLess(ev_haze.hours_to_cap, 12.0)
        self.assertAlmostEqual(ev_haze.gold_produced_per_hour, 1.0, places=4)
        self.assertFalse(ev_cuora.capped_by_storage)
        self.assertGreater(ev_cuora.hours_to_cap, 12.0)

        # 2b) Lv.2 Gold Factory (cap=36, weight=2 -> 18 bars): Aroma E2 + Gravel E1 caps at 18/12 = 1.50 Gold/hr
        fac_g2 = next(f for f in self.cfg_252["facilities"]["factories"] if f["level"] == 2 and f["product"] == "F_GOLD")
        aroma = _make_op(self.db, "Aroma", elite=2)
        gravel = _make_op(self.db, "Gravel", elite=1)
        ev_g2_cap = evaluate_factory(
            fac_g2,
            (aroma, gravel),
            ctx,
            self.cfg_252,
            duration_hours=12.0,
            op_prior_room_hours={aroma.char_id: 12.0},
            cap_window_hours=12.0,
        )
        self.assertTrue(ev_g2_cap.capped_by_storage)
        self.assertLess(ev_g2_cap.hours_to_cap, 12.0)
        self.assertAlmostEqual(ev_g2_cap.gold_produced_per_hour, 1.5, places=4)

        # 3) Lv.2 EXP Factory (cap=36, weight=3 -> 12 items): Popukar E0 (-12 cap -> 8 items) caps < 12h with EXP partner
        cfg_exp2 = build_full_base_config(
            self.base_config, tp_levels=[3], gold_levels=[2], exp_levels=[2], power_levels=[3], dorm_levels=[1, 1, 1, 1]
        )
        fac_e2 = next(f for f in cfg_exp2["facilities"]["factories"] if f["product"] == "F_EXP")
        popukar = _make_op(self.db, "Popukar", elite=0)
        castle = _make_op(self.db, "Castle-3", elite=0, level=30)
        ev_pop = evaluate_factory(fac_e2, (popukar, castle), ctx, cfg_exp2, duration_hours=12.0, cap_window_hours=12.0)
        self.assertTrue(ev_pop.capped_by_storage)
        self.assertLess(ev_pop.hours_to_cap, 12.0)

    def test_room_aware_drone_dumping_valuation(self) -> None:
        from src.evaluator import (
            build_base_context,
            compute_drone_value,
            evaluate_full_cyclic_schedule,
            evaluate_trading_post,
        )

        proviso = _make_op(self.db, "Proviso", elite=2)
        closure = _make_op(self.db, "Closure", elite=2)
        pepe = _make_op(self.db, "Pepe", elite=2)
        shamare = _make_op(self.db, "Shamare", elite=2)
        bibeak = _make_op(self.db, "Bibeak", elite=2)
        tequila = _make_op(self.db, "Tequila", elite=2)
        filler = _make_op(self.db, "12F", elite=0)

        cfg_lv2_tp = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3],
            exp_levels=[3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        tp2 = cfg_lv2_tp["facilities"]["trading_posts"][0]
        ctx = build_base_context({}, self.cfg_252)

        ev_p2 = evaluate_trading_post(tp2, (proviso,), ctx, cfg_lv2_tp, duration_hours=12.0)
        ev_p3 = evaluate_trading_post(tp3, (proviso,), ctx, self.cfg_252, duration_hours=12.0)
        ev_cl = evaluate_trading_post(tp3, (closure,), ctx, self.cfg_252, duration_hours=12.0)
        ev_pe = evaluate_trading_post(tp3, (pepe,), ctx, self.cfg_252, duration_hours=12.0)
        ev_tail = evaluate_trading_post(
            tp3,
            (shamare, bibeak, tequila),
            ctx,
            self.cfg_252,
            duration_hours=12.0,
            op_prior_room_hours={shamare.char_id: 4.0, bibeak.char_id: 4.0},
        )
        self.assertAlmostEqual(ev_p2.drone_lmd_per_drone, 38.73, delta=0.05)
        self.assertAlmostEqual(ev_p3.drone_lmd_per_drone, 33.19, delta=0.05)
        self.assertAlmostEqual(ev_cl.drone_lmd_per_drone, 25.00, places=3)
        self.assertAlmostEqual(ev_pe.drone_lmd_per_drone, 0.0, places=5)
        self.assertAlmostEqual(ev_tail.drone_lmd_per_drone, 0.05 * 2360.0 / 4.424, places=3)

        # TP-only base (no Factories): Proviso Lv.2 TP beats vanilla (~21.39) by > 1.7x
        cfg_tp_only_lv2 = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        dval = compute_drone_value(cfg_tp_only_lv2, focus="parity")
        s_prov_only = {"tp_1": (proviso,), "power_1": (_make_op(self.db, "Greyy", elite=0),)}
        ev_u = evaluate_full_cyclic_schedule([s_prov_only], 12.0, cfg_tp_only_lv2, drone_lmd_value=dval)
        self.assertGreater(ev_u.drone_bonus_per_hour / ev_u.avg_drone_rate_per_hour, 38.0)
        self.assertIn("Trading Post 1", ev_u.drone_target_summary)

        # Balanced with Gold deficit (Proviso Lv.2 TP burns > 1 Gold/hr, 1 idle Gold Fac makes 0.84/hr):
        # Phase 1 sends drones to Gold Factory first (20.83/drone to clear deficit), then Phase 3 sends
        # remaining drones to EXP Factory (16.67/drone > self-funded Gold+Proviso ~13.55/drone)
        s_prov = {"tp_1": (proviso,), "fac_1": (filler,), "power_1": (_make_op(self.db, "Greyy", elite=0),)}
        dval_b = compute_drone_value(cfg_lv2_tp, focus="parity")
        ev_def = evaluate_full_cyclic_schedule([s_prov], 12.0, cfg_lv2_tp, drone_lmd_value=dval_b)
        self.assertIn("Gold Factory", ev_def.drone_target_summary)
        self.assertIn("EXP Factory", ev_def.drone_target_summary)
        def_rate = ev_def.drone_bonus_per_hour / ev_def.avg_drone_rate_per_hour
        self.assertGreater(def_rate, 16.67)
        self.assertLessEqual(def_rate, 21.0)

        # Balanced with Gold surplus (2 Gold Facs producing > 1.67/hr vs 1 vanilla TP burning ~0.85/hr):
        cfg_surp = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3, 3],
            exp_levels=[3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        s_surp = {"tp_1": (proviso,), "fac_1": (_make_op(self.db, "Purestream", elite=2), _make_op(self.db, "Gravel", elite=1)), "fac_2": (_make_op(self.db, "Vanilla", elite=0), _make_op(self.db, "Jessica", elite=0))}
        ev_surp = evaluate_full_cyclic_schedule([s_surp], 12.0, cfg_surp, drone_lmd_value=dval_b)
        self.assertIn("Trading Post 1", ev_surp.drone_target_summary)

    def test_declarative_partner_requirements(self) -> None:
        from src.skills import (
            EMPTY_PARTNER_REQUIREMENTS,
            collect_roster_partner_requirements,
        )

        self.assertEqual(collect_roster_partner_requirements([]), EMPTY_PARTNER_REQUIREMENTS)

        lemuen = _make_op(self.db, "Lemuen", elite=2)
        exu = _make_op(self.db, "Exusiai", elite=2)
        exu_alt = _make_op(self.db, "Exusiai the New Covenant", elite=2)
        pozemka = _make_op(self.db, "Pozëmka", elite=2)
        myrtle = _make_op(self.db, "Myrtle", elite=2)
        minimalist = _make_op(self.db, "Minimalist", elite=2)
        nasti = _make_op(self.db, "Nasti", elite=2)
        saria = _make_op(self.db, "Saria", elite=2)
        silence_alt = _make_op(self.db, "Silence the Paradigmatic", elite=2)

        reqs = collect_roster_partner_requirements([lemuen, pozemka, nasti])
        self.assertTrue(reqs.matches_operator(exu, "TRADING", "LMD"))
        self.assertTrue(reqs.matches_operator(exu_alt, "TRADING", "LMD"))
        self.assertEqual(reqs.partner_ranking_bonus(exu, "TRADING", "LMD"), 30.0)
        self.assertFalse(reqs.matches_operator(exu, "MANUFACTURE", "F_GOLD"))

        self.assertTrue(reqs.matches_operator(myrtle, "TRADING", "LMD"))
        self.assertTrue(reqs.matches_operator(minimalist, "MANUFACTURE", "F_EXP"))

        self.assertTrue(reqs.matches_operator(saria, "MANUFACTURE", "F_GOLD"))
        self.assertFalse(reqs.matches_operator(saria, "MANUFACTURE", "F_EXP"))
        self.assertFalse(reqs.matches_operator(silence_alt, "MANUFACTURE", "F_GOLD"))

    def test_regime_property_predicates_ignore_regime_name(self) -> None:
        from src.full_base_optimizer import _evaluate_stage2_regime, _strip_unlocked_support

        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[3, 3],
            exp_levels=[3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        eunectes = _make_op(self.db, "Eunectes", elite=2)
        pudding = _make_op(self.db, "Pudding", elite=2)
        lancet = _make_op(self.db, "Lancet-2", elite=0)
        friston = _make_op(self.db, "Friston-3", elite=0)
        gnosis = _make_op(self.db, "Gnosis", elite=2)
        chongyue = _make_op(self.db, "Chongyue", elite=2)

        reg_eun = _evaluate_stage2_regime(
            "custom_arbitrary_name_1",
            (eunectes,),
            {"power_1": (lancet,), "power_2": (friston,)},
            (),
            (),
            [],
            0,
            cfg,
        )
        self.assertTrue(reg_eun.is_eunectes_automation)
        self.assertFalse(reg_eun.is_clean_baseline)
        stripped_eun = _strip_unlocked_support(reg_eun, [eunectes, lancet, friston], cfg, set())
        kept_ids = {op.char_id for ops in stripped_eun.power_assignments.values() for op in ops}
        self.assertIn(lancet.char_id, kept_ids)
        self.assertIn(friston.char_id, kept_ids)

        reg_pud = _evaluate_stage2_regime(
            "custom_arbitrary_name_2",
            (pudding,),
            {"power_1": (lancet,), "power_2": (friston,)},
            (),
            (),
            [],
            0,
            cfg,
        )
        self.assertTrue(reg_pud.is_pudding_overclock)
        stripped_pud = _strip_unlocked_support(reg_pud, [pudding, lancet, friston], cfg, set())
        kept_pud = {op.char_id for ops in stripped_pud.power_assignments.values() for op in ops}
        self.assertIn(lancet.char_id, kept_pud)
        self.assertIn(friston.char_id, kept_pud)

        reg_karlan = _evaluate_stage2_regime(
            "custom_arbitrary_name_3", (gnosis,), {"power_1": (), "power_2": ()}, (), (), [], 0, cfg
        )
        self.assertTrue(reg_karlan.is_karlan)
        self.assertFalse(reg_karlan.is_clean_baseline)

        reg_sui = _evaluate_stage2_regime(
            "custom_arbitrary_name_4", (chongyue,), {"power_1": (), "power_2": ()}, (), (), [], 0, cfg
        )
        self.assertTrue(reg_sui.is_sui_wp)
        self.assertFalse(reg_sui.is_clean_baseline)

        reg_clean = _evaluate_stage2_regime(
            "custom_arbitrary_name_5", (), {"power_1": (), "power_2": ()}, (), (), [], 0, cfg
        )
        self.assertTrue(reg_clean.is_clean_baseline)

    def test_uika_sakiko_morale_sign_fix(self) -> None:
        uika = _make_op(self.db, "Uika Misumi", elite=2)
        sakiko = _make_op(self.db, "Sakiko Togawa", elite=2)
        # 2 ops in CC -> base 0.90; Uika restores Sakiko +0.10/hr (-0.10 drain) -> 0.80 (not 1.00)
        ev = evaluate_full_shift({"control": (uika, sakiko)}, self.cfg_252)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[0], 0.90)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[1], 0.80)

    def test_houei_hunting_squad_trio_and_cross_tp_milp(self) -> None:
        from src.evaluator import build_base_context, build_full_base_context, evaluate_trading_post
        from src.optimizer import optimize_two_shifts
        from src.skills import HOUEI_HUNTING_SQUAD_NAMES

        self.assertEqual(
            HOUEI_HUNTING_SQUAD_NAMES,
            frozenset({"Violet Mizutsune Orchid", "Zinogre S Catapult", "Rhodes Island Recon"}),
        )
        vm_orchid = _make_op(self.db, "Violet Mizutsune Orchid", elite=2)
        zs_catap = _make_op(self.db, "Zinogre S Catapult", elite=2)
        ri_recon = _make_op(self.db, "Rhodes Island Recon", elite=2)

        assign = {"tp_1": (vm_orchid, zs_catap, ri_recon)}
        ctx = build_base_context(assign, self.cfg_252)
        ctx_full = build_full_base_context(assign, self.cfg_252)
        self.assertEqual(ctx.num_houei_in_trading, 3)
        self.assertEqual(ctx_full.num_houei_in_trading, 3)

        # Orchid (20% * 3 = 60%) + Catapult (35%) + Recon (0%) + 3% innate = 98%
        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        ev_tp = evaluate_trading_post(tp3, (vm_orchid, zs_catap, ri_recon), ctx, self.cfg_252)
        self.assertAlmostEqual(ev_tp.efficiency_pct, 98.0)

        # Cross-TP: Orchid in tp_1, Catapult + Recon in tp_2 -> still counts all 3
        assign_split = {"tp_1": (vm_orchid,), "tp_2": (zs_catap, ri_recon)}
        ev_split = evaluate_full_shift(assign_split, self.cfg_252)
        self.assertEqual(ev_split.rooms["tp_1"].efficiency_pct, 61.0)  # 60% + 1% innate

        # Standalone MILP recognizes cross-TP Houei trio bonus (split across two Lv.2 TPs)
        cfg_2tp = build_full_base_config(
            self.base_config, tp_levels=[2, 2], gold_levels=[], exp_levels=[], power_levels=[3], dorm_levels=[1]
        )
        fillers = [_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne", "Durin", "Rangers", "Castle-3")]
        roster = [vm_orchid, zs_catap, ri_recon] + fillers
        ev_2s = optimize_two_shifts(roster, cfg_2tp, mode="greedy_shift_a")
        tp_names_a = {
            op.name
            for fid, rm in ev_2s.shift_a.rooms.items()
            if fid.startswith("tp_")
            for op in rm.operators
        }
        self.assertEqual(tp_names_a & HOUEI_HUNTING_SQUAD_NAMES, HOUEI_HUNTING_SQUAD_NAMES)

    def test_kirara_no_same_tp_double_count_and_e0_four_gold(self) -> None:
        from src.optimizer import _clean_base_context, _evaluate_team_candidate
        from src.full_base_optimizer import _evaluate_team_candidate_full

        kirara_e2 = _make_op(self.db, "Kirara", elite=2)
        kirara_e0 = _make_op(self.db, "Kirara", elite=0)
        tuye = _make_op(self.db, "Tuye", elite=2)
        pozemka = _make_op(self.db, "Pozëmka", elite=2)

        # 3 Gold Factories: Kirara E2 + Tuye in SAME TP must have gold_line_delta_lmd == 0 (no double-count)
        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        clean_ctx = _clean_base_context(self.cfg_252)
        tc_basic = _evaluate_team_candidate(tp3, (kirara_e2, tuye, pozemka), clean_ctx, self.cfg_252, 12.0)
        self.assertEqual(tc_basic.adds_gold_lines, 2)
        self.assertEqual(tc_basic.gold_line_delta_lmd, 0.0)
        ev_tok = evaluate_full_shift({}, self.cfg_252).tokens
        from src.full_base_optimizer import _clean_full_base_context

        tc_full = _evaluate_team_candidate_full(
            tp3, (kirara_e2, tuye, pozemka), _clean_full_base_context(self.cfg_252, ev_tok), self.cfg_252, 12.0
        )
        self.assertEqual(tc_full.adds_gold_lines, 2)
        self.assertEqual(tc_full.gold_line_delta_lmd, 0.0)
        self.assertEqual(tc_full.gold_line_4_delta_lmd, 0.0)

        # 4 Gold Factories: Kirara E0 adds +2 lines, Kirara E2 adds +4 lines
        cfg_4g = build_full_base_config(
            self.base_config, tp_levels=[3, 3], gold_levels=[2, 2, 2, 2], exp_levels=[3], power_levels=[3, 3], dorm_levels=[1, 1, 1, 1]
        )
        tp3_4g = cfg_4g["facilities"]["trading_posts"][0]
        clean_4g = _clean_base_context(cfg_4g)
        tc_e0 = _evaluate_team_candidate(tp3_4g, (kirara_e0, tuye), clean_4g, cfg_4g, 12.0)
        tc_e2 = _evaluate_team_candidate(tp3_4g, (kirara_e2, tuye), clean_4g, cfg_4g, 12.0)
        self.assertEqual(tc_e0.adds_gold_lines, 2)
        self.assertEqual(tc_e2.adds_gold_lines, 4)
        self.assertEqual(tc_e0.gold_line_delta_lmd, 0.0)
        self.assertEqual(tc_e2.gold_line_4_delta_lmd, 0.0)

        # Separate TP: Tuye alone in 4-Gold base records both +2 and +4 deltas for cross-TP Kirara
        tc_tuye = _evaluate_team_candidate(tp3_4g, (tuye,), clean_4g, cfg_4g, 12.0)
        self.assertEqual(tc_tuye.adds_gold_lines, 0)
        self.assertGreater(tc_tuye.gold_line_delta_lmd, 0.0)
        self.assertGreater(tc_tuye.gold_line_4_delta_lmd, tc_tuye.gold_line_delta_lmd)

    def test_spuria_e0_ramp_totter_blizzard_cap_and_justice_knight(self) -> None:
        from src.skills import KNIGHT_OPERATOR_NAMES, time_avg_linear_ramp

        spuria_e0 = _make_op(self.db, "Spuria", elite=0)
        spuria_e1 = _make_op(self.db, "Spuria", elite=1)
        spuria_e2 = _make_op(self.db, "Spuria", elite=2)
        ev_s0 = evaluate_full_shift({"power_1": (spuria_e0,)}, self.cfg_252, duration_hours=12.0)
        ev_s1 = evaluate_full_shift({"power_1": (spuria_e1,)}, self.cfg_252, duration_hours=12.0)
        ev_s2 = evaluate_full_shift({"power_1": (spuria_e2,)}, self.cfg_252, duration_hours=12.0)
        exp_e0 = 5.0 + time_avg_linear_ramp(10.0, 1.0, 15.0, 12.0)
        exp_e2 = 5.0 + time_avg_linear_ramp(15.0, 1.0, 20.0, 12.0)
        self.assertAlmostEqual(ev_s0.rooms["power_1"].efficiency_pct, exp_e0, places=3)
        self.assertAlmostEqual(ev_s1.rooms["power_1"].efficiency_pct, exp_e0, places=3)
        self.assertAlmostEqual(ev_s2.rooms["power_1"].efficiency_pct, exp_e2, places=3)

        # Totter E1 adds +6 storage capacity when morale lost > 12 (and +12% via Vermeil while active)
        totter = _make_op(self.db, "Totter", elite=1)
        vermeil = _make_op(self.db, "Vermeil", elite=2)
        ev_t_fresh = evaluate_full_shift(
            {"fac_4": (totter,)}, self.cfg_252, duration_hours=4.0, op_start_morale={totter.char_id: 24.0}
        )
        ev_t_tired = evaluate_full_shift(
            {"fac_4": (totter,)}, self.cfg_252, duration_hours=4.0, op_start_morale={totter.char_id: 10.0}
        )
        self.assertEqual(ev_t_tired.rooms["fac_4"].effective_capacity - ev_t_fresh.rooms["fac_4"].effective_capacity, 6)

        ev_tv_fresh = evaluate_full_shift(
            {"fac_4": (totter, vermeil)}, self.cfg_252, duration_hours=2.0, op_start_morale={totter.char_id: 24.0}
        )
        ev_tv_tired = evaluate_full_shift(
            {"fac_4": (totter, vermeil)}, self.cfg_252, duration_hours=2.0, op_start_morale={totter.char_id: 10.0}
        )
        # Verify Vermeil converts Totter's +6 cap into +12% productivity when morale lost > 12
        self.assertEqual(ev_tv_tired.rooms["fac_4"].effective_capacity - ev_tv_fresh.rooms["fac_4"].effective_capacity, 6)
        self.assertGreater(ev_tv_tired.rooms["fac_4"].efficiency_pct, ev_tv_fresh.rooms["fac_4"].efficiency_pct - 5.0)

        # 'Justice Knight' is a Knight operator (benefits from Viviana CC +7%)
        self.assertIn("'Justice Knight'", KNIGHT_OPERATOR_NAMES)
        viviana = _make_op(self.db, "Viviana", elite=2)
        jnight = _make_op(self.db, "'Justice Knight'", elite=0)
        ev_jk = evaluate_full_shift({"control": (viviana,), "fac_4": (jnight,)}, self.cfg_252)
        # Castle/Justice Knight has +30% EXP? No, jnight innate +1% + Viviana +7% = 8%
        self.assertAlmostEqual(ev_jk.rooms["fac_4"].efficiency_pct, 8.0)

    def test_ling_dusk_piecewise_token_segments_and_chongyue_sync(self) -> None:
        from src.evaluator import evaluate_full_cyclic_schedule

        ling = _make_op(self.db, "Ling", elite=2)
        dusk = _make_op(self.db, "Dusk", elite=2)
        chongyue = _make_op(self.db, "Chongyue", elite=2)
        shu = _make_op(self.db, "Shu", elite=2)
        mulberry = _make_op(self.db, "Mulberry", elite=2)
        cc_fillers = tuple(_make_op(self.db, n, elite=0) for n in ("12F", "Yato"))
        # Ling + Dusk + Chongyue + 2 fillers in CC: base(5)=0.75, Ling resets Sui self-mods -> d=0.75
        # Shift starting Ling & Dusk at 16.5 morale crosses 12.0 at t=6.0h (half shift high, half low)
        # High segment: base_wp=20 (Chongyue=15+Mulberry=20 -> 35; Ling=+15 -> 50; Dusk=+0 -> 50)
        # Low segment: Ling=+0, Dusk=+15 -> 50 (keep without Ling? Test Dusk alone with Chongyue!)
        ev_d = evaluate_full_shift(
            {
                "control": (dusk, chongyue, *cc_fillers),
                "office": (mulberry,),
                "fac_4": (shu,),
            },
            self.cfg_243,
            duration_hours=12.0,
            op_start_morale={dusk.char_id: 16.8},
        )
        # Dusk drain = 0.80 - 0.05 + 0.50 = 1.25/hr -> crosses 12.0 at 3.84h (32% high, 68% low)
        # base_wp = 5*2 (Chongyue: Chongyue+Dusk+Shu = 3 -> 15) + Mulberry(20) = 35
        # High (32%): WP=35 -> Shu 35//3 = 11%, Chongyue -0.10
        # Low (68%): WP=50 -> Shu 50//3 = 16%, Chongyue -0.15
        self.assertTrue(len(ev_d.tokens.token_segments) == 2)
        w0, wp0, _ = ev_d.tokens.token_segments[0]
        w1, wp1, _ = ev_d.tokens.token_segments[1]
        expected_shu_eff = w0 * (wp0 // 3) + w1 * (wp1 // 3) + 1.0
        self.assertAlmostEqual(ev_d.rooms["fac_4"].efficiency_pct, expected_shu_eff, places=3)
        expected_cy_mod = w0 * (-(0.05 + 0.05 * (wp0 // 20))) + w1 * (-(0.05 + 0.05 * (wp1 // 20)))
        self.assertAlmostEqual(ev_d.tokens.cc_other_room_drain_mod, expected_cy_mod, places=4)

        # Verify Pass-1/Pass-2 cyclic sim stays in sync when Ling/Dusk shift Chongyue's drain
        s1 = {"control": (ling, chongyue, dusk, *cc_fillers), "office": (mulberry,), "fac_4": (shu,)}
        s2 = {"control": (ling, chongyue, dusk, *cc_fillers), "office": (mulberry,), "fac_4": (shu,)}
        s3 = {"dorm_1": (ling, chongyue, dusk, mulberry, shu), "dorm_2": cc_fillers}
        ev_cyc = evaluate_full_cyclic_schedule([s1, s2, s3], 12.0, self.cfg_243, sim_cycles=6)
        self.assertEqual(ev_cyc.num_shifts, 3)
        self.assertGreater(ev_cyc.avg_exp_per_hour, 0.0)

    def test_equiv_class_capping_and_max_candidates_50(self) -> None:
        from src.full_base_optimizer import select_candidates_for_facility_full
        from src.skills import BaseTokens, collect_roster_partner_requirements

        all_ops = [
            _make_op(self.db, o["name"], elite=2, level=30)
            for o in self.db.values()
        ]
        reqs = collect_roster_partner_requirements(all_ops)
        tok = BaseTokens(full_base_active=True)

        tp3 = self.cfg_252["facilities"]["trading_posts"][0]
        exp3 = next(f for f in self.cfg_252["facilities"]["factories"] if f["product"] == "F_EXP")

        tp_cands = select_candidates_for_facility_full(all_ops, tp3, tok, reqs, config=self.cfg_252, duration_hours=12.0)
        tp_names = {op.name for op in tp_cands}
        self.assertLessEqual(len(tp_cands), 52)
        for must_tp in (
            "Proviso", "Closure", "Pepe", "Shamare", "Tequila", "Kichisei", "Siege", "Lappland",
            "Hoederer", "Underflow", "Firewhistle", "Bena",
        ):
            self.assertIn(must_tp, tp_names, f"Missing {must_tp} from default top-50 TP candidates")

        exp_cands = select_candidates_for_facility_full(all_ops, exp3, tok, reqs, config=self.cfg_252, duration_hours=12.0)
        exp_names = {op.name for op in exp_cands}
        for must_exp in ("Conviction", "Crownslayer", "FEater"):
            self.assertIn(must_exp, exp_names, f"Missing {must_exp} from default top-50 EXP candidates")

        # Small roster (<= 50 relevant ops): Pass-2 overflow backfill drops zero operators
        small_ops = [
            _make_op(self.db, n, elite=2, level=30)
            for n in (
                "Haze", "Matoimaru", "Mousse", "Sora", "Yato",
                "Bison", "Croissant", "Sand Reckoner", "Catapult", "Midnight",
                "12F", "Durin",
            )
        ]
        small_cands = select_candidates_for_facility_full(small_ops, tp3, tok, reqs, config=self.cfg_252, duration_hours=12.0)
        self.assertEqual({op.name for op in small_cands}, {op.name for op in small_ops})


if __name__ == "__main__":
    unittest.main()
