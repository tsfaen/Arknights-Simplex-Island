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
        # PI = Whisperain(20) + Iris(5) + Czerny(5, current dorm lv) + Rosmontis(2) + Ebenholz(2) = 34
        assignments = {
            "office": (whisperain,),
            "dorm_1": (iris, czerny),
            "fac_3": (rosmontis,),
            "tp_1": (ebenholz,),
        }
        ev = evaluate_full_shift(assignments, self.cfg_243)
        self.assertEqual(ev.tokens.perception_info, 34)
        self.assertAlmostEqual(ev.rooms["fac_3"].efficiency_pct, 34.0)
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 17.0)  # 34 // 2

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
        # Ling strips Chongyue's +0.5 penalty (NOT Dusk's -0.5 recovery!)
        # Dusk also has -0.05 cc_all_drain_mod -> base 0.80
        # Wait: Ling=0.80, Chongyue=0.80, Dusk=max(0, 0.80 - 0.50)=0.30
        ev = evaluate_full_shift({"control": (ling, chongyue, dusk)}, self.cfg_252)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[0], 0.80)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[1], 0.80)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[2], 0.30)

        # Hung + Lee (2 LDA ops in CC): base(2)=0.90, Hung gives -0.20*2 = -0.40 -> 0.50
        ev2 = evaluate_full_shift({"control": (hung, lee)}, self.cfg_252)
        self.assertAlmostEqual(ev2.rooms["control"].drains_per_hour[0], 0.50)

    def test_gladiia_counts_non_dorm_abyssal_hunters(self) -> None:
        gladiia = _make_op(self.db, "Gladiia")
        skadi = _make_op(self.db, "Skadi")
        specter = _make_op(self.db, "Specter")

        # Gladiia in CC, Skadi in TP (non-dorm), Specter in Dorm (excluded)
        # abyssal_non_dorm = 2 (Gladiia + Skadi)
        # base(1) = 0.95, gladiia_group_hunt = -0.05, gladiia_tide = +0.5 * 2 = +1.0 -> 1.90
        ev = evaluate_full_shift(
            {"control": (gladiia,), "tp_1": (skadi,), "dorm_1": (specter,)},
            self.cfg_252,
        )
        self.assertEqual(ev.tokens.abyssal_non_dorm, 2)
        self.assertAlmostEqual(ev.rooms["control"].drains_per_hour[0], 1.90)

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

        # 2-op TP: SA(+4 +6 = +10), Degen(-6, +6 => pos_limit_mod = +6)
        # Sum of positive limit mods = 16 -> Champion's Bearing = (16 // 5) * 25 = +75%
        # (If incorrectly netted first, Degen would be 0 and sum would be 10 -> +50%!)
        ev = evaluate_full_shift(
            {"control": (gnosis,), "tp_1": (silverash, degen)},
            self.cfg_252,
        )
        # Eff: (20-15) + (25-15) + 75 = 90%
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 90.0)
        self.assertEqual(ev.rooms["tp_1"].effective_order_limit, 10 + 10)

    def test_closure_and_pepe_special_orders(self) -> None:
        closure = _make_op(self.db, "Closure")
        pepe = _make_op(self.db, "Pepe")
        shamare = _make_op(self.db, "Shamare")
        filler = _make_op(self.db, "12F", elite=0)

        # Closure alone: +10% eff, 2 Gold -> 1200 LMD, base 2.4h -> (1.1 / 2.4) * 1200 = 550 LMD/hr
        ev_c = evaluate_full_shift({"tp_1": (closure,)}, self.cfg_252)
        self.assertAlmostEqual(ev_c.rooms["tp_1"].lmd_per_hour, 550.0, places=3)
        self.assertAlmostEqual(ev_c.rooms["tp_1"].gold_consumed_per_hour, 1.1 / 2.4 * 2.0, places=4)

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
        # Viy: Training Lv3 -> 30%
        self.assertAlmostEqual(ev.rooms["fac_1"].efficiency_pct, 40.0 + 25.0 + 9.0 + 30.0)
        # Mechanist E2 at 12h: +30% (EXP only, so F_GOLD gets only +10% from 'I overslept')
        self.assertAlmostEqual(ev.rooms["fac_2"].efficiency_pct, 10.0)
        ev_short = evaluate_full_shift({"fac_2": (mechanist,)}, self.cfg_243, duration_hours=11.0)
        self.assertAlmostEqual(ev_short.rooms["fac_2"].efficiency_pct, 0.0)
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
        self.assertAlmostEqual(ev1.rooms["tp_1"].efficiency_pct, 17.0)
        self.assertAlmostEqual(ev1.rooms["dorm_1"].efficiency_pct, 3.5 + 0.26, places=3)
        self.assertAlmostEqual(ev1.rooms["dorm_1"].dorm_single_target_bonus, 0.75)

        # 2) Rathalos(2*2=4) + Kirin Yato(+8) -> Felvine=12 -> TRC TP: 5 + 3*12 = 41% + 7% (CC) = 48%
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
        self.assertAlmostEqual(ev2.rooms["tp_1"].efficiency_pct, 48.0)
        # Fuze(20% + cap 2) + Vermeil(cap 8 + 2 = 10 -> 10 * 2 = 20%) + Kirin Yato Soubo CC(+2%) = 42%
        self.assertAlmostEqual(ev2.rooms["fac_1"].efficiency_pct, 42.0)
        # Blitz: 20% + 0 IR + 5% * 1 Ursus Beverage = 25%
        self.assertAlmostEqual(ev2.rooms["office"].efficiency_pct, 25.0)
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
        self.assertAlmostEqual(ev3.rooms["fac_1"].efficiency_pct, 35.0)  # Marcille 30% + 5%
        self.assertAlmostEqual(ev3.rooms["tp_1"].efficiency_pct, 35.0)   # Chilchuck 30% + 5%
        self.assertAlmostEqual(ev3.rooms["reception"].efficiency_pct, 30.0)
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

        # Power: Friston-3 without Kal'tsit -> 10% (no +5% leak)
        # Power: Philae in cfg_243 (total_dorm_levels=20) -> 10% + 0.5*20 = 20% (not 20.5%)
        ev_pwr = evaluate_full_shift({"power_1": (friston,), "power_2": (philae,)}, self.cfg_243)
        self.assertAlmostEqual(ev_pwr.rooms["power_1"].efficiency_pct, 10.0)
        self.assertAlmostEqual(ev_pwr.rooms["power_2"].efficiency_pct, 20.0)

        # Reception: Harmonie paired with 2nd op -> 0% bonus, normal 2-op drain 0.95 (no +50%/+2 leak)
        ev_rec1 = evaluate_full_shift({"reception": (harmonie, filler)}, self.cfg_243)
        self.assertAlmostEqual(ev_rec1.rooms["reception"].efficiency_pct, 20.0)  # 12F +20% only
        self.assertAlmostEqual(ev_rec1.rooms["reception"].drains_per_hour[0], 0.95)

        # Reception: Surfer alone -> 10% base, normal 1-op drain 1.0 (no +15%/+0.5 leak)
        ev_rec2 = evaluate_full_shift({"reception": (surfer,)}, self.cfg_243)
        self.assertAlmostEqual(ev_rec2.rooms["reception"].efficiency_pct, 10.0)
        self.assertAlmostEqual(ev_rec2.rooms["reception"].drains_per_hour[0], 1.0)

        # Office: Lin in Lv.3 Office (2 extra slots) -> 20% + 2*10% = 40% (not 50%)
        ev_lin = evaluate_full_shift({"office": (lin,)}, self.cfg_243)
        self.assertAlmostEqual(ev_lin.rooms["office"].efficiency_pct, 40.0)

        # Office: Qanipalaat in Lv.3 Office (2 extra slots) -> 35%, drain 1.0 - 0.2 = 0.80 (not 0.70)
        ev_qan = evaluate_full_shift({"office": (qanipalaat,)}, self.cfg_243)
        self.assertAlmostEqual(ev_qan.rooms["office"].efficiency_pct, 35.0)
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

        # Taraxacum: E0 +20% + counts Sui operators in CC (Ling) and Dorm (Yu) -> 2 facilities * 4% = +8% -> 28%
        ev_sui = evaluate_full_shift(
            {"control": (ling,), "dorm_1": (yu,), "tp_1": (taraxacum,)},
            self.cfg_243,
        )
        self.assertAlmostEqual(ev_sui.rooms["tp_1"].efficiency_pct, 28.0)

    def test_kirara_order_flow_visualization_does_not_self_stack(self) -> None:
        from src.evaluator import build_full_base_context

        pozemka = _make_op(self.db, "Pozëmka", elite=2)
        tuye = _make_op(self.db, "Tuye", elite=2)
        kirara = _make_op(self.db, "Kirara", elite=2)
        assign = {"tp_1": (pozemka, tuye, kirara)}

        # cfg_252 has 3 Gold Factories + 1 Durin (Pozëmka) = 4 base lines -> Kirara adds +4 once (= 8, NOT 12)
        ctx = build_full_base_context(assign, self.cfg_252)
        self.assertEqual(ctx.total_gold_production_lines, 8)
        ev = evaluate_full_shift(assign, self.cfg_252)
        # Pozëmka: 5% * 8 = 40%; Tuye: 5% + 15% * 4 = 65%; Kirara: 5% -> 110.0% (NOT 160.0%)
        self.assertAlmostEqual(ev.rooms["tp_1"].efficiency_pct, 110.0)


if __name__ == "__main__":
    unittest.main()
