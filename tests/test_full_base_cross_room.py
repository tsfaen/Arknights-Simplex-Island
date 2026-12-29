"""Unit and integration tests for Office, Reception, and Dormitory cross-room token chains."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.full_base_optimizer import optimize_two_shifts_stage2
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


def _generic_fillers(db: dict[str, dict], exclude: set[str], count: int) -> list[OwnedOperator]:
    out: list[OwnedOperator] = []
    for cid, o in db.items():
        if o["name"] in exclude:
            continue
        rarity = int(o["rarity"])
        max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
        skills = resolve_active_skills(o["base_skills"], elite=max_elite, level=30)
        if any(sk.room_type in ("TRADING", "MANUFACTURE", "CONTROL", "POWER", "HIRE", "MEETING", "DORMITORY") for sk in skills):
            continue
        out.append(_make_op(db, o["name"]))
        if len(out) >= count:
            break
    # Fallback: add any remaining operators not in exclude
    if len(out) < count:
        seen = exclude | {op.name for op in out}
        for _cid, o in db.items():
            if o["name"] in seen:
                continue
            out.append(_make_op(db, o["name"]))
            seen.add(o["name"])
            if len(out) >= count:
                break
    return out


class FullBaseCrossRoomTests(unittest.TestCase):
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

    def test_stage2_discovers_rosmontis_pi_chain(self) -> None:
        core_names = [
            "Whisperain", "Iris", "Czerny", "Rosmontis", "Ebenholz",
            "Swire", "Hoshiguma the Breacher", "Goldenglow",
        ]
        roster = [_make_op(self.db, nm) for nm in core_names]
        roster.extend(_generic_fillers(self.db, set(core_names), 30))
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        ev = optimize_two_shifts_stage2(roster, cfg, mode="greedy_shift_a").shift_a
        self.assertEqual(ev.rooms["office"].operators[0].name, "Whisperain")
        dorm_names = {op.name for d in cfg["facilities"]["dormitories"] for op in ev.rooms[d["id"]].operators}
        self.assertIn("Iris", dorm_names)
        self.assertIn("Czerny", dorm_names)
        self.assertIn("Rosmontis", {op.name for op in ev.rooms["fac_1"].operators})
        # Whisperain(20) + Iris(5) + Czerny(5) + Rosmontis(20) = 50+ PI
        self.assertGreaterEqual(ev.tokens.perception_info, 50)
        self.assertGreaterEqual(ev.rooms["fac_1"].efficiency_pct, 50.0)

    def test_stage2_discovers_worldly_plight_mr_nothing_chain(self) -> None:
        core_names = [
            "Mulberry", "Chongyue", "Ling", "Dusk", "Mr. Nothing", "Shu", "Jieyun",
            "Swire", "Hoshiguma the Breacher", "Goldenglow",
        ]
        roster = [_make_op(self.db, nm) for nm in core_names]
        roster.extend(_generic_fillers(self.db, set(core_names), 30))
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        ev = optimize_two_shifts_stage2(roster, cfg, mode="greedy_shift_a").shift_a
        self.assertEqual(ev.rooms["office"].operators[0].name, "Mulberry")
        self.assertIn("Mr. Nothing", {op.name for op in ev.rooms["tp_1"].operators})
        self.assertGreaterEqual(ev.tokens.worldly_plight, 55)
        self.assertGreaterEqual(ev.rooms["tp_1"].efficiency_pct, 55.0)

    def test_stage2_discovers_bassline_virtuosa_and_senshi_meal(self) -> None:
        core_names = [
            "Bassline", "Virtuosa", "Senshi", "Ebenholz", "Marcille", "Chilchuck", "Laios",
            "Goldenglow",
        ]
        roster = [_make_op(self.db, nm) for nm in core_names]
        roster.extend(_generic_fillers(self.db, set(core_names), 30))
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        ev = optimize_two_shifts_stage2(roster, cfg, mode="greedy_shift_a").shift_a
        self.assertEqual(ev.rooms["office"].operators[0].name, "Bassline")
        dorm_names = {op.name for d in cfg["facilities"]["dormitories"] for op in ev.rooms[d["id"]].operators}
        self.assertIn("Virtuosa", dorm_names)
        self.assertIn("Senshi", dorm_names)
        self.assertEqual(ev.tokens.monster_meal, 5)
        self.assertGreaterEqual(ev.tokens.soundless_resonance, 35)
        self.assertIn("Laios", {op.name for op in ev.rooms["reception"].operators})

    def test_stage2_small_roster_dorm_cap_is_honest(self) -> None:
        # Only 12 operators total; working rooms take 5 (CC) + 1 (Power) + 1 (Office) + 1 (TP) + 1 (Fac) = 9
        # So at most 3 real operators can rest in Dormitories (never fabricated to 20!)
        core_names = [
            "Whisperain", "Rosmontis", "Ebenholz", "Iris", "Czerny", "12F",
            "Goldenglow", "Amiya", "Swire", "Kal'tsit", "Dobermann", "Nearl",
        ]
        roster = [_make_op(self.db, nm) for nm in core_names]
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[1],
            gold_levels=[1],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
            reception_level=1,
        )
        cfg["facilities"]["reception"]["max_operators"] = 0
        ev = optimize_two_shifts_stage2(roster, cfg, mode="greedy_shift_a").shift_a
        dorm_ids = [op.char_id for d in cfg["facilities"]["dormitories"] for op in ev.rooms[d["id"]].operators]
        work_ids = [
            op.char_id
            for fid in ("control", "power_1", "office", "tp_1", "fac_1")
            for op in ev.rooms[fid].operators
        ]
        self.assertEqual(len(dorm_ids), ev.tokens.dorm_operators_count)
        self.assertLessEqual(ev.tokens.dorm_operators_count, len(roster) - len(work_ids))
        self.assertTrue(set(dorm_ids).isdisjoint(set(work_ids)))

    def test_cross_room_gladiia_cyclic_morale_sustainability(self) -> None:
        from src.cyclic_optimizer import optimize_cyclic_three_shifts

        core_names = [
            "Gladiia", "Skadi", "Ulpianus", "Specter", "Andreana", "Underflow",
            "Dobermann", "Scavenger", "Nearl", "Projekt Red", "Goldenglow", "Greyy",
        ]
        roster = [_make_op(self.db, nm) for nm in core_names]
        roster.extend(_generic_fillers(self.db, set(core_names), 28))
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3, 3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        ev_8 = optimize_cyclic_three_shifts(roster, cfg, shift_hours=8.0)
        self.assertTrue(ev_8.steady_state_feasible, f"3x8h violations: {ev_8.morale_violations}")
        self.assertEqual(ev_8.morale_violations, ())

        ev_12 = optimize_cyclic_three_shifts(roster, cfg, shift_hours=12.0)
        self.assertTrue(ev_12.steady_state_feasible, f"3x12h violations: {ev_12.morale_violations}")
        self.assertEqual(ev_12.morale_violations, ())

    def test_cross_room_pozemka_tuye_durins_split_tp(self) -> None:
        from src.evaluator import evaluate_full_shift
        from src.full_base_optimizer import (
            _build_local_team_context,
            _clean_full_base_context,
            _solve_milp_model_stage2,
            generate_room_teams_full,
        )
        from src.optimizer import _group_room_templates

        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[2, 3],
            gold_levels=[3, 3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        proviso = _make_op(self.db, "Proviso")
        tuye = _make_op(self.db, "Tuye")
        pozemka = _make_op(self.db, "Pozëmka")
        myrtle = _make_op(self.db, "Myrtle")
        durin = _make_op(self.db, "Durin", elite=0)
        minimalist = _make_op(self.db, "Minimalist")
        roster = [proviso, tuye, pozemka, myrtle, durin, minimalist]
        roster.extend(_generic_fillers(self.db, {o.name for o in roster}, 12))

        from src.full_base_optimizer import _evaluate_stage2_regime
        reg = _evaluate_stage2_regime(
            name="test_poz",
            cc_ops=(),
            power_assignments={"power_1": ()},
            office_ops=(),
            reception_ops=(),
            dorm_dedicated=[],
            assumed_dorm_count=0,
            config=cfg,
        )
        templates = _group_room_templates(cfg["facilities"]["trading_posts"] + cfg["facilities"]["factories"])
        from src.skills import collect_roster_partner_requirements
        syn = collect_roster_partner_requirements(roster)
        teams_a = {
            tpl.key: generate_room_teams_full(roster, tpl.representative, reg.tokens, cfg, syn, duration_hours=12.0, max_teams=60)
            for tpl in templates
        }
        sol = _solve_milp_model_stage2(
            templates, teams_a, teams_a, {}, {}, w_a=1.0, w_b=0.0, config=cfg, gold_mode="uncapped",
            solve_a=True, solve_b=False, reg_a=reg, duration_a=12.0, time_limit_ms=5000,
        )
        self.assertIsNotNone(sol)
        assign_a, _ = sol
        ev = evaluate_full_shift(assign_a, cfg, duration_hours=12.0)
        # All 4 Durins (Pozëmka, Myrtle, Durin, Minimalist) should be placed to max Pozëmka + cross-TP Tuye
        self.assertEqual(ev.tokens.durin_in_base, 4)
        self.assertIn("Tuye", {o.name for o in ev.rooms["tp_1"].operators})
        self.assertIn("Proviso", {o.name for o in ev.rooms["tp_1"].operators})
        self.assertIn("Pozëmka", {o.name for o in ev.rooms["tp_2"].operators})
        self.assertEqual(ev.rooms["tp_1"].efficiency_pct, 52.0)  # Tuye(5 + 15*3 = 50%) + 2% innate

    def test_cross_room_muelsyse_nasti_rhine_and_vigil_reception_bellone(self) -> None:
        from src.evaluator import evaluate_full_shift
        from src.full_base_optimizer import (
            _build_free_support_candidates,
            _evaluate_stage2_regime,
            _solve_milp_model_stage2,
            generate_room_teams_full,
        )
        from src.optimizer import _group_room_templates

        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        muelsyse = _make_op(self.db, "Muelsyse")
        nasti = _make_op(self.db, "Nasti")
        ifrit = _make_op(self.db, "Ifrit")
        saria = _make_op(self.db, "Saria")
        mayer = _make_op(self.db, "Mayer")
        vigil = _make_op(self.db, "Vigil")
        bellone = _make_op(self.db, "Bellone")
        mantra = _make_op(self.db, "Mantra")
        taraxacum = _make_op(self.db, "Taraxacum")
        rosmontis = _make_op(self.db, "Rosmontis")
        ling = _make_op(self.db, "Ling")
        roster = [muelsyse, nasti, ifrit, saria, mayer, vigil, bellone, mantra, taraxacum, rosmontis, ling]
        roster.extend(_generic_fillers(self.db, {o.name for o in roster}, 10))

        reg = _evaluate_stage2_regime(
            name="test_cr",
            cc_ops=(),
            power_assignments={"power_1": ()},
            office_ops=(),
            reception_ops=(),
            dorm_dedicated=[],
            assumed_dorm_count=0,
            config=cfg,
        )
        templates = _group_room_templates(cfg["facilities"]["trading_posts"] + cfg["facilities"]["factories"])
        from src.skills import collect_roster_partner_requirements
        syn = collect_roster_partner_requirements(roster)
        teams_a = {
            tpl.key: generate_room_teams_full(roster, tpl.representative, reg.tokens, cfg, syn, duration_hours=12.0, max_teams=80)
            for tpl in templates
        }
        fp, fo, fr = _build_free_support_candidates(
            reg, roster, cfg, 12.0,
            has_free_office=True, has_free_rec=True, free_power_ids=["power_1"], disallow_bots_in_power=False,
        )
        sol = _solve_milp_model_stage2(
            templates, teams_a, teams_a, {}, {}, w_a=1.0, w_b=0.0, config=cfg, gold_mode="uncapped",
            solve_a=True, solve_b=False,
            free_power_a=fp, free_power_slots_a=["power_1"], free_office_a=fo, free_rec_a=fr,
            reg_a=reg, duration_a=12.0, time_limit_ms=6000, return_support=True,
        )
        self.assertIsNotNone(sol)
        assign_a, _b, sup_a, _sb = sol
        merged = dict(assign_a)
        merged.update(sup_a)
        ev = evaluate_full_shift(merged, cfg, duration_hours=12.0)
        # Vigil in Reception or TP triggers Bellone +10% in TP; Mantra sees Elite facilities; Muelsyse scales with Rhine
        self.assertIn("Vigil", {o.name for o in ev.rooms["reception"].operators} | {o.name for o in ev.rooms["tp_1"].operators})
        self.assertIn("Bellone", {o.name for o in ev.rooms["tp_1"].operators})
        self.assertIn("Nasti", {o.name for o in ev.rooms["fac_1"].operators})
        self.assertGreaterEqual(ev.tokens.rhine_in_base, 3)
        if any(o.name == "Muelsyse" for o in ev.rooms["power_1"].operators):
            self.assertGreaterEqual(ev.rooms["power_1"].efficiency_pct, 21.0)

    def test_alanna_bots_pudding_fiammetta_and_office_clue_couplings(self) -> None:
        from src.full_base_optimizer import (
            _build_free_support_candidates,
            _discover_dorm_token_ops,
            _evaluate_stage2_regime,
            _owned_token_demand,
            _solve_milp_model_stage2,
            _strip_unlocked_support,
            generate_room_teams_full,
        )
        from src.optimizer import _group_room_templates

        # 1. Fiammetta demand for Sankta Miksaparato + Monster Meal demand for Laios
        miksa = _make_op(self.db, "Sankta Miksaparato", elite=2)
        fiam = _make_op(self.db, "Fiammetta", elite=2)
        laios = _make_op(self.db, "Laios", elite=2)
        senshi = _make_op(self.db, "Senshi", elite=2)
        dem = _owned_token_demand([miksa, fiam, laios, senshi])
        self.assertIn("fiammetta", dem)
        self.assertIn("mm", dem)
        dorm_holders = _discover_dorm_token_ops([miksa, fiam, laios, senshi], demand=dem)
        holder_names = {o.name for o in dorm_holders}
        self.assertIn("Fiammetta", holder_names)
        self.assertIn("Senshi", holder_names)

        # 2. Pudding in CC preserves 2 Operation Platforms in _strip_unlocked_support
        cfg_2pp = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        pudding = _make_op(self.db, "Pudding", elite=1)
        lancet = _make_op(self.db, "Lancet-2", elite=0)
        castle = _make_op(self.db, "Castle-3", elite=0)
        reg_pud = _evaluate_stage2_regime(
            name="pudding_2bot",
            cc_ops=(pudding,),
            power_assignments={"power_1": (lancet,), "power_2": (castle,)},
            office_ops=(),
            reception_ops=(),
            dorm_dedicated=[],
            assumed_dorm_count=0,
            config=cfg_2pp,
        )
        stripped = _strip_unlocked_support(reg_pud, [pudding, lancet, castle], cfg_2pp, set())
        self.assertEqual(stripped.tokens.power_operation_platforms, 2)
        self.assertAlmostEqual(stripped.tokens.cc_global_fac_eff, 2.0)

        # 3. Alanna Gold FAC couples with free Operation Platforms in PP
        alanna = _make_op(self.db, "Alanna", elite=2)
        cfg_1pp = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        greyy = _make_op(self.db, "Greyy", elite=0)
        roster_al = [alanna, castle, greyy] + _generic_fillers(self.db, {"Alanna", "Castle-3", "Greyy"}, 6)
        reg_empty = _evaluate_stage2_regime(
            name="al_test",
            cc_ops=(),
            power_assignments={"power_1": ()},
            office_ops=(),
            reception_ops=(),
            dorm_dedicated=[],
            assumed_dorm_count=0,
            config=cfg_1pp,
        )
        from src.skills import EMPTY_PARTNER_REQUIREMENTS
        tpls = _group_room_templates(cfg_1pp["facilities"]["factories"])
        teams_a = {
            tpl.key: generate_room_teams_full(
                roster_al, tpl.representative, reg_empty.tokens, cfg_1pp, EMPTY_PARTNER_REQUIREMENTS, duration_hours=12.0, max_teams=40
            )
            for tpl in tpls
        }
        fp, fo, fr = _build_free_support_candidates(
            reg_empty, roster_al, cfg_1pp, 12.0,
            has_free_office=True, has_free_rec=False, free_power_ids=["power_1"], disallow_bots_in_power=False,
        )
        self.assertTrue(any(c.is_operation_platform for c in fp))
        sol = _solve_milp_model_stage2(
            tpls, teams_a, teams_a, {}, {}, w_a=1.0, w_b=0.0, config=cfg_1pp, gold_mode="uncapped",
            solve_a=True, solve_b=False,
            free_power_a=fp, free_power_slots_a=["power_1"], free_office_a=fo, free_rec_a=fr,
            reg_a=reg_empty, duration_a=12.0, time_limit_ms=4000, return_support=True,
        )
        self.assertIsNotNone(sol)
        assign_a, _b, sup_a, _sb = sol
        self.assertIn("Alanna", {o.name for o in assign_a["fac_1"]})
        self.assertIn("Castle-3", {o.name for o in sup_a["power_1"]})

        # 4. HR Office clue speed breaks ties in favor of Tsukinogi over equal-speed non-clue operator
        tsukinogi = _make_op(self.db, "Tsukinogi", elite=2)  # 35% + 5% innate + 10% RR in Lv3 Office
        fp_o, fo_o, _fr_o = _build_free_support_candidates(
            reg_empty, [tsukinogi], cfg_1pp, 12.0,
            has_free_office=True, has_free_rec=False, free_power_ids=[], disallow_bots_in_power=False,
        )
        self.assertEqual(len(fo_o), 1)
        self.assertAlmostEqual(fo_o[0].office_clue_speed_pct, 10.0)


if __name__ == "__main__":
    unittest.main()
