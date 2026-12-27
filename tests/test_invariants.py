"""DB-wide property-based invariant tests to catch evaluator, parser, and surrogate drift."""

from __future__ import annotations

import json
import unittest
from itertools import permutations
from pathlib import Path

from src.evaluator import (
    _compute_cc_drains_internal,
    evaluate_full_shift,
)
from src.full_base_optimizer import (
    _collect_stage1_syn_flags,
    generate_cc_power_regimes,
    generate_room_teams_full,
)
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


class FullBaseInvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cls.base_config = json.load(f)
        cls.db = load_operator_db(DB_PATH)
        cls.all_ops = _all_e2_roster(cls.db)
        cls.by_name = {op.name: op for op in cls.all_ops}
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
        cls.cfg_lv1_office = build_full_base_config(
            cls.base_config,
            tp_levels=[3, 3],
            gold_levels=[3, 3],
            exp_levels=[3, 3],
            power_levels=[3, 3, 3],
            dorm_levels=[5, 5, 5, 5],
            office_level=1,
        )

    def test_permutation_invariance_across_all_room_types(self) -> None:
        cases: list[tuple[str, dict, list[str], dict[str, tuple[OwnedOperator, ...]]]] = [
            # MANUFACTURE (Gold & EXP)
            ("fac_1", self.cfg_243, ["Weedy", "Passenger", "Purestream"], {}),
            ("fac_1", self.cfg_243, ["Weedy", "Eunectes", "Purestream"], {}),
            ("fac_3", self.cfg_243, ["Bubble", "Vermeil", "Vulcan"], {}),
            ("fac_3", self.cfg_243, ["Waai Fu", "Ceobe", "Mechanist"], {}),
            ("fac_1", self.cfg_243, ["Aroma", "Minimalist", "Waai Fu"], {}),
            ("fac_3", self.cfg_243, ["Tragodia", "Crownslayer", "FEater"], {}),
            ("fac_1", self.cfg_243, ["Fuze", "Vermeil", "Nasti"], {"control": (self.by_name["Tachanka"], self.by_name["Zima"])}),
            # TRADING
            ("tp_1", self.cfg_243, ["Proviso", "Shamare", "Tequila"], {}),
            ("tp_1", self.cfg_243, ["Degenbrecher", "SilverAsh", "Cliffheart"], {"control": (self.by_name["Gnosis"],)}),
            ("tp_1", self.cfg_243, ["Texas", "Lappland", "Exusiai"], {}),
            ("tp_1", self.cfg_243, ["Vigil", "Closure", "Bellone"], {}),
            ("tp_1", self.cfg_243, ["Mantra", "Taraxacum", "Violet Mizutsune Orchid"], {}),
            ("tp_1", self.cfg_243, ["Jaye", "SilverAsh", "Tequila"], {}),
            # CONTROL
            ("control", self.cfg_243, ["Ling", "Chongyue", "Dusk", "Swire", "Hoshiguma the Breacher"], {}),
            ("control", self.cfg_243, ["Ash", "Blitz", "Frost", "Tachanka", "Ela"], {}),
            ("control", self.cfg_243, ["Wiš'adel", "Civilight Eterna", "Amiya", "Gnosis", "Młynar"], {}),
            # MEETING
            ("reception", self.cfg_243, ["Valarqvin", "Typhon"], {}),
            ("reception", self.cfg_243, ["Surfer", "Franka"], {}),
            ("reception", self.cfg_243, ["Vulpisfoglia", "Suzuran"], {}),
            # DORMITORY
            ("dorm_1", self.cfg_243, ["Virtuosa", "Shining", "Coldshot", "Arene", "Senshi"], {}),
        ]

        for fid, cfg, names, fixed in cases:
            team = tuple(self.by_name[nm] for nm in names)
            perms = list(permutations(team))
            ref_assign = dict(fixed)
            ref_assign[fid] = perms[0]
            ref = evaluate_full_shift(ref_assign, cfg, duration_hours=24.0).rooms[fid]
            ref_drains = sorted(round(d, 5) for d in ref.drains_per_hour)

            for perm in perms[1:]:
                test_assign = dict(fixed)
                test_assign[fid] = perm
                cur = evaluate_full_shift(test_assign, cfg, duration_hours=24.0).rooms[fid]
                self.assertAlmostEqual(cur.efficiency_pct, ref.efficiency_pct, places=3, msg=f"{fid} {names}")
                self.assertAlmostEqual(cur.lmd_per_hour, ref.lmd_per_hour, places=3, msg=f"{fid} {names}")
                self.assertAlmostEqual(cur.gold_produced_per_hour, ref.gold_produced_per_hour, places=4, msg=f"{fid} {names}")
                self.assertAlmostEqual(cur.exp_per_hour, ref.exp_per_hour, places=3, msg=f"{fid} {names}")
                self.assertAlmostEqual(cur.max_drain_per_hour, ref.max_drain_per_hour, places=5, msg=f"{fid} {names}")
                self.assertEqual(cur.effective_order_limit, ref.effective_order_limit, msg=f"{fid} {names}")
                self.assertEqual(cur.effective_capacity, ref.effective_capacity, msg=f"{fid} {names}")
                self.assertEqual(sorted(round(d, 5) for d in cur.drains_per_hour), ref_drains, msg=f"{fid} {names}")

    def test_power_room_sum_equals_token_drone_total(self) -> None:
        power_ops = [op for op in self.all_ops if op.skills_for_room("POWER")]
        self.assertGreaterEqual(len(power_ops), 30)

        for cfg in (self.cfg_252, self.cfg_243):
            p_ids = [p["id"] for p in cfg["facilities"]["power_plants"]]
            # Every single POWER operator solo
            for op in power_ops:
                ev = evaluate_full_shift({p_ids[0]: (op,)}, cfg, duration_hours=24.0)
                room_sum = sum(ev.rooms[pid].efficiency_pct for pid in p_ids)
                self.assertAlmostEqual(
                    room_sum,
                    ev.tokens.drone_speed_bonus_pct,
                    places=2,
                    msg=f"Power mismatch for {op.name} in {cfg.get('layout_name')}",
                )

            # Triggered conditional Power setups
            triggered = [
                {"control": (self.by_name["Kal'tsit"],), p_ids[0]: (self.by_name["Friston-3"],)},
                {"training": (self.by_name["Logos"],), p_ids[0]: (self.by_name["PhonoR-0"],)},
                {p_ids[0]: (self.by_name["GALLUS²"],), p_ids[1]: (self.by_name["Lancet-2"],)},
                {p_ids[0]: (self.by_name["CONFESS-47"],), p_ids[1]: (self.by_name["Exusiai"],)},
                {p_ids[0]: (self.by_name["Greyy the Lightningbearer"],), p_ids[1]: (self.by_name["Spuria"],)},
            ]
            for assign in triggered:
                ev = evaluate_full_shift(assign, cfg, duration_hours=24.0)
                room_sum = sum(ev.rooms[pid].efficiency_pct for pid in p_ids)
                self.assertAlmostEqual(room_sum, ev.tokens.drone_speed_bonus_pct, places=2, msg=f"Triggered mismatch: {assign}")

    def test_conditional_skills_do_not_leak_when_untriggered(self) -> None:
        # Power conditional robots alone -> 10.0% only
        for name in ("Friston-3", "PhonoR-0", "GALLUS²", "CONFESS-47"):
            ev = evaluate_full_shift({"power_1": (self.by_name[name],)}, self.cfg_243)
            self.assertAlmostEqual(ev.rooms["power_1"].efficiency_pct, 10.0, msg=name)

        # Office extra-slot scalers in Lv.1 Office (0 extra slots) -> exact base efficiency & base drain
        # Lin E0 (hire_spd_cost[111]) has +20% and -0.25 morale/hr -> 0.75/hr
        ev_lin = evaluate_full_shift({"office": (self.by_name["Lin"],)}, self.cfg_lv1_office)
        self.assertAlmostEqual(ev_lin.rooms["office"].efficiency_pct, 20.0)
        self.assertAlmostEqual(ev_lin.rooms["office"].drains_per_hour[0], 0.75)
        ev_qan = evaluate_full_shift({"office": (self.by_name["Qanipalaat"],)}, self.cfg_lv1_office)
        self.assertAlmostEqual(ev_qan.rooms["office"].efficiency_pct, 35.0)
        self.assertAlmostEqual(ev_qan.rooms["office"].drains_per_hour[0], 1.0)

        # Solo Reception ops paired with a neutral op (0 clue speed, no solo skill) -> 0% bonus, 0.95 drain
        neutral = self.by_name["Amiya"]
        for name in ("Harmonie", "Ho'olheyak", "Odda", "Ripresa", "Kazemaru"):
            expected_base = 15.0 if name == "Kazemaru" else 0.0
            ev = evaluate_full_shift({"reception": (self.by_name[name], neutral)}, self.cfg_243)
            self.assertAlmostEqual(ev.rooms["reception"].efficiency_pct, expected_base, msg=name)
            self.assertAlmostEqual(ev.rooms["reception"].drains_per_hour[0], 0.95, msg=name)

        # Partner / faction / exchange / token Reception ops without triggers
        untriggered_rec = [
            ("Valarqvin", 10.0, 1.0),
            ("Vulpisfoglia", 20.0, 1.0),
            ("Typhon", 10.0, 1.0),
            ("Surfer", 10.0, 1.0),
            ("Sankta Miksaparato", 20.0, 1.0),
            ("Rhodes Island Recon", 0.0, 1.0),
            ("Caper", 10.0, 1.0),
            ("Cairn", 0.0, 1.0),
            ("Laios", 20.0, 1.0),
        ]
        for name, exp_eff, exp_drain in untriggered_rec:
            ev = evaluate_full_shift({"reception": (self.by_name[name],)}, self.cfg_243)
            self.assertAlmostEqual(ev.rooms["reception"].efficiency_pct, exp_eff, msg=name)
            self.assertAlmostEqual(ev.rooms["reception"].drains_per_hour[0], exp_drain, msg=name)

        ev_ws = evaluate_full_shift({"reception": (self.by_name["Windscoot"],)}, self.cfg_lv1_office)
        self.assertAlmostEqual(ev_ws.rooms["reception"].efficiency_pct, 0.0)
        self.assertAlmostEqual(ev_ws.rooms["reception"].drains_per_hour[0], 1.0)

        # Virtuosa + Whisperain without Ebenholz -> PI is NOT converted to SR
        ev_v = evaluate_full_shift(
            {"office": (self.by_name["Whisperain"],), "dorm_1": (self.by_name["Virtuosa"],)},
            self.cfg_243,
        )
        self.assertFalse(ev_v.tokens.ebenholz_converts_pi)
        self.assertAlmostEqual(ev_v.rooms["dorm_1"].efficiency_pct, 3.70, places=3)

    def test_cc_recovery_monotonicity_never_increases_drain(self) -> None:
        neutral = self.by_name["12F"]

        # Targeted synergy/reset CC monotonicity checks
        pairs: list[tuple[list[str], str]] = [
            (["Chongyue", "Dusk"], "Ling"),
            (["Lee", "Aak"], "Hung"),
            (["SilverAsh the Reignfrost"], "Gnosis"),
            (["Ash", "Blitz", "Frost"], "Tachanka"),
            (["Swire"], "Ch'en"),
            (["Zima"], "Rosa"),
            (["Amiya"], "Civilight Eterna"),
        ]
        for base_names, helper_name in pairs:
            base_team = tuple(self.by_name[nm] for nm in base_names)
            with_neutral = base_team + (neutral,)
            with_helper = base_team + (self.by_name[helper_name],)
            drains_n, _ = _compute_cc_drains_internal(with_neutral, 0, 0, self.cfg_243)
            drains_h, _ = _compute_cc_drains_internal(with_helper, 0, 0, self.cfg_243)
            for idx, nm in enumerate(base_names):
                self.assertLessEqual(
                    drains_h[idx],
                    drains_n[idx] + 1e-6,
                    f"Adding {helper_name} increased drain of {nm}: {drains_n[idx]} -> {drains_h[idx]}",
                )

        # Every generic control_mp_cost[*] operator must reduce drain vs a neutral op
        base_drains, _ = _compute_cc_drains_internal((self.by_name["Swire"], neutral), 0, 0, self.cfg_243)
        for op in self.all_ops:
            if any(sk.buff_id.startswith("control_mp_cost[") for sk in op.skills_for_room("CONTROL")):
                test_drains, _ = _compute_cc_drains_internal((self.by_name["Swire"], op), 0, 0, self.cfg_243)
                self.assertLessEqual(
                    test_drains[0],
                    base_drains[0] + 1e-6,
                    f"{op.name} (control_mp_cost) failed monotonicity: {base_drains[0]} -> {test_drains[0]}",
                )

    def test_milp_surrogate_matches_exact_simulator_in_isolation(self) -> None:
        syn_flags = _collect_stage1_syn_flags(self.all_ops)
        regs = generate_cc_power_regimes(self.all_ops, self.cfg_243, max_regimes=10)
        wanted = {"global_babel", "karlan_global", "automation_eunectes", "sui_wp", "minimal_clean"}
        selected_regs = [r for r in regs if any(r.name.startswith(w) for w in wanted)]
        self.assertGreaterEqual(len(selected_regs), 3)

        fac_by_id = {
            f["id"]: f
            for f in self.cfg_243["facilities"]["trading_posts"] + self.cfg_243["facilities"]["factories"]
        }
        power_ids = [p["id"] for p in self.cfg_243["facilities"]["power_plants"]]

        for reg in selected_regs:
            for fid in ("tp_1", "fac_1", "fac_3"):
                fac = fac_by_id[fid]
                teams = generate_room_teams_full(
                    self.all_ops,
                    fac,
                    reg.tokens,
                    self.cfg_243,
                    syn_flags,
                    excluded_ids=reg.reserved_ids,
                    duration_hours=24.0,
                    max_teams=80,
                    regime_elite_facs=reg.regime_elite_facs,
                    regime_sui_facs=reg.regime_sui_facs,
                )
                for tc in teams[:15]:
                    assign = {"control": reg.cc_ops}
                    for pid in power_ids:
                        assign[pid] = reg.power_assignments.get(pid, ())
                    assign[fid] = tc.operators
                    ev = evaluate_full_shift(assign, self.cfg_243, duration_hours=24.0).rooms[fid]
                    self.assertAlmostEqual(
                        tc.lmd_per_hour,
                        ev.lmd_per_hour,
                        places=2,
                        msg=f"LMD mismatch in {reg.name}/{fid}: {[o.name for o in tc.operators]}",
                    )
                    self.assertAlmostEqual(
                        tc.gold_prod_per_hour,
                        ev.gold_produced_per_hour,
                        places=3,
                        msg=f"Gold mismatch in {reg.name}/{fid}: {[o.name for o in tc.operators]}",
                    )
                    self.assertAlmostEqual(
                        tc.exp_per_hour,
                        ev.exp_per_hour,
                        places=2,
                        msg=f"EXP mismatch in {reg.name}/{fid}: {[o.name for o in tc.operators]}",
                    )
                    self.assertAlmostEqual(
                        tc.max_drain,
                        ev.max_drain_per_hour,
                        places=4,
                        msg=f"Drain mismatch in {reg.name}/{fid}: {[o.name for o in tc.operators]}",
                    )


if __name__ == "__main__":
    unittest.main()
