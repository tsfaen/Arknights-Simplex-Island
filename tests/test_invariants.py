"""DB-wide property-based invariant tests to catch evaluator, parser, and surrogate drift."""

from __future__ import annotations

import json
import unittest
from itertools import permutations
from pathlib import Path

from src.cyclic_optimizer import optimize_cyclic_three_shifts
from src.evaluator import (
    _compute_cc_drains_internal,
    evaluate_full_cyclic_schedule,
    evaluate_full_shift,
)
from src.full_base_optimizer import (
    _clean_full_base_context,
    _compute_stage2_team_extras,
    _evaluate_stage2_regime,
    _evaluate_team_candidate_full,
    _make_dummy_dorm_op,
    _pack_dormitories,
    generate_cc_power_regimes,
    generate_room_teams_full,
    generate_stage2_regimes,
    optimize_two_shifts_stage2,
)
from src.layout import build_full_base_config
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills
from src.skills import collect_roster_partner_requirements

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
        # Power conditional robots alone -> 10.0% + 5.0% innate = 15.0%
        for name in ("Friston-3", "PhonoR-0", "GALLUS²", "CONFESS-47"):
            ev = evaluate_full_shift({"power_1": (self.by_name[name],)}, self.cfg_243)
            self.assertAlmostEqual(ev.rooms["power_1"].efficiency_pct, 15.0, msg=name)

        # Office extra-slot scalers in Lv.1 Office (0 extra slots) -> exact base efficiency + 5% innate & base drain
        # Lin E0 (hire_spd_cost[111]) has +20% and -0.25 morale/hr -> 0.75/hr
        ev_lin = evaluate_full_shift({"office": (self.by_name["Lin"],)}, self.cfg_lv1_office)
        self.assertAlmostEqual(ev_lin.rooms["office"].efficiency_pct, 25.0)
        self.assertAlmostEqual(ev_lin.rooms["office"].drains_per_hour[0], 0.75)
        ev_qan = evaluate_full_shift({"office": (self.by_name["Qanipalaat"],)}, self.cfg_lv1_office)
        self.assertAlmostEqual(ev_qan.rooms["office"].efficiency_pct, 40.0)
        self.assertAlmostEqual(ev_qan.rooms["office"].drains_per_hour[0], 1.0)

        # Solo Reception ops paired with a neutral op (0 clue speed, no solo skill) -> skill + innate + Lv3 RR(11) + 4k amb(15)
        from src.skills import reception_operator_innate_pct, reception_room_and_ambience_pct
        rr_amb = reception_room_and_ambience_pct(3, 20)
        neutral = self.by_name["Amiya"]
        for name in ("Harmonie", "Ho'olheyak", "Odda", "Ripresa", "Kazemaru"):
            op = self.by_name[name]
            expected_base = (
                (15.0 if name == "Kazemaru" else 0.0)
                + reception_operator_innate_pct(op.rarity, op.elite)
                + reception_operator_innate_pct(neutral.rarity, neutral.elite)
                + rr_amb
            )
            ev = evaluate_full_shift({"reception": (op, neutral)}, self.cfg_243)
            self.assertAlmostEqual(ev.rooms["reception"].efficiency_pct, expected_base, msg=name)
            self.assertAlmostEqual(ev.rooms["reception"].drains_per_hour[0], 1.0, msg=name)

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
        for name, exp_skill, exp_drain in untriggered_rec:
            op = self.by_name[name]
            exp_eff = exp_skill + reception_operator_innate_pct(op.rarity, op.elite) + rr_amb
            ev = evaluate_full_shift({"reception": (op,)}, self.cfg_243)
            self.assertAlmostEqual(ev.rooms["reception"].efficiency_pct, exp_eff, msg=name)
            self.assertAlmostEqual(ev.rooms["reception"].drains_per_hour[0], exp_drain, msg=name)

        ws = self.by_name["Windscoot"]
        ev_ws = evaluate_full_shift({"reception": (ws,)}, self.cfg_lv1_office)
        exp_ws = reception_operator_innate_pct(ws.rarity, ws.elite) + reception_room_and_ambience_pct(
            int(self.cfg_lv1_office["facilities"]["reception"]["level"]),
            sum(int(d["level"]) for d in self.cfg_lv1_office["facilities"]["dormitories"]),
        )
        self.assertAlmostEqual(ev_ws.rooms["reception"].efficiency_pct, exp_ws)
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
        syn_flags = collect_roster_partner_requirements(self.all_ops)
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

    def test_stage2_surrogate_and_dorm_disjointness_invariants(self) -> None:
        syn_flags = collect_roster_partner_requirements(self.all_ops)
        regs = generate_stage2_regimes(self.all_ops, self.cfg_243, max_regimes=6)
        fac_by_id = {
            f["id"]: f
            for f in self.cfg_243["facilities"]["trading_posts"] + self.cfg_243["facilities"]["factories"]
        }
        power_ids = [p["id"] for p in self.cfg_243["facilities"]["power_plants"]]
        dorm_defs = self.cfg_243["facilities"]["dormitories"]

        # Verify isolated Stage 2 TeamCandidate matches evaluate_full_shift with exact assumed dorm count
        for reg in regs[:3]:
            dedicated = [op for ops in reg.dorm_token_ops.values() for op in ops]
            filler_need = max(0, reg.assumed_dorm_count - len(dedicated))
            base_assign: dict[str, tuple[OwnedOperator, ...]] = {
                "control": reg.cc_ops,
                "office": reg.office_ops,
                "reception": reg.reception_ops,
            }
            for pid in power_ids:
                base_assign[pid] = reg.power_assignments.get(pid, ())
            for d_def in dorm_defs:
                base_assign[d_def["id"]] = reg.dorm_token_ops.get(d_def["id"], ())

            dummies = [_make_dummy_dorm_op(i) for i in range(filler_need)]
            packed = _pack_dormitories(dorm_defs, dedicated, dummies, max_total_override=reg.assumed_dorm_count)
            base_assign.update(packed)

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
                for tc in teams[:10]:
                    assign = dict(base_assign)
                    assign[fid] = tc.operators
                    ev = evaluate_full_shift(assign, self.cfg_243, duration_hours=24.0).rooms[fid]
                    self.assertAlmostEqual(tc.lmd_per_hour, ev.lmd_per_hour, places=2, msg=f"{reg.name}/{fid}")
                    self.assertAlmostEqual(tc.gold_prod_per_hour, ev.gold_produced_per_hour, places=3, msg=f"{reg.name}/{fid}")
                    self.assertAlmostEqual(tc.exp_per_hour, ev.exp_per_hour, places=2, msg=f"{reg.name}/{fid}")
                    self.assertAlmostEqual(tc.max_drain, ev.max_drain_per_hour, places=4, msg=f"{reg.name}/{fid}")

        # Verify Stage2TeamExtras cross-room deltas match evaluate_full_shift exactly
        by_name = {op.name: op for op in self.all_ops}
        eun_reg = next(r for r in regs if r.name.startswith("automation_eunectes"))
        eun_ded = [op for ops in eun_reg.dorm_token_ops.values() for op in ops]
        eun_dummies = [_make_dummy_dorm_op(i) for i in range(max(0, eun_reg.assumed_dorm_count - len(eun_ded)))]
        eun_packed = _pack_dormitories(dorm_defs, eun_ded, eun_dummies, max_total_override=eun_reg.assumed_dorm_count)
        tp_combo = (by_name["Ebenholz"], by_name["Proviso"], by_name["Shamare"])
        fac_combo = (by_name["Rosmontis"], by_name["Aroma"], by_name["Gravel"])
        eun_ctx = _clean_full_base_context(self.cfg_243, eun_reg.tokens, eun_reg.regime_elite_facs, eun_reg.regime_sui_facs)
        re_assign: dict[str, tuple[OwnedOperator, ...]] = {
            "control": eun_reg.cc_ops,
            "office": eun_reg.office_ops,
            "reception": eun_reg.reception_ops,
            **eun_reg.power_assignments,
            **eun_packed,
            "tp_1": tp_combo,
            "fac_1": fac_combo,
        }
        for dur in (24.0, 20.0):
            tc_tp = _evaluate_team_candidate_full(fac_by_id["tp_1"], tp_combo, eun_ctx, self.cfg_243, dur)
            tc_fac = _evaluate_team_candidate_full(fac_by_id["fac_1"], fac_combo, eun_ctx, self.cfg_243, dur)
            ex_tp = _compute_stage2_team_extras(
                [tc_tp], fac_by_id["tp_1"], eun_reg.tokens, self.cfg_243, dur, eun_reg.regime_elite_facs, eun_reg.regime_sui_facs
            )[tc_tp.op_ids]
            ex_fac = _compute_stage2_team_extras(
                [tc_fac], fac_by_id["fac_1"], eun_reg.tokens, self.cfg_243, dur, eun_reg.regime_elite_facs, eun_reg.regime_sui_facs
            )[tc_fac.op_ids]
            ev_re = evaluate_full_shift(re_assign, self.cfg_243, duration_hours=dur)
            self.assertAlmostEqual(tc_tp.lmd_per_hour + ex_tp.eben_from_ros_lmd, ev_re.rooms["tp_1"].lmd_per_hour, places=3)
            self.assertAlmostEqual(
                tc_tp.gold_cons_per_hour + ex_tp.eben_from_ros_gold_cons,
                ev_re.rooms["tp_1"].gold_consumed_per_hour,
                places=3,
            )
            self.assertAlmostEqual(
                tc_fac.gold_lmd_equiv_per_hour + ex_fac.ros_from_eben_gold_lmd_eq,
                ev_re.rooms["fac_1"].gold_lmd_equiv_per_hour,
                places=3,
            )

        # Mr. Nothing -> Shu/Jieyun WP delta under a Mulberry non-Chongyue regime
        wp_reg = _evaluate_stage2_regime(
            "inv_mulberry_clean",
            (by_name["Swire"], by_name["Hoshiguma the Breacher"]),
            {pid: () for pid in power_ids},
            (by_name["Mulberry"],),
            (),
            [],
            20,
            self.cfg_243,
        )
        wp_dummies = [_make_dummy_dorm_op(i) for i in range(wp_reg.assumed_dorm_count)]
        wp_packed = _pack_dormitories(dorm_defs, [], wp_dummies, max_total_override=wp_reg.assumed_dorm_count)
        nothing_tp = (by_name["Mr. Nothing"],)
        sui_fac = (by_name["Shu"], by_name["Jieyun"])
        wp_ctx = _clean_full_base_context(self.cfg_243, wp_reg.tokens, wp_reg.regime_elite_facs, wp_reg.regime_sui_facs)
        tc_wp_fac = _evaluate_team_candidate_full(fac_by_id["fac_1"], sui_fac, wp_ctx, self.cfg_243, 24.0)
        ex_wp_fac = _compute_stage2_team_extras(
            [tc_wp_fac], fac_by_id["fac_1"], wp_reg.tokens, self.cfg_243, 24.0, wp_reg.regime_elite_facs, wp_reg.regime_sui_facs
        )[tc_wp_fac.op_ids]
        wp_assign: dict[str, tuple[OwnedOperator, ...]] = {
            "control": wp_reg.cc_ops,
            "office": wp_reg.office_ops,
            "reception": (),
            **wp_reg.power_assignments,
            **wp_packed,
            "tp_1": nothing_tp,
            "fac_1": sui_fac,
        }
        ev_wp = evaluate_full_shift(wp_assign, self.cfg_243, duration_hours=24.0)
        self.assertGreater(ex_wp_fac.wp_from_nothing_gold_lmd_eq, 0.0)
        self.assertAlmostEqual(
            tc_wp_fac.gold_lmd_equiv_per_hour + ex_wp_fac.wp_from_nothing_gold_lmd_eq,
            ev_wp.rooms["fac_1"].gold_lmd_equiv_per_hour,
            places=3,
        )

        # Verify two-shift Stage 2 output respects dorm caps & same-shift working-vs-dorm disjointness
        # (fast compact roster here; full 421-op check lives in tests/test_full_roster_benchmarks.py)
        compact_ops = self.all_ops[:55]
        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        cfg_small["morale"] = dict(self.base_config["morale"], dorm_recovery_per_hour=3.5)
        small_dorm_defs = cfg_small["facilities"]["dormitories"]
        res = optimize_two_shifts_stage2(compact_ops, cfg_small, mode="cycle_avg")
        self.assertTrue(res.steady_state_feasible)
        active_ids = (
            {f["id"] for f in cfg_small["facilities"]["trading_posts"]}
            | {f["id"] for f in cfg_small["facilities"]["factories"]}
            | {p["id"] for p in cfg_small["facilities"]["power_plants"]}
            | {"control", "office", "reception"}
        )
        for sh_label, sh in (("A", res.shift_a), ("B", res.shift_b)):
            work_ids = {op.char_id for fid in active_ids for op in sh.rooms[fid].operators}
            dorm_ids: set[str] = set()
            for d_def in small_dorm_defs:
                d_ops = sh.rooms[d_def["id"]].operators
                self.assertLessEqual(len(d_ops), int(d_def["max_operators"]), msg=f"Shift {sh_label} {d_def['id']} over cap")
                for op in d_ops:
                    self.assertNotIn(op.char_id, work_ids, msg=f"Shift {sh_label}: {op.name} in both work and dorm")
                    self.assertNotIn(op.char_id, dorm_ids, msg=f"Shift {sh_label}: {op.name} duplicated in dorms")
                    dorm_ids.add(op.char_id)

    def test_cyclic_3shift_morale_and_dorm_cap_invariants(self) -> None:
        # Fast compact-roster cyclic invariant check (full 421-op check lives in tests/test_full_roster_benchmarks.py)
        compact_ops = self.all_ops[:55]
        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        cfg_small["morale"] = dict(self.base_config["morale"], dorm_recovery_per_hour=3.5)
        dorm_defs = cfg_small["facilities"]["dormitories"]
        dorm_cap = sum(int(d["max_operators"]) for d in dorm_defs)
        for sh in (12.0, 8.0):
            ev = optimize_cyclic_three_shifts(compact_ops, cfg_small, shift_hours=sh)
            self.assertTrue(ev.steady_state_feasible, f"3x{sh:.0f}h infeasible: {ev.morale_violations}")
            self.assertGreaterEqual(ev.min_morale_seen, -1e-6)
            self.assertLessEqual(ev.max_dorm_used, dorm_cap)

            # Re-verify exact periodicity across 20 cycles from the raw Shift evaluations
            raw_shifts = [
                {fid: room.operators for fid, room in s_ev.rooms.items()}
                for s_ev in ev.shifts
            ]
            ev20 = evaluate_full_cyclic_schedule(raw_shifts, shift_hours=sh, config=cfg_small, sim_cycles=20)
            self.assertTrue(ev20.steady_state_feasible, f"3x{sh:.0f}h failed 20-cycle check: {ev20.morale_violations}")
            self.assertGreaterEqual(ev20.min_morale_seen, -1e-6)

            for t, s_ev in enumerate(ev.shifts):
                seen_t: set[str] = set()
                for fid, room in s_ev.rooms.items():
                    for op in room.operators:
                        self.assertNotIn(op.char_id, seen_t, f"3x{sh:.0f}h shift {t}: duplicate {op.name} in {fid}")
                        seen_t.add(op.char_id)

    def test_team_eval_cache_is_exact(self) -> None:
        syn = collect_roster_partner_requirements(self.all_ops)
        regs = generate_stage2_regimes(self.all_ops, self.cfg_243, max_regimes=None)
        # Pick up to 8 diverse regimes covering distinct token/drain/global/faction combinations
        diverse_regs = []
        seen_sigs: set[tuple] = set()
        for r in regs:
            t = r.tokens
            sig = (
                t.cc_global_tp_eff,
                t.cc_global_fac_eff,
                t.cc_other_room_drain_mod,
                t.gladiia_cc_rate,
                t.effective_power_plants,
                t.worldly_plight > 0,
                t.perception_info,
                t.cc_kjerag_tp_limit > 0,
                t.cc_pinus_exp_eff > 0,
            )
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                diverse_regs.append(r)
            if len(diverse_regs) >= 8:
                break
        eval_cache: dict[tuple, object] = {}
        for fid in ("tp_1", "fac_1", "fac_3"):
            fac = next(
                f
                for f in self.cfg_243["facilities"]["trading_posts"] + self.cfg_243["facilities"]["factories"]
                if f["id"] == fid
            )
            for reg in diverse_regs:
                uncached = generate_room_teams_full(
                    self.all_ops,
                    fac,
                    reg.tokens,
                    self.cfg_243,
                    syn,
                    excluded_ids=reg.reserved_ids,
                    duration_hours=12.0,
                    max_teams=80,
                    regime_elite_facs=reg.regime_elite_facs,
                    regime_sui_facs=reg.regime_sui_facs,
                    cap_window_hours=12.0,
                )
                cached = generate_room_teams_full(
                    self.all_ops,
                    fac,
                    reg.tokens,
                    self.cfg_243,
                    syn,
                    excluded_ids=reg.reserved_ids,
                    duration_hours=12.0,
                    max_teams=80,
                    regime_elite_facs=reg.regime_elite_facs,
                    regime_sui_facs=reg.regime_sui_facs,
                    cap_window_hours=12.0,
                    eval_cache=eval_cache,  # type: ignore[arg-type]
                )
                self.assertEqual(len(uncached), len(cached))
                for u, c in zip(uncached, cached):
                    self.assertEqual(u.op_ids, c.op_ids)
                    self.assertEqual(u.lmd_per_hour, c.lmd_per_hour)
                    self.assertEqual(u.gold_prod_per_hour, c.gold_prod_per_hour)
                    self.assertEqual(u.exp_per_hour, c.exp_per_hour)
                    self.assertEqual(u.max_drain, c.max_drain)
                    self.assertEqual(u.primary_value, c.primary_value)

        # Mutating irrelevant token/regime fields must still hit ROOM_TEAMS and stay bit-identical
        from dataclasses import replace as dc_replace
        base_reg = regs[0]
        exp_fac = next(f for f in self.cfg_243["facilities"]["factories"] if f["product"] == "F_EXP")
        mut_tok = dc_replace(
            base_reg.tokens,
            cc_support_room_drain_mod=base_reg.tokens.cc_support_room_drain_mod - 0.15,
            cc_global_gold_eff=base_reg.tokens.cc_global_gold_eff + 7.0,
            blacksteel_in_base=base_reg.tokens.blacksteel_in_base + 2,
            rhine_in_base=base_reg.tokens.rhine_in_base + 2,
        )
        cache_before = len(eval_cache)
        uncached_mut = generate_room_teams_full(
            self.all_ops,
            exp_fac,
            mut_tok,
            self.cfg_243,
            syn,
            excluded_ids=base_reg.reserved_ids,
            duration_hours=12.0,
            max_teams=80,
            regime_elite_facs=base_reg.regime_elite_facs + 1,
            regime_sui_facs=base_reg.regime_sui_facs + 1,
            cap_window_hours=12.0,
        )
        cached_mut = generate_room_teams_full(
            self.all_ops,
            exp_fac,
            mut_tok,
            self.cfg_243,
            syn,
            excluded_ids=base_reg.reserved_ids,
            duration_hours=12.0,
            max_teams=80,
            regime_elite_facs=base_reg.regime_elite_facs + 1,
            regime_sui_facs=base_reg.regime_sui_facs + 1,
            cap_window_hours=12.0,
            eval_cache=eval_cache,  # type: ignore[arg-type]
        )
        self.assertEqual(len(eval_cache), cache_before)
        self.assertEqual([t.op_ids for t in uncached_mut], [t.op_ids for t in cached_mut])
        self.assertEqual([t.exp_per_hour for t in uncached_mut], [t.exp_per_hour for t in cached_mut])
        self.assertEqual([t.max_drain for t in uncached_mut], [t.max_drain for t in cached_mut])

    def test_cyclic_milp_dedup_cache_is_exact(self) -> None:
        from unittest.mock import patch
        import src.cyclic_optimizer as cyc
        from src.layout import build_full_base_config

        cfg_small = build_full_base_config(
            self.cfg_243,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        names = [
            "Jessica the Liberated", "Ascalon", "Mon3tr", "Raidian", "Heavyrain",
            "Dobermann", "Scavenger", "Kestrel", "Amiya", "Civilight Eterna",
            "Kroos the Keen Glint", "Goldenglow", "Greyy", "Lucilla", "Aciddrop",
            "Ines", "Ch'en the Dawnstreak", "Saria", "Proviso", "Quartz",
            "Exusiai", "Lemuen", "Closure", "Texas", "Lappland",
            "Purestream", "Gravel", "Nasti", "Spot", "Haze",
            "Vermeil", "Beanstalk", "Cuora", "Popukar", "Perfumer",
            "Steward", "Vanilla", "Jessica", "Vigna", "Noir Corne",
        ]
        roster = [self.by_name[n] for n in names if n in self.by_name]

        calls_cached = [0]
        orig_solve = cyc._solve_cyclic_milp_model

        def _counting_solve(*args, **kwargs):
            calls_cached[0] += 1
            return orig_solve(*args, **kwargs)

        with patch.object(cyc, "_solve_cyclic_milp_model", side_effect=_counting_solve):
            ev_cached = cyc.optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, max_regimes=4)

        self.assertTrue(ev_cached.steady_state_feasible)
        self.assertLessEqual(ev_cached.max_dorm_used, ev_cached.dorm_capacity)

        # Verify against uncached MILP calls by forcing cache miss via monkeypatched key helper
        calls_uncached = [0]
        orig_key = cyc._build_cyclic_milp_cache_key

        def _unique_key(*args, **kwargs):
            key, perm, shared, pure = orig_key(*args, **kwargs)
            calls_uncached[0] += 1
            return (calls_uncached[0], key), perm, shared, pure

        with patch.object(cyc, "_build_cyclic_milp_cache_key", side_effect=_unique_key):
            ev_uncached = cyc.optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, max_regimes=4)

        self.assertAlmostEqual(ev_cached.objective_per_hour, ev_uncached.objective_per_hour, places=4)
        self.assertLessEqual(calls_cached[0], calls_uncached[0])

    def test_cyclic_parallel_matches_sequential_exactly(self) -> None:
        import src.cyclic_optimizer as cyc
        from src.layout import build_full_base_config

        cfg_small = build_full_base_config(
            self.cfg_243,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        names = [
            "Jessica the Liberated", "Ascalon", "Mon3tr", "Raidian", "Heavyrain",
            "Dobermann", "Scavenger", "Kestrel", "Amiya", "Civilight Eterna",
            "Kroos the Keen Glint", "Goldenglow", "Greyy", "Lucilla", "Aciddrop",
            "Ines", "Ch'en the Dawnstreak", "Saria", "Proviso", "Quartz",
            "Exusiai", "Lemuen", "Closure", "Texas", "Lappland",
            "Purestream", "Gravel", "Nasti", "Spot", "Haze",
            "Vermeil", "Beanstalk", "Cuora", "Popukar", "Perfumer",
            "Steward", "Vanilla", "Jessica", "Vigna", "Noir Corne",
        ]
        roster = [self.by_name[n] for n in names if n in self.by_name]

        ev_seq = cyc.optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, max_regimes=4, max_workers=1)
        ev_par = cyc.optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, max_regimes=4, max_workers=4)

        self.assertTrue(ev_seq.steady_state_feasible)
        self.assertTrue(ev_par.steady_state_feasible)
        self.assertAlmostEqual(ev_par.objective_per_hour, ev_seq.objective_per_hour, places=4)


if __name__ == "__main__":
    unittest.main()
