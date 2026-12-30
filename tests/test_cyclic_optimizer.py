"""Unit and integration tests for cyclic 3-shift full-base optimization and 20-slot Dormitory cap."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.cyclic_optimizer import (
    _build_cyclic_support_triples,
    _cyclic_shortlist_signature,
    _pack_cyclic_period_assignment,
    optimize_cyclic_three_shifts,
)
from src.evaluator import build_full_base_context, evaluate_full_cyclic_schedule, evaluate_full_shift
from src.full_base_optimizer import (
    _compute_stage2_team_extras,
    _evaluate_stage2_regime,
    _fill_partial_rooms,
    _group_room_templates,
    _owned_token_demand,
    _single_shift_score,
    _solve_milp_model_stage2,
    generate_room_teams_full,
    generate_stage2_regimes,
)
from src.layout import build_full_base_config
from src.optimizer import _fac_priority_weight, apply_focus_weights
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
        ev = optimize_cyclic_three_shifts(small_ops, cfg_low, shift_hours=8.0)
        self.assertTrue(ev.steady_state_feasible, f"Small low-rec roster failed: {ev.morale_violations}")
        self.assertLessEqual(ev.max_dorm_used, ev.dorm_capacity)
        self.assertGreaterEqual(ev.min_morale_seen, -1e-6)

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
            _make_op(self.db, "May", elite=1),
            _make_op(self.db, "Firewatch", elite=2),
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
        self.assertAlmostEqual(ph_eff, 25.0, places=2)  # 10% base + 10% dorms + 5% innate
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
        ev = optimize_cyclic_three_shifts(roster, self.cfg_252, shift_hours=12.0)
        self.assertTrue(ev.steady_state_feasible, f"Violations: {ev.morale_violations}")
        cc_counts = [len(sh.rooms["control"].operators) for sh in ev.shifts]
        self.assertEqual(cc_counts, [5, 5, 5], f"Expected all 3 CC shifts full (5/5), got {cc_counts}")

    def test_cyclic_support_triples_discovers_multiple_distinct_alt_cc_rotations(self) -> None:
        from src.cyclic_optimizer import _build_cyclic_support_triples
        from src.full_base_optimizer import _cc_only_token_signature, generate_stage2_regimes
        from src.roster import ActiveSkill, OwnedOperator

        regs = generate_stage2_regimes(self.all_ops, self.cfg_243, max_regimes=None)
        reg_main = next(r for r in regs if r.name.startswith("global_babel"))
        triples = _build_cyclic_support_triples(
            reg_main,
            self.all_ops,
            self.cfg_243,
            shift_hours=12.0,
            allow_immortal_cc_reuse=True,
            max_dorm_holders=4,
            max_alt_variants=None,
        )
        self.assertGreaterEqual(len(triples), 3)
        cc2_sigs = [_cc_only_token_signature(tr[2]) for tr in triples]
        self.assertGreaterEqual(len(set(cc2_sigs)), 3)

        # Synthetic unseen Karlan/Babel-tagged operators should be discovered and paired without name matching
        def _ctrl_sk(buff_id: str, room_type: str = "CONTROL", eff: float = 0.0) -> ActiveSkill:
            return ActiveSkill(
                slot_index=0,
                buff_id=buff_id,
                buff_name="Synthetic",
                room_type=room_type,
                buff_category=room_type,
                unlock_phase="PHASE_0",
                unlock_level=1,
                base_efficiency=eff,
                targets=(),
                description="",
            )

        syn_main_ops = [
            OwnedOperator(
                char_id=f"syn_m_{i}",
                name=f"SynMain{i}",
                rarity=6,
                profession="GUARD",
                nation_id="",
                group_id="",
                team_id="",
                elite=2,
                level=30,
                max_morale=24.0,
                active_skills=(_ctrl_sk("control_tra_spd[000]" if i == 0 else "control_prod_spd[000]" if i == 1 else "control_mp_cost[000]"),),
            )
            for i in range(5)
        ]
        syn_k1 = OwnedOperator(
            char_id="syn_k1",
            name="UnseenAlpha",
            rarity=6,
            profession="SUPPORTER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_ctrl_sk("control_tra_limit&spd[000]"),),
        )
        syn_k2 = OwnedOperator(
            char_id="syn_k2",
            name="UnseenBeta",
            rarity=6,
            profession="VANGUARD",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_ctrl_sk("control_tra_limit&spd3[000]"),),
        )
        syn_b1 = OwnedOperator(
            char_id="syn_b1",
            name="UnseenGamma",
            rarity=6,
            profession="SNIPER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_ctrl_sk("control_mp_expand_double[000]"),),
        )
        syn_b2 = OwnedOperator(
            char_id="syn_b2",
            name="UnseenDelta",
            rarity=6,
            profession="SUPPORTER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_ctrl_sk("control_mp_cost_double[001]"),),
        )
        syn_fillers = [
            OwnedOperator(
                char_id=f"syn_f_{i}",
                name=f"SynFiller{i}",
                rarity=4,
                profession="DEFENDER",
                nation_id="",
                group_id="",
                team_id="",
                elite=1,
                level=1,
                max_morale=24.0,
                active_skills=(_ctrl_sk("control_mp_cost[000]"),),
            )
            for i in range(6)
        ]
        syn_roster = syn_main_ops + [syn_k1, syn_k2, syn_b1, syn_b2] + syn_fillers
        syn_regs = generate_stage2_regimes(syn_roster, self.cfg_243, max_regimes=None)
        syn_main_reg = max(syn_regs, key=lambda r: len({o.char_id for o in r.cc_ops} & {o.char_id for o in syn_main_ops}))
        syn_triples = _build_cyclic_support_triples(
            syn_main_reg,
            syn_roster,
            self.cfg_243,
            shift_hours=12.0,
            allow_immortal_cc_reuse=True,
            max_dorm_holders=0,
            max_alt_variants=None,
        )
        self.assertGreaterEqual(len(syn_triples), 1)
        pair_kept = False
        for tr in syn_triples:
            cc1_ids = {o.char_id for o in tr[1].cc_ops}
            if {"syn_k1", "syn_k2"} <= cc1_ids or {"syn_b1", "syn_b2"} <= cc1_ids:
                pair_kept = True
                break
        self.assertTrue(pair_kept, "Expected synthetic Karlan or Babel pair to stay together in alternate CC rotation")

    def test_cyclic_balanced_gold_and_focus_modes(self) -> None:
        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3],
            exp_levels=[3],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        named = [
            _make_op(self.db, nm, elite=2)
            for nm in (
                "Swire",
                "Kal'tsit",
                "Ascalon",
                "Mon3tr",
                "Vermeil",
                "Beanstalk",
                "Cuora",
                "Bubble",
                "Vulcan",
                "Bena",
                "Waai Fu",
                "Purestream",
                "Gravel",
                "Haze",
                "Spot",
                "Jessica",
                "Vanilla",
                "Perfumer",
                "Steward",
                "Vigna",
                "Noir Corne",
                "Proviso",
                "Texas",
                "Lappland",
            )
        ]
        used = {o.char_id for o in named}
        r6 = {"Ash", "Blitz", "Frost", "Tachanka", "Ela", "Doc", "Fuze"}
        fillers = [op for op in self.all_ops if op.char_id not in used and op.name not in r6][:21]
        roster = named + fillers

        ev_bal = optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, focus="parity")
        ev_gold = optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, focus="gold")
        ev_exp = optimize_cyclic_three_shifts(roster, cfg_small, shift_hours=12.0, focus="exp")

        self.assertTrue(ev_bal.steady_state_feasible)
        self.assertTrue(ev_gold.steady_state_feasible)
        self.assertTrue(ev_exp.steady_state_feasible)
        self.assertGreater(ev_gold.avg_gold_produced_per_hour, ev_exp.avg_gold_produced_per_hour)
        self.assertGreater(ev_exp.avg_exp_per_hour, ev_gold.avg_exp_per_hour)

    def test_pudding_robots_preserved_in_cyclic_triples(self) -> None:
        excluded_names = {
            "Hoshiguma the Breacher",
            "Swire",
            "Kal'tsit",
            "Chongyue",
            "Dusk",
            "Ling",
            "Eunectes",
            "Greyy the Lightningbearer",
            "Flametail",
            "Viviana",
        }
        core_names = {"Pudding", "Lancet-2", "Castle-3", "THRM-EX", "'Justice Knight'"}
        roster = [
            op
            for op in self.all_ops
            if op.name not in excluded_names and (op.name in core_names or op.char_id not in set())
        ]
        regs = generate_stage2_regimes(roster, self.cfg_252, max_regimes=None)
        pud_regs = [r for r in regs if r.name.startswith("automation_pudding")]
        self.assertTrue(pud_regs, "Expected automation_pudding regime to be generated")

        triples = _build_cyclic_support_triples(
            pud_regs[0],
            roster,
            self.cfg_252,
            shift_hours=12.0,
            allow_immortal_cc_reuse=True,
            max_dorm_holders=0,
            max_alt_variants=1,
        )
        self.assertGreaterEqual(len(triples), 1)
        tr = triples[0]
        saw_pudding_shift = False
        saw_non_pudding_shift = False
        for reg_t in tr:
            has_pudding = any(op.name == "Pudding" for op in reg_t.cc_ops)
            if has_pudding:
                saw_pudding_shift = True
                self.assertGreaterEqual(reg_t.tokens.power_operation_platforms, 2)
                self.assertGreaterEqual(reg_t.tokens.cc_global_fac_eff, 2.0)
            else:
                saw_non_pudding_shift = True
                locked_bot_count = sum(
                    1
                    for ops in reg_t.power_assignments.values()
                    for op in ops
                    if op.name in {"Lancet-2", "Castle-3", "THRM-EX", "'Justice Knight'", "Friston-3", "PhonoR-0", "CONFESS-47"}
                )
                self.assertEqual(locked_bot_count, 0)
        self.assertTrue(saw_pudding_shift)
        self.assertTrue(saw_non_pudding_shift)

    def test_cyclic_shortlist_signature_deduplicates_identical_eunectes_variants(self) -> None:
        regs = generate_stage2_regimes(self.all_ops, self.cfg_252, max_regimes=None)
        by_name = {r.name: r for r in regs}
        demand = _owned_token_demand(self.all_ops)
        num_pp = len(self.cfg_252["facilities"]["power_plants"])

        eun_drone = by_name.get("automation_eunectes__eunectes_lancet_drone")
        eun_robots = by_name.get("automation_eunectes__eunectes_lancet_robots")
        self.assertIsNotNone(eun_drone)
        self.assertIsNotNone(eun_robots)
        assert eun_drone is not None and eun_robots is not None
        self.assertEqual(
            _cyclic_shortlist_signature(eun_drone, demand, num_pp),
            _cyclic_shortlist_signature(eun_robots, demand, num_pp),
        )

        pud_drone = by_name.get("automation_eunectes_pudding__eunectes_lancet_drone")
        pud_robots = by_name.get("automation_eunectes_pudding__eunectes_lancet_robots")
        if pud_drone is not None and pud_robots is not None:
            self.assertNotEqual(
                _cyclic_shortlist_signature(pud_drone, demand, num_pp),
                _cyclic_shortlist_signature(pud_robots, demand, num_pp),
            )

    def test_cyclic_s2_plus_s3_prescoring_ranks_delphine_above_babel_for_eunectes(self) -> None:
        eff_cfg = apply_focus_weights(self.cfg_252, "parity")
        weights = eff_cfg["economics"]["weights"]
        facs = list(eff_cfg["facilities"]["trading_posts"]) + list(eff_cfg["facilities"]["factories"])
        facs_ord = sorted(
            facs,
            key=lambda f: (-_fac_priority_weight(f, weights), -int(f["max_operators"]), -int(f["level"]), f["id"]),
        )
        templates = _group_room_templates(facs_ord)
        syn_flags = collect_roster_partner_requirements(self.all_ops)

        regs = generate_stage2_regimes(self.all_ops, eff_cfg, max_regimes=None)
        reg_eun = next(r for r in regs if r.name == "automation_eunectes__eunectes_lancet_drone")
        triples = _build_cyclic_support_triples(
            reg_eun,
            self.all_ops,
            eff_cfg,
            shift_hours=12.0,
            max_dorm_holders=4,
            max_alt_variants=None,
        )
        babel_tr = next(
            tr
            for tr in triples
            if (
                {"Civilight Eterna", "Wiš'adel"} <= {o.name for o in tr[1].cc_ops}
                and "SilverAsh the Reignfrost" not in {o.name for o in tr[1].cc_ops}
            )
            or (
                {"Civilight Eterna", "Wiš'adel"} <= {o.name for o in tr[2].cc_ops}
                and "SilverAsh the Reignfrost" not in {o.name for o in tr[2].cc_ops}
            )
        )
        delph_tr = next(
            tr
            for tr in triples
            if {"SilverAsh the Reignfrost", "Delphine"} <= {o.name for o in tr[1].cc_ops}
            or {"SilverAsh the Reignfrost", "Delphine"} <= {o.name for o in tr[2].cc_ops}
        )

        cache: dict[tuple, float] = {}

        def _fast_sc(reg_t) -> float:
            ck = (reg_t.tokens, reg_t.reserved_ids, reg_t.regime_elite_facs, reg_t.regime_sui_facs)
            if ck in cache:
                return cache[ck]
            tm = {
                tpl.key: generate_room_teams_full(
                    self.all_ops,
                    tpl.representative,
                    reg_t.tokens,
                    eff_cfg,
                    syn_flags,
                    excluded_ids=reg_t.reserved_ids,
                    duration_hours=12.0,
                    max_teams=60,
                    max_candidates=28,
                    regime_elite_facs=reg_t.regime_elite_facs,
                    regime_sui_facs=reg_t.regime_sui_facs,
                )
                for tpl in templates
            }
            ex = {
                tpl.key: _compute_stage2_team_extras(
                    tm[tpl.key],
                    tpl.representative,
                    reg_t.tokens,
                    eff_cfg,
                    duration_hours=12.0,
                    regime_elite_facs=reg_t.regime_elite_facs,
                    regime_sui_facs=reg_t.regime_sui_facs,
                )
                for tpl in templates
            }
            sol = _solve_milp_model_stage2(
                templates,
                tm,
                tm,
                ex,
                ex,
                w_a=1.0,
                w_b=0.0,
                config=eff_cfg,
                solve_a=True,
                solve_b=False,
                time_limit_ms=2000,
            )
            pf = sol[0] if sol else {f["id"]: () for f in facs_ord}
            uf = set(reg_t.reserved_ids) | {op.char_id for ops in pf.values() for op in ops}
            pf = _fill_partial_rooms(pf, facs_ord, self.all_ops, uf)
            ff = _pack_cyclic_period_assignment(reg_t, pf, set(), self.all_ops, eff_cfg)
            ev = evaluate_full_shift(ff, eff_cfg, duration_hours=12.0)
            sc = _single_shift_score(ev, eff_cfg, 0.0)
            cache[ck] = sc
            return sc

        sc_babel = _fast_sc(babel_tr[1]) + _fast_sc(babel_tr[2])
        sc_delph = _fast_sc(delph_tr[1]) + _fast_sc(delph_tr[2])
        # Atomic CC completion equips Babel with Ascalon+Mon3tr+Sakiko, narrowing the true gap to ~2.8/hr
        self.assertGreater(sc_delph, sc_babel)

    def test_cyclic_regime_uses_exact_shift_duration_for_solo_dusk(self) -> None:
        dusk = _make_op(self.db, "Dusk", elite=2)
        cc_fillers = tuple(_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne", "Durin"))
        cc_ops = (dusk, *cc_fillers)

        # Solo Dusk with 4 fillers (no Ling): drain = 0.75 + 0.50 - 0.05 = 1.20/hr
        # At 12h: crosses 12 morale at 10.0h -> frac_high = 10/12 -> PI=round(8.33)=8, WP=round(2.5)=2 (banker's rounding)
        # At 8h: stays above 12 morale entire shift -> frac_high = 1.0 -> PI=10, WP=0
        # At 24h: crosses 12 at 10.0h -> frac_high = 10/24 -> PI=4, WP=9
        reg_12 = _evaluate_stage2_regime(
            "dusk_12", cc_ops, {}, (), (), [], 0, self.cfg_252, duration_hours=12.0
        )
        reg_8 = _evaluate_stage2_regime(
            "dusk_8", cc_ops, {}, (), (), [], 0, self.cfg_252, duration_hours=8.0
        )
        ctx_12 = build_full_base_context({"control": cc_ops}, self.cfg_252, duration_hours=12.0)
        ctx_8 = build_full_base_context({"control": cc_ops}, self.cfg_252, duration_hours=8.0)

        self.assertEqual((reg_12.tokens.perception_info, reg_12.tokens.worldly_plight), (8, 2))
        self.assertEqual((reg_8.tokens.perception_info, reg_8.tokens.worldly_plight), (10, 0))
        self.assertEqual(
            (reg_12.tokens.perception_info, reg_12.tokens.worldly_plight),
            (ctx_12.tokens.perception_info, ctx_12.tokens.worldly_plight),
        )
        self.assertEqual(
            (reg_8.tokens.perception_info, reg_8.tokens.worldly_plight),
            (ctx_8.tokens.perception_info, ctx_8.tokens.worldly_plight),
        )

        # Also check _build_cyclic_support_triples passes shift_hours and carry-over op_start_morale
        roster = list(cc_ops) + [op for op in self.all_ops if op.char_id not in {o.char_id for o in cc_ops} and op.name != "Ling"][:12]
        triples_12 = _build_cyclic_support_triples(
            reg_12, roster, self.cfg_252, shift_hours=12.0, max_dorm_holders=0, max_alt_variants=1
        )
        tr_12 = triples_12[0]
        # Shift 0 has Dusk fresh at 24.0 -> PI=8, WP=2
        self.assertEqual((tr_12[0].tokens.perception_info, tr_12[0].tokens.worldly_plight), (8, 2))
        # If Dusk also works Shift 1 consecutively (starting at 24 - 12*1.2 = 9.6 < 12), Shift 1 gets PI=0, WP=15
        if any(o.char_id == dusk.char_id for o in tr_12[1].cc_ops):
            self.assertEqual((tr_12[1].tokens.perception_info, tr_12[1].tokens.worldly_plight), (0, 15))

    def test_cyclic_optimizer_avoids_order_limit_starved_jaye_team(self) -> None:
        cfg_1tp = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        # Small roster with Jaye + high-eff non-limit TP ops (where Jaye drops order_limit to 1)
        # and solid alternative TP ops (no SilverAsh/Swire2 to bail Jaye out)
        named = [
            _make_op(self.db, nm, elite=2)
            for nm in (
                "Jaye",
                "Exusiai",
                "Lappland",
                "Lemuen",
                "Proviso",
                "Quartz",
                "Vina Victoria",
                "Mousse",
                "Gummy",
            )
        ]
        used = {o.char_id for o in named}
        fillers = [op for op in self.all_ops if op.char_id not in used and op.name not in {"SilverAsh", "Swire the Elegant Wit", "Texas"}][:18]
        roster = named + fillers

        ev = optimize_cyclic_three_shifts(roster, cfg_1tp, shift_hours=12.0, focus="parity")
        self.assertTrue(ev.steady_state_feasible)
        for s in ev.shifts:
            tp = s.rooms["tp_1"]
            if any(op.name == "Jaye" for op in tp.operators):
                self.assertGreater(tp.effective_order_limit, 1)
                self.assertGreater(tp.hours_to_cap, 3.0)

    def test_cyclic_optimizer_reports_room_aware_drone_target_for_proviso(self) -> None:
        from src.evaluator import compute_drone_value

        # Under balanced mode with 1 TP (Proviso) and 1 Gold Factory, Gold is in deficit
        # so Phase 1 drones are routed to Gold Factory first.
        cfg_deficit = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[3],
            exp_levels=[3],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        named = [_make_op(self.db, nm, elite=2) for nm in ("Proviso", "Quartz", "Purestream", "Gravel", "Greyy", "Vermeil", "Beanstalk")]
        used = {o.char_id for o in named}
        roster = named + [op for op in self.all_ops if op.char_id not in used][:18]
        dval_def = compute_drone_value(cfg_deficit, focus="parity")
        ev_def = optimize_cyclic_three_shifts(roster, cfg_deficit, shift_hours=12.0, focus="parity", drone_lmd_value=dval_def)
        self.assertTrue(ev_def.steady_state_feasible)
        self.assertGreater(ev_def.drone_bonus_per_hour, 0.0)
        self.assertTrue(ev_def.drone_target_summary)
        self.assertIn("Gold Factory", ev_def.drone_target_summary)

        # Under a Gold-surplus layout (TP-only), Proviso's Trading Post 1 is the direct drone target.
        cfg_tp_only = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        dval_tp = compute_drone_value(cfg_tp_only, focus="parity")
        ev_tp = optimize_cyclic_three_shifts(roster, cfg_tp_only, shift_hours=12.0, focus="parity", drone_lmd_value=dval_tp)
        self.assertTrue(ev_tp.steady_state_feasible)
        self.assertGreater(ev_tp.drone_bonus_per_hour, 0.0)
        self.assertIn("Trading Post 1", ev_tp.drone_target_summary)

    def test_align_cyclic_room_teams_preserves_tenure_and_minimizes_swaps(self) -> None:
        from src.cyclic_optimizer import _align_cyclic_room_teams
        from src.evaluator import evaluate_full_cyclic_schedule

        # 1) Factory tenure: Mechanist (manu_prod_cost_min[001]) gains +10% on Shift 2 when kept in the same room ID
        mechanist = _make_op(self.db, "Mechanist", elite=2)
        jessica = _make_op(self.db, "Jessica", elite=0)
        vanilla = _make_op(self.db, "Vanilla", elite=0)
        vermeil = _make_op(self.db, "Vermeil", elite=2)
        beanstalk = _make_op(self.db, "Beanstalk", elite=2)
        cuora = _make_op(self.db, "Cuora", elite=2)
        vigna = _make_op(self.db, "Vigna", elite=0)
        steward = _make_op(self.db, "Steward", elite=1)
        fang = _make_op(self.db, "Fang", elite=1)

        t_mech = (mechanist, jessica, vanilla)
        t_verb = (vermeil, beanstalk, cuora)
        t_other = (vigna, steward, fang)
        # Opposite canonical order between Shift 1 and Shift 2
        unaligned = [[t_mech, t_verb], [t_verb, t_mech], [t_other, t_verb]]
        aligned = _align_cyclic_room_teams(unaligned, "MANUFACTURE")
        self.assertEqual(aligned[0][0], t_mech)
        self.assertEqual(aligned[1][0], t_mech)
        self.assertEqual(aligned[0][1], t_verb)
        self.assertEqual(aligned[1][1], t_verb)
        self.assertEqual(aligned[2][1], t_verb)

        cfg_exp = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[],
            exp_levels=[3, 3],
            power_levels=[3],
            dorm_levels=[5, 5, 5, 5],
        )
        cfg_exp["morale"] = dict(self.base_config["morale"], dorm_recovery_per_hour=3.5)
        sh_unaligned = [
            {"fac_1": unaligned[t][0], "fac_2": unaligned[t][1]} for t in range(3)
        ]
        sh_aligned = [
            {"fac_1": aligned[t][0], "fac_2": aligned[t][1]} for t in range(3)
        ]
        ev_un = evaluate_full_cyclic_schedule(sh_unaligned, shift_hours=12.0, config=cfg_exp)
        ev_al = evaluate_full_cyclic_schedule(sh_aligned, shift_hours=12.0, config=cfg_exp)
        self.assertGreater(ev_al.avg_exp_per_hour, ev_un.avg_exp_per_hour)

        # 2) Trading Post Tailoring tenure: Shamare + Bibeak + Tequila stay aligned in the same TP across shifts
        shamare = _make_op(self.db, "Shamare", elite=2)
        bibeak = _make_op(self.db, "Bibeak", elite=2)
        tequila = _make_op(self.db, "Tequila", elite=2)
        exusiai = _make_op(self.db, "Exusiai", elite=2)
        closure = _make_op(self.db, "Closure", elite=2)
        lemuen = _make_op(self.db, "Lemuen", elite=2)
        texas = _make_op(self.db, "Texas", elite=2)
        lappland = _make_op(self.db, "Lappland", elite=2)
        quartz = _make_op(self.db, "Quartz", elite=1)
        tp_tailor = (shamare, bibeak, tequila)
        tp_clos = (exusiai, closure, lemuen)
        tp_tx = (texas, lappland, quartz)
        tp_aligned = _align_cyclic_room_teams(
            [[tp_tailor, tp_clos], [tp_clos, tp_tailor], [tp_tx, tp_clos]], "TRADING"
        )
        self.assertEqual(tp_aligned[0][0], tp_tailor)
        self.assertEqual(tp_aligned[1][0], tp_tailor)
        self.assertEqual(tp_aligned[0][1], tp_clos)
        self.assertEqual(tp_aligned[1][1], tp_clos)
        self.assertEqual(tp_aligned[2][1], tp_clos)

    def test_cyclic_dorm_lp_cut_is_lossless_and_valid(self) -> None:
        cfg_tight = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        named = [
            _make_op(self.db, nm, elite=2)
            for nm in (
                "Swire", "Kal'tsit", "Purestream", "Gravel", "Vermeil", "Beanstalk",
                "Proviso", "Quartz", "Exusiai", "Lemuen", "Goldenglow", "Mechanist",
            )
        ]
        used = {o.char_id for o in named}
        roster = named + [op for op in self.all_ops if op.char_id not in used][:18]
        ev = optimize_cyclic_three_shifts(roster, cfg_tight, shift_hours=12.0, focus="parity")
        self.assertTrue(ev.steady_state_feasible)
        self.assertEqual(ev.morale_violations, ())
        self.assertLessEqual(ev.max_dorm_used, ev.dorm_capacity)

    def test_phase1_regime_screening_sees_drones_and_cross_room_support(self) -> None:
        from src.evaluator import compute_drone_value

        cfg_fb = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[3],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        named = [
            _make_op(self.db, nm, elite=2)
            for nm in (
                "Proviso", "Quartz", "Hoederer", "Ines", "Saria",
                "Purestream", "Gravel", "Vermeil", "Beanstalk", "Goldenglow", "Greyy",
                "Jessica", "Vanilla", "Mechanist", "Swire", "Ascalon", "Mon3tr",
            )
        ]
        used = {o.char_id for o in named}
        roster = named + [op for op in self.all_ops if op.char_id not in used][:24]
        dval = compute_drone_value(cfg_fb, focus="gold")
        ev = optimize_cyclic_three_shifts(
            roster, cfg_fb, shift_hours=12.0, focus="gold", drone_lmd_value=dval
        )
        self.assertTrue(ev.steady_state_feasible)
        self.assertGreater(ev.drone_bonus_per_hour, 0.0)
        self.assertGreater(ev.objective_per_hour, 0.0)

    def test_gladiia_three_ah_factory_cyclic_feasibility(self) -> None:
        from src.evaluator import evaluate_full_cyclic_schedule

        gladiia = _make_op(self.db, "Gladiia", elite=2)
        skadi = _make_op(self.db, "Skadi", elite=2)
        ulpianus = _make_op(self.db, "Ulpianus", elite=2)
        specter = _make_op(self.db, "Specter", elite=2)
        andreana = _make_op(self.db, "Andreana", elite=2)
        cc_fillers = tuple(_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne", "Durin"))

        # Gladiia in CC (3×12h), 3 AH in Factory (fac_4), 1 full-morale AH idle in Dorm (andreana)
        # Drain with Dorm offset: base(5)=0.75 - 0.05 + 0.5*4 - 0.5(dorm) - 0.5(full) = 1.70/hr
        # 12h burn = 20.4 <= 24.0; rests Shifts 2 & 3 -> recovers 48.0 -> fully sustainable!
        s1 = {"control": (gladiia, *cc_fillers), "fac_4": (skadi, ulpianus, specter), "dorm_1": (andreana,)}
        s2 = {"dorm_1": (gladiia, skadi, ulpianus, specter, *cc_fillers[:1]), "dorm_2": (*cc_fillers[1:], andreana)}
        s3 = {"dorm_1": (gladiia, skadi, ulpianus, specter, *cc_fillers[:1]), "dorm_2": (*cc_fillers[1:], andreana)}
        ev = evaluate_full_cyclic_schedule([s1, s2, s3], 12.0, self.cfg_252, sim_cycles=6)
        self.assertTrue(ev.steady_state_feasible, f"Violations: {ev.morale_violations}")
        self.assertAlmostEqual(ev.shifts[0].rooms["control"].drains_per_hour[0], 1.70, places=3)
        self.assertAlmostEqual(ev.shifts[0].rooms["fac_4"].efficiency_pct, 93.0, places=2)

    def test_cyclic_dorm_rhine_coupling_for_nasti(self) -> None:
        from src.cyclic_optimizer import _solve_cyclic_milp_model
        from src.full_base_optimizer import _clean_full_base_context, _evaluate_stage2_regime, _evaluate_team_candidate_full
        from src.optimizer import _group_room_templates

        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[2],
            exp_levels=[],
            power_levels=[],
            dorm_levels=[1],
        )
        nasti = _make_op(self.db, "Nasti", elite=2)
        saria = _make_op(self.db, "Saria", elite=2)
        f1 = _make_op(self.db, "12F", elite=0)
        f2 = _make_op(self.db, "Yato", elite=0)
        f3 = _make_op(self.db, "Noir Corne", elite=0)
        fac = cfg_small["facilities"]["factories"][0]
        templates = _group_room_templates([fac])
        reg = _evaluate_stage2_regime("clean", (), {}, (), (), [], 0, cfg_small)
        clean_ctx = _clean_full_base_context(cfg_small, reg.tokens)

        tc_nasti = _evaluate_team_candidate_full(fac, (nasti, f1), clean_ctx, cfg_small, 12.0)
        tc_saria = _evaluate_team_candidate_full(fac, (saria, f2), clean_ctx, cfg_small, 12.0)
        tc_fill = _evaluate_team_candidate_full(fac, (f2, f3), clean_ctx, cfg_small, 12.0)

        # Force Saria to rest on Shift 0 (with Nasti working) and work on Shift 1, OR work with Nasti?
        # Here Saria is only available in Shift 1's candidate pool (tc_saria) and Shift 2's filler.
        # Dorm-Rhine coupling awards Nasti +3% Gold on Shift 0 because Saria rests in Dorm on Shift 0!
        teams_by_t = [
            {templates[0].key: [tc_nasti]},
            {templates[0].key: [tc_saria]},
            {templates[0].key: [tc_fill]},
        ]
        op_drains_by_t = [
            {templates[0].key: {tc_nasti.op_ids: (0.95, 0.95)}},
            {templates[0].key: {tc_saria.op_ids: (0.95, 0.95)}},
            {templates[0].key: {tc_fill.op_ids: (0.95, 0.95)}},
        ]
        solved = _solve_cyclic_milp_model(
            shift_hours=12.0,
            templates=templates,
            teams_by_t=teams_by_t,
            extras_by_t=[{} for _ in range(3)],
            op_drains_by_t=op_drains_by_t,
            support_drains_by_t=[{} for _ in range(3)],
            dorm_free_cap_by_t=[5, 5, 5],
            config=cfg_small,
            regimes_by_t=[reg, reg, reg],
        )
        self.assertIsNotNone(solved)
        _prod, rest_by_t, _sup = solved
        # Saria MUST be placed in Dorm on Shift 0 (not left unassigned) to trigger Nasti's +3% Rhine Gold bonus
        self.assertIn(saria.char_id, rest_by_t[0])

    def test_wp_eunectes_mulberry_never_strands_lgd_and_syncs_eunectes_lancet(self) -> None:
        regs = generate_stage2_regimes(self.all_ops, self.cfg_252, max_regimes=None)
        wp_eun = next((r for r in regs if r.name == "wp_eunectes_mulberry"), None)
        self.assertIsNotNone(wp_eun)
        assert wp_eun is not None
        cc_names = {o.name for o in wp_eun.cc_ops}
        lgd_count = sum(1 for o in wp_eun.cc_ops if o.group_id == "lgd")
        if "Hoshiguma the Breacher" in cc_names:
            self.assertGreaterEqual(lgd_count, 2, f"Hoshiguma stranded solo in {cc_names}")
        self.assertTrue(
            wp_eun.tokens.cc_global_tp_eff > 0.0 or wp_eun.tokens.cc_global_fac_eff > 0.0,
            f"Expected global TP/Fac buff in wp_eunectes_mulberry, got {wp_eun.cc_ops}",
        )

        # Verify Eunectes <-> Lancet-2 stay strictly synchronized across all 3 shifts
        triples = _build_cyclic_support_triples(
            wp_eun,
            self.all_ops,
            self.cfg_252,
            shift_hours=12.0,
            max_dorm_holders=0,
            max_alt_variants=2,
            flex_cc=True,
        )
        self.assertGreaterEqual(len(triples), 1)
        for tr in triples:
            for t_idx, reg_t in enumerate(tr):
                has_eun = any(o.name == "Eunectes" for o in reg_t.cc_ops)
                has_lancet = any(
                    o.name == "Lancet-2" for ops in reg_t.power_assignments.values() for o in ops
                )
                self.assertEqual(
                    has_eun,
                    has_lancet,
                    f"Shift {t_idx} desynced Eunectes ({has_eun}) vs Lancet-2 ({has_lancet})",
                )

    def test_flex_cc_milp_pairs_lgd_atomically_and_switches_wang(self) -> None:
        from src.cyclic_optimizer import _solve_cyclic_milp_model
        from src.full_base_optimizer import (
            _build_flex_cc_candidates,
            _clean_full_base_context,
            _evaluate_team_candidate_full,
        )

        cfg_lgd = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[3],
            exp_levels=[3],
            power_levels=[],
            dorm_levels=[1, 1, 1, 1],
        )
        hosh_alt = _make_op(self.db, "Hoshiguma the Breacher", elite=2)
        chen = _make_op(self.db, "Ch'en", elite=2)
        kaltsit = _make_op(self.db, "Kal'tsit", elite=2)
        f1, f2, f3, f4, f5 = (_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne", "Durin", "Rangers"))
        # Also include neutral CC fillers
        cc_fillers = [_make_op(self.db, n, elite=0) for n in ("Fang", "Vanilla", "Plume", "Melantha", "Cardigan")]
        roster_lgd = [hosh_alt, chen, kaltsit, f1, f2, f3, f4, f5, *cc_fillers]

        reg_base = _evaluate_stage2_regime("empty_cc", (), {}, (), (), [], 0, cfg_lgd)
        # 2 free CC slots: Hoshiguma the Breacher + Ch'en (+3% Fac) beats Kal'tsit + filler (+2% Fac)
        fc_2 = _build_flex_cc_candidates(reg_base, roster_lgd, cfg_lgd, free_cc_slots=2)
        fac_g, fac_e = cfg_lgd["facilities"]["factories"]
        templates = _group_room_templates([fac_g, fac_e])
        ctx = _clean_full_base_context(cfg_lgd, reg_base.tokens)
        tc_g = _evaluate_team_candidate_full(fac_g, (f1, f2, f3), ctx, cfg_lgd, 12.0)
        tc_e = _evaluate_team_candidate_full(fac_e, (f4, f5, f1), ctx, cfg_lgd, 12.0)
        # Use disjoint ops on S0, S1, S2 for production so CC ops can work freely
        p_g0 = _evaluate_team_candidate_full(fac_g, (f1, f2, f3), ctx, cfg_lgd, 12.0)
        p_e0 = _evaluate_team_candidate_full(fac_e, (f4, f5), ctx, cfg_lgd, 12.0)
        sol_2 = _solve_cyclic_milp_model(
            shift_hours=12.0,
            templates=templates,
            teams_by_t=[{templates[0].key: [p_g0], templates[1].key: [p_e0]} for _ in range(3)],
            extras_by_t=[{} for _ in range(3)],
            op_drains_by_t=[
                {
                    templates[0].key: {p_g0.op_ids: (0.0, 0.0, 0.0)},
                    templates[1].key: {p_e0.op_ids: (0.0, 0.0)},
                }
                for _ in range(3)
            ],
            support_drains_by_t=[{} for _ in range(3)],
            dorm_free_cap_by_t=[20, 20, 20],
            config=cfg_lgd,
            free_cc_by_t=[fc_2, [], []],
            free_cc_slots_by_t=[2, 0, 0],
            regimes_by_t=[reg_base, reg_base, reg_base],
        )
        self.assertIsNotNone(sol_2)
        chosen_2 = {o.name for o in sol_2[2][0]["control"]}
        self.assertEqual(chosen_2, {"Hoshiguma the Breacher", "Ch'en"})

        # 1 free CC slot: solo Hoshiguma gives 0%, so Kal'tsit (+2% Fac) MUST win
        sol_1 = _solve_cyclic_milp_model(
            shift_hours=12.0,
            templates=templates,
            teams_by_t=[{templates[0].key: [p_g0], templates[1].key: [p_e0]} for _ in range(3)],
            extras_by_t=[{} for _ in range(3)],
            op_drains_by_t=[
                {
                    templates[0].key: {p_g0.op_ids: (0.0, 0.0, 0.0)},
                    templates[1].key: {p_e0.op_ids: (0.0, 0.0)},
                }
                for _ in range(3)
            ],
            support_drains_by_t=[{} for _ in range(3)],
            dorm_free_cap_by_t=[20, 20, 20],
            config=cfg_lgd,
            free_cc_by_t=[fc_2, [], []],
            free_cc_slots_by_t=[1, 0, 0],
            regimes_by_t=[reg_base, reg_base, reg_base],
        )
        self.assertIsNotNone(sol_1)
        chosen_1 = {o.name for o in sol_1[2][0]["control"]}
        self.assertEqual(chosen_1, {"Kal'tsit"})

        # Wang switches from +2% Fac (influence=2 < territory=4) to +7% TP (influence=4 >= territory=4)
        wang = _make_op(self.db, "Wang", elite=2)
        cfg_242 = build_full_base_config(
            self.base_config,
            tp_levels=[2, 2],
            gold_levels=[2, 2],
            exp_levels=[2, 2],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        reg_4 = _evaluate_stage2_regime("w4", (), {}, (), (), [], 0, cfg_242)
        fc_w4 = _build_flex_cc_candidates(reg_4, [wang], cfg_242, free_cc_slots=1)
        self.assertEqual(len(fc_w4), 1)
        self.assertAlmostEqual(fc_w4[0].global_tp_eff, 7.0)
        self.assertAlmostEqual(fc_w4[0].global_fac_eff, 0.0)

        cfg_143 = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2, 2],
            exp_levels=[2, 2],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        reg_3 = _evaluate_stage2_regime("w3", (), {}, (), (), [], 0, cfg_143)
        fc_w3 = _build_flex_cc_candidates(reg_3, [wang], cfg_143, free_cc_slots=1)
        self.assertEqual(len(fc_w3), 1)
        self.assertAlmostEqual(fc_w3[0].global_tp_eff, 0.0)
        self.assertAlmostEqual(fc_w3[0].global_fac_eff, 2.0)

    def test_dynamic_per_shift_dorm_token_holders_save_beds_when_tight(self) -> None:
        from src.cyclic_optimizer import _pack_cyclic_period_assignment, _solve_cyclic_milp_model
        from src.full_base_optimizer import _clean_full_base_context, _evaluate_team_candidate_full

        cfg_dh = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[],
            exp_levels=[3],
            power_levels=[],
            dorm_levels=[5, 1],
        )
        ros = _make_op(self.db, "Rosmontis", elite=2)
        iris = _make_op(self.db, "Iris", elite=2)
        czerny = _make_op(self.db, "Czerny", elite=2)
        f1, f2, f3 = (_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne"))
        fac = cfg_dh["facilities"]["factories"][0]
        templates = _group_room_templates([fac])
        reg = _evaluate_stage2_regime("dh", (), {}, (), (), [], 6, cfg_dh)
        ctx = _clean_full_base_context(cfg_dh, reg.tokens)
        tc_ros = _evaluate_team_candidate_full(fac, (ros, f1, f2), ctx, cfg_dh, 12.0)
        tc_fill = _evaluate_team_candidate_full(fac, (f1, f2, f3), ctx, cfg_dh, 12.0)

        # Shift 0 has Rosmontis (wants Iris + Czerny in Lv.5 Dorm); Shift 1 & 2 have fillers only (0 PI demand).
        # Tight Dorm cap = 2 beds on Shift 0, 2 beds on Shift 1, 2 beds on Shift 2.
        solved = _solve_cyclic_milp_model(
            shift_hours=12.0,
            templates=templates,
            teams_by_t=[
                {templates[0].key: [tc_ros]},
                {templates[0].key: [tc_fill]},
                {templates[0].key: [tc_fill]},
            ],
            extras_by_t=[{} for _ in range(3)],
            op_drains_by_t=[
                {templates[0].key: {tc_ros.op_ids: (0.0, 0.0, 0.0)}},
                {templates[0].key: {tc_fill.op_ids: (0.0, 0.0, 0.0)}},
                {templates[0].key: {tc_fill.op_ids: (0.0, 0.0, 0.0)}},
            ],
            support_drains_by_t=[{} for _ in range(3)],
            dorm_free_cap_by_t=[2, 2, 2],
            config=cfg_dh,
            dorm_token_holders=[iris, czerny],
            regimes_by_t=[reg, reg, reg],
        )
        self.assertIsNotNone(solved)
        prod_assigns, rest_by_t, sup_assigns = solved
        self.assertIn(iris.char_id, rest_by_t[0])
        self.assertIn(czerny.char_id, rest_by_t[0])
        packed_0 = _pack_cyclic_period_assignment(
            reg,
            prod_assigns[0],
            rest_by_t[0],
            [ros, iris, czerny, f1, f2, f3],
            cfg_dh,
            extra_support=sup_assigns[0],
            dorm_token_holder_ids=frozenset({iris.char_id, czerny.char_id}),
        )
        dorm1_ids = {o.char_id for o in packed_0["dorm_1"]}
        self.assertIn(iris.char_id, dorm1_ids)
        self.assertIn(czerny.char_id, dorm1_ids)

    def test_unlocked_per_shift_office_token_rotation(self) -> None:
        regs = generate_stage2_regimes(self.all_ops, self.cfg_252, max_regimes=None)
        wp_reg = next((r for r in regs if r.name == "wp_eunectes_mulberry"), None)
        self.assertIsNotNone(wp_reg)
        assert wp_reg is not None
        triples = _build_cyclic_support_triples(
            wp_reg,
            self.all_ops,
            self.cfg_252,
            shift_hours=12.0,
            max_dorm_holders=0,
            max_alt_variants=2,
            flex_cc=True,
        )
        self.assertGreaterEqual(len(triples), 1)
        tr = triples[0]
        off_names = [tuple(o.name for o in r.office_ops) for r in tr]
        # Shifts with Sui CC get Mulberry; non-Sui Shift 2 rotates to Whisperain (never left blank!)
        self.assertEqual(off_names[0], ("Mulberry",))
        self.assertEqual(off_names[1], ("Mulberry",))
        self.assertEqual(off_names[2], ("Whisperain",))

    def test_4shift_exact_per_shift_morale_allows_alternating_wrwr_and_rejects_wwrr(self) -> None:
        from src.cyclic_optimizer import (
            _is_support_op_morale_feasible,
            _solve_cyclic_milp_model,
        )
        from src.full_base_optimizer import _clean_full_base_context, _evaluate_team_candidate_full

        # Direct recurrence checks on 4x12h (burn=13.2/shift, dorm_gain=24.0, max_morale=24.0)
        self.assertTrue(_is_support_op_morale_feasible([13.2, None, 13.2, None], 24.0, 24.0))
        self.assertFalse(_is_support_op_morale_feasible([13.2, 13.2, None, None], 24.0, 24.0))

        cfg_4x12 = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[],
            exp_levels=[3],
            power_levels=[],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg_4x12["morale"]["dorm_recovery_per_hour"] = 2.0
        fac = cfg_4x12["facilities"]["factories"][0]
        templates = _group_room_templates([fac])
        reg = _evaluate_stage2_regime("m4", (), {}, (), (), [], 0, cfg_4x12)
        ctx = _clean_full_base_context(cfg_4x12, reg.tokens)
        op_hi = _make_op(self.db, "Vermeil", elite=1)
        f1, f2, f3 = (_make_op(self.db, n, elite=0) for n in ("12F", "Yato", "Noir Corne"))
        tc_hi = _evaluate_team_candidate_full(fac, (op_hi, f1, f2), ctx, cfg_4x12, 12.0)
        tc_lo = _evaluate_team_candidate_full(fac, (f1, f2, f3), ctx, cfg_4x12, 12.0)

        # Case 1: alternating W,R,W,R (S0 & S2) allows op_hi to work BOTH shifts (26.4 total burn > 24.0!)
        sol_alt = _solve_cyclic_milp_model(
            shift_hours=12.0,
            templates=templates,
            teams_by_t=[
                {templates[0].key: [tc_hi]},
                {templates[0].key: [tc_lo]},
                {templates[0].key: [tc_hi]},
                {templates[0].key: [tc_lo]},
            ],
            extras_by_t=[{} for _ in range(4)],
            op_drains_by_t=[
                {templates[0].key: {tc_hi.op_ids: (1.10, 0.0, 0.0)}},
                {templates[0].key: {tc_lo.op_ids: (0.0, 0.0, 0.0)}},
                {templates[0].key: {tc_hi.op_ids: (1.10, 0.0, 0.0)}},
                {templates[0].key: {tc_lo.op_ids: (0.0, 0.0, 0.0)}},
            ],
            support_drains_by_t=[{} for _ in range(4)],
            dorm_free_cap_by_t=[20, 20, 20, 20],
            config=cfg_4x12,
            regimes_by_t=[reg, reg, reg, reg],
        )
        self.assertIsNotNone(sol_alt)
        self.assertIn(op_hi.char_id, {o.char_id for o in sol_alt[0][0][fac["id"]]})
        self.assertIn(op_hi.char_id, {o.char_id for o in sol_alt[0][2][fac["id"]]})

        # Case 2: consecutive W,W,R,R (S0 & S1) with 1.10/hr drain MUST be rejected
        sol_con = _solve_cyclic_milp_model(
            shift_hours=12.0,
            templates=templates,
            teams_by_t=[
                {templates[0].key: [tc_hi]},
                {templates[0].key: [tc_hi]},
                {templates[0].key: [tc_lo]},
                {templates[0].key: [tc_lo]},
            ],
            extras_by_t=[{} for _ in range(4)],
            op_drains_by_t=[
                {templates[0].key: {tc_hi.op_ids: (1.10, 0.0, 0.0)}},
                {templates[0].key: {tc_hi.op_ids: (1.10, 0.0, 0.0)}},
                {templates[0].key: {tc_lo.op_ids: (0.0, 0.0, 0.0)}},
                {templates[0].key: {tc_lo.op_ids: (0.0, 0.0, 0.0)}},
            ],
            support_drains_by_t=[{} for _ in range(4)],
            dorm_free_cap_by_t=[20, 20, 20, 20],
            config=cfg_4x12,
            regimes_by_t=[reg, reg, reg, reg],
        )
        self.assertIsNone(sol_con)

    def test_4x6h_lv5_dorms_achieves_75pct_uptime_and_10cycle_feasible(self) -> None:
        from src.cyclic_optimizer import (
            _compute_support_steady_start_morale,
            _pack_cyclic_period_assignment,
            _solve_cyclic_milp_model,
        )
        from src.evaluator import compute_room_drains, evaluate_full_cyclic_schedule
        from src.full_base_optimizer import _clean_full_base_context, _evaluate_team_candidate_full

        starts = _compute_support_steady_start_morale([4.5, 4.5, 4.5, None], 21.0, 24.0)
        self.assertIsNotNone(starts)
        self.assertAlmostEqual(starts[0], 24.0)
        self.assertAlmostEqual(starts[1], 19.5)
        self.assertAlmostEqual(starts[2], 15.0)
        self.assertAlmostEqual(starts[3], 10.5)

        cfg_4x6 = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[],
            exp_levels=[3],
            power_levels=[],
            dorm_levels=[5, 5, 5, 5],
        )
        cfg_4x6["morale"]["dorm_recovery_per_hour"] = 3.5
        fac = cfg_4x6["facilities"]["factories"][0]
        templates = _group_room_templates([fac])
        reg = _evaluate_stage2_regime("m4_6h", (), {}, (), (), [], 0, cfg_4x6)
        ctx = _clean_full_base_context(cfg_4x6, reg.tokens)
        op_star = _make_op(self.db, "Vermeil", elite=1)
        f1, f2, f3, f4, f5 = (
            _make_op(self.db, n, elite=0)
            for n in ("12F", "Yato", "Noir Corne", "Durin", "Rangers")
        )
        tc_star = _evaluate_team_candidate_full(fac, (op_star, f1, f2), ctx, cfg_4x6, 6.0)
        tc_fill = _evaluate_team_candidate_full(fac, (f3, f4, f5), ctx, cfg_4x6, 6.0)
        d_star, _ = compute_room_drains("MANUFACTURE", tc_star.operators, "F_EXP", cfg_4x6, base_ctx=ctx)
        d_fill, _ = compute_room_drains("MANUFACTURE", tc_fill.operators, "F_EXP", cfg_4x6, base_ctx=ctx)

        # Ensure tc_star strictly beats tc_fill and all ops can run 3/4 shifts (16.2 <= 21.0)
        self.assertGreater(tc_star.exp_per_hour, tc_fill.exp_per_hour)
        sol = _solve_cyclic_milp_model(
            shift_hours=6.0,
            templates=templates,
            teams_by_t=[{templates[0].key: [tc_star, tc_fill]} for _ in range(4)],
            extras_by_t=[{} for _ in range(4)],
            op_drains_by_t=[
                {
                    templates[0].key: {
                        tc_star.op_ids: d_star,
                        tc_fill.op_ids: d_fill,
                    }
                }
                for _ in range(4)
            ],
            support_drains_by_t=[{} for _ in range(4)],
            dorm_free_cap_by_t=[20, 20, 20, 20],
            config=cfg_4x6,
            regimes_by_t=[reg, reg, reg, reg],
        )
        self.assertIsNotNone(sol)
        prod_assigns, rest_by_t, sup_assigns = sol
        worked_star = sum(
            1 for t in range(4) if op_star.char_id in {o.char_id for o in prod_assigns[t][fac["id"]]}
        )
        self.assertEqual(worked_star, 3)

        full_shifts = [
            _pack_cyclic_period_assignment(
                reg,
                prod_assigns[t],
                rest_by_t[t],
                [op_star, f1, f2, f3, f4, f5],
                cfg_4x6,
                extra_support=sup_assigns[t],
            )
            for t in range(4)
        ]
        ev = evaluate_full_cyclic_schedule(full_shifts, shift_hours=6.0, config=cfg_4x6, sim_cycles=10)
        self.assertEqual(ev.num_shifts, 4)
        self.assertTrue(ev.steady_state_feasible, f"Violations: {ev.morale_violations}")

    def test_4shift_milp_cache_key_preserves_directed_cyclic_order(self) -> None:
        from src.cyclic_optimizer import _build_cyclic_milp_cache_key

        cfg_4 = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[],
            exp_levels=[3],
            power_levels=[],
            dorm_levels=[1, 1, 1, 1],
        )
        fac = cfg_4["facilities"]["factories"][0]
        templates = _group_room_templates([fac])
        reg = _evaluate_stage2_regime("ck4", (), {}, (), (), [], 0, cfg_4)
        quad = (reg, reg, reg, reg)
        teams_by_t = [{templates[0].key: []} for _ in range(4)]
        empty_4: list[list[Any]] = [[] for _ in range(4)]

        sd_alt = [{"op_x": 1.10}, {}, {"op_x": 1.10}, {}]
        sd_rot = [{}, {"op_x": 1.10}, {}, {"op_x": 1.10}]
        sd_con = [{"op_x": 1.10}, {"op_x": 1.10}, {}, {}]

        k_alt, _, _, _ = _build_cyclic_milp_cache_key(
            quad, templates, teams_by_t, empty_4, empty_4, empty_4, empty_4,
            sd_alt, [20, 20, 20, 20], 12.0, 24.0, 24.0,
        )
        k_rot, _, _, _ = _build_cyclic_milp_cache_key(
            quad, templates, teams_by_t, empty_4, empty_4, empty_4, empty_4,
            sd_rot, [20, 20, 20, 20], 12.0, 24.0, 24.0,
        )
        k_con, _, _, _ = _build_cyclic_milp_cache_key(
            quad, templates, teams_by_t, empty_4, empty_4, empty_4, empty_4,
            sd_con, [20, 20, 20, 20], 12.0, 24.0, 24.0,
        )
        self.assertEqual(k_alt, k_rot)
        self.assertNotEqual(k_alt, k_con)


if __name__ == "__main__":
    unittest.main()
