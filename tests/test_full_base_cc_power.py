"""Integration tests for Control Center and Power Plant MILP optimization."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.evaluator import evaluate_factory, evaluate_full_shift
from src.full_base_optimizer import (
    generate_cc_power_regimes,
    generate_room_teams_full,
    optimize_two_shifts_stage2,
)
from src.layout import build_full_base_config
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills
from src.skills import BaseContext, BaseTokens, EMPTY_PARTNER_REQUIREMENTS, collect_roster_partner_requirements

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
        level = 30 if max_elite == 0 else 30
        skills = resolve_active_skills(o["base_skills"], elite=max_elite, level=level)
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
                level=level,
                max_morale=float(o.get("max_morale", 24.0)),
                active_skills=skills,
                sub_profession=o.get("sub_profession", ""),
            )
        )
    return ops


class FullBaseCCPowerTests(unittest.TestCase):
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

    def test_discovers_gnosis_degenbrecher_combo(self) -> None:
        roster = [
            _make_op(self.db, "Gnosis"),
            _make_op(self.db, "SilverAsh the Reignfrost"),
            _make_op(self.db, "SilverAsh"),
            _make_op(self.db, "Cliffheart"),
            _make_op(self.db, "Degenbrecher"),
            _make_op(self.db, "Swire"),
            _make_op(self.db, "Hoshiguma the Breacher"),
            _make_op(self.db, "12F", elite=0),
            _make_op(self.db, "Goldenglow"),
        ]
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg["facilities"]["office"]["max_operators"] = 0
        cfg["facilities"]["reception"]["max_operators"] = 0
        ev = optimize_two_shifts_stage2(roster, cfg, mode="greedy_shift_a").shift_a
        cc_names = {op.name for op in ev.rooms["control"].operators}
        tp_names = {op.name for op in ev.rooms["tp_1"].operators}
        self.assertIn("Gnosis", cc_names)
        self.assertIn("Degenbrecher", tp_names)
        self.assertEqual(ev.tokens.cc_kjerag_tp_limit, 6)

    def test_discovers_eunectes_lancet_weedy_automation(self) -> None:
        roster = [
            _make_op(self.db, "Eunectes"),
            _make_op(self.db, "Lancet-2"),
            _make_op(self.db, "Weedy"),
            _make_op(self.db, "Passenger"),
            _make_op(self.db, "'Justice Knight'"),
            _make_op(self.db, "Castle-3"),
            _make_op(self.db, "12F", elite=0),
            _make_op(self.db, "Rangers", elite=0),
            _make_op(self.db, "Noir Corne", elite=0),
            _make_op(self.db, "Gravel", elite=1),
        ]
        # With 2 Gold factories, Eunectes in CC + Lancet-2 in Power (eff_pp=5) boosts BOTH
        # Weedy (+75%) and Passenger (+25%) simultaneously!
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[],
            gold_levels=[3, 3],
            exp_levels=[],
            power_levels=[3, 3, 3],
            dorm_levels=[5, 5, 5, 5],
        )
        cfg["facilities"]["office"]["max_operators"] = 0
        cfg["facilities"]["reception"]["max_operators"] = 0
        ev = optimize_two_shifts_stage2(roster, cfg, mode="greedy_shift_a").shift_a
        cc_names = {op.name for op in ev.rooms["control"].operators}
        pwr_names = {op.name for pid in ("power_1", "power_2", "power_3") for op in ev.rooms[pid].operators}
        fac_names = {op.name for fid in ("fac_1", "fac_2") for op in ev.rooms[fid].operators}
        self.assertIn("Eunectes", cc_names)
        self.assertIn("Lancet-2", pwr_names)
        self.assertIn("Weedy", fac_names)
        self.assertEqual(ev.tokens.effective_power_plants, 5)
        self.assertGreaterEqual(max(ev.rooms["fac_1"].efficiency_pct, ev.rooms["fac_2"].efficiency_pct), 75.0)

    def test_immortal_r6_cc_reuse_across_shifts(self) -> None:
        roster = [
            _make_op(self.db, "Ash"),
            _make_op(self.db, "Blitz"),
            _make_op(self.db, "Frost"),
            _make_op(self.db, "Tachanka"),
            _make_op(self.db, "Ela"),
            # Power plants (2 per shift x 2 shifts = 4 ops, none needed in TP)
            _make_op(self.db, "Goldenglow"),
            _make_op(self.db, "Greyy", elite=0),
            _make_op(self.db, "Liskarm"),
            _make_op(self.db, "Lava the Purgatory"),
            # Enough TP ops for 2 shifts of 1 Lv.3 TP
            _make_op(self.db, "Exusiai"),
            _make_op(self.db, "Texas"),
            _make_op(self.db, "Lappland"),
            _make_op(self.db, "SilverAsh"),
            _make_op(self.db, "Cliffheart"),
            _make_op(self.db, "Tequila"),
        ]
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[],
            exp_levels=[],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg["facilities"]["office"]["max_operators"] = 0
        cfg["facilities"]["reception"]["max_operators"] = 0
        ev = optimize_two_shifts_stage2(roster, cfg, mode="cycle_avg", allow_immortal_cc_reuse=True)
        self.assertTrue(ev.steady_state_feasible)
        self.assertEqual(ev.shift_a.max_cc_drain_per_hour, 0.0)
        self.assertEqual(ev.shift_b.max_cc_drain_per_hour, 0.0)
        cc_a = {op.name for op in ev.shift_a.rooms["control"].operators}
        cc_b = {op.name for op in ev.shift_b.rooms["control"].operators}
        self.assertEqual(cc_a, {"Ash", "Blitz", "Frost", "Tachanka", "Ela"})
        self.assertEqual(cc_a, cc_b)
        # Non-CC rooms remain strictly disjoint
        non_cc_a = {op.char_id for fid in ("tp_1", "power_1", "power_2") for op in ev.shift_a.rooms[fid].operators}
        non_cc_b = {op.char_id for fid in ("tp_1", "power_1", "power_2") for op in ev.shift_b.rooms[fid].operators}
        self.assertTrue(non_cc_a.isdisjoint(non_cc_b))

    def test_babel_drain_reduction_lengthens_shift_a(self) -> None:
        roster = [
            _make_op(self.db, "Wiš'adel"),
            _make_op(self.db, "Civilight Eterna"),
            _make_op(self.db, "Swire"),
            _make_op(self.db, "Hoshiguma the Breacher"),
            _make_op(self.db, "Goldenglow"),
            _make_op(self.db, "Greyy", elite=0),
            # 2 shifts of TP ops
            _make_op(self.db, "Exusiai"),
            _make_op(self.db, "Texas"),
            _make_op(self.db, "Lappland"),
            _make_op(self.db, "SilverAsh"),
            _make_op(self.db, "Cliffheart"),
            _make_op(self.db, "Tequila"),
            # Extra CC fillers for Shift B
            _make_op(self.db, "Amiya"),
            _make_op(self.db, "Kal'tsit"),
            _make_op(self.db, "Dobermann"),
            _make_op(self.db, "Nearl"),
            _make_op(self.db, "Projekt Red"),
        ]
        cfg = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg["facilities"]["office"]["max_operators"] = 0
        cfg["facilities"]["reception"]["max_operators"] = 0
        ev = optimize_two_shifts_stage2(roster, cfg, mode="cycle_avg")
        self.assertTrue(ev.steady_state_feasible)
        self.assertAlmostEqual(ev.shift_a.tokens.cc_innate_drain_mod, -0.25)
        self.assertLessEqual(ev.shift_a.tokens.cc_other_room_drain_mod, -0.10)
        self.assertGreater(ev.shift_a_hours, 36.0)

    def test_multiple_automation_operators_stack_order_independently(self) -> None:
        weedy = _make_op(self.db, "Weedy")
        passenger = _make_op(self.db, "Passenger")
        purestream = _make_op(self.db, "Purestream")
        fac = self.cfg_243["facilities"]["factories"][0]
        ctx = BaseContext(
            num_trading_posts=2,
            num_gold_factories=2,
            num_recipe_types=2,
            stationed_names=frozenset(),
            trading_post_names=frozenset(),
            num_elite_facilities=0,
            num_sui_facilities=0,
            num_houei_in_trading=0,
            total_gold_production_lines=2,
            tokens=BaseTokens(full_base_active=True, effective_power_plants=5),
        )
        # Weedy (15%/PP) + Passenger (5%/PP) at eff_pp=5 + 2% innate -> 102% regardless of tuple order
        self.assertAlmostEqual(evaluate_factory(fac, (weedy, passenger), ctx, self.cfg_243).efficiency_pct, 102.0)
        self.assertAlmostEqual(evaluate_factory(fac, (passenger, weedy), ctx, self.cfg_243).efficiency_pct, 102.0)
        # Adding Purestream (+20%/TP * 2 = +40%) + 3% innate -> 143% regardless of tuple order
        for combo in (
            (weedy, passenger, purestream),
            (passenger, weedy, purestream),
            (purestream, passenger, weedy),
        ):
            self.assertAlmostEqual(evaluate_factory(fac, combo, ctx, self.cfg_243).efficiency_pct, 143.0)

    def test_evaluate_power_plant_room_metrics_match_tokens(self) -> None:
        greyy_alt = _make_op(self.db, "Greyy the Lightningbearer")
        spuria = _make_op(self.db, "Spuria")
        friston = _make_op(self.db, "Friston-3")
        kaltsit = _make_op(self.db, "Kal'tsit")

        ev_252 = evaluate_full_shift({"power_1": (greyy_alt,), "power_2": (spuria,)}, self.cfg_252, duration_hours=24.0)
        # EN max drone cap = 235 -> Greyy alt +23% +5% innate = 28%; Spuria 24h avg = 19.375% +5% innate = 24.375%
        self.assertAlmostEqual(ev_252.rooms["power_1"].efficiency_pct, 28.0)
        self.assertAlmostEqual(ev_252.rooms["power_2"].efficiency_pct, 24.375)
        self.assertAlmostEqual(ev_252.tokens.drone_speed_bonus_pct, 52.375)

        ev_243 = evaluate_full_shift(
            {"control": (kaltsit,), "power_1": (greyy_alt,), "power_2": (friston,)},
            self.cfg_243,
            duration_hours=24.0,
        )
        # EN max drone cap = 235 -> Greyy alt +23% +5% innate = 28%; Friston +10% +5% (Kal'tsit) +5% innate = 20%
        self.assertAlmostEqual(ev_243.rooms["power_1"].efficiency_pct, 28.0)
        self.assertAlmostEqual(ev_243.rooms["power_2"].efficiency_pct, 20.0)
        self.assertAlmostEqual(ev_243.tokens.drone_speed_bonus_pct, 48.0)

    def test_global_cc_fallback_and_team_candidate_tag_counts(self) -> None:
        # Global CC fallback without Swire/Amiya/Kal'tsit (include 2 Power fillers so CC ops stay in CC)
        fallback_roster = [
            _make_op(self.db, "Ascalon"),
            _make_op(self.db, "Mon3tr"),
            _make_op(self.db, "Hoshiguma the Breacher"),
            _make_op(self.db, "Ch'en"),
            _make_op(self.db, "Wang"),
            _make_op(self.db, "Goldenglow"),
            _make_op(self.db, "Greyy", elite=0),
        ]
        regs = generate_cc_power_regimes(fallback_roster, self.cfg_252, max_regimes=8)
        self.assertTrue(any(r.tokens.cc_global_tp_eff == 7.0 and r.tokens.cc_global_fac_eff == 3.0 for r in regs))

        # Verify Mantra, Taraxacum, and Violet Mizutsune Orchid are accurately valued in generate_room_teams_full
        mantra = _make_op(self.db, "Mantra")
        taraxacum = _make_op(self.db, "Taraxacum")
        orchid_alt = _make_op(self.db, "Violet Mizutsune Orchid")
        tp = self.cfg_252["facilities"]["trading_posts"][0]
        syn_flags = collect_roster_partner_requirements([mantra, taraxacum, orchid_alt])
        teams = generate_room_teams_full(
            [mantra, taraxacum, orchid_alt],
            tp,
            BaseTokens(full_base_active=True),
            self.cfg_252,
            syn_flags,
            regime_elite_facs=2,
            regime_sui_facs=1,
        )
        self.assertEqual(len(teams), 1)
        # Mantra: 25% + 2%*(2+1 elite)=31%; Taraxacum: 20% + 4%*(1 sui)=24%; Orchid alt: 20%*1=20%; +3% innate -> 78%
        ev_direct = evaluate_full_shift(
            {
                "control": (_make_op(self.db, "Rosmontis"), _make_op(self.db, "Ling")),
                "power_1": (_make_op(self.db, "Blaze"),),
                "tp_1": (mantra, taraxacum, orchid_alt),
            },
            self.cfg_252,
        )
        self.assertAlmostEqual(ev_direct.rooms["tp_1"].efficiency_pct, 78.0)
        self.assertAlmostEqual(teams[0].lmd_per_hour, ev_direct.rooms["tp_1"].lmd_per_hour, places=3)

    def test_data_driven_special_candidate_detection_no_name_list(self) -> None:
        from src.full_base_optimizer import select_candidates_for_facility_full
        from src.roster import ActiveSkill

        def _sk(buff_id: str, room_type: str, eff: float, buff_name: str = "Skill") -> ActiveSkill:
            return ActiveSkill(
                slot_index=0,
                buff_id=buff_id,
                buff_name=buff_name,
                room_type=room_type,
                buff_category=room_type,
                unlock_phase="PHASE_0",
                unlock_level=1,
                base_efficiency=eff,
                targets=(),
                description="",
            )

        # Synthetic unseen operator names carrying real non-scalar buff_ids
        syn_pi = OwnedOperator(
            char_id="syn_pi_01",
            name="Synthetic PI Consumer",
            rarity=6,
            profession="SNIPER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_sk("manu_prod_spd_bd[010]", "MANUFACTURE", 0.0, "Synthetic PI Skill"),),
        )
        syn_cap = OwnedOperator(
            char_id="syn_cap_01",
            name="Synthetic Cap Feeder",
            rarity=5,
            profession="DEFENDER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_sk("manu_prod_limit&cost[010]", "MANUFACTURE", 0.0, "Synthetic Cap Skill"),),
        )
        syn_var_tp = OwnedOperator(
            char_id="syn_var_tp_01",
            name="Synthetic Variable TP",
            rarity=5,
            profession="SUPPORTER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_sk("trade_ord_spd_variable3[000]", "TRADING", 0.0, "Synthetic Variable Order Skill"),),
        )
        # Surround with plain scalar Factory/TP fillers and tiny max_candidates so only top specials survive
        plain_fac_fillers = [
            OwnedOperator(
                char_id=f"plain_f_{i}",
                name=f"Plain Fac {i}",
                rarity=4,
                profession="GUARD",
                nation_id="",
                group_id="",
                team_id="",
                elite=1,
                level=1,
                max_morale=24.0,
                active_skills=(_sk("manu_prod_spd[000]", "MANUFACTURE", 15.0, "Plain"),),
            )
            for i in range(15)
        ]
        plain_tp_fillers = [
            OwnedOperator(
                char_id=f"plain_t_{i}",
                name=f"Plain TP {i}",
                rarity=4,
                profession="GUARD",
                nation_id="",
                group_id="",
                team_id="",
                elite=1,
                level=1,
                max_morale=24.0,
                active_skills=(_sk("trade_ord_spd[000]", "TRADING", 20.0, "Plain"),),
            )
            for i in range(15)
        ]

        tok_pi = BaseTokens(full_base_active=True, perception_info=50, dorm_operators_count=20)
        fac = self.cfg_252["facilities"]["factories"][0]
        picked_fac = select_candidates_for_facility_full(
            plain_fac_fillers + [syn_pi, syn_cap],
            fac,
            tok_pi,
            EMPTY_PARTNER_REQUIREMENTS,
            max_candidates=10,
            config=self.cfg_252,
        )
        picked_fac_names = {o.name for o in picked_fac}
        self.assertIn("Synthetic PI Consumer", picked_fac_names)
        # Note: manu_prod_limit&cost[010] is a Bubble capacity feeder (special when Bubble/Vermeil present)
        self.assertEqual(picked_fac[0].name, "Synthetic PI Consumer")

        tp = self.cfg_252["facilities"]["trading_posts"][0]
        picked_tp = select_candidates_for_facility_full(
            plain_tp_fillers + [syn_var_tp],
            tp,
            BaseTokens(full_base_active=True),
            EMPTY_PARTNER_REQUIREMENTS,
            max_candidates=10,
            config=self.cfg_252,
        )
        picked_tp_names = {o.name for o in picked_tp}
        self.assertIn("Synthetic Variable TP", picked_tp_names)

    def test_data_driven_cc_archetype_discovery_includes_all_distinct_regimes(self) -> None:
        from src.full_base_optimizer import _discover_cc_groups, generate_stage2_regimes
        from src.roster import ActiveSkill

        regs = generate_stage2_regimes(self.all_ops, self.cfg_243, max_regimes=None)
        reg_names = [r.name for r in regs]
        for expected_prefixes in (
            ("r6_immortal",),
            ("automation_eunectes",),
            ("karlan_global",),
            ("karlan_babel",),
            ("sui_wp", "wp_sui_mulberry"),
            ("ave_mujica_passion",),
            ("factory_factions",),
            ("sr_bassline_eunectes",),
            ("minimal_clean",),
        ):
            self.assertTrue(
                any(name.startswith(expected_prefixes) for name in reg_names),
                f"Expected archetype prefix in {expected_prefixes} missing from {reg_names}",
            )
        sui_reg = next(r for r in regs if r.name.startswith(("sui_wp", "wp_sui_mulberry")))
        self.assertGreater(sui_reg.tokens.worldly_plight, 0)

        def _ctrl_sk(buff_id: str) -> ActiveSkill:
            return ActiveSkill(
                slot_index=0,
                buff_id=buff_id,
                buff_name="Synthetic",
                room_type="CONTROL",
                buff_category="CONTROL",
                unlock_phase="PHASE_0",
                unlock_level=1,
                base_efficiency=0.0,
                targets=(),
                description="",
            )

        syn_mujica = OwnedOperator(
            char_id="syn_mujica_01",
            name="Synthetic Unseen Passion Op",
            rarity=5,
            profession="SUPPORTER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_ctrl_sk("control_mp_cost&trade[000]"),),
        )
        syn_eunectes = OwnedOperator(
            char_id="syn_eun_01",
            name="Synthetic Unseen PowerBot Op",
            rarity=6,
            profession="DEFENDER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_ctrl_sk("control_pow_bot[000]"),),
        )
        groups = _discover_cc_groups([syn_mujica, syn_eunectes])
        self.assertIn("syn_mujica_01", {op.char_id for op in groups["ave_mujica"]})
        self.assertIn("syn_eun_01", {op.char_id for op in groups["eunectes"]})

    def test_shift_b_stage2_regimes_returns_multiple_distinct_cc_archetypes(self) -> None:
        from src.full_base_optimizer import (
            _build_shift_b_stage2_regimes,
            _cc_only_token_signature,
            generate_stage2_regimes,
        )

        regs_a = generate_stage2_regimes(self.all_ops, self.cfg_243, max_regimes=None)
        reg_a = next(r for r in regs_a if r.name.startswith("karlan_"))
        dorm_ids_a = {op.char_id for ops in reg_a.dorm_token_ops.values() for op in ops}
        working_a_ids = set(reg_a.reserved_ids) - dorm_ids_a

        b_regs = _build_shift_b_stage2_regimes(
            reg_a,
            self.all_ops,
            self.cfg_243,
            allow_immortal_cc_reuse=True,
            max_shift_b=None,
        )
        self.assertGreaterEqual(len(b_regs), 3)
        distinct_cc_sigs = {_cc_only_token_signature(r) for r in b_regs}
        self.assertGreaterEqual(len(distinct_cc_sigs), 3)
        for rb in b_regs:
            dorm_ids_b = {op.char_id for ops in rb.dorm_token_ops.values() for op in ops}
            working_b_ids = set(rb.reserved_ids) - dorm_ids_b
            self.assertEqual(working_a_ids & working_b_ids, set())

    def test_two_shift_milp_jointly_optimizes_unlocked_support_and_faction_synergy(self) -> None:
        from src.full_base_optimizer import optimize_two_shifts_stage2
        from src.roster import ActiveSkill

        def _sk(buff_id: str, room_type: str, eff: float, buff_name: str = "Skill") -> ActiveSkill:
            return ActiveSkill(
                slot_index=0,
                buff_id=buff_id,
                buff_name=buff_name,
                room_type=room_type,
                buff_category=room_type,
                unlock_phase="PHASE_0",
                unlock_level=1,
                base_efficiency=eff,
                targets=(),
                description="",
            )

        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2],
            exp_levels=[2],
            power_levels=[3],
            dorm_levels=[1, 1],
        )
        cfg_small["morale"] = dict(self.base_config["morale"], dorm_recovery_per_hour=2.0)

        mantra = _make_op(self.db, "Mantra", elite=2)
        elite_support = OwnedOperator(
            char_id="syn_elite_pwr",
            name="SynElitePower",
            rarity=6,
            profession="CASTER",
            nation_id="rhodes",
            group_id="elite",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_sk("power_rec_spd[000]", "POWER", 10.0, "Elite Power"),),
        )
        # Dual-role op who is high-value in Gold Factory AND moderately fast in HR Office
        dual_role = OwnedOperator(
            char_id="syn_dual_role",
            name="SynDualRole",
            rarity=5,
            profession="SUPPORTER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(
                _sk("manu_prod_spd[002]", "MANUFACTURE", 35.0, "Strong Fac"),
                _sk("hire_spd[000]", "HIRE", 45.0, "Fast Office"),
            ),
        )
        spare_office = OwnedOperator(
            char_id="syn_off_only",
            name="SynOfficeOnly",
            rarity=4,
            profession="GUARD",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_sk("hire_spd[000]", "HIRE", 30.0, "Office"),),
        )
        spare_pwr = OwnedOperator(
            char_id="syn_pwr_high",
            name="SynPowerHigh",
            rarity=4,
            profession="CASTER",
            nation_id="",
            group_id="",
            team_id="",
            elite=2,
            level=30,
            max_morale=24.0,
            active_skills=(_sk("power_rec_spd[000]", "POWER", 20.0, "Strong Power"),),
        )
        named = [
            mantra,
            elite_support,
            dual_role,
            spare_office,
            spare_pwr,
            _make_op(self.db, "Swire", elite=2),
            _make_op(self.db, "Kal'tsit", elite=2),
            _make_op(self.db, "Ascalon", elite=2),
            _make_op(self.db, "Mon3tr", elite=2),
        ]
        used = {o.char_id for o in named}
        r6 = {"Ash", "Blitz", "Frost", "Tachanka", "Ela", "Doc", "Fuze"}
        fillers = [op for op in self.all_ops if op.char_id not in used and op.name not in r6][:30]
        roster = named + fillers

        ev = optimize_two_shifts_stage2(roster, cfg_small, mode="cycle_avg")
        self.assertTrue(ev.steady_state_feasible)

        dorm_ids = {d["id"] for d in cfg_small["facilities"]["dormitories"]}
        work_a = {
            op.char_id
            for fid, rm in ev.shift_a.rooms.items()
            if fid not in dorm_ids
            for op in rm.operators
        }
        work_b = {
            op.char_id
            for fid, rm in ev.shift_b.rooms.items()
            if fid not in dorm_ids
            for op in rm.operators
        }
        # No non-immortal working operator reused across Shift A and Shift B
        self.assertEqual(work_a & work_b, set())

        # Unlocked Power, Office, and Reception slots are filled on both shifts
        for sh_label, sh in (("A", ev.shift_a), ("B", ev.shift_b)):
            self.assertGreaterEqual(len(sh.rooms["power_1"].operators), 1, f"Shift {sh_label} Power empty")
            self.assertGreaterEqual(len(sh.rooms["office"].operators), 1, f"Shift {sh_label} Office empty")
            self.assertGreaterEqual(len(sh.rooms["reception"].operators), 1, f"Shift {sh_label} Reception empty")

        # Joint MILP should pair SynElitePower (only +10% drone, lower than +20% SynPowerHigh) with Mantra's TP shift
        # and place SynDualRole in Factory rather than sacrificing +35% Factory for +45% Office.
        mantra_shift = ev.shift_a if any(o.name == "Mantra" for o in ev.shift_a.rooms["tp_1"].operators) else ev.shift_b
        if any(o.name == "Mantra" for o in mantra_shift.rooms["tp_1"].operators):
            pwr_names = {o.name for o in mantra_shift.rooms["power_1"].operators}
            self.assertIn("SynElitePower", pwr_names)
        dual_in_fac = any(
            o.char_id == "syn_dual_role"
            for sh in (ev.shift_a, ev.shift_b)
            for fid, rm in sh.rooms.items()
            if fid.startswith("fac_")
            for o in rm.operators
        )
        self.assertTrue(dual_in_fac, "Expected dual-role op in Factory rather than pre-locked in Office")

    def test_two_shift_balanced_gold_and_focus_modes(self) -> None:
        from src.full_base_optimizer import optimize_two_shifts_stage2

        cfg_small = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[3],
            power_levels=[3],
            dorm_levels=[1, 1],
        )
        cfg_small["morale"] = dict(self.base_config["morale"], dorm_recovery_per_hour=2.0)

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

        ev_bal = optimize_two_shifts_stage2(roster, cfg_small, mode="cycle_avg", focus="parity")
        ev_gold = optimize_two_shifts_stage2(roster, cfg_small, mode="cycle_avg", focus="gold")
        ev_exp = optimize_two_shifts_stage2(roster, cfg_small, mode="cycle_avg", focus="exp")

        self.assertTrue(ev_bal.steady_state_feasible)
        self.assertTrue(ev_gold.steady_state_feasible)
        self.assertTrue(ev_exp.steady_state_feasible)
        self.assertGreater(ev_gold.avg_gold_produced_per_hour, ev_exp.avg_gold_produced_per_hour)
        self.assertGreater(ev_exp.avg_exp_per_hour, ev_gold.avg_exp_per_hour)

    def test_cross_shift_drone_lp_and_multi_tp_selection(self) -> None:
        from src.evaluator import evaluate_full_shift, evaluate_optimal_drone_allocation
        from src.optimizer import apply_focus_weights

        cfg_p = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2, 2, 2],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg_gold = apply_focus_weights(cfg_p, "gold")
        proviso = _make_op(self.db, "Proviso", elite=2)
        quartz = _make_op(self.db, "Quartz", elite=1)
        fang = _make_op(self.db, "Fang", elite=1)
        purestream = _make_op(self.db, "Purestream", elite=2)
        goldenglow = _make_op(self.db, "Goldenglow", elite=2)
        greyy = _make_op(self.db, "Greyy", elite=0)

        # Shift 1 has Proviso Lv.2 TP (~41.7 LMD/drone), Shift 2 has vanilla Lv.2 TP (~29.7 LMD/drone)
        sh1 = evaluate_full_shift(
            {
                "tp_1": (proviso, quartz),
                "fac_1": (purestream,),
                "power_1": (goldenglow,),
                "power_2": (greyy,),
            },
            cfg_gold,
            duration_hours=12.0,
            cap_window_hours=12.0,
        )
        sh2 = evaluate_full_shift(
            {
                "tp_1": (fang, quartz),
                "fac_1": (purestream,),
                "power_1": (goldenglow,),
                "power_2": (greyy,),
            },
            cfg_gold,
            duration_hours=12.0,
            cap_window_hours=12.0,
        )
        # Verify cross-shift LP beats same-shift co-allocation when S1 runs Proviso and S2 runs vanilla
        # Use Gold Focus where w_gold=4.0, w_exp=1.0:
        # Both shifts produce ~25 drones/hr; cross-shift sends ALL S2 drones to Gold Factory and S1 drones to Proviso TP
        # (self-funded ratio = g_pd_tp / gold_pd -> matches exact cross-shift LP optimum!)
        bonus, summary = evaluate_optimal_drone_allocation(
            [sh1, sh2], [0.5, 0.5], cfg_gold, shift_labels=["S1", "S2"]
        )
        self.assertGreater(bonus, 0.0)
        self.assertIn("Trading Post 1", summary)
        self.assertIn("Gold Factory", summary)

        # Compare against same-shift-only upper bound (splitting S1 and S2 independently)
        b1, _ = evaluate_optimal_drone_allocation([sh1], [1.0], cfg_gold)
        b2, _ = evaluate_optimal_drone_allocation([sh2], [1.0], cfg_gold)
        same_shift_bonus = 0.5 * (b1 + b2)
        self.assertGreater(bonus, same_shift_bonus + 1.0)

        # Simultaneous multi-TP selection: Closure (600/bar, 25/drone) vs vanilla (500/bar, 29.69/drone)
        cfg_2tp = build_full_base_config(
            self.base_config,
            tp_levels=[3, 3],
            gold_levels=[3],
            exp_levels=[3],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        closure = _make_op(self.db, "Closure", elite=2)
        sh_multi = evaluate_full_shift(
            {
                "tp_1": (closure,),
                "tp_2": (fang,),
                "fac_1": (purestream,),
                "power_1": (goldenglow,),
            },
            cfg_2tp,
            duration_hours=12.0,
            cap_window_hours=12.0,
        )
        b_multi, sum_multi = evaluate_optimal_drone_allocation([sh_multi], [1.0], cfg_2tp)
        self.assertGreater(b_multi, 0.0)
        # In parity mode, Closure (25.0 / 0.0417 = 600/bar) yields strictly higher self-funded value than vanilla
        # (25.0 / (1 + 0.041667/0.041667) = 12.5 vs 29.69 / (1 + 0.059375/0.041667) = 12.24)
        self.assertTrue(
            "Trading Post 1" in sum_multi or "Gold Factory" in sum_multi,
            f"Unexpected multi-TP summary: {sum_multi}",
        )

    def test_drone_allocation_detail_reports_exact_resource_deltas_and_daily_units(self) -> None:
        from src.evaluator import (
            evaluate_full_shift,
            evaluate_optimal_drone_allocation,
            evaluate_optimal_drone_allocation_detail,
        )
        from src.optimizer import apply_focus_weights

        cfg_p = build_full_base_config(
            self.base_config,
            tp_levels=[2],
            gold_levels=[2, 2, 2],
            exp_levels=[3, 3],
            power_levels=[3, 3],
            dorm_levels=[1, 1, 1, 1],
        )
        cfg_gold = apply_focus_weights(cfg_p, "gold")
        proviso = _make_op(self.db, "Proviso", elite=2)
        quartz = _make_op(self.db, "Quartz", elite=1)
        fang = _make_op(self.db, "Fang", elite=1)
        purestream = _make_op(self.db, "Purestream", elite=2)
        goldenglow = _make_op(self.db, "Goldenglow", elite=2)
        greyy = _make_op(self.db, "Greyy", elite=0)

        sh1 = evaluate_full_shift(
            {"tp_1": (proviso, quartz), "fac_1": (purestream,), "power_1": (goldenglow,), "power_2": (greyy,)},
            cfg_gold, duration_hours=12.0, cap_window_hours=12.0,
        )
        sh2 = evaluate_full_shift(
            {"tp_1": (fang, quartz), "fac_1": (purestream,), "power_1": (goldenglow,), "power_2": (greyy,)},
            cfg_gold, duration_hours=12.0, cap_window_hours=12.0,
        )

        detail = evaluate_optimal_drone_allocation_detail([sh1, sh2], [0.5, 0.5], cfg_gold)
        b_wrap, s_wrap = evaluate_optimal_drone_allocation([sh1, sh2], [0.5, 0.5], cfg_gold)
        self.assertAlmostEqual(detail.bonus_per_hour, b_wrap, places=6)
        self.assertEqual(detail.target_summary, s_wrap)
        self.assertGreater(detail.drone_gold_produced_per_hour, 0.0)
        self.assertGreater(detail.drone_lmd_per_hour, 0.0)
        self.assertGreater(detail.drone_gold_consumed_per_hour, 0.0)
        self.assertAlmostEqual(detail.drone_exp_per_hour, 0.0, places=6)
        self.assertIn("bars/d", detail.target_summary)
        self.assertIn("LMD/d", detail.target_summary)
        self.assertAlmostEqual(sum(s.share_pct for s in detail.allocations), 100.0, delta=1.5)
        self.assertAlmostEqual(
            sum(s.output_per_day for s in detail.allocations if s.output_unit == "bars/d"),
            detail.drone_gold_produced_per_hour * 24.0,
            delta=0.1,
        )
        self.assertAlmostEqual(
            sum(s.output_per_day for s in detail.allocations if s.output_unit == "LMD/d"),
            detail.drone_lmd_per_hour * 24.0,
            delta=1.0,
        )

        # Verify exp focus sends 100% of drones to EXP Factory Lv3 with exact EXP/d delta
        cfg_exp = apply_focus_weights(
            build_full_base_config(
                self.base_config,
                tp_levels=[2],
                gold_levels=[3, 3],
                exp_levels=[3],
                power_levels=[3, 3],
                dorm_levels=[1, 1, 1, 1],
            ),
            "exp",
        )
        sh_exp = evaluate_full_shift(
            {"tp_1": (fang,), "fac_1": (purestream,), "fac_2": (purestream,), "fac_3": (fang,), "power_1": (goldenglow,), "power_2": (greyy,)},
            cfg_exp, duration_hours=12.0, cap_window_hours=12.0,
        )
        det_exp = evaluate_optimal_drone_allocation_detail([sh_exp], [1.0], cfg_exp)
        self.assertGreater(det_exp.drone_exp_per_hour, 0.0)
        self.assertIn("EXP/d", det_exp.target_summary)
        self.assertAlmostEqual(
            det_exp.drone_exp_per_hour,
            sh_exp.drone_rate_per_hour * 0.05 * float(cfg_exp["economics"]["exp_factory_base_exp_per_hour"]["3"]),
            places=5,
        )

    def test_allow_tp_drones_false_covers_gold_deficit_then_routes_leftover_to_exp(self) -> None:
        from ortools.linear_solver import pywraplp
        from src.evaluator import evaluate_full_shift, evaluate_optimal_drone_allocation_detail
        from src.full_base_optimizer import (
            _add_milp_drone_valuation_terms,
            _evaluate_stage2_regime,
            generate_room_teams_full,
        )
        from src.optimizer import BalancedGoldAccumulator, _group_room_templates, apply_focus_weights
        from src.skills import collect_roster_partner_requirements

        proviso = _make_op(self.db, "Proviso", elite=2)
        quartz = _make_op(self.db, "Quartz", elite=1)
        purestream = _make_op(self.db, "Purestream", elite=2)
        fang = _make_op(self.db, "Fang", elite=1)
        goldenglow = _make_op(self.db, "Goldenglow", elite=2)
        greyy = _make_op(self.db, "Greyy", elite=0)

        cfg_gold2 = apply_focus_weights(
            build_full_base_config(
                self.base_config,
                tp_levels=[2],
                gold_levels=[2, 2],
                exp_levels=[3],
                power_levels=[3, 3],
                dorm_levels=[1, 1, 1, 1],
            ),
            "gold",
        )
        cfg_gold2["economics"]["allow_tp_drones"] = False
        sh = evaluate_full_shift(
            {
                "tp_1": (proviso, quartz),
                "fac_1": (purestream,),
                "fac_2": (fang,),
                "fac_3": (fang,),
                "power_1": (goldenglow,),
                "power_2": (greyy,),
            },
            cfg_gold2,
            duration_hours=12.0,
            cap_window_hours=12.0,
        )
        deficit_hr = max(0.0, sh.gold_consumed_per_hour - sh.gold_produced_per_hour)
        self.assertGreater(deficit_hr, 0.0)
        det = evaluate_optimal_drone_allocation_detail([sh], [1.0], cfg_gold2)
        self.assertAlmostEqual(det.drone_lmd_per_hour, 0.0, places=6)
        self.assertAlmostEqual(det.drone_gold_consumed_per_hour, 0.0, places=6)
        self.assertAlmostEqual(det.drone_gold_produced_per_hour, deficit_hr, places=4)
        self.assertGreater(det.drone_exp_per_hour, 0.0)
        self.assertNotIn("Trading Post", det.target_summary)
        self.assertIn("Gold Factory", det.target_summary)
        self.assertIn("EXP Factory Lv3", det.target_summary)

        # Verify _add_milp_drone_valuation_terms creates zero TP drone variables when allow_tp_drones=False
        solver = pywraplp.Solver.CreateSolver("SCIP") or pywraplp.Solver.CreateSolver("CBC")
        self.assertIsNotNone(solver)
        reg = _evaluate_stage2_regime("dt_test", (), {"power_1": (goldenglow,), "power_2": (greyy,)}, (), (), [], 0, cfg_gold2)
        facs = cfg_gold2["facilities"]["trading_posts"] + cfg_gold2["facilities"]["factories"]
        templates = _group_room_templates(facs)
        pool = [proviso, quartz, purestream, fang]
        partner_reqs = collect_roster_partner_requirements(pool)
        rvars = {}
        for tpl in templates:
            teams = generate_room_teams_full(
                pool, tpl.representative, reg.tokens, cfg_gold2, partner_reqs, max_teams=5
            )
            rvars[tpl.key] = [(tc, solver.BoolVar(f"x_{tpl.key}_{i}")) for i, tc in enumerate(teams)]
        acc = BalancedGoldAccumulator(float(cfg_gold2["economics"]["lmd_per_gold_bar"]))
        _add_milp_drone_valuation_terms(
            solver, "s0", rvars, {t.key: t for t in templates}, [], reg, cfg_gold2, 1.0, 83.33, gold_acc=acc
        )
        var_names = [v.name() for v in solver.variables()]
        self.assertFalse(any("_dr_btp_" in n for n in var_names))
        self.assertTrue(any("_dr_bg" in n for n in var_names))
        self.assertTrue(any("_dr_be" in n for n in var_names))

    def test_milp_drone_no_phantom_vanilla_tp_for_pepe_only(self) -> None:
        from ortools.linear_solver import pywraplp
        from src.full_base_optimizer import (
            _add_milp_drone_valuation_terms,
            _evaluate_stage2_regime,
            generate_room_teams_full,
        )
        from src.optimizer import BalancedGoldAccumulator, _group_room_templates
        from src.skills import collect_roster_partner_requirements

        pepe = _make_op(self.db, "Pepe", elite=2)
        goldenglow = _make_op(self.db, "Goldenglow", elite=2)

        for gold_lvs in ([], [3]):
            cfg_pepe = build_full_base_config(
                self.base_config,
                tp_levels=[3],
                gold_levels=gold_lvs,
                exp_levels=[],
                power_levels=[3],
                dorm_levels=[1, 1, 1, 1],
            )
            reg = _evaluate_stage2_regime(
                name="pepe_test",
                cc_ops=(),
                power_assignments={"power_1": (goldenglow,)},
                office_ops=(),
                reception_ops=(),
                dorm_dedicated=[],
                assumed_dorm_count=0,
                config=cfg_pepe,
            )
            facs = cfg_pepe["facilities"]["trading_posts"] + cfg_pepe["facilities"]["factories"]
            tpls = _group_room_templates(facs)
            tpl_by_key = {t.key: t for t in tpls}
            syn = collect_roster_partner_requirements([pepe])
            solver = pywraplp.Solver.CreateSolver("SCIP")
            rvars = {}
            for tpl in tpls:
                teams = generate_room_teams_full(
                    [pepe], tpl.representative, reg.tokens, cfg_pepe, syn, duration_hours=12.0
                )
                rlist = [(tc, solver.NumVar(1.0, 1.0, f"x_{tpl.key}_{i}")) for i, tc in enumerate(teams[:1])]
                rvars[tpl.key] = rlist
            acc = BalancedGoldAccumulator(500.0)
            _, dgp, _, _, dv = _add_milp_drone_valuation_terms(
                solver, "t0", rvars, tpl_by_key, [], reg, cfg_pepe, 1.0, 25.0, gold_acc=acc
            )
            if not gold_lvs:
                # Non-balanced TP-only with Pepe: zero phantom vanilla TP drones!
                self.assertEqual(dv, [])
                self.assertEqual(acc.lmd_terms, [])
                self.assertEqual(acc.gold_cons_terms, [])
            else:
                # Balanced mode with Pepe + Gold Factory: only d_gold allowed, zero TP drone terms!
                self.assertEqual(acc.lmd_terms, [])
                self.assertEqual(acc.gold_cons_terms, [])
                self.assertEqual(len(dgp), 1)

    def test_muelsyse_rhine_drone_bonus_routed_into_d_expr(self) -> None:
        from ortools.linear_solver import pywraplp
        from src.full_base_optimizer import (
            SupportPowerCand,
            _add_support_faction_terms,
            _evaluate_stage2_regime,
            _group_room_templates,
        )

        muelsyse = _make_op(self.db, "Muelsyse", elite=2)
        nasti = _make_op(self.db, "Nasti", elite=2)
        saria = _make_op(self.db, "Saria", elite=2)
        cfg_rh = build_full_base_config(
            self.base_config,
            tp_levels=[3],
            gold_levels=[3],
            exp_levels=[],
            power_levels=[3],
            dorm_levels=[1, 1, 1, 1],
        )
        reg = _evaluate_stage2_regime(
            name="mly_test",
            cc_ops=(),
            power_assignments={"power_1": ()},
            office_ops=(),
            reception_ops=(),
            dorm_dedicated=[],
            assumed_dorm_count=0,
            config=cfg_rh,
        )
        tpls = _group_room_templates(cfg_rh["facilities"]["trading_posts"] + cfg_rh["facilities"]["factories"])
        tpl_by_key = {t.key: t for t in tpls}
        solver = pywraplp.Solver.CreateSolver("SCIP")
        from src.optimizer import TeamCandidate

        tc_fac = TeamCandidate(
            operators=(nasti, saria),
            op_ids=frozenset({nasti.char_id, saria.char_id}),
            max_drain=1.0,
            lmd_per_hour=0.0,
            gold_prod_per_hour=1.0,
            gold_lmd_equiv_per_hour=500.0,
            gold_cons_per_hour=0.0,
            exp_per_hour=0.0,
            primary_value=500.0,
        )
        x_fac = solver.NumVar(1.0, 1.0, "xf")
        vp = solver.NumVar(1.0, 1.0, "vp")
        pc = SupportPowerCand(op=muelsyse, drone_delta=1.5, drain_per_hour=1.0, rhine_count=1)
        extra_drone_terms: list = []
        _, _, _, _, _, sf_sec = _add_support_faction_terms(
            solver=solver,
            shift_tag="t0",
            rvars={"fac_1": [(tc_fac, x_fac)]},
            tpl_by_key=tpl_by_key,
            pwr_vars=[(pc, vp)],
            off_vars=[],
            rec_vars=[],
            reg_t=reg,
            config=cfg_rh,
            shift_hours=12.0,
            sw=1.0,
            n_free_power_slots=1,
            w_drone=20.0,
            extra_drone_rate_terms=extra_drone_terms,
        )
        self.assertEqual(sf_sec, [])
        self.assertEqual(len(extra_drone_terms), 1)
        solver.Maximize(solver.Sum(extra_drone_terms))
        self.assertEqual(solver.Solve(), pywraplp.Solver.OPTIMAL)
        # 2 Rhine ops in Factory (Nasti, Saria) -> 0.30 * 2 = 0.60 drones/hr routed into d_expr
        self.assertAlmostEqual(solver.Objective().Value(), 0.60, places=5)


if __name__ == "__main__":
    unittest.main()
