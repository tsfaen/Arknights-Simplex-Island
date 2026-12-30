"""Unit and integration tests for Simplex Island."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.evaluator import (
    build_base_context,
    compute_balanced_gold_effective_lmd,
    compute_drone_value,
    evaluate_factory,
    evaluate_full_shift,
    evaluate_optimal_drone_allocation,
    evaluate_trading_post,
    evaluate_two_shift_schedule,
    extract_tp_streams,
    score_balanced_gold_objective,
)
from src.layout import apply_layout_preset, build_full_base_config, build_layout_config, extract_layout_levels
from src.optimizer import BalancedGoldAccumulator, apply_focus_weights, optimize_two_shifts
from src.roster import OwnedOperator, load_operator_db, resolve_active_skills

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "base_config.json"
DB_PATH = PROJECT_ROOT / "data" / "operators_base_skills.json"


def _make_op(
    db: dict[str, dict],
    name: str,
    elite: int = 2,
    level: int = 30,
) -> OwnedOperator:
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


class BaseOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cls.config = json.load(f)
        cls.db = load_operator_db(DB_PATH)
        cls.tp3 = cls.config["facilities"]["trading_posts"][0]
        cls.tp2 = build_layout_config(cls.config, [2], [3], [3])["facilities"]["trading_posts"][0]
        cls.fac_gold = build_layout_config(cls.config, [3], [3], [3])["facilities"]["factories"][0]
        cls.fac_exp = build_layout_config(cls.config, [3], [3], [3])["facilities"]["factories"][1]

    def test_elite_skill_unlocking(self) -> None:
        exusiai_e0 = _make_op(self.db, "Exusiai", elite=0, level=1)
        exusiai_e2 = _make_op(self.db, "Exusiai", elite=2, level=1)
        self.assertEqual(exusiai_e0.trading_skills[0].base_efficiency, 20.0)
        self.assertEqual(exusiai_e2.trading_skills[0].base_efficiency, 35.0)

        yato_lv1 = _make_op(self.db, "Yato", elite=0, level=1)
        yato_lv30 = _make_op(self.db, "Yato", elite=0, level=30)
        self.assertEqual(len(yato_lv1.factory_skills), 0)
        self.assertEqual(yato_lv30.factory_skills[0].base_efficiency, 15.0)

    def test_vermeil_and_bubble_override(self) -> None:
        vermeil = _make_op(self.db, "Vermeil", elite=2)
        cuora = _make_op(self.db, "Cuora", elite=2)
        noir = _make_op(self.db, "Noir Corne", elite=0, level=30)
        bubble = _make_op(self.db, "Bubble", elite=2)
        vulcan = _make_op(self.db, "Vulcan", elite=2)

        ctx = build_base_context({}, self.config)

        # Vermeil (+8 cap) + Cuora (+10% +10 cap) + Noir Corne (+10% +10 cap) => 28*2% + 20% + 3% innate = 79%
        ev_v = evaluate_factory(self.fac_exp, (vermeil, cuora, noir), ctx, self.config)
        self.assertAlmostEqual(ev_v.efficiency_pct, 79.0)

        # Bubble (+10 cap -> 10%) + Vulcan (-5% + 19*3%=57%) + Cuora (+10% prod + 10 cap -> 20%) + 3% innate => 85%
        ev_b = evaluate_factory(self.fac_exp, (bubble, vulcan, cuora), ctx, self.config)
        self.assertAlmostEqual(ev_b.efficiency_pct, 85.0)

        # Bubble + Vermeil + Vulcan: Bubble overrides Vermeil!
        ev_bv = evaluate_factory(self.fac_exp, (bubble, vermeil, vulcan), ctx, self.config)
        # Bubble (+10->10), Vermeil (+8->8), Vulcan (-5 + 19*3=57) + 3% innate => 73%
        self.assertAlmostEqual(ev_bv.efficiency_pct, 73.0)

    def test_waai_fu_cap(self) -> None:
        waai_fu = _make_op(self.db, "Waai Fu", elite=2)
        castle = _make_op(self.db, "Castle-3", elite=0, level=30)  # +30% EXP
        spot = _make_op(self.db, "Spot", elite=1)  # +30% Gold
        ctx = build_base_context({}, self.config)

        # In EXP factory, only Castle-3 (+30%) gives productivity -> Waai Fu adds +30% + 3% innate -> 63%
        ev_one = evaluate_factory(self.fac_exp, (waai_fu, castle, spot), ctx, self.config)
        self.assertAlmostEqual(ev_one.efficiency_pct, 63.0)

        # Two +30% EXP operators -> other_prod=60% -> Waai Fu capped at +40% + 3% innate -> 103%
        frostleaf = _make_op(self.db, "Frostleaf", elite=1)  # +30% EXP
        ev_cap = evaluate_factory(self.fac_exp, (waai_fu, castle, frostleaf), ctx, self.config)
        self.assertAlmostEqual(ev_cap.efficiency_pct, 103.0)

    def test_purestream_and_weedy_ignore_power(self) -> None:
        purestream = _make_op(self.db, "Purestream", elite=2)
        weedy = _make_op(self.db, "Weedy", elite=2)
        gravel = _make_op(self.db, "Gravel", elite=1)  # +35% Gold
        ctx = build_base_context({}, self.config)

        # Purestream (+40% from 2 TPs) + Gravel (+35%) + 2% innate = +77% Gold
        ev_pg = evaluate_factory(self.fac_gold, (purestream, gravel), ctx, self.config)
        self.assertAlmostEqual(ev_pg.efficiency_pct, 77.0)

        # Weedy zeroes Gravel (+35%->0%), ignores Power Plants (0%), keeps Purestream (+40%) + 3% innate = 43%
        ev_wp = evaluate_factory(self.fac_gold, (weedy, purestream, gravel), ctx, self.config)
        self.assertAlmostEqual(ev_wp.efficiency_pct, 43.0)

    def test_shamare_proviso_tequila_and_degenbrecher(self) -> None:
        shamare = _make_op(self.db, "Shamare", elite=2)
        proviso = _make_op(self.db, "Proviso", elite=2)
        tequila = _make_op(self.db, "Tequila", elite=2)
        degen = _make_op(self.db, "Degenbrecher", elite=2)
        silverash = _make_op(self.db, "SilverAsh", elite=2)

        ctx = build_base_context({}, self.config)
        ev_spt = evaluate_trading_post(self.tp3, (shamare, proviso, tequila), ctx, self.config, duration_hours=24.0)
        # Whispers (+90%) + 3% innate = 93%
        self.assertAlmostEqual(ev_spt.efficiency_pct, 93.0)
        # Shamare (+0.25) - Shamare (-0.25) - Tequila (-0.25) -> Shamare=0.90, Tequila=0.90, Proviso=1.15
        self.assertAlmostEqual(ev_spt.max_drain_per_hour, 1.15)
        # Shamare slight tailoring (3h ramp -> 15/30/55 over 24h: alpha = 1 - 1.5/24 = 0.9375)
        alpha = 1.0 - 0.5 * (3.0 / 24.0)
        p2 = (1.0 - alpha) * 0.30 + alpha * 0.15
        p3 = (1.0 - alpha) * 0.50 + alpha * 0.30
        p4 = (1.0 - alpha) * 0.20 + alpha * 0.55
        exp_lmd = p2 * 2000.0 + p3 * 2500.0 + p4 * 2500.0
        exp_hr = p2 * 2.4 + p3 * 3.5 + p4 * 4.6
        expected_lmd_hr = (1.93 / exp_hr) * exp_lmd
        self.assertAlmostEqual(ev_spt.lmd_per_hour, expected_lmd_hr, places=4)

        # At Lv2 TP (0% natural 4-bar orders), Tequila adds 0 bonus on top of Proviso
        tp2 = self.tp2
        filler = _make_op(self.db, "12F", elite=0)  # no trading skill
        ev_pt_lv2 = evaluate_trading_post(tp2, (proviso, tequila), ctx, self.config)
        ev_pf_lv2 = evaluate_trading_post(tp2, (proviso, filler), ctx, self.config)
        self.assertAlmostEqual(ev_pt_lv2.lmd_per_hour, ev_pf_lv2.lmd_per_hour, places=4)

        # SilverAsh (+20%, +4 limit) + Noir Corne (+10%, +2 limit) + Degenbrecher (+25%, +25% for >=5 limit) + 3% innate => 83%
        noir = _make_op(self.db, "Noir Corne", elite=0, level=30)
        ev_deg2 = evaluate_trading_post(self.tp3, (degen, silverash, noir), ctx, self.config)
        self.assertAlmostEqual(ev_deg2.efficiency_pct, 83.0)

    def test_two_shift_cycle_and_optimizer_end_to_end(self) -> None:
        # Build full max-elite roster of all operators with Trading/Factory skills
        all_tf_ops = []
        for cid, o in self.db.items():
            if o["has_trading_skill"] or o["has_factory_skill"]:
                all_tf_ops.append(_make_op(self.db, o["name"], elite=2, level=30))

        ev_cycle = optimize_two_shifts(all_tf_ops, self.config, mode="cycle_avg")
        ev_greedy = optimize_two_shifts(all_tf_ops, self.config, mode="greedy_shift_a")

        # Verify disjointness and full 17+17 slot occupancy for 2-5-2 Max Right default
        expected_slots = self.config["summary"]["total_active_slots"]
        ids_a = [op.char_id for r in ev_cycle.shift_a.rooms.values() for op in r.operators]
        ids_b = [op.char_id for r in ev_cycle.shift_b.rooms.values() for op in r.operators]
        self.assertEqual(len(ids_a), expected_slots)
        self.assertEqual(len(ids_b), expected_slots)
        self.assertEqual(len(set(ids_a)), expected_slots)
        self.assertEqual(len(set(ids_b)), expected_slots)
        self.assertTrue(set(ids_a).isdisjoint(set(ids_b)))
        self.assertTrue(ev_cycle.steady_state_feasible)
        self.assertGreaterEqual(ev_cycle.objective_per_hour, ev_greedy.objective_per_hour - 1e-6)

        # Verify Shift A duration and Shift B recovery duration math
        expected_t_b = 24.0 / float(self.config["morale"]["dorm_recovery_per_hour"])
        self.assertAlmostEqual(ev_cycle.shift_b_hours, expected_t_b)
        self.assertAlmostEqual(
            ev_cycle.shift_a_hours,
            24.0 / ev_cycle.shift_a.max_drain_per_hour,
        )

    def test_focus_presets_prioritize_gold_and_exp(self) -> None:
        roster_names = [
            # Universal factory & capacity/scaling operators contested between Gold and EXP
            "Vermeil", "Cuora", "Beanstalk", "Bubble", "Vulcan", "Bena",
            "Waai Fu", "Ptilopsis", "Ceobe", "Aroma", "Figurino",
            "Steward", "Vanilla", "Kroos", "Fang", "Perfumer", "Silence",
            "Dorothy", "Mayer", "Scene", "Palas",
            # Gold specialists
            "Purestream", "Gravel", "Thorns the Lodestar", "Spot", "Haze",
            # EXP specialists
            "Tragodia", "FEater", "Crownslayer", "Frostleaf", "Vigna", "Jessica", "Shirayuki",
            # Trading Post operators
            "Proviso", "Exusiai", "Shamare", "Tequila", "Lappland", "Texas",
            "Catapult", "Gummy", "Midnight", "Quartz", "Vina Victoria", "Lemuen",
        ]
        # Filter to names present in DB just in case of spelling differences (e.g. Pallas)
        roster = [_make_op(self.db, n, elite=2, level=30) for n in roster_names if any(o["name"] == n for o in self.db.values())]

        orig_weights = dict(self.config["economics"]["weights"])
        ev_parity = optimize_two_shifts(roster, self.config, mode="cycle_avg", focus="parity")
        ev_gold = optimize_two_shifts(roster, self.config, mode="cycle_avg", focus="gold")
        ev_exp = optimize_two_shifts(roster, self.config, mode="cycle_avg", focus="exp")
        self.assertEqual(self.config["economics"]["weights"], orig_weights)

        expected_slots = self.config["summary"]["total_active_slots"]
        for ev in (ev_parity, ev_gold, ev_exp):
            ids_a = [op.char_id for r in ev.shift_a.rooms.values() for op in r.operators]
            ids_b = [op.char_id for r in ev.shift_b.rooms.values() for op in r.operators]
            self.assertEqual(len(ids_a), expected_slots)
            self.assertEqual(len(ids_b), expected_slots)
            self.assertTrue(set(ids_a).isdisjoint(set(ids_b)))
            self.assertTrue(ev.steady_state_feasible)
            self.assertGreater(ev.avg_gold_produced_per_hour, 0.0)
            self.assertGreater(ev.avg_exp_per_hour, 0.0)

        def _eff_lmd(ev) -> float:
            gp = ev.avg_gold_produced_per_hour
            gc = ev.avg_gold_consumed_per_hour
            return (
                ev.avg_trading_lmd_per_hour
                if (gc <= gp + 1e-9 or gc <= 1e-9)
                else ev.avg_trading_lmd_per_hour * (gp / gc)
            )

        self.assertGreaterEqual(_eff_lmd(ev_gold), _eff_lmd(ev_parity) - 1e-6)
        self.assertGreater(_eff_lmd(ev_gold), _eff_lmd(ev_exp))
        self.assertGreater(ev_exp.avg_exp_per_hour, ev_gold.avg_exp_per_hour)
        self.assertGreaterEqual(ev_exp.avg_exp_per_hour, ev_parity.avg_exp_per_hour - 1e-6)

        with self.assertRaises(ValueError):
            optimize_two_shifts(roster, self.config, focus="invalid")

    def test_five_stop_focus_weights_and_drone_value_fallback(self) -> None:
        expected = {
            "exp": (1.0, 1.0, 4.0),
            "lean_exp": (1.0, 1.0, 2.0),
            "parity": (1.0, 1.0, 1.0),
            "lean_gold": (1.0, 2.0, 1.0),
            "gold": (1.0, 4.0, 1.0),
        }
        for key, (w_tr, w_gold, w_exp) in expected.items():
            cfg = apply_focus_weights(self.config, key)
            w = cfg["economics"]["weights"]
            self.assertEqual(
                (w["trading_lmd"], w["factory_gold_lmd_equiv"], w["factory_exp"]),
                (w_tr, w_gold, w_exp),
            )

        # Config without focus_presets falls back cleanly to DEFAULT_FOCUS_PRESETS
        cfg_no_presets = json.loads(json.dumps(self.config))
        cfg_no_presets["economics"].pop("focus_presets", None)
        dv_parity = compute_drone_value(cfg_no_presets, focus="parity")
        dv_lean_gold = compute_drone_value(cfg_no_presets, focus="lean_gold")
        dv_gold = compute_drone_value(cfg_no_presets, focus="gold")
        dv_lean_exp = compute_drone_value(cfg_no_presets, focus="lean_exp")
        dv_exp = compute_drone_value(cfg_no_presets, focus="exp")

        self.assertLess(dv_parity, dv_lean_gold)
        self.assertLess(dv_lean_gold, dv_gold)
        self.assertLess(dv_parity, dv_lean_exp)
        self.assertLess(dv_lean_exp, dv_exp)

    def test_waai_fu_hourly_integration_with_ramp(self) -> None:
        waai_fu = _make_op(self.db, "Waai Fu", elite=2)
        aroma = _make_op(self.db, "Aroma", elite=2)  # Routine Cleaning: +2%/hr up to +20%
        ctx = build_base_context({}, self.config)

        # Over 5.0 hr: Aroma gives 0,2,4,6,8% (avg 4%); Waai Fu gives 0,0,0,5,5% (avg 2%) + 2% innate => total 8%
        ev = evaluate_factory(self.fac_exp, (waai_fu, aroma), ctx, self.config, duration_hours=5.0)
        self.assertAlmostEqual(ev.efficiency_pct, 8.0, places=4)

    def test_balanced_gold_mode_no_double_counting(self) -> None:
        roster_names = [
            "Vermeil", "Cuora", "Beanstalk", "Bubble", "Vulcan", "Bena",
            "Waai Fu", "Ptilopsis", "Ceobe", "Aroma", "Figurino",
            "Steward", "Vanilla", "Kroos", "Fang", "Perfumer", "Silence",
            "Purestream", "Gravel", "Thorns the Lodestar", "Spot", "Haze",
            "Tragodia", "FEater", "Crownslayer", "Frostleaf", "Vigna", "Jessica",
            "Proviso", "Exusiai", "Shamare", "Tequila", "Lappland", "Texas",
            "Catapult", "Gummy", "Midnight", "Quartz", "Vina Victoria", "Lemuen",
        ]
        roster = [_make_op(self.db, n, elite=2, level=30) for n in roster_names if any(o["name"] == n for o in self.db.values())]
        ev_bal = optimize_two_shifts(roster, self.config, mode="cycle_avg", focus="parity")
        self.assertTrue(ev_bal.steady_state_feasible)
        w_a = ev_bal.shift_a_hours / ev_bal.cycle_hours
        w_b = ev_bal.shift_b_hours / ev_bal.cycle_hours
        tp_streams = extract_tp_streams([ev_bal.shift_a, ev_bal.shift_b], [w_a, w_b], self.config)
        gp = ev_bal.avg_gold_produced_per_hour
        gc = ev_bal.avg_gold_consumed_per_hour
        eff_lmd, raw_tp_lmd, _ = compute_balanced_gold_effective_lmd(tp_streams, gp)
        self.assertAlmostEqual(ev_bal.avg_trading_lmd_per_hour, raw_tp_lmd, places=4)
        excess_tp = max(0.0, raw_tp_lmd - eff_lmd)
        surplus_hr = max(0.0, gp - gc)
        expected_obj = eff_lmd + 0.001 * excess_tp + 0.05 * 500.0 * surplus_hr + ev_bal.avg_exp_per_hour
        self.assertAlmostEqual(ev_bal.objective_per_hour, expected_obj, places=4)

    def test_balanced_gold_priority_fulfillment_pepe_closure_tequila(self) -> None:
        from ortools.linear_solver import pywraplp

        # 1) Exact priority ordering + Pepe 0-Gold exemption + extreme deficit (>25 bars/hr, no Big-M infeasibility)
        streams = [
            (1000.0 / 4.5, 0.0),
            (605.0, 1.0),
            (600.0, 1.0),
            (15_000.0, 30.0),
        ]
        eff_lmd, tot_lmd, tot_gc = compute_balanced_gold_effective_lmd(streams, 1.5)
        expected_eff = (1000.0 / 4.5) + 605.0 + 300.0
        self.assertAlmostEqual(eff_lmd, expected_eff, places=6)
        self.assertAlmostEqual(tot_lmd, (1000.0 / 4.5) + 605.0 + 600.0 + 15_000.0, places=6)
        self.assertAlmostEqual(tot_gc, 32.0, places=6)

        # Verify BalancedGoldAccumulator LP matches score_balanced_gold_objective 1:1 across deficit, exact, and surplus
        for gp in (0.0, 1.5, 32.0, 35.0):
            solver = pywraplp.Solver.CreateSolver("SCIP")
            acc = BalancedGoldAccumulator(500.0)
            for idx, (lmd_c, gc_c) in enumerate(streams):
                v = solver.NumVar(1.0, 1.0, f"fix_{idx}")
                acc.add_stream(v, lmd_c, gc_c)
            obj_expr = acc.build_objective_expr(solver, gp, 1.0)
            solver.Maximize(obj_expr)
            status = solver.Solve()
            self.assertEqual(status, pywraplp.Solver.OPTIMAL)
            eval_obj = score_balanced_gold_objective(streams, gp, 0.0, self.config)
            self.assertAlmostEqual(solver.Objective().Value(), eval_obj, places=5)

        # 2) End-to-end 2-shift evaluation with Pepe + Closure in Gold deficit: Pepe's 0-Gold LMD is never scaled down
        cfg_def = build_layout_config(self.config, tp_levels=[3, 3], gold_levels=[1], exp_levels=[3])
        pepe = _make_op(self.db, "Pepe", elite=2, level=30)
        closure = _make_op(self.db, "Closure", elite=2, level=30)
        exusiai = _make_op(self.db, "Exusiai", elite=2, level=30)
        lemuen = _make_op(self.db, "Lemuen", elite=2, level=30)
        purestream = _make_op(self.db, "Purestream", elite=2, level=30)
        vermeil = _make_op(self.db, "Vermeil", elite=2, level=30)
        shift_a = {
            "tp_1": (pepe,),
            "tp_2": (closure, exusiai, lemuen),
            "fac_1": (purestream,),
            "fac_2": (vermeil,),
        }
        shift_b = {
            "tp_1": (pepe,),
            "tp_2": (closure,),
            "fac_1": (),
            "fac_2": (),
        }
        ev = evaluate_two_shift_schedule(shift_a, shift_b, cfg_def)
        self.assertGreater(ev.avg_gold_consumed_per_hour, ev.avg_gold_produced_per_hour)
        w_a = ev.shift_a_hours / ev.cycle_hours
        w_b = ev.shift_b_hours / ev.cycle_hours
        tp_streams = extract_tp_streams([ev.shift_a, ev.shift_b], [w_a, w_b], cfg_def)
        eff_lmd, raw_tp_lmd, _ = compute_balanced_gold_effective_lmd(tp_streams, ev.avg_gold_produced_per_hour)
        self.assertAlmostEqual(ev.avg_trading_lmd_per_hour, raw_tp_lmd, places=4)
        expected_eff_lmd = (1000.0 / 4.5) + 600.0 * ev.avg_gold_produced_per_hour
        self.assertAlmostEqual(eff_lmd, expected_eff_lmd, places=4)
        excess_tp = max(0.0, raw_tp_lmd - eff_lmd)
        expected_obj = expected_eff_lmd + 0.001 * excess_tp + ev.avg_exp_per_hour
        self.assertAlmostEqual(ev.objective_per_hour, expected_obj, places=4)

        # 3) Drone allocation under priority order fulfillment covers Closure's 600/bar deficit cleanly
        cfg_fb = build_full_base_config(
            self.config, tp_levels=[3, 3], gold_levels=[1], exp_levels=[3], power_levels=[3], dorm_levels=[1]
        )
        goldenglow = _make_op(self.db, "Goldenglow", elite=2, level=30)
        full_sh = evaluate_full_shift(
            {
                "tp_1": (pepe,),
                "tp_2": (closure, exusiai, lemuen),
                "fac_1": (purestream,),
                "fac_2": (vermeil,),
                "power_1": (goldenglow,),
            },
            cfg_fb,
            duration_hours=12.0,
            cap_window_hours=12.0,
        )
        drone_bonus, summary = evaluate_optimal_drone_allocation([full_sh], [1.0], cfg_fb)
        self.assertGreater(drone_bonus, 0.0)
        self.assertIn("Gold Factory", summary)
        # Expected: Gold drones cover Closure's 600/bar deficit at 0.999 * 600 * (0.05 * 0.8333) = ~24.975/drone
        deficit_gold = full_sh.gold_consumed_per_hour - full_sh.gold_produced_per_hour
        gold_pd = 0.05 * float(cfg_fb["economics"]["gold_factory_base_bars_per_hour"])
        d_to_gold = min(full_sh.drone_rate_per_hour, deficit_gold / gold_pd)
        d_rem = full_sh.drone_rate_per_hour - d_to_gold
        exp_pd = 0.05 * float(cfg_fb["economics"]["exp_factory_base_exp_per_hour"]["3"])
        expected_bonus = d_to_gold * gold_pd * (1.0 - 0.001) * 600.0 + d_rem * exp_pd
        self.assertAlmostEqual(drone_bonus, expected_bonus, places=3)

    def test_gold_deficit_keeps_idle_tp_ops_and_moves_dual_role_ops_for_real_gain(self) -> None:
        from src.layout import build_layout_config

        cfg_def = build_layout_config(self.config, tp_levels=[3], gold_levels=[1], exp_levels=[3])
        tp_ops = ["Exusiai", "Lemuen", "Texas", "Lappland", "Mousse", "Vina Victoria"]
        fac_ops = [
            "Purestream", "Gravel", "Vermeil", "Beanstalk", "Cuora",
            "Perfumer", "Steward", "Vanilla", "Jessica", "Vigna", "Noir Corne",
        ]
        fillers = ["12F", "Lava", "Durin", "Rangers", "Lancet-2", "Castle-3"]
        roster = [
            _make_op(self.db, n, elite=2, level=30)
            for n in tp_ops + fac_ops + fillers
            if any(o["name"] == n for o in self.db.values())
        ]
        ev = optimize_two_shifts(roster, cfg_def, mode="cycle_avg", focus="parity")
        self.assertTrue(ev.steady_state_feasible)
        self.assertGreater(ev.avg_gold_consumed_per_hour, ev.avg_gold_produced_per_hour)

        filler_set = set(fillers)
        for sh in (ev.shift_a, ev.shift_b):
            tp_room = sh.rooms["tp_1"]
            self.assertGreater(tp_room.efficiency_pct, 50.0)
            tp_names = {op.name for op in tp_room.operators}
            self.assertTrue(tp_names.isdisjoint(filler_set), f"Fillers placed in deficit TP: {tp_names}")

        all_fac_names = {
            op.name
            for sh in (ev.shift_a, ev.shift_b)
            for fid, rm in sh.rooms.items()
            if fid.startswith("fac_")
            for op in rm.operators
        }
        self.assertIn("Purestream", all_fac_names)
        self.assertIn("Perfumer", all_fac_names)
        self.assertTrue({"Vermeil", "Beanstalk"}.issubset(all_fac_names))

    def test_custom_layouts_and_presets(self) -> None:
        roster_names = [
            "Vermeil", "Cuora", "Beanstalk", "Bubble", "Vulcan", "Bena",
            "Waai Fu", "Ptilopsis", "Ceobe", "Aroma", "Figurino",
            "Steward", "Vanilla", "Kroos", "Fang", "Perfumer", "Silence",
            "Purestream", "Gravel", "Thorns the Lodestar", "Spot", "Haze",
            "Tragodia", "FEater", "Crownslayer", "Frostleaf", "Vigna", "Jessica",
            "Proviso", "Exusiai", "Shamare", "Tequila", "Lappland", "Texas",
            "Catapult", "Gummy", "Midnight", "Quartz", "Vina Victoria", "Lemuen",
        ]
        roster = [_make_op(self.db, n, elite=2, level=30) for n in roster_names if any(o["name"] == n for o in self.db.values())]

        # Default 2-5-2 Max Right preset (17 slots: TP [3, 3], Gold [2, 2, 1], EXP [3, 3])
        cfg_default = apply_layout_preset(self.config, "252_max_right")
        self.assertEqual(extract_layout_levels(cfg_default), ([3, 3], [2, 2, 1], [3, 3]))
        self.assertEqual(cfg_default["summary"]["total_active_slots"], 17)
        ev_default = optimize_two_shifts(roster, cfg_default, mode="cycle_avg")
        self.assertTrue(ev_default.steady_state_feasible)
        self.assertGreater(ev_default.avg_trading_lmd_per_hour, 0.0)
        self.assertGreater(ev_default.avg_gold_produced_per_hour, 0.0)
        self.assertGreater(ev_default.avg_exp_per_hour, 0.0)

        # Custom 2-4-3 All Lv.3 (18 slots)
        cfg_243 = build_layout_config(self.config, [3, 3], [3, 3], [3, 3])
        self.assertEqual(cfg_243["summary"]["total_active_slots"], 18)
        ev_243 = optimize_two_shifts(roster, cfg_243, mode="cycle_avg")
        self.assertTrue(ev_243.steady_state_feasible)
        self.assertGreater(ev_243.avg_trading_lmd_per_hour, 0.0)
        self.assertGreater(ev_243.avg_gold_produced_per_hour, 0.0)
        self.assertGreater(ev_243.avg_exp_per_hour, 0.0)

        # Custom 3-3-3 Gold-only (0 EXP factories)
        cfg_333_gold = build_layout_config(self.config, [3, 3, 3], [3, 3, 3], [])
        ev_333g = optimize_two_shifts(roster, cfg_333_gold, mode="cycle_avg")
        self.assertTrue(ev_333g.steady_state_feasible)
        self.assertEqual(ev_333g.avg_exp_per_hour, 0.0)
        self.assertGreater(ev_333g.avg_gold_produced_per_hour, 0.0)

        # Mixed custom Lv.1 / Lv.2 / Lv.3 layout (3+1 TP = 4, 2+1 Gold = 3, 3+1 EXP = 4 => 11 slots/shift)
        cfg_custom = build_layout_config(self.config, [3, 1], [2, 1], [3, 1])
        self.assertEqual(cfg_custom["summary"]["total_active_slots"], 11)
        ev_custom = optimize_two_shifts(roster, cfg_custom, mode="cycle_avg")
        ids_a = [op.char_id for r in ev_custom.shift_a.rooms.values() for op in r.operators]
        ids_b = [op.char_id for r in ev_custom.shift_b.rooms.values() for op in r.operators]
        self.assertEqual(len(ids_a), 11)
        self.assertEqual(len(ids_b), 11)
        self.assertTrue(set(ids_a).isdisjoint(set(ids_b)))
        self.assertTrue(ev_custom.steady_state_feasible)

    def test_full_roster_tp_candidate_ranking_quotas_and_solo_pepe(self) -> None:
        from src.full_base_optimizer import generate_room_teams_full, select_candidates_for_facility_full
        from src.optimizer import _fill_partial_rooms
        from src.skills import BaseTokens, collect_roster_partner_requirements

        all_ops: list[OwnedOperator] = []
        for cid, o in self.db.items():
            r = int(o["rarity"])
            me = 0 if r <= 2 else (1 if r == 3 else 2)
            all_ops.append(
                OwnedOperator(
                    char_id=cid,
                    name=o["name"],
                    rarity=r,
                    profession=o["profession"],
                    nation_id=o.get("nation_id", ""),
                    group_id=o.get("group_id", ""),
                    team_id=o.get("team_id", ""),
                    elite=me,
                    level=30,
                    max_morale=float(o.get("max_morale", 24.0)),
                    active_skills=resolve_active_skills(o["base_skills"], elite=me, level=30),
                    sub_profession=o.get("sub_profession", ""),
                )
            )
        cfg_fb = build_full_base_config(
            self.config, [3, 3], [2, 2, 1], [3, 3], power_levels=[3, 3], dorm_levels=[1, 1, 1, 1]
        )
        reqs = collect_roster_partner_requirements(all_ops)
        tok = BaseTokens(full_base_active=True, dorm_operators_count=20)
        tp = cfg_fb["facilities"]["trading_posts"][0]

        cands = select_candidates_for_facility_full(
            all_ops, tp, tok, reqs, max_candidates=40, config=cfg_fb, duration_hours=12.0
        )
        cand_names = {op.name for op in cands}
        for must_have in (
            "Closure",
            "Pepe",
            "Bibeak",
            "Kafka",
            "Lappland",
            "Kichisei",
            "Siege",
            "Mantra",
            "Taraxacum",
            "Violet Mizutsune Orchid",
        ):
            self.assertIn(must_have, cand_names, f"Missing {must_have} from top-40 TP candidates")
        for no_tp_skill in ("Ines", "W", "Ulpianus"):
            self.assertNotIn(no_tp_skill, cand_names, f"Zero-skill trigger {no_tp_skill} crowded TP pool")

        teams = generate_room_teams_full(all_ops, tp, tok, cfg_fb, reqs, duration_hours=12.0, max_teams=140)
        team_name_sets = [frozenset(op.name for op in t.operators) for t in teams]
        self.assertIn(frozenset({"Pepe"}), team_name_sets)
        closure_teams = [t for t in teams if any(op.name == "Closure" for op in t.operators)]
        self.assertGreaterEqual(len(closure_teams), 4, f"Too few Closure teams retained: {len(closure_teams)}")
        self.assertTrue(
            frozenset({"Shamare", "Bibeak", "Tequila"}) in team_name_sets
            or frozenset({"Shamare", "Kafka", "Tequila"}) in team_name_sets,
            "Missing high-premium Shamare+Tailoring+Tequila combo",
        )

        pepe = _make_op(self.db, "Pepe", elite=2, level=30)
        fillers = [_make_op(self.db, "12F", elite=0, level=30), _make_op(self.db, "Yato", elite=0, level=30)]
        filled = _fill_partial_rooms({"tp_1": (pepe,)}, [tp], fillers, {pepe.char_id})
        self.assertEqual(filled["tp_1"], (pepe,))

    def test_math_opt_solver_highs_threading_bool_and_gscip_fallback(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        from ortools.linear_solver import pywraplp
        from ortools.math_opt.python import mathopt

        from src.optimizer import _create_milp_solver

        # 1) Primary HiGHS backend + constant True/False constraint guards
        s = _create_milp_solver()
        x = s.BoolVar("x")
        y = s.NumVar(0.0, 5.0, "y")
        s.Add(True)
        s.Add(s.Sum([x, y]) <= 3.5)
        s.Maximize(2.0 * x + y)
        self.assertEqual(s.Solve(), pywraplp.Solver.OPTIMAL)
        self.assertEqual(s.last_backend, "HIGHS")
        self.assertAlmostEqual(s.Objective().Value(), 4.5, places=5)
        self.assertAlmostEqual(s.value(x), 1.0, places=5)
        self.assertAlmostEqual(s.value(y), 2.5, places=5)

        s_inf = _create_milp_solver()
        s_inf.BoolVar("z")
        s_inf.Add(False)
        self.assertEqual(s_inf.Solve(), pywraplp.Solver.INFEASIBLE)

        # 2) Thread safety across parallel workers (parallel='off' on HiGHS)
        def _worker(cap: int) -> float:
            sw = _create_milp_solver()
            vs = [sw.BoolVar(f"v{i}") for i in range(25)]
            sw.Add(sw.Sum(vs) <= cap)
            sw.Maximize(sw.Sum([(i + 1.0) * v for i, v in enumerate(vs)]))
            self.assertEqual(sw.Solve(), pywraplp.Solver.OPTIMAL)
            self.assertEqual(sw.last_backend, "HIGHS")
            return sw.Objective().Value()

        with ThreadPoolExecutor(max_workers=4) as ex:
            vals = list(ex.map(_worker, [3, 5, 7, 9]))
        self.assertEqual(vals, [25 + 24 + 23, sum(range(21, 26)), sum(range(19, 26)), sum(range(17, 26))])

        # 3) Automatic fallback to GSCIP when HiGHS raises
        real_solve = mathopt.solve

        def _fail_highs(model, solver_type, params=None):
            if solver_type == mathopt.SolverType.HIGHS:
                raise RuntimeError("Simulated HiGHS kError")
            return real_solve(model, solver_type, params=params)

        with mock.patch("src.optimizer.mathopt.solve", side_effect=_fail_highs):
            sf = _create_milp_solver()
            xv = sf.BoolVar("x")
            yv = sf.NumVar(0.0, 5.0, "y")
            sf.Add(xv + yv <= 3.5)
            sf.Maximize(2.0 * xv + yv)
            self.assertEqual(sf.Solve(), pywraplp.Solver.OPTIMAL)
            self.assertEqual(sf.last_backend, "GSCIP")
            self.assertAlmostEqual(sf.Objective().Value(), 4.5, places=5)


if __name__ == "__main__":
    unittest.main()
