"""Unit and integration tests for Office, Reception, and Dormitory cross-room token chains."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.full_base_optimizer import optimize_full_shift_stage2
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
        ev = optimize_full_shift_stage2(roster, cfg)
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
        ev = optimize_full_shift_stage2(roster, cfg)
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
        ev = optimize_full_shift_stage2(roster, cfg)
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
        ev = optimize_full_shift_stage2(roster, cfg)
        dorm_ids = [op.char_id for d in cfg["facilities"]["dormitories"] for op in ev.rooms[d["id"]].operators]
        work_ids = [
            op.char_id
            for fid in ("control", "power_1", "office", "tp_1", "fac_1")
            for op in ev.rooms[fid].operators
        ]
        self.assertEqual(len(dorm_ids), ev.tokens.dorm_operators_count)
        self.assertLessEqual(ev.tokens.dorm_operators_count, len(roster) - len(work_ids))
        self.assertTrue(set(dorm_ids).isdisjoint(set(work_ids)))


if __name__ == "__main__":
    unittest.main()
