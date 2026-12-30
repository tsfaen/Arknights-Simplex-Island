"""Roster loading, skill unlocking by elite/level, and template generation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PHASE_ORDER = {"E0": 0, "E1": 1, "E2": 2}


@dataclass(frozen=True)
class ActiveSkill:
    """Represents the active highest-unlocked tier of a base skill slot."""

    slot_index: int
    buff_id: str
    buff_name: str
    room_type: str
    buff_category: str
    unlock_phase: str
    unlock_level: int
    base_efficiency: float
    targets: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class OwnedOperator:
    """An owned operator with their elite/level and resolved active base skills."""

    char_id: str
    name: str
    rarity: int
    profession: str
    nation_id: str
    group_id: str
    team_id: str
    elite: int
    level: int
    max_morale: float
    active_skills: tuple[ActiveSkill, ...]
    sub_profession: str = ""
    trading_skills: tuple[ActiveSkill, ...] = field(init=False, repr=False, compare=False)
    factory_skills: tuple[ActiveSkill, ...] = field(init=False, repr=False, compare=False)
    _skills_by_room: dict[str, tuple[ActiveSkill, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_room: dict[str, list[ActiveSkill]] = {}
        for sk in self.active_skills:
            by_room.setdefault(sk.room_type, []).append(sk)
        frozen_by_room = {rt: tuple(sks) for rt, sks in by_room.items()}
        object.__setattr__(self, "_skills_by_room", frozen_by_room)
        object.__setattr__(self, "trading_skills", frozen_by_room.get("TRADING", ()))
        object.__setattr__(self, "factory_skills", frozen_by_room.get("MANUFACTURE", ()))

    def skills_for_room(self, room_type: str) -> tuple[ActiveSkill, ...]:
        return self._skills_by_room.get(room_type, ())


def parse_elite(value: Any) -> int:
    """Parse elite level from int or string ('E0', 'E1', 'E2', '0', '1', '2')."""
    if isinstance(value, int):
        if value in (0, 1, 2):
            return value
        raise ValueError(f"Invalid elite level: {value}")
    text = str(value).strip().upper()
    if text.startswith("E"):
        text = text[1:]
    elite = int(text)
    if elite not in (0, 1, 2):
        raise ValueError(f"Invalid elite level: {value!r} (must be 0, 1, or 2)")
    return elite


def parse_bool(value: Any, default: bool = True) -> bool:
    """Parse boolean values from CSV/JSON cleanly."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y"):
        return True
    if text in ("0", "false", "no", "n"):
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def resolve_active_skills(
    raw_skills: list[dict[str, Any]], elite: int, level: int
) -> tuple[ActiveSkill, ...]:
    """Return the highest unlocked skill tier per slot for a given (elite, level)."""
    best_by_slot: dict[int, tuple[int, ActiveSkill]] = {}
    for sk in raw_skills:
        req_elite = PHASE_ORDER.get(sk["unlock_phase"], 99)
        req_level = int(sk["unlock_level"])
        # In Arknights, reaching E1/E2 unlocks all E0/E1 level-gated skills automatically.
        unlocked = (elite > req_elite) or (elite == req_elite and level >= req_level)
        if not unlocked:
            continue

        slot = int(sk["slot_index"])
        tier = int(sk["tier_index"])
        active = ActiveSkill(
            slot_index=slot,
            buff_id=sk["buff_id"],
            buff_name=sk["buff_name"],
            room_type=sk["room_type"],
            buff_category=sk["buff_category"],
            unlock_phase=sk["unlock_phase"],
            unlock_level=req_level,
            base_efficiency=float(sk["base_efficiency"]),
            targets=tuple(sk.get("targets", ())),
            description=sk["description"],
        )
        if slot not in best_by_slot or tier > best_by_slot[slot][0]:
            best_by_slot[slot] = (tier, active)

    return tuple(best_by_slot[s][1] for s in sorted(best_by_slot))


def load_operator_db(db_path: Path) -> dict[str, dict[str, Any]]:
    """Load operators_base_skills.json and return dict indexed by char_id."""
    with db_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    return {op["char_id"]: op for op in records}


def _build_name_index(db_by_id: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Build case-insensitive lookup from operator name or char_id to char_id."""
    index: dict[str, str] = {}
    for cid, op in db_by_id.items():
        index[cid.lower()] = cid
        index[op["name"].strip().lower()] = cid
    return index


def load_roster(
    roster_path: Path, db_path: Path
) -> list[OwnedOperator]:
    """Load an owned-operator roster from .csv or .json and resolve active skills."""
    db_by_id = load_operator_db(db_path)
    name_index = _build_name_index(db_by_id)

    suffix = roster_path.suffix.lower()
    if suffix == ".json":
        with roster_path.open("r", encoding="utf-8") as f:
            raw_entries = json.load(f)
        if isinstance(raw_entries, dict) and "operators" in raw_entries:
            raw_entries = raw_entries["operators"]
    elif suffix == ".csv":
        with roster_path.open("r", encoding="utf-8-sig", newline="") as f:
            raw_entries = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported roster format '{suffix}'. Use .csv or .json.")

    owned_ops: list[OwnedOperator] = []
    seen_ids: set[str] = set()

    for row in raw_entries:
        if not parse_bool(row.get("owned"), default=True):
            continue

        key = (row.get("char_id") or row.get("name") or "").strip().lower()
        if not key:
            continue
        if key not in name_index:
            raise KeyError(f"Operator '{row.get('name') or row.get('char_id')}' not found in database.")
        cid = name_index[key]
        if cid in seen_ids:
            raise ValueError(f"Duplicate operator in roster: {db_by_id[cid]['name']} ({cid})")
        seen_ids.add(cid)

        elite = parse_elite(row.get("elite", 2))
        raw_level = row.get("level")
        level = int(raw_level) if raw_level not in (None, "") else 30

        # Clamp elite level to rarity cap (1-2★ cap at E0, 3★ cap at E1, 4-6★ cap at E2)
        op_data = db_by_id[cid]
        rarity = int(op_data["rarity"])
        max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
        if elite > max_elite:
            elite = max_elite

        active_skills = resolve_active_skills(op_data["base_skills"], elite=elite, level=level)
        owned_ops.append(
            OwnedOperator(
                char_id=cid,
                name=op_data["name"],
                rarity=rarity,
                profession=op_data["profession"],
                nation_id=op_data.get("nation_id", ""),
                group_id=op_data.get("group_id", ""),
                team_id=op_data.get("team_id", ""),
                elite=elite,
                level=level,
                max_morale=float(op_data.get("max_morale", 24.0)),
                active_skills=active_skills,
                sub_profession=op_data.get("sub_profession", ""),
            )
        )

    return owned_ops


def generate_roster_template(
    db_path: Path,
    output_csv: Path,
    default_owned: bool = False,
    only_trading_factory: bool = False,
) -> int:
    """Write a CSV template listing operators with their max elite and relevant rooms."""
    db_by_id = load_operator_db(db_path)
    ops = sorted(db_by_id.values(), key=lambda o: (-int(o["rarity"]), o["name"]))
    if only_trading_factory:
        ops = [o for o in ops if o["has_trading_skill"] or o["has_factory_skill"]]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "char_id",
                "rarity",
                "owned",
                "elite",
                "level",
                "max_elite",
                "trading_factory_rooms",
                "skills_preview",
            ],
        )
        writer.writeheader()
        for o in ops:
            rarity = int(o["rarity"])
            max_elite = 0 if rarity <= 2 else (1 if rarity == 3 else 2)
            tf_skills = [
                s
                for s in o["base_skills"]
                if s["room_type"] in ("TRADING", "MANUFACTURE") and s["is_final_tier_in_slot"]
            ]
            preview = " | ".join(
                f"[{s['unlock_phase']}] {s['room_type']}: {s['buff_name']}"
                for s in tf_skills
            )
            rooms = sorted({s["room_type"] for s in tf_skills})
            writer.writerow(
                {
                    "name": o["name"],
                    "char_id": o["char_id"],
                    "rarity": rarity,
                    "owned": "true" if default_owned else "false",
                    "elite": max_elite,
                    "level": 30 if max_elite == 0 else 1,
                    "max_elite": max_elite,
                    "trading_factory_rooms": "|".join(rooms),
                    "skills_preview": preview,
                }
            )
    return len(ops)
