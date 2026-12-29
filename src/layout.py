"""Base layout presets and dynamic facility configuration builder."""

from __future__ import annotations

from collections import Counter
from itertools import product
from typing import Any

from src.skills import (
    DORM_ELECTRICITY,
    DORM_RECOVERY_BY_LEVEL,
    HIRE_EXTRA_SLOTS_BY_LEVEL,
    POWER_PLANT_ELECTRICITY,
    STANDARD_ROOM_ELECTRICITY,
    WORKSHOP_ELECTRICITY,
)

DEFAULT_LAYOUT_KEY = "252_max_right"

# Preset key -> (display_label, tp_levels, gold_levels, exp_levels)
LAYOUT_PRESETS: dict[str, tuple[str, list[int], list[int], list[int]]] = {
    "252_max_right": ("2-5-2 Max Right (Default)", [3, 3], [2, 2, 1], [3, 3]),
}

TP_ORDER_LIMIT = {1: 6, 2: 8, 3: 10}
FAC_CAPACITY = {1: 24, 2: 36, 3: 54}


def parse_level_list(spec: str) -> list[int]:
    """Parse a comma-separated list of facility levels ('3,2,2' or 'none' -> [])."""
    text = spec.strip().lower()
    if text in ("", "none", "0"):
        return []
    levels: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        lv = int(token)
        if lv not in (1, 2, 3):
            raise ValueError(f"Invalid facility level '{token}'. Each level must be 1, 2, or 3.")
        levels.append(lv)
    return levels


def build_layout_config(
    base_config: dict[str, Any],
    tp_levels: list[int],
    gold_levels: list[int],
    exp_levels: list[int],
    layout_name: str | None = None,
) -> dict[str, Any]:
    """Build a complete config dict for arbitrary Trading Post and Factory counts/levels."""
    if not (tp_levels or gold_levels or exp_levels):
        raise ValueError("At least one Trading Post or Factory must be configured.")
    for lv in (*tp_levels, *gold_levels, *exp_levels):
        if lv not in (1, 2, 3):
            raise ValueError(f"Invalid facility level {lv}. Levels must be 1, 2, or 3.")

    num_tp = len(tp_levels)
    num_fac = len(gold_levels) + len(exp_levels)
    if layout_name is None:
        num_power = max(0, 9 - num_tp - num_fac)
        layout_name = f"{num_tp}-{num_fac}-{num_power}"

    trading_posts = [
        {
            "id": f"tp_{idx}",
            "name": f"Trading Post {idx}",
            "room_type": "TRADING",
            "level": lv,
            "max_operators": lv,
            "order_limit": TP_ORDER_LIMIT[lv],
            "max_order_rarity": lv,
            "order_type": "LMD",
        }
        for idx, lv in enumerate(tp_levels, start=1)
    ]

    factories: list[dict[str, Any]] = []
    fac_idx = 1
    for lv in gold_levels:
        factories.append(
            {
                "id": f"fac_{fac_idx}",
                "name": f"Factory {fac_idx} (LMD / Pure Gold)",
                "room_type": "MANUFACTURE",
                "level": lv,
                "max_operators": lv,
                "output_capacity": FAC_CAPACITY[lv],
                "product": "F_GOLD",
                "product_label": "Pure Gold",
            }
        )
        fac_idx += 1
    for lv in exp_levels:
        factories.append(
            {
                "id": f"fac_{fac_idx}",
                "name": f"Factory {fac_idx} (EXP)",
                "room_type": "MANUFACTURE",
                "level": lv,
                "max_operators": lv,
                "output_capacity": FAC_CAPACITY[lv],
                "product": "F_EXP",
                "product_label": "Battle Records (EXP)",
            }
        )
        fac_idx += 1

    new_cfg = dict(base_config)
    new_cfg["layout_name"] = layout_name
    new_cfg["facilities"] = {
        "trading_posts": trading_posts,
        "factories": factories,
    }
    tp_slots = sum(tp_levels)
    fac_slots = sum(gold_levels) + sum(exp_levels)
    new_cfg["summary"] = {
        "total_trading_posts": num_tp,
        "total_trading_slots": tp_slots,
        "total_factories": num_fac,
        "total_factory_slots": fac_slots,
        "total_active_slots": tp_slots + fac_slots,
    }
    return new_cfg


def apply_layout_preset(base_config: dict[str, Any], preset_key: str) -> dict[str, Any]:
    """Return a config dict configured for one of the standard LAYOUT_PRESETS."""
    if preset_key not in LAYOUT_PRESETS:
        raise ValueError(
            f"Unknown layout preset '{preset_key}'. Choices: {', '.join(LAYOUT_PRESETS)}."
        )
    _label, tp_levels, gold_levels, exp_levels = LAYOUT_PRESETS[preset_key]
    num_tp = len(tp_levels)
    num_fac = len(gold_levels) + len(exp_levels)
    num_power = max(0, 9 - num_tp - num_fac)
    layout_name = "2-5-2 Max Right" if preset_key == "252_max_right" else f"{num_tp}-{num_fac}-{num_power}"
    return build_layout_config(
        base_config,
        tp_levels,
        gold_levels,
        exp_levels,
        layout_name=layout_name,
    )


def extract_layout_levels(config: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    """Extract (tp_levels, gold_levels, exp_levels) from a config dict."""
    tp_levels = [int(tp["level"]) for tp in config["facilities"]["trading_posts"]]
    gold_levels = [
        int(f["level"]) for f in config["facilities"]["factories"] if f["product"] == "F_GOLD"
    ]
    exp_levels = [
        int(f["level"]) for f in config["facilities"]["factories"] if f["product"] == "F_EXP"
    ]
    return tp_levels, gold_levels, exp_levels


def format_layout_summary(config: dict[str, Any]) -> str:
    """Return a compact human-readable summary of the active base layout and facility levels."""
    tp_lvs, gold_lvs, exp_lvs = extract_layout_levels(config)
    name = config.get("layout_name", "custom")
    tp_s = ",".join(str(x) for x in tp_lvs) if tp_lvs else "none"
    g_s = ",".join(str(x) for x in gold_lvs) if gold_lvs else "none"
    e_s = ",".join(str(x) for x in exp_lvs) if exp_lvs else "none"
    return f"{name} | TP: [{tp_s}] | Gold: [{g_s}] | EXP: [{e_s}]"


def validate_base_power(config: dict[str, Any]) -> dict[str, Any]:
    """Compute exact in-game Power supply, usage, surplus, and validity from building_data_en.json."""
    facs = config["facilities"]
    power_supply = sum(
        POWER_PLANT_ELECTRICITY[int(p["level"])]
        for p in facs.get("power_plants", [])
    )
    power_used = 0
    for tp in facs.get("trading_posts", []):
        power_used += STANDARD_ROOM_ELECTRICITY[int(tp["level"])]
    for fac in facs.get("factories", []):
        power_used += STANDARD_ROOM_ELECTRICITY[int(fac["level"])]
    for key in ("office", "reception", "training"):
        if key in facs and facs[key]:
            power_used += STANDARD_ROOM_ELECTRICITY[int(facs[key]["level"])]
    if "workshop" in facs and facs["workshop"]:
        power_used += WORKSHOP_ELECTRICITY[int(facs["workshop"]["level"])]
    for dorm in facs.get("dormitories", []):
        power_used += DORM_ELECTRICITY[int(dorm["level"])]

    surplus = power_supply - power_used
    return {
        "power_used": power_used,
        "power_supply": power_supply,
        "power_surplus": surplus,
        "is_valid": surplus >= 0,
    }


def build_full_base_config(
    base_config: dict[str, Any],
    tp_levels: list[int],
    gold_levels: list[int],
    exp_levels: list[int],
    power_levels: list[int] | None = None,
    dorm_levels: tuple[int, ...] | list[int] = (1, 1, 1, 1),
    office_level: int = 3,
    reception_level: int = 3,
    workshop_level: int = 3,
    training_level: int = 3,
    control_level: int = 5,
    layout_name: str | None = None,
) -> dict[str, Any]:
    """Build a complete full-base config including CC, Power, Office, Reception, Workshop, Training, and Dorms."""
    cfg = build_layout_config(base_config, tp_levels, gold_levels, exp_levels, layout_name=layout_name)
    cfg["ignore_external_facility_buffs"] = False

    if power_levels is None:
        num_power = max(0, 9 - len(tp_levels) - len(gold_levels) - len(exp_levels))
        power_levels = [3] * num_power
    for lv in power_levels:
        if lv not in (1, 2, 3):
            raise ValueError(f"Invalid Power Plant level {lv}. Must be 1, 2, or 3.")
    for lv in dorm_levels:
        if lv not in (1, 2, 3, 4, 5):
            raise ValueError(f"Invalid Dormitory level {lv}. Must be 1..5.")
    for lv, label in (
        (office_level, "Office"),
        (reception_level, "Reception Room"),
        (workshop_level, "Workshop"),
        (training_level, "Training Room"),
    ):
        if lv not in (1, 2, 3):
            raise ValueError(f"Invalid {label} level {lv}. Must be 1, 2, or 3.")
    if control_level not in (1, 2, 3, 4, 5):
        raise ValueError(f"Invalid Control Center level {control_level}. Must be 1..5.")

    facs = dict(cfg["facilities"])
    facs["control_center"] = {
        "id": "control",
        "name": "Control Center",
        "room_type": "CONTROL",
        "level": control_level,
        "max_operators": control_level,
    }
    facs["power_plants"] = [
        {
            "id": f"power_{idx}",
            "name": f"Power Plant {idx}",
            "room_type": "POWER",
            "level": int(lv),
            "max_operators": 1,
        }
        for idx, lv in enumerate(power_levels, start=1)
    ]
    facs["office"] = {
        "id": "office",
        "name": "HR Office",
        "room_type": "HIRE",
        "level": office_level,
        "max_operators": 1,
        "extra_recruit_slots": HIRE_EXTRA_SLOTS_BY_LEVEL[office_level],
    }
    facs["reception"] = {
        "id": "reception",
        "name": "Reception Room",
        "room_type": "MEETING",
        "level": reception_level,
        "max_operators": 2,
    }
    facs["workshop"] = {
        "id": "workshop",
        "name": "Workshop",
        "room_type": "WORKSHOP",
        "level": workshop_level,
        "max_operators": 1,
    }
    facs["training"] = {
        "id": "training",
        "name": "Training Room",
        "room_type": "TRAINING",
        "level": training_level,
        "max_operators": 2,
    }
    facs["dormitories"] = [
        {
            "id": f"dorm_{idx}",
            "name": f"Dormitory {idx}",
            "room_type": "DORMITORY",
            "level": int(lv),
            "max_operators": 5,
            "recovery_per_hour": DORM_RECOVERY_BY_LEVEL[int(lv)],
        }
        for idx, lv in enumerate(dorm_levels, start=1)
    ]
    cfg["facilities"] = facs
    cfg["power"] = validate_base_power(cfg)
    return cfg


def enumerate_factory_splits(factory_levels: list[int]) -> list[tuple[list[int], list[int]]]:
    """Return every unique sorted (gold_levels, exp_levels) partition of factory_levels."""
    if not factory_levels:
        return [([], [])]
    counts_map = Counter(int(lv) for lv in factory_levels)
    for lv in counts_map:
        if lv not in (1, 2, 3):
            raise ValueError(f"Invalid facility level {lv}. Levels must be 1, 2, or 3.")
    distinct_levels = sorted(counts_map.keys(), reverse=True)
    ranges = [range(counts_map[lv] + 1) for lv in distinct_levels]
    splits: list[tuple[list[int], list[int]]] = []
    for g_counts in product(*ranges):
        gold_lvs: list[int] = []
        exp_lvs: list[int] = []
        for lv, g_cnt in zip(distinct_levels, g_counts):
            e_cnt = counts_map[lv] - g_cnt
            gold_lvs.extend([lv] * g_cnt)
            exp_lvs.extend([lv] * e_cnt)
        splits.append((gold_lvs, exp_lvs))
    splits.sort(key=lambda pair: (-len(pair[0]), tuple(pair[0]), tuple(pair[1])))
    return splits


def rebuild_config_with_factory_split(
    config: dict[str, Any],
    gold_levels: list[int],
    exp_levels: list[int],
) -> dict[str, Any]:
    """Rebuild config with a new (gold_levels, exp_levels) partition, preserving all other rooms and settings."""
    facs = config["facilities"]
    tp_levels = [int(tp["level"]) for tp in facs.get("trading_posts", [])]
    layout_name = config.get("layout_name")
    morale = dict(config.get("morale", {}))
    ignore_ext = config.get("ignore_external_facility_buffs", False)

    if facs.get("control_center"):
        power_levels = [int(p["level"]) for p in facs.get("power_plants", [])]
        dorm_levels = [int(d["level"]) for d in facs.get("dormitories", [])]
        office_level = int(facs["office"]["level"]) if facs.get("office") else 3
        reception_level = int(facs["reception"]["level"]) if facs.get("reception") else 3
        workshop_level = int(facs["workshop"]["level"]) if facs.get("workshop") else 3
        training_level = int(facs["training"]["level"]) if facs.get("training") else 3
        control_level = int(facs["control_center"]["level"])
        new_cfg = build_full_base_config(
            config,
            tp_levels,
            list(gold_levels),
            list(exp_levels),
            power_levels=power_levels,
            dorm_levels=dorm_levels,
            office_level=office_level,
            reception_level=reception_level,
            workshop_level=workshop_level,
            training_level=training_level,
            control_level=control_level,
            layout_name=layout_name,
        )
    else:
        new_cfg = build_layout_config(
            config,
            tp_levels,
            list(gold_levels),
            list(exp_levels),
            layout_name=layout_name,
        )

    new_cfg["morale"] = morale
    new_cfg["ignore_external_facility_buffs"] = ignore_ext
    return new_cfg
