"""Base layout presets and dynamic facility configuration builder."""

from __future__ import annotations

from typing import Any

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
