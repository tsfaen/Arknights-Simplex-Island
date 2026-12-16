"""Structured metadata and parsing helpers for Arknights Trading Post and Factory skills."""

from __future__ import annotations

from dataclasses import dataclass

# Self morale drain modifiers (applied only to the operator owning the skill)
SELF_DRAIN_MODS: dict[str, float] = {
    # Trading
    "trade_ord_limit&cost[000]": -0.25,
    "trade_ord_long[000]": -0.25,
    "trade_ord_long[010]": -0.25,
    "trade_ord_spd&cost[000]": -0.25,
    "trade_ord_wt&cost[000]": -0.25,
    "trade_ord_wt&cost[001]": -0.25,
    "trade_ord_wt&cost[002]": -0.25,
    "trade_ord_wt&cost[003]": -0.25,
    "trade_ord_wt&cost[010]": -0.25,
    "trade_ord_wt&cost[011]": -0.25,
    "trade_ord_wt&cost[012]": -0.25,
    # Factory (generic or product-gated via targets)
    "manu_prod_limit&cost[000]": -0.25,
    "manu_prod_limit&cost[0000]": -0.25,
    "manu_prod_limit&cost[001]": -0.25,
    "manu_prod_limit&cost[002]": -0.25,
    "manu_prod_limit&cost[003]": -0.25,
    "manu_prod_limit&cost[010]": -0.25,
    "manu_prod_limit&cost[011]": -0.25,
    "manu_prod_limit&cost[012]": -0.25,
    "manu_prod_limit&cost[020]": -0.25,
    "manu_prod_limit&cost[021]": -0.25,
    "manu_prod_limit&cost[1020]": -0.25,
    "manu_formula_cost[000]": -0.25,
    "manu_formula_spd&cost[000]": 0.25,
    "manu_formula_spd&cost[001]": 0.25,
    "manu_formula_spd&limit&cost[000]": -0.25,
    "manu_formula_spd&limit&cost[010]": -0.25,
    "manu_formula_spd&limit&cost[100]": 0.25,
    "manu_prod_spd&limit&cost[000]": -0.15,
    "manu_prod_spd&limit&cost[001]": -0.25,
    "manu_prod_spd&limit&cost[010]": 0.25,
    "manu_prod_spd&limit&cost[011]": 0.25,
    "manu_prod_spd&limit&cost[020]": -0.25,
    "manu_prod_spd&limit&cost[100]": 0.25,
    "manu_prod_spd&limit&cost[101]": 0.25,
    "manu_prod_spd&limit&cost[110]": 0.25,
}

# Room-wide morale drain modifiers (applied to every operator in that room)
ROOM_DRAIN_MODS: dict[str, float] = {
    "trade_cost[000]": -0.10,
    "trade_cost&bd2[000]": -0.10,
    "trade_cost&bd2[001]": -0.10,
    "trade_ord_vodfox[000]": 0.25,
    "manu_cost[000]": -0.10,
}

# Trading Post order limit bonuses
TRADING_ORDER_LIMIT_MODS: dict[str, int] = {
    "trade_ord_limit&cost[000]": 5,
    "trade_ord_spd&limit&bd[000]": 2,
    "trade_ord_spd&limit[000]": 2,
    "trade_ord_spd&limit[001]": 4,
    "trade_ord_spd&limit[010]": 1,
    "trade_ord_spd&limit[020]": 2,
    "trade_ord_spd&limit[021]": 4,
    "trade_ord_spd&limit[022]": 4,
    "trade_ord_spd&limit[031]": 1,
    "trade_ord_spd&limit[033]": 1,
    "trade_ord_spd&limit[035]": 1,
    "trade_ord_spd&limit[036]": 1,
    "trade_ord_spd&limit[100]": -2,
    "trade_ord_spd&limit[101]": -6,
    "trade_ord_spd&limit_tag[000]": 3,
}

# Factory capacity bonuses (needed for Vermeil / Bubble)
FACTORY_CAPACITY_MODS: dict[str, int] = {
    "manu_formula_limit[0000]": 12,  # F_EXP only
    "manu_formula_limit[010]": 15,   # F_EXP only
    "manu_formula_limit[020]": 4,    # F_EXP only
    "manu_prod_limit&cost[000]": 8,
    "manu_prod_limit&cost[0000]": 8,
    "manu_prod_limit&cost[001]": 8,
    "manu_prod_limit&cost[002]": 8,
    "manu_prod_limit&cost[003]": 8,
    "manu_prod_limit&cost[010]": 10,
    "manu_prod_limit&cost[011]": 10,
    "manu_prod_limit&cost[012]": 10,
    "manu_prod_limit&cost[020]": 16,
    "manu_prod_limit&cost[021]": 10,
    "manu_prod_limit&cost[1020]": 16,
    "manu_prod_spd&limit&bd[000]": 8,
    "manu_prod_spd&limit&cost[000]": 16,
    "manu_prod_spd&limit&cost[001]": 19,
    "manu_prod_spd&limit&cost[010]": -12,
    "manu_prod_spd&limit&cost[011]": -12,
    "manu_prod_spd&limit&cost[020]": 17,
    "manu_prod_spd&limit&cost[200]": 6,
    "manu_prod_spd&limit&cost[300]": -8,
    "manu_prod_spd&limit[000]": 6,
    "manu_prod_spd&limit[001]": 10,
}

STANDARDIZATION_BUFF_IDS: frozenset[str] = frozenset({
    "manu_prod_spd[000]",
    "manu_prod_spd[010]",
    "manu_prod_spd[1000]",
})

RHINE_TECH_BUFF_IDS: frozenset[str] = frozenset({
    "manu_prod_spd[001]",
    "manu_prod_spd[011]",
    "manu_prod_spd[021]",
})

PINUS_SYLVESTRIS_BUFF_IDS: frozenset[str] = frozenset({
    "manu_prod_spd[002]",
    "manu_prod_spd[012]",
})

METALWORK_BUFF_IDS: frozenset[str] = frozenset({
    "manu_formula_spd[100]",
    "manu_formula_spd[101]",
    "manu_formula_spd[102]",
    "manu_formula_spd[110]",
})

TRADING_TAILORING_SLIGHT: frozenset[str] = frozenset({
    "trade_ord_wt&cost[000]",
    "trade_ord_wt&cost[001]",
    "trade_ord_wt&cost[002]",
    "trade_ord_wt&cost[003]",
})

TRADING_TAILORING_HIGH: frozenset[str] = frozenset({
    "trade_ord_wt&cost[010]",
    "trade_ord_wt&cost[011]",
    "trade_ord_wt&cost[012]",
})


@dataclass(frozen=True)
class BaseContext:
    """Global context across the modeled facilities (Trading Posts + Factories)."""

    num_trading_posts: int
    num_gold_factories: int
    num_recipe_types: int
    stationed_names: frozenset[str]
    trading_post_names: frozenset[str]
    num_elite_facilities: int
    num_sui_facilities: int
    num_houei_in_trading: int
    total_gold_production_lines: int
    avg_orders_queued: float = 1.0


def skill_applies_to_product(targets: tuple[str, ...], product: str) -> bool:
    """Return True if a factory skill applies to the given product ('F_GOLD' or 'F_EXP')."""
    if not targets:
        return True
    return product in targets


def time_avg_linear_ramp(
    start_eff: float,
    step_eff: float,
    max_eff: float,
    duration_hours: float,
) -> float:
    """Compute time-averaged efficiency over [0, duration_hours] for hourly step skills.

    During hour k (1-indexed, t in [k-1, k)), efficiency is min(max_eff, start_eff + (k-1)*step_eff).
    """
    if duration_hours <= 0:
        return start_eff
    elapsed = 0.0
    weighted = 0.0
    hour_idx = 0
    while elapsed < duration_hours - 1e-9:
        chunk = min(1.0, duration_hours - elapsed)
        eff = min(max_eff, start_eff + hour_idx * step_eff)
        weighted += chunk * eff
        elapsed += chunk
        hour_idx += 1
        if eff >= max_eff and elapsed < duration_hours - 1e-9:
            rem = duration_hours - elapsed
            weighted += rem * max_eff
            break
    return weighted / duration_hours


def time_avg_totter_efficiency(
    drain_per_hour: float,
    duration_hours: float,
    has_blizzard_outside: bool,
) -> float:
    """Compute time-averaged efficiency for Totter's Blurry Vision (+Blizzard Outside).

    Blurry Vision: +30% - 5% * floor(morale_lost / 4).
    Blizzard Outside (E2): +10% when morale_lost > 12.
    """
    if duration_hours <= 0:
        return 30.0
    if drain_per_hour <= 1e-9:
        return 30.0

    # Breakpoints occur whenever morale_lost crosses 4, 8, 12, 16, 20, 24.
    breakpoints = [0.0]
    for m in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0):
        t = m / drain_per_hour
        if 0.0 < t < duration_hours:
            breakpoints.append(t)
    breakpoints.append(duration_hours)

    weighted = 0.0
    for a, b in zip(breakpoints, breakpoints[1:]):
        mid_morale = 0.5 * (a + b) * drain_per_hour
        eff = 30.0 - 5.0 * int(mid_morale // 4.0)
        if has_blizzard_outside and mid_morale > 12.0:
            eff += 10.0
        weighted += (b - a) * eff
    return weighted / duration_hours
