"""Structured metadata and parsing helpers for Arknights RIIC base skills."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.roster import ActiveSkill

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

TRADING_TIME_VARYING_BUFF_IDS: frozenset[str] = (
    TRADING_TAILORING_SLIGHT
    | TRADING_TAILORING_HIGH
    | frozenset({"trade_ord_limit_diff[000]", "trade_ord_limit_count[000]"})
)

_RE_ALTER_CHAR_ID = re.compile(r"^char_10\d\d_")


def is_alter_operator(char_id: str) -> bool:
    """Return True if char_id belongs to an Alternate (Alter) operator."""
    return bool(_RE_ALTER_CHAR_ID.match(char_id))


def is_cc_smiley_skill(buff_id: str) -> bool:
    """Return True if buff_id is a Control Center '-0.05 MD in CC' skill propagated by Młynar E2."""
    return buff_id.startswith("control_mp_cost[")


def reception_operator_innate_pct(rarity: int, elite: int) -> float:
    """Return an operator's innate Reception Room clue speed bonus (%): 5% + rarity + elite."""
    if rarity >= 6:
        rarity_bonus = 5.0
    elif rarity == 5:
        rarity_bonus = 4.0
    elif rarity == 4:
        rarity_bonus = 2.0
    else:
        rarity_bonus = 0.0
    if elite >= 2:
        elite_bonus = 16.0
    elif elite == 1:
        elite_bonus = 8.0
    else:
        elite_bonus = 0.0
    return 5.0 + rarity_bonus + elite_bonus


def reception_room_and_ambience_pct(reception_level: int, total_dorm_levels: int) -> float:
    """Return Reception Room level bonus (+7/9/11%) plus base total ambience bonus (+0/5/10/15%)."""
    level_bonus = {1: 7.0, 2: 9.0, 3: 11.0}.get(reception_level, 7.0)
    total_ambience = 1000 * max(0, total_dorm_levels)
    if total_ambience >= 4000:
        ambience_bonus = 15.0
    elif total_ambience >= 3000:
        ambience_bonus = 10.0
    elif total_ambience >= 2000:
        ambience_bonus = 5.0
    else:
        ambience_bonus = 0.0
    return level_bonus + ambience_bonus


# Exact Arknights RIIC facility & operator group constants (verified from game data)
OPERATION_PLATFORM_NAMES: frozenset[str] = frozenset({
    "Lancet-2",
    "Castle-3",
    "THRM-EX",
    "'Justice Knight'",
    "Friston-3",
    "PhonoR-0",
    "CONFESS-47",
    "GALLUS²",
})

SOUBO_ADVENTURERS_NAMES: frozenset[str] = frozenset({
    "Kirin R Yato",
    "Rathalos S Noir Corne",
    "Terra Research Commission",
})

HOUEI_HUNTING_SQUAD_NAMES: frozenset[str] = frozenset({
    "Violet Mizutsune Orchid",
    "Zinogre S Catapult",
    "Rhodes Island Recon",
})

KNIGHT_OPERATOR_NAMES: frozenset[str] = frozenset({
    "Gravel",
    "Blemishine",
    "Nearl",
    "Nearl the Radiant Knight",
    "Whislash",
    "Wild Mane",
    "Flametail",
    "Ashlock",
    "Fartooth",
    "Młynar",
    "Viviana",
    "Degenbrecher",
    "'Justice Knight'",
})

DURIN_OPERATOR_NAMES: frozenset[str] = frozenset({
    "Durin",
    "Myrtle",
    "Minimalist",
    "Chestnut",
    "Pozëmka",
    "Tecno",
})

POWER_PLANT_ELECTRICITY: dict[int, int] = {1: 60, 2: 130, 3: 270}
STANDARD_ROOM_ELECTRICITY: dict[int, int] = {1: 10, 2: 30, 3: 60}
WORKSHOP_ELECTRICITY: dict[int, int] = {1: 10, 2: 10, 3: 10}
DORM_ELECTRICITY: dict[int, int] = {1: 10, 2: 20, 3: 30, 4: 45, 5: 65}
DORM_RECOVERY_BY_LEVEL: dict[int, float] = {1: 2.0, 2: 2.3, 3: 2.6, 4: 3.0, 5: 3.5}
HIRE_EXTRA_SLOTS_BY_LEVEL: dict[int, int] = {1: 0, 2: 1, 3: 2}

# Regex helpers for auto-parsing scalar skills across non-TP/Factory facilities
_RE_PCT = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%")
_RE_SELF_DRAIN_WORDS = re.compile(
    r"(?:self|own)\s+morale\s+(?:consumed|loss)\s+per\s+hour\s*([+-]?\d+(?:\.\d+)?)", re.I
)
_RE_MORALE_CONSUMED = re.compile(
    r"morale\s+consumed\s+(?:per|each)\s+hour\s+(?:by\s+)?([+-]?\d+(?:\.\d+)?)", re.I
)
_RE_MORALE_RECOVERED_SELF = re.compile(
    r"self\s+morale\s+recovered(?:\s+per\s+hour)?\s*\+?(\d+(?:\.\d+)?)", re.I
)
_RE_MORALE_RESTORES = re.compile(
    r"restores?\s*\+?(\d+(?:\.\d+)?)\s*morale\s+per\s+hour", re.I
)
_RE_MORALE_RECOVER_ALL = re.compile(
    r"recover\s*\+?(\d+(?:\.\d+)?)\s*morale\s+per\s+hour", re.I
)
_RE_MORALE_INCREASES = re.compile(
    r"increases?\s+(?:the\s+)?morale(?:\s+recovery\s+per\s+hour)?[^.]*?\+(\d+(?:\.\d+)?)", re.I
)


@dataclass(frozen=True)
class BaseTokens:
    """Shared cross-facility token & buff ledger computed once per shift."""

    # Global & faction Control Center / Power production buffs
    cc_global_tp_eff: float = 0.0
    cc_global_fac_eff: float = 0.0
    cc_global_gold_eff: float = 0.0
    cc_blacksteel_fac_eff: float = 0.0
    cc_pinus_exp_eff: float = 0.0
    cc_pinus_gold_eff: float = 0.0
    cc_knight_fac_eff: float = 0.0
    cc_glasgow_tp_eff: float = 0.0
    cc_siracusa_tp_eff: float = 0.0
    cc_kjerag_tp_eff: float = 0.0
    cc_kjerag_tp_limit: int = 0
    cc_kjerag_3op_tp_eff: float = 0.0
    cc_hoederer_tp_limit: int = 0
    cc_innate_drain_mod: float = 0.0
    cc_other_room_drain_mod: float = 0.0
    cc_support_room_drain_mod: float = 0.0
    cc_dorm_all_rec: float = 0.0
    cc_dorm_elite_rec: float = 0.0
    cc_hire_speed_pct: float = 0.0
    cc_saileach_hire_active: bool = False
    cc_clue_speed_pct: float = 0.0
    cc_ines_clue_speed_pct: float = 0.0
    office_clue_speed_pct: float = 0.0
    wild_mane_fac_eff: float = 0.0

    # Facility & cross-base counters
    effective_power_plants: int = 0
    num_power_plants: int = 0
    power_operation_platforms: int = 0
    perception_info: int = 0
    soundless_resonance: int = 0
    worldly_plight: int = 0
    intelligence_reserve: int = 0
    felvine: int = 0
    ursus_beverage: int = 0
    monster_meal: int = 0
    passion: int = 0
    blacksteel_in_base: int = 0
    rhine_in_base: int = 0
    durin_in_base: int = 0
    minos_in_base: int = 0
    wandering_medics_in_base: int = 0
    sui_non_dorm: int = 0
    abyssal_in_base: int = 0
    abyssal_non_dorm: int = 0
    abyssal_dorm: int = 0
    abyssal_dorm_full_equiv: float = 0.0
    abyssal_in_facs: int = 0
    token_segments: tuple[tuple[float, int, int], ...] = ()
    total_dorm_levels: int = 0
    dorm_operators_count: int = 0
    reception_level: int = 0
    office_extra_slots: int = 0
    training_level: int = 0
    total_building_levels: int = 0
    drone_speed_bonus_pct: float = 0.0

    # Active flags
    full_base_active: bool = False
    gladiia_cc_active: bool = False
    gladiia_cc_rate: float = 0.0
    has_chongyue_solitary: bool = False
    fiammetta_in_dorm: bool = False
    ebenholz_converts_pi: bool = False
    logos_in_training: bool = False
    power_laterano_count: int = 0
    cc_names: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ControlSkillInfo:
    cc_all_drain_mod: float = 0.0
    self_drain_mod: float = 0.0
    global_tp_eff: float = 0.0
    global_fac_eff: float = 0.0
    dorm_all_rec: float = 0.0
    other_room_drain_mod: float = 0.0
    special_tag: str = ""


@dataclass(frozen=True)
class PowerSkillInfo:
    drone_speed_pct: float = 0.0
    self_drain_mod: float = 0.0
    special_tag: str = ""


@dataclass(frozen=True)
class OfficeSkillInfo:
    contact_speed_pct: float = 0.0
    self_drain_mod: float = 0.0
    special_tag: str = ""


@dataclass(frozen=True)
class ReceptionSkillInfo:
    clue_speed_pct: float = 0.0
    self_drain_mod: float = 0.0
    special_tag: str = ""


@dataclass(frozen=True)
class DormSkillInfo:
    all_rec_per_hr: float = 0.0
    single_rec_per_hr: float = 0.0
    self_rec_per_hr: float = 0.0
    excludes_other_rec: bool = False
    is_morale_swap: bool = False
    special_tag: str = ""


def parse_control_skill(sk: ActiveSkill) -> ControlSkillInfo:
    """Parse a Control Center skill tier into scalar effects + special synergy tag."""
    bid = sk.buff_id
    desc = sk.description
    dl = desc.lower()

    cc_all_drain_mod = 0.0
    self_drain_mod = 0.0
    global_tp_eff = 0.0
    global_fac_eff = 0.0
    dorm_all_rec = 0.0
    other_room_drain_mod = 0.0
    special_tag = ""

    if bid in ("control_tra_spd[000]", "control_tra_spd[010]", "control_tra_spd[020]", "control_tra_spd[030]"):
        global_tp_eff = 7.0
        special_tag = "global_tp_7"
    elif bid in ("control_prod_spd[000]", "control_prod_spd[1000]"):
        global_fac_eff = 2.0
        special_tag = "global_fac_2"
    elif bid == "control_token_tra_spd[000]":
        special_tag = "soubo_global_tp_7"
    elif bid == "control_token_prod_spd2[000]":
        special_tag = "soubo_global_fac_2"
    elif bid == "control_token_prod_spd3[000]":
        special_tag = "lgd_global_fac_3"
    elif bid == "control_token_prod_spd[000]":
        special_tag = "pudding_overclock"
    elif bid == "control_tra_limit&spd[000]":
        special_tag = "gnosis_karlan"
    elif bid == "control_tra_limit&spd3[000]":
        special_tag = "reignfrost_karlan"
    elif bid == "control_tra_limit&spd[010]":
        special_tag = "delphine_glasgow"
    elif bid == "control_tra_limit&spd2[000]":
        special_tag = "umiri_siracusa"
    elif bid in ("control_meeting&ord[000]", "control_meeting&ord[001]"):
        special_tag = "wisadel_conspirator"
    elif bid == "control_mp_expand_double[000]":
        other_room_drain_mod = -0.10
        special_tag = "wisadel_babel"
    elif bid == "control_mp_lonely[000]":
        other_room_drain_mod = -0.10
        special_tag = "mlynar_business"
    elif bid == "control_mp_bd_cost_expand[000]":
        other_room_drain_mod = -0.05
        special_tag = "chongyue_solitary"
    elif bid == "control_mp_cost&bd_up[000]":
        self_drain_mod = 0.5
        special_tag = "chongyue_wp"
    elif bid == "control_costToBD[000]":
        special_tag = "ling_morale_bd"
    elif bid == "control_facCostReset[000]":
        special_tag = "ling_sui_reset"
    elif bid == "control_mp_cost&bd1[000]":
        cc_all_drain_mod = -0.05
        special_tag = "dusk_wp"
    elif bid == "control_mp_cost&bd2[000]":
        self_drain_mod = 0.5
        special_tag = "dusk_pi"
    elif bid == "control_mp_cost&faction[990]":
        special_tag = "rainbow_cc_rec"
    elif bid == "control_mp_cost&faction2[000]":
        special_tag = "hung_lda_cc_rec"
    elif bid == "control_mp_cost&faction[000]":
        special_tag = "chen_lgd_cc_rec"
    elif bid == "control_mp_cost&faction[020]":
        special_tag = "rosa_ursus_cc_rec"
    elif bid == "control_mp_cost&faction[900]":
        special_tag = "alt_cc_rec"
    elif bid == "control_mp_bd[000]":
        special_tag = "ash_intel"
    elif bid == "control_mp_bd2[000]":
        special_tag = "rathalos_felvine"
    elif bid == "control_mp_cost&bd2[010]":
        self_drain_mod = 0.5
        special_tag = "kirin_yato_felvine"
    elif bid == "control_mp_bd[010]":
        special_tag = "tachanka_ursus_beverage"
    elif bid == "control_mp_cost&faction[030]":
        special_tag = "gnosis_cc_rec"
    elif bid == "control_mp_psk[000]":
        special_tag = "flametail_pinus"
    elif bid == "control_prod_fraction[000]":
        special_tag = "viviana_knight"
    elif bid == "control_bd_spd[000]":
        self_drain_mod = 0.5
        special_tag = "jessica_alt_blacksteel"
    elif bid == "control_pow_bot[000]":
        special_tag = "eunectes_power_bot"
    elif bid == "control_mp_aegir1[000]":
        special_tag = "gladiia_tide"
    elif bid in ("control_mp_aegir2[000]", "control_mp_aegir2[010]"):
        cc_all_drain_mod = -0.05
        special_tag = "gladiia_group_hunt"
    elif bid == "control_dorm_bd[000]":
        special_tag = "uika_passion"
    elif bid == "control_dorm_rec2[000]":
        dorm_all_rec = 0.05
        special_tag = "uika_dorm_rec"
    elif bid in ("control_dorm_rec[000]", "control_dorm_rec[001]", "control_dorm_rec[002]"):
        dorm_all_rec = 0.05
    elif bid == "control_dorm_rec_tag[001]":
        special_tag = "raidian_dorm_elite_rec"
    elif bid == "control_hire_spd&bd[000]":
        special_tag = "umiri_passion"
    elif bid == "control_hire_spd[000]":
        special_tag = "saileach_hire_spd"
    elif bid == "control_hire_spd_all[000]":
        special_tag = "violet_orchid_hire_spd"
    elif bid == "control_upMeetingSpeed[000]":
        special_tag = "lee_clue_speed_25"
    elif bid == "control_upMeetingSpeed[100]":
        special_tag = "civilight_clue_speed_15"
    elif bid == "control_meeting&mp_cost[000]":
        special_tag = "varkaris_minos_4"
    elif bid == "control_meeting&mp_cost[100]":
        special_tag = "varkaris_minos_5"
    elif bid == "control_meeting_bd[000]":
        self_drain_mod = 0.5
        special_tag = "zima_alt_ursus_clue"
    elif bid == "control_meeting_spd&bd[000]":
        special_tag = "nyamu_passion"
    elif bid == "control_mp_bd&trade[000]":
        special_tag = "mutsumi_passion_tp"
    elif bid in ("control_prod_bd_spd[000]", "control_prod_bd_spd[010]"):
        special_tag = "sakiko_passion_gold"
    elif bid == "control_mp_cost&bd3[000]":
        special_tag = "sakiko_passion_drain"
    elif bid == "control_mp_cost_reset[000]":
        special_tag = "mutsumi_reset_sakiko"
    elif bid == "control_mp&meet_spd[000]":
        special_tag = "nyamu_sakiko_drain"
    elif bid == "control_prod_tra_spd[000]":
        special_tag = "wang_expedience"
    elif bid == "control_clue_cost[000]":
        cc_all_drain_mod = 1.5
    elif bid == "control_clue_cost[010]":
        cc_all_drain_mod = 0.5
    elif bid == "control_clue_cost&faction[990]":
        special_tag = "ela_cc_drain_others"
    elif bid == "control_allCost_condChar[000]":
        special_tag = "lee_aak_rec"
    elif bid in ("control_mp_cost_double[000]", "control_mp_cost_double[001]"):
        special_tag = "civilight_amiya_rec"
    else:
        if "control center" in dl and ("all operators in the control center" in dl or "operators assigned to the control center" in dl):
            if "-0.05" in desc or "+0.05" in desc:
                cc_all_drain_mod = -0.05
        m_self = _RE_SELF_DRAIN_WORDS.search(desc)
        if m_self:
            self_drain_mod = float(m_self.group(1))

    return ControlSkillInfo(
        cc_all_drain_mod=cc_all_drain_mod,
        self_drain_mod=self_drain_mod,
        global_tp_eff=global_tp_eff,
        global_fac_eff=global_fac_eff,
        dorm_all_rec=dorm_all_rec,
        other_room_drain_mod=other_room_drain_mod,
        special_tag=special_tag,
    )


def parse_power_skill(sk: ActiveSkill) -> PowerSkillInfo:
    """Parse a Power Plant skill tier into drone recovery % and morale drain."""
    bid = sk.buff_id
    desc = sk.description
    drone_pct = float(sk.base_efficiency)
    self_drain_mod = 0.0
    special_tag = ""

    if bid == "power_count[000]":
        special_tag = "greyy_power_count"
    elif bid == "power_rec_drone[000]":
        special_tag = "greyy_max_drone"
        drone_pct = 0.0
    elif bid == "power_prod_spd_P[000]":
        special_tag = "justice_knight_wild_mane"
    elif bid == "power_rec_spd_ext&tag[000]":
        special_tag = "gallus_bot_bonus"
    elif bid == "power_rec_spd&cost[000]":
        m = _RE_MORALE_CONSUMED.search(desc)
        self_drain_mod = float(m.group(1)) if m else -0.52
    elif bid == "power_rec_spd_P[000]":
        special_tag = "friston_kaltsit"
    elif bid == "power_rec_spd_P[001]":
        special_tag = "phonor_logos"
    elif bid == "power_rec_spd_ext&faction[000]":
        special_tag = "confess_laterano"
    elif bid == "power_rec_spd&dorm&lv[000]":
        special_tag = "philae_dorm_drone"
    elif bid == "power_rec_spd&addition[000]":
        special_tag = "spuria_drone_ramp_e0"
        drone_pct = 0.0
    elif bid == "power_rec_spd&addition[001]":
        special_tag = "spuria_drone_ramp"
        drone_pct = 0.0
    elif bid == "power_rec_rhine[000]":
        special_tag = "muelsyse_rhine"
    else:
        m = _RE_MORALE_CONSUMED.search(desc)
        if m:
            self_drain_mod = float(m.group(1))

    if drone_pct == 0.0 and special_tag == "":
        m = _RE_PCT.search(desc)
        if m and "drone" in desc.lower():
            drone_pct = float(m.group(1))

    return PowerSkillInfo(
        drone_speed_pct=drone_pct,
        self_drain_mod=self_drain_mod,
        special_tag=special_tag,
    )


def parse_office_skill(sk: ActiveSkill) -> OfficeSkillInfo:
    """Parse an HR Office skill tier into contacting speed % and morale drain."""
    bid = sk.buff_id
    desc = sk.description
    speed_pct = float(sk.base_efficiency)
    self_drain_mod = 0.0
    special_tag = ""

    if bid == "hire_spd_bd_n1[000]":
        special_tag = "whisperain_pi"
    elif bid == "hire_spd_bd_n1_n1[100]":
        special_tag = "whisperain_mf"
    elif bid == "hire_spd_bd_n1_n1[200]":
        special_tag = "mulberry_wp"
    elif bid == "hire_spd_bd_n1_n1[300]":
        special_tag = "bassline_sr"
    elif bid == "hire_spd_blitz[000]":
        special_tag = "blitz_intel"
    elif bid == "hire_spd_cost&char[001]":
        special_tag = "pramanix_alt_reignfrost"
    elif bid == "hire_spd_cost&clue[000]":
        special_tag = "qanipalaat_extra_slots"
    elif bid == "hire_spd_cost&extra[000]":
        special_tag = "lin_extra_slots"
    elif bid in ("hire_spd_dorm&lv[000]", "hire_spd_dorm&lv[010]"):
        special_tag = "tin_man_dorm_lv"
    elif bid == "hire_spd_tag[000]":
        special_tag = "kaltsit_alt_elite_facs"
    elif bid in (
        "hire_spd&clue[100]",
        "hire_spd&clue[110]",
        "hire_spd&clue[120]",
        "hire_spd&clue[121]",
    ):
        special_tag = "office_extra_slot_clue"
    elif bid == "hire_spd&clue[101]":
        special_tag = "mr_nothing_clue"

    if speed_pct == 0.0 and special_tag == "" and (
        "contacting speed" in desc.lower() or "networking resources" in desc.lower()
    ):
        m = _RE_PCT.search(desc)
        if m:
            speed_pct = float(m.group(1))

    if special_tag != "qanipalaat_extra_slots":
        m = _RE_MORALE_CONSUMED.search(desc)
        if m:
            self_drain_mod = float(m.group(1))

    return OfficeSkillInfo(
        contact_speed_pct=speed_pct,
        self_drain_mod=self_drain_mod,
        special_tag=special_tag,
    )


def parse_reception_skill(sk: ActiveSkill) -> ReceptionSkillInfo:
    """Parse a Reception Room skill tier into clue search speed % and morale drain."""
    bid = sk.buff_id
    desc = sk.description
    clue_pct = float(sk.base_efficiency)
    self_drain_mod = 0.0
    special_tag = ""

    if bid == "meet_spd_bd[000]":
        special_tag = "iana_intel"
    elif bid == "meet_spd_bd[001]":
        special_tag = "laios_monster_meal"
    elif bid == "meet_spd_bd[002]":
        special_tag = "chen_alter_wp"
    elif bid == "meet_spd_hast[000]":
        special_tag = "ines_ramp"
        clue_pct = 0.0
    elif bid in ("meet_spd&sami[100]", "meet_spd&sami[110]"):
        special_tag = "surfer_blacksteel"
    elif bid == "meet_spd&sami[000]":
        special_tag = "typhon_sami"
    elif bid in ("meet_spd&bd[000]", "meet_spd&bd[010]"):
        special_tag = "valarqvin_typhon"
    elif bid == "meet_spd&bd[100]":
        special_tag = "vulpisfoglia_suzuran"
    elif bid == "meet_spd&clue[000]":
        special_tag = "windscoot_extra_slots"
    elif bid in (
        "meet_spd&cost_condChar[000]",
        "meet_spd&cost_condChar[001]",
        "meet_spd&cost_condChar[011]",
        "meet_spd&cost_condChar[020]",
        "meet_spd&cost_condChar[021]",
        "meet_spd_condChar[000]",
    ):
        special_tag = "solo_clue_bonus"
    elif bid == "meet_spd_ext&P[000]":
        special_tag = "miksaparato_fiammetta"
    elif bid == "meet_spd_notOwned_P[000]":
        special_tag = "ri_recon_orchid"
    elif bid in ("meet_spd&exchange[000]", "meet_spd&exchange[001]"):
        special_tag = "clue_exchange_only"

    if clue_pct == 0.0 and special_tag == "" and "clue" in desc.lower() and "speed" in desc.lower():
        m = _RE_PCT.search(desc)
        if m:
            clue_pct = float(m.group(1))

    if special_tag not in ("surfer_blacksteel", "typhon_sami", "valarqvin_typhon", "solo_clue_bonus"):
        m_self = _RE_SELF_DRAIN_WORDS.search(desc)
        if m_self:
            self_drain_mod = float(m_self.group(1))
        else:
            m = _RE_MORALE_CONSUMED.search(desc)
            if m:
                self_drain_mod = float(m.group(1))

    return ReceptionSkillInfo(
        clue_speed_pct=clue_pct,
        self_drain_mod=self_drain_mod,
        special_tag=special_tag,
    )


def parse_dorm_skill(sk: ActiveSkill) -> DormSkillInfo:
    """Parse a Dormitory skill tier into all/single/self recovery modifiers."""
    bid = sk.buff_id
    desc = sk.description
    dl = desc.lower()

    all_rec = 0.0
    single_rec = 0.0
    self_rec = 0.0
    excludes_other = bid == "dorm_recExcludeOther[000]" or "cannot gain morale recovery from any other source" in dl
    is_swap = bid == "dorm_exchangeAp[000]" or "swaps morale with" in dl
    special_tag = ""

    if bid == "dorm_rec_bd_n1[000]":
        special_tag = "iris_pi"
    elif bid == "dorm_rec_bd_n1_n2[000]":
        all_rec = 0.1
        special_tag = "iris_dreamland"
    elif bid == "dorm_rec_bd_n1[100]":
        special_tag = "czerny_pi"
    elif bid == "dorm_rec_bd_n1_n3[000]":
        single_rec = 0.65
        special_tag = "czerny_measure"
    elif bid == "dorm_rec_all&group[000]":
        special_tag = "yu_sui_dorm"
    elif bid == "dorm_bd_num[000]":
        special_tag = "virtuosa_sr"
    elif bid == "dorm_rec_all&bd[000]":
        all_rec = 0.2
        special_tag = "virtuosa_wordless_anthem"
    elif bid == "dorm_rec_bd_dungeon[000]":
        special_tag = "senshi_monster_meal"
    elif bid == "dorm_rec_all&tag[000]":
        all_rec = 0.15
        special_tag = "senshi_laios_dorm"
    elif bid in ("dorm_rec_oneself2[000]", "dorm_rec_oneself2[001]"):
        self_rec = 0.7
        special_tag = "arene_akkord_self"
    elif bid == "dorm_rec_all&single[000]":
        special_tag = "coldshot_even_split"
    elif bid == "dorm_rec_all&profession[000]":
        special_tag = "eyja_alt_wandermedic"
    elif bid == "dorm_rec_all&tired[000]":
        all_rec = 0.15
        special_tag = "vendela_tired"
    elif bid == "dorm_rec_all&tired[100]":
        special_tag = "perfumer_alt_tired"
    elif bid == "dorm_rec_all&lv[100]":
        all_rec = 0.15
        special_tag = "cairn_dorm_lv"
    elif bid == "dorm_rec_all&unfull[001]":
        all_rec = 0.2
        special_tag = "bobbing_unfull"
    elif bid in ("dorm_hireToRecAll[000]", "dorm_hireToRecAll[001]", "dorm_hireToRecAll[021]"):
        all_rec = 0.15 if bid == "dorm_hireToRecAll[000]" else 0.1
        special_tag = "hire_to_rec_all"
    elif bid in ("dorm_powToRecAll[000]", "dorm_powToRecAll[010]"):
        all_rec = 0.15 if bid == "dorm_powToRecAll[010]" else 0.1
        special_tag = "pow_to_rec_all"
    elif bid == "dorm_rec_all&oneself[000]":
        self_rec = -0.1
        all_rec = 0.2
    elif bid == "dorm_rec_all&oneself[001]":
        self_rec = -0.1
        all_rec = 0.25
    elif bid == "dorm_rec_all&oneself[010]":
        self_rec = 0.55
    elif bid == "dorm_rec_all&oneself[011]":
        all_rec = 0.1
        special_tag = "other_ops_all_rec"
    elif bid in (
        "dorm_rec_all&oneself[012]",
        "dorm_rec_all&oneself[021]",
        "dorm_rec_all&oneself[022]",
        "dorm_rec_all&oneself[042]",
    ):
        self_rec = 0.55
        all_rec = 0.1
        special_tag = "other_ops_all_rec"
    elif bid == "dorm_rec_toone[000]":
        special_tag = "morgan_siege"
    elif is_swap:
        special_tag = "fiammetta_swap"
    elif excludes_other:
        self_rec = 2.0
        special_tag = "fiammetta_self"
    else:
        if "to all operators" in dl or "all operators assigned to that dormitory" in dl or "all operators in that dormitory" in dl:
            m = _RE_MORALE_RESTORES.search(desc) or _RE_MORALE_RECOVER_ALL.search(desc) or _RE_MORALE_INCREASES.search(desc)
            if m:
                all_rec = float(m.group(1))
        if "another operator" in dl:
            m = _RE_MORALE_RESTORES.search(desc)
            if m:
                single_rec = float(m.group(1))
        m_self = _RE_MORALE_RECOVERED_SELF.search(desc)
        if m_self:
            self_rec = float(m_self.group(1))

    return DormSkillInfo(
        all_rec_per_hr=all_rec,
        single_rec_per_hr=single_rec,
        self_rec_per_hr=self_rec,
        excludes_other_rec=excludes_other,
        is_morale_swap=is_swap,
        special_tag=special_tag,
    )


@dataclass(frozen=True)
class BaseContext:
    """Global context across modeled facilities (TP + Factories, plus optional full-base tokens)."""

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
    tokens: BaseTokens = field(default_factory=BaseTokens)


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
    prior_hours: float = 0.0,
) -> float:
    """Compute time-averaged efficiency over [prior_hours, prior_hours + duration_hours] for hourly step skills.

    During hour k (1-indexed, t in [k-1, k)), efficiency is min(max_eff, start_eff + (k-1)*step_eff).
    """
    if duration_hours <= 0:
        hour_idx = int(math.floor(max(0.0, prior_hours)))
        return min(max_eff, start_eff + hour_idx * step_eff)
    t0 = max(0.0, prior_hours)
    t1 = t0 + duration_hours
    bps: list[float] = [t0]
    first_int = int(math.floor(t0)) + 1
    last_int = int(math.ceil(t1))
    for h in range(first_int, last_int):
        fh = float(h)
        if t0 < fh < t1:
            bps.append(fh)
    bps.append(t1)
    weighted = 0.0
    for a, b in zip(bps, bps[1:]):
        if b - a <= 1e-12:
            continue
        hour_idx = int(math.floor(0.5 * (a + b)))
        eff = min(max_eff, start_eff + hour_idx * step_eff)
        weighted += (b - a) * eff
    return weighted / duration_hours


def time_avg_totter_efficiency(
    drain_per_hour: float,
    duration_hours: float,
    has_blizzard_outside: bool,
    start_morale_lost: float = 0.0,
) -> float:
    """Compute time-averaged efficiency for Totter's Blurry Vision (+Blizzard Outside).

    Blurry Vision: +30% - 5% * floor(morale_lost / 4).
    Blizzard Outside (E2): +10% when morale_lost > 12.
    """
    s_lost = max(0.0, start_morale_lost)
    if duration_hours <= 0 or drain_per_hour <= 1e-9:
        eff = 30.0 - 5.0 * int(s_lost // 4.0)
        if has_blizzard_outside and s_lost > 12.0:
            eff += 10.0
        return eff

    # Breakpoints occur whenever morale_lost crosses 4, 8, 12, 16, 20, 24.
    breakpoints = [0.0]
    for m in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0):
        t = (m - s_lost) / drain_per_hour
        if 0.0 < t < duration_hours:
            breakpoints.append(t)
    breakpoints.append(duration_hours)

    weighted = 0.0
    for a, b in zip(breakpoints, breakpoints[1:]):
        mid_morale = s_lost + 0.5 * (a + b) * drain_per_hour
        eff = 30.0 - 5.0 * int(mid_morale // 4.0)
        if has_blizzard_outside and mid_morale > 12.0:
            eff += 10.0
        weighted += (b - a) * eff
    return weighted / duration_hours


def time_avg_jaye_e0_bonus(
    base_eff_pct: float,
    order_limit: int,
    exp_base_hours: float,
    duration_hours: float,
) -> float:
    """Compute time-averaged E0 Jaye efficiency bonus (+4% per vacant order slot) over [0, duration_hours].

    Models order accumulation starting from an empty queue (k = 0 orders queued)
    with no intermediate collection during the shift.
    """
    if order_limit <= 0:
        return 0.0
    if duration_hours <= 0 or exp_base_hours <= 0:
        return 4.0 * float(order_limit)

    elapsed = 0.0
    weighted = 0.0
    k = 0
    while elapsed < duration_hours - 1e-9:
        if k >= order_limit:
            break
        bonus_k = 4.0 * float(order_limit - k)
        mult_k = max(0.1, 1.0 + (base_eff_pct + bonus_k) / 100.0)
        dt_k = exp_base_hours / mult_k
        chunk = min(dt_k, duration_hours - elapsed)
        weighted += chunk * bonus_k
        elapsed += chunk
        k += 1
    return weighted / duration_hours


@dataclass(frozen=True)
class PartnerSynergyRule:
    """Declarative dependency mapping partner-triggering buff IDs to preserved operators/factions."""

    trigger_buff_ids: frozenset[str]
    room_types: frozenset[str]
    products: frozenset[str] = frozenset()
    partner_names: frozenset[str] = frozenset()
    group_id: str = ""
    nation_id: str = ""
    team_id: str = ""
    require_room_skill: bool = False
    exclude_alters: bool = False
    ranking_bonus: float = 0.0

    def matches(self, op: Any, room_type: str, product: str) -> bool:
        if room_type not in self.room_types:
            return False
        if self.products and product not in self.products:
            return False
        if self.exclude_alters and is_alter_operator(op.char_id):
            return False
        if self.require_room_skill and not op.skills_for_room(room_type):
            return False
        return (
            (bool(self.partner_names) and op.name in self.partner_names)
            or (bool(self.group_id) and op.group_id == self.group_id)
            or (bool(self.nation_id) and op.nation_id == self.nation_id)
            or (bool(self.team_id) and op.team_id == self.team_id)
        )


PARTNER_SYNERGY_RULES: tuple[PartnerSynergyRule, ...] = (
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_limit&cost_P[010]", "trade_ord_spd&multiPar[100]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=frozenset({"Exusiai", "Exusiai the New Covenant"}),
        ranking_bonus=30.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_limit&cost_P[000]", "trade_ord_limit&cost_P[001]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=frozenset({"Texas"}),
        ranking_bonus=30.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd&cost_P[000]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=frozenset({"Lappland"}),
        ranking_bonus=55.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_limit&cost_P[020]", "trade_ord_spd_ext[020]", "trade_ord_spd_ext[021]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=frozenset({"Vigil"}),
        ranking_bonus=30.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd_ext[020]", "trade_ord_spd_ext[021]"}),
        room_types=frozenset({"MANUFACTURE"}),
        partner_names=frozenset({"Vigil"}),
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd_par[000]", "trade_ord_spd&par[001]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=frozenset({"Siege"}),
        ranking_bonus=35.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd_par[000]", "trade_ord_spd&par[001]"}),
        room_types=frozenset({"TRADING"}),
        group_id="glasgow",
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd_par[001]"}),
        room_types=frozenset({"TRADING"}),
        nation_id="laterano",
        require_room_skill=True,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"manu_formula_spd_P[000]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=frozenset({"Gummy"}),
        ranking_bonus=30.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_par&per[000]", "trade_ord_par&per[001]"}),
        room_types=frozenset({"TRADING", "MANUFACTURE"}),
        partner_names=frozenset({"Ines"}),
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_par&per[001]"}),
        room_types=frozenset({"TRADING", "MANUFACTURE"}),
        partner_names=frozenset({"W"}),
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd_ext[000]", "trade_ord_spd_ext[001]"}),
        room_types=frozenset({"TRADING", "MANUFACTURE"}),
        partner_names=frozenset({"Ulpianus"}),
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"manu_prod_spd_double[000]"}),
        room_types=frozenset({"MANUFACTURE"}),
        partner_names=frozenset({"Warmy"}),
        ranking_bonus=30.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"manu_prod_spd_double[100]"}),
        room_types=frozenset({"MANUFACTURE"}),
        partner_names=frozenset({"Tragodia"}),
        ranking_bonus=30.0,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"manu_formula_spd&bd[001]"}),
        room_types=frozenset({"MANUFACTURE"}),
        products=frozenset({"F_EXP"}),
        team_id="student",
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"manu_prod_spd&fraction[000]"}),
        room_types=frozenset({"MANUFACTURE"}),
        team_id="reserve1",
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_line_durin[010]"}),
        room_types=frozenset({"TRADING", "MANUFACTURE"}),
        partner_names=DURIN_OPERATOR_NAMES,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"manu_formula_spd&cost_bd[100]"}),
        room_types=frozenset({"MANUFACTURE"}),
        products=frozenset({"F_GOLD"}),
        group_id="rhine",
        exclude_alters=True,
    ),
    PartnerSynergyRule(
        trigger_buff_ids=frozenset({"trade_ord_spd&limit_tag[000]"}),
        room_types=frozenset({"TRADING"}),
        partner_names=HOUEI_HUNTING_SQUAD_NAMES,
        ranking_bonus=20.0,
    ),
)


@dataclass(frozen=True)
class RosterPartnerRequirements:
    """Active partner/faction preservation rules derived from owned operators' skills."""

    active_rules: tuple[PartnerSynergyRule, ...] = ()

    def matches_operator(self, op: Any, room_type: str, product: str) -> bool:
        return any(rule.matches(op, room_type, product) for rule in self.active_rules)

    def partner_ranking_bonus(self, op: Any, room_type: str, product: str) -> float:
        return max(
            (rule.ranking_bonus for rule in self.active_rules if rule.ranking_bonus > 0.0 and rule.matches(op, room_type, product)),
            default=0.0,
        )


EMPTY_PARTNER_REQUIREMENTS = RosterPartnerRequirements()


def collect_roster_partner_requirements(owned_ops: list[Any]) -> RosterPartnerRequirements:
    """Return the active partner/faction dependency rules triggered by owned_ops."""
    all_buffs = {sk.buff_id for op in owned_ops for sk in op.active_skills}
    if not all_buffs:
        return EMPTY_PARTNER_REQUIREMENTS
    active = tuple(rule for rule in PARTNER_SYNERGY_RULES if all_buffs & rule.trigger_buff_ids)
    return RosterPartnerRequirements(active_rules=active)


def operator_matches_active_cc_token(op: Any, room_type: str, tokens: BaseTokens) -> bool:
    """Return True if op is targeted by an active Control Center buff/token for room_type."""
    if room_type == "TRADING":
        return (
            (tokens.cc_kjerag_tp_limit > 0 and op.nation_id == "kjerag")
            or (tokens.cc_glasgow_tp_eff > 0 and op.group_id == "glasgow")
            or (tokens.cc_siracusa_tp_eff > 0 and op.nation_id == "siracusa")
            or (tokens.cc_hoederer_tp_limit > 0 and op.name == "Hoederer")
        )
    if room_type == "MANUFACTURE":
        return (
            (tokens.cc_pinus_exp_eff != 0 and op.group_id == "pinus")
            or (tokens.cc_knight_fac_eff > 0 and op.name in KNIGHT_OPERATOR_NAMES)
            or (tokens.cc_blacksteel_fac_eff > 0 and op.group_id == "blacksteel" and not is_alter_operator(op.char_id))
            or (tokens.wild_mane_fac_eff > 0 and op.name == "Wild Mane")
            or (tokens.gladiia_cc_rate > 0.0 and op.group_id == "abyssal" and not is_alter_operator(op.char_id))
        )
    return False
