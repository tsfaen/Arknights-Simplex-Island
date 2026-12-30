# Arknights Simplex Island

An exact combinatorial optimization tool and desktop application (prebuilt Windows executable + cross-platform Python GUI/CLI) for Arknights RIIC Base scheduling, built on **Google OR-Tools** and defaulting to a **2-5-2 Max Right** base layout with full custom facility configuration (`Lv.1`–`Lv.3` Trading Posts, Factories, Power Plants, and right-side rooms; `Lv.1`–`Lv.5` Dormitories).

> [!NOTE]
> **Current Scope:** **Simplex Island** optimizes the **Control Center, Reception Room, Factories, Trading Posts, Power Plants, HR Office, and Dormitories (base-wide Dormitory buff holders + real 20-slot capacity cap)** across **Cyclic 3×12h**, **Cyclic 3×8h**, and **2-Shift** schedules (plus a focused **TP + Factory Only** mode). Workshop crafting, Training Room masteries, and per-Dormitory healer / `Fiammetta` morale-recovery micro-optimization are not yet modeled (dorm recovery uses the configured uniform rate per hour).
>
> **Server Coverage:** Operator and base-skill data currently covers the **Global (EN) server only** and does not include CN-only operators yet.

## How the Optimizer Works

Instead of relying on greedy slot-by-slot picks or local swap heuristics (which can get trapped when multi-operator synergy blocks or cross-shift tradeoffs span multiple rooms), **Simplex Island** uses a **two-stage decomposition pairing Control Center & support facility search with an exact Set-Packing Mixed-Integer Linear Program (MILP)** solved by **OR-Tools (`SCIP` / `CBC` / `HiGHS`)**.

1. **Two-Stage Full-Base Decomposition & Set-Packing MILP:**
   - Control Center, Power Plant, HR Office, Reception Room, and Dormitory base-wide synergy states (faction buffs, automation/robot combos, morale-drain reductions, and base-wide token engines) are evaluated jointly across the base.
   - For each candidate Control Center & token configuration, every feasible 1-, 2-, or 3-operator Trading Post and Factory team is modeled as a binary decision variable inside an exact Set-Packing MILP, jointly optimizing shifts while enforcing cross-room linear indicators for paired operator synergies, token chains, and support-room faction/robot couplings.
2. **2-Shift Rotation vs. Cyclic 3-Shift (`3×12h` & `3×8h`):**
   - **2-Shift Rotation:** Shift A runs until the first fatigued operator reaches `0` morale ($T_A = \min_i \frac{24.0}{d_i}$), and Shift B runs until Shift A recovers full morale ($T_B = \frac{24.0}{R_{\text{dorm}}}$). Conditioning on discrete Shift A drain caps linearizes the cycle-averaged objective with exact duration integration for time-varying ramp/decay skills, and full-base mode jointly optimizes unlocked Power Plants, HR Office, and Reception Room slots inside the MILP alongside Trading Posts and Factories. While `TP + Factory Only` scope (17–18 ops) fits inside 20 Dormitory slots, a full base (27–29 active ops/shift) overflows 20 beds in a single rest wave and is flagged as **Dorm Overflow** (making 2-Shift an idealized upper bound for full-base setups).
   - **Cyclic 3-Shift (`3×12h` / `3×8h`):** Default for Full Base because the 2-on/1-off rotation keeps every resting operator and demand-gated base-wide buff holder strictly within the 20-slot Dormitory cap. Solves all 3 periods jointly across Trading Posts, Factories, and unlocked Power Plants, HR Office, and Reception Room slots with per-operator morale balance constraints (including the Control Center's base-wide morale drain reduction and consecutive-shift morale/ramp continuity), operator reuse across shifts and rooms, staggered Control Center rotations, and an exact **20-slot Dormitory capacity cap** per period. Every candidate schedule is verified by a **10-cycle forward morale simulator** catching both intra-cycle depletion and long-run secular drift.
3. **Balanced Pure Gold Accounting, Storage Caps, Drone Valuation & Auto Factory Split:**
   - Whenever a base has both Trading Posts and Factories, balanced Pure Gold accounting is always active: piecewise-linear constraints directly maximize `Actual_LMD_Sold + EXP` (plus a `0.05` tiebreaker on surplus Gold bars) so Pure Gold is never double-counted when Trading Posts consume more Gold than Factories produce. During a Gold deficit, Trading Posts still keep their highest-output operators (via a tiny `0.001` tiebreaker on unbacked excess TP LMD) unless those operators increase real production elsewhere.
   - Focus presets (`parity`, `gold`, `exp`) adjust the relative weighting between Pure Gold / LMD and Battle Records (EXP).
   - **Shift-Length Storage & Order-Limit Caps:** Factory output capacities and Trading Post order limits are evaluated over the active shift window, capping rooms whose storage fills before the shift ends.
   - **Room-Aware Drone Valuation:** Enabled by default for Full Base (`--value-drones` / `--no-value-drones` in CLI or **Value Drones** in the GUI), pricing drones using actual staffed Trading Post vs. Factory yields and routing Gold deficit/surplus drones accurately.
   - **Auto Gold/EXP Factory Split:** Opt-in split search (`--auto-factory-split` in CLI or **Configure Base...** → **Auto-optimize Gold/EXP Factory Split** in the GUI, off by default) evaluates unique Gold/EXP assignments of your configured Factory levels to maximize the active objective. Enabling this substantially increases optimization runtime.

### Why MILP Beats Common Alternatives Here

- **vs. Greedy Room-by-Room / Shift-A-First Heuristics:** Filling rooms greedily ignores how assigning one versatile operator breaks a multi-operator synergy in another station or starves rotating shifts. Solving all stations and shifts jointly captures every cross-room and cross-shift tradeoff at once.
- **vs. Local Search / 1-Opt Swaps:** Single-operator swaps get trapped in local optima whenever moving a 2- or 3-operator synergy group temporarily breaks the synergy on an intermediate step.
- **vs. Constraint-Programming / SAT Solvers (e.g., CP-SAT):** Dense Set-Packing problems with continuous-valued objectives have an exceptionally tight linear-programming relaxation, allowing LP-based Branch-and-Cut MILP solvers (`SCIP`, `CBC`, `HiGHS`) to prove optimality orders of magnitude faster.

## Krooster Integration & Credits

This tool integrates directly with **[Krooster](https://krooster.com)**, a community Arknights operator collection and promotion tracker:

1. Maintain your owned operators and Elite/Level promotions on **[krooster.com](https://krooster.com)** and make sure your profile is set to **public**.
2. Paste your public profile URL (e.g. `https://krooster.com/u/<username>`, or just your Krooster username) into **`SimplexIsland.exe`** or pass `--krooster-url` on the command line.
3. The built-in converter (`convert_krooster.py`) fetches your public profile's embedded roster payload (`__NEXT_DATA__`), filters to owned operators, maps each `char_id` to its exact English name and unlocked base skills at your current Elite/Level, and saves it locally. In the desktop GUI, fetched and imported rosters are automatically indexed under `profiles/` (automatically git-ignored) for instant offline reuse — use **Sync from Krooster** anytime you promote new operators.
4. **Offline Exports:** If you prefer working offline, `convert_krooster.py` and the GUI also accept local Krooster JSON exports as well as manual `.csv`/`.json` roster files.

**Data & Asset Credits:**
- **[Krooster](https://krooster.com)** — Community Arknights roster tracker and profile format.
- **[ArknightsAssets/ArknightsGamedata](https://github.com/ArknightsAssets/ArknightsGamedata)** — Official Global/EN game data tables (`building_data.json`, `character_table.json`, `item_table.json`).
- **[ArknightsGameResource](https://github.com/yuanyan3060/ArknightsGameResource)** — Closure square avatar icon used for `SimplexIsland.exe`.

## Configurable Base Layouts

**Simplex Island** defaults to the standard **2-5-2 Max Right** layout (`TP [3, 3]`, `Gold [2, 2, 1]`, `EXP [3, 3]`, `Power [3, 3]`, `Dorms [1, 1, 1, 1]`, maxed Lv.3 Office/Reception/Workshop/Training — exact `540/540` Power budget and `2.0` morale/hr default dorm recovery) and lets you configure any other facility counts, room levels, and Power budget:

- **GUI:** Defaults to **Full Base — 3×12h Cyclic (Default)** on **2-5-2 Max Right**. Use the **Schedule** dropdown to switch between **Full Base — 3×12h Cyclic (Default)**, **Full Base — 3×8h Cyclic (24h)**, **Full Base — 2-Shift Rotation**, and **TP + Factory Only — 2-Shift**, or open **Configure Base...** to adjust production rooms, Power Plants, Dormitory levels (`Lv.1`–`Lv.5`), right-side rooms, **Reset to 2-5-2 Max Right**, and the optional **Auto-optimize Gold/EXP Factory Split** toggle with a live Power budget indicator.
- **CLI:** Defaults to `--scope full_base --schedule 3x12h` (or `--schedule 2shift` when using `--scope tp_factory`) on `252_max_right` (`config/base_config.json`). Override rooms via `--tp-levels`, `--gold-levels`, `--exp-levels`, `--power-levels`, `--dorm-levels`, `--office-level`, `--reception-level`, `--workshop-level`, and `--training-level`.

## Quick Start — Desktop GUI (Windows Executable & Cross-Platform Python)

1. **Windows:** Download **`SimplexIsland.exe`** from the **[Latest Release](https://github.com/tsfaen/Arknights-Simplex-Island/releases/latest)** and double-click to launch (Windows-only standalone executable — no Python install needed). **macOS / Linux / from source:** Clone the repo, install dependencies (`pip install -r requirements.txt`), and run `python gui_app.py`.
2. Paste your public **Krooster profile link** (e.g. `https://krooster.com/u/<username>`, or just your Krooster username) — or browse to a local `.csv`/`.json` roster file. Once fetched or imported, it is automatically saved in the **Saved Profile** dropdown (`profiles/`, git-ignored) so future runs work offline without re-fetching Krooster; click **Sync from Krooster** to refresh your saved profile after promoting operators.
3. Choose **Schedule** (`Full Base — 3×12h Cyclic (Default)`, `Full Base — 3×8h Cyclic (24h)`, `Full Base — 2-Shift Rotation`, or `TP + Factory Only — 2-Shift`), **Focus** (`1:1 Parity (Default)`, `Prioritize LMD / Gold`, or `Prioritize EXP`), **Value Drones** (on by default for Full Base), and **Dorm Recovery** — or click **Configure Base...** to customize facility levels, reset to **2-5-2 Max Right**, or enable **Auto-optimize Gold/EXP Factory Split** (note: enabling Auto Split substantially increases optimization runtime) — then click **Optimize** to view KPI cards, per-shift station tabs in in-game order (`Control Center, Reception Room, Factories, Trading Posts, Power Plants, HR Office, and Dormitories`), and a copyable report.
4. **Dormitory Highlights:** When active, operators stationed in Dormitories for base-wide buffs are highlighted in **orange** (`Pinned Token Holder`) so you know to keep them stationed in the Dorms. All other Dormitory rows (`Resting (Auto-assign OK)`) can be handled with the in-game auto-rest button.

To rebuild the Windows executable (`SimplexIsland.exe`) from source (Windows PowerShell):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_exe.ps1
```

## Command-Line & Source Usage (Cross-Platform, Python 3.12+)

```powershell
# Install Python dependencies (Windows / macOS / Linux)
pip install -r requirements.txt

# One-command fetch from public Krooster URL + convert + optimize (Full Base 3x12h cyclic)
python optimize_base.py --krooster-url https://krooster.com/u/<username>

# Explicit cyclic 3-shift schedules (exact 20-slot Dormitory cap + 10-cycle morale verification)
python optimize_base.py --roster config/my_roster.csv --schedule 3x12h
python optimize_base.py --roster config/my_roster.csv --schedule 3x8h

# Trading Post + Factory only scope (defaults to 2-shift)
python optimize_base.py --roster config/my_roster.csv --scope tp_factory

# Custom 2-4-3 All Max layout with Lv.5 Dorms (3.5 morale/hr auto-derived from --dorm-levels)
python optimize_base.py --roster config/my_roster.csv --tp-levels 3,3 --gold-levels 3,3 --exp-levels 3,3 --power-levels 3,3,3 --dorm-levels 5,5,5,5 --schedule 3x12h

# Greedy Shift-A-first mode (2-shift) or Production Focus
python optimize_base.py --roster config/my_roster.csv --schedule 2shift --mode greedy_shift_a
python optimize_base.py --roster config/my_roster.csv --focus gold
python optimize_base.py --roster config/my_roster.csv --focus exp

# Drone valuation is enabled by default for full_base; disable it explicitly if desired
python optimize_base.py --roster config/my_roster.csv --no-value-drones

# Automatically search Gold/EXP Factory splits for your configured Factory levels (off by default; substantially slower)
python optimize_base.py --roster config/my_roster.csv --auto-factory-split

# Export JSON schedule
python optimize_base.py --roster config/my_roster.csv --schedule 3x12h --output schedule_3x12h.json

# Run fast test suite (skips opt-in 421-op full-roster benchmarks)
python -m unittest discover -s tests -v

# Run full 421-op benchmark & integration suite (opt-in, cached across configs)
$env:RUN_FULL_BENCHMARKS="1"; python tests/test_full_roster_benchmarks.py
```

## License & Legal Notices

- **Original Code:** Licensed under the **MIT License** — see [LICENSE](LICENSE) (applies strictly to original code, scripts, and config templates; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for license scope and IP boundaries).
- **Third-Party Libraries & Release Binary:** Prebuilt `SimplexIsland.exe` binaries (available on [GitHub Releases](https://github.com/tsfaen/Arknights-Simplex-Island/releases)) bundle Google OR-Tools (`SCIP`, `CBC`, `HiGHS`), NumPy, pandas, Python/Tcl/Tk, and the PyInstaller bootloader under their respective open-source licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Game Assets & IP Disclaimer:** This is an unofficial, non-commercial fan project not affiliated with **Hypergryph Network Technology Co., Ltd.**, **Studio Montagne**, or **Yostar Limited**. *Arknights* game data and character artwork remain the property of their respective copyright holders.
