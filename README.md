# Arknights Simplex Island

An exact combinatorial optimization tool and desktop application (prebuilt Windows executable + cross-platform Python GUI/CLI) for Arknights RIIC Base two-shift scheduling, built on **Google OR-Tools** and defaulting to a **2-5-2 Max Right** base layout with full custom facility configuration (`Lv.1`–`Lv.3` Trading Posts and Factories).

> [!NOTE]
> **Current Scope:** **Simplex Island** currently models and optimizes **only Trading Posts and Factories**, ignoring the Control Center, Power Plants, Dormitories (beyond the configured morale recovery rate), Workshop, Reception Room, Office, Training Room, and external facility buffs. Expanding coverage to the rest of the base is planned for the future.

## How the Optimizer Works

Instead of relying on greedy slot-by-slot picks or local swap heuristics (which can get trapped when multi-operator synergy blocks or Shift A vs. Shift B tradeoffs span multiple rooms), the optimizer models two-shift base scheduling as an **exact Set-Packing Mixed-Integer Linear Program (MILP)** and solves Shift A and Shift B **jointly** to provable optimality.

1. **Set-Packing MILP Formulation (`OR-Tools` — `SCIP` / `CBC` / `HiGHS`):**
   - Each feasible 1-, 2-, or 3-operator room team $t$ in shift $s \in \{A, B\}$ and facility template $r$ is represented by a binary decision variable $x_{s,r,t} \in \{0,1\}$, subject to $\sum_t x_{s,r,t} = k_r$ (filling all $k_r$ rooms of template $r$) and $\sum_{s,r,t \ni i} x_{s,r,t} \le 1$ (each operator $i$ works at most one station across Shift A and Shift B).
   - Because Set-Packing models have a tight linear-programming relaxation, LP-based Branch-and-Cut solvers (`SCIP`, falling back to `CBC` or `HiGHS` via `ortools.linear_solver`) prove global optimality across both shifts in ~1 second for a typical roster.
2. **Linearizing the Two-Shift Rotation Cycle:**
   - Shift A runs until the first stationed operator reaches fatigue ($T_A = \min_{i \in A} \frac{24.0}{d_i}$), and Shift B runs until every Shift A operator recovers full morale in the dormitories ($T_B = \frac{24.0}{R_{\text{dorm}}}$).
   - Because $T_A$ appears in both the numerator and denominator of the cycle-averaged output $\frac{T_A V_A + T_B V_B}{T_A + T_B}$, the raw objective is nonlinear. Conditioning on each discrete attainable Shift A bottleneck drain cap $d_{\text{cap}}$ fixes $T_A$, $T_B$, and the cycle weights $w_A = \frac{T_A}{T_A+T_B}$ and $w_B = \frac{T_B}{T_A+T_B}$ as constants, reducing each subproblem to an exact linear MILP with Shift B sustainability constraints ($`d_j T_B \le \min(24.0, R_{\text{dorm}} T_A)`$) and exact duration integration for time-varying ramp/decay skills (`Ceobe`, `Aroma`, `Totter`, `Waai Fu`).
3. **Symmetry Breaking, Cross-Room Synergies & Gold Balance:**
   - **Symmetry Breaking:** Identical facilities of the same type, product, and level (e.g., two Lv.3 Trading Posts, two Lv.2 Pure Gold factories, or two Lv.3 EXP factories) are grouped into single templates (`sum == k_r`), eliminating redundant symmetric room swaps.
   - **Cross-Room Linear Indicators:** Cross-facility buffs (`Gummy` in TP → `Zima the Raging Tide` in EXP Factory, `Order Flow Visualization` Pure Gold Lines, `Vigil`, `Ines`/`W`, `Ulpianus`) are enforced with linear boolean indicator constraints.
   - **Balanced Pure Gold Mode:** Under `--gold-mode balanced`, the objective directly maximizes `Actual_LMD_Sold + EXP` (plus a `0.05` tiebreaker on surplus Gold bars) via piecewise-linear constraints so Pure Gold is not double-counted when Trading Posts consume more Gold than Factories produce.

### Why MILP Beats Common Alternatives Here

- **vs. Greedy Room-by-Room / Shift-A-First Heuristics:** Filling rooms greedily ignores how assigning one versatile operator can break a high-value synergy combo in another station or starve Shift B. Solving Shift A and Shift B in one joint model captures every cross-room and cross-shift tradeoff at once.
- **vs. Local Search / 1-Opt Swaps:** Single-operator swaps get trapped in local optima whenever moving a 2- or 3-operator synergy group (`Vermeil + Cuora + Beanstalk`, `Texas + Lappland`, `Bubble + Vulcan`) would temporarily break the synergy on an intermediate step.
- **vs. Constraint-Programming / SAT Solvers (e.g., CP-SAT):** While SAT-based solvers excel at complex temporal or disjunctive scheduling, dense Set-Packing problems with continuous-valued objectives have an exceptionally tight linear-programming relaxation — allowing LP-based Branch-and-Cut MILP solvers (`SCIP`, `CBC`, `HiGHS`) to prove global optimality orders of magnitude faster.

## Krooster Integration & Credits

This tool integrates directly with **[Krooster](https://krooster.com)**, a community Arknights operator collection and promotion tracker:

1. Maintain your owned operators and Elite/Level promotions on **[krooster.com](https://krooster.com)** and make sure your profile is set to **public**.
2. Paste your public profile URL (e.g. `https://krooster.com/u/<username>`, or just your Krooster username) into **`SimplexIsland.exe`** or pass `--krooster-url` on the command line.
3. The built-in converter (`convert_krooster.py`) fetches your public profile's embedded roster payload (`__NEXT_DATA__`), filters to owned operators, maps each `char_id` to its exact English name and unlocked base skills at your current Elite/Level, and writes `config/my_roster.csv` (automatically git-ignored).
4. **Offline Exports:** If you prefer working offline, `convert_krooster.py` and the GUI also accept local Krooster JSON exports as well as manual `.csv`/`.json` roster files.

**Data & Asset Credits:**
- **[Krooster](https://krooster.com)** — Community Arknights roster tracker and profile format.
- **[ArknightsAssets/ArknightsGamedata](https://github.com/ArknightsAssets/ArknightsGamedata)** — Official Global/EN game data tables (`building_data.json`, `character_table.json`, `item_table.json`).
- **[ArknightsGameResource](https://github.com/yuanyan3060/ArknightsGameResource)** — Closure square avatar icon used for `SimplexIsland.exe`.

## Configurable Base Layouts & Rotation Rules

**Simplex Island** defaults to the standard **2-5-2 Max Right** layout (`TP [3, 3]`, `Gold [2, 2, 1]`, `EXP [3, 3]`, 17 operator slots per shift — using exact `540/540` Power alongside maxed Lv.3 Workshop/Reception/Office/Training and 4× Lv.1 Dormitories @ `2.0` morale/hr) and lets you configure any other Trading Post, Gold Factory, and EXP Factory counts and individual room levels (`Lv.1`, `Lv.2`, `Lv.3`):

- **GUI:** Defaults to **2-5-2 Max Right (Default)**. Select **Configure...** from **Base Layout** (or click **Configure Base...**) to customize room counts and levels.
- **CLI:** Defaults to `252_max_right` (`config/base_config.json`). Pass explicit comma-separated levels via `--tp-levels`, `--gold-levels`, and `--exp-levels` (e.g. `--tp-levels 3,3 --gold-levels 3,3 --exp-levels 3,3 --dorm-recovery 3.5` for a 2-4-3 base) to configure a custom base.
- **Default Config (`config/base_config.json`):** Ships with **2-5-2 Max Right** (`tp_1` & `tp_2` Lv.3; Pure Gold Lv.2, Lv.2, Lv.1; 2× EXP Lv.3; `dorm_recovery_per_hour = 2.0`).
- **Scope Exclusions:** Control Center and all other facilities (Power Plants, Dormitories, Workshop, Reception Room, Office, Training Room) are ignored, and external facility buffs are excluded.
- **Two-Shift Rotation Rules:**
  - **Shift A** runs until the first stationed operator in any Trading Post or Factory reaches `0` morale (`24.0` morale drained), at which point all Shift A operators rotate out to the Dormitories.
  - **Shift B** runs until every operator from Shift A recovers full morale (`24.0` morale at `dorm_recovery_per_hour`, configurable in [config/base_config.json](config/base_config.json)), at which point Shift A rotates back in.

## Quick Start — Desktop GUI (Windows Executable & Cross-Platform Python)

1. **Windows:** Double-click **`SimplexIsland.exe`** in the project root (Windows-only standalone executable — no Python install needed). **macOS / Linux / from source:** Install dependencies (`pip install -r requirements.txt`) and run `python gui_app.py`.
2. Paste your public **Krooster profile link** (e.g. `https://krooster.com/u/<username>`, or just your Krooster username) — or browse to a local `.csv`/`.json` roster file.
3. Keep the default **2-5-2 Max Right (Default)** layout or select **Configure...** (**Configure Base...**), choose **Mode**, **Gold Balance**, **Focus** (`Parity (Default)`, `Gold Focus`, or `EXP Focus`), and **Dorm Recovery**, then click **Fetch & Optimize** to view KPI metrics, Shift A & Shift B station tables, and a copyable report.

To rebuild the Windows executable (`SimplexIsland.exe`) from source (Windows PowerShell):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_exe.ps1
```

## Command-Line & Source Usage (Cross-Platform, Python 3.12+)

```powershell
# Install Python dependencies (Windows / macOS / Linux)
pip install -r requirements.txt

# One-command fetch from public Krooster URL + convert + optimize
python optimize_base.py --krooster-url https://krooster.com/u/<username>

# Standalone Krooster converter (accepts profile URL or local JSON export)
python convert_krooster.py https://krooster.com/u/<username> -o config/my_roster.csv

# Run optimizer on an existing CSV/JSON roster
python optimize_base.py --roster config/my_roster.csv

# Custom facility layouts and dorm recovery (e.g. 2-4-3 with Lv.5 dorms, or custom levels)
python optimize_base.py --roster config/my_roster.csv --tp-levels 3,3 --gold-levels 3,3 --exp-levels 3,3 --dorm-recovery 3.5
python optimize_base.py --roster config/my_roster.csv --tp-levels 3,3 --gold-levels 3,2 --exp-levels 3,2

# Greedy Shift-A-first mode, self-sustaining Pure Gold balance mode, or Production Focus
python optimize_base.py --roster config/my_roster.csv --mode greedy_shift_a
python optimize_base.py --roster config/my_roster.csv --gold-mode balanced
python optimize_base.py --roster config/my_roster.csv --focus gold
python optimize_base.py --roster config/my_roster.csv --focus exp

# Run test suite
python -m unittest discover -s tests -v
```

## Workspace Structure

```text
SimplexIsland/
├── SimplexIsland.exe                   # Standalone Windows GUI executable
├── gui_app.py                          # Tkinter desktop GUI application
├── optimize_base.py                    # CLI two-shift base optimizer
├── convert_krooster.py                 # Krooster URL / JSON -> roster CSV converter
├── requirements.txt                    # Python dependencies for running from source
├── LICENSE                             # MIT License (original source code)
├── THIRD_PARTY_LICENSES.md             # Third-party binary licenses & IP notices
├── README.md
├── assets/
│   ├── closure.png                     # Closure square avatar PNG
│   └── closure.ico                     # Multi-resolution Windows executable icon
├── config/
│   ├── base_config.json                # Facility economics, morale & default layout params
│   ├── roster_template.csv             # Blank template (155 Trading/Factory operators)
│   └── roster_sample_all_e2.csv        # Sample roster with all 155 TF operators at max elite
├── src/
│   ├── layout.py                       # Default 2-5-2 Max Right layout & custom facility builder
│   ├── roster.py                       # Roster loader & elite/level skill resolver
│   ├── skills.py                       # Structured Trading/Factory skill catalog & helpers
│   ├── evaluator.py                    # Exact room & two-shift cycle simulator
│   └── optimizer.py                    # Exact OR-Tools MILP (SCIP/CBC/HiGHS) two-shift solver
├── tests/
│   └── test_optimizer.py               # Unit & end-to-end verification tests
├── data/
│   ├── raw/                            # Raw EN game data tables & provenance metadata
│   ├── operators_base_skills.json      # Complete normalized DB of all 418 operators & 899 skill tiers
│   ├── operators.csv                   # 1-row-per-operator summary table
│   ├── operator_base_skills.csv        # Normalized 1-row-per-skill-tier table (all facilities)
│   ├── trading_factory_skills.json     # Filtered JSON subset for TRADING & MANUFACTURE operators
│   ├── trading_factory_skills.csv      # Filtered CSV subset for TRADING & MANUFACTURE skill tiers
│   └── database_summary.json           # Counts & integrity statistics
└── scripts/
    ├── build_database.ps1              # Reproducible PowerShell script to rebuild DB from raw data
    └── build_exe.ps1                   # Reproducible PowerShell script to build SimplexIsland.exe
```

## License & Legal Notices

- **Original Code:** Licensed under the **MIT License** — see [LICENSE](LICENSE) (applies strictly to original code, scripts, and config templates; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for license scope and IP boundaries).
- **Third-Party Libraries & Executable:** `SimplexIsland.exe` bundles Google OR-Tools (`SCIP`, `CBC`, `HiGHS`), NumPy, pandas, Python/Tcl/Tk, and the PyInstaller bootloader under their respective open-source licenses — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Game Assets & IP Disclaimer:** This is an unofficial, non-commercial fan project not affiliated with **Hypergryph Network Technology Co., Ltd.**, **Studio Montagne**, or **Yostar Limited**. *Arknights* game data and character artwork remain the property of their respective copyright holders.
