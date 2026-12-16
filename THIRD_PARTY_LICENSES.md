# Third-Party Licenses & Intellectual Property Notices

## Scope of MIT License

The MIT License in [LICENSE](LICENSE) applies strictly to the original source code, scripts, and configuration templates authored in this repository (`src/`, `optimize_base.py`, `gui_app.py`, `convert_krooster.py`, `scripts/`, `tests/`, and `config/`).

It does **not** grant any rights to:
1. Copyrighted *Arknights* game data tables, skill descriptions, operator names, or character artwork (`data/`, `assets/closure.png`, `assets/closure.ico`), which remain the intellectual property of Hypergryph Network Technology Co., Ltd. / Studio Montagne / Yostar Limited.
2. Third-party open-source libraries and solver backends redistributed inside `SimplexIsland.exe`, which remain governed by their respective licenses documented below.

---

## 1. *Arknights* Intellectual Property & Fan-Project Disclaimer

This repository is an **unofficial, non-commercial fan project** and is not affiliated with, endorsed by, sponsored by, or otherwise officially connected with **Hypergryph Network Technology Co., Ltd.**, **Studio Montagne**, or **Yostar Limited**.

All *Arknights* game data, operator names, base skill text, and character artwork included in `data/` and `assets/` (`closure.png`, `closure.ico`) are the trademarks and copyrighted property of **Hypergryph / Studio Montagne / Yostar**, included solely for non-commercial community reference and base calculation.

Community sources acknowledged:
- **[Krooster](https://krooster.com)** — Community Arknights operator roster tracker (profile export compatibility).
- **[ArknightsAssets/ArknightsGamedata](https://github.com/ArknightsAssets/ArknightsGamedata)** — Extracted Global/EN game data tables (`data/raw/`).
- **[ArknightsGameResource](https://github.com/yuanyan3060/ArknightsGameResource)** — Closure square avatar icon (`assets/closure.png`).

---

## 2. Open-Source Components Bundled in `SimplexIsland.exe`

The standalone Windows executable (`SimplexIsland.exe`) bundles the Python runtime and the following open-source libraries, redistributed under their respective licenses:

| Component | Version | License | Source / Project |
| :--- | :---: | :--- | :--- |
| **Google OR-Tools** (incl. **SCIP**, **CBC**, **HiGHS** backends) | `9.15.6755` | Apache License 2.0 *(SCIP: Apache-2.0; CBC: EPL-2.0; HiGHS: MIT)* | https://developers.google.com/optimization/ |
| **NumPy** | `2.5.5` | BSD 3-Clause License | https://numpy.org |
| **pandas** | `3.1.2` | BSD 3-Clause License | https://pandas.pydata.org |
| **Protocol Buffers (`protobuf`)** | `6.33.6` | BSD 3-Clause License | https://developers.google.com/protocol-buffers/ |
| **Abseil Python (`absl-py`)** | `2.5.1` | Apache License 2.0 | https://github.com/abseil/abseil-py |
| **immutabledict** | `4.3.1` | MIT License | https://github.com/corenting/immutabledict |
| **python-dateutil** | `4.0.0` | Dual Apache-2.0 / BSD 3-Clause | https://github.com/dateutil/dateutil |
| **tzdata** | `2026.6` | Apache License 2.0 | https://github.com/python/tzdata |
| **Python & Tcl/Tk** | `3.12.10` / `8.6` | PSF License Version 2 & Tcl/Tk License | https://www.python.org |
| **PyInstaller Bootloader** | `6.22.3` | GPL-2.0-or-later with Bootloader Exception | https://pyinstaller.org |

*(Note on PyInstaller: PyInstaller's Bootloader Exception explicitly permits bundling and distributing standalone executables under any license, including MIT, without triggering GPL copyleft on the application code.)*

---

## 3. Required License Notices

### Apache License 2.0 Summary Notice
For components licensed under the **Apache License, Version 2.0** (Google OR-Tools, SCIP, Abseil Python, python-dateutil, tzdata):
- Licensed under the Apache License, Version 2.0 (the "License"); you may not use those files except in compliance with the License. You may obtain a copy of the License at `https://www.apache.org/licenses/LICENSE-2.0`.
- Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an **"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND**, either express or implied. See the License for the specific language governing permissions and limitations under the License.

### BSD 3-Clause Disclaimer
For components licensed under the **3-Clause BSD License** (NumPy, pandas, Protocol Buffers, python-dateutil):
- Redistribution and use in source and binary forms, with or without modification, are permitted provided that copyright notices, this list of conditions, and the following disclaimer are retained.
- THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
