"""Standalone converter from Krooster JSON exports to the optimizer's roster CSV format."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

from src.roster import load_operator_db

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = PROJECT_ROOT / "data" / "operators_base_skills.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "config" / "my_roster.csv"


def _extract_entries(raw: Any) -> list[tuple[str, dict[str, Any]]]:
    """Normalize Krooster JSON (dict, wrapped dict, or list) into (char_id, data) pairs."""
    if isinstance(raw, dict):
        if "roster" in raw and isinstance(raw["roster"], (dict, list)):
            raw = raw["roster"]
        elif "operators" in raw and isinstance(raw["operators"], (dict, list)):
            raw = raw["operators"]

    if isinstance(raw, dict):
        return [(str(k), v) for k, v in raw.items() if isinstance(v, dict)]

    if isinstance(raw, list):
        pairs: list[tuple[str, dict[str, Any]]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            cid = item.get("op_id") or item.get("char_id") or item.get("id")
            if cid:
                pairs.append((str(cid), item))
        return pairs

    raise ValueError("Unrecognized Krooster JSON structure.")


def fetch_krooster_profile(url: str) -> Any:
    """Fetch a public Krooster profile URL and extract its __NEXT_DATA__ roster JSON."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; SimplexIsland/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        html = resp.read().decode("utf-8")
    m = re.search(r'id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        m = re.search(r"__NEXT_DATA__[^>]*>(.*?)</script>", html, re.S)
    if not m:
        raise ValueError(f"Could not find __NEXT_DATA__ in {url}. Is the profile public?")
    payload = json.loads(m.group(1))
    return payload["props"]["pageProps"]["data"]


def convert_krooster_to_csv(
    krooster_source: Path | str,
    output_csv: Path,
    db_path: Path = DEFAULT_DB,
) -> tuple[int, int]:
    """Convert a Krooster JSON file or profile URL into a roster CSV."""
    db_by_id = load_operator_db(db_path)
    source_str = str(krooster_source)
    if source_str.startswith(("http://", "https://")):
        raw = fetch_krooster_profile(source_str)
    else:
        with Path(krooster_source).open("r", encoding="utf-8-sig") as f:
            raw = json.load(f)

    entries = _extract_entries(raw)
    rows: list[dict[str, Any]] = []
    skipped = 0

    for cid, info in entries:
        if cid not in db_by_id:
            skipped += 1
            continue
        if info.get("owned") is False or info.get("potential") == 0:
            skipped += 1
            continue

        op = db_by_id[cid]
        elite = int(info.get("elite", 0))
        level = int(info.get("level", 1))
        rows.append(
            {
                "name": op["name"],
                "char_id": cid,
                "rarity": op["rarity"],
                "owned": "true",
                "elite": elite,
                "level": level,
            }
        )

    rows.sort(key=lambda r: (-int(r["rarity"]), r["name"]))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "char_id", "rarity", "owned", "elite", "level"]
        )
        writer.writeheader()
        writer.writerows(rows)

    return len(rows), skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a Krooster JSON export or public profile URL into a Simplex Island roster CSV."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to Krooster JSON file OR public profile URL (e.g. https://krooster.com/u/<username>).",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Output roster CSV path."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to operators_base_skills.json.")
    args = parser.parse_args(argv)

    written, skipped = convert_krooster_to_csv(args.input, args.output, args.db)
    print(f"Converted {written} owned operators to {args.output} (skipped {skipped} entries).")
    print(f"Run: python optimize_base.py --roster {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
