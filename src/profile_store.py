"""Local profile index for caching Krooster and roster CSVs offline."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def sanitize_slug(name: str) -> str:
    """Convert an arbitrary profile name into a safe filesystem stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("._")
    return cleaned or "profile"


def derive_profile_name(source: str) -> str:
    """Derive a human-readable profile name from a Krooster URL, username, or file path."""
    text = source.strip().rstrip("/")
    if not text:
        return "profile"

    lower = text.lower()
    if lower.startswith(("http://", "https://")):
        parsed = urlparse(text)
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            return parts[-1]
        return parsed.netloc or "profile"

    if lower.startswith(("krooster.com/", "www.krooster.com/")):
        parts = [p for p in text.split("/") if p]
        if parts:
            return parts[-1]

    if "/" in text or "\\" in text or "." in text:
        return Path(text).stem or "profile"

    return text


def _normalize_source_key(source: str) -> str:
    return source.strip().rstrip("/").lower()


class ProfileStore:
    """Manages profiles/index.json and cached roster CSV files next to the app."""

    def __init__(self, profiles_dir: Path) -> None:
        self.profiles_dir = Path(profiles_dir)
        self.index_path = self.profiles_dir / "index.json"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"last_profile": None, "profiles": {}}
        try:
            with self.index_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {"last_profile": None, "profiles": {}}
            profiles = data.get("profiles")
            if not isinstance(profiles, dict):
                profiles = {}
            return {
                "last_profile": data.get("last_profile"),
                "profiles": profiles,
            }
        except (OSError, json.JSONDecodeError):
            return {"last_profile": None, "profiles": {}}

    def _write_index(self, data: dict[str, Any]) -> None:
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_csv_path(self, entry: dict[str, Any]) -> Path:
        return self.profiles_dir / str(entry["csv_file"])

    def list_profiles(self) -> list[dict[str, Any]]:
        """Return valid saved profiles sorted by most recently updated, then name."""
        data = self._load_index()
        entries: list[dict[str, Any]] = []
        for entry in data["profiles"].values():
            if not isinstance(entry, dict) or not entry.get("csv_file"):
                continue
            if self.get_csv_path(entry).exists():
                entries.append(dict(entry))
        entries.sort(key=lambda e: (str(e.get("updated_at", "")), str(e.get("name", "")).lower()), reverse=True)
        return entries

    def get_profile(self, name: str) -> dict[str, Any] | None:
        """Case-insensitive lookup by profile name (only if its cached CSV exists)."""
        target = name.strip().lower()
        if not target:
            return None
        data = self._load_index()
        for key, entry in data["profiles"].items():
            if key.lower() == target and isinstance(entry, dict) and entry.get("csv_file"):
                if self.get_csv_path(entry).exists():
                    return dict(entry)
        return None

    def find_by_source(self, source: str) -> dict[str, Any] | None:
        """Find a saved profile matching the normalized source URL/path."""
        target = _normalize_source_key(source)
        if not target:
            return None
        data = self._load_index()
        for entry in data["profiles"].values():
            if not isinstance(entry, dict) or not entry.get("csv_file"):
                continue
            if _normalize_source_key(str(entry.get("source", ""))) == target:
                if self.get_csv_path(entry).exists():
                    return dict(entry)
        return None

    def get_last_profile(self) -> dict[str, Any] | None:
        """Return the last active profile if it still exists on disk."""
        data = self._load_index()
        last_name = data.get("last_profile")
        if not last_name:
            return None
        return self.get_profile(str(last_name))

    def save_profile(
        self,
        name: str,
        source: str,
        csv_source_path: Path,
        operator_count: int,
    ) -> dict[str, Any]:
        """Save or update a cached profile CSV and record metadata in index.json."""
        clean_name = name.strip() or derive_profile_name(source)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

        data = self._load_index()
        # Preserve canonical key if overwriting an existing profile with different casing
        existing_key = next(
            (k for k in data["profiles"] if k.lower() == clean_name.lower()),
            None,
        )
        canonical_name = existing_key or clean_name
        csv_filename = f"{sanitize_slug(canonical_name)}.csv"
        dest_path = self.profiles_dir / csv_filename

        src_resolved = Path(csv_source_path).resolve()
        dst_resolved = dest_path.resolve()
        if src_resolved != dst_resolved:
            shutil.copy2(src_resolved, dst_resolved)

        entry = {
            "name": canonical_name,
            "source": source.strip(),
            "csv_file": csv_filename,
            "operator_count": int(operator_count),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        data["profiles"][canonical_name] = entry
        data["last_profile"] = canonical_name
        self._write_index(data)
        return dict(entry)

    def set_last_profile(self, name: str | None) -> None:
        """Update last_profile in index.json."""
        data = self._load_index()
        data["last_profile"] = name
        self._write_index(data)

    def delete_profile(self, name: str) -> bool:
        """Remove a saved profile from index.json and delete its cached CSV file."""
        target = name.strip().lower()
        if not target:
            return False
        data = self._load_index()
        match_key = next((k for k in data["profiles"] if k.lower() == target), None)
        if match_key is None:
            return False

        entry = data["profiles"].pop(match_key)
        if isinstance(entry, dict) and entry.get("csv_file"):
            csv_path = self.get_csv_path(entry)
            if csv_path.exists():
                try:
                    csv_path.unlink()
                except OSError:
                    pass

        if str(data.get("last_profile", "")).lower() == target:
            remaining = [
                k for k, v in data["profiles"].items()
                if isinstance(v, dict) and v.get("csv_file") and self.get_csv_path(v).exists()
            ]
            data["last_profile"] = remaining[0] if remaining else None

        self._write_index(data)
        return True
