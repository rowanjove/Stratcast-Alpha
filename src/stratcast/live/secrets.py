"""Local encrypted-free-of-git API key store for optional live intelligence providers."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

_ENV_MAP: dict[str, str] = {
    "pandascore": "STRATCAST_PANDASCORE_KEY",
    "cs2_api": "STRATCAST_CS2API_KEY",
    "grid_open_access": "STRATCAST_GRID_KEY",
    "valve_vrs": "GITHUB_TOKEN",
    "valve_rules": "GITHUB_TOKEN",
}

_LOCK = threading.Lock()


class ProviderSecretStore:
    """Stores user-configured third-party API keys strictly under gitignored `data/runtime/`."""

    def __init__(self, path: Path | str = Path("data/runtime/provider_keys.local.json")) -> None:
        self.path = Path(path)

    def _read_file(self) -> dict[str, str]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v.strip()}
        except Exception:
            return {}
        return {}

    def _write_file(self, data: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def get_key(self, source_id: str) -> str | None:
        """Return raw key for internal adapter HTTP calls only (never log or return to UI)."""
        with _LOCK:
            stored = self._read_file().get(source_id)
        if stored:
            return stored.strip()
        env_name = _ENV_MAP.get(source_id)
        if env_name:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return None

    def set_key(self, source_id: str, api_key: str | None) -> dict[str, object]:
        """Set or remove an API key safely."""
        with _LOCK:
            data = self._read_file()
            cleaned = (api_key or "").strip()
            if cleaned:
                data[source_id] = cleaned
            else:
                data.pop(source_id, None)
            self._write_file(data)
        return self.get_masked_status(source_id)

    def get_masked_status(self, source_id: str) -> dict[str, object]:
        """Return safe non-secret key status for API / UI display."""
        with _LOCK:
            stored = self._read_file().get(source_id)
        env_name = _ENV_MAP.get(source_id)
        env_val = os.environ.get(env_name, "").strip() if env_name else ""
        val = stored or env_val
        if not val:
            return {
                "configured": False,
                "origin": "none",
                "masked": None,
                "env_var": env_name,
            }
        tail = val[-4:] if len(val) >= 6 else "••"
        return {
            "configured": True,
            "origin": "local_config" if stored else "environment",
            "masked": f"••••••{tail}",
            "env_var": env_name,
        }
