"""
config_loader.py
----------------
Reads a dataset YAML config file and exposes it as a typed dictionary
to every module in the RAG backend.

Usage
-----
    from rag_engine.config_loader import get_config, load_config

    # At startup (called once by main.py):
    load_config("config/realestate.yaml")

    # Anywhere in the codebase:
    cfg = get_config()
    collection = cfg["collection_name"]
    port       = cfg["port"]
"""

import yaml
from pathlib import Path
from typing import Any

# ── Module-level singleton ────────────────────────────────────────────────────
_config: dict[str, Any] = {}
_loaded: bool = False


# ── Required top-level keys ───────────────────────────────────────────────────
REQUIRED_KEYS = {
    "dataset_name",
    "collection_name",
    "port",
    "dataset_file",
    "filterable_fields",
    "agent",
    "n8n_webhook_url",
}


def load_config(config_path: str) -> dict[str, Any]:
    """
    Load a YAML config file and store it as the global config singleton.

    Parameters
    ----------
    config_path : Path to the .yaml config file.

    Returns
    -------
    The loaded config dict.

    Raises
    ------
    FileNotFoundError  if the config file does not exist.
    ValueError         if required keys are missing.
    """
    global _config, _loaded

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config file must be a YAML mapping: {config_path}")

    # ── Validate required keys ────────────────────────────────────────────────
    missing = REQUIRED_KEYS - set(raw.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # ── Apply defaults for optional keys ─────────────────────────────────────
    raw.setdefault("currency",       {"symbol": "$", "code": "USD"})
    raw.setdefault("budget_map",     {"cheap": 200000, "affordable": 250000})
    raw.setdefault("filter_keywords", {
        "price_ceiling": ["under", "below", "less than"],
        "price_floor":   ["over",  "above", "more than"],
    })
    raw.setdefault("price_insight_triggers", [
        "average price", "price analysis", "market analysis",
        "is it expensive", "price trends", "price breakdown",
        "cost analysis", "average home", "market price",
    ])
    raw.setdefault("actions",        [])
    raw.setdefault("known_values",   {})
    raw.setdefault("chat_phrases",   {})

    # ── Normalise filterable_fields ───────────────────────────────────────────
    # Ensure each field has: name (str), type (str), optional label (str)
    for field in raw.get("filterable_fields", []):
        field.setdefault("label", field["name"].replace("_", " ").title())
        field.setdefault("filterable", True)

    _config = raw
    _loaded = True

    print(f"[Config] Loaded '{raw['dataset_name']}' "
          f"(collection={raw['collection_name']}, port={raw['port']})")

    return _config


def get_config() -> dict[str, Any]:
    """
    Return the currently loaded config.
    Raises RuntimeError if load_config() has not been called yet.
    """
    if not _loaded:
        raise RuntimeError(
            "Config not loaded. Call load_config(path) before get_config()."
        )
    return _config


def is_loaded() -> bool:
    """True if a config has been successfully loaded."""
    return _loaded


# ── Convenience accessors ─────────────────────────────────────────────────────

def get_collection_name() -> str:
    return get_config()["collection_name"]

def get_port() -> int:
    return int(get_config()["port"])

def get_dataset_file() -> str:
    return get_config()["dataset_file"]

def get_n8n_webhook_url() -> str:
    return get_config()["n8n_webhook_url"]

def get_filterable_fields() -> list[dict]:
    """Return list of {name, type, label, filterable} dicts."""
    return get_config().get("filterable_fields", [])

def get_filterable_field_names() -> list[str]:
    """Return just the field names that are marked filterable."""
    return [f["name"] for f in get_filterable_fields() if f.get("filterable", True)]

def get_field_type(field_name: str) -> str:
    """Return the type string for a given field name ('str', 'float', 'int')."""
    for f in get_filterable_fields():
        if f["name"] == field_name:
            return f.get("type", "str")
    return "str"

def get_agent_config() -> dict:
    return get_config().get("agent", {})

def get_domain_prompt() -> str:
    return get_agent_config().get("domain_prompt", "You are a helpful assistant.")

def get_answer_style() -> str:
    return get_agent_config().get("answer_style", "Be concise and helpful.")

def get_budget_map() -> dict[str, int]:
    return get_config().get("budget_map", {})

def get_price_insight_triggers() -> set[str]:
    return set(get_config().get("price_insight_triggers", []))

def get_known_cities() -> set[str]:
    return set(get_config().get("known_values", {}).get("cities", []))

def get_currency_symbol() -> str:
    return get_config().get("currency", {}).get("symbol", "$")

def get_actions() -> list[dict]:
    """Return list of {name, label, icon} action dicts."""
    return get_config().get("actions", [])


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "config/realestate.yaml"
    cfg  = load_config(path)

    print(f"\nDataset       : {cfg['dataset_name']}")
    print(f"Collection    : {cfg['collection_name']}")
    print(f"Port          : {cfg['port']}")
    print(f"Dataset file  : {cfg['dataset_file']}")
    print(f"n8n webhook   : {cfg['n8n_webhook_url']}")
    print(f"Currency      : {get_currency_symbol()}")
    print(f"\nFilterable fields:")
    for f in get_filterable_fields():
        print(f"  {f['name']:15s}  type={f['type']:6s}  label={f['label']}")
    print(f"\nBudget map    : {get_budget_map()}")
    print(f"Cities known  : {len(get_known_cities())} cities")
    print(f"Actions       : {[a['name'] for a in get_actions()]}")
    print(f"\nDomain prompt (first 100 chars):")
    print(f"  {get_domain_prompt()[:100]}...")