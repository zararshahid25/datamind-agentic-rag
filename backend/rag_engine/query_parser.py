"""
query_parser.py
---------------
Extracts structured metadata filters from a natural language query.

Reads city list, filter keywords, and budget map from config_loader
instead of hardcoding them. Works identically for real estate, and
automatically adapts for any new dataset described in a config YAML.

For datasets without a "city"-style field, the parser simply
won't extract that filter — it uses only what the config declares.
"""

import re
from typing import Optional

# ── Config integration ────────────────────────────────────────────────────────
try:
    from rag_engine.config_loader import (
        is_loaded,
        get_known_cities,
        get_budget_map,
        get_filterable_fields,
        get_field_type,
        get_config,
    )
    _HAS_CONFIG = True
except ImportError:
    _HAS_CONFIG = False


# ── Fallback values (used when no config is loaded) ───────────────────────────
# These match the original hardcoded values so behaviour is identical
# when running without config (e.g. in tests that import this directly).

_FALLBACK_CITIES = {
    "chicago", "atlanta", "dallas", "houston", "austin", "new york",
    "brooklyn", "bronx", "charlotte", "columbus", "cleveland",
    "milwaukee", "minneapolis", "saint paul", "saint louis",
    "oklahoma city", "omaha", "shreveport", "baton rouge",
    "cape coral", "naples", "springfield", "trenton", "wilmington",
    "durham", "arlington", "miami", "tampa", "orlando",
}

_FALLBACK_BUDGET_MAP = {
    "cheap":       200_000,
    "affordable":  250_000,
    "budget":      200_000,
    "inexpensive": 150_000,
}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_cities() -> set[str]:
    """Return known filterable string values from config.
    For real estate: city names. For arXiv: category codes. For ecommerce: category names.
    Falls back to hardcoded city list if config has nothing."""
    if _HAS_CONFIG and is_loaded():
        cfg = get_config()
        known = cfg.get("known_values", {})

        # Try cities first (real estate)
        cities = known.get("cities", [])
        if cities:
            return {c.lower() for c in cities}

        # Try categories next (arXiv, ecommerce)
        categories = known.get("categories", [])
        if categories:
            return {c.lower() for c in categories}

    return _FALLBACK_CITIES


def _get_budget_map() -> dict[str, int]:
    """Return budget word → price map from config."""
    if _HAS_CONFIG and is_loaded():
        return get_budget_map()
    return _FALLBACK_BUDGET_MAP


def _get_filterable_fields() -> list[dict]:
    """Return filterable field definitions from config."""
    if _HAS_CONFIG and is_loaded():
        return get_filterable_fields()
    # Fallback: real estate defaults
    return [
        {"name": "city",  "type": "str"},
        {"name": "state", "type": "str"},
        {"name": "price", "type": "float"},
        {"name": "bed",   "type": "int"},
        {"name": "bath",  "type": "float"},
    ]


def _find_primary_string_field() -> Optional[str]:
    """
    Find the first string-type filterable field that has known_values
    (e.g. city). Used as the primary location/category filter.
    """
    if not (_HAS_CONFIG and is_loaded()):
        return "city"

    cfg = get_config()
    known = cfg.get("known_values", {})

    for field in get_filterable_fields():
        if field["type"] == "str" and field["name"] in known:
            return field["name"]

    # Fallback: first str field
    for field in get_filterable_fields():
        if field["type"] == "str":
            return field["name"]

    return None


def _find_primary_numeric_field() -> Optional[str]:
    """
    Find the primary numeric filter field (usually price).
    Uses the first float field in the config.
    """
    for field in _get_filterable_fields():
        if field["type"] in ("float", "int") and "price" in field["name"].lower():
            return field["name"]
    for field in _get_filterable_fields():
        if field["type"] in ("float", "int"):
            return field["name"]
    return None


def _find_count_fields() -> list[str]:
    """
    Find integer count fields (bed, bath, year, etc.).
    These use $gte operators.
    """
    return [
        f["name"] for f in _get_filterable_fields()
        if f["type"] == "int" and f["name"] not in ("year",)
    ]


# ── Public API ────────────────────────────────────────────────────────────────

def extract_filters(query: str) -> dict:
    """
    Extract structured metadata filters from a natural language query.

    Returns a dict suitable for passing to ChromaDB as a `where` clause.
    Empty dict means no filters (search all documents).

    Examples
    --------
    extract_filters("3 bedroom house in Chicago under 500000")
    → {"city": "Chicago", "bed": {"$gte": 3}, "price": {"$lt": 500000}}

    extract_filters("cheap electronics under 50000 PKR")
    → {"price": {"$lt": 50000}}   (if no known city list for ecommerce)
    """
    filters: dict = {}
    q = query.lower()

    # ── 1. Apply budget word normalisation ───────────────────────────────────
    budget_map = _get_budget_map()
    for word, threshold in budget_map.items():
        if re.search(rf"\b{word}\b", q):
            # Will be captured as price filter below
            q = re.sub(rf"\b{word}\b", f"under {threshold}", q)

    # ── 2. Detect primary string category (city, category, etc.) ─────────────
    primary_str_field = _find_primary_string_field()
    if primary_str_field:
        known_values = _get_cities()   # works for any string field with known values
        # Build a lookup map: lowercase → original case from config
        if _HAS_CONFIG and is_loaded():
            cfg = get_config()
            known = cfg.get("known_values", {})
            originals = (known.get("cities", []) or
                        known.get("categories", []) or [])
            case_map = {c.lower(): c for c in originals}
        else:
            case_map = {}

        for value in known_values:
            if value in q:
                # Restore original case from config, fall back to title()
                filters[primary_str_field] = case_map.get(value, value.title())
                break

    # ── 3. Detect numeric ceiling (price under X) ─────────────────────────────
    primary_num_field = _find_primary_numeric_field()
    if primary_num_field:
        # Match: "under 500000", "under 500k", "below 1.5m"
        price_match = re.search(
            r"(?:under|below|less than|max|maximum|cheaper than)\s*"
            r"[\$£₨]?\s*(\d[\d,]*\.?\d*)\s*(k|m|lakh|lac)?",
            q
        )
        if price_match:
            val = float(price_match.group(1).replace(",", ""))
            suffix = (price_match.group(2) or "").lower()
            if suffix == "k":
                val *= 1_000
            elif suffix == "m":
                val *= 1_000_000
            elif suffix in ("lakh", "lac"):
                val *= 100_000
            ftype = _get_filterable_fields_map().get(primary_num_field, "float")
            filters[primary_num_field] = {"$lt": int(val) if ftype == "int" else float(val)}

    # ── 4. Detect integer count filters (bed, bath, etc.) ────────────────────
    for field_name in _find_count_fields():
        # Generic pattern: "3 bed", "3 bedroom", "3 bath", "3 bathroom"
        short = field_name.rstrip("s")   # "baths" → "bath"
        pattern = rf"(\d+)\s*{short}(?:room)?s?"
        match = re.search(pattern, q)
        if match:
            filters[field_name] = {"$gte": int(match.group(1))}

    return filters


def _get_filterable_fields_map() -> dict[str, str]:
    """Return {field_name: type} dict."""
    return {f["name"]: f["type"] for f in _get_filterable_fields()}


def normalize_budget_in_query(query: str) -> str:
    """
    Replace vague budget words with numeric thresholds in the query string.
    Used by the agent for query refinement.

    Example: "cheap house in Dallas" → "house under 200000 in Dallas"
    """
    q = query
    for word, threshold in _get_budget_map().items():
        q = re.sub(
            rf"\b{word}\b",
            f"under {threshold}",
            q,
            flags=re.IGNORECASE,
        )
    return q


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Try loading config
    try:
        from rag_engine.config_loader import load_config
        load_config("config/realestate.yaml")
        print("Config loaded: realestate.yaml\n")
    except Exception as e:
        print(f"Config not loaded ({e}) — using fallback values\n")

    test_queries = [
        "3 bedroom house in Chicago under 500000",
        "cheap house in Dallas",
        "affordable 2 bed home in Atlanta",
        "house in Miami under 300000",
        "what is the average price in Houston?",
        "house on the moon",
    ]

    print(f"{'Query':<50}  Filters")
    print("─" * 80)
    for q in test_queries:
        filters = extract_filters(q)
        print(f"{q:<50}  {filters}")