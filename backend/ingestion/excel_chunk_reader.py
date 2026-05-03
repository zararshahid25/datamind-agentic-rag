"""
excel_chunk_reader.py
---------------------
Generic Excel ingestion for any tabular dataset.

Reads filterable field names and types from the loaded config
(via config_loader) instead of hardcoding them per dataset.

Works identically to the original for real estate data.
Works automatically for any new dataset described in a config YAML.

Output format:
    [
        {
            "text":     "field1: value | field2: value | ...",
            "metadata": {"row_index": 0, "source_file": "...", ...}
        },
        ...
    ]
"""

import pandas as pd
from pathlib import Path

# ── Config integration ────────────────────────────────────────────────────────
# Import gracefully — if config not loaded yet, fall back to defaults
try:
    from rag_engine.config_loader import get_config, is_loaded, get_filterable_fields
    _HAS_CONFIG = True
except ImportError:
    _HAS_CONFIG = False


# ── NaN-safe type coercions ───────────────────────────────────────────────────

def _safe_str(val) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()

def _safe_float(val) -> float:
    try:
        if pd.isna(val):
            return 0.0
    except (TypeError, ValueError):
        pass
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0

def _safe_int(val) -> int:
    try:
        if pd.isna(val):
            return 0
    except (TypeError, ValueError):
        pass
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


# ── Column validation ─────────────────────────────────────────────────────────

def is_valid_column(col_name) -> bool:
    """Return True only if the column name is a non-empty, non-numeric string."""
    if not isinstance(col_name, str):
        return False
    stripped = col_name.strip()
    if not stripped:
        return False
    if stripped.lstrip("-").replace(".", "", 1).isdigit():
        return False
    return True


# ── Row → text chunk ──────────────────────────────────────────────────────────

def row_to_text(row: pd.Series, valid_columns: list[str]) -> str:
    """
    Convert a single DataFrame row into a pipe-separated text chunk.
    Only includes columns with non-null, non-empty values.

    Example output:
        price: 450000 | bed: 3 | bath: 2 | city: Chicago | state: Illinois
    """
    parts = []
    for col in valid_columns:
        value = row[col]
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        str_value = str(value).strip()
        if not str_value:
            continue
        parts.append(f"{col}: {str_value}")
    return " | ".join(parts)


# ── Build metadata dict for a row ─────────────────────────────────────────────

def _build_metadata(
    row: pd.Series,
    abs_idx: int,
    source_file: str,
    sheet_name,
    batch_num: int,
    filterable_fields: list[dict],
) -> dict:
    """
    Build the metadata dict for a single row.

    Always includes: row_index, source_file, sheet, batch.
    Additionally adds any column listed in filterable_fields (from config),
    with proper type coercion and NaN safety.

    Works for any dataset — field names and types come from config.
    """
    metadata = {
        "row_index":   int(abs_idx),
        "source_file": source_file,
        "sheet":       sheet_name,
        "batch":       batch_num,
    }

    for field in filterable_fields:
        name  = field["name"]
        ftype = field.get("type", "str")

        # Skip if column doesn't exist in this dataset
        if name not in row.index:
            continue

        val = row[name]

        # Skip NaN values, but store 0 for numeric fields
        try:
            if pd.isna(val):
                # Store 0 for numeric fields, skip for string fields
                if ftype in ("float", "int"):
                    metadata[name] = 0.0 if ftype == "float" else 0
                continue
        except (TypeError, ValueError):
            pass

        # Type-safe coercion
        try:
            if ftype == "float":
                metadata[name] = _safe_float(val)
            elif ftype == "int":
                metadata[name] = _safe_int(val)
            else:
                # str — skip empty strings
                coerced = _safe_str(val)
                if coerced:
                    metadata[name] = coerced
        except Exception:
            pass   # If coercion fails, skip this field silently

    return metadata


# ── Main ingestion function ───────────────────────────────────────────────────

def load_and_chunk_excel(
    file_path: str,
    batch_size: int = 1000,
    sheet_name: int | str = 0,
    filterable_fields: list[dict] | None = None,
) -> list[dict]:
    """
    Read an Excel file and convert every row into a structured text chunk.

    Parameters
    ----------
    file_path          : Path to the .xlsx / .xls file.
    batch_size         : Rows processed per batch (for progress logging).
    sheet_name         : Sheet to read (default: first sheet).
    filterable_fields  : List of {name, type} dicts describing metadata fields.
                         If None, reads from config_loader if available,
                         otherwise uses empty list (text-only chunks).

    Returns
    -------
    List of dicts: [{"text": "...", "metadata": {...}}, ...]
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # ── Resolve filterable_fields ─────────────────────────────────────────────
    if filterable_fields is None:
        if _HAS_CONFIG and is_loaded():
            filterable_fields = get_filterable_fields()
            print(f"[Ingestion] Using filterable fields from config: "
                  f"{[f['name'] for f in filterable_fields]}")
        else:
            filterable_fields = []
            print("[Ingestion] No config loaded — producing text chunks only (no metadata filters).")

    # ── Read file (CSV or Excel) ──────────────────────────────────────────────
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, dtype=object, encoding="utf-8", on_bad_lines="skip")
        print("[Ingestion] Detected CSV format.")
    else:
        df = pd.read_excel(path, sheet_name=sheet_name, dtype=object)
    total_rows = len(df)
    print(f"[Ingestion] Loaded '{path.name}': {total_rows:,} rows x {len(df.columns)} columns")

    # ── Drop invalid columns ──────────────────────────────────────────────────
    valid_columns = [col for col in df.columns if is_valid_column(col)]
    dropped = set(df.columns) - set(valid_columns)
    if dropped:
        print(f"[Ingestion] Dropped {len(dropped)} invalid column(s): {dropped}")
    df = df[valid_columns]

    # ── Process in batches ────────────────────────────────────────────────────
    chunks: list[dict] = []
    num_batches = (total_rows + batch_size - 1) // batch_size

    for batch_num in range(num_batches):
        start = batch_num * batch_size
        end   = min(start + batch_size, total_rows)
        batch_df = df.iloc[start:end]

        for abs_idx, row in batch_df.iterrows():
            text = row_to_text(row, valid_columns)

            # Skip completely empty rows
            if not text:
                continue

            metadata = _build_metadata(
                row             = row,
                abs_idx         = abs_idx,
                source_file     = path.name,
                sheet_name      = sheet_name,
                batch_num       = batch_num,
                filterable_fields = filterable_fields,
            )

            chunks.append({"text": text, "metadata": metadata})

        print(f"[Ingestion]   Batch {batch_num + 1}/{num_batches}: "
              f"rows {start}–{end - 1} processed")

    print(f"\n[Ingestion] Done. {len(chunks):,} non-empty chunks from {total_rows:,} rows.")
    return chunks


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    # Try loading config first
    try:
        from rag_engine.config_loader import load_config, get_dataset_file
        load_config("config/realestate.yaml")
        file_path = get_dataset_file()
    except Exception:
        file_path = "datasets/real_estate_100k.xlsx"

    results = load_and_chunk_excel(file_path=file_path, batch_size=5000)

    print("\n--- Preview (first 3 chunks) ---")
    for chunk in results[:3]:
        print(json.dumps(chunk, indent=2, ensure_ascii=False))