"""
main.py
-------
Generic entry point for the RAG backend.
Reads a YAML config file and starts the FastAPI server on the configured port.

Usage
-----
    # Real estate (port 8000)
    python main.py --config config/realestate.yaml

    # E-commerce (port 8001)
    python main.py --config config/ecommerce.yaml

    # arXiv papers (port 8002)
    python main.py --config config/arxiv.yaml

    # With custom host
    python main.py --config config/realestate.yaml --host 0.0.0.0

Environment
-----------
    $env:GROK_API_KEY = "gsk_your-key-here"   (PowerShell)
    export GROK_API_KEY="gsk_your-key-here"    (bash)
"""

import argparse
import sys
from pathlib import Path

# ── Parse arguments FIRST (before importing api, which initialises everything) ──
parser = argparse.ArgumentParser(
    description="EstateAI Generic RAG Backend",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
Examples:
  python main.py --config config/realestate.yaml
  python main.py --config config/ecommerce.yaml --reload
  python main.py --config config/arxiv.yaml --host 0.0.0.0 --port 8002
    """
)
parser.add_argument(
    "--config", required=True,
    help="Path to YAML config file (e.g. config/realestate.yaml)"
)
parser.add_argument(
    "--host", default="127.0.0.1",
    help="Host to bind (default: 127.0.0.1)"
)
parser.add_argument(
    "--port", type=int, default=None,
    help="Override port from config (default: use config port)"
)
parser.add_argument(
    "--reload", action="store_true",
    help="Enable uvicorn auto-reload (development only)"
)
args = parser.parse_args()

# ── Load config BEFORE importing api.py ──────────────────────────────────────
# api.py initialises SearchEngine and RealEstateAgent at import time,
# so config must be loaded first.
config_path = Path(args.config)
if not config_path.exists():
    print(f"[main] ERROR: Config file not found: {config_path}")
    sys.exit(1)

from rag_engine.config_loader import load_config, get_port
cfg  = load_config(str(config_path))
port = args.port if args.port else get_port()

# ── Now safe to import api ────────────────────────────────────────────────────
import api   # noqa: E402  (import after config is loaded)

print(f"\n[main] Starting '{cfg['dataset_name']}' backend")
print(f"[main] Collection : {cfg['collection_name']}")
print(f"[main] Port       : {port}")
print(f"[main] Config     : {config_path}")
print(f"[main] n8n        : {cfg['n8n_webhook_url']}\n")

# ── Start server ──────────────────────────────────────────────────────────────
import uvicorn
uvicorn.run(
    "api:app",
    host    = args.host,
    port    = port,
    reload  = args.reload,
)