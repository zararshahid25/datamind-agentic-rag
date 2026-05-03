"""
api.py  —  DataMind Generic RAG Backend  v3.0
---------------------------------------------
Endpoints:
    GET  /          health + dataset info
    GET  /info      full dataset metadata
    GET  /search    fast semantic search (no LLM)
    POST /ask       full agent (Groq + memory + tools)
    POST /agent     alias for /ask
    POST /reset     clear conversation memory
    POST /action    generic action — Python-handled OR n8n fallback

Python-handled actions (no n8n needed):
    arXiv:      export_bibtex, paper_summary, find_related
    Ecommerce:  track_price, category_stats, export_order, save_wishlist
    (Real estate actions still go to n8n: analyze_deal, make_offer, book_tour)

Legacy real-estate specific endpoints (backward compatible):
    POST /analyze_deal
    POST /make_offer
    POST /book_tour
"""

from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from typing import Any, Optional
from datetime import datetime, timezone
import httpx, re, json, hashlib, os

from fastapi.middleware.cors import CORSMiddleware
from rag_engine.search_engine import SearchEngine
from rag_engine.agent import RealEstateAgent

try:
    from rag_engine.config_loader import (
        is_loaded, get_collection_name, get_n8n_webhook_url, get_config
    )
    _HAS_CONFIG = True
except ImportError:
    _HAS_CONFIG = False

# ── Collection + webhook from config ─────────────────────────────────────────
if _HAS_CONFIG and is_loaded():
    _COLLECTION     = get_collection_name()
    N8N_WEBHOOK_URL = get_n8n_webhook_url()
else:
    _COLLECTION     = "company1_realestate"
    N8N_WEBHOOK_URL = "http://localhost:5678/webhook/real-estate-action"

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="DataMind RAG API", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

engine = SearchEngine(_COLLECTION)
agent  = RealEstateAgent(_COLLECTION)


# ── Request / Response models ─────────────────────────────────────────────────

class SearchResponse(BaseModel):
    query: str; count: int; results: list[dict[str, Any]]

class AskRequest(BaseModel):
    query: str; k: int = 5

class AskResponse(BaseModel):
    query: str; answer: str; count: int
    results: list[dict[str, Any]]
    reasoning: str = ""; insights: dict[str, Any] = {}
    conversation_context_used: bool = False

class ActionRequest(BaseModel):
    action: str; data: dict[str, Any] = {}


# ── n8n helper ────────────────────────────────────────────────────────────────

def send_to_n8n(data: dict) -> dict:
    try:
        r = httpx.post(N8N_WEBHOOK_URL, json=data, timeout=10.0)
        r.raise_for_status()
        return {"success": True}
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="n8n webhook timed out.")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"n8n error {e.response.status_code}")
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Cannot reach n8n: {e}")


# ════════════════════════════════════════════════════════════════════════════════
#  PYTHON AUTOMATION HANDLERS
#  These run locally — no n8n required.
# ════════════════════════════════════════════════════════════════════════════════

# ── arXiv: Export BibTeX ──────────────────────────────────────────────────────

def _bibtex_export(data: dict) -> dict:
    """Generate a real BibTeX citation from arXiv paper metadata."""
    raw_id  = str(data.get("id", data.get("row_index", "unknown")))
    title   = str(data.get("title", "Unknown Title")).replace("\n", " ").strip()
    authors = str(data.get("authors", "Unknown"))
    year    = str(data.get("Year", data.get("year", datetime.now().year)))
    doi     = str(data.get("doi", ""))
    cats    = str(data.get("categories", ""))

    # Build cite key: LastName + Year
    first_author_last = authors.split(",")[0].strip().split(" ")[-1] if authors else "Author"
    safe_id = re.sub(r"[^a-zA-Z0-9]", "", raw_id[:8])
    cite_key = f"{first_author_last}{year}_{safe_id}"

    lines = [f"@article{{{cite_key},"]
    lines.append(f'  title   = {{{title}}},')
    lines.append(f'  author  = {{{authors}}},')
    lines.append(f'  year    = {{{year}}},')
    if cats:
        lines.append(f'  note    = {{arXiv categories: {cats}}},')
    arxiv_id = str(data.get("id", "")).strip()
    if arxiv_id:
        lines.append(f'  journal = {{arXiv preprint arXiv:{arxiv_id}}},')
        lines.append(f'  url     = {{https://arxiv.org/abs/{arxiv_id}}},')
    if doi and doi != "nan":
        lines.append(f'  doi     = {{{doi}}},')
    lines.append("}")
    bibtex = "\n".join(lines)

    return {
        "action":   "export_bibtex",
        "status":   "success",
        "cite_key": cite_key,
        "bibtex":   bibtex,
        "message":  f"BibTeX generated for: {title[:60]}...",
    }


# ── arXiv: Paper Summary ──────────────────────────────────────────────────────

def _paper_summary(data: dict) -> dict:
    """Return a formatted paper details summary."""
    title    = str(data.get("title", "N/A")).replace("\n", " ").strip()
    authors  = str(data.get("authors", "N/A"))
    year     = str(data.get("Year", data.get("year", "N/A")))
    cats     = str(data.get("categories", "N/A"))
    arxiv_id = str(data.get("id", "")).strip()
    doi      = str(data.get("doi", ""))
    abstract = str(data.get("abstract", "Abstract not available."))

    # Trim very long authors list
    author_list = authors.split(",")
    authors_display = ", ".join(a.strip() for a in author_list[:5])
    if len(author_list) > 5:
        authors_display += f" + {len(author_list)-5} more"

    return {
        "action":  "paper_summary",
        "status":  "success",
        "summary": {
            "title":           title,
            "authors":         authors_display,
            "year":            year,
            "categories":      cats,
            "abstract":        abstract[:500] + ("..." if len(abstract) > 500 else ""),
            "arxiv_url":       f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None,
            "doi":             doi if doi and doi != "nan" else None,
        }
    }


# ── arXiv: Find Related Papers ────────────────────────────────────────────────

def _find_related(data: dict) -> dict:
    """Semantically search for related papers."""
    title = str(data.get("title", "")).replace("\n", " ").strip()
    cats  = str(data.get("categories", ""))
    query = f"{title} {cats}".strip()

    if not query:
        return {"action": "find_related", "status": "error", "message": "No title/category available."}

    try:
        results = engine.search(query, n_results=6)
    except Exception as e:
        return {"action": "find_related", "status": "error", "message": str(e)}

    current_idx = data.get("row_index")
    related = []
    for r in results:
        m = r.get("metadata", {})
        if m.get("row_index") == current_idx:
            continue
        doc   = r.get("document", "")
        rtitle = doc.split("title:")[1].split("|")[0].strip() if "title:" in doc else "Unknown title"
        related.append({
            "title":      rtitle[:100],
            "categories": m.get("categories", ""),
            "year":       m.get("Year", ""),
            "score":      round(r.get("score", 0) * 100),
        })
        if len(related) >= 4:
            break

    return {
        "action":  "find_related",
        "status":  "success",
        "related": related,
        "count":   len(related),
        "based_on": title[:60],
    }


# ── E-Commerce: Track Price / Category Stats ──────────────────────────────────

def _track_price(data: dict) -> dict:
    """Analyze price statistics for a product category."""
    category = str(data.get("category_name_1", "")).strip()
    if not category:
        return {"action": "track_price", "status": "error", "message": "No category provided."}

    try:
        results = engine.search(f"category {category}", n_results=20)
    except Exception as e:
        return {"action": "track_price", "status": "error", "message": str(e)}

    prices = [
        float(r["metadata"]["price"])
        for r in results
        if r.get("metadata", {}).get("price") and float(r["metadata"]["price"]) > 0
    ]
    statuses = [r["metadata"].get("status", "") for r in results if r.get("metadata")]
    payments = [r["metadata"].get("payment_method", "") for r in results if r.get("metadata")]

    if not prices:
        return {"action": "track_price", "status": "no_data", "category": category}

    avg     = sum(prices) / len(prices)
    complete_rate = round(statuses.count("complete") / len(statuses) * 100) if statuses else 0
    top_payment   = max(set(payments), key=payments.count) if payments else "N/A"

    return {
        "action":   "track_price",
        "status":   "success",
        "category": category,
        "stats": {
            "min_price":       round(min(prices)),
            "max_price":       round(max(prices)),
            "avg_price":       round(avg),
            "sample_count":    len(prices),
            "completion_rate": complete_rate,
            "top_payment":     top_payment,
        },
        "message": (
            f"{category}: avg PKR {avg:,.0f} "
            f"(range PKR {min(prices):,.0f}–{max(prices):,.0f}), "
            f"{complete_rate}% completion rate, "
            f"top payment: {top_payment}"
        ),
    }


# ── E-Commerce: Export Order Details ─────────────────────────────────────────

def _export_order(data: dict) -> dict:
    """Format a single order record for export."""
    price = float(data.get("price", 0))
    total = float(data.get("grand_total", price))
    discount = float(data.get("discount_amount", 0))

    order = {
        "Order ID":       str(data.get("increment_id", data.get("row_index", "N/A"))),
        "Item ID":        str(data.get("item_id", "N/A")),
        "Category":       str(data.get("category_name_1", "N/A")),
        "SKU":            str(data.get("sku", "N/A")),
        "Unit Price":     f"PKR {price:,.0f}",
        "Quantity":       str(data.get("qty_ordered", "1")),
        "Discount":       f"PKR {discount:,.0f}" if discount else "None",
        "Grand Total":    f"PKR {total:,.0f}",
        "Status":         str(data.get("status", "N/A")),
        "Payment":        str(data.get("payment_method", "N/A")),
        "Date":           str(data.get("created_at", "N/A")),
        "Year":           str(data.get("Year", "N/A")),
    }

    formatted = "\n".join(f"  {k:<16}: {v}" for k, v in order.items())

    return {
        "action":    "export_order",
        "status":    "success",
        "order":     order,
        "formatted": formatted,
        "message":   f"Order {order['Order ID']} — {order['Category']} — {order['Grand Total']}",
    }


# ── E-Commerce: Save to Wishlist (local JSON) ─────────────────────────────────

def _save_wishlist(data: dict) -> dict:
    """Append item to a local wishlist.json file."""
    wishlist_path = "wishlist.json"

    # Load existing
    wishlist = []
    if os.path.exists(wishlist_path):
        try:
            with open(wishlist_path) as f:
                wishlist = json.load(f)
        except Exception:
            wishlist = []

    # Build item
    item = {
        "saved_at":    datetime.now(timezone.utc).isoformat(),
        "category":    data.get("category_name_1", "N/A"),
        "sku":         data.get("sku", "N/A"),
        "price":       data.get("price", 0),
        "status":      data.get("status", "N/A"),
        "payment":     data.get("payment_method", "N/A"),
        "row_index":   data.get("row_index"),
    }

    # Avoid duplicates
    if not any(w.get("row_index") == item["row_index"] for w in wishlist):
        wishlist.append(item)
        with open(wishlist_path, "w") as f:
            json.dump(wishlist, f, indent=2)
        msg = f"Saved to wishlist ({len(wishlist)} items total)"
        added = True
    else:
        msg = "Already in wishlist"
        added = False

    return {
        "action":        "save_wishlist",
        "status":        "success",
        "added":         added,
        "wishlist_count": len(wishlist),
        "message":       msg,
    }


# ── Router: dispatch to Python handler or n8n ─────────────────────────────────

_PYTHON_ACTIONS = {
    # arXiv
    "export_bibtex":    _bibtex_export,
    "paper_summary":    _paper_summary,
    "find_related":     _find_related,
    # E-Commerce
    "track_price":      _track_price,
    "export_order":     _export_order,
    "save_wishlist":    _save_wishlist,
    "compare_products": _track_price,   # reuse stats for now
    "category_stats":   _track_price,
}

def _handle_local_action(action_name: str, data: dict):
    """Return a dict if handled locally, else None (falls through to n8n)."""
    handler = _PYTHON_ACTIONS.get(action_name)
    if handler:
        try:
            return handler(data)
        except Exception as e:
            return {"action": action_name, "status": "error", "message": str(e)}
    return None


# ════════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ════════════════════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    info = {"status": "running", "collection": _COLLECTION}
    if _HAS_CONFIG and is_loaded():
        cfg = get_config()
        info["dataset_name"] = cfg.get("dataset_name", "")
        info["port"]         = cfg.get("port", "")
    return info


@app.get("/info")
def info():
    try:
        doc_count = engine.pipeline.collection.count()
    except Exception:
        doc_count = 0
    if not (_HAS_CONFIG and is_loaded()):
        return {"collection": _COLLECTION, "doc_count": doc_count}
    cfg = get_config()
    return {
        "dataset_name":      cfg.get("dataset_name"),
        "collection_name":   _COLLECTION,
        "port":              cfg.get("port"),
        "doc_count":         doc_count,
        "filterable_fields": [f["name"] for f in cfg.get("filterable_fields", [])],
        "actions":           cfg.get("actions", []),
        "currency":          cfg.get("currency", {"symbol": "$"}),
        "quick_queries":     cfg.get("quick_queries", []),
    }


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(...),
    k: int = Query(5, ge=1, le=20),
):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        raw = engine.search(query=q.strip(), n_results=k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")
    results = [{"document": r["document"], "metadata": r["metadata"], "score": r["score"]} for r in raw]
    return SearchResponse(query=q.strip(), count=len(results), results=results)


@app.post("/reset")
def reset():
    agent.memory.clear()
    agent.entity_memory.clear()
    return {"status": "conversation reset"}


@app.post("/ask", response_model=AskResponse)
@app.post("/agent", response_model=AskResponse)
def ask(body: AskRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    query        = body.query.strip()
    k            = max(1, min(body.k, 20))
    context_used = len(agent.memory) > 0
    try:
        response = agent.run(query=query, k=k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent failed: {e}")
    return AskResponse(
        query=query,
        answer=response.get("answer", "No answer generated."),
        count=len(response.get("results", [])),
        results=response.get("results", []),
        reasoning=response.get("reasoning", ""),
        insights=response.get("insights", {}),
        conversation_context_used=context_used,
    )


@app.post("/action")
def action(body: ActionRequest):
    """
    Generic action endpoint.
    1. Try Python handler (arXiv + ecommerce automations).
    2. Fall back to n8n for real estate and unknown actions.
    """
    if not body.action:
        raise HTTPException(status_code=400, detail="action cannot be empty.")

    local = _handle_local_action(body.action, body.data)
    if local is not None:
        return local

    # n8n fallback (real estate + anything else)
    payload = {
        "action":    body.action,
        "dataset":   _COLLECTION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **body.data,
    }
    if _HAS_CONFIG and is_loaded():
        payload["dataset_name"] = get_config().get("dataset_name", "")
    send_to_n8n(payload)
    return {"status": "sent_to_n8n", "action": body.action, "dataset": _COLLECTION}


# ── Real estate legacy endpoints (backward compatible) ────────────────────────

class AnalyzeDealRequest(BaseModel):
    address: str; city: str; state: str; price: float; bed: int; bath: float
    house_size: Optional[int] = None; down_payment_pct: Optional[float] = 20.0
    interest_rate: Optional[float] = 7.0; loan_years: Optional[int] = 30
    user_email: Optional[str] = None

class MakeOfferRequest(BaseModel):
    address: str; city: str; state: str; list_price: float; offer_price: float
    buyer_name: str; buyer_email: str; buyer_phone: Optional[str] = None
    message: Optional[str] = None; user_email: Optional[str] = None
    offer_amount: Optional[float] = None

class BookTourRequest(BaseModel):
    address: str; city: str; state: str; price: float; name: str; email: str
    phone: Optional[str] = None; preferred_date: str
    preferred_time: Optional[str] = None; notes: Optional[str] = None
    user_email: Optional[str] = None; date_time: Optional[str] = None
    note: Optional[str] = None

def _mortgage(price, down=20.0, rate=7.0, years=30):
    loan = price * (1 - down/100)
    mr = rate/100/12; n = years*12
    mp = loan*(mr*(1+mr)**n)/((1+mr)**n-1) if mr else loan/n
    return {"loan_amount": round(loan,2), "down_payment": round(price*down/100,2),
            "monthly_payment": round(mp,2), "total_paid": round(mp*n,2),
            "interest_rate_pct": rate, "loan_years": years}

@app.post("/analyze_deal")
def analyze_deal(body: AnalyzeDealRequest):
    if body.price <= 0: raise HTTPException(400, "Price must be > 0.")
    mortgage = _mortgage(body.price, body.down_payment_pct, body.interest_rate, body.loan_years)
    payload  = {"action":"analyze_deal","user_email":body.user_email,
                "timestamp":datetime.now(timezone.utc).isoformat(),
                "property":{"address":body.address,"city":body.city,"state":body.state,
                            "price":body.price,"bed":body.bed,"bath":body.bath,"house_size":body.house_size},
                "mortgage_estimate":mortgage}
    send_to_n8n(payload)
    return {"status":"sent to n8n","action":"analyze_deal",
            "mortgage_estimate":mortgage,"timestamp":payload["timestamp"]}

@app.post("/make_offer")
def make_offer(body: MakeOfferRequest):
    if body.offer_price <= 0 or body.list_price <= 0: raise HTTPException(400, "Prices must be > 0.")
    if "@" not in body.buyer_email: raise HTTPException(400, "Invalid email.")
    ratio = round(body.offer_price/body.list_price*100, 2)
    label = "above asking" if ratio>=100 else "near asking" if ratio>=95 else "below asking"
    payload = {"action":"make_offer","user_email":body.buyer_email,"offer_amount":body.offer_price,
               "timestamp":datetime.now(timezone.utc).isoformat(),
               "property":{"address":body.address,"city":body.city,"state":body.state,"list_price":body.list_price},
               "offer":{"offer_price":body.offer_price,"offer_to_list_pct":ratio,"offer_label":label,"message":body.message},
               "buyer":{"name":body.buyer_name,"email":body.buyer_email,"phone":body.buyer_phone}}
    send_to_n8n(payload)
    return {"status":"sent to n8n","action":"make_offer","offer_price":body.offer_price,
            "offer_to_list_pct":ratio,"offer_label":label,"timestamp":payload["timestamp"]}

@app.post("/book_tour")
def book_tour(body: BookTourRequest):
    if "@" not in body.email: raise HTTPException(400, "Invalid email.")
    try: datetime.strptime(body.preferred_date.strip(), "%Y-%m-%d")
    except ValueError: raise HTTPException(400, "Date must be YYYY-MM-DD.")
    raw = f"{body.email}{body.address}{body.preferred_date}"
    cid = "TOUR-" + hashlib.md5(raw.encode()).hexdigest()[:8].upper()
    payload = {"action":"book_tour","user_email":body.email,"name":body.name,
               "date_time":body.preferred_date,"note":body.notes or "",
               "timestamp":datetime.now(timezone.utc).isoformat(),"confirmation_id":cid,
               "property":{"address":body.address,"city":body.city,"state":body.state,"price":body.price},
               "booking":{"preferred_date":body.preferred_date,"preferred_time":body.preferred_time,"notes":body.notes},
               "contact":{"name":body.name,"email":body.email,"phone":body.phone}}
    send_to_n8n(payload)
    return {"status":"sent to n8n","action":"book_tour","confirmation_id":cid,
            "preferred_date":body.preferred_date,"timestamp":payload["timestamp"]}