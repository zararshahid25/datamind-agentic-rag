"""
full_system_test.py
-------------------
Comprehensive system test for DataMind Agentic RAG Platform.
Tests everything from basic connectivity to advanced agentic behaviour.

Run:
    cd C:\\Users\\HP\\Desktop\\agentic-rag-platform\\eval
    python full_system_test.py
"""

import requests
import time
import json
import re
import sys

# ── CONFIG ───────────────────────────────────────────────────
BACKENDS = {
    "EstateAI":  {"port": 8000, "ds": "realestate"},
    "BazarPK":   {"port": 8001, "ds": "ecommerce"},
    "ScholarAI": {"port": 8002, "ds": "arxiv"},
}
BASE = "http://127.0.0.1"
TIMEOUT = 30

PASS  = "  ✅ PASS"
FAIL  = "  ❌ FAIL"
WARN  = "  ⚠  WARN"
INFO  = "  ℹ  INFO"

results = []   # (section, test_name, status, detail)

def log(section, name, status, detail=""):
    results.append((section, name, status, detail))
    mark = {"PASS":PASS,"FAIL":FAIL,"WARN":WARN,"INFO":INFO}.get(status, INFO)
    print(f"{mark}  [{section}] {name}")
    if detail:
        print(f"           → {detail}")

def get(port, path, timeout=5):
    try:
        r = requests.get(f"{BASE}:{port}{path}",
                         timeout=timeout,
                         headers={"Content-Type":"application/json"})
        return r
    except Exception as e:
        return None

def ask(port, query, k=5):
    try:
        t0 = time.time()
        r  = requests.post(
            f"{BASE}:{port}/ask",
            json={"query": query, "k": k},
            timeout=TIMEOUT)
        ms = round((time.time()-t0)*1000)
        return r, ms
    except Exception as e:
        return None, 0

def search(port, query, k=5):
    try:
        r = requests.get(
            f"{BASE}:{port}/search",
            params={"q": query, "k": k},
            timeout=TIMEOUT)
        return r
    except:
        return None

def action(port, action_name, data):
    try:
        r = requests.post(
            f"{BASE}:{port}/action",
            json={"action": action_name, "data": data},
            timeout=TIMEOUT)
        return r
    except:
        return None

def post(port, path, body):
    try:
        r = requests.post(
            f"{BASE}:{port}{path}",
            json=body,
            timeout=TIMEOUT)
        return r
    except:
        return None

# ════════════════════════════════════════════════════════════
#  SECTION 1 — CONNECTIVITY
# ════════════════════════════════════════════════════════════
def test_connectivity():
    print("\n" + "="*60)
    print("  SECTION 1 — Connectivity & Health")
    print("="*60)

    for name, cfg in BACKENDS.items():
        port = cfg["port"]
        r    = get(port, "/info")
        if r and r.status_code == 200:
            info = r.json()
            docs = info.get("doc_count", 0)
            if docs > 0:
                log("CONNECT", f"{name} reachable", "PASS",
                    f"port {port} · {docs:,} docs")
            else:
                log("CONNECT", f"{name} reachable but empty", "FAIL",
                    f"port {port} · doc_count = 0")
        else:
            log("CONNECT", f"{name} not reachable", "FAIL",
                f"port {port} · make sure start_all.py is running")

# ════════════════════════════════════════════════════════════
#  SECTION 2 — INGESTION VERIFICATION
# ════════════════════════════════════════════════════════════
def test_ingestion():
    print("\n" + "="*60)
    print("  SECTION 2 — Ingestion Verification")
    print("="*60)

    checks = {
        "EstateAI":  {"port":8000, "required_fields":["city","price","bed","bath","state"]},
        "BazarPK":   {"port":8001, "required_fields":["category_name_1","price","status","payment_method"]},
        "ScholarAI": {"port":8002, "required_fields":["title","authors","categories","abstract"]},
    }

    for name, cfg in checks.items():
        port   = cfg["port"]
        fields = cfg["required_fields"]
        r      = search(port, "test", k=1)
        if not r or r.status_code != 200:
            log("INGEST", f"{name} search failed", "FAIL")
            continue
        data    = r.json()
        results_list = data.get("results", [])
        if not results_list:
            log("INGEST", f"{name} no results", "FAIL")
            continue
        meta    = results_list[0].get("metadata", {})
        missing = [f for f in fields if f not in meta]
        if not missing:
            log("INGEST", f"{name} metadata complete", "PASS",
                f"fields: {fields}")
        else:
            log("INGEST", f"{name} missing metadata fields", "FAIL",
                f"missing: {missing}")

    # Doc counts
    expected = {"EstateAI":99999, "BazarPK":100000, "ScholarAI":100000}
    for name, cfg in BACKENDS.items():
        r = get(cfg["port"], "/info")
        if r and r.status_code == 200:
            count = r.json().get("doc_count", 0)
            exp   = expected[name]
            if count == exp:
                log("INGEST", f"{name} doc count correct", "PASS", f"{count:,}")
            else:
                log("INGEST", f"{name} doc count mismatch", "WARN",
                    f"expected {exp:,}, got {count:,}")

# ════════════════════════════════════════════════════════════
#  SECTION 3 — RETRIEVAL (fast search, no LLM)
# ════════════════════════════════════════════════════════════
def test_retrieval():
    print("\n" + "="*60)
    print("  SECTION 3 — Retrieval (Semantic Search)")
    print("="*60)

    tests = [
        # (backend_name, port, query, expected_field, expected_value)
        ("EstateAI",  8000, "house in Chicago",           "city",            "Chicago"),
        ("EstateAI",  8000, "house in Atlanta",           "city",            "Atlanta"),
        ("EstateAI",  8000, "house in Dallas",            "city",            "Dallas"),
        ("BazarPK",   8001, "Men's Fashion",              "category_name_1", "Men's Fashion"),
        ("BazarPK",   8001, "Mobiles Tablets",            "category_name_1", "Mobiles & Tablets"),
        ("BazarPK",   8001, "Beauty Grooming",            "category_name_1", "Beauty & Grooming"),
        ("ScholarAI", 8002, "machine learning cs.LG",     "categories",      "cs.LG"),
        ("ScholarAI", 8002, "natural language processing","categories",       "cs.CL"),
        ("ScholarAI", 8002, "computer vision cs.CV",      "categories",      "cs.CV"),
    ]

    for name, port, query, field, expected in tests:
        r = search(port, query, k=5)
        if not r or r.status_code != 200:
            log("RETRIEVAL", f"{name}: '{query}'", "FAIL", "search endpoint error")
            continue
        data = r.json()
        hits = data.get("results", [])
        if not hits:
            log("RETRIEVAL", f"{name}: '{query}'", "FAIL", "0 results returned")
            continue
        matched = sum(1 for h in hits
                      if expected.lower() in
                      str(h.get("metadata",{}).get(field,"")).lower())
        pct = round(matched/len(hits)*100)
        if matched >= 3:
            log("RETRIEVAL", f"{name}: '{query}'", "PASS",
                f"{matched}/{len(hits)} results match {field}={expected}")
        elif matched >= 1:
            log("RETRIEVAL", f"{name}: '{query}'", "WARN",
                f"only {matched}/{len(hits)} match {field}={expected}")
        else:
            log("RETRIEVAL", f"{name}: '{query}'", "FAIL",
                f"0/{len(hits)} match {field}={expected}")

# ════════════════════════════════════════════════════════════
#  SECTION 4 — AGENTIC RAG (basic intent)
# ════════════════════════════════════════════════════════════
def test_agentic_basic():
    print("\n" + "="*60)
    print("  SECTION 4 — Agentic RAG (Basic Intent)")
    print("="*60)

    tests = [
        # search intent
        ("EstateAI",  8000, "3 bedroom house in Chicago under 500000",
         ["chicago"], "city", "Chicago"),
        ("EstateAI",  8000, "cheap house in Dallas",
         ["dallas"], "city", "Dallas"),
        ("BazarPK",   8001, "Beauty and Grooming products",
         ["beauty", "grooming"], "category_name_1", "Beauty & Grooming"),
        ("BazarPK",   8001, "mobile phones under 50000",
         ["mobile", "tablet", "pkr"], "category_name_1", "Mobiles & Tablets"),
        ("ScholarAI", 8002, "retrieval augmented generation papers",
         ["retrieval", "rag"], "categories", "cs.CL"),
        ("ScholarAI", 8002, "computer vision papers cs.CV",
         ["vision", "cs.cv", "image"], "categories", "cs.CV"),
    ]

    for name, port, query, kws, field, expected in tests:
        r, ms = ask(port, query)
        if not r or r.status_code != 200:
            log("AGENT-BASIC", f"{name}: '{query[:40]}'", "FAIL",
                f"HTTP {r.status_code if r else 'timeout'}")
            continue
        data    = r.json()
        answer  = data.get("answer","").lower()
        res     = data.get("results",[])
        kw_hits = sum(1 for k in kws if k in answer)
        ctx_hits= sum(1 for h in res
                      if expected.lower() in
                      str(h.get("metadata",{}).get(field,"")).lower())
        ok = kw_hits >= 1 and ctx_hits >= 1
        status = "PASS" if ok else ("WARN" if kw_hits>=1 or ctx_hits>=1 else "FAIL")
        log("AGENT-BASIC", f"{name}: '{query[:40]}'", status,
            f"{ms}ms · kw_hits={kw_hits}/{len(kws)} · ctx={ctx_hits}/{len(res)}")

# ════════════════════════════════════════════════════════════
#  SECTION 5 — AGENTIC RAG (advanced / conversational)
# ════════════════════════════════════════════════════════════
def test_agentic_advanced():
    print("\n" + "="*60)
    print("  SECTION 5 — Agentic RAG (Advanced / Conversational)")
    print("="*60)

    # Test 1: memory follow-up (cheaper)
    print("\n  [Test 5.1] Memory follow-up — EstateAI")
    post(8000, "/reset", {})
    r1, _ = ask(8000, "3 bedroom house in Chicago under 400000")
    r2, ms2 = ask(8000, "something cheaper")
    if r1 and r2 and r2.status_code==200:
        d1 = r1.json(); d2 = r2.json()
        ctx_used = d2.get("conversation_context_used", False)
        prices1  = [h.get("metadata",{}).get("price",0)
                    for h in d1.get("results",[])]
        prices2  = [h.get("metadata",{}).get("price",0)
                    for h in d2.get("results",[])]
        avg1 = sum(prices1)/len(prices1) if prices1 else 0
        avg2 = sum(prices2)/len(prices2) if prices2 else 0
        if ctx_used and avg2 < avg1:
            log("AGENT-ADV", "Memory follow-up: cheaper", "PASS",
                f"avg price dropped ${avg1:,.0f}→${avg2:,.0f} · ctx_used={ctx_used}")
        elif ctx_used:
            log("AGENT-ADV", "Memory follow-up: cheaper", "WARN",
                f"ctx_used=True but prices didn't drop ({avg1:,.0f}→{avg2:,.0f})")
        else:
            log("AGENT-ADV", "Memory follow-up: cheaper", "WARN",
                f"ctx_used={ctx_used} · prices {avg1:,.0f}→{avg2:,.0f}")
    else:
        log("AGENT-ADV", "Memory follow-up: cheaper", "FAIL", "request failed")

    # Test 2: chat intent (no search triggered)
    print("\n  [Test 5.2] Chat intent — no search for casual messages")
    for name, port in [("EstateAI",8000),("BazarPK",8001),("ScholarAI",8002)]:
        post(port, "/reset", {})
        r, ms = ask(port, "hi")
        if r and r.status_code==200:
            d     = r.json()
            count = d.get("count",0)
            ans   = d.get("answer","")
            if count == 0:
                log("AGENT-ADV", f"{name}: casual 'hi' → no search", "PASS",
                    f"count=0 · '{ans[:50]}'")
            else:
                log("AGENT-ADV", f"{name}: casual 'hi' → no search", "WARN",
                    f"count={count} (search triggered for casual message)")
        else:
            log("AGENT-ADV", f"{name}: casual 'hi'", "FAIL", "request failed")

    # Test 3: off-topic rejection
    print("\n  [Test 5.3] Off-topic handling")
    r, ms = ask(8000, "what is the capital of France")
    if r and r.status_code==200:
        d     = r.json()
        count = d.get("count",0)
        ans   = d.get("answer","").lower()
        if count == 0 or "real estate" in ans or "property" in ans:
            log("AGENT-ADV", "Off-topic → redirected", "PASS",
                f"count={count} · '{d.get('answer','')[:60]}'")
        else:
            log("AGENT-ADV", "Off-topic → returned results", "WARN",
                f"count={count}")
    else:
        log("AGENT-ADV", "Off-topic handling", "FAIL")

    # Test 4: price insights intent
    print("\n  [Test 5.4] Price insights intent")
    r, ms = ask(8000, "what is the average price of homes in Chicago")
    if r and r.status_code==200:
        d   = r.json()
        ins = d.get("insights",{})
        ans = d.get("answer","").lower()
        has_price = any(word in ans for word in
                        ["average","avg","price","$","typical"])
        if has_price:
            log("AGENT-ADV", "Price insights intent", "PASS",
                f"'{d.get('answer','')[:70]}'")
        else:
            log("AGENT-ADV", "Price insights intent", "WARN",
                f"answer may not contain insights: '{ans[:60]}'")
    else:
        log("AGENT-ADV", "Price insights intent", "FAIL")

# ════════════════════════════════════════════════════════════
#  SECTION 6 — AUTOMATIONS
# ════════════════════════════════════════════════════════════
def test_automations():
    print("\n" + "="*60)
    print("  SECTION 6 — Automations")
    print("="*60)

    # Get real metadata from each backend for realistic tests
    re_meta = {}
    ec_meta = {}
    ax_meta = {}

    r = search(8000, "house in Chicago", k=1)
    if r and r.status_code==200 and r.json().get("results"):
        re_meta = r.json()["results"][0].get("metadata",{})

    r = search(8001, "Beauty Grooming", k=1)
    if r and r.status_code==200 and r.json().get("results"):
        ec_meta = r.json()["results"][0].get("metadata",{})

    r = search(8002, "machine learning", k=1)
    if r and r.status_code==200 and r.json().get("results"):
        ax_meta = r.json()["results"][0].get("metadata",{})

    # ── Real Estate (n8n endpoints) ─────────────────────────
    print("\n  [Real Estate — n8n endpoints]")

    r = post(8000, "/analyze_deal", {
        "address": "123 Test St",
        "city": re_meta.get("city","Chicago"),
        "state": re_meta.get("state","Illinois"),
        "price": re_meta.get("price", 300000),
        "bed": re_meta.get("bed",3),
        "bath": re_meta.get("bath",2),
        "down_payment_pct": 20,
        "interest_rate": 7.0,
        "loan_years": 30,
        "user_email": "test@datamind.com"
    })
    if r and r.status_code==200:
        mg = r.json().get("mortgage_estimate",{})
        if mg.get("monthly_payment",0) > 0:
            log("AUTOMATE", "analyze_deal → mortgage calc", "PASS",
                f"monthly=${mg['monthly_payment']:,.0f} · total=${mg.get('total_paid',0):,.0f}")
        else:
            log("AUTOMATE", "analyze_deal → mortgage calc", "WARN",
                "response ok but no mortgage data")
    else:
        log("AUTOMATE", "analyze_deal", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'} (n8n may be offline — expected)")

    r = post(8000, "/book_tour", {
        "address": "123 Test St",
        "city": re_meta.get("city","Chicago"),
        "state": re_meta.get("state","Illinois"),
        "price": re_meta.get("price",300000),
        "name": "Test User",
        "email": "test@datamind.com",
        "preferred_date": "2026-06-01",
        "user_email": "test@datamind.com",
        "date_time": "2026-06-01",
        "note": "test"
    })
    if r and r.status_code==200:
        cid = r.json().get("confirmation_id","")
        if cid.startswith("TOUR-"):
            log("AUTOMATE", "book_tour → confirmation ID", "PASS", f"ID={cid}")
        else:
            log("AUTOMATE", "book_tour → confirmation ID", "WARN",
                f"unexpected format: {cid}")
    else:
        log("AUTOMATE", "book_tour", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    r = post(8000, "/make_offer", {
        "address": "123 Test St",
        "city": re_meta.get("city","Chicago"),
        "state": re_meta.get("state","Illinois"),
        "list_price": re_meta.get("price",300000),
        "offer_price": 280000,
        "buyer_name": "Test User",
        "buyer_email": "test@datamind.com",
        "user_email": "test@datamind.com",
        "offer_amount": 280000
    })
    if r and r.status_code==200:
        pct = r.json().get("offer_to_list_pct",0)
        lbl = r.json().get("offer_label","")
        log("AUTOMATE", "make_offer → ratio calc", "PASS",
            f"{pct}% ({lbl})")
    else:
        log("AUTOMATE", "make_offer", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    # ── E-Commerce (Python automations) ────────────────────
    print("\n  [BazarPK — Python automations]")

    r = action(8001, "track_price", {
        "category_name_1": ec_meta.get("category_name_1","Beauty & Grooming"),
        **ec_meta
    })
    if r and r.status_code==200:
        stats = r.json().get("stats",{})
        if stats.get("avg_price",0) > 0:
            log("AUTOMATE", "track_price → stats", "PASS",
                f"avg=PKR {stats['avg_price']:,.0f} · "
                f"min=PKR {stats.get('min_price',0):,.0f} · "
                f"max=PKR {stats.get('max_price',0):,.0f}")
        else:
            log("AUTOMATE", "track_price → stats", "WARN", "empty stats")
    else:
        log("AUTOMATE", "track_price", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    r = action(8001, "export_order", ec_meta)
    if r and r.status_code==200:
        order = r.json().get("order",{})
        if order:
            log("AUTOMATE", "export_order → order dict", "PASS",
                f"{len(order)} fields exported")
        else:
            log("AUTOMATE", "export_order → order dict", "WARN", "empty order")
    else:
        log("AUTOMATE", "export_order", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    r = action(8001, "save_wishlist", ec_meta)
    if r and r.status_code==200:
        msg = r.json().get("message","")
        log("AUTOMATE", "save_wishlist", "PASS", msg)
    else:
        log("AUTOMATE", "save_wishlist", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    # ── arXiv (Python automations) ──────────────────────────
    print("\n  [ScholarAI — Python automations]")

    r = action(8002, "export_bibtex", ax_meta)
    if r and r.status_code==200:
        bibtex = r.json().get("bibtex","")
        if "@article" in bibtex or "@misc" in bibtex:
            log("AUTOMATE", "export_bibtex → BibTeX", "PASS",
                f"{len(bibtex)} chars generated")
        else:
            log("AUTOMATE", "export_bibtex → BibTeX", "WARN",
                f"unexpected format: {bibtex[:60]}")
    else:
        log("AUTOMATE", "export_bibtex", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    r = action(8002, "paper_summary", ax_meta)
    if r and r.status_code==200:
        s = r.json().get("summary",{})
        if s.get("title"):
            log("AUTOMATE", "paper_summary → summary", "PASS",
                f"title='{s['title'][:50]}'")
        else:
            log("AUTOMATE", "paper_summary → summary", "WARN", "no title in summary")
    else:
        log("AUTOMATE", "paper_summary", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

    r = action(8002, "find_related", ax_meta)
    if r and r.status_code==200:
        related = r.json().get("related",[])
        count   = r.json().get("count",0)
        if count > 0:
            log("AUTOMATE", "find_related → related papers", "PASS",
                f"{count} related papers found")
        else:
            log("AUTOMATE", "find_related → related papers", "WARN", "0 related found")
    else:
        log("AUTOMATE", "find_related", "FAIL",
            f"HTTP {r.status_code if r else 'timeout'}")

# ════════════════════════════════════════════════════════════
#  SECTION 7 — EVALUATION METRICS
# ════════════════════════════════════════════════════════════
def score_context_recall(results, field, value):
    if not results or not field or not value:
        return 1.0
    hits = sum(1 for r in results
               if value.lower() in
               str(r.get("metadata",{}).get(field,"")).lower())
    return round(hits/len(results), 2)

def score_correctness(answer, keywords):
    if not answer or not keywords:
        return 1.0
    al = answer.lower()
    return round(sum(1 for k in keywords if k.lower() in al)/len(keywords), 2)

def score_faithfulness(answer, results):
    nums_a = set(re.findall(r'\b\d{4,7}\b', answer))
    if not nums_a:
        return 1.0
    nums_r = set(re.findall(r'\b\d{4,7}\b',
                 " ".join(str(v)
                          for r in results
                          for v in r.get("metadata",{}).values())))
    ok = sum(1 for n in nums_a if n in nums_r)
    return round(ok/len(nums_a), 2)

def score_fluency(answer):
    w = len(answer.split())
    if w < 5:   return 0.2
    if w < 15:  return 0.6
    if w > 300: return 0.7
    return 1.0

def score_hallucination(answer, results, field, value):
    if not value or not field:
        return 0.0
    al = answer.lower()
    rv = [str(r.get("metadata",{}).get(field,"")).lower() for r in results]
    if value.lower() in al:
        if not any(value.lower() in v for v in rv):
            return 1.0
    return 0.0

def score_mrr(results, field, value):
    if not results or not field or not value:
        return 1.0
    for rank, r in enumerate(results, 1):
        if value.lower() in str(r.get("metadata",{}).get(field,"")).lower():
            return round(1/rank, 2)
    return 0.0

EVAL_CASES = [
    {"id":"re_01","port":8000,"ds":"EstateAI",
     "query":"3 bedroom house in Chicago under 500000",
     "keywords":["chicago","3"],"field":"city","value":"Chicago"},
    {"id":"re_02","port":8000,"ds":"EstateAI",
     "query":"cheap house in Dallas",
     "keywords":["dallas"],"field":"city","value":"Dallas"},
    {"id":"re_03","port":8000,"ds":"EstateAI",
     "query":"2 bedroom home in Atlanta under 300000",
     "keywords":["atlanta"],"field":"city","value":"Atlanta"},
    {"id":"ec_01","port":8001,"ds":"BazarPK",
     "query":"mobile phones under 50000",
     "keywords":["mobile","pkr","tablet"],"field":"category_name_1","value":"Mobiles & Tablets"},
    {"id":"ec_02","port":8001,"ds":"BazarPK",
     "query":"cash on delivery completed orders",
     "keywords":["cod","cash","delivery"],"field":"payment_method","value":"cod"},
    {"id":"ec_03","port":8001,"ds":"BazarPK",
     "query":"beauty and grooming products",
     "keywords":["beauty","grooming"],"field":"category_name_1","value":"Beauty & Grooming"},
    {"id":"ax_01","port":8002,"ds":"ScholarAI",
     "query":"machine learning deep learning cs.LG",
     "keywords":["neural","learning","cs.lg"],"field":"categories","value":"cs.LG"},
    {"id":"ax_02","port":8002,"ds":"ScholarAI",
     "query":"natural language processing transformers cs.CL",
     "keywords":["language","transformer","cs.cl"],"field":"categories","value":"cs.CL"},
    {"id":"ax_03","port":8002,"ds":"ScholarAI",
     "query":"retrieval augmented generation RAG",
     "keywords":["retrieval","rag","generation"],"field":"categories","value":"cs.CL"},
]

def test_eval_metrics():
    print("\n" + "="*60)
    print("  SECTION 7 — Evaluation Metrics")
    print("="*60)

    scores = {k:[] for k in
              ["context_recall","correctness","faithfulness",
               "fluency","hallucination","mrr"]}

    for case in EVAL_CASES:
        time.sleep(3)
        r, ms = ask(case["port"], case["query"])
        if not r or r.status_code != 200:
            print(f"  ✗ [{case['id']}] FAILED (HTTP error)")
            for k in scores: scores[k].append(0.0)
            continue

        d   = r.json()
        ans = d.get("answer","")
        res = d.get("results",[])

        cr  = score_context_recall(res, case["field"], case["value"])
        co  = score_correctness(ans, case["keywords"])
        fa  = score_faithfulness(ans, res)
        fl  = score_fluency(ans)
        hal = score_hallucination(ans, res, case["field"], case["value"])
        mrr = score_mrr(res, case["field"], case["value"])

        scores["context_recall"].append(cr)
        scores["correctness"].append(co)
        scores["faithfulness"].append(fa)
        scores["fluency"].append(fl)
        scores["hallucination"].append(hal)
        scores["mrr"].append(mrr)

        ok = cr>=0.6 and co>=0.5 and fa>=0.7 and hal==0.0
        st = "PASS" if ok else ("WARN" if cr>=0.4 else "FAIL")
        log("EVAL", f"[{case['id']}] {case['ds']}: '{case['query'][:35]}'", st,
            f"CR={cr} CO={co} FA={fa} FL={fl} HAL={hal} MRR={mrr} | {ms}ms")

    def avg(lst): return round(sum(lst)/len(lst),3) if lst else 0.0

    print("\n  ┌─────────────────────────────────────────┐")
    print("  │       FINAL EVALUATION SCORES           │")
    print("  ├─────────────────────────────────────────┤")
    print(f"  │  Context Recall  : {avg(scores['context_recall']):<6}  (target ≥ 0.80)  │")
    print(f"  │  Correctness     : {avg(scores['correctness']):<6}  (target ≥ 0.70)  │")
    print(f"  │  Faithfulness    : {avg(scores['faithfulness']):<6}  (target ≥ 0.80)  │")
    print(f"  │  Fluency         : {avg(scores['fluency']):<6}  (target ≥ 0.80)  │")
    print(f"  │  Hallucination   : {avg(scores['hallucination']):<6}  (target = 0.00)  │")
    print(f"  │  MRR             : {avg(scores['mrr']):<6}  (target ≥ 0.80)  │")
    print("  └─────────────────────────────────────────┘")

    return scores

# ════════════════════════════════════════════════════════════
#  FINAL SUMMARY
# ════════════════════════════════════════════════════════════
def print_summary():
    print("\n" + "="*60)
    print("  FINAL SYSTEM SUMMARY")
    print("="*60)

    total = len(results)
    passed = sum(1 for _,_,s,_ in results if s=="PASS")
    warned = sum(1 for _,_,s,_ in results if s=="WARN")
    failed = sum(1 for _,_,s,_ in results if s=="FAIL")

    print(f"\n  Total tests : {total}")
    print(f"  ✅ Passed   : {passed}")
    print(f"  ⚠  Warnings : {warned}")
    print(f"  ❌ Failed   : {failed}")

    if failed == 0 and warned == 0:
        print("\n  🎉 All systems fully operational.")
    elif failed == 0:
        print("\n  ✅ System operational with minor warnings.")
    else:
        print("\n  ❌ Issues found — review FAIL items above.")

    if failed > 0:
        print("\n  Failed tests:")
        for sec, name, st, detail in results:
            if st == "FAIL":
                print(f"    • [{sec}] {name}")
                if detail:
                    print(f"      {detail}")

# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DataMind — Full System Test")
    print("  Make sure: python start_all.py is running")
    print("="*60)

    test_connectivity()
    test_ingestion()
    test_retrieval()
    test_agentic_basic()
    test_agentic_advanced()
    test_automations()
    test_eval_metrics()
    print_summary()