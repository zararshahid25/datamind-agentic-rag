"""
test_rag_eval.py
----------------
Comprehensive evaluation of the Agentic RAG system.

Metrics:
  1. Faithfulness       — Does the answer stay grounded in retrieved context?
  2. Context Recall     — Were the right documents retrieved?
  3. Correctness        — Does the answer match expected facts?
  4. Fluency            — Is the answer natural and well-formed?
  5. Hallucination Rate — Does the answer invent facts not in context?
  6. MRR                — Mean Reciprocal Rank of first relevant result

Usage:
    # Make sure backend is running first:
    # $env:GROK_API_KEY = "gsk_..."
    # cd backend && uvicorn api:app --reload

    # Run ALL tests:
    cd backend
    python ../eval/test_rag_eval.py

    # Run specific metric only:
    python ../eval/test_rag_eval.py --metric faithfulness
    python ../eval/test_rag_eval.py --metric mrr
    python ../eval/test_rag_eval.py --metric all

    # Run with manual mode (prints each result for human review):
    python ../eval/test_rag_eval.py --manual
"""

import sys
import os
import re
import json
import time
import argparse
import requests
from datetime import datetime
from typing import Optional

# Add the parent directory so we can import eval_cases
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_cases import TEST_CASES, FAITHFULNESS_CASES

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE    = "http://localhost:8000"
TIMEOUT     = 30      # seconds per request
RESET_URL   = f"{API_BASE}/reset"
ASK_URL     = f"{API_BASE}/ask"
SEARCH_URL  = f"{API_BASE}/search"

# ---------------------------------------------------------------------------
# Colours for terminal output
# ---------------------------------------------------------------------------

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"

def green(s):  return f"{GREEN}{s}{RESET}"
def red(s):    return f"{RED}{s}{RESET}"
def yellow(s): return f"{YELLOW}{s}{RESET}"
def cyan(s):   return f"{CYAN}{s}{RESET}"
def bold(s):   return f"{BOLD}{s}{RESET}"
def dim(s):    return f"{DIM}{s}{RESET}"

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def reset_memory() -> bool:
    """Clear agent conversation memory before a fresh test."""
    try:
        r = requests.post(RESET_URL, timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def call_ask(query: str, k: int = 5) -> Optional[dict]:
    """Call POST /ask and return the full response dict, or None on failure."""
    try:
        r = requests.post(
            ASK_URL,
            json={"query": query, "k": k},
            timeout=TIMEOUT,
        )
        if r.status_code == 200:
            return r.json()
        print(red(f"  API error {r.status_code}: {r.text[:100]}"))
        return None
    except requests.exceptions.ConnectionError:
        print(red("  ✗ Cannot connect to backend. Is uvicorn running?"))
        return None
    except Exception as e:
        print(red(f"  ✗ Request failed: {e}"))
        return None


def call_search(query: str, k: int = 5) -> Optional[dict]:
    """Call GET /search and return response dict."""
    try:
        r = requests.get(
            SEARCH_URL,
            params={"q": query, "k": k},
            timeout=TIMEOUT,
        )
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Individual metric scorers
# ---------------------------------------------------------------------------

# ── 1. Context Recall ─────────────────────────────────────────────────────────

def score_context_recall(case: dict, response: dict) -> dict:
    """
    Check if retrieved results match expected filters (city, price, beds).
    Score = fraction of results that satisfy ALL specified constraints.

    Returns: {"score": float, "details": str, "passed": bool}
    """
    results   = response.get("results", [])
    if not results:
        return {"score": 0.0, "details": "No results returned", "passed": False}

    exp_city  = case.get("expected_city")
    exp_max   = case.get("expected_max")
    exp_min   = case.get("expected_min")
    exp_bed   = case.get("expected_bed")

    relevant  = 0
    detail_parts = []

    for r in results:
        m = r.get("metadata", {})
        ok = True

        if exp_city:
            city_match = (m.get("city", "").lower() == exp_city.lower())
            if not city_match:
                ok = False

        if exp_max and m.get("price"):
            if float(m["price"]) > exp_max:
                ok = False

        if exp_min and m.get("price"):
            if float(m["price"]) < exp_min:
                ok = False

        if exp_bed and m.get("bed"):
            if int(m["bed"]) < exp_bed:
                ok = False

        if ok:
            relevant += 1

    score = relevant / len(results)
    constraints = []
    if exp_city: constraints.append(f"city={exp_city}")
    if exp_max:  constraints.append(f"price≤${exp_max:,}")
    if exp_min:  constraints.append(f"price≥${exp_min:,}")
    if exp_bed:  constraints.append(f"bed≥{exp_bed}")

    detail = (
        f"{relevant}/{len(results)} results match [{', '.join(constraints)}]"
        if constraints else "No constraints defined"
    )

    return {
        "score":   round(score, 3),
        "details": detail,
        "passed":  score >= 0.5,
    }


# ── 2. Correctness ────────────────────────────────────────────────────────────

def score_correctness(case: dict, response: dict) -> dict:
    """
    Check if the answer contains required keywords and avoids forbidden phrases.
    Score = (must_contain hits / total_must) - (forbidden hits * 0.3)
    Clamped to [0, 1].
    """
    answer    = response.get("answer", "").lower()
    must      = [k.lower() for k in case.get("answer_must_contain", [])]
    forbidden = [k.lower() for k in case.get("answer_must_not_contain", [])]

    if not must and not forbidden:
        return {"score": 1.0, "details": "No correctness constraints defined", "passed": True}

    hits     = sum(1 for k in must if k in answer)
    fouls    = sum(1 for k in forbidden if k in answer)
    base     = (hits / len(must)) if must else 1.0
    penalty  = fouls * 0.3
    score    = max(0.0, min(1.0, base - penalty))

    detail_parts = []
    if must:
        missing = [k for k in must if k not in answer]
        detail_parts.append(f"required: {hits}/{len(must)}" + (f" (missing: {missing})" if missing else ""))
    if forbidden:
        found = [k for k in forbidden if k in answer]
        detail_parts.append(f"forbidden found: {found}" if found else "no forbidden phrases")

    return {
        "score":   round(score, 3),
        "details": " | ".join(detail_parts),
        "passed":  score >= 0.6,
    }


# ── 3. Faithfulness ───────────────────────────────────────────────────────────

def score_faithfulness(case: dict, response: dict) -> dict:
    """
    Check if specific numeric claims in the answer appear in the context.
    Extracts prices ($XXX,XXX) and bed counts from both answer and context,
    then checks for unsupported numbers.

    Score = 1 - (unsupported_claims / total_claims)
    """
    answer  = response.get("answer", "")
    results = response.get("results", [])
    context_docs = [r.get("document", "") for r in results]

    if not context_docs:
        # Chat queries — no context expected; skip
        return {"score": 1.0, "details": "No context (chat query) — skipped", "passed": True}

    # Extract prices from answer
    answer_prices = set(
      
     int(p.replace(",", "").replace("$", ""))  # <--- Added .replace("$", "") here
        for p in re.findall(r"\$[\d,]+", answer)
        if p.replace(",","").replace("$","").isdigit()
    )

    # Extract prices from all context documents
    context_prices = set()
    for doc in context_docs:
        for p in re.findall(r"price:\s*([\d]+)", doc, re.IGNORECASE):
            context_prices.add(int(p))

    if not answer_prices:
        return {"score": 1.0, "details": "No price claims in answer to verify", "passed": True}

    # Allow 5% variance (rounding in answers is fine)
    unsupported = []
    for ap in answer_prices:
        supported = any(
            abs(ap - cp) / max(cp, 1) < 0.06
            for cp in context_prices
        )
        if not supported:
            unsupported.append(f"${ap:,}")

    score = 1.0 - (len(unsupported) / len(answer_prices))

    detail = (
        f"All {len(answer_prices)} price claim(s) grounded in context" if not unsupported
        else f"Unsupported claims: {unsupported}"
    )

    return {
        "score":   round(score, 3),
        "details": detail,
        "passed":  score >= 0.7,
    }


# ── 4. Fluency ────────────────────────────────────────────────────────────────

def score_fluency(response: dict) -> dict:
    """
    Heuristic fluency checks on the answer:
    - Is it non-empty?
    - Does it start with a capital letter?
    - Does it end with punctuation?
    - Is it not robotically repetitive? (no identical consecutive phrases)
    - Is it within a reasonable length? (20-300 words)
    - Does it avoid template fragments ("I found X matching", "Based on X properties")?

    Score = fraction of checks passed (0–1).
    """
    answer = response.get("answer", "").strip()
    checks = []

    # Non-empty
    checks.append(("Non-empty",       len(answer) > 0))

    # Starts with capital
    checks.append(("Starts capital",  len(answer) > 0 and answer[0].isupper()))

    # Ends with punctuation
    checks.append(("Ends with punct", answer.endswith((".", "!", "?", "…")) if answer else False))

    # Reasonable length (20–350 words)
    wc = len(answer.split())
    checks.append(("Length 20-350w",  20 <= wc <= 350))

    # Not starting with robotic phrases
    robotic = [
        "i found", "no matching properties", "based on 5 properties",
        "based on the data", "i have found", "here are the results",
    ]
    starts_robotic = any(answer.lower().startswith(r) for r in robotic)
    checks.append(("Not robotic start", not starts_robotic))

    # No excessive repetition (same sentence appearing twice)
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 15]
    has_repeat = len(sentences) != len(set(sentences))
    checks.append(("No repetition", not has_repeat))

    passed = sum(1 for _, v in checks if v)
    score  = passed / len(checks)

    failed_names = [name for name, v in checks if not v]
    detail = "All checks passed" if not failed_names else f"Failed: {failed_names}"

    return {
        "score":   round(score, 3),
        "details": detail,
        "passed":  score >= 0.7,
        "word_count": wc,
    }


# ── 5. Hallucination Rate ─────────────────────────────────────────────────────

def score_hallucination(response: dict) -> dict:
    """
    Detect potential hallucinations:
    1. City names in the answer that don't appear in ANY retrieved document
    2. Bed/bath counts mentioned that don't appear in context
    3. Specific addresses or amenities (pool, garage) not in context

    Returns hallucination_rate (lower = better).
    Score for ranking purposes = 1 - hallucination_rate.
    """
    answer  = response.get("answer", "").lower()
    results = response.get("results", [])
    docs    = " ".join(r.get("document", "").lower() for r in results)

    if not results:
        return {
            "score":             1.0,
            "hallucination_rate": 0.0,
            "details":           "No context (chat query) — skipped",
            "passed":            True,
        }

    hallucinations = []

    # Check cities mentioned in answer vs context
    us_cities = [
        "chicago", "dallas", "atlanta", "houston", "austin",
        "miami", "orlando", "charlotte", "columbus", "cleveland",
        "milwaukee", "seattle", "denver", "phoenix", "boston",
    ]
    for city in us_cities:
        if city in answer and city not in docs:
            hallucinations.append(f"city '{city}' not in context")

    # Check for amenity hallucination (common LLM fabrications)
    fake_amenities = ["swimming pool", "pool", "garage", "basement", "renovated", "updated kitchen"]
    for amenity in fake_amenities:
        if amenity in answer and amenity not in docs:
            hallucinations.append(f"amenity '{amenity}' not in context")

    # Check bed counts in answer vs context
    answer_beds = set(int(m) for m in re.findall(r"(\d+)[ -]bed", answer))
    context_beds = set(int(m) for m in re.findall(r"bed:\s*(\d+)", docs))
    if answer_beds and context_beds:
        fake_beds = answer_beds - context_beds
        for b in fake_beds:
            hallucinations.append(f"{b}-bed not in context")

    h_rate = min(1.0, len(hallucinations) * 0.2)   # each hallucination = 20% penalty
    score  = round(1.0 - h_rate, 3)

    detail = "No hallucinations detected" if not hallucinations else f"Detected: {hallucinations}"

    return {
        "score":              score,
        "hallucination_rate": round(h_rate, 3),
        "details":            detail,
        "passed":             score >= 0.8,
    }


# ── 6. MRR (Mean Reciprocal Rank) ─────────────────────────────────────────────

def score_mrr(case: dict, response: dict) -> dict:
    """
    Find the rank of the FIRST result that satisfies all constraints.
    MRR = 1 / rank_of_first_relevant (0 if none found).
    """
    results  = response.get("results", [])
    exp_city = case.get("expected_city")
    exp_max  = case.get("expected_max")
    exp_bed  = case.get("expected_bed")

    if not any([exp_city, exp_max, exp_bed]):
        return {"score": 1.0, "details": "No constraints — MRR not applicable", "passed": True, "rank": None}

    for rank, r in enumerate(results, 1):
        m  = r.get("metadata", {})
        ok = True

        if exp_city and m.get("city", "").lower() != exp_city.lower():
            ok = False
        if exp_max and m.get("price") and float(m["price"]) > exp_max:
            ok = False
        if exp_bed and m.get("bed") and int(m["bed"]) < exp_bed:
            ok = False

        if ok:
            mrr = round(1 / rank, 4)
            return {
                "score":   mrr,
                "details": f"First relevant result at rank {rank} (MRR={mrr})",
                "passed":  mrr >= 0.25,   # relevant result within top 4
                "rank":    rank,
            }

    return {
        "score":   0.0,
        "details": "No relevant result found in top results",
        "passed":  False,
        "rank":    None,
    }


# ---------------------------------------------------------------------------
# Static faithfulness checker (uses FAITHFULNESS_CASES, no API call needed)
# ---------------------------------------------------------------------------

def run_faithfulness_static():
    """
    Run faithfulness evaluation on the predefined static cases.
    These don't require a running backend.
    """
    print(bold("\n── Static Faithfulness Cases ────────────────────────────────"))
    results = []

    for case in FAITHFULNESS_CASES:
        # Build a fake response matching the format used by the scorers
        fake_response = {
            "answer":  case["answer"],
            "results": [{"document": doc, "metadata": {}} for doc in case["context"]],
        }

        r = score_faithfulness(case, fake_response)
        expected_faithful = case["is_faithful"]
        predicted_faithful = r["score"] >= 0.7

        match = (expected_faithful == predicted_faithful)

        status = green("✓ PASS") if match else red("✗ FAIL")
        print(f"  [{case['id']}] {status}  score={r['score']:.2f}  expected_faithful={expected_faithful}  {dim(case['notes'])}")
        print(f"         {dim(r['details'])}")

        results.append({
            "id":    case["id"],
            "score": r["score"],
            "pass":  match,
        })

    passed = sum(1 for r in results if r["pass"])
    print(f"\n  Static faithfulness: {passed}/{len(results)} cases classified correctly")
    return results


# ---------------------------------------------------------------------------
# Full evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(manual: bool = False, metric_filter: str = "all"):
    """Run all test cases and compute all 6 metrics."""

    print(bold(f"\n{'═'*64}"))
    print(bold("  EstateAI — Agentic RAG Evaluation Suite"))
    print(bold(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"))
    print(bold(f"{'═'*64}\n"))

    # ── Connection check ──────────────────────────────────────────────────────
    try:
        r = requests.get(f"{API_BASE}/", timeout=5)
        if r.status_code != 200:
            print(red("✗ Backend not responding. Start with:"))
            print(yellow("  cd backend && uvicorn api:app --reload"))
            sys.exit(1)
        print(green("✓ Backend connected\n"))
    except Exception:
        print(red("✗ Cannot reach backend at http://localhost:8000"))
        print(yellow("  Run: cd backend && uvicorn api:app --reload"))
        sys.exit(1)

    # ── Separate memory sequence tests from independent tests ─────────────────
    independent = [c for c in TEST_CASES if "memory_sequence" not in c]
    memory_seq  = sorted(
        [c for c in TEST_CASES if "memory_sequence" in c],
        key=lambda c: c["memory_sequence"]
    )

    all_scores = {
        "context_recall": [],
        "correctness":    [],
        "faithfulness":   [],
        "fluency":        [],
        "hallucination":  [],
        "mrr":            [],
    }

    case_reports = []

    # ── Run independent tests ─────────────────────────────────────────────────
    print(bold("── Independent Test Cases ───────────────────────────────────────"))

    for case in independent:
        reset_memory()
        time.sleep(0.3)   # brief pause to avoid rate limits

        print(f"\n  {cyan(case['id'])}  {dim(case['notes'])}")
        print(f"  Query: {yellow(repr(case['query']))}")

        resp = call_ask(case["query"], k=5)
        if resp is None:
            print(red("  ✗ No response — skipping"))
            continue

        answer = resp.get("answer", "")
        print(f"  Answer: {dim(answer[:120])}{'...' if len(answer) > 120 else ''}")

        if manual:
            input(f"\n  {yellow('▶ Press Enter to score this response...')}")

        # Score all metrics
        cr   = score_context_recall(case, resp)
        corr = score_correctness(case, resp)
        faith= score_faithfulness(case, resp)
        flu  = score_fluency(resp)
        hall = score_hallucination(resp)
        mrr  = score_mrr(case, resp)

        # Print per-case scores
        metrics_line = (
            f"  Recall={_fmt(cr['score'])}  "
            f"Correct={_fmt(corr['score'])}  "
            f"Faith={_fmt(faith['score'])}  "
            f"Fluency={_fmt(flu['score'])}  "
            f"Hall={_fmt(hall['hallucination_rate'], invert=True)}  "
            f"MRR={_fmt(mrr['score'])}"
        )
        print(metrics_line)

        if manual:
            print(f"  {dim('Context Recall:')} {cr['details']}")
            print(f"  {dim('Correctness:')}    {corr['details']}")
            print(f"  {dim('Faithfulness:')}   {faith['details']}")
            print(f"  {dim('Fluency:')}        {flu['details']}")
            print(f"  {dim('Hallucination:')}  {hall['details']}")
            print(f"  {dim('MRR:')}            {mrr['details']}")

        # Accumulate
        all_scores["context_recall"].append(cr["score"])
        all_scores["correctness"].append(corr["score"])
        all_scores["faithfulness"].append(faith["score"])
        all_scores["fluency"].append(flu["score"])
        all_scores["hallucination"].append(1 - hall["hallucination_rate"])
        all_scores["mrr"].append(mrr["score"])

        case_reports.append({
            "id": case["id"], "query": case["query"],
            "context_recall": cr["score"], "correctness": corr["score"],
            "faithfulness": faith["score"], "fluency": flu["score"],
            "hallucination_rate": hall["hallucination_rate"], "mrr": mrr["score"],
            "answer": answer,
        })

    # ── Run memory sequence tests (no reset between them) ─────────────────────
    if memory_seq:
        print(bold("\n\n── Memory / Follow-up Test Cases ────────────────────────────────"))
        print(dim("  (Conversation memory is NOT reset between these)\n"))
        reset_memory()

        for case in memory_seq:
            time.sleep(0.3)
            print(f"\n  {cyan(case['id'])}  Step {case['memory_sequence']}  {dim(case['notes'])}")
            print(f"  Query: {yellow(repr(case['query']))}")

            resp = call_ask(case["query"], k=5)
            if resp is None:
                print(red("  ✗ No response"))
                continue

            context_used = resp.get("conversation_context_used", False)
            answer = resp.get("answer", "")
            print(f"  Answer: {dim(answer[:120])}{'...' if len(answer) > 120 else ''}")
            print(f"  Memory used: {green('YES') if context_used else yellow('NO (first turn)')}")

            cr   = score_context_recall(case, resp)
            corr = score_correctness(case, resp)
            faith= score_faithfulness(case, resp)
            flu  = score_fluency(resp)
            hall = score_hallucination(resp)
            mrr  = score_mrr(case, resp)

            print(
                f"  Recall={_fmt(cr['score'])}  "
                f"Correct={_fmt(corr['score'])}  "
                f"Faith={_fmt(faith['score'])}  "
                f"Fluency={_fmt(flu['score'])}  "
                f"Hall={_fmt(hall['hallucination_rate'], invert=True)}  "
                f"MRR={_fmt(mrr['score'])}"
            )

            all_scores["context_recall"].append(cr["score"])
            all_scores["correctness"].append(corr["score"])
            all_scores["faithfulness"].append(faith["score"])
            all_scores["fluency"].append(flu["score"])
            all_scores["hallucination"].append(1 - hall["hallucination_rate"])
            all_scores["mrr"].append(mrr["score"])

            case_reports.append({
                "id": case["id"], "query": case["query"],
                "context_recall": cr["score"], "correctness": corr["score"],
                "faithfulness": faith["score"], "fluency": flu["score"],
                "hallucination_rate": hall["hallucination_rate"], "mrr": mrr["score"],
                "answer": answer, "memory_used": context_used,
            })

    # ── Static faithfulness ───────────────────────────────────────────────────
    run_faithfulness_static()

    # ── Aggregate summary ─────────────────────────────────────────────────────
    print(bold(f"\n\n{'═'*64}"))
    print(bold("  AGGREGATE RESULTS"))
    print(bold(f"{'═'*64}"))

    summary = {}
    for metric, scores in all_scores.items():
        if scores:
            avg = sum(scores) / len(scores)
            summary[metric] = avg

    labels = {
        "context_recall": "Context Recall   ",
        "correctness":    "Correctness      ",
        "faithfulness":   "Faithfulness     ",
        "fluency":        "Fluency          ",
        "hallucination":  "Hallucination✓   ",   # 1 - rate = higher is better
        "mrr":            "MRR              ",
    }

    thresholds = {
        "context_recall": 0.60,
        "correctness":    0.65,
        "faithfulness":   0.75,
        "fluency":        0.70,
        "hallucination":  0.80,
        "mrr":            0.40,
    }

    overall_scores = []
    for key, label in labels.items():
        if key not in summary:
            continue
        avg = summary[key]
        bar = _progress_bar(avg)
        thr = thresholds.get(key, 0.6)
        col = green if avg >= thr else yellow if avg >= thr * 0.75 else red
        print(f"  {label}  {bar}  {col(f'{avg:.3f}')}")
        overall_scores.append(avg)

    if overall_scores:
        overall = sum(overall_scores) / len(overall_scores)
        col = green if overall >= 0.7 else yellow if overall >= 0.5 else red
        print(bold(f"\n  {'Overall Score    '}  {'─'*22}  {col(f'{overall:.3f}')}"))

    # ── Save JSON report ──────────────────────────────────────────────────────
    report = {
        "timestamp":   datetime.now().isoformat(),
        "summary":     summary,
        "overall":     overall if overall_scores else 0,
        "cases":       case_reports,
    }

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(dim(f"\n  Report saved → {report_path}"))

    print(bold(f"\n{'═'*64}\n"))
    return report


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt(score: float, invert: bool = False) -> str:
    """Colour-format a 0-1 score."""
    if invert:
        # Lower = better (e.g. hallucination rate)
        col = green if score <= 0.1 else yellow if score <= 0.3 else red
        return col(f"{score:.2f}")
    col = green if score >= 0.7 else yellow if score >= 0.4 else red
    return col(f"{score:.2f}")


def _progress_bar(score: float, width: int = 20) -> str:
    filled = round(score * width)
    bar    = "█" * filled + "░" * (width - filled)
    return f"[{bar}]"


# ---------------------------------------------------------------------------
# Manual test guide (prints without running API)
# ---------------------------------------------------------------------------

def print_manual_guide():
    print(bold("\n── Manual Test Guide ────────────────────────────────────────────"))
    print("Run these in the frontend chat or with curl:\n")

    groups = {
        "Search Queries": [c for c in TEST_CASES if c["query_type"] == "search" and "memory_sequence" not in c],
        "Price Insights": [c for c in TEST_CASES if c["query_type"] == "insights"],
        "Chat / Conversation": [c for c in TEST_CASES if c["query_type"] == "chat"],
        "Memory Follow-ups (run in order)": sorted(
            [c for c in TEST_CASES if "memory_sequence" in c],
            key=lambda c: c["memory_sequence"]
        ),
    }

    for group, cases in groups.items():
        print(bold(f"\n  {group}"))
        print("  " + "─" * 50)
        for case in cases:
            print(f"  [{case['id']}] {yellow(case['query'])}")
            if case.get("answer_must_contain"):
                print(f"       ✓ Answer should mention: {case['answer_must_contain']}")
            if case.get("answer_must_not_contain"):
                print(f"       ✗ Answer must NOT mention: {case['answer_must_not_contain']}")
            if case.get("expected_city"):
                filters = []
                if case.get("expected_city"): filters.append(f"city={case['expected_city']}")
                if case.get("expected_max"):  filters.append(f"price≤${case['expected_max']:,}")
                if case.get("expected_bed"):  filters.append(f"bed≥{case['expected_bed']}")
                print(f"       📋 Results should match: {filters}")
            print()

    print(bold("\n  Curl examples:"))
    print(dim("  # Reset memory first"))
    print('  curl -X POST http://localhost:8000/reset')
    print(dim("\n  # Run a search query"))
    print('  curl -X POST http://localhost:8000/ask \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"query": "3 bedroom house in Chicago under 500000", "k": 5}\'')
    print(dim("\n  # Check context_used (memory test)"))
    print('  curl -X POST http://localhost:8000/ask \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"query": "cheaper", "k": 5}\' | python -m json.tool')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EstateAI RAG Evaluation Suite")
    parser.add_argument(
        "--metric", default="all",
        choices=["all", "faithfulness", "mrr", "fluency", "correctness", "recall", "hallucination"],
        help="Run only a specific metric (default: all)"
    )
    parser.add_argument(
        "--manual", action="store_true",
        help="Pause after each case for human review"
    )
    parser.add_argument(
        "--guide", action="store_true",
        help="Print the manual test guide without running any tests"
    )
    args = parser.parse_args()

    if args.guide:
        print_manual_guide()
    else:
        run_evaluation(manual=args.manual, metric_filter=args.metric)
