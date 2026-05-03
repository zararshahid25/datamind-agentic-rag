# eval/test_rag_eval.py
# Runs evaluation across all 3 datasets and scores 6 metrics

import requests
import time
import sys
from eval_cases import EVAL_CASES

BASE = "http://127.0.0.1"

# ── METRIC HELPERS ───────────────────────────────────────────

def score_context_recall(results, case):
    """Did we retrieve results matching the expected metadata field/value?"""
    if not results:
        return 0.0
    field = case.get("expected_meta_field")
    value = case.get("expected_meta_value", "").lower()
    if not field or not value:
        return 1.0  # not applicable
    hits = 0
    for r in results:
        meta = r.get("metadata", {})
        field_val = str(meta.get(field, "")).lower()
        if value.lower() in field_val:
            hits += 1
    return round(hits / len(results), 2)

def score_correctness(answer, case):
    """Does the answer mention the expected keywords?"""
    if not answer:
        return 0.0
    answer_lower = answer.lower()
    keywords = case.get("expected_in_answer", [])
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return round(hits / len(keywords), 2)

def score_faithfulness(answer, results):
    """Does the answer only mention prices/values that exist in results?"""
    if not results or not answer:
        return 1.0
    import re
    # Extract numbers from answer
    answer_numbers = set(re.findall(r'\b\d{4,7}\b', answer))
    if not answer_numbers:
        return 1.0
    # Extract numbers from results
    result_text = " ".join([
        " ".join(str(v) for v in r.get("metadata", {}).values())
        for r in results
    ])
    result_numbers = set(re.findall(r'\b\d{4,7}\b', result_text))
    # Check how many answer numbers exist in results
    verified = sum(1 for n in answer_numbers if n in result_numbers)
    return round(verified / len(answer_numbers), 2) if answer_numbers else 1.0

def score_fluency(answer):
    """Is the answer well-formed? Checks length and structure."""
    if not answer:
        return 0.0
    words = answer.split()
    if len(words) < 5:
        return 0.2
    if len(words) < 15:
        return 0.6
    if len(words) > 300:
        return 0.7  # too long
    return 1.0

def score_hallucination(answer, results, case):
    """Did the agent invent a city/category not in results?"""
    if not results or not answer:
        return 0.0
    answer_lower = answer.lower()
    # Check if expected value is mentioned AND exists in results
    expected = case.get("expected_meta_value", "").lower()
    field    = case.get("expected_meta_field")
    if not expected or not field:
        return 0.0
    result_values = [
        str(r.get("metadata", {}).get(field, "")).lower()
        for r in results
    ]
    # If answer mentions the city but results don't have it — hallucination
    if expected in answer_lower:
        if not any(expected in rv for rv in result_values):
            return 1.0  # hallucinated
    return 0.0

def score_mrr(results, case):
    """Mean Reciprocal Rank — is the best match in position 1 or 2?"""
    if not results:
        return 0.0
    field = case.get("expected_meta_field")
    value = case.get("expected_meta_value", "").lower()
    if not field or not value:
        return 1.0
    for rank, r in enumerate(results, start=1):
        meta = r.get("metadata", {})
        field_val = str(meta.get(field, "")).lower()
        if value.lower() in field_val:
            return round(1 / rank, 2)
    return 0.0

# ── RUNNER ───────────────────────────────────────────────────

def run_case(case):
    port = case["port"]
    url  = f"{BASE}:{port}/ask"
    try:
        t0  = time.time()
        res = requests.post(url, json={"query": case["query"], "k": 5}, timeout=30)
        ms  = round((time.time() - t0) * 1000)
        if res.status_code != 200:
            return None, ms, f"HTTP {res.status_code}"
        data = res.json()
        return data, ms, None
    except Exception as e:
        return None, 0, str(e)

def run_eval():
    print("\n" + "="*60)
    print("  DataMind — RAG Evaluation Suite")
    print("="*60)

    all_scores = {
        "context_recall": [],
        "correctness":    [],
        "faithfulness":   [],
        "fluency":        [],
        "hallucination":  [],
        "mrr":            [],
    }

    for case in EVAL_CASES:
        time.sleep(3)
        print(f"\n[{case['id']}] {case['dataset']} — {case['query'][:50]}")
        data, ms, err = run_case(case)

        if err or not data:
            print(f"  ✗ FAILED: {err}")
            for k in all_scores:
                all_scores[k].append(0.0)
            continue

        answer  = data.get("answer", "")
        results = data.get("results", [])

        cr  = score_context_recall(results, case)
        co  = score_correctness(answer, case)
        fa  = score_faithfulness(answer, results)
        fl  = score_fluency(answer)
        hal = score_hallucination(answer, results, case)
        mrr = score_mrr(results, case)

        all_scores["context_recall"].append(cr)
        all_scores["correctness"].append(co)
        all_scores["faithfulness"].append(fa)
        all_scores["fluency"].append(fl)
        all_scores["hallucination"].append(hal)
        all_scores["mrr"].append(mrr)

        print(f"  Latency       : {ms}ms")
        print(f"  Answer        : {answer[:80]}...")
        print(f"  Results count : {len(results)}")
        print(f"  Context Recall: {cr}")
        print(f"  Correctness   : {co}")
        print(f"  Faithfulness  : {fa}")
        print(f"  Fluency       : {fl}")
        print(f"  Hallucination : {hal}")
        print(f"  MRR           : {mrr}")

    # ── FINAL SUMMARY ─────────────────────────────────────────
    def avg(lst):
        return round(sum(lst) / len(lst), 3) if lst else 0.0

    print("\n" + "="*60)
    print("  FINAL SCORES (averaged across all test cases)")
    print("="*60)
    print(f"  Context Recall  : {avg(all_scores['context_recall'])}")
    print(f"  Correctness     : {avg(all_scores['correctness'])}")
    print(f"  Faithfulness    : {avg(all_scores['faithfulness'])}")
    print(f"  Fluency         : {avg(all_scores['fluency'])}")
    print(f"  Hallucination   : {avg(all_scores['hallucination'])}  (lower is better)")
    print(f"  MRR             : {avg(all_scores['mrr'])}")
    print("="*60 + "\n")

if __name__ == "__main__":
    run_eval()