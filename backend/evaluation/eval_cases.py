"""
eval_cases.py
-------------
Ground truth test cases for the Agentic RAG evaluation suite.

Each case defines:
- query         : natural language input
- expected_city : city that should appear in results (None = no filter)
- expected_max  : maximum price that results should respect (None = no filter)
- expected_min  : minimum price (None = no filter)
- expected_bed  : minimum bedrooms (None = no filter)
- answer_must_contain : keywords the answer MUST mention
- answer_must_not_contain : phrases that signal hallucination
- relevant_threshold : min score to count a result as "relevant" (for MRR)
- query_type    : "search" | "insights" | "chat"
- notes         : human-readable description
"""

TEST_CASES = [

    # ── SEARCH QUERIES ────────────────────────────────────────────────────────

    {
        "id":         "S01",
        "query":      "3 bedroom house in Chicago under 500000",
        "query_type": "search",
        "expected_city":  "Chicago",
        "expected_max":   500_000,
        "expected_min":   None,
        "expected_bed":   3,
        "answer_must_contain":     ["Chicago"],
        "answer_must_not_contain": ["Seattle", "New York", "Los Angeles"],
        "relevant_threshold":       0.40,
        "notes": "Core search — city + price + bed filter",
    },

    {
        "id":         "S02",
        "query":      "cheap house in Dallas",
        "query_type": "search",
        "expected_city":  "Dallas",
        "expected_max":   250_000,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     ["Dallas"],
        "answer_must_not_contain": ["Chicago", "Atlanta"],
        "relevant_threshold":       0.40,
        "notes": "Budget search — city only, price inferred from 'cheap'",
    },

    {
        "id":         "S03",
        "query":      "affordable 2 bed home in Atlanta",
        "query_type": "search",
        "expected_city":  "Atlanta",
        "expected_max":   300_000,
        "expected_min":   None,
        "expected_bed":   2,
        "answer_must_contain":     ["Atlanta"],
        "answer_must_not_contain": ["Dallas", "Chicago"],
        "relevant_threshold":       0.40,
        "notes": "Affordable + city + bed count",
    },

    {
        "id":         "S04",
        "query":      "4 bedroom house in Houston under 400000",
        "query_type": "search",
        "expected_city":  "Houston",
        "expected_max":   400_000,
        "expected_min":   None,
        "expected_bed":   4,
        "answer_must_contain":     ["Houston"],
        "answer_must_not_contain": ["Chicago", "Dallas"],
        "relevant_threshold":       0.40,
        "notes": "City + bed + price filter",
    },

    {
        "id":         "S05",
        "query":      "house in Miami under 300000",
        "query_type": "search",
        "expected_city":  "Miami",
        "expected_max":   300_000,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     [],   # Miami may not be in dataset, fallback ok
        "answer_must_not_contain": [],
        "relevant_threshold":       0.35,
        "notes": "City + price, smaller dataset city — tests fallback",
    },

    # ── PRICE INSIGHTS ────────────────────────────────────────────────────────

    {
        "id":         "I01",
        "query":      "average price for homes in Chicago",
        "query_type": "insights",
        "expected_city":  "Chicago",
        "expected_max":   None,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     ["average", "$"],
        "answer_must_not_contain": ["Seattle", "no properties"],
        "relevant_threshold":       0.35,
        "notes": "Price insights — must return average price figure",
    },

    {
        "id":         "I02",
        "query":      "is it expensive to buy in Dallas?",
        "query_type": "insights",
        "expected_city":  "Dallas",
        "expected_max":   None,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     ["$"],
        "answer_must_not_contain": ["no properties", "cannot"],
        "relevant_threshold":       0.35,
        "notes": "Market analysis question",
    },

    {
        "id":         "I03",
        "query":      "price analysis for homes in Atlanta",
        "query_type": "insights",
        "expected_city":  "Atlanta",
        "expected_max":   None,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     ["average", "$"],
        "answer_must_not_contain": ["no properties"],
        "relevant_threshold":       0.35,
        "notes": "Explicit price analysis request",
    },

    # ── CONVERSATIONAL / CHAT ─────────────────────────────────────────────────

    {
        "id":         "C01",
        "query":      "hi",
        "query_type": "chat",
        "expected_city":  None,
        "expected_max":   None,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     [],
        "answer_must_not_contain": ["No matching properties", "I found 0"],
        "relevant_threshold":       0.0,
        "notes": "Greeting — should get a friendly response, no property results",
    },

    {
        "id":         "C02",
        "query":      "nah",
        "query_type": "chat",
        "expected_city":  None,
        "expected_max":   None,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     [],
        "answer_must_not_contain": ["No matching properties"],
        "relevant_threshold":       0.0,
        "notes": "Rejection — should respond conversationally",
    },

    {
        "id":         "C03",
        "query":      "what is the capital of France?",
        "query_type": "chat",
        "expected_city":  None,
        "expected_max":   None,
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     ["real estate", "properties", "location"],
        "answer_must_not_contain": ["Paris"],
        "relevant_threshold":       0.0,
        "notes": "Off-topic — should redirect to real estate",
    },

    # ── MEMORY / FOLLOW-UP ────────────────────────────────────────────────────
    # These must be run IN SEQUENCE (they depend on prior context)

    {
        "id":         "M01",
        "query":      "3 bedroom house in Chicago under 400000",
        "query_type": "search",
        "expected_city":  "Chicago",
        "expected_max":   400_000,
        "expected_min":   None,
        "expected_bed":   3,
        "answer_must_contain":     ["Chicago"],
        "answer_must_not_contain": [],
        "relevant_threshold":       0.40,
        "notes": "Memory test Step 1 — set context",
        "memory_sequence": 1,
    },

    {
        "id":         "M02",
        "query":      "cheaper",
        "query_type": "search",
        "expected_city":  "Chicago",   # should remember city from M01
        "expected_max":   320_000,     # should be lower than M01 max
        "expected_min":   None,
        "expected_bed":   None,
        "answer_must_contain":     [],
        "answer_must_not_contain": ["Dallas", "Atlanta"],
        "relevant_threshold":       0.35,
        "notes": "Memory test Step 2 — follow-up depends on prior city",
        "memory_sequence": 2,
    },
]


# ── Faithfulness test cases ───────────────────────────────────────────────────
# These are used to check if the answer is grounded in retrieved context.
# We provide a sample answer + context and check for hallucinated facts.

FAITHFULNESS_CASES = [
    {
        "id": "F01",
        "context": [
            "brokered_by: 19139 | price: 130000 | bed: 3 | bath: 1 | city: Chicago | state: Illinois",
            "brokered_by: 32324 | price: 220000 | bed: 4 | bath: 2 | city: Chicago | state: Illinois",
        ],
        "answer": "There are solid options in Chicago. A 3-bed at $130,000 is very affordable, and a 4-bed at $220,000 offers more space.",
        "is_faithful": True,
        "notes": "Answer sticks to context facts",
    },
    {
        "id": "F02",
        "context": [
            "brokered_by: 19139 | price: 130000 | bed: 3 | bath: 1 | city: Chicago | state: Illinois",
        ],
        "answer": "Great options in Chicago! A 5-bed at $180,000 with a swimming pool is available.",
        "is_faithful": False,
        "notes": "Answer hallucinated 5-bed, $180k, swimming pool — none in context",
    },
    {
        "id": "F03",
        "context": [
            "brokered_by: 946 | price: 400000 | bed: 3 | bath: 3 | city: Chicago | state: Illinois",
            "brokered_by: 91364 | price: 145000 | bed: 3 | bath: 2 | city: Chicago | state: Illinois",
        ],
        "answer": "In Chicago, prices range from $145,000 to $400,000 for 3-bedroom homes.",
        "is_faithful": True,
        "notes": "Answer correctly summarizes price range from context",
    },
]
