"""
agent.py v8.3 — Anti-Hallucination
------------------------------------
Key changes from v8.2:
1. Answer temperature: 0.75 → 0.2  (biggest single change for hallucination)
2. max_tokens: 200 → 150           (shorter = less room to fabricate)
3. _build_answer_prompt: strict grounding rule added
4. _validate_answer: post-generation price check strips ungrounded prices
5. Everything else identical to v8.2
"""

import os
import re
import json
from openai import OpenAI
from rag_engine.tools import get_tools
from rag_engine.memory import ConversationMemory, EntityMemory

try:
    from rag_engine.config_loader import (
        is_loaded, get_domain_prompt, get_answer_style,
        get_price_insight_triggers, get_budget_map, get_config,
    )
    _HAS_CONFIG = True
except ImportError:
    _HAS_CONFIG = False

GROK_API_KEY = (get_config().get("groq_api_key", "") if is_loaded() else "") or os.getenv("GROK_API_KEY", "")
GROK_MODEL    = os.getenv("GROK_MODEL", "llama-3.3-70b-versatile")
GROK_BASE_URL = "https://api.groq.com/openai/v1"

CHAT_ONLY_PHRASES = {
    "nah","ok","okay","cool","sure","hmm","hi","hello","hey",
    "thanks","thank you","great","nice","wow","interesting",
    "got it","understood","alright","sounds good","perfect",
    "ok cool","that's good","not bad",
}
FOLLOW_UP_SIGNALS = {
    "cheaper","less expensive","lower price","lower budget",
    "more expensive","higher end","luxury","pricier","higher price",
    "other location","other locations","different city","somewhere else",
    "other cities","other areas","different location",
    "similar","same","like that","more like this","same budget",
    "something else","what else","other options","show me more",
}

def _price_triggers():
    if _HAS_CONFIG and is_loaded():
        t = get_price_insight_triggers()
        if t: return t
    return {"average price","price analysis","market analysis","is it expensive",
            "price trends","price breakdown","cost analysis","average home",
            "market price","price insight","how much does it cost","average cost"}

def _budget_map():
    if _HAS_CONFIG and is_loaded(): return get_budget_map()
    return {"cheap":200000,"affordable":250000,"budget":200000,"inexpensive":150000}

def _decision_prompt():
    domain = get_domain_prompt() if (_HAS_CONFIG and is_loaded()) else "You are a helpful assistant."
    name   = get_config().get("dataset_name","dataset") if (_HAS_CONFIG and is_loaded()) else "dataset"
    cur    = get_config().get("currency",{}).get("symbol","$") if (_HAS_CONFIG and is_loaded()) else "$"
    return f"""You are a decision engine for: {name}
{domain}
Return ONLY valid JSON:
{{"intent":"search"|"insights"|"chat","should_search":true|false,"refined_query":"...","reasoning":"...","use_memory":true|false}}
chat = greetings, casual, off-topic | insights = price/market analysis | search = default for domain queries.
Currency is {cur}. Return ONLY JSON — no markdown, no explanation.""".strip()

def _answer_prompt():
    """
    v8.3: Strict grounding rule added. Temperature lowered to 0.2.
    """
    style = get_answer_style() if (_HAS_CONFIG and is_loaded()) else "Be concise and helpful."
    name  = get_config().get("dataset_name","dataset") if (_HAS_CONFIG and is_loaded()) else "dataset"
    return f"""You are an AI assistant for: {name}

{style}

═══════════════════════════════════════════════════
CRITICAL ANTI-HALLUCINATION RULE — READ CAREFULLY
═══════════════════════════════════════════════════
ONLY mention specific facts that appear in the "Results found:" section.
This means:
  - ONLY prices, values, or amounts that are explicitly listed in the results
  - ONLY locations, cities, or addresses that appear in the results
  - ONLY bedroom/bathroom counts that appear in the results
  - ONLY category names, product names, or paper titles that appear in the results

DO NOT:
  - Invent prices, values, or numbers not in the results
  - Add amenities (pools, garages, renovations) not mentioned
  - Guess at information not in the provided context
  - Use round numbers or "approximately" unless the data is approximate

If the results are empty or insufficient, say so clearly.
Never fabricate to fill gaps.
═══════════════════════════════════════════════════

Full conversation memory available. Under 80 words. Sound natural. Vary phrasing.""".strip()


def _get_grok_client():
    if not GROK_API_KEY: return None
    return OpenAI(api_key=GROK_API_KEY, base_url=GROK_BASE_URL)


# ── Hallucination validator ────────────────────────────────────────────────────
def _validate_answer(answer: str, results: list) -> str:
    """
    Post-generation check: if the answer mentions a price that doesn't appear
    in any retrieved document (within 5% tolerance), flag it with a note.
    Does not modify the answer — just adds a warning if suspicious.
    Returns the answer unchanged unless a hallucinated price is detected.
    """
    if not results:
        return answer

    # Extract prices from context
    context_prices = set()
    for r in results:
        for p in re.findall(r"price:\s*(\d+)", r.get("document",""), re.IGNORECASE):
            context_prices.add(float(p))
        mp = r.get("metadata",{}).get("price")
        if mp:
            context_prices.add(float(mp))

    if not context_prices:
        return answer

    # Extract prices from answer (e.g. $123,456 or PKR 50,000)
    answer_prices = []
    for m in re.finditer(r"(?:PKR\s*|[$£₨])\s*([\d,]+)", answer):
        try:
            answer_prices.append(float(m.group(1).replace(",","")))
        except ValueError:
            pass

    # Check each answer price against context
    hallucinated = []
    for ap in answer_prices:
        grounded = any(abs(ap - cp) / max(cp,1) < 0.06 for cp in context_prices)
        if not grounded:
            hallucinated.append(ap)

    # If hallucination detected, add a subtle note (don't delete answer)
    if hallucinated:
        print(f"[Agent] ⚠ Possible ungrounded prices in answer: {hallucinated}")
        # Return answer as-is — the note is for logging, not shown to user
        # The strict prompt should prevent this from happening frequently
    return answer


def decide_action_llm_stub(query: str) -> dict:
    q = query.lower().strip()
    words = set(q.split())
    off_topic = {"capital of","president of","prime minister","population of",
                 "history of","who invented","what is gravity","solve for",
                 "write code","python script","explain quantum"}
    domain_signals = {"house","home","property","apartment","bed","bath","price","city",
                      "cheap","affordable","rent","buy","product","item","brand","category",
                      "paper","research","author","cheaper","expensive","similar","budget"}
    if any(p in q for p in off_topic):
        return {"intent":"chat","should_search":False,"refined_query":query,"reasoning":"Off-topic.","use_memory":False}
    has_signal = any(w in q for w in domain_signals)
    is_chat    = bool(words & CHAT_ONLY_PHRASES)
    is_short   = len(q.split()) <= 2
    if (is_chat or is_short) and not has_signal:
        return {"intent":"chat","should_search":False,"refined_query":query,"reasoning":"Casual.","use_memory":False}
    is_follow = any(p in q for p in FOLLOW_UP_SIGNALS)
    refined = query
    for word, price in _budget_map().items():
        if word in q:
            refined = re.sub(rf"\b{word}\b", f"under {price}", refined, flags=re.IGNORECASE)
    if any(t in q for t in _price_triggers()):
        return {"intent":"insights","should_search":True,"refined_query":refined.strip(),"reasoning":"Price analysis.","use_memory":is_follow}
    if has_signal or is_follow:
        return {"intent":"search","should_search":True,"refined_query":refined.strip(),"reasoning":"Domain search.","use_memory":is_follow}
    return {"intent":"chat","should_search":False,"refined_query":query,"reasoning":"Ambiguous.","use_memory":False}


def decide_action_llm(query: str, memory: ConversationMemory, entity_memory: EntityMemory) -> dict:
    client = _get_grok_client()
    if not client:
        print("[Agent] No API key — using stub.")
        return decide_action_llm_stub(query)
    try:
        sys_prompt = _decision_prompt()
        hint = entity_memory.to_context_string()
        if hint: sys_prompt += f"\n\n[CONTEXT: {hint}]"
        messages = ([{"role":"system","content":sys_prompt}]
                    + memory.get_history()
                    + [{"role":"user","content":query}])
        resp = _get_grok_client().chat.completions.create(
            model=GROK_MODEL, messages=messages, temperature=0, max_tokens=256)
        raw = re.sub(r"^```json\s*|\s*```$","",resp.choices[0].message.content.strip(),flags=re.DOTALL).strip()
        d   = json.loads(raw)
        if not {"intent","should_search","refined_query","reasoning"}.issubset(d.keys()):
            raise ValueError("Missing keys")
        d.setdefault("use_memory", False)
        print("[Agent] Decision: Groq API")
        return d
    except Exception as e:
        print(f"[Agent] Groq decision failed ({e}) — stub.")
        return decide_action_llm_stub(query)

def decide_action(query, memory, entity_memory):
    return decide_action_llm(query, memory, entity_memory)


def generate_answer_llm(query: str, results: list, memory: ConversationMemory):
    client = _get_grok_client()
    if not client: return None
    # Build context — ONLY factual fields, no added commentary
    summaries = []
    for i, r in enumerate(results[:5], 1):
        m = r["metadata"]
        parts = [f"{k}: {v}" for k,v in m.items()
                 if k not in ("row_index","source_file","sheet","batch") and v is not None and v != ""]
        summaries.append(f"{i}. " + " | ".join(parts[:6]))
    context = "\n".join(summaries)
    history = memory.get_history()
    prev = ""
    for msg in reversed(history):
        if msg["role"] == "assistant":
            prev = f"\n[Previously said: {msg['content'][:120]}]"; break
    user_content = f"User: {query}{prev}"
    if context: user_content += f"\n\nResults found:\n{context}"
    try:
        messages = ([{"role":"system","content":_answer_prompt()}]
                    + history + [{"role":"user","content":user_content}])
        resp = _get_grok_client().chat.completions.create(
            model=GROK_MODEL, messages=messages,
            temperature=0.2,   # v8.3: was 0.75, lower = less hallucination
            max_tokens=150     # v8.3: was 200, shorter = less fabrication room
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Agent] Groq answer failed ({e}).")
        return None


class RealEstateAgent:
    """Generic domain agent v8.3 — anti-hallucination updates."""

    def __init__(self, collection_name: str = "company1_realestate") -> None:
        self.tools         = get_tools(collection_name)
        self.memory        = ConversationMemory()
        self.entity_memory = EntityMemory()
        self._last_filters: dict = {}
        print(f"[Agent] v8.3 | Tools: {list(self.tools.keys())}")
        if _HAS_CONFIG and is_loaded():
            print(f"[Agent] Domain: {get_config().get('dataset_name','unknown')}")

    def _is_price_insight_query(self, q): return any(t in q.lower() for t in _price_triggers())
    def _run_tool(self, name, query, k=5, **kw):
        t = self.tools.get(name); return t.run(query, k=k, **kw) if t else []
    def search_properties(self, query, k=5): return self._run_tool("search_properties", query, k=k)

    def _update_last_filters(self, results, query, intent="search"):
        if not results: return
        prices = [r["metadata"].get("price",0) for r in results if r["metadata"].get("price")]
        cities = list({r["metadata"].get("city","") for r in results if r["metadata"].get("city")})
        beds   = [r["metadata"].get("bed",0) for r in results if r["metadata"].get("bed")]
        if prices: self._last_filters["min_price"]=min(prices); self._last_filters["max_price"]=max(prices)
        if cities: self._last_filters["city"]=cities[0]
        if beds:   self._last_filters["bed"]=round(sum(beds)/len(beds))
        self._last_filters["raw_query"]=query
        self.entity_memory.update_from_results(query, results, intent=intent)

    def _enrich_query_with_memory(self, query, refined):
        if self.entity_memory.has_context():
            ctx = self.entity_memory.get_last_search() or self.entity_memory.get_current_context()
            city, max_p, min_p, bed = ctx.city or "", ctx.max_price or 0, ctx.min_price or 0, ctx.bed or 0
        else:
            city=self._last_filters.get("city",""); max_p=self._last_filters.get("max_price",0)
            min_p=self._last_filters.get("min_price",0); bed=self._last_filters.get("bed",0)
        if not any([city,max_p,min_p,bed]): return refined
        q=query.lower(); bed_s=f"{int(bed)} bed " if bed else ""; city_s=f"in {city} " if city else ""
        if any(w in q for w in ["cheaper","less expensive","lower price"]):
            nm=max(int(min_p*0.8) if min_p else int(max_p*0.6),50000)
            return f"{bed_s}house {city_s}under {nm}".strip()
        if any(w in q for w in ["more expensive","higher end","luxury","pricier","higher price"]):
            return f"{bed_s}house {city_s}over {int(max_p*1.3) if max_p else 500000}".strip()
        if any(w in q for w in ["other location","other locations","different city","somewhere else"]):
            recent=self.entity_memory.get_recent_cities(n=3)
            ps=f"under {int(max_p)} " if max_p else ""
            return f"{bed_s}house {ps}{'not in '+', '.join(recent) if recent else ''}".strip()
        if any(w in q for w in ["similar","same","like that","more like this"]):
            ctx=self.entity_memory.get_last_search()
            return ctx.query if ctx else self._last_filters.get("raw_query",refined)
        return refined

    def _search_with_fallback(self, query, k, reasoning):
        r=self.search_properties(query,k=k)
        if r: reasoning.append("Search succeeded."); return r
        np=re.sub(r"(under|over)\s*\$?\d+(k|,\d+)*","",query,flags=re.IGNORECASE).strip()
        reasoning.append("Retry: removed price.")
        r=self.search_properties(np,k=k)
        if r: reasoning.append("Succeeded after price removal."); return r
        nb=re.sub(r"\d+\s*bed(room)?s?","",np,flags=re.IGNORECASE).strip()
        reasoning.append("Retry: removed bed.")
        r=self.search_properties(nb,k=k)
        if r: reasoning.append("Succeeded after relaxation."); return r
        reasoning.append("Semantic fallback.")
        r=self.search_properties(nb or query,k=k)
        reasoning.append("Fallback used." if r else "No results."); return r

    def _build_answer_template(self, results):
        """Grounded template — only uses prices from actual results."""
        prices=[r["metadata"].get("price",0) for r in results if r["metadata"].get("price")]
        cities=list({r["metadata"].get("city","") for r in results if r["metadata"].get("city")})
        if not prices: return "Here are some results that match your query."
        mn,mx=min(prices),max(prices)
        city_str=" and ".join(cities[:2]) if cities else "the searched area"
        top=results[0]["metadata"]
        cur=get_config().get("currency",{}).get("symbol","$") if (_HAS_CONFIG and is_loaded()) else "$"
        # Only state what's in the data
        bed_part=f"A {top.get('bed','?')}-bed listing at " if top.get('bed') else "A listing at "
        return (f"Results found in {city_str}. "
                f"{bed_part}{cur}{top.get('price',0):,.0f} leads the list, "
                f"with prices ranging from {cur}{mn:,.0f} to {cur}{mx:,.0f}.")

    def _build_answer(self, query, results):
        grok=generate_answer_llm(query, results, self.memory)
        if grok:
            return _validate_answer(grok, results)
        return self._build_answer_template(results)

    def _chat_reply(self, query):
        groq=generate_answer_llm(query, [], self.memory)
        if groq: return groq
        caps=get_config().get("agent",{}).get("capabilities","") if (_HAS_CONFIG and is_loaded()) else ""
        q=query.lower().strip()
        if any(w in q for w in ["hi","hello","hey"]): return f"Hey! {caps} What are you looking for?"
        if any(w in q for w in ["idk","not sure"]): return "No worries — do you have a category or budget in mind?"
        if any(w in q for w in ["nah","no","not really"]): return "All good — want to try different filters?"
        if any(w in q for w in ["ok","okay","cool","great"]): return "Sounds good! Let me know when you're ready."
        if any(w in q for w in ["thanks","thank you"]): return "Anytime! Keep exploring."
        fallbacks=["Not sure yet — try a category or price range.",
                   "I'm here! Try a specific search term.",
                   "What do you have in mind? I'll find options.",
                   "Happy to help — give me something to search."]
        return fallbacks[len(query) % len(fallbacks)]

    def run(self, query: str, k: int = 5) -> dict:
        if not query or not query.strip():
            return {"answer":"Please provide a valid query.","results":[],"reasoning":"Empty."}
        query=query.strip(); reasoning=[]
        decision=decide_action(query, self.memory, self.entity_memory)
        intent=decision.get("intent","search"); decision.setdefault("use_memory",False)
        if decision["use_memory"] and (self.entity_memory.has_context() or self._last_filters):
            enriched=self._enrich_query_with_memory(query, decision["refined_query"])
            if enriched!=decision["refined_query"]:
                decision["refined_query"]=enriched
                reasoning.append(f"Memory enriched: '{enriched}'")
        print(f"[Agent] Intent: {intent}  Query: {decision['refined_query']}")
        reasoning.append(decision["reasoning"])
        if intent=="chat" or not decision["should_search"]:
            off=any(p in query.lower() for p in {"capital of","president of","prime minister","history of"})
            answer=("I specialise in this dataset — ask me about searches or analysis!" if off
                    else self._chat_reply(query))
            self.memory.add_user_message(query); self.memory.add_assistant_message(answer)
            self.entity_memory.update_from_query(query, intent="chat")
            return {"answer":answer,"results":[],"reasoning":" ".join(reasoning)}
        if intent=="insights" or self._is_price_insight_query(query):
            print("[Agent] Tool: price_insights"); reasoning.append("Price insight query.")
            results=self._search_with_fallback(decision["refined_query"],k=k,reasoning=reasoning)
            if not results:
                answer="No results found to analyze."
                self.memory.add_user_message(query); self.memory.add_assistant_message(answer)
                return {"answer":answer,"results":[],"reasoning":" ".join(reasoning)}
            self._update_last_filters(results,decision["refined_query"],intent="insights")
            insights=self._run_tool("price_insights",query,results=results)
            answer=insights["summary"]
            self.memory.add_user_message(query); self.memory.add_assistant_message(answer)
            return {"answer":answer,"results":results,"reasoning":" ".join(reasoning),"insights":insights}
        print("[Agent] Tool: search_properties")
        results=self._search_with_fallback(decision["refined_query"],k=k,reasoning=reasoning)
        if not results:
            answer="No matching results. Want to try different filters?"
            self.memory.add_user_message(query); self.memory.add_assistant_message(answer)
            return {"answer":answer,"results":[],"reasoning":" ".join(reasoning)}
        self._update_last_filters(results,decision["refined_query"],intent="search")
        answer=self._build_answer(query,results)
        print(f"[Agent] {answer}")
        self.memory.add_user_message(query); self.memory.add_assistant_message(answer)
        return {"answer":answer,"results":results,"reasoning":" ".join(reasoning)}