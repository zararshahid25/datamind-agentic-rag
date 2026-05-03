"""
memory.py
---------
Two memory classes for the RealEstateAgent:

  ConversationMemory — rolling window of last N messages (unchanged)
  EntityMemory       — tracks key entities across the conversation:
                       cities, price ranges, bed/bath counts, last intent

EntityMemory makes follow-up queries ("cheaper", "other locations",
"similar") much more reliable because the agent always knows what was
discussed, even if the rolling window has pushed that message out.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════════
# ConversationMemory — unchanged from original
# ═══════════════════════════════════════════════════════════════════════════════

class ConversationMemory:
    """
    Rolling in-memory conversation history.
    Stores the last `max_messages` exchanges in a deque.

    Parameters
    ----------
    max_messages : Maximum number of messages to retain (default 20).
                   Increased from 10 → 20 for better follow-up context.
    """

    def __init__(self, max_messages: int = 20) -> None:
        self.max_messages = max_messages
        self._history: deque[dict] = deque(maxlen=max_messages)

    # ── Public API ─────────────────────────────────────────────────────────────

    def add_user_message(self, text: str) -> None:
        self._history.append({"role": "user", "content": text.strip()})

    def add_assistant_message(self, text: str) -> None:
        self._history.append({"role": "assistant", "content": text.strip()})

    def get_history(self) -> list[dict]:
        """Return full history as a list, oldest first."""
        return list(self._history)

    def clear(self) -> None:
        """Wipe all stored messages."""
        self._history.clear()

    # ── Convenience ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._history)

    def __repr__(self) -> str:
        return f"ConversationMemory(messages={len(self._history)}, max={self.max_messages})"


# ═══════════════════════════════════════════════════════════════════════════════
# EntityMemory — NEW, additive class
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SearchContext:
    """
    Snapshot of one complete search interaction.
    Stored in the EntityMemory history so the agent can reference past searches.
    """
    query:      str
    city:       Optional[str]   = None
    min_price:  Optional[float] = None
    max_price:  Optional[float] = None
    bed:        Optional[int]   = None
    bath:       Optional[float] = None
    result_count: int           = 0
    intent:     str             = "search"   # "search" | "insights" | "chat"


class EntityMemory:
    """
    Tracks structured entities across the conversation.

    Unlike ConversationMemory (which stores raw text), EntityMemory
    stores extracted facts — cities, price ranges, bedroom counts —
    so the agent can build precise follow-up queries even when the
    rolling text window has moved on.

    Usage in agent.py
    -----------------
        self.entity_memory = EntityMemory()

        # After a successful search:
        self.entity_memory.update_from_results(query, results, intent)

        # When building a follow-up query:
        ctx = self.entity_memory.get_current_context()
        city = ctx.city            # most recent city
        max_p = ctx.max_price      # most recent max price
        recent = self.entity_memory.get_recent_cities(n=3)  # last N cities
    """

    def __init__(self, max_history: int = 10) -> None:
        """
        Parameters
        ----------
        max_history : How many SearchContext snapshots to keep.
        """
        self.max_history = max_history
        self._history: deque[SearchContext] = deque(maxlen=max_history)

        # Fast-access current values (always the most recent)
        self._current: SearchContext = SearchContext(query="")

    # ── Update from search results ─────────────────────────────────────────────

    def update_from_results(
        self,
        query:   str,
        results: list[dict],
        intent:  str = "search",
    ) -> None:
        """
        Extract city, price range, bed/bath from search results and store
        a SearchContext snapshot.

        Called by the agent after every successful search.
        """
        if not results:
            return

        prices = [
            float(r["metadata"]["price"])
            for r in results
            if r.get("metadata", {}).get("price")
        ]
        cities = list({
            r["metadata"]["city"]
            for r in results
            if r.get("metadata", {}).get("city")
        })
        beds = [
            int(r["metadata"]["bed"])
            for r in results
            if r.get("metadata", {}).get("bed")
        ]
        baths = [
            float(r["metadata"]["bath"])
            for r in results
            if r.get("metadata", {}).get("bath")
        ]

        ctx = SearchContext(
            query        = query,
            city         = cities[0] if cities else None,
            min_price    = min(prices) if prices else None,
            max_price    = max(prices) if prices else None,
            bed          = round(sum(beds) / len(beds)) if beds else None,
            bath         = round(sum(baths) / len(baths), 1) if baths else None,
            result_count = len(results),
            intent       = intent,
        )

        self._history.append(ctx)
        self._current = ctx

    def update_from_query(self, query: str, intent: str = "search") -> None:
        """
        Lightweight update when no results are available yet
        (e.g., recording a chat turn).
        Only updates intent, doesn't overwrite city/price.
        """
        self._current = SearchContext(
            query       = query,
            city        = self._current.city,
            min_price   = self._current.min_price,
            max_price   = self._current.max_price,
            bed         = self._current.bed,
            bath        = self._current.bath,
            result_count= 0,
            intent      = intent,
        )

    # ── Read current context ───────────────────────────────────────────────────

    def get_current_context(self) -> SearchContext:
        """Return the most recently stored SearchContext."""
        return self._current

    def get_last_search(self) -> Optional[SearchContext]:
        """
        Return the most recent SearchContext with intent='search'.
        Useful to skip over chat turns when building follow-up queries.
        """
        for ctx in reversed(list(self._history)):
            if ctx.intent == "search":
                return ctx
        return None

    def get_recent_cities(self, n: int = 3) -> list[str]:
        """
        Return the last N distinct cities that appeared in search results.
        Useful for "other locations" follow-ups — agent can suggest alternatives.
        """
        seen  = []
        found = set()
        for ctx in reversed(list(self._history)):
            if ctx.city and ctx.city not in found:
                seen.append(ctx.city)
                found.add(ctx.city)
            if len(seen) >= n:
                break
        return seen

    def has_context(self) -> bool:
        """True if at least one search has been recorded."""
        return bool(self._history)

    # ── Context summary string for prompt injection ────────────────────────────

    def to_context_string(self) -> str:
        """
        Returns a compact summary string for injecting into LLM prompts.

        Example:
            "Last search: Chicago | price $120k–$425k | 3 bed"
        """
        ctx = self._current
        if not ctx.query:
            return ""

        parts = []
        if ctx.city:
            parts.append(ctx.city)
        if ctx.min_price and ctx.max_price:
            parts.append(f"${ctx.min_price/1000:.0f}k–${ctx.max_price/1000:.0f}k")
        elif ctx.max_price:
            parts.append(f"under ${ctx.max_price/1000:.0f}k")
        if ctx.bed:
            parts.append(f"{ctx.bed} bed")

        if not parts:
            return f"Last query: {ctx.query}"
        return "Last search: " + " | ".join(parts)

    # ── Clear ──────────────────────────────────────────────────────────────────

    def clear(self) -> None:
        """Reset all entity memory."""
        self._history.clear()
        self._current = SearchContext(query="")

    # ── Convenience ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._history)

    def __repr__(self) -> str:
        ctx = self._current
        return (
            f"EntityMemory("
            f"searches={len(self._history)}, "
            f"city={ctx.city!r}, "
            f"price=${ctx.min_price or 0:,.0f}–${ctx.max_price or 0:,.0f}, "
            f"bed={ctx.bed})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Demo
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("── ConversationMemory demo ──────────────────────────────────────")
    conv = ConversationMemory(max_messages=6)

    exchanges = [
        ("3 bedroom house in Chicago under 500000",
         "Solid options in Chicago — a 3-bed at $269k is great value."),
        ("what about Dallas?",
         "Dallas is cheaper — 3-beds start around $150k."),
        ("is it expensive there?",
         "Dallas averages around $156k — very affordable."),
        ("show me something in Atlanta",
         "Found 5 properties in Atlanta ranging from $145k to $225k."),
    ]

    for user_msg, assistant_msg in exchanges:
        conv.add_user_message(user_msg)
        conv.add_assistant_message(assistant_msg)

    print(f"State: {conv}")
    for msg in conv.get_history():
        print(f"  [{msg['role']:>9}] {msg['content'][:60]}")

    print("\n── EntityMemory demo ────────────────────────────────────────────")
    em = EntityMemory()

    # Simulate what agent does after a Chicago search
    fake_chicago_results = [
        {"metadata": {"city": "Chicago", "state": "Illinois", "price": 130000.0, "bed": 3, "bath": 1.0}},
        {"metadata": {"city": "Chicago", "state": "Illinois", "price": 269900.0, "bed": 3, "bath": 2.0}},
        {"metadata": {"city": "Chicago", "state": "Illinois", "price": 425000.0, "bed": 4, "bath": 3.0}},
    ]
    em.update_from_results("3 bedroom house in Chicago under 500000", fake_chicago_results)
    print(f"After Chicago search: {em}")
    print(f"  Context string: {em.to_context_string()}")

    # Simulate a Dallas search
    fake_dallas_results = [
        {"metadata": {"city": "Dallas", "state": "Texas", "price": 150000.0, "bed": 3, "bath": 2.0}},
        {"metadata": {"city": "Dallas", "state": "Texas", "price": 180000.0, "bed": 4, "bath": 2.0}},
    ]
    em.update_from_results("cheap house in Dallas", fake_dallas_results)
    print(f"\nAfter Dallas search: {em}")
    print(f"  Recent cities: {em.get_recent_cities(n=3)}")
    print(f"  Last search: {em.get_last_search()}")
    print(f"  Has context: {em.has_context()}")

    em.clear()
    print(f"\nAfter clear: {em}  has_context={em.has_context()}")