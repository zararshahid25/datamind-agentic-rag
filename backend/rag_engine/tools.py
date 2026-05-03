"""
tools.py
--------
Tool system for the RealEstateAgent.
Add new tools here — agent picks them up automatically.

Usage
-----
    from rag_engine.tools import get_tools

    tools = get_tools("company1_realestate")
    result = tools["search_properties"].run("3 bed house in Chicago")
"""

from abc import ABC, abstractmethod
from rag_engine.search_engine import SearchEngine


# ---------------------------------------------------------------------------
# Base Tool
# ---------------------------------------------------------------------------

class Tool(ABC):
    """
    Abstract base class for all agent tools.

    To add a new tool:
    1. Subclass Tool
    2. Set name and description
    3. Implement run()
    4. Register it in get_tools()
    """

    name:        str
    description: str

    @abstractmethod
    def run(self, query: str, **kwargs) -> list[dict] | str | dict:
        """Execute the tool and return results."""
        ...

    def __repr__(self) -> str:
        return f"Tool(name={self.name!r})"


# ---------------------------------------------------------------------------
# Tool 1: SearchTool
# ---------------------------------------------------------------------------

class SearchTool(Tool):
    """
    Searches the property vector database using semantic search
    and structured metadata filters (city, price, bed, bath).
    """

    name        = "search_properties"
    description = (
        "Search for real estate properties using natural language. "
        "Supports filters for city, price range, bedrooms, and bathrooms."
    )

    def __init__(self, collection_name: str = "company1_realestate") -> None:
        self._engine = SearchEngine(collection_name)

    def run(self, query: str, k: int = 5, **kwargs) -> list[dict]:
        """
        Run a property search.

        Parameters
        ----------
        query : Natural language search query.
        k     : Number of results to return.

        Returns
        -------
        List of result dicts with document, metadata, score.
        """
        print(f"[Tool:{self.name}] Running with query: {query!r}")
        return self._engine.search(query, n_results=k)


# ---------------------------------------------------------------------------
# Tool 2: PriceInsightsTool
# ---------------------------------------------------------------------------

class PriceInsightsTool(Tool):
    """
    Analyzes prices from existing search results.
    Returns average, min, max price and a short recommendation.
    Does NOT make new DB calls — works on results already retrieved.
    """

    name        = "price_insights"
    description = (
        "Analyze property prices from search results. "
        "Returns average, min, max price and a budget recommendation."
    )

    # Price band thresholds
    _CHEAP_MAX    = 200_000
    _MODERATE_MAX = 500_000

    def run(self, query: str, results: list[dict] = None, **kwargs) -> dict:
        """
        Analyze prices from provided search results.

        Parameters
        ----------
        query   : Original user query (used for context in output).
        results : List of property dicts from SearchTool.

        Returns
        -------
        {
            "average_price":    float,
            "min_price":        float,
            "max_price":        float,
            "count":            int,
            "recommendation":   str,
            "summary":          str
        }
        """
        print(f"[Tool:{self.name}] Analyzing prices for query: {query!r}")

        if not results:
            return {
                "average_price":  0.0,
                "min_price":      0.0,
                "max_price":      0.0,
                "count":          0,
                "recommendation": "unknown",
                "summary":        "No results available to analyze.",
            }

        prices = [
            r["metadata"].get("price", 0)
            for r in results
            if r["metadata"].get("price")
        ]

        if not prices:
            return {
                "average_price":  0.0,
                "min_price":      0.0,
                "max_price":      0.0,
                "count":          len(results),
                "recommendation": "unknown",
                "summary":        "Price data not available for these properties.",
            }

        avg = sum(prices) / len(prices)
        mn  = min(prices)
        mx  = max(prices)

        # Recommendation based on average price
        if avg <= self._CHEAP_MAX:
            recommendation = "cheap"
            advice = "These are budget-friendly properties — great value for money."
        elif avg <= self._MODERATE_MAX:
            recommendation = "moderate"
            advice = "These are mid-range properties — good balance of price and quality."
        else:
            recommendation = "expensive"
            advice = "These are premium properties — expect higher quality and location."

        summary = (
            f"Based on {len(prices)} {'property' if len(prices) == 1 else 'properties'}: "
            f"average price is ${avg:,.0f}, "
            f"ranging from ${mn:,.0f} to ${mx:,.0f}. "
            f"{advice}"
        )

        return {
            "average_price":  round(avg, 2),
            "min_price":      mn,
            "max_price":      mx,
            "count":          len(prices),
            "recommendation": recommendation,
            "summary":        summary,
        }


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

def get_tools(collection_name: str = "company1_realestate") -> dict[str, Tool]:
    """
    Return all registered tools keyed by name.
    Add new Tool instances here as the system grows.

    Future tools to add here:
    - MortgageTool   — calculate mortgage estimates
    - LocationTool   — get neighborhood info
    - CompareTool    — compare two properties
    """
    tools = [
        SearchTool(collection_name),
        PriceInsightsTool(),
    ]
    return {tool.name: tool for tool in tools}