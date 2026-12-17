"""Feature 5: market and valuation intelligence — evidence first, no invented prices.

1. Web research (provider web-search tool) with a TEXT description of the fabric; the photo is not sent.
2. Structured extraction of comparable listings from the research notes.
3. Validation in code: a comparable is kept only if its URL was actually returned by the search, and its price is
   positive with a currency and unit. An indicative range is computed here (not by the LLM) and only when at least
   ``MIN_COMPARABLES`` listings share currency, unit and price type. Otherwise the result says evidence is
   insufficient. No price is ever derived from the image alone.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from backend.llm.client import LLMProvider, ResearchResult
from backend.llm.context import FabricRecord
from backend.llm.images import TextPart
from backend.llm.prompts import MARKET_EXTRACT_SYSTEM, MARKET_SEARCH_SYSTEM
from backend.llm.schemas import MarketComparable, MarketExtraction

MIN_COMPARABLES = 3


@dataclass
class PriceRange:
    low: float
    high: float
    currency: str
    unit: str
    price_type: str
    n: int
    method: str


@dataclass
class MarketIntelligence:
    status: str                                    # "indicative_range" | "insufficient_evidence" | "no_results"
    query: str
    comparables: list[MarketComparable] = field(default_factory=list)
    rejected: int = 0                              # comparables dropped by validation
    price_range: PriceRange | None = None
    reasoning: str = ""
    limitations: list[str] = field(default_factory=list)
    sources_returned: int = 0
    search_errors: list[str] = field(default_factory=list)
    searched_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))


def _norm(url: str) -> str:
    try:
        s = urlsplit(url.strip())
        return urlunsplit((s.scheme.lower(), s.netloc.lower(), s.path.rstrip("/"), s.query, ""))
    except ValueError:
        return url.strip()


def describe_for_search(record: FabricRecord) -> str:
    """Text-only description used for the search (no image, no user data)."""
    bits = []
    ident = record.identification
    if ident is not None:
        bits.append(f"{ident.predicted_category} ({ident.construction}, {ident.weave_or_knit})")
        bits.append(f"colour/pattern: {ident.colour_description}")
        mats = ", ".join(m.material for m in ident.possible_materials)
        if mats:
            bits.append(f"possible materials (visual, unverified): {mats}")
    comp = record.model_results.get("composition", {})
    if comp.get("status") == "available":
        bits.append(f"cotton content category from an image model (unverified): {comp['predicted']}")
    if record.gsm_value is not None:
        bits.append(f"approximate weight from an image model (unverified): about {record.gsm_value:.0f} g/m²")
    return "; ".join(bits) or "fabric of unknown type"


def validate(extraction: MarketExtraction, research: ResearchResult) -> tuple[list[MarketComparable], int]:
    allowed = {_norm(s.url) for s in research.sources} | {_norm(u) for u in research.cited_urls}
    kept, rejected = [], 0
    for c in extraction.comparables:
        ok = (_norm(c.url) in allowed and c.price > 0 and c.currency.strip() and c.unit.strip())
        if ok:
            kept.append(c)
        else:
            rejected += 1
    return kept, rejected


def indicative_range(comparables: list[MarketComparable]) -> PriceRange | None:
    groups: dict[tuple, list[float]] = defaultdict(list)
    for c in comparables:
        groups[(c.currency.strip().upper(), c.unit.strip().lower(), c.price_type)].append(c.price)
    if not groups:
        return None
    (cur, unit, ptype), prices = max(groups.items(), key=lambda kv: len(kv[1]))
    if len(prices) < MIN_COMPARABLES:
        return None
    prices = sorted(prices)
    if len(prices) >= 5:
        q = statistics.quantiles(prices, n=4)
        return PriceRange(q[0], q[2], cur, unit, ptype, len(prices), "interquartile range of comparable listings")
    return PriceRange(prices[0], prices[-1], cur, unit, ptype, len(prices), "min–max of comparable listings")


def market_research(provider: LLMProvider, record: FabricRecord, max_searches: int = 5) -> MarketIntelligence:
    query = describe_for_search(record)
    research = provider.web_research(system=MARKET_SEARCH_SYSTEM, max_searches=max_searches,
                                     prompt=f"Find current market prices for fabric comparable to: {query}")
    if not research.sources:
        return MarketIntelligence("no_results", query, search_errors=research.errors,
                                  reasoning="The web search returned no results, so no valuation is possible.",
                                  limitations=["No market data was retrieved."])
    source_list = "\n".join(f"- {s.url} | {s.title} | page age: {s.page_age or 'unknown'}" for s in research.sources)
    extraction = provider.structured(system=MARKET_EXTRACT_SYSTEM, schema=MarketExtraction, parts=[
        TextPart(f"Fabric description: {query}"),
        TextPart(f"Research notes:\n{research.text or '(none)'}"),
        TextPart(f"Source list (only these URLs are valid):\n{source_list}")])
    kept, rejected = validate(extraction, research)
    rng = indicative_range(kept)
    limitations = list(extraction.limitations) + [
        "Listings describe new or resale goods; they do not establish this sample's original cost or condition value.",
        "Matching is based on an unverified visual description and image-model estimates.",
    ]
    return MarketIntelligence("indicative_range" if rng else "insufficient_evidence", query, kept, rejected, rng,
                              extraction.reasoning, limitations, len(research.sources), research.errors)
