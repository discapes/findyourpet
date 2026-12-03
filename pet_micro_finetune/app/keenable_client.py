"""
Real Keenable API client for live Finnish/Nordic shelter discovery & structured intake fetching.
Uses:
  - POST https://api.keenable.ai/v1/search (discover municipal shelter pages near last-seen city)
  - POST https://api.keenable.ai/v1/fetch  (live fetch retrieval.max_age_hours=0 + JSON Schema extraction + images)
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import httpx

KEENABLE_BASE = "https://api.keenable.ai"

SHELTER_LISTING_SCHEMA = {
    "type": "object",
    "properties": {
        "shelter_name": {"type": "string"},
        "municipality": {"type": "string"},
        "contact_phone": {"type": "string"},
        "animals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "species": {"type": "string"},
                    "breed_or_color": {"type": "string"},
                    "found_location": {"type": "string"},
                    "found_date": {"type": "string"},
                    "microchip_info": {"type": "string"},
                    "intake_id": {"type": "string"},
                    "description": {"type": "string"},
                },
            },
        },
    },
}

DEFAULT_FINNISH_SHELTERS = [
    "https://tassutarha.net/loytoelaimet-ja-kodittomat",
    "https://www.hesy.fi/loytoelaimet/",
    "https://ksey.fi/loytoelaimet/",
]


class KeenableShelterClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("KEENABLE_API_KEY", "")
        self.headers = {"X-API-Key": self.api_key, "Content-Type": "application/json"}

    async def discover_shelters(
        self,
        municipality: str = "Helsinki Espoo",
        species: str = "koira",
        max_results: int = 6,
    ) -> Dict[str, Any]:
        """Discover active municipal shelter found-animal pages via Keenable Search."""
        t0 = time.perf_counter()
        query = f"löytöeläimet {species} {municipality} talteenotetut OR löydetyt"
        payload = {
            "query": query,
            "mode": "realtime",
            "max_results": max_results,
            "snippet_max_length": 1200,
            "objective": f"Find active animal shelter intake pages listing recently found lost {species} in {municipality}, Finland",
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.post(f"{KEENABLE_BASE}/v1/search", headers=self.headers, json=payload)
            r.raise_for_status()
            data = r.json()
        return {
            "query": query,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "usage": data.get("usage", {}),
            "results": [
                {
                    "title": it.get("title", ""),
                    "url": it.get("url", ""),
                    "snippet": (it.get("snippet") or "")[:400],
                    "published_at": it.get("published_at"),
                    "acquired_at": it.get("acquired_at"),
                }
                for it in data.get("results", [])
            ],
        }

    async def live_fetch_shelters(self, urls: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Live-fetch shelter pages (max_age_hours=0) with JSON Schema extraction + image URLs.
        Bypasses crawl lag so new shelter intakes appear within seconds.
        """
        t0 = time.perf_counter()
        target_urls = (urls or DEFAULT_FINNISH_SHELTERS)[:4]
        payload = {
            "urls": target_urls,
            "retrieval": {"max_age_hours": 0},
            "content": {
                "max_chars": 15000,
                "schema": SHELTER_LISTING_SCHEMA,
                "images": 10,
            },
        }
        async with httpx.AsyncClient(timeout=35.0) as client:
            r = await client.post(f"{KEENABLE_BASE}/v1/fetch", headers=self.headers, json=payload)
            r.raise_for_status()
            data = r.json()

        pages = data.get("results") or data.get("pages") or []
        parsed_pages = []
        for p in pages:
            parsed_pages.append({
                "url": p.get("url", ""),
                "title": p.get("title", ""),
                "error": p.get("error"),
                "structured": p.get("structured"),
                "images": (p.get("images") or [])[:6],
                "snippet": (p.get("content") or "")[:600],
            })

        return {
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "urls_requested": target_urls,
            "usage": data.get("usage", {}),
            "pages": parsed_pages,
        }
