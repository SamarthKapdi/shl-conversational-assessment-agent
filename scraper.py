"""Scrape the SHL product catalog and persist Individual Test Solutions.

If direct scraping is blocked, this is the fallback shape to use manually:
[
    {
        "name": "Example Assessment",
        "url": "https://www.shl.com/...",
        "description": "Short description of the assessment.",
        "test_type": "K"
    }
]
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup


CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"
OUTPUT_PATH = Path(__file__).with_name("catalog.json")
LOCAL_HTML_PATH = Path(__file__).with_name("catalog.html")


def _clean_text(value: Optional[str]) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _guess_test_type(blob: str) -> str:
    match = re.search(r"\b(test type|type)[:\s-]*([A-Z]{1,4})\b", blob, flags=re.IGNORECASE)
    if match:
        return match.group(2).upper()

    code_match = re.search(r"\b([KPSM][A-Z0-9]?)\b", blob)
    if code_match:
        return code_match.group(1).upper()

    return "Unknown"


def _extract_candidates(soup: BeautifulSoup) -> List[Dict[str, str]]:
    candidates: List[Dict[str, str]] = []
    seen_urls = set()

    for anchor in soup.find_all("a", href=True):
        name = _clean_text(anchor.get_text(" ", strip=True))
        href = anchor["href"].strip()

        if not name or len(name) < 3:
            continue

        if href.startswith("/"):
            href = f"https://www.shl.com{href}"

        container = anchor.find_parent(["article", "li", "div", "section"]) or anchor.parent
        description = ""
        test_type = "Unknown"

        if container is not None:
            blob = _clean_text(container.get_text(" ", strip=True))
            if "Individual Test Solutions" not in blob:
                # Keep broad candidate collection, but prioritize rows/cards that look like products.
                if not re.search(r"assessment|test|solution|catalog", blob, flags=re.IGNORECASE):
                    continue
            description_candidates = container.find_all(["p", "span", "div"])
            for node in description_candidates:
                text = _clean_text(node.get_text(" ", strip=True))
                if text and text != name and len(text) > len(description):
                    description = text
            test_type = _guess_test_type(blob)

        if href in seen_urls:
            continue

        seen_urls.add(href)
        candidates.append(
            {
                "name": name,
                "url": href,
                "description": description,
                "test_type": test_type,
            }
        )

    return candidates


def _write_output(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2)
    return items


def _load_local_html() -> Optional[str]:
    if not LOCAL_HTML_PATH.exists():
        return None
    return LOCAL_HTML_PATH.read_text(encoding="utf-8")


def _scrape_from_html(html: str) -> List[Dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    items = _extract_candidates(soup)
    return _write_output(items)


def scrape_catalog(url: str = CATALOG_URL) -> List[Dict[str, Any]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        items = _scrape_from_html(response.text)
        if items:
            return items
    except Exception:
        pass

    local_html = _load_local_html()
    if local_html:
        items = _scrape_from_html(local_html)
        if items:
            return items

    fallback_path = Path(__file__).with_name("catalog_fallback.json")
    if fallback_path.exists():
        with fallback_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return _write_output(payload)

    return _write_output([])


if __name__ == "__main__":
    scraped = scrape_catalog()
    print(f"Saved {len(scraped)} assessments to {OUTPUT_PATH}")