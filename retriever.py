from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


CATALOG_PATH = Path(__file__).with_name("catalog.json")

_VECTOR_STORE: Optional[FAISS] = None
_CATALOG_ITEMS: List[Dict[str, Any]] = []


def _load_catalog() -> List[Dict[str, Any]]:
    if not CATALOG_PATH.exists():
        return []

    with CATALOG_PATH.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return payload
    return []


def _normalize_item(item: Dict[str, Any]) -> Dict[str, str]:
    name = str(item.get("name", "")).strip()
    url = str(item.get("link", item.get("url", ""))).strip()
    description = str(item.get("description", "")).strip()
    keys = item.get("keys", [])
    job_levels = item.get("job_levels", [])

    if not isinstance(keys, list):
        keys = []
    if not isinstance(job_levels, list):
        job_levels = []

    keys_text = ", ".join(str(value).strip() for value in keys if str(value).strip())
    job_levels_text = ", ".join(
        str(value).strip() for value in job_levels if str(value).strip()
    )

    test_type = str(keys[0]).strip() if keys else "Assessment"

    return {
        "name": name,
        "url": url,
        "description": description,
        "keys_text": keys_text,
        "job_levels_text": job_levels_text,
        "test_type": test_type or "Assessment",
    }


def _build_documents(items: List[Dict[str, Any]]) -> List[Document]:
    documents: List[Document] = []
    for item in items:
        normalized = _normalize_item(item)

        page_text = (
            f"Name: {normalized['name']}\n"
            f"Description: {normalized['description']}\n"
            f"Keys: {normalized['keys_text']}\n"
            f"Job Levels: {normalized['job_levels_text']}\n"
            f"URL: {normalized['url']}"
        ).strip()

        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "name": normalized["name"],
                    "url": normalized["url"],
                    "test_type": normalized["test_type"],
                    "description": normalized["description"],
                    "keys": normalized["keys_text"],
                    "job_levels": normalized["job_levels_text"],
                },
            )
        )

    return documents


def initialize_vector_store() -> Optional[FAISS]:
    global _VECTOR_STORE, _CATALOG_ITEMS

    _CATALOG_ITEMS = _load_catalog()
    if not _CATALOG_ITEMS:
        _VECTOR_STORE = None
        return None

    try:
        embeddings = OpenAIEmbeddings()
        documents = _build_documents(_CATALOG_ITEMS)
        _VECTOR_STORE = FAISS.from_documents(documents, embeddings)
        return _VECTOR_STORE
    except Exception:
        _VECTOR_STORE = None
        return None


def _lexical_rank(query: str, k: int) -> List[Dict[str, Any]]:
    if not _CATALOG_ITEMS:
        _CATALOG_ITEMS.extend(_load_catalog())

    query_tokens = {token.lower() for token in query.split() if token.strip()}

    scored_items = []
    for item in _CATALOG_ITEMS:
        normalized = _normalize_item(item)
        haystack = " ".join(
            str(normalized.get(field, ""))
            for field in ("name", "description", "keys_text", "job_levels_text", "test_type")
        ).lower()
        overlap = sum(1 for token in query_tokens if token in haystack)
        scored_items.append((overlap, item))

    scored_items.sort(key=lambda entry: entry[0], reverse=True)
    return [item for score, item in scored_items[:k] if score > 0] or _CATALOG_ITEMS[:k]


@lru_cache(maxsize=1)
def _get_or_initialize_store() -> Optional[FAISS]:
    return initialize_vector_store()


def get_relevant_assessments(query: str, k: int = 10) -> str:
    store = _get_or_initialize_store()

    if store is not None:
        results = store.similarity_search(query, k=k)
        items = [result.metadata for result in results]
    else:
        items = _lexical_rank(query, k)

    if not items:
        return "No catalog matches were found."

    formatted_lines: List[str] = []
    for index, item in enumerate(items[:k], start=1):
        normalized = _normalize_item(item)
        name = normalized["name"] or "Unknown"
        url = normalized["url"]
        description = normalized["description"]
        test_type = normalized["test_type"]
        keys_text = normalized["keys_text"] or ""
        job_levels_text = normalized["job_levels_text"] or ""
        formatted_lines.append(
            f"{index}. name={name} | url={url} | test_type={test_type} | keys={keys_text} | job_levels={job_levels_text} | description={description}"
        )

    return "\n".join(formatted_lines)