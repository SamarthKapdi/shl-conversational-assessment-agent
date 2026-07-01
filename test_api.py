from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

import requests


BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")


def _print_result(label: str, payload: Any) -> None:
    print(f"{label}: {json.dumps(payload, indent=2, ensure_ascii=False)}")


def smoke_test_health() -> None:
    response = requests.get(f"{BASE_URL}/health", timeout=10)
    response.raise_for_status()

    data = response.json()
    if data != {"status": "ok"}:
        raise AssertionError(f"Unexpected /health response: {data}")

    _print_result("/health", data)


def smoke_test_chat() -> None:
    payload: Dict[str, Any] = {
        "messages": [
            {"role": "user", "content": "I need an assessment for a software role."}
        ]
    }

    response = requests.post(f"{BASE_URL}/chat", json=payload, timeout=30)
    response.raise_for_status()

    data = response.json()
    required_keys = {"reply", "recommendations", "end_of_conversation"}
    if not isinstance(data, dict) or not required_keys.issubset(data.keys()):
        raise AssertionError(f"Unexpected /chat response shape: {data}")

    if not isinstance(data["reply"], str):
        raise AssertionError("reply must be a string")
    if not isinstance(data["recommendations"], list):
        raise AssertionError("recommendations must be a list")
    if not isinstance(data["end_of_conversation"], bool):
        raise AssertionError("end_of_conversation must be a boolean")

    for item in data["recommendations"]:
        if not isinstance(item, dict):
            raise AssertionError("Each recommendation must be an object")
        for key in ("name", "url", "test_type"):
            if key not in item or not isinstance(item[key], str):
                raise AssertionError(f"Recommendation item missing valid {key}: {item}")

    _print_result("/chat", data)


def main() -> int:
    try:
        smoke_test_health()
        smoke_test_chat()
    except Exception as exc:
        print(f"Smoke test failed: {exc}")
        return 1

    print("Smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())