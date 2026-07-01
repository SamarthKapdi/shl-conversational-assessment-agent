from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests


ROOT_DIR = Path(__file__).resolve().parent
TRACES_DIR = ROOT_DIR / "traces"
CHAT_URL = os.getenv("CHAT_URL", "http://127.0.0.1:8000/chat")
STRICT_TURN_CAP = 8

SESSION = requests.Session()
SESSION.trust_env = False


@dataclass
class TraceTurn:
    role: str
    content: str


def _load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _iter_trace_files() -> List[Path]:
    if not TRACES_DIR.exists():
        return []
    return sorted(path for path in TRACES_DIR.glob("*.json") if path.is_file())


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("content", "text", "message", "value"):
            if key in value and isinstance(value[key], str):
                return value[key]
    return str(value)


def _normalize_messages(payload: Any) -> List[TraceTurn]:
    messages: List[TraceTurn] = []

    if isinstance(payload, dict):
        candidate_messages = payload.get("messages") or payload.get("conversation") or payload.get("turns")
        if isinstance(candidate_messages, list):
            payload = candidate_messages

    if not isinstance(payload, list):
        return messages

    for item in payload:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).lower().strip()
        content = _extract_text(item.get("content") or item.get("text") or item.get("message"))
        if role in {"user", "assistant"} and content:
            messages.append(TraceTurn(role=role, content=content))

    return messages


def _extract_target_recommendations(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        for key in (
            "expected_shortlist",
            "target_shortlist",
            "labelled_shortlist",
            "labeled_shortlist",
            "expected_recommendations",
            "target_recommendations",
            "shortlist",
            "answers",
        ):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]

    if isinstance(payload, dict):
        nested = payload.get("evaluation") or payload.get("label") or payload.get("expected")
        if isinstance(nested, dict):
            return _extract_target_recommendations(nested)

    return []


def _trace_messages_and_targets(payload: Any) -> Tuple[List[TraceTurn], List[Dict[str, Any]]]:
    messages: List[TraceTurn] = []
    targets: List[Dict[str, Any]] = []

    if isinstance(payload, dict):
        messages = _normalize_messages(payload)
        targets = _extract_target_recommendations(payload)

        if not targets:
            for key in ("final", "ground_truth", "metadata", "result"):
                nested = payload.get(key)
                if isinstance(nested, dict):
                    targets = _extract_target_recommendations(nested)
                    if targets:
                        break

    elif isinstance(payload, list):
        messages = _normalize_messages(payload)

    return messages, targets


def _as_set_from_target(targets: Sequence[Dict[str, Any]]) -> Set[str]:
    normalized: Set[str] = set()
    for item in targets:
        name = str(item.get("name", "")).strip().lower()
        url = str(item.get("url", "")).strip().lower()
        if name:
            normalized.add(f"name:{name}")
        if url:
            normalized.add(f"url:{url}")
    return normalized


def _as_set_from_recommendations(recommendations: Sequence[Dict[str, Any]]) -> Set[str]:
    normalized: Set[str] = set()
    for item in recommendations:
        name = str(item.get("name", "")).strip().lower()
        url = str(item.get("url", "")).strip().lower()
        if name:
            normalized.add(f"name:{name}")
        if url:
            normalized.add(f"url:{url}")
    return normalized


def _recall_at_10(targets: Sequence[Dict[str, Any]], recommendations: Sequence[Dict[str, Any]]) -> float:
    target_set = _as_set_from_target(targets)
    if not target_set:
        return 0.0

    recommendation_set = _as_set_from_recommendations(recommendations[:10])
    hits = len(target_set.intersection(recommendation_set))
    return hits / len(target_set)


def _print_trace_header(trace_name: str, message_count: int, target_count: int) -> None:
    print(f"\n=== Trace: {trace_name} ===")
    print(f"Loaded {message_count} messages and {target_count} labeled recommendations")


def _run_trace(trace_path: Path) -> float:
    payload = _load_json_file(trace_path)
    messages, targets = _trace_messages_and_targets(payload)

    _print_trace_header(trace_path.name, len(messages), len(targets))

    if not messages:
        print("No usable messages found; score=0.0")
        return 0.0

    conversation: List[Dict[str, str]] = []
    final_response: Dict[str, Any] = {"recommendations": []}

    assistant_turns = 0
    for turn_index, message in enumerate(messages):
        conversation.append({"role": message.role, "content": message.content})

        if message.role != "user":
            continue

        if assistant_turns >= STRICT_TURN_CAP:
            print(f"Turn cap reached at {STRICT_TURN_CAP}; stopping trace.")
            break

        try:
            response = SESSION.post(CHAT_URL, json={"messages": conversation}, timeout=30)
            response.raise_for_status()
            final_response = response.json()
        except Exception as exc:
            print(f"Request failed on user turn {assistant_turns + 1}: {exc}")
            break

        assistant_turns += 1

        reply = str(final_response.get("reply", ""))
        recommendations = final_response.get("recommendations", [])
        end_of_conversation = bool(final_response.get("end_of_conversation", False))

        print(f"User turn {assistant_turns}: {message.content}")
        print(f"Assistant reply: {reply}")
        print(f"Recommendations returned: {len(recommendations) if isinstance(recommendations, list) else 'invalid'}")
        print(f"end_of_conversation={end_of_conversation}")

        if end_of_conversation:
            print("Conversation ended by API.")
            break

    recommendations = final_response.get("recommendations", [])
    if not isinstance(recommendations, list):
        recommendations = []

    score = _recall_at_10(targets, [item for item in recommendations if isinstance(item, dict)])
    print(f"Trace Recall@10: {score:.4f}")
    return score


def main() -> int:
    trace_files = _iter_trace_files()
    if not trace_files:
        print(f"No trace files found in {TRACES_DIR}")
        return 1

    scores: List[float] = []
    for trace_path in trace_files:
        scores.append(_run_trace(trace_path))

    mean_recall = sum(scores) / len(scores) if scores else 0.0
    print("\n=== Final Score ===")
    print(f"Mean Recall@10 across {len(scores)} traces: {mean_recall:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())