from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Final

from openai import OpenAI

from orchestrator import prompts
from orchestrator.models import OrchestratorState

_SUPPORTED_KEYWORDS: Final[tuple[str, ...]] = ("ingest", "import", "sync")
_REQUIRED_TOPIC: Final[str] = "todo"
_DEFAULT_LIMIT: Final[int] = 5
_MAX_LIMIT: Final[int] = 10


@dataclass(slots=True)
class IntentResult:
    supported: bool
    limit: int | None = None


def prepare_state(message: str) -> OrchestratorState:
    """Interpret the user message and build the initial orchestrator state."""
    normalized = message.strip()
    if not normalized:
        raise ValueError("Message is empty")

    normalized_lower = normalized.lower()

    try:
        classification = _classify_with_llm(message)
    except Exception:  # noqa: BLE001 - fall back to heuristics if LLM call fails
        classification = None

    if classification is None:
        classification = _heuristic_classification(normalized_lower)

    if not classification.supported:
        raise ValueError("Message does not contain a supported ingest request")

    limit = _normalize_limit(classification.limit, normalized_lower)

    return OrchestratorState(
        message=message,
        fetch_url=os.getenv("FETCH_URL"),
        sink_url=os.getenv("SINK_URL"),
        limit=limit,
        status="pending",
    )


def _classify_with_llm(message: str) -> IntentResult | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    prompt = prompts.INTENT_CLASSIFIER_PROMPT.format(message=message)

    response = client.responses.create(
        model=model,
        input=prompt,
        temperature=0,
        response_format={"type": "json_object"},
    )

    content = _extract_text(response)
    data = json.loads(content)
    supported = bool(data.get("supported", False))
    limit = data.get("limit")
    if isinstance(limit, str) and limit.isdigit():
        limit = int(limit)
    if not isinstance(limit, int):
        limit = None

    return IntentResult(supported=supported, limit=limit)


def _extract_text(response: object) -> str:
    try:
        # New Responses API shape
        output = getattr(response, "output", None)
        if output:
            content = output[0].content[0].text  # type: ignore[index]
            return str(content)
        # Fallback to choices-based structure
        choices = getattr(response, "choices", None)
        if choices:
            return str(choices[0].message["content"])  # type: ignore[index]
    except Exception as exc:  # pragma: no cover - defensive branch
        raise ValueError("Unable to parse LLM response") from exc

    raise ValueError("Empty response from LLM")


def _heuristic_classification(message: str) -> IntentResult:
    supported = _is_ingest_request(message)
    limit = _extract_limit(message) if supported else None
    return IntentResult(supported=supported, limit=limit)


def _normalize_limit(candidate: int | None, message: str) -> int:
    if isinstance(candidate, int) and 1 <= candidate <= _MAX_LIMIT:
        return candidate
    return _extract_limit(message)


def _is_ingest_request(message: str) -> bool:
    has_keyword = any(keyword in message for keyword in _SUPPORTED_KEYWORDS)
    has_topic = _REQUIRED_TOPIC in message or f"{_REQUIRED_TOPIC}s" in message
    return has_keyword and has_topic


def _extract_limit(message: str) -> int:
    match = re.search(r"\b(\d{1,2})\b", message)
    if not match:
        return _DEFAULT_LIMIT

    value = int(match.group(1))
    if not 1 <= value <= _MAX_LIMIT:
        return _DEFAULT_LIMIT

    return value
