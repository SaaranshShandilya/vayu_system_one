from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from .analysis_tools import TOOL_BY_NAME, station_data_context, tool_declarations
from .cams_forecast import routing_context
from .firms_fires import routing_context as fire_context
from .catalog import AIR_QUALITY_END_YEAR, AIR_QUALITY_START_YEAR
from .config import Settings
from .keypool import KeyPool, PoolExhausted, fingerprint
from .models import AnswerNarrative, ChatMessage, QueryPlan
from .planning import (
    PRESENTER_INSTRUCTION,
    ROUTER_INSTRUCTION,
    RoutedAnalysis,
    RoutedToolCall,
    history_text,
    validation_reason,
)


logger = logging.getLogger("vayuchat.gemini")

MAX_KEY_ATTEMPTS = 4

_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[str, Any] = {}


def client_for(api_key: str) -> Any:
    """One client per key, created once and never evicted.

    The set of keys is small and fixed, so there is nothing to bound. An LRU
    here would be a bug: evicting a client closes its transport, and any
    request still in flight on it dies with "the client has been closed".
    """
    client = _CLIENTS.get(api_key)
    if client is not None:
        return client
    with _CLIENT_LOCK:
        client = _CLIENTS.get(api_key)
        if client is None:
            # Imported here so the on-premises build runs without Google's SDK.
            from google import genai

            client = genai.Client(api_key=api_key)
            _CLIENTS[api_key] = client
    return client


def build_key_pool(settings: Settings) -> KeyPool | None:
    """The process-wide pool of Gemini keys, or None when none are configured."""
    if not settings.gemini_api_keys:
        return None
    return KeyPool(
        settings.gemini_api_keys,
        rpm=settings.key_rpm,
        rpd=settings.key_rpd,
        wait_s=settings.key_wait_seconds,
    )


class GeminiService:
    """One user turn. Every outbound call leases a key from the shared pool.

    A turn costs two to four API calls, and each lease can wait, so the service
    holds one wall-clock budget for the whole turn: without it those waits
    stack and the user sits on a spinner.
    """

    def __init__(
        self,
        api_key: str | Sequence[str] | None = None,
        model: str = "",
        *,
        pool: KeyPool | None = None,
        turn_budget_seconds: float = 45.0,
        client_factory: Callable[[str], Any] = client_for,
    ) -> None:
        if pool is None:
            keys = [api_key] if isinstance(api_key, str) else list(api_key or ())
            pool = KeyPool(keys)
        self._pool = pool
        self._model = model
        self._client_factory = client_factory
        self._deadline = time.time() + max(1.0, float(turn_budget_seconds))
        self._max_attempts = max(1, min(MAX_KEY_ATTEMPTS, len(pool)))

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self._deadline - time.time())

    def call_timeout(self, base: float) -> float:
        """Seconds to allow one model call: its own time plus any lease wait."""
        return base + min(self._pool.wait_s, self.remaining_budget)

    async def _call(
        self,
        operation: str,
        run: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """Bracket one API call with a lease, failing over across distinct keys."""
        tried: set[str] = set()
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            budget = self.remaining_budget
            if budget <= 0:
                raise PoolExhausted(
                    "The Gemini key pool had no capacity within this turn's "
                    "time budget."
                )
            key = await self._pool.acquire(
                timeout=min(self._pool.wait_s, budget),
                exclude=tried,
            )
            tried.add(key)
            try:
                result = await run(self._client_factory(key))
            except Exception as exc:
                self._pool.release(key, error=exc)
                # A malformed request can never succeed; retrying it would
                # burn four keys on a call that is wrong on every one of them.
                if not self._pool.is_retriable(exc):
                    raise
                last_error = exc
                logger.warning(
                    "Gemini %s failed on key %s (%s); failing over",
                    operation,
                    fingerprint(key),
                    exc,
                )
                continue
            except BaseException:
                # Cancellation, such as an outer timeout, still returns the
                # lease; otherwise the key looks permanently busy.
                self._pool.release(key)
                raise
            else:
                self._pool.release(key)
                return result
        if last_error is not None:
            raise last_error
        raise PoolExhausted("No Gemini key served this request.")

    async def route(
        self,
        message: str,
        history: list[ChatMessage],
        validation_feedback: str | None = None,
    ) -> RoutedAnalysis:
        context = self._history_text(history)
        prompt = (
            f"Conversation context:\n{context}\n\n"
            f"Date and data windows: {routing_context()} {fire_context()} "
            f"{station_data_context()}\n\n"
            f"Current user question:\n{message}"
        )
        if validation_feedback:
            prompt += (
                "\n\nThe previous proposed plan was rejected by deterministic "
                f"question-to-plan validation: {validation_feedback} "
                "Return a corrected typed function plan."
            )
        for attempt in range(2):
            response_received = False
            try:
                attempt_prompt = prompt
                response = await self._call(
                    "route",
                    lambda client: client.aio.interactions.create(
                        model=self._model,
                        input=attempt_prompt,
                        system_instruction=ROUTER_INSTRUCTION,
                        tools=tool_declarations(),
                        generation_config={
                            "max_output_tokens": 1_000,
                            "thinking_level": "minimal",
                            "tool_choice": {
                                "allowed_tools": {
                                    "mode": "any",
                                    "tools": list(TOOL_BY_NAME),
                                }
                            },
                        },
                        store=False,
                    ),
                )
                response_received = True
                routed = self._extract_tool_calls(response)
                normalized_calls = []
                for call in routed.calls:
                    validated = TOOL_BY_NAME[
                        call.name
                    ].arguments_model.model_validate(call.arguments)
                    normalized_calls.append(
                        RoutedToolCall(
                            name=call.name,
                            arguments=validated.model_dump(),
                        )
                    )
                return RoutedAnalysis(calls=normalized_calls)
            except Exception as exc:
                if attempt == 0 and (
                    response_received
                    or self._is_malformed_tool_call_error(exc)
                ):
                    prompt += (
                        "\n\nYour previous function selection or arguments failed "
                        "typed validation"
                        + self._validation_reason(exc)
                        + ". Repair the plan and call one to three "
                        "available functions with complete, valid JSON arguments. "
                        f"For an unstated air-quality period, use "
                        f"{AIR_QUALITY_START_YEAR} through "
                        f"{AIR_QUALITY_END_YEAR}."
                    )
                    continue
                raise
        raise RuntimeError("Gemini did not return a valid analysis function.")

    async def present(
        self,
        *,
        question: str,
        analysis_name: str,
        plan: QueryPlan,
        columns: list[str],
        rows: list[dict],
        truncated: bool,
        city_name_corrections: dict[str, str] | None = None,
        additional_result_sets: list[dict[str, Any]] | None = None,
    ) -> AnswerNarrative:
        payload = {
            "question": question,
            "analysis_function": analysis_name,
            "method": plan.method_note,
            "verified_result_template": plan.summary_template,
            "columns": columns,
            "result_count": len(rows),
            "results_truncated": truncated,
            "rows": rows[:25],
            "city_name_corrections": city_name_corrections or {},
            "additional_result_sets": additional_result_sets or [],
        }
        contents = json.dumps(payload, ensure_ascii=False)
        from google.genai import types

        response = await self._call(
            "present",
            lambda client: client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=PRESENTER_INSTRUCTION,
                    max_output_tokens=1_500,
                    temperature=0.1,
                    thinking_config=types.ThinkingConfig(
                        thinking_level="MINIMAL",
                    ),
                    response_mime_type="application/json",
                    response_schema=AnswerNarrative,
                ),
            ),
        )
        if isinstance(response.parsed, AnswerNarrative):
            return response.parsed
        if response.parsed:
            return AnswerNarrative.model_validate(response.parsed)
        return AnswerNarrative.model_validate_json(response.text)

    @staticmethod
    def _history_text(history: list[ChatMessage]) -> str:
        return history_text(history)

    @staticmethod
    def _extract_tool_calls(response: Any) -> RoutedAnalysis:
        calls = [
            step
            for step in (getattr(response, "steps", None) or [])
            if getattr(step, "type", None) == "function_call"
        ]
        if not 1 <= len(calls) <= 3:
            raise ValueError(
                "Gemini must select between one and three analysis functions."
            )
        routed_calls = []
        for call in calls:
            name = str(getattr(call, "name", ""))
            if name not in TOOL_BY_NAME:
                raise ValueError("Gemini selected an unavailable analysis function.")
            arguments = getattr(call, "arguments", None)
            if not isinstance(arguments, dict):
                raise ValueError("Gemini returned invalid analysis arguments.")
            routed_calls.append(
                RoutedToolCall(name=name, arguments=arguments)
            )
        names = {call.name for call in routed_calls}
        if len(routed_calls) > 1 and "out_of_scope" in names:
            raise ValueError(
                "Out-of-scope calls cannot be composed."
            )
        return RoutedAnalysis(calls=routed_calls)

    @staticmethod
    def _extract_tool_call(response: Any) -> RoutedToolCall:
        """Compatibility helper for tests and callers that require one call."""
        routed = GeminiService._extract_tool_calls(response)
        if len(routed.calls) != 1:
            raise ValueError("Gemini did not select exactly one analysis function.")
        return routed.calls[0]

    @staticmethod
    def _validation_reason(error: Exception) -> str:
        """The validator's messages, without echoing argument values."""
        return validation_reason(error)

    @staticmethod
    def _is_malformed_tool_call_error(error: Exception) -> bool:
        message = str(error).casefold()
        return (
            "malformed_tool_call" in message
            or "invalid json syntax" in message
        )
