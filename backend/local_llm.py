"""Planning and presentation with a model served inside the deployment.

Talks to any OpenAI-compatible chat-completions server (vLLM, SGLang,
llama.cpp ``llama-server``, Ollama) on the private network. No question,
result row or prompt leaves the deployment.

Small models are weaker at free-form tool calling than at filling a form, so
every call uses JSON-schema constrained decoding (``response_format`` with a
``json_schema``): the server's grammar engine only lets the model emit a
function that exists, with arguments of the declared types. Pydantic and the
app's question-to-plan check then validate the plan exactly as they validate
Gemini's.

Routing defaults to two stages, which matters for a 3–14B model:

1. Select: the router instructions plus a menu of function names and
   descriptions (about a quarter of the full schemas). The model first lists
   the question's independent clauses, then picks one function per clause.
2. Fill: the same instructions plus the full parameter schemas of only the
   chosen functions; the model returns their arguments.

Static text comes first in every prompt, so a server with prefix caching
(vLLM ``--enable-prefix-caching``, llama.cpp's default slot cache) reuses the
instructions across questions and processes only the question each time.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from typing import Any

import httpx
from pydantic import ValidationError

from .analysis_tools import TOOL_BY_NAME, station_data_context, tool_declarations
from .cams_forecast import routing_context
from .catalog import AIR_QUALITY_END_YEAR, AIR_QUALITY_START_YEAR
from .config import Settings
from .firms_fires import routing_context as fire_context
from .models import AnswerNarrative, ChatMessage, QueryPlan
from .planning import (
    PRESENTER_INSTRUCTION,
    ROUTER_INSTRUCTION,
    RoutedAnalysis,
    RoutedToolCall,
    history_text,
    validation_reason,
)

logger = logging.getLogger("vayuchat.local_llm")

MAX_CALLS = 3

SELECT_INSTRUCTION = """
Step 1 of 2: choose the functions only; their arguments come in step 2.

First write "clauses": the question's independently answerable parts, one
short line each (one line for a simple question, at most three). Then write
"functions": for each clause, the one function from the list below that
answers it, in the same order. For out_of_scope or clarify_question, give a
single clause and that single function.

Available functions:
""".strip()

FILL_INSTRUCTION = """
Step 2 of 2: the functions are already chosen. Return "calls": one entry per
chosen function, in the same order, each with "name" and complete
"arguments" that follow the parameter schema and the rules above. Leave an
optional argument out to use its default.

Chosen functions and their parameter schemas:
""".strip()


class LocalModelUnavailable(RuntimeError):
    """The model server could not be reached, timed out, or failed (5xx)."""


class LocalModelRefused(ValueError):
    """The model server rejected the request (4xx): a configuration problem."""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_json_reply(text: str) -> Any:
    """The JSON object in a reply, ignoring reasoning tags and code fences."""
    cleaned = _THINK.sub("", text or "").strip()
    cleaned = _FENCE.sub("", cleaned).strip()
    try:
        return json.loads(cleaned)
    except ValueError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _declarations() -> dict[str, dict[str, Any]]:
    return {item["name"]: item for item in tool_declarations()}


def function_menu() -> str:
    return "\n".join(
        f"- {item['name']}: {item['description']}" for item in tool_declarations()
    )


def call_schema(name: str) -> dict[str, Any]:
    parameters = _declarations()[name]["parameters"]
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "const": name},
            "arguments": parameters,
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    }


def select_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "clauses": {
                "type": "array",
                "items": {"type": "string", "maxLength": 200},
                "minItems": 1,
                "maxItems": MAX_CALLS,
            },
            "functions": {
                "type": "array",
                "items": {"type": "string", "enum": list(TOOL_BY_NAME)},
                "minItems": 1,
                "maxItems": MAX_CALLS,
            },
        },
        "required": ["clauses", "functions"],
        "additionalProperties": False,
    }


def calls_schema(names: list[str], exact: bool) -> dict[str, Any]:
    unique = list(dict.fromkeys(names))
    options = [call_schema(name) for name in unique]
    items = options[0] if len(options) == 1 else {"anyOf": options}
    return {
        "type": "object",
        "properties": {
            "calls": {
                "type": "array",
                "items": items,
                "minItems": len(names) if exact else 1,
                "maxItems": len(names) if exact else MAX_CALLS,
            }
        },
        "required": ["calls"],
        "additionalProperties": False,
    }


def schema_listing(names: list[str]) -> str:
    declarations = _declarations()
    blocks = []
    for name in dict.fromkeys(names):
        item = declarations[name]
        blocks.append(
            f"### {name}\n{item['description']}\nParameters: "
            + json.dumps(item["parameters"], ensure_ascii=False, separators=(",", ":"))
        )
    return "\n\n".join(blocks)


def route_prompt(
    message: str,
    history: list[ChatMessage],
    validation_feedback: str | None = None,
) -> str:
    prompt = (
        f"Conversation context:\n{history_text(history)}\n\n"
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
    return prompt


class LocalLLM:
    """The process-wide connection to the model server, shared by every turn."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        routing: str = "two_stage",
        timeout_seconds: float = 60.0,
        extra_body: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.routing = routing
        self.timeout_seconds = timeout_seconds
        self.extra_body = dict(extra_body or {})
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
            transport=transport,
            # Never pick up HTTP(S)_PROXY from the environment: a proxy would
            # carry every prompt off the private network.
            trust_env=False,
        )
        self._latencies: deque[float] = deque(maxlen=200)
        self._calls = 0
        self._failures = 0

    @classmethod
    def from_settings(cls, settings: Settings) -> "LocalLLM | None":
        if not (settings.uses_local_llm and settings.local_llm_base_url and settings.local_llm_model):
            return None
        return cls(
            base_url=settings.local_llm_base_url,
            model=settings.local_llm_model,
            api_key=settings.local_llm_api_key,
            routing=settings.local_llm_routing,
            timeout_seconds=settings.local_llm_timeout_seconds,
            extra_body=settings.local_llm_extra_body,
        )

    def turn(self, budget_seconds: float) -> "LocalLLMService":
        return LocalLLMService(self, budget_seconds)

    def stats(self) -> dict[str, Any]:
        latencies = sorted(self._latencies)
        return {
            "model": self.model,
            "routing": self.routing,
            "calls": self._calls,
            "failures": self._failures,
            "median_seconds": round(latencies[len(latencies) // 2], 2) if latencies else None,
        }

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        schema_name: str,
        max_tokens: int,
        timeout: float,
    ) -> Any:
        """One constrained chat completion, parsed as JSON."""
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
            **self.extra_body,
        }
        self._calls += 1
        started = time.perf_counter()
        try:
            response = await self._client.post(
                "/chat/completions",
                json=body,
                timeout=httpx.Timeout(max(1.0, timeout), connect=5.0),
            )
        except httpx.TransportError as exc:
            self._failures += 1
            raise LocalModelUnavailable(
                f"The model server did not answer ({type(exc).__name__})."
            ) from exc
        if response.status_code >= 500:
            self._failures += 1
            raise LocalModelUnavailable(
                f"The model server returned HTTP {response.status_code}."
            )
        if response.status_code >= 400:
            self._failures += 1
            raise LocalModelRefused(
                f"The model server refused the request (HTTP "
                f"{response.status_code}): {response.text[:300]}"
            )
        self._latencies.append(time.perf_counter() - started)
        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if not content and message.get("reasoning_content"):
            if choice.get("finish_reason") == "length":
                # Thinking text is not covered by the JSON schema, so a model
                # that reasons first can spend the whole budget before the
                # answer starts. Turn thinking off in LOCAL_LLM_EXTRA_BODY.
                logger.warning(
                    "The model used its %d-token budget on reasoning before "
                    "answering; set LOCAL_LLM_EXTRA_BODY to "
                    '{"chat_template_kwargs": {"enable_thinking": false}}.',
                    max_tokens,
                )
                raise ValueError("The model ran out of tokens while reasoning.")
            content = message["reasoning_content"]
        return parse_json_reply(content)


class LocalLLMService:
    """One user turn against the local model, with one wall-clock budget.

    Same interface as ``GeminiService``: ``route``, ``present`` and
    ``call_timeout``, so ``run_chat_turn`` uses either.
    """

    def __init__(self, llm: LocalLLM, budget_seconds: float) -> None:
        self._llm = llm
        self._deadline = time.time() + max(1.0, float(budget_seconds))

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self._deadline - time.time())

    def call_timeout(self, base: float) -> float:
        """Routing is two calls and a repair may follow, so allow the turn's budget."""
        return max(base, self.remaining_budget)

    def _timeout(self) -> float:
        remaining = self.remaining_budget
        if remaining <= 0:
            raise LocalModelUnavailable("The turn's time budget ran out.")
        return min(self._llm.timeout_seconds, remaining)

    async def route(
        self,
        message: str,
        history: list[ChatMessage],
        validation_feedback: str | None = None,
    ) -> RoutedAnalysis:
        prompt = route_prompt(message, history, validation_feedback)
        repair = ""
        last_error: Exception | None = None
        for _attempt in range(2):
            try:
                if self._llm.routing == "single":
                    raw_calls = await self._fill(prompt + repair, list(TOOL_BY_NAME), exact=False)
                else:
                    names = await self._select(prompt + repair)
                    raw_calls = await self._fill(prompt + repair, names, exact=True)
                return self._validated(raw_calls)
            except (LocalModelUnavailable, LocalModelRefused):
                raise
            except (ValueError, ValidationError, TypeError, KeyError) as exc:
                last_error = exc
                logger.info("Local plan failed validation; repairing: %s", exc)
                repair = (
                    "\n\nYour previous function selection or arguments failed "
                    "typed validation"
                    + validation_reason(exc)
                    + ". Repair the plan with complete, valid arguments. For an "
                    f"unstated air-quality period, use {AIR_QUALITY_START_YEAR} "
                    f"through {AIR_QUALITY_END_YEAR}."
                )
        raise ValueError("The local model did not return a valid analysis plan.") from last_error

    async def _select(self, prompt: str) -> list[str]:
        reply = await self._llm.complete_json(
            system=f"{ROUTER_INSTRUCTION}\n\n{SELECT_INSTRUCTION}\n{function_menu()}",
            user=prompt,
            schema=select_schema(),
            schema_name="function_selection",
            max_tokens=400,
            timeout=self._timeout(),
        )
        names = [str(name) for name in (reply or {}).get("functions", [])]
        if not 1 <= len(names) <= MAX_CALLS:
            raise ValueError("Select between one and three analysis functions.")
        unknown = [name for name in names if name not in TOOL_BY_NAME]
        if unknown:
            raise ValueError(f"Unknown analysis function: {unknown[0]}.")
        terminal = {"out_of_scope", "clarify_question"} & set(names)
        if terminal and len(names) > 1:
            # A refusal or clarification cannot be composed with analyses;
            # keep the analyses, which the plan check can still reject.
            names = [name for name in names if name not in terminal] or names[:1]
        return names

    async def _fill(self, prompt: str, names: list[str], exact: bool) -> list[dict[str, Any]]:
        reply = await self._llm.complete_json(
            system=f"{ROUTER_INSTRUCTION}\n\n{FILL_INSTRUCTION}\n\n{schema_listing(names)}",
            user=prompt + (
                "\n\nFunctions chosen in step 1, in order: " + ", ".join(names)
                if exact
                else ""
            ),
            schema=calls_schema(names, exact),
            schema_name="analysis_plan",
            max_tokens=1_200,
            timeout=self._timeout(),
        )
        calls = (reply or {}).get("calls")
        if not isinstance(calls, list):
            raise ValueError("The plan must contain a list of calls.")
        return calls

    @staticmethod
    def _validated(raw_calls: list[dict[str, Any]]) -> RoutedAnalysis:
        if not 1 <= len(raw_calls) <= MAX_CALLS:
            raise ValueError("Select between one and three analysis functions.")
        calls = []
        for raw in raw_calls:
            name = str((raw or {}).get("name", ""))
            definition = TOOL_BY_NAME.get(name)
            if definition is None:
                raise ValueError("The plan named an unavailable analysis function.")
            arguments = raw.get("arguments")
            if not isinstance(arguments, dict):
                raise ValueError("The plan gave invalid analysis arguments.")
            validated = definition.arguments_model.model_validate(arguments)
            calls.append(RoutedToolCall(name=name, arguments=validated.model_dump()))
        if len(calls) > 1 and {"out_of_scope", "clarify_question"} & {c.name for c in calls}:
            raise ValueError("Out-of-scope calls cannot be composed.")
        return RoutedAnalysis(calls=calls)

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
        reply = await self._llm.complete_json(
            system=PRESENTER_INSTRUCTION,
            user=json.dumps(payload, ensure_ascii=False, default=str),
            schema=AnswerNarrative.model_json_schema(),
            schema_name="answer",
            max_tokens=900,
            timeout=self._timeout(),
        )
        return AnswerNarrative.model_validate(reply)
