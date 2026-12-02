from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path


KEY_SEPARATORS = re.compile(r"[\s,;]+")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"


def load_env_file(path: Path = ENV_FILE) -> None:
    """Read a local .env into the process environment, if one exists.

    Real environment variables always win, so a Hugging Face secret or an
    exported shell value is never overridden by a stale local file.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, separator, value = stripped.partition("=")
        if not separator:
            continue
        name = name.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value


load_env_file()


def parse_api_keys(*values: str) -> tuple[str, ...]:
    """Split comma, semicolon, or whitespace separated keys, preserving order.

    Duplicates are dropped: a key repeated across GEMINI_API_KEYS and
    GEMINI_API_KEY is still one key with one quota.
    """
    keys: list[str] = []
    for value in values:
        for candidate in KEY_SEPARATORS.split(value or ""):
            cleaned = candidate.strip()
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
    return tuple(keys)


@dataclass(frozen=True)
class Settings:
    gemini_api_keys: tuple[str, ...]
    app_password: str
    gemini_model: str
    cookie_name: str
    cookie_ttl_seconds: int
    key_rpm: int
    key_rpd: int
    key_wait_seconds: float
    turn_budget_seconds: float
    api_concurrency_limit: int
    oaq_refresh_hours: float
    open_router_key: str = field(default="", repr=False)
    decision_router_enabled: bool = False
    decision_router_model: str = "perplexity/pplx-decider-v1.3:free"
    decision_router_min_confidence: float = 0.7
    decision_router_rpm: int = 18
    decision_router_rpd: int = 50
    decision_router_timeout_seconds: float = 4.0
    # A decision-model server inside the deployment (llama.cpp's
    # /v1/systemone). When set, the router uses it instead of OpenRouter:
    # no key, no free-model rule, no quota, and allowed in offline mode.
    decision_router_url: str = ""
    decision_router_api_key: str = field(default="", repr=False)
    # On-premises inference. "gemini" keeps the hosted model; "local" sends
    # every model call to an OpenAI-compatible server (vLLM, llama.cpp,
    # Ollama, SGLang) inside the deployment. See docs/OFFLINE.md.
    llm_provider: str = "gemini"
    local_llm_base_url: str = ""
    local_llm_model: str = ""
    local_llm_api_key: str = field(default="", repr=False)
    # "two_stage" (choose functions, then fill only their arguments) or
    # "single" (one call over every function schema).
    local_llm_routing: str = "two_stage"
    local_llm_timeout_seconds: float = 60.0
    # Extra JSON merged into every request body, e.g.
    # {"chat_template_kwargs": {"enable_thinking": false}} for Qwen3.
    local_llm_extra_body: dict = field(default_factory=dict)
    # Offline mode: no outbound connection except to private addresses and
    # the hosts listed in offline_allowed_hosts; refuses to start otherwise.
    offline_mode: bool = False
    offline_allowed_hosts: tuple[str, ...] = ()
    # Drop a narrative sentence or key point that states a number the
    # verified result does not contain. Defaults on for local models.
    number_grounding: bool = False
    # Decision model only (backend/system_one.py): no language model at all.
    # The decision model plans every question; clarifying questions,
    # refusals and answers are templates. Needs DECISION_ROUTER_URL.
    system_one_only: bool = False
    system_one_min_confidence: float = 0.5
    # Browser basemap tiles. Empty means maps draw without a basemap.
    basemap_tile_url: str = ""
    basemap_label_url: str = ""
    basemap_attribution: str = ""

    @property
    def gemini_api_key(self) -> str:
        """The first configured key, for callers that want exactly one."""
        return self.gemini_api_keys[0] if self.gemini_api_keys else ""

    @property
    def uses_local_llm(self) -> bool:
        return self.llm_provider == "local" and not self.system_one_only

    @property
    def fallback_label(self) -> str:
        """The model that plans what the decision router leaves, for users."""
        return "the on-premises language model" if self.uses_local_llm else "Gemini"

    @property
    def model_label(self) -> str:
        """The planner and writer named in answers."""
        if self.system_one_only:
            return f"{self.decision_router_model} (decision model only)"
        if self.uses_local_llm:
            return f"{self.local_llm_model} (on-premises)"
        return self.gemini_model

    @property
    def is_configured(self) -> bool:
        if not self.app_password.strip():
            return False
        if self.system_one_only:
            return bool(self.decision_router_url)
        if self.uses_local_llm:
            return bool(self.local_llm_base_url and self.local_llm_model)
        return bool(self.gemini_api_keys)


def _raw_env(*names: str) -> str:
    """First non-empty value among these variable names."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _int_env(names: tuple[str, ...], default: int) -> int:
    try:
        return int(_raw_env(*names) or default)
    except ValueError:
        return default


def _float_env(names: tuple[str, ...], default: float) -> float:
    try:
        return float(_raw_env(*names) or default)
    except ValueError:
        return default


def get_settings() -> Settings:
    key_wait_seconds = _float_env(
        ("GEMINI_KEY_WAIT_SECONDS", "GEMINI_KEY_WAIT_S"),
        25.0,
    )
    settings = Settings(
        gemini_api_keys=parse_api_keys(
            os.getenv("GEMINI_API_KEYS", ""),
            os.getenv("GEMINI_API_KEY", ""),
        ),
        app_password=os.getenv("APP_PASSWORD", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        cookie_name="vayuchat_session",
        cookie_ttl_seconds=60 * 60 * 12,
        # Local pacing is off unless a limit is configured. Google no longer
        # publishes per-model free-tier numbers, so a hardcoded guess is either
        # wasteful or useless; with pacing off the pool still rotates keys and
        # still honours the cooldown a 429 asks for.
        key_rpm=_int_env(("GEMINI_KEY_RPM", "GEMINI_RPM_PER_KEY"), 0),
        key_rpd=_int_env(("GEMINI_KEY_RPD", "GEMINI_RPD_PER_KEY"), 0),
        key_wait_seconds=key_wait_seconds,
        # One turn is two to four calls. The budget has to leave room for a
        # full lease wait plus the calls after it, or configuring a long wait
        # would have no effect.
        turn_budget_seconds=_float_env(
            ("GEMINI_TURN_BUDGET_SECONDS", "GEMINI_TURN_BUDGET_S"),
            max(45.0, key_wait_seconds + 20.0),
        ),
        # Concurrent /api/chat turns. 0 means no cap; the key pool is the real
        # limiter, this only stops a flood from queueing inside the process.
        api_concurrency_limit=_int_env(
            ("API_CONCURRENCY_LIMIT", "API_THREAD_LIMIT"),
            0,
        ),
        # How often the app re-fetches the current and previous year from
        # OAQ. 0 turns the background refresh off; scripts/sync_oaq.py still
        # works by hand.
        oaq_refresh_hours=_float_env(("OAQ_REFRESH_HOURS",), 6.0),
        # The free decision-model router in front of Gemini. Off by default;
        # see backend/decision_router.py.
        open_router_key=_raw_env("OPEN_ROUTER_KEY", "OPENROUTER_API_KEY"),
        decision_router_enabled=_raw_env("DECISION_ROUTER").casefold() in {"1", "on", "true", "yes"},
        decision_router_model=_raw_env("DECISION_ROUTER_MODEL") or "perplexity/pplx-decider-v1.3:free",
        decision_router_min_confidence=_float_env(("DECISION_ROUTER_MIN_CONFIDENCE",), 0.7),
        # OpenRouter's limits for free models: 20 a minute, and 50 a day until
        # the account has bought credit (then 1,000).
        decision_router_rpm=_int_env(("DECISION_ROUTER_RPM",), 18),
        decision_router_rpd=_int_env(("DECISION_ROUTER_RPD",), 50),
        decision_router_timeout_seconds=_float_env(("DECISION_ROUTER_TIMEOUT_SECONDS",), 4.0),
    )
    return _with_inference_settings(settings, key_wait_seconds)


ESRI_CANVAS = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas"
ESRI_TILES = f"{ESRI_CANVAS}/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}"
ESRI_LABELS = f"{ESRI_CANVAS}/World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}"
ESRI_ATTRIBUTION = "Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors."


def _on(name: str, default: bool = False) -> bool:
    value = _raw_env(name).casefold()
    if not value:
        return default
    return value in {"1", "on", "true", "yes"}


def _json_env(name: str) -> dict:
    raw = _raw_env(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a JSON object: {exc}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def _with_inference_settings(settings: Settings, key_wait_seconds: float) -> Settings:
    """Adds the provider, offline and basemap settings.

    Offline mode overrides anything that would reach the internet: the
    provider is forced to local, the decision router runs only against a
    server inside the deployment (DECISION_ROUTER_URL), never OpenRouter, the
    OAQ background refresh is switched off, and the basemap defaults to none.
    """
    offline = _on("OFFLINE_MODE")
    system_one_only = _on("SYSTEM_ONE_ONLY")
    if system_one_only and not _raw_env("DECISION_ROUTER_URL"):
        raise ValueError("SYSTEM_ONE_ONLY needs DECISION_ROUTER_URL: a /v1/systemone server such as llama.cpp.")
    provider = (_raw_env("LLM_PROVIDER") or ("local" if offline else "gemini")).casefold()
    if provider not in {"gemini", "local"}:
        raise ValueError("LLM_PROVIDER must be 'gemini' or 'local'.")
    if offline:
        provider = "local"
    local = provider == "local"
    routing = (_raw_env("LOCAL_LLM_ROUTING") or "two_stage").casefold()
    if routing not in {"two_stage", "single"}:
        raise ValueError("LOCAL_LLM_ROUTING must be 'two_stage' or 'single'.")
    tile_url = _raw_env("BASEMAP_TILE_URL")
    router_url = _raw_env("DECISION_ROUTER_URL").rstrip("/")
    router = {}
    if router_url:
        # A local decision server has no per-request price or provider quota,
        # and a CPU or shared GPU answers more slowly than OpenRouter.
        router = {
            "decision_router_model": _raw_env("DECISION_ROUTER_MODEL")
            or ("d1.2" if "api.liquid.ai" in router_url else "pplx-decider-flash-v1.3"),
            "decision_router_rpm": _int_env(("DECISION_ROUTER_RPM",), 0),
            "decision_router_rpd": _int_env(("DECISION_ROUTER_RPD",), 0),
            "decision_router_timeout_seconds": _float_env(("DECISION_ROUTER_TIMEOUT_SECONDS",), 15.0),
        }
    return replace(
        settings,
        **router,
        decision_router_url=router_url,
        decision_router_api_key=_raw_env("DECISION_ROUTER_API_KEY", "LIQUID_API_KEY", "LIQUID_FM_KEY"),
        llm_provider=provider,
        local_llm_base_url=_raw_env("LOCAL_LLM_BASE_URL").rstrip("/"),
        local_llm_model=_raw_env("LOCAL_LLM_MODEL"),
        local_llm_api_key=_raw_env("LOCAL_LLM_API_KEY"),
        local_llm_routing=routing,
        local_llm_timeout_seconds=_float_env(("LOCAL_LLM_TIMEOUT_SECONDS",), 60.0),
        local_llm_extra_body=_json_env("LOCAL_LLM_EXTRA_BODY"),
        # A local model on a CPU or a small GPU is slower than a hosted one,
        # and has no key pool to wait on: the budget is all inference time.
        turn_budget_seconds=(
            _float_env(("LLM_TURN_BUDGET_SECONDS",), 120.0)
            if local
            else settings.turn_budget_seconds
        ),
        offline_mode=offline,
        system_one_only=system_one_only,
        system_one_min_confidence=_float_env(("SYSTEM_ONE_MIN_CONFIDENCE",), 0.5),
        offline_allowed_hosts=parse_api_keys(_raw_env("OFFLINE_ALLOWED_HOSTS")),
        # Offline, only a decision server inside the deployment may be used.
        decision_router_enabled=(settings.decision_router_enabled or system_one_only)
        and (bool(router_url) or not offline),
        oaq_refresh_hours=0.0 if offline else settings.oaq_refresh_hours,
        number_grounding=_on("NUMBER_GROUNDING", default=local),
        basemap_tile_url=tile_url if (tile_url or offline) else ESRI_TILES,
        basemap_label_url=(
            _raw_env("BASEMAP_LABEL_URL")
            if (tile_url or offline)
            else ESRI_LABELS
        ),
        basemap_attribution=(
            _raw_env("BASEMAP_ATTRIBUTION")
            if (tile_url or offline)
            else ESRI_ATTRIBUTION
        ),
    )
