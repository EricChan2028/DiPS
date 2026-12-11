"""LLM-based failure diagnoser using Qwen (DashScope / OpenAI-compatible).

To use this diagnoser, set the DASHSCOPE_API_KEY env var before running:

    # Windows PowerShell:
    $env:DASHSCOPE_API_KEY = "<your-dashscope-api-key>"

    # Windows CMD:
    set DASHSCOPE_API_KEY=<your-dashscope-api-key>

    # Linux / macOS:
    export DASHSCOPE_API_KEY=<your-dashscope-api-key>

Alternatively, pass the key via --api-key on the command line, or set QWEN_API_KEY
as a fallback name.  The base URL and model can be overridden with
DASHSCOPE_BASE_URL and QWEN_MODEL environment variables.

Supported endpoints (auto-detected on first use):
    1. DashScope  - https://dashscope.aliyuncs.com/compatible-mode/v1  (qwen-plus)
    2. SiliconFlow - https://api.siliconflow.cn/v1                     (Qwen/Qwen2.5-7B-Instruct)
    3. OpenRouter  - https://openrouter.ai/api/v1                      (auto)

If no endpoint is reachable the diagnoser falls back to a simple rule-based
heuristic that mirrors a subset of OracleDiagnoser logic so experiments never
crash due to network issues.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from openai import OpenAI

from .types import Diagnosis, ExecutionTrace

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_FAILURE_TYPES = {
    "missing_prerequisite",
    "missing_required",
    "skill_conflict",
    "redundant_substitute",
    "executor_mismatch",
}

SYSTEM_PROMPT = (
    "You are a skill-graph failure diagnoser. Given an execution trace, "
    "classify the failure into one of: missing_prerequisite, skill_conflict, "
    "redundant_substitute, executor_mismatch. "
    "Return ONLY a JSON list. Each element must have fields: "
    "failure_type, source_skill, target_skill, executor_id, reason."
)

# Endpoint candidates: (base_url, default_model)
_ENDPOINT_CANDIDATES = [
    ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    ("https://api.siliconflow.cn/v1", "Qwen/Qwen2.5-7B-Instruct"),
    ("https://openrouter.ai/api/v1", "auto"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_json_array(text: str) -> str:
    """Extract the outermost JSON array from *text*, tolerating markdown fences."""
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return "[]"
    return text[start : end + 1]


def _trace_cache_key(trace: ExecutionTrace) -> str:
    """Build a deterministic hash key for a trace so we can cache diagnoses."""
    payload = json.dumps(
        {
            "failure_type": trace.failure_type,
            "failure_detail": trace.failure_detail,
            "selected_skills": sorted(trace.selected_skills or []),
            "task_id": trace.task_id,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Rule-based fallback (used when the LLM API is unreachable)
# ---------------------------------------------------------------------------


def _rule_based_diagnose(trace: ExecutionTrace) -> list[Diagnosis]:
    """Simple deterministic diagnosis derived from failure_detail fields.

    This intentionally mirrors a subset of OracleDiagnoser so the experiment
    can continue even without network access.
    """
    ft = trace.failure_type
    d = trace.failure_detail or {}
    if ft == "missing_prerequisite":
        return [
            Diagnosis(
                ft,
                source_skill=d.get("prereq"),
                target_skill=d.get("skill"),
                reason="rule-based fallback: missing prerequisite",
            )
        ]
    if ft == "missing_required":
        return [
            Diagnosis(ft, source_skill=m, reason="rule-based fallback: missing required skill")
            for m in d.get("missing", [])
        ]
    if ft == "skill_conflict":
        return [
            Diagnosis(
                ft,
                source_skill=d.get("src"),
                target_skill=d.get("dst"),
                reason="rule-based fallback: skill conflict",
            )
        ]
    if ft == "redundant_substitute":
        return [
            Diagnosis(
                ft,
                source_skill=d.get("src"),
                target_skill=d.get("dst"),
                reason="rule-based fallback: redundant substitute",
            )
        ]
    if ft == "executor_mismatch":
        return [
            Diagnosis(
                ft,
                source_skill=d.get("skill"),
                executor_id=d.get("got"),
                reason="rule-based fallback: executor mismatch",
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Endpoint auto-detection
# ---------------------------------------------------------------------------


def _probe_endpoint(api_key: str, base_url: str, model: str) -> bool:
    """Return True if a simple chat completion succeeds."""
    try:
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=10)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            temperature=0,
            max_tokens=5,
        )
        return bool(resp.choices and resp.choices[0].message.content)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Endpoint probe failed %s: %s", base_url, exc)
        return False


def _detect_endpoint(api_key: str) -> tuple[str, str] | None:
    """Try each candidate endpoint and return the first that works."""
    for base_url, model in _ENDPOINT_CANDIDATES:
        logger.info("Probing endpoint %s (model=%s) ...", base_url, model)
        if _probe_endpoint(api_key, base_url, model):
            logger.info("Endpoint available: %s", base_url)
            return base_url, model
    return None


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _build_user_prompt(trace: ExecutionTrace) -> str:
    """Build a structured user prompt from an execution trace."""
    parts: list[str] = [
        "Analyze this execution trace and return a JSON list of diagnoses.",
        "",
        f"Task ID: {trace.task_id}",
        f"Method: {trace.method}",
        f"Round: {trace.round_idx}",
        f"Required Skills: {trace.selected_skills}",
        f"Selected Skills: {trace.selected_skills}",
        f"Assignments: {json.dumps(trace.assignments, ensure_ascii=False)}",
        f"Failure Type: {trace.failure_type}",
        f"Failure Detail: {json.dumps(trace.failure_detail, ensure_ascii=False)}",
        "",
        "Return a JSON list. Each object must have:",
        "  failure_type: one of missing_prerequisite, missing_required, "
        "skill_conflict, redundant_substitute, executor_mismatch",
        "  source_skill: the skill that caused the issue (or was missing)",
        "  target_skill: the other skill involved (if applicable)",
        "  executor_id: the executor involved (if applicable, else null)",
        "  reason: a short explanation",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# QwenDiagnoser
# ---------------------------------------------------------------------------


class QwenDiagnoser:
    """LLM-powered diagnoser that queries a Qwen-compatible chat API.

    Parameters
    ----------
    model : str | None
        Explicit model name. If *None*, uses ``QWEN_MODEL`` env-var or the
        model discovered during auto-detection.
    api_key : str | None
        API key. Falls back to ``DASHSCOPE_API_KEY`` / ``QWEN_API_KEY``
        environment variables.
    base_url : str | None
        Explicit base URL. If *None*, auto-detection is attempted.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self._api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
        if not self._api_key:
            raise RuntimeError(
                "No API key found. Set DASHSCOPE_API_KEY or QWEN_API_KEY "
                "environment variable, or pass api_key= explicitly."
            )

        # Resolve base_url + model: explicit > env > auto-detect
        explicit_base = base_url or os.getenv("DASHSCOPE_BASE_URL")
        explicit_model = model or os.getenv("QWEN_MODEL")

        if explicit_base and explicit_model:
            self._base_url = explicit_base
            self._model = explicit_model
        else:
            detected = _detect_endpoint(self._api_key)
            if detected is None:
                logger.warning(
                    "No LLM endpoint reachable. QwenDiagnoser will use "
                    "rule-based fallback for all diagnoses."
                )
                self._base_url = None
                self._model = None
                self._client = None
                self._cache: dict[str, list[Diagnosis]] = {}
                self.stats = {"llm_ok": 0, "llm_fallback": 0, "cache_hit": 0, "no_client": 0}
                return
            self._base_url = explicit_base or detected[0]
            self._model = explicit_model or detected[1]

        self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)
        self._cache: dict[str, list[Diagnosis]] = {}
        self.stats = {"llm_ok": 0, "llm_fallback": 0, "cache_hit": 0, "no_client": 0}
        logger.info("QwenDiagnoser ready: base_url=%s model=%s", self._base_url, self._model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def diagnose(self, trace: ExecutionTrace) -> list[Diagnosis]:
        """Diagnose a failed execution trace.

        Returns a list of :class:`Diagnosis` objects.  On any error the method
        falls back to :func:`_rule_based_diagnose` so experiments never crash.
        Results are cached per trace signature to avoid redundant API calls.
        """
        if trace.success:
            return []

        # Check cache first
        cache_key = _trace_cache_key(trace)
        if cache_key in self._cache:
            self.stats["cache_hit"] += 1
            return list(self._cache[cache_key])

        # If no client (detection failed at init), use fallback directly
        if self._client is None:
            self.stats["no_client"] += 1
            diagnoses = _rule_based_diagnose(trace)
            self._cache[cache_key] = diagnoses
            return list(diagnoses)

        # Try LLM, fall back on error
        try:
            diagnoses = self._call_llm(trace)
            self.stats["llm_ok"] += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM diagnose failed (%s); using rule-based fallback", exc)
            self.stats["llm_fallback"] += 1
            diagnoses = _rule_based_diagnose(trace)

        self._cache[cache_key] = diagnoses
        return list(diagnoses)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_llm(self, trace: ExecutionTrace) -> list[Diagnosis]:
        user_prompt = _build_user_prompt(trace)
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=512,
        )
        raw_text = response.choices[0].message.content or "[]"
        return self._parse_response(raw_text)

    @staticmethod
    def _parse_response(raw_text: str) -> list[Diagnosis]:
        """Parse the LLM JSON response into Diagnosis objects."""
        try:
            json_str = _extract_json_array(raw_text)
            items: list[dict[str, Any]] = json.loads(json_str)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to parse LLM JSON response: %s", exc)
            return []

        diagnoses: list[Diagnosis] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            ft = item.get("failure_type", "")
            if ft not in VALID_FAILURE_TYPES:
                logger.warning("Skipping invalid failure_type from LLM: %r", ft)
                continue
            diagnoses.append(
                Diagnosis(
                    failure_type=ft,
                    source_skill=item.get("source_skill"),
                    target_skill=item.get("target_skill"),
                    executor_id=item.get("executor_id"),
                    reason=item.get("reason", ""),
                )
            )
        return diagnoses
