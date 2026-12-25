"""Provider requests, structured reasoning, diagnostics and accounted retries."""

from __future__ import annotations
from pydantic import BaseModel, ValidationError
from typing import Any, TypeVar
from urllib.parse import quote, urlsplit, urlunsplit
import json
import math
import os
import re
import time
from openrse.contracts import ModelConfig
from openrse.runtime.budget import begin_provider, end_provider


class ApiRequestError(RuntimeError):
    def __init__(self, diagnostic: dict):
        self.diagnostic = diagnostic
        status = diagnostic["http_status"]
        super().__init__(f"API request failed: {diagnostic['category']}"
                         f" (HTTP {status if status is not None else 'unavailable'}). "
                         + diagnostic["hint"])


def classify_api_error(exc: Exception) -> ApiRequestError:
    status = getattr(exc, "status_code", None)
    if type(status) is not int or not 100 <= status <= 599:
        status = None
    kind = type(exc).__name__
    # Inspect text only to choose fixed public labels. Do not return any substring.
    description = str(exc).lower()
    category, hint = "provider_error", "Check provider status and API compatibility."
    if kind == "UnsupportedParamsError":
        category, hint = "unsupported_parameters", "The selected model or route rejects request parameters."
    elif kind == "AuthenticationError" or status == 401:
        category, hint = "authentication", "Verify the key in the launching terminal and its provider."
    elif "insufficient_quota" in description or "insufficient balance" in description or status == 402:
        category, hint = "quota", "Check the provider account balance and quota."
    elif status == 403 or kind == "PermissionDeniedError":
        category, hint = "permission", "Check model/group access and any client restrictions on this key."
    elif status == 404 or kind == "NotFoundError":
        category, hint = "route_or_model_not_found", "Verify Base URL, Chat Completions support and the exact model ID."
    elif status == 429 or kind == "RateLimitError":
        category, hint = "rate_limit_or_quota", "Check provider rate limits and quota."
    elif kind in {"Timeout", "APITimeoutError", "TimeoutError"} or status in {408, 504}:
        category, hint = "timeout", "The model or upstream route did not respond within the timeout."
    elif kind == "APIConnectionError":
        category, hint = "connection", "Check connectivity, proxy and TLS from the launching terminal."
    elif status == 400 or kind == "BadRequestError":
        category, hint = "bad_request", "Check model-specific parameters and Chat Completions compatibility."
    elif status is not None and status >= 500:
        category, hint = "upstream_service", "The gateway or upstream model returned a server error."
    fields = [name for name in ("max_tokens", "max_completion_tokens", "temperature", "reasoning_content",
                               "reasoning_effort", "tool_choice", "tools", "messages", "stream")
              if re.search(r"\b" + re.escape(name) + r"\b", description)]
    return ApiRequestError({"category": category, "http_status": status,
                            "mentioned_parameters": fields, "hint": hint})


def is_transient_provider_error(error):
    return (error.diagnostic["http_status"] in {408, 500, 502, 503, 504}
            or error.diagnostic["category"] in {"connection", "timeout"})


def retry_transient_provider(call, ledger, *, check=None, role="provider", remaining_seconds=None):
    """The caller accounts for every attempt, including failures of unknown cost."""
    check = check or ledger.check
    for attempt in range(3):
        check()
        try:
            return call()
        except ApiRequestError as exc:
            if not is_transient_provider_error(exc) or attempt == 2:
                raise
            check()
            delay = attempt + 1
            if (remaining_seconds or ledger.remaining_seconds)() <= delay:
                raise
            store = getattr(ledger, "store", None)
            if store is not None:
                store.add_event("provider_retry", {"role": role, "attempt": attempt + 1,
                    "next_attempt": attempt + 2, "delay_seconds": delay,
                    "category": exc.diagnostic["category"], "http_status": exc.diagnostic["http_status"]})
            time.sleep(delay)
    raise AssertionError("Unreachable")


T = TypeVar("T", bound=BaseModel)


class ModelConfigurationError(ValueError):
    pass


def provider_kwargs(config: ModelConfig) -> dict[str, Any]:
    if not config.model_name:
        raise ModelConfigurationError("Set model.model_name before using the live backend.")
    key = os.environ.get(config.api_key_env)
    if not key:
        raise ModelConfigurationError(f"Set the environment variable {config.api_key_env} before running a live model.")
    kwargs: dict[str, Any] = {
        "api_key": key, "max_tokens": config.max_tokens,
        "timeout": config.timeout_seconds,
        "max_retries": 0,  # Every transport retry must pass our durable ledger.
    }
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    base = os.environ.get(config.api_base_env)
    if base:
        kwargs["api_base"] = base
    return kwargs


def redact(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Remove provider config secrets and their literal values from saved trajectories."""
    if isinstance(value, dict):
        return {k: redact(v, secrets) for k, v in value.items()
                if not any(word in str(k).lower() for word in ("api_key", "api_base", "authorization", "password"))}
    if isinstance(value, (list, tuple)):
        return [redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return value
    return value


def response_usage(response: Any) -> int:
    usage = getattr(response, "usage", None)
    return int(getattr(usage, "total_tokens", 0) or 0)


def schema_feedback(error, secrets=()):
    """Return actionable locations/types, never model values or validator context."""
    if not isinstance(error, ValidationError):
        return {"schema_error_type": type(error).__name__, "schema_location": "result"}
    issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
    location = ".".join(str(part)[:80] for part in issue["loc"])[:240] or "result"
    feedback = {"schema_error_type": issue["type"][:80], "schema_location": location}
    if issue["type"] in {"observation_contract", "selected_probe_mismatch", "selected_action_mismatch",
                         "selected_probe_observation_mismatch", "execution_contract",
                         "unbound_execution_blocker", "wrong_execution_constraint_value",
                         "unknown_hard_constraint", "missing_blocker_evidence", "ready_with_blocking_evidence"}:
        feedback["correction"] = issue["msg"][:1000]
    return redact(feedback, secrets)


def response_cost(litellm: Any, response: Any, model_name: str) -> float | None:
    try:
        cost = float(litellm.completion_cost(completion_response=response, model=model_name))
        return cost if cost >= 0 and math.isfinite(cost) else None
    except Exception:
        return None


class InvalidPlanOutput(ValueError):
    """A regenerated plan still could not be parsed as JSON."""


class JsonReasoner:
    def __init__(self, model_config: ModelConfig, ledger):
        self.config = model_config
        self.ledger = ledger

    def complete(self, task: str, payload: dict, response_type: type[T]) -> T:
        if self.config.backend != "litellm":
            raise ModelConfigurationError("JsonReasoner requires backend: litellm.")
        kwargs = provider_kwargs(self.config)
        try:
            import litellm
        except ImportError as exc:
            raise ModelConfigurationError("Install OpenRSE's live dependencies with pip install -e '.[agent]'.") from exc
        from openrse.runtime.context import bounded_context
        payload = bounded_context({k: v for k, v in payload.items() if k != "_handoff"}, task)
        messages = [
            {"role": "system", "content": "Return only one JSON object matching the supplied schema. "
             "Use observed evidence. Do not invent experiment measurements, commands or artifacts."},
            {"role": "user", "content": json.dumps({"task": task, "input": payload,
             "schema": response_type.model_json_schema()}, ensure_ascii=False, default=str)},
        ]
        for attempt in range(3 if task == "build_plan" else 2):
            def request():
                self.ledger.check()
                request_kwargs = kwargs | {"timeout": min(self.config.timeout_seconds, self.ledger.remaining_seconds())}
                attempt_id = begin_provider(self.ledger, f"{task}/{attempt+1}")
                try:
                    response = litellm.completion(model=self.config.model_name, messages=messages, **request_kwargs)
                except Exception as exc:
                    # A provider error can happen after billing; never report it as a free call.
                    end_provider(self.ledger, attempt_id, None, status="provider_error")
                    raise classify_api_error(exc) from None
                end_provider(self.ledger, attempt_id, response_cost(litellm, response, self.config.model_name), response_usage(response))
                return response
            response = retry_transient_provider(request, self.ledger, role=task)
            secrets = tuple(str(kwargs[name]) for name in ("api_key", "api_base") if kwargs.get(name))
            content = redact(response.choices[0].message.content, secrets)
            try:
                return response_type.model_validate_json(content)
            except (ValidationError, ValueError, TypeError) as exc:
                issue = schema_feedback(exc, secrets)
                if attempt:
                    if task != "build_plan":
                        raise ValueError(f"Invalid JSON response for {task} after one format correction.") from None
                    if issue["schema_error_type"] == "json_invalid" and issue["schema_location"] == "result":
                        if attempt == 2:
                            raise InvalidPlanOutput(json.dumps(issue)) from None
                        messages = messages[:2] + [{
                            "role": "user",
                            "content": "Regenerate the plan from the original input. Return one complete JSON object "
                                       "matching the supplied schema, without Markdown or commentary.",
                        }]
                        continue
                    from openrse.execution.interfaces import InvalidObservationPlan
                    raise InvalidObservationPlan("Planning failed before handoff after one correction: "
                        + json.dumps(issue)) from None
                messages.append({"role": "assistant", "content": content if isinstance(content, str) else ""})
                messages.append({"role": "user", "content": "The response was not valid for the supplied JSON schema. "
                                 + json.dumps(issue) + " Recheck that field and all request-specific schema constraints. "
                                 "Return a complete corrected JSON object, without Markdown fences."})
        raise AssertionError("Unreachable")


def _safe_text(value: str, key: str) -> str:
    # Redact before truncating so a partial credential cannot survive truncation.
    for secret in (key, quote(key, safe="")):
        if secret:
            value = value.replace(secret, "[REDACTED]")
    value = re.sub(r"(?i)\bBearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", value)
    value = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", value)
    # Provider messages may echo URLs containing credentials or query tokens.
    value = re.sub(r"https?://[^\s\"'<>]+", "[URL REDACTED]", value)
    return "".join(c for c in value if c.isprintable() or c in "\n\t")[:1200]


def _safe_url(value: str, key: str) -> str | None:
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return None
        host = parts.hostname
        if ":" in host:
            host = f"[{host}]"
        if parts.port is not None:
            host += f":{parts.port}"
        clean = urlunsplit((parts.scheme, host, parts.path, "", ""))
        for secret in (key, quote(key, safe="")):
            if secret:
                clean = clean.replace(secret, "[REDACTED]")
        return clean[:500]
    except ValueError:
        return None


def _probe_error_details(exc: Exception, kwargs: dict, model: str) -> dict:
    key = kwargs["api_key"]
    base = kwargs.get("api_base")
    details = {"model_name": _safe_text(model, key), "api_base_configured": bool(base),
               "configured_api_base": _safe_url(base, key) if base else None,
               "protocol": "chat_completions", "provider_error": {}}
    response = getattr(exc, "response", None)
    try:
        request = getattr(response, "request", None) or getattr(exc, "request", None)
        details["exception_request_url"] = _safe_url(str(request.url), key) if request else None
    except (AttributeError, RuntimeError):
        details["exception_request_url"] = None
    # Only select public error fields, never headers, prompts, or full exception text.
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        try:
            body = response.json() if response is not None else None
        except (ValueError, AttributeError, RuntimeError):
            body = None
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            details["provider_error"] = {name: _safe_text(error[name], key)
                                         for name in ("message", "code", "type")
                                         if isinstance(error.get(name), str)}
    return details


def check_api(config: ModelConfig) -> dict:
    if config.backend != "litellm":
        raise ValueError("check-api requires a live litellm configuration.")
    import litellm
    kwargs = provider_kwargs(config)
    try:
        response = litellm.completion(
            model=config.model_name,
            messages=[{"role": "user", "content": 'Return only the JSON object {"ok": true}.'}],
            num_retries=0, **kwargs,
        )
    except Exception as exc:
        error = classify_api_error(exc)
        error.diagnostic["probe_details"] = _probe_error_details(exc, kwargs, config.model_name)
        raise error from None
    message = response.choices[0].message
    try:
        parsed = json.loads(message.content)
        valid = isinstance(parsed, dict) and set(parsed) == {"ok"} and parsed["ok"] is True
    except (ValueError, TypeError):
        valid = False
    finish = response.choices[0].finish_reason
    return {"api_request_sent": True, "requests": 1, "model_name": config.model_name,
            "json_ok": valid, "finish_reason": finish if finish in {"stop", "length", "tool_calls", "content_filter"} else "other",
            "total_tokens": response_usage(response), "tools_verified": False}
