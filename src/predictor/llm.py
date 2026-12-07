"""Minimal OpenAI-compatible chat client with local JSON validation."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import AppConfig


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    value: dict[str, Any]
    raw: str
    model: str


def _completion_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def parse_json_response(content: str) -> dict[str, Any]:
    value = content.strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Response did not contain a JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object at the response root")
    return parsed


class OpenAICompatibleClient:
    def __init__(self, config: AppConfig):
        self.settings = config.section("llm")
        self.base_url = str(self.settings.get("baseUrl") or "").strip()
        self.model = str(self.settings.get("model") or "")
        self.api_key = config.secret("llm")

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)

    def ask_json(
        self,
        system: str,
        user: str,
        validator=None,
        *,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if not self.configured:
            raise LLMError("LLM is not configured. Set llm.baseUrl and llm.model in config.yaml.")
        if str(self.settings.get("auth", "none")).lower() != "none" and not self.api_key:
            raise LLMError(f"LLM authentication is enabled but environment variable {self.settings.get('apiKeyEnv')} is empty.")
        retry_limit = max(0, int(self.settings.get("retries", 2)))
        feedback = ""
        last_error = ""
        for attempt in range(retry_limit + 1):
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user + feedback},
            ]
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": int(self.settings.get("maxTokens", 8192)),
            }
            if reasoning_effort:
                payload["reasoning_effort"] = str(reasoning_effort)
            if isinstance(chat_template_kwargs, dict) and chat_template_kwargs:
                payload["chat_template_kwargs"] = chat_template_kwargs
            request = urllib.request.Request(
                _completion_url(self.base_url),
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            if str(self.settings.get("auth", "none")).lower() != "none" and self.api_key:
                request.add_header("Authorization", f"Bearer {self.api_key}")
            try:
                with urllib.request.urlopen(request, timeout=float(self.settings.get("timeoutSeconds", 120))) as response:
                    body = json.loads(response.read().decode("utf-8", errors="replace"))
                content = body["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
                parsed = parse_json_response(str(content))
                if validator:
                    validator(parsed)
                return LLMResponse(parsed, str(content), str(body.get("model") or self.model))
            except urllib.error.HTTPError as exc:
                details = exc.read(2000).decode("utf-8", errors="replace")
                raise LLMError(f"Model endpoint returned HTTP {exc.code}: {details[:500]}") from exc
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                if attempt >= retry_limit:
                    break
                feedback = f"\n\nThe previous response failed local JSON validation ({last_error}). Return one corrected JSON object only."
        raise LLMError(f"Model response failed after {retry_limit + 1} attempt(s): {last_error}")

    def check(self) -> tuple[bool, str]:
        if not self.configured:
            return False, "not configured (set llm.baseUrl and llm.model)"
        url = self.base_url.rstrip("/")
        if url.endswith("/chat/completions"):
            url = url[: -len("/chat/completions")]
        if not url.endswith("/models"):
            url += "/models" if url.endswith("/v1") else "/v1/models"
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        if str(self.settings.get("auth", "none")).lower() != "none" and self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(request, timeout=min(float(self.settings.get("timeoutSeconds", 120)), 15)) as response:
                response.read(2000)
            return True, "endpoint reachable"
        except (urllib.error.URLError, TimeoutError, urllib.error.HTTPError) as exc:
            return False, f"endpoint unavailable: {exc}"
