"""YAML and environment configuration loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULTS: dict[str, Any] = {
    "llm": {
        "provider": "",
        "baseUrl": "",
        "api": "openai-completions",
        "auth": "none",
        "apiKeyEnv": "LLM_API_KEY",
        "model": "",
        "contextWindow": 131072,
        "maxTokens": 32768,
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "input": ["text"],
        "timeoutSeconds": 120,
        "retries": 2,
    },
    "search": {
        "provider": "http-json",
        "endpoint": "",
        "apiKeyEnv": "SEARCH_API_KEY",
        "braveApiKeyEnv": "BRAVE_SEARCH_API_KEY",
        "braveEndpoint": "https://api.search.brave.com/res/v1/web/search",
        "braveCount": 10,
        "braveCountry": "ALL",
        "braveSearchLang": "",
        "queryParam": "q",
        "resultsPath": "results",
        "timeoutSeconds": 12,
        "maxConcurrentRequests": 2,
        "providerFailureCooldownSeconds": 5,
    },
    "paths": {
        "database": "data/prediction.sqlite",
        "sources": "data/sources",
        "imports": "data/imports",
        "reports": "reports",
    },
    "pipeline": {
        "userAgent": "PredictionEvaluator/0.1",
        "requestTimeoutSeconds": 30,
        "maxDownloadBytes": 20_000_000,
        "chunkChars": 18_000,
        "chunkOverlap": 1_000,
        "maxSearchQueries": 32,
        "discoveryStratumYears": 5,
        "includeCompletenessAudit": True,
        "maxCompletenessAuditQueries": 8,
        "scoreSearchWorkers": 6,
        "scoreFetchWorkers": 6,
        "scoreLlmWorkers": 1,
        "maxEvidencePagesPerForecast": 12,
        "maxConcurrentRequestsPerDomain": 2,
        "maxQueuedIoTasks": 12,
        "discoveryWorkers": 4,
        "ingestWorkers": 6,
        "scoreProgressSeconds": 10,
    },
}


def _merge(target: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value
    return target


def _read_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class AppConfig:
    values: dict[str, Any]
    config_file: Path | None = None

    def section(self, name: str) -> dict[str, Any]:
        return self.values.get(name, {})

    def path(self, name: str) -> Path:
        paths = self.section("paths")
        env_db = os.environ.get("PREDICTOR_DB") if name == "database" else None
        raw = env_db or paths[name]
        value = Path(str(raw)).expanduser()
        return value if value.is_absolute() else Path.cwd() / value

    def secret(self, section_name: str) -> str | None:
        section = self.section(section_name)
        env_name = str(section.get("apiKeyEnv") or "")
        if not env_name:
            return None
        return os.environ.get(env_name) or None

    @property
    def llm_configured(self) -> bool:
        llm = self.section("llm")
        return bool(llm.get("baseUrl") and llm.get("model"))

    @property
    def search_configured(self) -> bool:
        search = self.section("search")
        brave_env = str(search.get("braveApiKeyEnv") or "BRAVE_SEARCH_API_KEY")
        return bool(search.get("endpoint") or os.environ.get(brave_env))


def load_config(config_path: str | None = None) -> AppConfig:
    _read_dotenv(Path.cwd() / ".env")
    selected = config_path or os.environ.get("PREDICTOR_CONFIG")
    path = Path(selected).expanduser() if selected else Path.cwd() / "config.yaml"
    if not path.is_absolute():
        path = Path.cwd() / path
    values = _merge({key: value.copy() if isinstance(value, dict) else value for key, value in DEFAULTS.items()}, {})
    if path.is_file():
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Install the project dependencies first: python -m pip install -e . (PyYAML is required)") from exc
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration root must be a YAML mapping: {path}")
        values = _merge(values, loaded)
        return AppConfig(values=values, config_file=path)
    if selected:
        raise FileNotFoundError(f"Configuration file not found: {path}")
    return AppConfig(values=values, config_file=None)
