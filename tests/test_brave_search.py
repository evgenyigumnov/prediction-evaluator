from __future__ import annotations

import json
import os
import unittest
import urllib.parse
from unittest.mock import patch

from predictor.config import AppConfig
from predictor.discovery import (
    AutomaticWebSearchAdapter,
    BraveSearchApiAdapter,
    SearchResult,
)


class _FakeResponse:
    def __init__(self, payload: object):
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size: int = -1) -> bytes:
        return self.body


def _config(**search_overrides) -> AppConfig:
    search = {
        "braveApiKeyEnv": "BRAVE_SEARCH_API_KEY",
        "braveEndpoint": "https://api.search.brave.com/res/v1/web/search",
        "braveCount": 10,
        "braveCountry": "ALL",
        "braveSearchLang": "",
        "timeoutSeconds": 7,
        "maxConcurrentRequests": 1,
        "providerFailureCooldownSeconds": 0,
        "endpoint": "",
    }
    search.update(search_overrides)
    return AppConfig(values={"search": search})


class BraveSearchTests(unittest.TestCase):
    def test_api_uses_subscription_token_and_maps_web_results(self):
        payload = {
            "web": {
                "results": [{
                    "url": "https://example.org/history",
                    "title": "Historical record",
                    "description": "A reliable historical account.",
                    "page_age": "2020-04-15T08:00:00Z",
                    "profile": {"name": "Example Archive"},
                }]
            }
        }
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-token"}):
            adapter = BraveSearchApiAdapter(_config())
            with patch("predictor.discovery.urllib.request.urlopen", return_value=_FakeResponse(payload)) as urlopen:
                results, provider = adapter.search_with_provider("historical event")

        request = urlopen.call_args.args[0]
        headers = {key.lower(): value for key, value in request.header_items()}
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        self.assertEqual(provider, "brave")
        self.assertEqual(headers["x-subscription-token"], "test-token")
        self.assertEqual(params["q"], ["historical event"])
        self.assertEqual(params["country"], ["ALL"])
        self.assertEqual(params["count"], ["10"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].provider, "brave")
        self.assertEqual(results[0].url, "https://example.org/history")
        self.assertEqual(results[0].title, "Historical record")
        self.assertEqual(results[0].snippet, "A reliable historical account.")
        self.assertEqual(results[0].author, "Example Archive")
        self.assertEqual(results[0].published_at, "2020-04-15")

    def test_api_rejects_malformed_response_instead_of_returning_empty_success(self):
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-token"}):
            adapter = BraveSearchApiAdapter(_config())
            with patch("predictor.discovery.urllib.request.urlopen", return_value=_FakeResponse({"results": []})):
                with self.assertRaisesRegex(RuntimeError, "web.results"):
                    adapter.search("historical event")

    def test_brave_is_first_when_token_is_set(self):
        expected = SearchResult(url="https://example.org/result", title="Brave result")
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-token"}):
            adapter = AutomaticWebSearchAdapter(_config())
            with patch.object(adapter.brave, "search", return_value=[expected]) as brave_search:
                results, provider = adapter.search_with_provider("a query")

        self.assertEqual(provider, "brave")
        self.assertEqual(results, [expected])
        brave_search.assert_called_once_with("a query")

    def test_brave_failure_falls_back_and_preserves_provider_provenance(self):
        fallback_result = SearchResult(url="https://example.org/fallback", title="Fallback")
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "test-token"}):
            with patch("predictor.discovery._search_parallel", return_value=[fallback_result]):
                adapter = AutomaticWebSearchAdapter(_config())
                with patch.object(adapter.brave, "search", side_effect=RuntimeError("HTTP 429")):
                    results, provider = adapter.search_with_provider("a query")

        self.assertEqual(provider, "parallel")
        self.assertEqual(results[0].provider, "parallel")
        self.assertEqual(results[0].query, "a query")

    def test_missing_token_keeps_existing_public_fallback_chain(self):
        with patch.dict(os.environ, {}, clear=True):
            adapter = AutomaticWebSearchAdapter(_config())

        self.assertFalse(adapter.brave.configured)
        self.assertNotIn("brave", [provider for provider, _search in adapter._providers])
        self.assertIn("parallel", [provider for provider, _search in adapter._providers])


if __name__ == "__main__":
    unittest.main()
