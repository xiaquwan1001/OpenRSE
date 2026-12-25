"""Key-free checks for provider diagnostics and the litellm request/ledger path."""

import json
import os
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pydantic import BaseModel

from openrse.contracts import ModelConfig
from openrse.runtime.budget import BudgetExceeded, BudgetLedger
from openrse.runtime.llm import (
    ApiRequestError,
    JsonReasoner,
    _safe_text,
    _safe_url,
    check_api,
    classify_api_error,
    redact,
)
from openrse.store import RunStore

SECRET = "dummy-secret-abc123"


class Echo(BaseModel):
    ok: bool


def completion(content):
    return {
        "id": "mock", "object": "chat.completion", "created": 0, "model": "mock",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }


def api_error(status, message):
    return {"status": status, "body": {"error": {"message": message, "type": "invalid_request_error"}}}


class TestDiagnostics(unittest.TestCase):
    def test_safe_text_redacts_key_url_and_tokens(self):
        text = _safe_text(f"key {SECRET} url http://u:p@host/v1 Bearer tok123 sk-abcDEF", SECRET)
        self.assertNotIn(SECRET, text)
        self.assertNotIn("tok123", text)
        self.assertNotIn("sk-abc", text)
        self.assertNotIn("http", text)

    def test_safe_url_drops_credentials_and_query(self):
        self.assertEqual(_safe_url("http://user:pass@host:8080/v1?key=x", "k"), "http://host:8080/v1")

    def test_redact_drops_secret_fields_and_values(self):
        value = {"api_key": "x", "nested": {"Authorization": "b", "ok": SECRET}}
        self.assertEqual(redact(value, (SECRET,)), {"nested": {"ok": "[REDACTED]"}})

    def test_mentioned_parameters_use_word_boundaries(self):
        self.assertEqual(classify_api_error(Exception("upstream gateway error")).diagnostic["mentioned_parameters"], [])
        self.assertEqual(classify_api_error(Exception("stream closed")).diagnostic["mentioned_parameters"], ["stream"])
        self.assertEqual(classify_api_error(Exception("parameter max_tokens is too large")).diagnostic["mentioned_parameters"], ["max_tokens"])

    def test_categories_without_provider_call(self):
        class NotFoundError(Exception):
            status_code = 404
        self.assertEqual(classify_api_error(NotFoundError("missing")).diagnostic["category"], "route_or_model_not_found")


class _ProviderServer:
    def __init__(self):
        self.scenario = []
        self.requests = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", 0))
                owner.requests.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(self.rfile.read(length)),
                })
                item = owner.scenario.pop(0) if owner.scenario else api_error(500, "empty scenario")
                payload = json.dumps(item["body"]).encode()
                self.send_response(item["status"])
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@unittest.skipUnless(__import__("importlib").util.find_spec("litellm"), "agent extra not installed")
class TestMockProvider(unittest.TestCase):
    def setUp(self):
        self.provider = _ProviderServer().__enter__()
        self.addCleanup(self.provider.__exit__, None, None, None)
        self.env = unittest.mock.patch.dict(
            os.environ, {"OPENRSE_API_KEY": SECRET, "OPENRSE_API_BASE": self.provider.base})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.config = ModelConfig(
            model_name="openai/deepseek-v4.1-flash", max_tokens=128, temperature=None, timeout_seconds=10)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = RunStore(Path(self.temp.name))
        self.addCleanup(self.store.close)

    def ledger(self, max_calls=50):
        return BudgetLedger(self.store, max_calls=max_calls, max_calls_per_round=max_calls, wall_time_seconds=120)

    def test_check_api_success_and_non_json(self):
        self.provider.scenario = [{"status": 200, "body": completion('{"ok": true}')},
                                  {"status": 200, "body": completion("not json")}]
        result = check_api(self.config)
        self.assertTrue(result["json_ok"])
        self.assertEqual(result["total_tokens"], 7)
        request = self.provider.requests[0]
        self.assertTrue(request["headers"]["authorization"].endswith(SECRET))
        self.assertFalse(check_api(self.config)["json_ok"])

    def test_auth_error_does_not_leak_key_or_url_credentials(self):
        message = f"bad key {SECRET} see http://u:p@host/v1?key={SECRET}"
        self.provider.scenario = [api_error(401, message)]
        with self.assertRaises(ApiRequestError) as caught:
            check_api(self.config)
        diagnostic = json.dumps(caught.exception.diagnostic)
        self.assertEqual(caught.exception.diagnostic["category"], "authentication")
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertNotIn(SECRET, diagnostic)
        self.assertNotIn("u:p@host", diagnostic)
        self.assertIn("bad key", caught.exception.diagnostic["probe_details"]["provider_error"]["message"])

    def test_reasoner_success_accounts_call_and_tokens(self):
        self.provider.scenario = [{"status": 200, "body": completion('{"ok": true}')}]
        ledger = self.ledger()
        result = JsonReasoner(self.config, ledger).complete("probe", {"x": 1}, Echo)
        self.assertTrue(result.ok)
        snapshot = ledger.snapshot()
        self.assertEqual((snapshot["calls"], snapshot["tokens"], snapshot["unknown_cost_calls"]), (1, 7, 1))
        body = self.provider.requests[0]["body"]
        self.assertIn("schema", body["messages"][1]["content"])
        self.assertNotIn("temperature", body)

    def test_reasoner_corrects_invalid_json_once(self):
        self.provider.scenario = [{"status": 200, "body": completion("not-json")},
                                  {"status": 200, "body": completion('{"ok": true}')}]
        ledger = self.ledger()
        self.assertTrue(JsonReasoner(self.config, ledger).complete("probe", {}, Echo).ok)
        self.assertEqual(ledger.snapshot()["calls"], 2)
        messages = self.provider.requests[1]["body"]["messages"]
        self.assertEqual(len(messages), 4)
        self.assertIn("not valid for the supplied JSON schema", messages[-1]["content"])

    def test_reasoner_double_invalid_fails_but_stays_accounted(self):
        self.provider.scenario = [{"status": 200, "body": completion("bad")},
                                  {"status": 200, "body": completion("bad")}]
        ledger = self.ledger()
        with self.assertRaisesRegex(ValueError, "after one format correction"):
            JsonReasoner(self.config, ledger).complete("probe", {}, Echo)
        self.assertEqual(ledger.snapshot()["calls"], 2)

    def test_transient_error_retries_and_records_event(self):
        self.provider.scenario = [{"status": 503, "body": {"error": {"message": "busy"}}},
                                  {"status": 200, "body": completion('{"ok": true}')}]
        ledger = self.ledger()
        self.assertTrue(JsonReasoner(self.config, ledger).complete("probe", {}, Echo).ok)
        self.assertEqual(ledger.snapshot()["calls"], 2)
        events = [e for e in self.store.snapshot()["events"] if e["kind"] == "provider_retry"]
        self.assertEqual(len(events), 1)

    def test_budget_blocks_before_request(self):
        self.provider.scenario = [{"status": 200, "body": completion('{"ok": true}')},
                                  {"status": 200, "body": completion('{"ok": true}')}]
        ledger = self.ledger(max_calls=1)
        JsonReasoner(self.config, ledger).complete("probe", {}, Echo)
        with self.assertRaises(BudgetExceeded):
            JsonReasoner(self.config, ledger).complete("probe", {}, Echo)
        self.assertEqual(len(self.provider.requests), 1)

    def test_temperature_forwarded_only_when_configured(self):
        config = self.config.model_copy(update={"temperature": 0.7})
        self.provider.scenario = [{"status": 200, "body": completion('{"ok": true}')}]
        check_api(config)
        self.assertEqual(self.provider.requests[0]["body"].get("temperature"), 0.7)


if __name__ == "__main__":
    unittest.main()
