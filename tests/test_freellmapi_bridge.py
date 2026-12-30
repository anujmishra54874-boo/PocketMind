import http.server
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from pocketmind import freellmapi_bridge  # noqa: E402


class _MockChatHandler(http.server.BaseHTTPRequestHandler):
    seen_auth = None
    seen_model = None

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockChatHandler.seen_auth = self.headers.get("Authorization")
        _MockChatHandler.seen_model = body.get("model")
        raw = json.dumps({"choices": [{"message": {"content": "hello from mock freellmapi"}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


class FreeLLMAPIOptInTest(unittest.TestCase):
    def test_disabled_by_default_makes_no_call(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("FREELLMAPI_")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(freellmapi_bridge.is_enabled())
            with mock.patch("urllib.request.urlopen") as m:
                self.assertIsNone(freellmapi_bridge.try_ask("hi"))
                m.assert_not_called()

    def test_enabled_calls_mock_endpoint(self):
        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockChatHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()
        try:
            with mock.patch.dict(
                os.environ,
                {
                    "FREELLMAPI_URL": f"http://127.0.0.1:{port}",
                    "FREELLMAPI_API_KEY": "test-placeholder-key",
                    "FREELLMAPI_MODEL": "auto",
                },
                clear=False,
            ):
                self.assertTrue(freellmapi_bridge.is_enabled())
                reply = freellmapi_bridge.try_ask("ping")
                self.assertEqual(reply, "hello from mock freellmapi")
                self.assertEqual(_MockChatHandler.seen_auth, "Bearer test-placeholder-key")
                self.assertEqual(_MockChatHandler.seen_model, "auto")
        finally:
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
