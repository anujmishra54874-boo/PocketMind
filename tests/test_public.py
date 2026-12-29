import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from pocketmind import server, starter  # noqa: E402


class PublicEditionTest(unittest.TestCase):
    def test_user_chat_math_memory_and_no_owner_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = server.UserApp(Path(tmp))
            self.assertEqual(app.answer("15% of 2400")["text"], "360")
            app.answer("remember that my city is Pune")
            self.assertIn("Pune", app.answer("what do you know about me")["text"])
            self.assertFalse(any(name.startswith("post_" + "owner") for name in dir(app)))
            self.assertFalse(any(name.startswith("post_" + "connectors") for name in dir(app)))
            self.assertGreaterEqual(len(starter.knowledge_pairs()), 100)


if __name__ == "__main__":
    unittest.main()
