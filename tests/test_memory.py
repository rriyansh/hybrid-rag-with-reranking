import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from backend.core.memory import MAX_HISTORY_CHARS, ConversationMemory


class MemoryTest(TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name) / "history.json"

    def test_retains_complete_turns_and_limits_context(self):
        memory = ConversationMemory(str(self.path), max_turns=1)
        memory.add_turn("tab", "old question", "old answer")
        memory.add_turn("tab", "latest question", "latest answer")
        reloaded = ConversationMemory(str(self.path))
        self.assertEqual(
            reloaded.get_formatted_history("tab"),
            "USER: latest question\nASSISTANT: latest answer",
        )
        reloaded.add_turn("tab", "Question", "a" * (MAX_HISTORY_CHARS * 2))
        self.assertLessEqual(len(reloaded.get_formatted_history("tab")), MAX_HISTORY_CHARS)
        self.assertEqual(reloaded.get_formatted_history("other"), "")

    def test_ignores_malformed_stored_records(self):
        self.path.write_text(json.dumps({"tab": [
            {"role": "assistant", "content": "Valid"},
            {"role": "system", "content": "Ignored"},
            {"role": ["user"], "content": []},
            False,
        ], "broken": True}))
        self.assertEqual(ConversationMemory(str(self.path)).get_formatted_history("tab"), "ASSISTANT: Valid")

    def test_failed_replacement_leaves_old_file_and_state_untouched(self):
        memory = ConversationMemory(str(self.path))
        memory.add_turn("tab", "before", "before")
        previous_file = self.path.read_bytes()
        with patch("pathlib.Path.replace", side_effect=OSError("disk unavailable")):
            with self.assertRaises(OSError):
                memory.add_turn("tab", "after", "after")
        self.assertEqual(self.path.read_bytes(), previous_file)
        self.assertNotIn("after", memory.get_formatted_history("tab"))
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
