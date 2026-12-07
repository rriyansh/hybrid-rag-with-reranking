"""Local conversation memory with bounded reads and atomic updates."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_HISTORY_CHARS = 12_000


class ConversationMemory:
    def __init__(self, storage_path: str = "chat_memory.json", max_turns: int = 12):
        self.storage_file = Path(storage_path)
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        self.max_turns = max_turns
        self.sessions = self._load()

    def _load(self):
        try:
            records = json.loads(self.storage_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(records, dict):
            return {}
        sessions = {}
        for session_id, messages in records.items():
            if not isinstance(messages, list):
                continue
            clean = [
                {"role": item["role"], "content": item["content"]}
                for item in messages
                if isinstance(item, dict)
                and item.get("role") in ("user", "assistant")
                and isinstance(item.get("content"), str)
            ]
            if clean:
                sessions[session_id] = clean[-(self.max_turns * 2):]
        return sessions

    def _replace(self, updated):
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=".chat-memory-",
                dir=self.storage_file.parent, delete=False,
            ) as output:
                temporary = Path(output.name)
                json.dump(updated, output, ensure_ascii=False, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(self.storage_file)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
        self.sessions = updated

    def add_turn(self, session_id: str, question: str, answer: str):
        messages = self.sessions.get(session_id, []) + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        self._replace({**self.sessions, session_id: messages[-(self.max_turns * 2):]})

    def get_formatted_history(self, session_id: str) -> str:
        remaining = MAX_HISTORY_CHARS
        lines = []
        for message in reversed(self.sessions.get(session_id, ())):
            prefix = message["role"].upper() + ": "
            if remaining <= len(prefix):
                break
            content = message["content"][:remaining - len(prefix)]
            line = prefix + content
            lines.append(line)
            remaining -= len(line) + 1
        return "\n".join(reversed(lines))

    def clear_session(self, session_id: str):
        if session_id in self.sessions:
            self._replace({key: value for key, value in self.sessions.items() if key != session_id})
