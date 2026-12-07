import json
from pathlib import Path
from typing import Dict, List


class ConversationMemory:
    def __init__(self, storage_path: str = "chat_memory.json", max_turns: int = 12):
        self.storage_file = Path(storage_path)
        self.max_turns = max_turns
        self.sessions: Dict[str, List[Dict[str, str]]] = self._load()

    def _load(self) -> Dict[str, List[Dict[str, str]]]:
        if self.storage_file.exists():
            try:
                return json.loads(self.storage_file.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self):
        self.storage_file.write_text(json.dumps(self.sessions, indent=2), encoding="utf-8")

    def add_message(self, session_id: str, role: str, content: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "content": content})
        if len(self.sessions[session_id]) > self.max_turns * 2:
            self.sessions[session_id] = self.sessions[session_id][-(self.max_turns * 2):]
        self._save()

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        return self.sessions.get(session_id, [])

    def get_formatted_history(self, session_id: str) -> str:
        history = self.get_history(session_id)
        return "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history])

    def clear_session(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]
            self._save()
