from typing import Dict, List

class ConversationMemory:
    def __init__(self, max_turns: int = 10):
        self.sessions: Dict[str, List[Dict[str, str]]] = {}
        self.max_turns = max_turns

    def add_message(self, session_id: str, role: str, content: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "content": content})
        if len(self.sessions[session_id]) > self.max_turns * 2:
            self.sessions[session_id] = self.sessions[session_id][-(self.max_turns * 2):]

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        return self.sessions.get(session_id, [])

    def get_formatted_history(self, session_id: str) -> str:
        history = self.get_history(session_id)
        return "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history])
