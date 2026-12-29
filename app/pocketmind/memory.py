"""Long-term memory: facts, lessons, notes, tasks, reminders, feedback, chats.

Everything is plain JSON on the card, so you can read and back it up yourself.
"""
from __future__ import annotations

import copy
import re
import secrets
import threading
import time
from pathlib import Path

from .config import read_json, write_json
from .textutil import clip, question_similarity, search_terms

KINDS = ("facts", "lessons", "notes", "tasks", "reminders", "routines", "feedback")
_CONVERSATION_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Memory:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "memory.json"
        self.chat_dir = self.data_dir / "chats"
        self.chat_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        stored = read_json(self.path, {})
        self.data = {kind: list(stored.get(kind, [])) for kind in KINDS}
        self.next_id = int(stored.get("next_id", 1))

    def _save(self) -> None:
        write_json(self.path, {**self.data, "next_id": self.next_id})

    # ---- records ----------------------------------------------------------
    def add(self, kind: str, **fields) -> dict:
        with self.lock:
            record = {"id": self.next_id, "created": now_text(), **fields}
            self.next_id += 1
            self.data[kind].append(record)
            self._save()
            return dict(record)

    def all(self, kind: str) -> list[dict]:
        with self.lock:
            return copy.deepcopy(self.data[kind])

    def get(self, kind: str, record_id: int) -> dict | None:
        return next((r for r in self.all(kind) if r["id"] == record_id), None)

    def update(self, kind: str, record_id: int, **changes) -> bool:
        with self.lock:
            for record in self.data[kind]:
                if record["id"] == record_id:
                    record.update(changes)
                    self._save()
                    return True
            return False

    def delete(self, kind: str, record_id: int) -> bool:
        with self.lock:
            before = len(self.data[kind])
            self.data[kind] = [r for r in self.data[kind] if r["id"] != record_id]
            if len(self.data[kind]) == before:
                return False
            self._save()
            return True

    # ---- lessons ------------------------------------------------------------
    def add_lesson(self, question: str, answer: str) -> tuple[dict, bool]:
        """Teaching the same question again replaces the old answer."""
        question, answer = question.strip(), answer.strip()
        with self.lock:
            for record in self.data["lessons"]:
                if question_similarity(record["question"], question) >= 0.96:
                    record.update(question=question, answer=answer, trained=False, created=now_text())
                    self._save()
                    return dict(record), True
            return self.add("lessons", question=question, answer=answer, trained=False), False

    def match_lesson(self, query: str) -> tuple[dict | None, float]:
        best, score = None, 0.0
        for record in self.all("lessons"):
            value = question_similarity(query, record["question"])
            if value >= score and value > 0:
                best, score = record, value
        return best, score

    def untrained_count(self) -> int:
        with self.lock:
            return sum(not r.get("trained") for r in self.data["lessons"]) + sum(
                not r.get("trained") and (r.get("rating", 0) > 0 or bool(r.get("better")))
                for r in self.data["feedback"]
            )

    def mark_trained(self, ids: set | None = None) -> None:
        with self.lock:
            for kind in ("lessons", "feedback"):
                for record in self.data[kind]:
                    if ids is None or record["id"] in ids:
                        record["trained"] = True
            self._save()

    # ---- searching ------------------------------------------------------------
    def search(self, kind: str, query: str, field: str = "text", minimum: float = 0.6, limit: int = 5):
        terms = set(search_terms(query))
        if not terms:
            return []
        scored = []
        for record in self.all(kind):
            overlap = len(terms & set(search_terms(record.get(field, "")))) / len(terms)
            if overlap >= minimum:
                scored.append((overlap, record["id"], record))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [record for _, _, record in scored[:limit]]

    # ---- conversations ----------------------------------------------------------
    def _chat_path(self, conversation_id: str) -> Path | None:
        if not _CONVERSATION_ID.match(conversation_id or ""):
            return None
        return self.chat_dir / f"{conversation_id}.json"

    def conversation(self, conversation_id: str) -> dict | None:
        path = self._chat_path(conversation_id)
        if path is None:
            return None
        with self.lock:
            return read_json(path, None)

    def new_conversation(self) -> str:
        return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)

    def create_conversation(self, title: str) -> str:
        """An empty chat with its own name, such as the one for routines."""
        conversation_id = self.new_conversation()
        with self.lock:
            write_json(self._chat_path(conversation_id),
                       {"id": conversation_id, "title": title, "created": now_text(), "messages": []})
        return conversation_id

    def append_message(self, conversation_id: str, role: str, text: str, **meta) -> int:
        path = self._chat_path(conversation_id)
        if path is None:
            raise ValueError("bad conversation id")
        with self.lock:
            chat = read_json(path, None) or {
                "id": conversation_id, "title": clip(text, 48), "created": now_text(), "messages": []
            }
            message_id = len(chat["messages"])
            chat["messages"].append({"id": message_id, "role": role, "text": text, "time": now_text(), **meta})
            chat["updated"] = now_text()
            write_json(path, chat)
            return message_id

    def conversations(self, limit: int = 40) -> list[dict]:
        out = []
        with self.lock:
            for path in sorted(self.chat_dir.glob("*.json"), reverse=True)[:limit]:
                chat = read_json(path, None)
                if chat:
                    out.append({"id": chat["id"], "title": chat.get("title", ""), "created": chat.get("created")})
        return out

    def delete_conversation(self, conversation_id: str) -> bool:
        path = self._chat_path(conversation_id)
        with self.lock:
            if path is None or not path.exists():
                return False
            path.unlink()
            return True

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        path = self._chat_path(conversation_id)
        clean = clip(str(title), 80)
        if path is None or not clean:
            return False
        with self.lock:
            chat = read_json(path, None)
            if chat is None:
                return False
            chat["title"] = clean
            chat["updated"] = now_text()
            write_json(path, chat)
            return True
