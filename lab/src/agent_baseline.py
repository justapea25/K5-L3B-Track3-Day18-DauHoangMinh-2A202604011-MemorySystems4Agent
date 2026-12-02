from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    SYSTEM_PROMPT,
    estimate_tokens,
    extract_profile_updates,
    format_fact_answer,
    is_query,
    merge_facts,
    requested_fields,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Mỗi (user, thread) có một `SessionState` riêng trên RAM, mang toàn bộ lịch sử vào prompt.
    - Không ghi `User.md`, không compact; thread mới bắt đầu trắng.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # thread_id -> các session key (user, thread) để counter theo thread_id gộp đúng.
        self._thread_keys: dict[str, list[str]] = {}

        # Live mode là bonus, không triển khai trong bài này: luôn chạy offline.
        self.langchain_agent = None

    @staticmethod
    def _session_key(user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}|{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._session_key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return self._reply_offline(key, message)

    def _sessions_for(self, thread_id: str) -> list[SessionState]:
        return [self.sessions[k] for k in self._thread_keys.get(thread_id, []) if k in self.sessions]

    def token_usage(self, thread_id: str) -> int:
        return sum(s.token_usage for s in self._sessions_for(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(s.prompt_tokens_processed for s in self._sessions_for(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """`thread_id` ở đây là session key nội bộ (user + thread)."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt = system + toàn bộ lịch sử thread (đã gồm user hiện tại đúng một lần).
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)

        if is_query(message):
            # Chỉ dùng lịch sử của chính thread này: thread mới không có fact nào.
            facts: dict[str, str] = {}
            for past in session.messages[:-1]:
                if past["role"] == "user":
                    facts = merge_facts(
                        facts, extract_profile_updates(past["content"], self.config.confidence_threshold)
                    )
            response = format_fact_answer(facts, requested_fields(message), "trong cuộc trò chuyện này")
        else:
            response = "Đã ghi nhận."

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp này."""

        raise NotImplementedError("Live mode (bonus B3) chưa được triển khai.")
