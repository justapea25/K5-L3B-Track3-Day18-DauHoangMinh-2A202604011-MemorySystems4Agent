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
from model_provider import build_chat_model, message_text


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

        # Bonus B3: live mode chỉ bật khi không force_offline và config có provider + credentials.
        self.api_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    @staticmethod
    def _session_key(user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}|{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._session_key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        if self.langchain_agent is not None:
            return self._reply_live(key, message)
        return self._reply_offline(key, message)

    def _reply_live(self, key: str, message: str) -> dict[str, Any]:
        """Live: gửi system + toàn bộ lịch sử thread tới model thật; đếm token cùng estimator."""

        session = self.sessions.setdefault(key, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)
        chat = [("system", SYSTEM_PROMPT)] + [
            ("human" if m["role"] == "user" else "ai", m["content"]) for m in session.messages
        ]
        ai_message = self.langchain_agent.invoke(chat)
        response = message_text(ai_message).strip()
        _record_usage(self.api_usage, ai_message)

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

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
        """Bonus B3: chat model theo provider trong config (import lazy, offline không cần SDK)."""

        return build_live_model(self.config)


LIVE_MAX_OUTPUT_TOKENS = 300


def build_live_model(config: LabConfig):
    """Model LangChain từ `config.model`; giới hạn độ dài output để kiểm soát chi phí."""

    model = build_chat_model(config.model)
    try:
        return model.bind(max_tokens=LIVE_MAX_OUTPUT_TOKENS)
    except Exception:  # provider không hỗ trợ tham số này
        return model


def _record_usage(usage: dict[str, int], ai_message) -> None:
    usage["calls"] += 1
    meta = getattr(ai_message, "usage_metadata", None) or {}
    usage["input_tokens"] += int(meta.get("input_tokens", 0))
    usage["output_tokens"] += int(meta.get("output_tokens", 0))
