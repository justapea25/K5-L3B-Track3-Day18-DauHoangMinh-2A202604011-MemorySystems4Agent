from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    SYSTEM_PROMPT,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    format_fact_answer,
    is_query,
    requested_fields,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages của (user, thread) trong `CompactMemoryManager`
    2. persistent: `User.md` riêng từng user trong `state_dir/profiles` (đọc lại sau restart)
    3. compact: phần lịch sử cũ được nén thành summary có kích thước bị chặn
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id -> các key nội bộ (user, thread); hai user không dùng chung thread state.
        self._thread_keys: dict[str, list[str]] = {}

        # Live mode là bonus, không triển khai trong bài này: luôn chạy offline.
        self.langchain_agent = None

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}|{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)

        # 1-2. Trích fact ổn định và ghi vào User.md (correction thay dòng cũ).
        updates = extract_profile_updates(message)
        changed = self.profile_store.upsert_facts(user_id, updates)
        # 3. Append user message vào compact memory.
        self.compact_memory.append(key, "user", message)
        # 4. Đo prompt: system + User.md + summary + recent (gồm user hiện tại).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        # 5. Sinh response từ memory đã lưu.
        response = self._offline_response(user_id, thread_id, message, changed)
        # 6. Append assistant và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "profile_updates": updates,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(self._memory_key(user_id, thread_id))
        return (
            estimate_tokens(SYSTEM_PROMPT)
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(ctx["summary"])
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        )

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, changed: list[str] | None = None
    ) -> str:
        if is_query(message):
            facts = self.profile_store.facts(user_id)
            return format_fact_answer(facts, requested_fields(message), "về bạn")
        if changed:
            return "Đã ghi nhớ: " + ", ".join(PROFILE_FIELDS.get(k, k).lower() for k in changed) + "."
        return "Đã ghi nhận."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp này."""

        raise NotImplementedError("Live mode (bonus B3) chưa được triển khai.")
