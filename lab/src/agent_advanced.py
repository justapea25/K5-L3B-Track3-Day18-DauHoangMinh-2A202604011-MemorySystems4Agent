from __future__ import annotations

import os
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
from agent_baseline import _record_usage, build_live_model
from model_provider import message_text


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
        # Bonus B2: decay bật khi đặt MEMORY_DECAY_HALF_LIFE_DAYS (mặc định tắt).
        half_life = os.getenv("MEMORY_DECAY_HALF_LIFE_DAYS")
        self.profile_store = UserProfileStore(
            self.config.state_dir / "profiles",
            decay_half_life_days=float(half_life) if half_life else None,
            decay_min_score=float(os.getenv("MEMORY_DECAY_MIN_SCORE", "0.25")),
        )
        # Bonus B1: chỉ ghi fact có confidence ≥ config.confidence_threshold (mặc định 0.7).
        self.confidence_threshold = float(self.config.confidence_threshold)
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
            min_confidence=self.confidence_threshold,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id -> các key nội bộ (user, thread); hai user không dùng chung thread state.
        self._thread_keys: dict[str, list[str]] = {}

        # Bonus B3: live mode chỉ bật khi không force_offline và config có provider + credentials.
        self.api_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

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
        # = file_size(User.md) khi decay tắt; cộng metadata decay khi bật.
        return self.profile_store.total_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._memory_key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)

        # 0. Bonus B2: quên fact đã nguội (no-op khi decay tắt).
        forgotten = self.profile_store.apply_decay(user_id)
        # 1-2. Trích fact ổn định (đủ confidence) và ghi vào User.md (correction thay dòng cũ).
        updates = extract_profile_updates(message, self.confidence_threshold)
        changed = self.profile_store.upsert_facts(user_id, updates)
        # 3. Append user message vào compact memory.
        self.compact_memory.append(key, "user", message)
        # 4-5. Đo prompt (system + User.md + summary + recent, gồm user hiện tại) và sinh response.
        if self.langchain_agent is not None:
            prompt_tokens, response = self._live_response(user_id, key)
        else:
            prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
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
            "forgotten": forgotten,
            "mode": "live" if self.langchain_agent is not None else "offline",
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

    def _live_system_prompt(self, user_id: str, summary: str) -> str:
        profile = self.profile_store.read_text(user_id).strip()
        parts = [SYSTEM_PROMPT, LIVE_MEMORY_RULES]
        parts.append("Hồ sơ bền vững của người dùng (User.md):\n" + (profile or "(chưa có)"))
        if summary:
            parts.append("Tóm tắt phần hội thoại cũ của thread này:\n" + summary)
        return "\n\n".join(parts)

    def _live_response(self, user_id: str, key: str) -> tuple[int, str]:
        """Bonus B3: cùng ba lớp memory, chỉ thay phần sinh câu trả lời bằng model thật."""

        ctx = self.compact_memory.context(key)
        system = self._live_system_prompt(user_id, ctx["summary"])
        prompt_tokens = estimate_tokens(system) + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        chat = [("system", system)] + [
            ("human" if m["role"] == "user" else "ai", m["content"]) for m in ctx["messages"]
        ]
        ai_message = self.langchain_agent.invoke(chat)
        _record_usage(self.api_usage, ai_message)
        return prompt_tokens, message_text(ai_message).strip()

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model theo provider trong config.

        Memory không giao cho LLM tự quản lý (tool đọc/ghi User.md) mà giữ pipeline
        xác định: trích fact → User.md → compact; LLM chỉ đọc hồ sơ + summary + recent
        trong system prompt. Nhờ vậy offline/live so sánh được trên cùng memory.
        """

        return build_live_model(self.config)


LIVE_MEMORY_RULES = (
    "Quy tắc memory: chỉ dùng hồ sơ và tóm tắt dưới đây cho thông tin về người dùng; "
    "hồ sơ luôn là giá trị hiện tại (đã cập nhật correction), không nhắc lại giá trị cũ; "
    "nếu hồ sơ không có thông tin thì nói chưa biết, không bịa."
)
