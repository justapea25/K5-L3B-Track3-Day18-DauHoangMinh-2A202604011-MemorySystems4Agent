"""Test cá nhân cho bonus B1 (confidence threshold) và B2 (memory decay)."""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import UserProfileStore, extract_profile_candidates, extract_profile_updates

DAY = 86400.0


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(load_config(tmp_path), state_dir=state_dir, **overrides)


# --- B1 ---------------------------------------------------------------------


def test_b1_hedged_fact_has_low_confidence_but_clause_level() -> None:
    rows = extract_profile_candidates("Mình ở Hà Nội, có lẽ năm sau sẽ chuyển sang sống ở Singapore.")
    by_value = {row["value"]: row["confidence"] for row in rows if row["field"] == "location"}
    assert by_value["Hà Nội"] >= 0.7 > by_value["Singapore"]
    # Không ngưỡng: giá trị sau cùng (rào đón) thắng; có ngưỡng: giữ fact chắc chắn.
    assert extract_profile_updates("Mình ở Hà Nội, có lẽ năm sau sẽ chuyển sang sống ở Singapore.")["location"] == "Singapore"
    assert extract_profile_updates(
        "Mình ở Hà Nội, có lẽ năm sau sẽ chuyển sang sống ở Singapore.", min_confidence=0.7
    )["location"] == "Hà Nội"


def test_b1_threshold_before_after_on_agent(tmp_path: Path) -> None:
    turns = [
        "Mình đang sống ở Cần Thơ và làm data engineer.",
        "Hình như mình sẽ chuyển sang làm product manager.",
    ]
    answers = {}
    for threshold in (0.0, 0.7):
        agent = AdvancedAgent(make_config(tmp_path / str(threshold), confidence_threshold=threshold), force_offline=True)
        for turn in turns:
            agent.reply("u", "teach", turn)
        answers[threshold] = norm(agent.reply("u", "ask", "Mình làm nghề gì?")["response"])
    assert "product manager" in answers[0.0]  # không ngưỡng: ghi đè fact sai
    assert "data engineer" in answers[0.7] and "product manager" not in answers[0.7]

    # Correction chắc chắn vẫn được ghi khi bật ngưỡng.
    agent = AdvancedAgent(make_config(tmp_path / "corr", confidence_threshold=0.7), force_offline=True)
    agent.reply("u", "teach", turns[0])
    agent.reply("u", "teach", "Mình không còn làm data engineer nữa, giờ chuyển sang làm MLOps engineer.")
    answer = norm(agent.reply("u", "ask", "Mình làm nghề gì?")["response"])
    assert "mlops engineer" in answer and "data engineer" not in answer


# --- B3 (không cần API key: model giả thay cho provider thật) ----------------


class FakeChatModel:
    """Giả lập chat model LangChain: ghi lại prompt và trả usage_metadata."""

    def __init__(self):
        self.prompts = []

    def invoke(self, chat):
        self.prompts.append(chat)

        class Reply:
            content = "Bạn tên là Lan Anh."
            usage_metadata = {"input_tokens": 50, "output_tokens": 6}

        return Reply()


def test_b3_live_path_injects_memory_and_counts_usage(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    assert config.live_mode is False  # core/test luôn offline
    teacher = AdvancedAgent(config, force_offline=True)
    teacher.reply("u", "old", "Mình tên là Lan Anh. Mình đang sống ở Huế.")

    agent = AdvancedAgent(config, force_offline=True)
    fake = FakeChatModel()
    agent.langchain_agent = fake  # thay provider thật
    result = agent.reply("u", "new", "Mình tên gì?")

    assert result["mode"] == "live" and result["response"] == "Bạn tên là Lan Anh."
    system_role, system_text = fake.prompts[0][0]
    assert system_role == "system" and "Lan Anh" in system_text and "Huế" in system_text
    assert fake.prompts[0][-1] == ("human", "Mình tên gì?")  # user hiện tại đúng một lần
    assert agent.api_usage == {"calls": 1, "input_tokens": 50, "output_tokens": 6}
    assert agent.prompt_token_usage("new") >= 1 and agent.token_usage("new") > 0


# --- B2 ---------------------------------------------------------------------


def _store(tmp_path: Path, now: list[float], half_life: float | None = 30.0) -> UserProfileStore:
    return UserProfileStore(tmp_path / "profiles", decay_half_life_days=half_life, clock=lambda: now[0])


def test_b2_decay_forgets_rarely_mentioned_fact_by_time_and_frequency(tmp_path: Path) -> None:
    now = [0.0]
    store = _store(tmp_path, now)
    store.upsert_facts("u", {"name": "Gia Huy", "pet": "mèo", "location": "Nha Trang"})
    for day in (20, 40, 60):  # location được nhắc lại thường xuyên
        now[0] = day * DAY
        store.upsert_facts("u", {"location": "Nha Trang"})

    now[0] = 45 * DAY  # pet: 1 × 0.5^(45/30) ≈ 0.35 ≥ 0.25 → còn nhớ
    assert store.apply_decay("u") == []
    now[0] = 90 * DAY  # pet: 0.125 < 0.25 → quên; location: 4 × 0.5 = 2 → giữ
    assert store.apply_decay("u") == ["pet"]
    facts = store.facts("u")
    assert "pet" not in facts and facts["location"] == "Nha Trang"
    assert facts["name"] == "Gia Huy"  # field được bảo vệ không bao giờ bị quên

    now[0] = 10_000 * DAY
    store.apply_decay("u")
    assert store.facts("u")["name"] == "Gia Huy"


def test_b2_decay_disabled_by_default_and_agent_recall_impact(tmp_path: Path) -> None:
    now = [0.0]
    off = _store(tmp_path / "off", now, half_life=None)
    off.upsert_facts("u", {"pet": "mèo"})
    now[0] = 1000 * DAY
    assert off.apply_decay("u") == [] and off.facts("u")["pet"] == "mèo"
    assert not off.meta_path("u").exists()

    agent = AdvancedAgent(make_config(tmp_path / "agent"), force_offline=True)
    now[0] = 0.0
    agent.profile_store.clock = lambda: now[0]
    agent.profile_store.decay_half_life_days = 30.0
    agent.reply("u", "d0", "Mình nuôi một con mèo tên Mướp.")
    now[0] = 90 * DAY
    result = agent.reply("u", "d90", "Mình nuôi con gì?")
    assert result["forgotten"] == ["pet"]
    assert "mèo" not in norm(result["response"])  # rủi ro: quên cả fact vẫn còn đúng
