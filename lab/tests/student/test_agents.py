from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        load_config(tmp_path),
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(make_config(tmp_path).state_dir / "profiles")

    # User chưa có file: đọc trả chuỗi rỗng, size 0, chưa tạo file.
    assert store.read_text("khanh") == ""
    assert store.file_size("khanh") == 0
    assert not store.path_for("khanh").exists()

    # Create + read lại bằng instance mới (dữ liệu nằm trên đĩa, không phải RAM).
    path = store.write_text("khanh", "# Hồ sơ\n- location: Cần Thơ\n")
    assert path.name == "User.md" and path.exists()
    assert UserProfileStore(store.root_dir).read_text("khanh") == "# Hồ sơ\n- location: Cần Thơ\n"

    # Edit đúng một lần; chuỗi không tồn tại thì trả False và không đổi file.
    assert store.edit_text("khanh", "Cần Thơ", "Vũng Tàu") is True
    assert "Vũng Tàu" in store.read_text("khanh") and "Cần Thơ" not in store.read_text("khanh")
    assert store.edit_text("khanh", "Không có", "x") is False
    assert store.file_size("khanh") == len(store.read_text("khanh").encode("utf-8"))

    # upsert: correction thay dòng cũ thay vì thêm dòng mâu thuẫn.
    store.write_text("tuan", "")
    assert store.upsert_facts("tuan", {"location": "Hải Phòng"}) == ["location"]
    assert store.upsert_facts("tuan", {"location": "Đà Lạt"}) == ["location"]
    text = store.read_text("tuan")
    assert "Đà Lạt" in text and "Hải Phòng" not in text
    assert store.facts("tuan")["location"] == "Đà Lạt"

    # Hai user không lẫn file; id nguy hiểm bị chặn.
    assert "Vũng Tàu" not in text
    with pytest.raises(ValueError):
        store.path_for("../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)

    manager.append("t1", "user", "Mình tên là Hoài Thương.")
    assert manager.compaction_count("t1") == 0  # ngắn: chưa compact

    long_texts = [f"Đoạn log vận hành số {i}. " + "pipeline chạy lại nhiều lần " * 15 for i in range(6)]
    for text in long_texts:
        manager.append("t1", "user", text)
        manager.append("t1", "assistant", "Đã ghi nhận.")

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    # Recent giữ nguyên nội dung và thứ tự.
    assert ctx["messages"] == [
        {"role": "user", "content": long_texts[-1]},
        {"role": "assistant", "content": "Đã ghi nhận."},
    ]
    # Summary kế thừa fact cũ qua nhiều lần nén và ngắn hơn phần lịch sử bị thay thế.
    assert "hoài thương" in norm(ctx["summary"])
    replaced = estimate_tokens("Mình tên là Hoài Thương.") + sum(estimate_tokens(t) for t in long_texts[:-1])
    assert 0 < estimate_tokens(ctx["summary"]) < replaced
    # Thread khác độc lập.
    assert manager.compaction_count("t2") == 0 and manager.context("t2")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    teach = "Mình tên là Quốc Bảo. Mình đang sống ở Cần Thơ và làm data engineer."
    baseline.reply("bao", "day1", teach)
    advanced.reply("bao", "day1", teach)

    # Correction ngoài dataset + nhiễu.
    advanced.reply("bao", "day2", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Vũng Tàu.")
    advanced.reply("bao", "day2", "Singapore chỉ là nơi đi họp tuần trước thôi.")
    advanced.reply("bao", "day2", "Mình có sống ở Cần Thơ không?")

    # Instance mới, thread mới: Advanced đọc lại từ đĩa.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("bao", "day3", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "quốc bảo" in answer and "vũng tàu" in answer and "data engineer" in answer
    assert "cần thơ" not in answer and "singapore" not in answer

    # Baseline: nhớ cùng thread, quên ở thread mới, không tạo User.md.
    same = norm(baseline.reply("bao", "day1", "Mình tên gì?")["response"])
    fresh = norm(baseline.reply("bao", "day3", "Mình tên gì?")["response"])
    assert "quốc bảo" in same and "quốc bảo" not in fresh
    assert baseline.memory_file_size("bao") == 0

    # User khác không thấy hồ sơ của "bao".
    other = norm(restarted.reply("mai", "day3", "Mình tên gì?")["response"])
    assert "quốc bảo" not in other

    # Câu hỏi không bị lưu thành fact.
    assert extract_profile_updates("Mình đang ở Đà Lạt à?") == {}


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Cứ gọi mình là Bảo Ngọc nhé.", {"name": "Bảo Ngọc"}),
        ("Mình đã dọn khỏi Huế, giờ mình sống tại Quảng Ngãi.", {"location": "Quảng Ngãi"}),
        ("Mình hết ở Hà Nội rồi, giờ chuyển đến Đà Lạt.", {"location": "Đà Lạt"}),
        ("Quê mình ở Nghệ An nhưng mình sống ở Hải Phòng.", {"location": "Hải Phòng"}),
        ("Mình đi công tác ở Singapore vài ngày.", {}),
        ("Mình thôi làm kế toán, giờ mình là giáo viên.", {"profession": "giáo viên"}),
        ("Hồi trước mình làm bác sĩ, giờ chuyển sang làm data scientist.", {"profession": "data scientist"}),
        ("Mình nghĩ đây là phần sinh viên học được nhiều nhất.", {}),
        ("Mình thích chạy bộ và nghe nhạc.", {}),
        ("Mình thích Python, AI ứng dụng và cà phê sữa đá.", {"interests": "Python, AI ứng dụng"}),
    ],
)
def test_extraction_other_phrasings(message: str, expected: dict[str, str]) -> None:
    """Cách nói ngoài dataset: correction, nhiễu, nghề tiếng Việt, địa danh ngoài danh sách."""

    assert extract_profile_updates(message) == expected


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("long", "warm", "Mình tên là Thu Hà.")

    for idx in range(30):
        text = f"Báo cáo sự cố số {idx}: " + "hàng đợi bị nghẽn, cần xem lại autoscaling và log. " * 8
        baseline.reply("long", "thread", text)
        advanced.reply("long", "thread", text)

    assert advanced.compaction_count("thread") > 0
    assert baseline.compaction_count("thread") == 0
    base_prompt = baseline.prompt_token_usage("thread")
    adv_prompt = advanced.prompt_token_usage("thread")
    assert 0 < adv_prompt < base_prompt / 2
    # Token hội thoại (user + assistant) không bị compact làm thay đổi: chỉ prompt load giảm.
    assert advanced.token_usage("thread") > 0 and baseline.token_usage("thread") > 0
    # Sau thread dài vẫn nhớ fact từ thread khác.
    assert "thu hà" in norm(advanced.reply("long", "after", "Mình tên gì?")["response"])
