from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

UNCERTAIN_MARKERS = ("chưa có thông tin", "không biết", "không nhớ")
CONCISE_TOKEN_LIMIT = 120


def load_conversations(path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} phải chứa một list conversation")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hit_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có hoặc expected rỗng."""

    ratio = _hit_ratio(answer, expected)
    if ratio == 1:
        return 1.0
    return 0.5 if ratio > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (không phải đánh giá ngữ nghĩa):

    quality = 3 × tỉ lệ chuỗi kỳ vọng xuất hiện
            + 1 nếu câu trả lời không rỗng và ≤ 120 token ước lượng (đúng style ngắn gọn)
            + 1 nếu câu trả lời không rỗng và không chứa cụm né tránh ("chưa có thông tin", ...)
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * _hit_ratio(answer, expected)
    if estimate_tokens(answer) <= CONCISE_TOKEN_LIMIT:
        score += 1
    if not any(marker in _norm(answer) for marker in UNCERTAIN_MARKERS):
        score += 1
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên các conversation theo giao thức trong docs/contracts.md.

    - Mỗi conversation nạp vào training thread riêng, rồi hỏi recall ngay sau đó,
      mỗi câu recall một thread mới chưa có message.
    - Token/prompt/compaction cộng trên mọi thread (training + recall).
    - Memory growth = tổng kích thước profile của các user sau trừ trước.
    - Chỉ hàm chấm đọc `expected_contains`; agent chỉ nhận câu hỏi.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{index}")
        train_thread = f"{index:03d}-{conv_id}-train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{index:03d}-{conv_id}-recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.3f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], config) -> str:
    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm mới cho từng agent của từng suite; tự dọn khi xong.
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    header = f"## {title}\n\n{len(conversations)} conversation · {turns} lượt · {recalls} câu recall\n"
    return header + "\n" + format_rows(rows) + "\n"


# ---------------------------------------------------------------------------
# Bonus: đối chứng B1 (confidence threshold) và B2 (memory decay)
# Kịch bản tự viết, ngoài dataset; chạy bằng `python lab/src/benchmark.py --bonus`.
# ---------------------------------------------------------------------------

B1_TEACH = [
    "Mình tên là Phương Linh. Mình đang sống ở Hà Nội và làm data engineer.",
    "Có lẽ năm sau mình sẽ chuyển sang sống ở Singapore.",
    "Hình như mình sẽ chuyển sang làm product manager, nhưng chưa chắc.",
    "Mình ở Hà Nội, đang tính chuyển vào Đà Lạt nghỉ dưỡng một thời gian.",
]
B1_CORRECTION = "Mình đính chính: giờ mình đã chuyển sang sống ở Huế rồi."
B1_QUESTION = "Hiện tại mình đang ở đâu và làm nghề gì?"
B1_PHASES = (
    ("sau 4 câu rào đón", ["Hà Nội", "data engineer"], ["Singapore", "product manager", "Đà Lạt"]),
    ("sau correction chắc chắn", ["Huế", "data engineer"], ["Hà Nội", "Singapore", "product manager"]),
)

DAY = 86400.0
B2_SCHEDULE = [
    (0, "Mình tên là Gia Huy. Mình đang sống ở Nha Trang."),
    (0, "Mình nuôi một con mèo tên Mướp."),
    (0, "Đồ uống yêu thích là trà đào."),
    (20, "Mình vẫn sống ở Nha Trang."),
    (40, "Mình vẫn sống ở Nha Trang."),
    (60, "Mình vẫn sống ở Nha Trang."),
]
B2_QUESTION = "Mình tên gì, đang ở đâu, nuôi con gì và đồ uống yêu thích là gì?"
B2_EXPECTED = ["Gia Huy", "Nha Trang", "mèo", "trà đào"]


def _count_forbidden(answer: str, forbidden: list[str]) -> int:
    return sum(1 for item in forbidden if _norm(item) in _norm(answer))


def run_bonus_confidence(config) -> str:
    lines = [
        "## B1 — Confidence threshold (kịch bản ngoài dataset)",
        "",
        "| Threshold | Pha | Recall | Fact sai trong câu trả lời | Câu trả lời |",
        "|---:|---|---:|---:|---|",
    ]
    for threshold in (0.0, config.confidence_threshold):
        with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
            cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
            agent = AdvancedAgent(cfg, force_offline=True)
            for turn in B1_TEACH:
                agent.reply("linh", "teach", turn)
            for phase_idx, (label, expected, forbidden) in enumerate(B1_PHASES):
                if phase_idx == 1:
                    agent.reply("linh", "teach", B1_CORRECTION)
                answer = agent.reply("linh", f"ask-{phase_idx}", B1_QUESTION)["response"]
                lines.append(
                    f"| {threshold:.2f} | {label} | {recall_points(answer, expected):.1f} | "
                    f"{_count_forbidden(answer, forbidden)}/{len(forbidden)} | {answer} |"
                )
    lines += ["", "Ứng viên fact và confidence (ngưỡng mặc định = %.2f):" % config.confidence_threshold, ""]
    from memory_store import extract_profile_candidates

    for turn in B1_TEACH + [B1_CORRECTION]:
        for row in extract_profile_candidates(turn):
            verdict = "ghi" if row["confidence"] >= config.confidence_threshold else "bỏ"
            lines.append(f"- [{verdict}] {row['field']}={row['value']} (conf {row['confidence']:.2f})")

    lines += ["", "Ảnh hưởng lên dataset chuẩn (threshold 0.00 so với mặc định):", ""]
    root = config.base_dir / "lab/raw-data"
    for title, path in (("Standard", root / "conversations.json"), ("Stress", root / "advanced_long_context.json")):
        conversations = load_conversations(path)
        for threshold in (0.0, config.confidence_threshold):
            with tempfile.TemporaryDirectory(prefix="day18-b1d-") as tmp:
                cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
                row = run_agent_benchmark("Advanced", AdvancedAgent(cfg, force_offline=True), conversations, cfg)
            lines.append(
                f"- {title}, threshold {threshold:.2f}: recall {row.recall_score:.3f}, "
                f"memory growth {row.memory_growth_bytes} bytes"
            )
    return "\n".join(lines) + "\n"


def run_bonus_decay(config, half_life_days: float = 30.0, min_score: float = 0.25) -> str:
    lines = [
        "## B2 — Memory decay (đồng hồ giả lập, half-life %.0f ngày, ngưỡng score %.2f)" % (half_life_days, min_score),
        "",
        "score = hits × 0.5^(tuổi_ngày / half_life); field `name` được bảo vệ.",
        "",
        "| Decay | Ngày hỏi | Recall | Fact còn nhớ | Fact bị quên | Profile + meta (bytes) | Câu trả lời |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for enabled in (False, True):
        for ask_day in (45, 90):
            with tempfile.TemporaryDirectory(prefix="day18-b2-") as tmp:
                agent = AdvancedAgent(replace(config, state_dir=Path(tmp)), force_offline=True)
                now = [0.0]
                agent.profile_store.clock = lambda: now[0]
                agent.profile_store.decay_half_life_days = half_life_days if enabled else None
                agent.profile_store.decay_min_score = min_score
                for day, turn in B2_SCHEDULE:
                    now[0] = day * DAY
                    agent.reply("huy", f"day-{day}", turn)
                now[0] = ask_day * DAY
                result = agent.reply("huy", "ask", B2_QUESTION)
                answer = result["response"]
                hits = sum(1 for item in B2_EXPECTED if _norm(item) in _norm(answer))
                lines.append(
                    f"| {'bật' if enabled else 'tắt'} | {ask_day} | {recall_points(answer, B2_EXPECTED):.1f} | "
                    f"{hits}/{len(B2_EXPECTED)} | {', '.join(result.get('forgotten', [])) or '—'} | "
                    f"{agent.memory_file_size('huy')} | {answer} |"
                )
    return "\n".join(lines) + "\n"


def main_bonus() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    print("# Day18 Track3 — Bonus B1/B2 (offline, deterministic)\n")
    print(run_bonus_confidence(config))
    print(run_bonus_decay(config))


# ---------------------------------------------------------------------------
# Bonus B3: live mode — cùng giao thức, so offline với model thật.
# Chạy: LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini python lab/src/benchmark.py --live
# (API key đọc từ `.env`/biến môi trường; log không bao giờ in key.)
# ---------------------------------------------------------------------------

# Giá tham khảo USD / 1M token (bảng giá công khai gpt-4o-mini); chỉ để ước tính bậc độ lớn.
LIVE_PRICE_PER_MTOK = {"gpt-4o-mini": (0.15, 0.60)}


class _RecordingAgent:
    """Bọc agent để ghi lại câu trả lời recall (không đổi hành vi)."""

    def __init__(self, agent):
        self.agent = agent
        self.answers: list[tuple[str, str]] = []

    def reply(self, user_id, thread_id, message):
        result = self.agent.reply(user_id, thread_id, message)
        if "-recall-" in thread_id:
            self.answers.append((message, result["response"]))
        return result

    def __getattr__(self, name):
        return getattr(self.agent, name)


def main_live() -> None:
    import time

    config = load_config(Path(__file__).resolve().parents[2])
    if not config.live_mode:
        print(
            "Live mode chưa bật: cần LLM_PROVIDER (vd. openai), API key tương ứng và không đặt LAB_FORCE_OFFLINE=1.\n"
            "Ví dụ: LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini python lab/src/benchmark.py --live"
        )
        raise SystemExit(1)

    model_name = config.model.model_name
    price = LIVE_PRICE_PER_MTOK.get(model_name)
    data_dir = config.base_dir / "lab/raw-data"
    print("# Day18 Track3 — Bonus B3: offline so với live")
    print(f"\nProvider: {config.model.provider} · model: {model_name} · temperature: {config.model.temperature}")
    print("API key: đọc từ môi trường, không ghi vào log.\n")

    for title, path in (("Standard", data_dir / "conversations.json"), ("Long-Context Stress", data_dir / "advanced_long_context.json")):
        conversations = load_conversations(path)
        rows, usage_lines, samples = [], [], []
        for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            for mode in ("offline", "live"):
                with tempfile.TemporaryDirectory(prefix="day18-live-") as tmp:
                    cfg = replace(config, state_dir=Path(tmp))
                    agent = _RecordingAgent(agent_cls(cfg, force_offline=(mode == "offline")))
                    start = time.perf_counter()
                    row = run_agent_benchmark(f"{name} ({mode})", agent, conversations, cfg)
                    elapsed = time.perf_counter() - start
                rows.append(row)
                if mode == "live":
                    usage = agent.api_usage
                    cost = (
                        f"≈ ${(usage['input_tokens'] * price[0] + usage['output_tokens'] * price[1]) / 1e6:.4f}"
                        if price
                        else "không có bảng giá"
                    )
                    usage_lines.append(
                        f"| {name} | {usage['calls']} | {usage['input_tokens']} | {usage['output_tokens']} | "
                        f"{cost} | {elapsed:.1f}s |"
                    )
                    for question, answer in agent.answers:
                        samples.append(f"- **{name}** — {question}\n  → {' '.join(answer.split())[:300]}")
        print(f"## {title}\n")
        print(format_rows(rows))
        print("\nToken provider báo về (chỉ lượt live):\n")
        print("| Agent | Lời gọi API | Input tokens (API) | Output tokens (API) | Chi phí ước tính | Thời gian |")
        print("|---|---:|---:|---:|---:|---:|")
        print("\n".join(usage_lines))
        print("\nCâu trả lời recall ở chế độ live:\n")
        print("\n".join(samples) + "\n")


def main() -> None:
    import sys

    if "--bonus" in sys.argv[1:]:
        main_bonus()
        return
    if "--live" in sys.argv[1:]:
        main_live()
        return
    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"
    standard = load_conversations(data_dir / "conversations.json")
    stress = load_conversations(data_dir / "advanced_long_context.json")

    print("# Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(
        f"\nEstimator: ceil(len(NFC text)/4) · compact threshold={config.compact_threshold_tokens} tokens"
        f" · keep={config.compact_keep_messages} messages\n"
    )
    print(_run_suite("Standard benchmark", standard, config))
    print(_run_suite("Long-Context Stress benchmark", stress, config))
    print(
        "Quality (0–5) = 3 × tỉ lệ chuỗi kỳ vọng có trong câu trả lời + 1 (≤ 120 token) + 1 (không né tránh).\n"
        "Token là ước lượng offline, không phải hoá đơn API."
    )


if __name__ == "__main__":
    main()
