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


def main() -> None:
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
