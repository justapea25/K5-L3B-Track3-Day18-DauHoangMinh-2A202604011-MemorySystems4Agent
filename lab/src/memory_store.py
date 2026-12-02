from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field có thể tích luỹ nhiều giá trị (preference bổ sung cho nhau, không phải correction).
MULTI_VALUE_FIELDS = {"response_style", "interests"}
MULTI_VALUE_LIMIT = 3
MULTI_VALUE_SEPARATOR = " | "

# System prompt ngắn dùng chung cho cả hai agent để phép đo prompt công bằng.
SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, dựa trên ngữ cảnh và hồ sơ người dùng nếu có."

PROFILE_HEADER = "# User.md — hồ sơ bền vững"


def estimate_tokens(text: str) -> int:
    """Ước lượng token dùng chung cho mọi phép đo: ceil(số ký tự NFC sau strip / 4).

    - Chuỗi rỗng hoặc chỉ có khoảng trắng → 0.
    - Chuỗi có nội dung → số nguyên dương, xác định (cùng input cùng kết quả).
    """

    stripped = unicodedata.normalize("NFC", text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[\w][\w.@-]*$")
_FACT_LINE = re.compile(r"^- ([a-z_]+) \([^)]*\): (.*)$", re.MULTILINE)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<user_id>/User.md`.

    Hồ sơ là markdown, mỗi fact một dòng `- <field> (<nhãn>): <giá trị>` để người đọc mở
    được và code parse lại được. Correction dùng `edit_text` thay đúng dòng cũ.

    Bonus B2 — memory decay (tắt mặc định, `decay_half_life_days=None`):
    mỗi fact có metadata `last_seen` + `hits` trong `User.meta.json`;
    score = hits × 0.5^(tuổi / half_life). Fact có score < `decay_min_score` bị xoá khỏi
    User.md, trừ các field trong `protected_fields`. `clock` có thể thay để test xác định.
    """

    root_dir: Path
    decay_half_life_days: float | None = None
    decay_min_score: float = 0.25
    protected_fields: frozenset[str] = frozenset({"name"})
    clock: Callable[[], float] = time.time

    def path_for(self, user_id: str) -> Path:
        user_id = unicodedata.normalize("NFC", user_id or "")
        if not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"User id không an toàn: {user_id!r}")
        root = Path(self.root_dir).resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"User id thoát khỏi thư mục profile: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helpers có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return {key: value for key, value in _FACT_LINE.findall(self.read_text(user_id))}

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> list[str]:
        """Ghi fact mới / thay fact cũ. Trả về danh sách field thực sự thay đổi."""

        if not updates:
            return []
        current = self.facts(user_id)
        merged = merge_facts(current, updates)
        changed: list[str] = []
        for key, value in merged.items():
            if current.get(key) == value:
                continue
            new_line = _fact_line(key, value)
            if key in current:
                # Correction: thay đúng dòng cũ, không để giá trị hết hiệu lực nằm lại.
                self.edit_text(user_id, _fact_line(key, current[key]), new_line)
            else:
                text = self.read_text(user_id)
                if not text.strip():
                    text = PROFILE_HEADER + "\n\n"
                elif not text.endswith("\n"):
                    text += "\n"
                self.write_text(user_id, text + new_line + "\n")
            changed.append(key)
        # Nhắc lại fact (kể cả không đổi giá trị) làm mới metadata decay.
        self._touch(user_id, [k for k in updates if merged.get(k)])
        return changed

    # --- bonus B2: memory decay ---------------------------------------------

    @property
    def decay_enabled(self) -> bool:
        return bool(self.decay_half_life_days and self.decay_half_life_days > 0)

    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("User.meta.json")

    def read_meta(self, user_id: str) -> dict[str, dict[str, float]]:
        path = self.meta_path(user_id)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write_meta(self, user_id: str, meta: dict[str, dict[str, float]]) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    def _touch(self, user_id: str, keys: list[str]) -> None:
        if not self.decay_enabled or not keys:
            return
        meta = self.read_meta(user_id)
        now = float(self.clock())
        for key in keys:
            entry = meta.get(key, {})
            meta[key] = {"last_seen": now, "hits": float(entry.get("hits", 0)) + 1}
        self._write_meta(user_id, meta)

    def decay_score(self, entry: dict[str, float], now: float) -> float:
        age_days = max(0.0, now - float(entry.get("last_seen", now))) / 86400
        return float(entry.get("hits", 1)) * 0.5 ** (age_days / float(self.decay_half_life_days))

    def remove_fact(self, user_id: str, key: str) -> bool:
        value = self.facts(user_id).get(key)
        if value is None:
            return False
        return self.edit_text(user_id, _fact_line(key, value) + "\n", "") or self.edit_text(
            user_id, _fact_line(key, value), ""
        )

    def apply_decay(self, user_id: str) -> list[str]:
        """Xoá fact đã 'nguội'. Trả về danh sách field bị quên."""

        if not self.decay_enabled:
            return []
        facts = self.facts(user_id)
        if not facts:
            return []
        meta = self.read_meta(user_id)
        now = float(self.clock())
        forgotten: list[str] = []
        for key in facts:
            if key not in meta:
                # Fact có trước khi bật decay: bắt đầu đếm từ bây giờ, không xoá ngay.
                meta[key] = {"last_seen": now, "hits": 1.0}
                continue
            if key in self.protected_fields:
                continue
            if self.decay_score(meta[key], now) < self.decay_min_score and self.remove_fact(user_id, key):
                meta.pop(key, None)
                forgotten.append(key)
        self._write_meta(user_id, meta)
        return forgotten

    def total_size(self, user_id: str) -> int:
        """User.md + metadata decay (nếu có): chi phí lưu trữ thật của hồ sơ."""

        meta = self.meta_path(user_id)
        return self.file_size(user_id) + (meta.stat().st_size if meta.exists() else 0)


def _fact_line(key: str, value: str) -> str:
    return f"- {key} ({PROFILE_FIELDS.get(key, key)}): {value}"


def merge_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Field đơn trị: giá trị mới thay giá trị cũ (correction).
    Field đa trị: nối thêm, bỏ trùng, giữ `MULTI_VALUE_LIMIT` giá trị gần nhất."""

    merged = dict(current)
    for key, value in updates.items():
        value = value.strip()
        if not value:
            continue
        if key in MULTI_VALUE_FIELDS and merged.get(key):
            items = [x for x in merged[key].split(MULTI_VALUE_SEPARATOR) if x.strip()]
            items = [x for x in items if x.casefold() != value.casefold()] + [value]
            merged[key] = MULTI_VALUE_SEPARATOR.join(items[-MULTI_VALUE_LIMIT:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, deterministic)
# ---------------------------------------------------------------------------

_QUESTION_END = re.compile(r"(\?|\b(là gì|gì|ở đâu|đâu|bao nhiêu|là ai|không|chưa)\s*[.!]*)$", re.IGNORECASE)
_RECALL_IMPERATIVE = re.compile(
    r"(?:^|[,:]\s*)(hãy\s+|bạn\s+)?(có\s+thể\s+|thử\s+)?(nhắc lại|nhớ lại|tóm tắt|cho mình biết|kể lại)",
    re.IGNORECASE,
)
# Trước dấu ":" có các cụm này thì là yêu cầu ("Nhắc lại giúp mình: tên, ..."),
# ngược lại là lời khẳng định ("Nhắc lại lần cuối cho chắc: tên X, ...").
_REQUEST_MARKERS = ("giúp", "về mình", "cho mình", "giùm")

_NAME_PATTERNS = (
    re.compile(r"(?:mình|tôi|em)\s+tên\s+là\s+(.+)", re.IGNORECASE),
    re.compile(r"tên\s+(?:của\s+)?(?:mình|tôi|em)\s+là\s+(.+)", re.IGNORECASE),
    re.compile(r"(?:cứ\s+)?(?:gọi|kêu)\s+(?:mình|tôi|em)\s+là\s+(.+)", re.IGNORECASE),
)
_NAME_STOP = re.compile(r"[,.;:!?]|\s(?:và|hiện|đang|nhưng|còn|nhé|nha|nhá)(?=[\s,.;:!?])", re.IGNORECASE)

_PROFESSION = re.compile(
    r"(?<!\w)([A-Za-z][A-Za-z0-9-]*\s+(?:engineer|manager|developer|scientist|designer|analyst|researcher|architect))\b",
    re.IGNORECASE,
)
# Nghề nói bằng tiếng Việt (danh sách nghề phổ biến, không gắn với dataset).
_PROFESSION_VI = re.compile(
    r"(?<!\w)(kỹ sư(?:\s+(?:phần mềm|dữ liệu|AI|cầu nối|hệ thống|xây dựng|điện))?|lập trình viên|giáo viên|"
    r"giảng viên|bác sĩ|y tá|dược sĩ|kế toán|luật sư|kiến trúc sư|nhà báo|nhà thiết kế|"
    r"nghiên cứu viên|nghiên cứu sinh|sinh viên|chuyên viên phân tích dữ liệu)(?!\w)",
    re.IGNORECASE,
)
# Địa danh ngoài `KNOWN_LOCATIONS`: cụm viết hoa ngay sau giới từ chỉ nơi chốn.
_LOC_FALLBACK = re.compile(r"(?<!\w)(?:ở|tại|đến|tới)\s+((?:[^\W\d_][\w.]*)(?:\s+[^\W\d_][\w.]*){0,3})")

# Chủ đề kỹ thuật để lọc field `interests` (bỏ sở thích đời thường lẫn vào).
_TECH_TERMS = re.compile(
    r"python|java|javascript|typescript|rust|golang|sql|mlops|llm|rag|agent|data|dữ liệu|machine learning|"
    r"deep learning|cloud|devops|backend|frontend|kubernetes|docker|benchmark|memory|evaluation|lập trình|"
    r"thuật toán|markdown|async|pipeline|api|nlp|computer vision|trí tuệ nhân tạo|học máy|bảo mật|security",
    re.IGNORECASE,
)
_TECH_ACRONYMS = re.compile(r"(?<!\w)(AI|ML|Go|C\+\+|C#)(?!\w)")
_INTEREST_ITEM_SPLIT = re.compile(r",\s*|\s+và\s+|\s+hoặc\s+|\s+cùng\s+", re.IGNORECASE)
_DRINK = re.compile(r"đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)", re.IGNORECASE)
_FOOD = re.compile(r"món(?:\s+ăn)?\s+yêu thích(?:\s+của\s+(?:mình|tôi))?\s*(?:là|:)\s*([^,.;!?]+)", re.IGNORECASE)
_PET = re.compile(
    r"(?:mình|tôi)\s+(?:có\s+)?nuôi\s+(?:một\s+|1\s+|hai\s+)?(?:bé\s+|con\s+|chú\s+)?([^,.;!?]+)", re.IGNORECASE
)
_INTEREST = re.compile(
    r"(?:mình|tôi)\s+((?:\w+\s+){0,2}?)(?:thích|quan tâm(?:\s+nhiều)?\s+(?:đến|tới|về))\s+(.+)", re.IGNORECASE
)
_INTEREST_CUT = re.compile(r",?\s*(?:và\s+)?(?:cách|kiểu)\b|\s(?:vì|hơn|để|khi|nhưng)\s|[.;!?]", re.IGNORECASE)

_STYLE_TOPIC = re.compile(r"trả lời|giải thích|style|trình bày", re.IGNORECASE)
_STYLE_KEYWORD = re.compile(r"ngắn|gọn|bullet|ví dụ|cấu trúc|trade-off|lan man|chi tiết|định lượng", re.IGNORECASE)
_STYLE_CUE = re.compile(r"muốn|thích|hãy|ưu tiên|style|giữ", re.IGNORECASE)

_LOC_CUE = re.compile(r"(?<!\w)(ở|sống|sang|chuyển|tại|đến|tới|định cư)(?!\w)", re.IGNORECASE)
_LOC_NEG_BEFORE = (
    "không còn", "chứ không", "không phải", "không sống", "trước đó", "lúc đầu", "từng", "cũ",
    "đi họp", "bay ra", "hết ở", "rời", "khỏi", "trước kia", "hồi trước", "ngày xưa", "công tác",
    "du lịch", "ghé", "thăm", "quê",
)
_LOC_NEG_AFTER = ("chỉ là", "họp", "không phải nơi", "cũ", "công tác", "du lịch", "vài ngày")

# Nghề phải đứng ngay sau "mình/tôi … là|làm", sau "nghề …" hoặc "sang (làm)";
# tránh bắt "đây là phần sinh viên học được".
_PROF_CUE = re.compile(
    r"(?:(?<!\w)(?:mình|tôi|em)(?!\w).*(?<!\w)(?:là|làm)|(?<!\w)nghề(?!\w).*(?<!\w)(?:là|làm)?|(?<!\w)sang(?:\s+làm)?)\s*$",
    re.IGNORECASE,
)
_PROF_NEG_BEFORE = (
    "không còn", "chứ không", "không phải", "đừng", "đùa", "cũ", "trước đây", "từng",
    "thôi làm", "nghỉ làm", "bỏ nghề", "nghỉ việc", "trước kia", "hồi trước", "ngày xưa",
)
_PROF_NEG_AFTER = ("đùa", "nữa", "cũ", "chỉ là")

_INVALID_VALUES = {"", "gì", "ai", "đâu", "nào"}


def is_question(sentence: str) -> bool:
    """Câu hỏi hoặc yêu cầu nhắc lại → không phải fact khẳng định."""

    text = normalize_text(sentence)
    if not text:
        return False
    if _QUESTION_END.search(text):
        return True
    match = _RECALL_IMPERATIVE.search(text)
    if not match:
        return False
    colon = text.find(":", match.start())
    if colon == -1:
        return True
    head = text[match.start() : colon].lower()
    return any(marker in head for marker in _REQUEST_MARKERS)


def _is_conditional(sentence: str) -> bool:
    low = sentence.lower()
    return low.startswith("nếu ") or "đừng lấy" in low


_CLAUSE_BOUNDARY = re.compile(r"[,;:]|(?<!\w)(?:nhưng|giờ|bây giờ|hiện tại)(?!\w)", re.IGNORECASE)


def _clause_before(text: str, pos: int, floor: int) -> str:
    """Mệnh đề ngay trước vị trí `pos`: cắt tại dấu câu hoặc liên từ chuyển ý ("nhưng", "giờ")."""

    start = floor
    for match in _CLAUSE_BOUNDARY.finditer(text, floor, pos):
        start = match.end()
    return text[start:pos].lower()


def _clause_after(text: str, end: int, ceiling: int) -> str:
    stop = ceiling
    for sep in (",", ";", ":"):
        idx = text.find(sep, end, ceiling)
        if idx != -1 and idx < stop:
            stop = idx
    return text[end:stop].lower()


def _pick_candidates(
    text: str, spans: list[tuple[str, int, int]], cue, neg_before, neg_after
) -> list[tuple[str, bool]]:
    """Các thực thể khẳng định trong câu, theo thứ tự xuất hiện: (giá trị, có_rào_đón).

    Bỏ thực thể bị phủ định/nhiễu hoặc không có cue khẳng định. Thực thể đứng sau
    thắng thực thể đứng trước khi chọn (xem `_select`).
    """

    candidates: list[tuple[str, bool]] = []
    for idx, (value, start, end) in enumerate(spans):
        floor = spans[idx - 1][2] if idx else 0
        ceiling = spans[idx + 1][1] if idx + 1 < len(spans) else len(text)
        before = _clause_before(text, start, floor)
        after = _clause_after(text, end, ceiling)
        if any(word in before for word in neg_before) or before.rstrip().endswith(" từ") or before.strip() == "từ":
            continue
        if any(word in after for word in neg_after):
            continue
        if cue.search(before):
            candidates.append((value, bool(_HEDGE.search(before))))
    return candidates


def _pick_current(text: str, spans: list[tuple[str, int, int]], cue, neg_before, neg_after) -> str | None:
    """Chọn thực thể 'hiện tại' cuối cùng trong câu (bỏ qua độ tin cậy)."""

    candidates = _pick_candidates(text, spans, cue, neg_before, neg_after)
    return candidates[-1][0] if candidates else None


# ---------------------------------------------------------------------------
# Bonus B1 — confidence
# ---------------------------------------------------------------------------

# Độ tin cậy gốc theo loại field: mẫu khẳng định rõ ("mình tên là") cao hơn
# mẫu suy từ từ khoá (sở thích, style).
BASE_CONFIDENCE = {
    "name": 0.95,
    "location": 0.9,
    "profession": 0.9,
    "favorite_drink": 0.9,
    "favorite_food": 0.9,
    "pet": 0.9,
    "response_style": 0.8,
    "interests": 0.75,
}
HEDGE_PENALTY = 0.45
# Rào đón / dự định / phỏng đoán: chưa phải fact hiện tại.
_HEDGE = re.compile(
    r"có lẽ|hình như|chắc là|có thể sẽ|dự định|đang cân nhắc|đang tính|biết đâu|không chắc|"
    r"định chuyển|sẽ chuyển|sẽ sang|sắp chuyển|nếu được|mơ ước|ước gì",
    re.IGNORECASE,
)


def _confidence(key: str, hedged: bool) -> float:
    base = BASE_CONFIDENCE.get(key, 0.7)
    return round(max(0.0, base - (HEDGE_PENALTY if hedged else 0.0)), 2)


def _clean_value(value: str, limit: int = 120) -> str | None:
    value = normalize_text(value).strip(" ,.;:!?")
    if value.casefold() in _INVALID_VALUES:
        return None
    return value[:limit]


def _extract_sentence_candidates(sentence: str) -> dict[str, list[tuple[str, float]]]:
    """Mọi ứng viên fact trong một câu kèm confidence, theo thứ tự xuất hiện."""

    found: dict[str, list[tuple[str, float]]] = {}
    low = sentence.lower()
    conditional = _is_conditional(sentence)
    sentence_hedged = bool(_HEDGE.search(sentence))

    def add(key: str, value: str | None, hedged: bool) -> None:
        if value:
            found.setdefault(key, []).append((value, _confidence(key, hedged)))

    for pattern in _NAME_PATTERNS:
        match = pattern.search(sentence)
        if match:
            raw = _NAME_STOP.split(match.group(1) + " ", maxsplit=1)[0]
            name = _clean_value(raw, 60)
            if name and name[0].isupper() and len(name.split()) <= 5:
                add("name", name, sentence_hedged)
                break

    if not conditional:
        # Rào đón xét theo mệnh đề: "Mình ở Huế, có lẽ sẽ chuyển sang Hà Nội" → Huế chắc, Hà Nội không.
        locations = find_known_locations(sentence)
        spans = [(name, pos, pos + len(name)) for name, pos in locations]
        spans = sorted(
            spans
            + [s for s in _fallback_location_spans(sentence) if all(s[2] <= k[1] or s[1] >= k[2] for k in spans)],
            key=lambda span: span[1],
        )
        for value, hedged in _pick_candidates(sentence, spans, _LOC_CUE, _LOC_NEG_BEFORE, _LOC_NEG_AFTER):
            add("location", value, hedged)

        spans = sorted(
            [(m.group(1), m.start(1), m.end(1)) for m in _PROFESSION.finditer(sentence)]
            + [(m.group(1), m.start(1), m.end(1)) for m in _PROFESSION_VI.finditer(sentence)],
            key=lambda span: span[1],
        )
        for value, hedged in _pick_candidates(sentence, spans, _PROF_CUE, _PROF_NEG_BEFORE, _PROF_NEG_AFTER):
            add("profession", normalize_text(value), hedged)

    for key, pattern in (("favorite_drink", _DRINK), ("favorite_food", _FOOD), ("pet", _PET)):
        match = pattern.search(sentence)
        if match:
            add(key, _clean_value(match.group(1), 60), sentence_hedged)

    if (
        "đùa" not in low
        and _STYLE_TOPIC.search(sentence)
        and _STYLE_KEYWORD.search(sentence)
        and _STYLE_CUE.search(sentence)
    ):
        add("response_style", _clean_value(sentence, 200), sentence_hedged)

    match = _INTEREST.search(sentence)
    if match and "không" not in match.group(1).lower():
        raw = _INTEREST_CUT.split(match.group(2), maxsplit=1)[0]
        value = _clean_value(raw, 80)
        if value and "trả lời" not in value.lower():
            add("interests", _technical_items(value), sentence_hedged)
    return found


_NOT_PLACES = {"mình", "tôi", "em", "bạn", "anh", "chị", "nhà", "công", "đây", "đó"}


def _fallback_location_spans(sentence: str) -> list[tuple[str, int, int]]:
    """Cụm viết hoa sau 'ở/tại/đến/tới' khi câu không có địa danh trong danh sách sẵn."""

    spans = []
    for match in _LOC_FALLBACK.finditer(sentence):
        tokens = []
        for token in match.group(1).split():
            token = token.strip(".,;:!?")
            if not token or not token[0].isupper() or token.casefold() in _NOT_PLACES:
                break
            tokens.append(token)
        if not tokens:
            continue
        place = " ".join(tokens)
        if _TECH_TERMS.search(place) or _TECH_ACRONYMS.search(place):
            continue
        start = match.start(1)
        spans.append((place, start, start + len(place)))
    return spans


def _technical_items(value: str) -> str | None:
    """Chỉ giữ mục kỹ thuật: 'Python, AI ứng dụng và cà phê sữa đá' → 'Python, AI ứng dụng'."""

    items = [x.strip(" ,.;") for x in _INTEREST_ITEM_SPLIT.split(value) if x.strip(" ,.;")]
    technical = [x for x in items if _TECH_TERMS.search(x) or _TECH_ACRONYMS.search(x)]
    return ", ".join(technical) if technical else None


def _extract_sentence(sentence: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Với mỗi field, lấy ứng viên đứng sau cùng có confidence ≥ ngưỡng."""

    facts: dict[str, str] = {}
    for key, candidates in _extract_sentence_candidates(sentence).items():
        accepted = [value for value, conf in candidates if conf >= min_confidence]
        if accepted:
            facts[key] = accepted[-1]
    return facts


def extract_profile_candidates(message: str) -> list[dict[str, object]]:
    """Toàn bộ ứng viên fact (kể cả confidence thấp) để quan sát/ghi log — bonus B1."""

    rows: list[dict[str, object]] = []
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        for key, candidates in _extract_sentence_candidates(sentence).items():
            for value, conf in candidates:
                rows.append({"field": key, "value": value, "confidence": conf, "sentence": sentence})
    return rows


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Chuyển tin nhắn thô thành fact ổn định.

    1. Tách câu, bỏ câu hỏi / yêu cầu nhắc lại.
    2. Trích từng field theo mệnh đề: correction ("không còn ở X, giờ ở Y", "từ X sang Y")
       chọn giá trị khẳng định sau cùng; nhiễu ("chỉ là nơi đi họp", "chỉ là câu đùa") bị bỏ.
    3. Bonus B1: mỗi ứng viên có confidence; chỉ giữ ứng viên ≥ `min_confidence`
       (rào đón như "có lẽ sẽ chuyển sang…" bị trừ điểm). Mặc định 0.0 = giữ hết.
    4. Câu sau trong cùng tin nhắn thắng câu trước; field đa trị được gộp bằng `merge_facts`.
    """

    facts: dict[str, str] = {}
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        facts = merge_facts(facts, _extract_sentence(sentence, min_confidence))
    return facts


# ---------------------------------------------------------------------------
# Answering helpers (dùng chung cho Baseline và Advanced)
# ---------------------------------------------------------------------------

_FIELD_TRIGGERS = (
    ("name", ("tên", "là ai")),
    ("location", ("ở đâu", "nơi ở", "sống", "còn ở", "đang ở", "ở huế", "ở đà nẵng")),
    ("profession", ("nghề", "làm gì", "công việc", "là ai")),
    ("response_style", ("style", "kiểu trả lời", "trả lời")),
    ("interests", ("quan tâm", "là ai", "sở thích")),
    ("favorite_drink", ("đồ uống", "uống gì")),
    ("favorite_food", ("món ăn", "ăn gì")),
    ("pet", ("nuôi", "thú cưng")),
)


def is_query(message: str) -> bool:
    return any(is_question(sentence) for sentence in split_sentences(message))


def requested_fields(message: str) -> list[str]:
    low = normalize_text(message).lower()
    fields = [key for key, triggers in _FIELD_TRIGGERS if any(t in low for t in triggers)]
    if not fields and ("tóm tắt" in low or "về mình" in low):
        fields = ["name", "location", "profession", "interests"]
    return fields


def format_fact_answer(facts: dict[str, str], fields: list[str], scope: str) -> str:
    """Trả lời xác định từ dict fact; chỉ nêu giá trị hiện tại, không liệt kê giá trị cũ."""

    if not fields:
        fields = [key for key in PROFILE_FIELDS if key in facts]
    known = [f"{PROFILE_FIELDS[k]}: {facts[k].replace(MULTI_VALUE_SEPARATOR, ' / ')}" for k in fields if facts.get(k)]
    missing = [PROFILE_FIELDS[k].lower() for k in fields if not facts.get(k)]
    if not known:
        return f"Mình chưa có thông tin này {scope}."
    answer = f"Theo những gì mình nhớ {scope}: " + "; ".join(known) + "."
    if missing:
        answer += " Chưa có thông tin về " + ", ".join(missing) + "."
    return answer


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_NOTE_CHARS = 80


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        parts.append(
            "Fact đã biết: "
            + "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v.replace(MULTI_VALUE_SEPARATOR, ' / ')}" for k, v in facts.items())
        )
    if notes:
        parts.append("Ghi chú cũ: " + " / ".join(notes))
    return "\n".join(parts)


def _note(message: dict[str, str]) -> str:
    text = normalize_text(message.get("content", ""))
    if len(text) > _NOTE_CHARS:
        text = text[:_NOTE_CHARS].rstrip() + "…"
    return f"{message.get('role', 'user')}: {text}"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định trích từ message user + vài ghi chú ngắn gần nhất."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
    notes = [_note(m) for m in messages][-max_items:] if max_items > 0 else []
    return _render_summary(facts, notes)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi (summary + messages) vượt `threshold_tokens`, chuyển phần cũ vào summary.
    - Summary kế thừa fact/ghi chú từ summary trước, có kích thước bị chặn.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_notes: int = 6
    min_confidence: float = 0.0

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread_id) > self.threshold_tokens and len(thread["messages"]) > keep:
            self._compact(thread, keep)

    def _compact(self, thread: dict[str, object], keep: int) -> None:
        messages = thread["messages"]
        old = messages[: len(messages) - keep]
        if not old:
            return
        facts = thread["facts"]
        for message in old:
            if message["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(message["content"], self.min_confidence))
        thread["facts"] = facts
        thread["notes"] = (thread["notes"] + [_note(m) for m in old])[-self.max_notes :]
        thread["summary"] = _render_summary(facts, thread["notes"])
        thread["messages"] = messages[len(messages) - keep :]
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
