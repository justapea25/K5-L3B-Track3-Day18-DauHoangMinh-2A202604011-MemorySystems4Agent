# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đậu Hoàng Minh
- MSSV: 2A202604011
- Link repo: https://github.com/justapea25/K5-L3B-Track3-Day18-DauHoangMinh-2A202604011-MemorySystems4Agent
- Commit code đã chạy: commit chứa báo cáo này và các log trong `lab/results/` (code, log và báo cáo được commit cùng nhau; xem `git log -- lab/results/benchmark.txt`).
- Môi trường: Python 3.12.6, macOS 14.5 (Apple Silicon), chạy hoàn toàn offline.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py                     # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q                      # 66 passed
python lab/src/benchmark.py --bonus > lab/results/bonus.txt   # bonus B1/B2
```

## Thiết kế CP1–CP3

**Ba lớp memory của Advanced** (`lab/src/agent_advanced.py`):

| Lớp | Nơi lưu | Vòng đời | Nội dung |
|---|---|---|---|
| Short-term | `CompactMemoryManager.state[(user, thread)]["messages"]` | Một thread, trên RAM | `keep_messages` message gần nhất, nguyên văn |
| Compact summary | `CompactMemoryManager.state[...]["summary"]` | Một thread, trên RAM | Fact trích từ phần cũ cộng tối đa 6 ghi chú ngắn (80 ký tự mỗi ghi chú) |
| Persistent | `state_dir/profiles/<user_id>/User.md` | Bền vững qua restart | Mỗi fact một dòng `- <field> (<nhãn>): <giá trị>` |

Mỗi lượt `_reply_offline` chạy theo thứ tự: `extract_profile_updates` → `profile_store.upsert_facts` → append user vào compact memory → `_estimate_prompt_context_tokens` (system + `User.md` + summary + recent, trong đó user hiện tại được tính đúng một lần) → `_offline_response` (đọc fact từ `User.md` trên đĩa) → append assistant → cộng counter.

**Estimator** (`estimate_tokens`): `ceil(len(NFC(text).strip()) / 4)`. Chuỗi rỗng hoặc chỉ có khoảng trắng trả 0, chuỗi có nội dung trả ≥ 1. Hai agent, compact memory và benchmark đều dùng chung hàm này.

**Hồ sơ `User.md`** (`UserProfileStore`):
- `path_for` chỉ nhận ID khớp `^[\w][\w.@-]*$` và không chứa `..`, sau đó kiểm tra thêm `resolve().is_relative_to(root)`. ID như `../../outside`, `..\outside`, `C:/outside` bị từ chối bằng `ValueError`. Hai ID hợp lệ khác nhau luôn ra hai thư mục khác nhau.
- `edit_text` dùng `str.replace(..., 1)` và trả `False` khi không thấy chuỗi tìm.
- `upsert_facts` xử lý correction bằng `edit_text(dòng cũ, dòng mới)`, tức là thay đúng dòng chứa giá trị cũ. Nhờ vậy file không giữ đồng thời "Đà Nẵng" và "Huế". Giá trị không đổi thì không ghi lại, để memory growth không tăng vô ích.

**Trích fact** (`extract_profile_updates` + `_extract_sentence`):
- Tách câu bằng `split_sentences`. Câu hỏi bị bỏ (`is_question`): câu kết thúc bằng `?` hoặc `là gì / ở đâu / không / chưa…`, và các yêu cầu như "nhắc lại / tóm tắt / nhớ lại xem…". Riêng "Nhắc lại lần cuối cho chắc: tên X…" được coi là câu khẳng định vì trước dấu `:` không có "giúp / về mình / cho mình".
- Nơi ở và nghề được xét **theo mệnh đề**. Các thực thể được nhận gồm:
  - địa danh từ `find_known_locations`, cộng thêm cụm viết hoa sau "ở / tại / đến / tới" cho địa danh ngoài danh sách (`_fallback_location_spans`);
  - nghề theo mẫu `<từ> engineer|manager|…` và danh sách nghề tiếng Việt ("giáo viên", "kỹ sư phần mềm", "lập trình viên"…).

  Mỗi thực thể được kiểm tra mệnh đề đứng trước và đứng sau. Mệnh đề bị cắt tại dấu câu và tại liên từ chuyển ý ("nhưng", "giờ", "hiện tại").
  - Bị loại nếu mệnh đề trước chứa từ phủ định hoặc chỉ thời điểm cũ: "không còn", "chứ không", "lúc đầu", "trước đó", "hồi trước", "hết ở", "dọn khỏi", "rời", "thôi làm", "quê", "đi công tác", "từ X sang", "đùa"…
  - Bị loại nếu mệnh đề sau báo hiệu nhiễu: "chỉ là", "họp", "công tác", "vài ngày", "nữa", "cũ".
  - Phải có cue khẳng định. Với nơi ở: "ở / sống / sang / tại / đến / định cư". Với nghề, cue phải đứng **ngay trước** nghề: "mình … là|làm", "nghề …", "sang (làm)". Nhờ vậy câu "đây là phần sinh viên học được" không bị hiểu là nghề.
  - Nếu nhiều thực thể hợp lệ, giá trị đứng cuối câu thắng. Câu điều kiện ("Nếu…", "đừng lấy…") bị bỏ qua.
- Tên, đồ uống, món ăn, thú cưng lấy bằng mẫu khẳng định ("mình tên là", "gọi mình là", "đồ uống yêu thích là", "mình nuôi…").
- `interests` chỉ giữ **mục kỹ thuật** (`_technical_items`): ví dụ "Python, AI ứng dụng và cà phê sữa đá" thành "Python, AI ứng dụng", còn "chạy bộ và nghe nhạc" bị bỏ.
- `response_style` và `interests` là **field đa trị** (`merge_facts`): giữ 3 giá trị gần nhất, bỏ trùng. Lý do là preference thường bổ sung cho nhau, khác với correction. Các field còn lại là đơn trị: giá trị mới ghi đè giá trị cũ.

**Tách user và thread**: compact memory và session của Baseline dùng khóa `len(user)+user|thread`, nên hai user dùng cùng tên thread vẫn không chia sẻ lịch sử. Counter theo `thread_id` cộng gộp các khóa thuộc thread đó.

**Compact** (`CompactMemoryManager.append/_compact`): sau mỗi lần append, nếu `tokens(summary) + Σ tokens(messages) > threshold_tokens` và còn nhiều hơn `keep_messages` message, toàn bộ phần cũ được chuyển vào summary và `compactions` tăng 1. Summary giữ lại fact đã trích từ các lần nén trước, cộng tối đa 6 ghi chú gần nhất, nên kích thước bị chặn. Fact cũ như "Ngọc An" vẫn còn sau nhiều lần nén.

**Baseline** (`agent_baseline.py`): lưu toàn bộ lịch sử thread trên RAM. Prompt mỗi lượt gồm system và toàn bộ lịch sử. Khi gặp câu hỏi, Baseline trích fact từ chính lịch sử thread đó bằng cùng hàm `extract_profile_updates`, nên cùng thread thì nhớ, thread mới thì không. Baseline không tạo `User.md`.

## Hai bảng benchmark CP4

Log gốc: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Cấu hình mặc định: threshold 600 token, keep 4 message.

**Standard**: 10 conversation, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2255 | 12806 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2965 | 31234 | 1.000 | 5.00 | 778 | 0 |

**Long-Context Stress**: 1 conversation, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2649 | 22675 | 0.000 | 1.00 | 0 | 0 |
| Advanced | 2939 | 10663 | 1.000 | 4.67 | 783 | 14 |

**Công thức**:
- Recall: chuẩn hóa NFC và `casefold()` cho cả câu trả lời lẫn chuỗi kỳ vọng. Đủ mọi chuỗi kỳ vọng được 1, có một phần được 0.5, không có hoặc expected rỗng được 0. Điểm cuối là trung bình trên các câu recall.
- Quality (0–5): `3 × tỉ lệ chuỗi kỳ vọng có trong câu trả lời + 1 nếu câu trả lời ≤ 120 token ước lượng + 1 nếu không chứa cụm né tránh ("chưa có thông tin", "không biết", "không nhớ")`. Câu trả lời rỗng được 0. Đây là heuristic, không phải đánh giá ngữ nghĩa của model thật.
- Phạm vi đo:
  - Agent tokens và prompt tokens cộng trên **mọi** thread, gồm training thread và từng thread recall.
  - Compactions cộng trên mọi thread.
  - Memory growth = tổng `file_size` của các user trong suite sau khi chạy trừ trước khi chạy.
- Giao thức: mỗi agent của mỗi suite có `tempfile.TemporaryDirectory` riêng, cấu hình qua `dataclasses.replace(config, state_dir=...)`. Mỗi câu recall được hỏi trong một thread mới chưa có message, ngay sau conversation tương ứng. Agent chỉ nhận `question`; `expected_contains` chỉ được hàm chấm đọc.
- Tính lặp lại: chạy `benchmark.py` lần thứ hai và `diff` với log thì không có khác biệt (kết quả giống hệt).

## Phân tích và test CP5

**Recall qua instance mới.** Advanced trả lời từ `User.md` trên đĩa, không từ dict trên RAM. Test `test_advanced_recalls_after_instance_restart` và test cá nhân `test_cross_session_recall` đều tạo `AdvancedAgent` mới rồi hỏi ở thread mới. Baseline đạt recall 0 vì mỗi câu recall nằm ở thread mới, và nó trả lời "chưa có thông tin" thay vì đoán.

**Tại sao Advanced tốn hơn ở hội thoại ngắn.** Ở Standard, prompt của Advanced cao gấp khoảng 2,4 lần Baseline (31234 so với 12806). Nguyên nhân:
- Mỗi thread chỉ khoảng 10 lượt ngắn, nên lịch sử của Baseline nhỏ và chưa thread nào chạm ngưỡng compact (0 compaction).
- Advanced lại chèn toàn bộ `User.md` (cuối suite khoảng 778 byte, tương đương khoảng 200 token) vào **mọi** lượt, kể cả lượt chỉ cần trả "Đã ghi nhận".
- Agent tokens của Advanced cũng cao hơn (2965 so với 2255) vì câu trả lời recall chứa fact thật, còn Baseline trả câu ngắn "chưa có thông tin".

Đây là chi phí cố định của persistent memory: chỉ đáng trả khi cần nhớ qua phiên.

**Token hội thoại khác token prompt.** "Agent tokens only" chỉ cộng user và assistant mỗi lượt đúng một lần. "Prompt tokens processed" cộng tất cả những gì phải đưa vào model ở mỗi lượt. Với Baseline, prompt tăng theo hàm bậc hai theo độ dài thread vì mỗi lượt lặp lại toàn bộ lịch sử. Compact không làm giảm token hội thoại; nó chỉ giảm phần lịch sử phải đọc lại.

**Compact ở thread dài.** Ở Stress, các turn dài khoảng 250–400 token. Advanced compact 14 lần, giữ prompt ở mức summary + 4 message gần nhất + profile. Kết quả là prompt giảm khoảng 53% (10663 so với 22675) trong khi recall vẫn là 1.0. Test `test_compact_reduces_prompt_load_on_long_thread` (30 lượt) xác nhận prompt của Advanced nhỏ hơn một nửa của Baseline.

**Memory growth và rủi ro.**
- `User.md` tăng 778 byte (Standard) và 783 byte (Stress). Phần lớn đến từ các field đa trị: style được lưu nguyên câu.
- Nếu không giới hạn 3 giá trị, file sẽ phình theo thời gian và làm tăng chi phí prompt cố định.
- Fact sai một khi đã ghi sẽ bị lặp lại ở mọi phiên sau. Ví dụ ở bản đầu, field `interests` từng lưu cả "chạy bộ và nghe lo-fi" hay "so sánh giữa capex…". Bản nộp đã lọc chỉ giữ mục kỹ thuật (xem phần lỗi đã sửa), nhưng rủi ro này vẫn tồn tại với mọi heuristic.
- Summary chỉ giữ fact được trích và vài ghi chú cắt ngắn, nên **mất chi tiết** của nội dung dài (số liệu Artemis/WMO/BC). Nếu người dùng hỏi lại chi tiết đó, Advanced không trả lời được, còn Baseline vẫn còn trong cùng thread.

**Giới hạn của so khớp chuỗi và heuristic.**
- Recall chỉ kiểm tra chuỗi có xuất hiện hay không. Một câu trả lời liệt kê cả giá trị cũ lẫn mới vẫn được điểm. Vì vậy `format_fact_answer` chỉ in giá trị hiện tại, và test correction kiểm tra cả các giá trị *không được* xuất hiện.
- Trích fact vẫn là heuristic từ khóa. Đã xử lý được địa danh ngoài danh sách khi viết hoa sau "ở / tại", nghề tiếng Việt phổ biến, và các cách nói "hết ở", "dọn khỏi", "thôi làm", "quê ở…", "đi công tác". Có test riêng `test_extraction_other_phrasings` cho 10 câu ngoài dataset. Tuy vậy, những cách nói không có trong bộ từ khóa (địa danh viết thường, nghề hiếm, phủ định gián tiếp) vẫn có thể bị bỏ lỡ. Đây là giới hạn của bản offline mà một LLM thật ở live mode sẽ xử lý tốt hơn.
- Quality 4.67 ở Stress là do câu trả lời về style dài hơn 120 token (3 câu style nguyên văn). Đây là trade-off giữa giữ nguyên văn và tóm gọn.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 19 passed, gồm 4 test chính dưới đây, 10 ca của `test_extraction_other_phrasings` và 5 test bonus trong `test_bonus.py`):
1. `test_user_markdown_read_write_edit`: đọc user chưa có file, ghi rồi đọc bằng instance mới, edit có và không có chuỗi tìm, kiểm tra kích thước byte, `upsert_facts` thay fact cũ (Hải Phòng → Đà Lạt), chặn `../escape`.
2. `test_compact_trigger`: thread ngắn chưa compact; sau 6 message dài thì compact ≥ 2 lần; recent đúng nội dung và thứ tự; summary còn tên "Hoài Thương" và ngắn hơn phần lịch sử bị thay; thread khác độc lập.
3. `test_cross_session_recall`: ca **ngoài dataset** (Quốc Bảo, Cần Thơ → Vũng Tàu, data engineer, nhiễu "Singapore chỉ là nơi đi họp", câu hỏi "Mình có sống ở Cần Thơ không?"). Restart instance rồi kiểm tra có giá trị mới và không có giá trị cũ hay nhiễu. Kiểm tra thêm Baseline nhớ cùng thread nhưng quên ở thread mới, và user khác không thấy hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: 30 lượt dài, prompt Advanced < ½ Baseline, có compaction, và sau thread dài vẫn nhớ tên từ thread khác.

**Lỗi đã tìm và sửa.** Lần chạy benchmark đầu, Advanced chỉ đạt recall 0.857 (Standard) và 0.667 (Stress). Đối chiếu response với từng câu thì thấy agent trả "Đã ghi nhận." cho các câu "Tóm tắt ngắn về mình: tên, …", "Nhắc lại giúp mình: …" và "Sang thread mới rồi, nhắc lại giúp mình …". Nguyên nhân: `is_question` chỉ nhận lệnh nhắc lại ở đầu câu và loại mọi câu có dấu `:` (để không bỏ mất câu khẳng định "Nhắc lại lần cuối cho chắc: tên X…").

Cách sửa: tìm lệnh nhắc lại ở đầu câu **hoặc** sau dấu phẩy/hai chấm. Khi có `:`, chỉ coi là yêu cầu nếu phần trước dấu `:` chứa "giúp / về mình / cho mình". Sau khi sửa, recall đạt 1.0 ở cả hai suite và 27 test autograder vẫn pass. Cũng trong lần này, mình bổ sung lọc giá trị interests bắt đầu bằng "hơn / là / và" (lỗi trích "hơn là nén…" từ câu "Cách mình thích hơn là…").

**Lỗi thứ hai: hồi quy khi mở rộng heuristic.** Khi thêm nghề tiếng Việt, recall Standard tụt từ 1.0 xuống 0.964. Đọc `User.md` thì thấy nghề bị ghi thành "sinh viên", lấy từ câu "Mình nghĩ đây là phần sinh viên học được nhiều nhất từ lab". Nguyên nhân là cue "là" chỉ cần xuất hiện *đâu đó* trong mệnh đề.

Cách sửa: cue nghề phải đứng **ngay trước** nghề và có chủ ngữ ("mình … là|làm"), hoặc có "nghề …" hay "sang (làm)". Đồng thời cắt mệnh đề tại "nhưng / giờ / hiện tại", để câu "Quê mình ở Nghệ An nhưng mình sống ở Hải Phòng" cho kết quả Hải Phòng. Sau khi sửa, recall trở lại 1.0 ở cả hai suite. Câu "sinh viên" ở trên giờ có test riêng để chống hồi quy.

## Bonus và tự đánh giá

Tái hiện: `python lab/src/benchmark.py --bonus` (log [`lab/results/bonus.txt`](../../lab/results/bonus.txt), chạy 2 lần cho kết quả giống nhau). Test: `lab/tests/student/test_bonus.py` (4 test cho B1/B2, 1 test cho B3). Cả hai kịch bản B1/B2 đều tự viết, ngoài dataset. Bật bonus không làm thay đổi bảng benchmark bắt buộc (đã `diff`).

### B1 — Confidence threshold có tác dụng

- **Cách làm**: `_extract_sentence_candidates` gán confidence cho từng ứng viên fact.
  - Confidence gốc theo field: tên 0.95; nơi ở, nghề, đồ uống, món ăn, thú cưng 0.9; style 0.8; interests 0.75.
  - Trừ 0.45 nếu có rào đón hoặc dự định ("có lẽ", "hình như", "sẽ chuyển", "đang tính"…). Với nơi ở và nghề, rào đón được xét **theo mệnh đề**: "Mình ở Hà Nội, có lẽ sẽ chuyển sang Singapore" cho Hà Nội 0.9 và Singapore 0.45.
  - `extract_profile_updates(message, min_confidence)` chỉ giữ ứng viên có confidence ≥ `config.confidence_threshold` (mặc định 0.7). Cả hai agent và compact summary đều dùng chung ngưỡng này.
- **Đối chứng** (cùng kịch bản, chỉ đổi ngưỡng):

| Threshold | Pha | Recall | Fact sai trong câu trả lời |
|---:|---|---:|---:|
| 0.00 | sau 4 câu rào đón | 0.0 | 2/3 (Đà Lạt, product manager) |
| 0.00 | sau correction chắc chắn | 0.5 | 1/3 (product manager) |
| 0.70 | sau 4 câu rào đón | 1.0 | 0/3 |
| 0.70 | sau correction chắc chắn | 1.0 | 0/3 |

  Trên dataset chuẩn, ngưỡng 0.0 và 0.7 cho cùng recall 1.0 và cùng memory growth, tức là ngưỡng không làm mất fact thật.
- **Rủi ro**: fact thật nhưng nói kèm từ rào đón ("chắc là mình vẫn ở Huế") sẽ bị bỏ. Từ điển rào đón là heuristic tiếng Việt, chưa phủ hết cách nói.

### B2 — Memory decay có kiểm soát

- **Cách làm**: `UserProfileStore` lưu `last_seen` và `hits` cho mỗi field trong `User.meta.json`.
  - Công thức: `score = hits × 0.5^(tuổi_ngày / half_life)`. Fact có score < `decay_min_score` (0.25) bị xóa khỏi `User.md` bằng `edit_text`.
  - Field `name` được bảo vệ, không bao giờ bị xóa. Mỗi lần nhắc lại fact (kể cả khi giá trị không đổi) thì `hits` tăng và `last_seen` được làm mới.
  - Decay **tắt mặc định**; bật bằng `MEMORY_DECAY_HALF_LIFE_DAYS`. Advanced gọi `apply_decay` đầu mỗi lượt. Test dùng `clock` giả lập nên kết quả xác định.
- **Đối chứng** (half-life 30 ngày; nơi ở được nhắc lại ở ngày 20/40/60; thú cưng và đồ uống chỉ nói một lần ở ngày 0):

| Decay | Ngày hỏi | Recall | Fact còn nhớ | Bị quên | Profile + meta (bytes) |
|---|---:|---:|---:|---|---:|
| tắt | 90 | 1.0 | 4/4 | — | 200 |
| bật | 45 | 1.0 | 4/4 | — | 383 |
| bật | 90 | 0.5 | 2/4 | pet, favorite_drink | 198 |

- **Tác động**: decay chặn được việc hồ sơ phình mãi và giữ lại fact được nhắc thường xuyên (nơi ở: 4 × 0.5 = 2). Đổi lại, nó **quên cả fact vẫn còn đúng** nhưng ít được nhắc (thú cưng, đồ uống), làm recall giảm từ 1.0 xuống 0.5. Ngoài ra metadata tự nó tốn khoảng 180 byte. Vì vậy chỉ nên dùng decay cho preference ngắn hạn, không dùng cho fact định danh. Đây là lý do mặc định tắt và `name` được bảo vệ.

### B3 — Live mode

**Tái hiện** (cần API key riêng; core 100 điểm không cần):

```bash
python3 -m venv <venv-live> && <venv-live>/bin/pip install -r lab/config/requirements.txt langchain-openai
# .env ở root chỉ chứa OPENAI_API_KEY=... (đã nằm trong .gitignore, không commit)
LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini <venv-live>/bin/python lab/src/benchmark.py --live > lab/results/live.txt
```

Log: [`lab/results/live.txt`](../../lab/results/live.txt). Mình đã kiểm tra log không chứa key hay tiền tố của key; log chỉ in provider và model.

**Cách làm**:
- Hai agent build model qua `build_chat_model(config.model)` (provider lấy từ config, `max_tokens=300`). Live chỉ bật khi `not force_offline and config.live_mode`, nên test, autograder và benchmark mặc định luôn offline.
- Advanced giữ nguyên pipeline memory xác định (trích fact → `User.md` → compact). LLM chỉ đọc `User.md` cùng summary trong system prompt và recent messages, rồi sinh câu trả lời.
- Baseline gửi toàn bộ lịch sử thread.
- Token vẫn đếm bằng cùng estimator để so được với offline. Ngoài ra ghi riêng token mà provider báo về (`usage_metadata`).
- Test `test_b3_live_path_injects_memory_and_counts_usage` dùng model giả, nên người chấm kiểm tra được đường live mà không cần key.

**Đối chứng offline với live** (gpt-4o-mini, temperature 0, cùng giao thức và cùng dataset):

| Suite | Agent | Recall offline | Recall live | Prompt tokens offline → live | Input/Output tokens (API) | Chi phí ước tính |
|---|---|---:|---:|---:|---:|---:|
| Standard | Baseline | 0.000 | 0.071 | 12806 → 35564 | 44845 / 6726 | ≈ $0.011 |
| Standard | Advanced | 1.000 | 1.000 | 31234 → 52461 | 65915 / 5992 | ≈ $0.014 |
| Stress | Baseline | 0.000 | 0.000 | 22675 → 46019 | 51919 / 3879 | ≈ $0.010 |
| Stress | Advanced | 1.000 | 1.000 | 10663 → 15740 | 18687 / 2673 | ≈ $0.004 |

Toàn bộ lần chạy: 268 lời gọi API, khoảng 7,8 phút, tổng chi phí khoảng $0.04 (ước tính theo bảng giá công khai của gpt-4o-mini, không phải hóa đơn).

**Nhận xét**:
- **Memory vẫn quyết định recall.** Advanced live đạt 1.0 giống offline, nhưng câu trả lời tự nhiên hơn: có bullet và tóm gọn style thay vì chép nguyên câu, nên quality ở Stress tăng từ 4.67 lên 5.00. Câu trả lời đúng với correction: nói Đà Nẵng và MLOps engineer, và tự nói rõ "Huế và Hà Nội không liên quan".
- **Rủi ro bịa (hallucination) ở Baseline live.** Không có memory, model đoán "DũngCT là một YouTuber nổi tiếng…" (điểm recall 0.071 chỉ vì chuỗi "DũngCT" xuất hiện). Ở Stress, model đoán sai "bạn đang sống ở Hà Nội và làm product manager", tức đúng nhiễu mà dataset cài vào. Đây là bằng chứng cho giới hạn của chấm recall bằng so khớp chuỗi: câu trả lời sai vẫn có thể ăn điểm.
- **Chi phí.** Live sinh câu trả lời dài hơn, nên token hội thoại tăng khoảng 2–3 lần. Ở Standard, Advanced live còn compact 9 lần, trong khi offline không compact lần nào. Ở Stress, Advanced chỉ tốn khoảng 36% input token API so với Baseline (18687 so với 51919), nên compact và profile giúp tiết kiệm tiền thật, không chỉ token ước lượng.
- **Giới hạn.**
  - Kết quả live không xác định tuyệt đối dù temperature 0, nên chạy lại có thể khác vài câu chữ.
  - Dữ liệu hội thoại được gửi tới OpenAI. Dataset ở đây là dữ liệu giả lập; với người dùng thật cần cân nhắc quyền riêng tư.
  - Phụ thuộc mạng và giới hạn tốc độ (rate limit) của provider.


| Mã | Tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | Estimator dùng chung, test cp1 pass |
| C2 | 10/10 | CRUD, cô lập user, chặn path traversal |
| C3 | 15/15 | Compact giữ recent, summary kế thừa fact, prompt giảm khoảng 50% ở Stress |
| C4 | 10/10 | Baseline quên ở thread mới, counter đầy đủ |
| C5 | 15/15 | Recall sau restart, prompt gồm profile, summary và recent |
| C6 | 10/10 | Correction và nhiễu đúng trên dataset và 10+ cách nói ngoài dataset (dọn khỏi, hết ở, thôi làm, quê ở, đi công tác, câu đùa); có test chống hồi quy |
| C7 | 10/10 | Đủ 6 chỉ số, công thức quality ghi rõ |
| C8 | 10/10 | Test spy pass, state sạch, chạy lại 2 lần giống nhau |
| C9 | 5/5 | 4 test có assertion thật, gồm ca ngoài dataset |
| C10 | 10/10 | Đủ mục; hai bảng, trade-off, memory growth, giới hạn heuristic, AI/nguồn; interests đã lọc chỉ giữ mục kỹ thuật |
| **Tổng** | **100/100** | |
| B1 | 3/3 | Có đối chứng trước/sau, rào đón theo mệnh đề, không giảm recall dataset chuẩn |
| B2 | 3/3 | Test thời gian/tần suất xác định, nêu rõ nguy cơ quên fact còn đúng |
| B3 | 4/4 | Provider từ config, log đã kiểm tra không có secret, đối chứng offline/live, nêu chi phí và rủi ro; core không cần key |
| **Bonus** | **10/10** | |

## AI, tài liệu tham khảo và khó khăn

- **AI**: dùng Claude Code (Claude Opus 5.5) để sinh bản triển khai ban đầu cho agent và đo benchmark. Em đã chạy lại toàn bộ test và benchmark, đối chiếu response với `User.md`.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, helper `lab/src/vi_text.py`. Phần bắt buộc không dùng dịch vụ ngoài hay API key; chỉ bonus B3 gọi OpenAI API (gpt-4o-mini) bằng key cá nhân đặt trong `.env`, không commit.
- **Khó khăn**:
  - Phân biệt correction với nhiễu khi một câu chứa nhiều địa danh hoặc nghề. Cách giải: chia theo mệnh đề, xét phủ định ở trước và nhiễu ở sau.
  - Phân biệt "nhắc lại" là yêu cầu hay khẳng định.
  - Cân bằng giữa lưu style nguyên văn (recall tốt nhưng tốn token) và tóm gọn (rẻ hơn nhưng dễ mất ý).
