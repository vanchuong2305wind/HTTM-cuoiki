# Đặc tả kỹ thuật và kế hoạch thực nghiệm tái lập Reflexion

Tài liệu này đặc tả chi tiết cơ sở toán học, kiến trúc phần mềm, thiết kế các thí nghiệm tái lập, bộ kiểm thử đơn vị và mốc số liệu tham chiếu từ bài báo gốc *Reflexion: Language Agents with Verbal Reinforcement Learning* (Shinn et al., NeurIPS 2023, arXiv:2303.11366v4).

---

## 1. Phạm vi tái lập

### 1.1. Đặc điểm triển khai và tài nguyên

Khác với học tăng cường truyền thống yêu cầu cập nhật trọng số bằng gradient, **Reflexion giữ nguyên trọng số của LLM nền** và tối ưu hành vi thông qua bộ nhớ ngữ cảnh dạng văn bản. Do đó:
- Không cần huấn luyện lại trọng số hay sử dụng cụm GPU lớn.
- Toàn bộ mã nguồn, môi trường đánh giá lập trình/suy luận và quản lý log chạy trực tiếp trên máy cá nhân (RAM 16GB), kết nối với LLM nền thông qua giao diện API chuẩn OpenAI-compatible (hoặc mô hình mã nguồn mở cục bộ qua Ollama/vLLM).

### 1.2. Phần triển khai tái lập

1. **Khung Reflexion tổng quát (Mục 3):** Cài đặt tách biệt 4 thành phần `Actor`, `Evaluator`, `SelfReflection`, `EpisodicMemory` kèm vòng lặp tối ưu nhiều lượt thử (Algorithm 1).
2. **Thí nghiệm 1 - Lập trình sinh mã (Mục 4.3):** Tái lập trên **HumanEval (Python)** và **MBPP (Python)** gồm sinh bộ unit test bằng CoT + lọc AST + chạy sandbox, phân tích ma trận nhầm lẫn bộ test tự sinh (TP/FN/FP/TN - Table 2) và Ablation 4 cấu hình giống Table 3.
3. **Thí nghiệm 2 - Suy luận nhiều bước trên HotPotQA (Mục 4.2):** Tái lập trên đúng quy mô **100 câu hỏi** HotPotQA gồm `CoT (GT)`, `CoT (GT) + EPM`, `CoT (GT) + EPM + Reflexion` (Fig. 4b, 4c) và `ReAct` vs `ReAct + Reflexion` (Fig. 4a, Table 5).
4. **Thí nghiệm 3 - So sánh đa mô hình LLM nền và phân tích độ nhạy (Phụ lục A):** Đối chiếu giữa mô hình nhỏ và mô hình mạnh hơn (kiểm chứng tính chất nổi trội như Table 4 & Table 5), khảo sát dung lượng bộ nhớ $\Omega \in \{1, 2, 3\}$ và đánh đổi độ chính xác - chi phí token.
5. **Thí nghiệm 4 (mở rộng trên Linux/Colab) - Ra quyết định tuần tự ALFWorld (Mục 4.1):** Tái lập trên tập con môi trường ALFWorld so sánh `ReAct` vs `ReAct + Reflexion (Heuristic)` vs `ReAct + Reflexion (LLM Evaluator)` kèm phân loại lỗi Hallucination và Inefficient Planning (Fig. 3).

### 1.3. Phần ngoài phạm vi

- Dịch và biên dịch tập HumanEval/MBPP sang ngôn ngữ **Rust** bằng MultiPL-E (chỉ tập trung Python để đồng bộ hóa sandbox và mở rộng chiều sâu phân tích).
- Tập **LeetcodeHardGym** (40 bài trong 19 ngôn ngữ) và thí nghiệm hạn chế trên **WebShop** (chỉ trích dẫn trong phần Discussion khi bàn về bẫy cực tiểu cục bộ).

---

## 2. Đặc tả toán học và thuật toán lõi

### 2.1. Tập công thức cốt lõi (dự kiến giữ trong phần Methods của báo cáo)

Báo cáo IMRaD giữ lại 7 biểu thức cốt lõi sau để hình thức hóa cơ chế Verbal RL và quy trình đánh giá:

1. **Tham số hóa chính sách của tác tử (Mục 3, Algorithm 1):**
   $$\pi_\theta(a_i \mid s_i), \qquad \theta = \{M_a, \text{mem}\}$$
   trong đó $M_a$ là LLM Actor có trọng số cố định và $\text{mem}$ là bộ nhớ dài hạn lưu các phản chiếu bằng ngôn ngữ tự nhiên.
2. **Sinh quỹ đạo ở lượt thử thứ $t$ (Bộ nhớ ngắn hạn):**
   $$\tau_t = [a_0, o_0, a_1, o_1, \dots, a_k, o_k] \sim \pi_{\{M_a, \text{mem}_{t-1}\}}$$
   với $a_i$ là hành động (hoặc bước suy luận/mã nguồn) và $o_i$ là quan sát phản hồi từ môi trường.
3. **Hàm đánh giá quỹ đạo (Evaluator):**
   $$r_t = M_e(\tau_t) \in \{0, 1\} \quad (\text{hoặc } r_t \in \mathbb{R})$$
4. **Phản chiếu ngôn ngữ (Self-Reflection - "semantic gradient"):**
   $$sr_t = M_{sr}(\tau_t, r_t, \text{mem}_{t-1})$$
5. **Cập nhật bộ nhớ dài hạn có giới hạn dung lượng $\Omega$:**
   $$\text{mem}_t = \text{Truncate}_\Omega\big(\text{mem}_{t-1} \,\|\, [sr_t]\big), \qquad |\text{mem}_t| \le \Omega$$
   Trong bài báo gốc: $\Omega = 1$ cho lập trình (HumanEval/MBPP) và $\Omega = 3$ cho HotPotQA và ALFWorld.
6. **Hàm thưởng nội bộ bằng bộ unit test tự sinh cho tác vụ lập trình (Mục 4.3):**
   Với bộ kiểm thử hợp lệ về mặt cây cú pháp (AST) gồm tối đa $n = 6$ test $\mathcal{T} = \{u_1, \dots, u_n\}$ và hàm cài đặt $c_t$:
   $$r_t^{\text{code}} = \mathbb{I}\Big[\forall u \in \mathcal{T},\; \text{Exec}(c_t, u) = \text{Pass}\Big]$$
7. **Thước đo độ tin cậy bộ kiểm thử nội bộ (Table 2) và tỷ lệ thành công tích lũy:**
   $$\text{FPR}_{\text{int}} = P(\text{solution fail} \mid \text{internal tests pass}), \qquad \text{FNR}_{\text{int}} = P(\text{solution pass} \mid \text{internal tests fail})$$
   $$\text{Success@}t = \frac{1}{|\mathcal{D}|} \sum_{x \in \mathcal{D}} \mathbb{I}\left[\max_{0 \le j \le t} r_j^{\text{gt}}(x) = 1\right]$$
8. **Mở rộng bộ nhớ có cấu trúc và tối ưu ngân sách token (`SmartEpisodicMemory` - dựa trên Mục 5 Limitations của bài gốc):**
   Thay vì hàng đợi trượt FIFO đơn giản giữ nguyên văn phản chiếu, mỗi phản chiếu được nén về cấu trúc `[error_type] rule (cause)`, lọc trùng bằng tương đồng cosine ($\text{sim} \ge \delta$), xếp hạng theo độ ưu tiên và đóng gói trong giới hạn ngân sách token $B_{\text{mem}}$:
   $$\text{Priority}(e, q) = w_r \cdot \text{CosSim}(e, q) + w_s \cdot \text{Severity}(e) + w_t \cdot \text{Recency}(e), \qquad \sum_{e \in \text{mem}_t} \text{tok}(e) \le B_{\text{mem}}$$
   Đánh giá hiệu quả tài nguyên giữa FIFO gốc và Smart Memory (kèm dừng sớm khi lặp lỗi - stagnation detection và ngưỡng điểm chấp nhận $\tau$) qua chỉ số hiệu suất chuẩn hóa theo chi phí token:
   $$\text{Eff}_{1k} = \frac{\text{Accuracy (\%)}}{\overline{\text{Tokens}} / 1000}$$

### 2.2. Thuật toán vòng lặp Reflexion (Algorithm 1)

```text
Input: Task x, Actor Ma, Evaluator Me, Self-Reflection Msr, max_trials T, memory limit Omega
Initialize: mem = [], t = 0
while t < T:
    tau_t = Ma.act(x, mem)
    r_t, feedback_t = Me.evaluate(x, tau_t)
    if r_t == PASS:
        return tau_t, history
    sr_t = Msr.reflect(x, tau_t, feedback_t, mem)
    mem = (mem + [sr_t])[-Omega:]
    t = t + 1
return tau_{T-1}, history
```

---

## 3. Đặc tả kiến trúc hệ thống phần mềm

### 3.1. Lớp giao tiếp LLM thống nhất (`LLMClient`)

- Hỗ trợ gọi chuẩn Chat Completions (OpenAI-compatible), giúp chuyển đổi linh hoạt giữa nhiều backend (OpenAI, Gemini, Groq, OpenRouter, DeepSeek, Ollama cục bộ) chỉ bằng file cấu hình.
- Tích hợp **Response Cache** (hash theo `model + messages + temperature + max_tokens`) lưu xuống ổ đĩa để tránh gọi lại tốn chi phí khi chạy lại phân tích hoặc khôi phục phiên bị gián đoạn.
- Tự động ghi nhận thống kê cho mỗi lời gọi: `prompt_tokens`, `completion_tokens`, `latency_ms`, số lần retry khi gặp rate limit.

### 3.2. Sandbox thực thi mã nguồn an toàn (`PythonSandbox`)

Theo khuyến cáo ở Mục 8 (*Reproducibility*) của bài báo gốc, mã sinh ra từ LLM không được thực thi trực tiếp trong tiến trình chính:
- Chạy mỗi bài kiểm thử trong tiến trình con tách biệt (`subprocess.run`) với giới hạn thời gian cứng (`timeout = 3.0s` mỗi test) và thư mục tạm cô lập.
- Kiểm tra cú pháp bộ test tự sinh bằng `ast.parse` trước khi đưa vào tập $\mathcal{T}$ (loại bỏ các test lỗi cú pháp hoặc không chứa câu lệnh `assert`).
- Tách bạch hoàn toàn giữa **bộ test nội bộ $\mathcal{T}$** (agent dùng để tự đánh giá trong vòng lặp) và **bộ test ẩn ground-truth** (chỉ chạy một lần ở cuối để tính Pass@1 và bảng TP/FN/FP/TN, đảm bảo hợp lệ chuẩn Pass@1).

### 3.3. Bộ cờ cấu hình phục vụ Ablation (`ReflexionConfig`)

- `task`: `"humaneval" | "mbpp" | "hotpotqa" | "alfworld"`
- `strategy`: `"base" | "cot" | "cot_gt" | "react" | "reflexion"`
- `max_trials`: số lượt thử tối đa (`1` cho baseline, `2-5` cho lập trình, `5-7` cho HotPotQA, `8-12` cho ALFWorld)
- `memory_capacity` ($\Omega$): mặc định `1` (lập trình), `3` (HotPotQA / ALFWorld)
- `use_test_generation: bool` (tắt/bật cho Ablation Table 3)
- `use_self_reflection: bool` (tắt/bật cho Ablation Table 3 & Fig. 4c)
- `use_episodic_trajectory: bool` (bật để tạo biến thể `EPM` trong Fig. 4c)
- `max_generated_tests` ($n$): mặc định `6`
- `evaluator_mode`: `"exact_match" | "unit_test" | "heuristic" | "llm"`

---

## 4. Đặc tả chi tiết các nhóm thực nghiệm

### 4.1. Thí nghiệm 1 (Exp 1): Lập trình sinh mã trên HumanEval và MBPP (Python)

- **Dữ liệu:**
  - `HumanEval` (164 bài Python đầy đủ).
  - `MBPP` (bản sanitized: 100-257 bài Python, tách rõ phần mô tả hàm và bộ test đánh giá ẩn).
- **Quy trình Reflexion cho mỗi bài:**
  1. Sinh tối đa $n = 6$ unit test từ docstring/mô tả bài toán bằng CoT, lọc cú pháp bằng AST.
  2. Lượt $t = 0$: Actor sinh cài đặt thân hàm $c_0$.
  3. Chạy $c_t$ trên $\mathcal{T}$ trong `PythonSandbox`: nếu vượt qua tất cả test nội bộ -> dừng và trả về $c_t$.
  4. Nếu có test lỗi -> thu nhận trace lỗi (assertion error / exception) -> Self-Reflection sinh nhận xét ngắn gọn $sr_t$ lưu vào `mem` ($\Omega = 1$) -> Actor sinh bản sửa $c_{t+1}$.
  5. Cuối cùng chạy kết quả trả về trên bộ test ground-truth để tính Pass@1 và phân loại 4 ô **TP / FN / FP / TN**.
- **Thiết lập Ablation (đối chiếu trực tiếp Table 3):** Chạy 4 cấu hình trên cùng tập con 50 bài khó nhất của HumanEval (hoặc toàn bộ 164 bài tùy ngân sách):
  1. `Base model` (`use_test_generation=False`, `use_self_reflection=False`, `max_trials=1`)
  2. `Test generation omission` (`use_test_generation=False`, `use_self_reflection=True`, luôn chạy đủ lượt sửa mà không có tín hiệu pass/fail)
  3. `Self-reflection omission` (`use_test_generation=True`, `use_self_reflection=False`, đưa thẳng log test fail cho Actor sửa mà không có bước giải thích ngôn ngữ)
  4. `Reflexion` (`use_test_generation=True`, `use_self_reflection=True`)
- **Chỉ số đo:** Pass@1 (%), TP/FN/FP/TN, $\text{FPR}_{\text{int}}$, $\text{FNR}_{\text{int}}$, số vòng lặp trung bình và tổng token trung bình mỗi bài.

### 4.2. Thí nghiệm 2 (Exp 2): Suy luận nhiều bước trên HotPotQA

- **Dữ liệu:** Đúng 100 câu hỏi trích ngẫu nhiên (cố định `seed=42`) từ tập `HotPotQA dev (distractor)` gồm câu hỏi, câu trả lời chuẩn và 10 đoạn văn ngữ cảnh (2 đoạn chứa bằng chứng + 8 đoạn nhiễu).
- **Quy trình đánh giá:**
  - Chấm điểm bằng chuẩn hóa Exact Match (EM) chuẩn của HotPotQA (chữ thường, bỏ mạo từ/dấu câu/khoảng trắng thừa) để trả về tín hiệu nhị phân `CORRECT / INCORRECT` giữa các lượt thử.
  - Điều kiện dừng giống bài gốc: dừng khi đúng hoặc sau tối đa 3 lượt thất bại liên tiếp (tối đa 5-6 lượt), dung lượng bộ nhớ $\Omega = 3$.
- **Các nhánh đối chứng (đối chiếu Fig. 4a, 4b, 4c & Table 5):**
  1. `CoT (GT) only` vs `CoT (GT) + Reflexion`: cung cấp ngữ cảnh ground-truth $C_{gt}$, 6-shot CoT.
  2. **Episodic Memory Ablation (Fig. 4c):** `CoT (GT) + EPM` (đưa nguyên quỹ đạo sai gần nhất vào prompt, không sinh reflection) vs `CoT (GT) + EPM + Reflexion`.
  3. `ReAct only` vs `ReAct + Reflexion`: 2-shot ReAct với 3 hành động `Search[entity]`, `Lookup[keyword]`, `Finish[answer]` chạy trên môi trường tra cứu Wikipedia API (có chế độ fallback sang kho văn bản cục bộ 10 đoạn distractor để loại bỏ biến động mạng Wikipedia).
  4. `CoT only` vs `CoT + Reflexion`: không cấp ngữ cảnh, kiểm tra khả năng tự hiệu chỉnh tri thức.
- **Chỉ số đo:** Cumulative Success Rate theo Trial 0..5, EM (%), Token F1 (%), số bước hành động trung bình trên ReAct.

### 4.3. Thí nghiệm 3 (Exp 3): So sánh đa mô hình LLM nền và phân tích độ nhạy

- **So sánh đa mô hình (đối chiếu Phụ lục A - Table 4 & Table 5):**
  - Chạy cùng kịch bản Exp 1 (HumanEval) và Exp 2 (HotPotQA 100 câu) trên ít nhất **2 mô hình LLM ở 2 bậc năng lực khác nhau**:
    - Nhóm A (mô hình nhỏ / nhẹ, ví dụ cỡ 7B-8B tham số hoặc bản mini/flash).
    - Nhóm B (mô hình lớn / mạnh hơn).
  - Kiểm chứng giả thuyết của tác giả rằng năng lực tự phản chiếu hiệu quả là tính chất nổi trội (emergent) xuất hiện rõ hơn ở mô hình mạnh, đồng thời so sánh mức tăng của thế hệ LLM hiện tại với GPT-3.5 / GPT-4 năm 2023.
- **Khảo sát độ nhạy tham số:**
  - Dung lượng bộ nhớ trượt $\Omega \in \{1, 2, 3\}$ trên HotPotQA.
  - Số lượng unit test tự sinh $n \in \{2, 4, 6\}$ trên HumanEval (quan sát tương quan giữa $n$ và tỷ lệ $\text{FPR}_{\text{int}}$ / $\text{FNR}_{\text{int}}$).
  - Đường cong đánh đổi Accuracy theo tổng số token tiêu thụ (so sánh thêm với chiến lược lấy mẫu lặp đơn giản không phản chiếu ở cùng ngân sách token).

### 4.4. Thí nghiệm 4 (Exp 4 - mở rộng trên Linux/Colab): Ra quyết định tuần tự trên ALFWorld

- **Điều kiện chạy:** Cài đặt `alfworld` / `textworld` trên môi trường Linux (Google Colab hoặc WSL2 do hạn chế biên dịch C++ của TextWorld trên Windows).
- **Thiết lập:** Chọn tập con 30-50 tác vụ phủ đều 6 loại nhiệm vụ ALFWorld (hoặc đầy đủ 134 tác vụ nếu đủ ngân sách API), tối đa 6-10 lượt thử, $\Omega = 3$, 2-shot ReAct prompt theo Yao et al. (2023).
- **Cấu hình đối chứng (đối chiếu Fig. 3a & 3b):**
  - `ReAct only` (khi chạm ngưỡng lỗi thì reset không lưu reflection).
  - `ReAct + Reflexion (Heuristic)`: kích hoạt phản chiếu khi lặp cùng hành động-quan sát quá 3 chu kỳ (hallucination) hoặc vượt quá 30 bước (inefficient planning).
  - `ReAct + Reflexion (LLM Evaluator)`: dùng LLM phân loại nhị phân quỹ đạo để quyết định dừng và phản chiếu.
- **Chỉ số đo:** Tỷ lệ hoàn thành tích lũy theo lượt thử và biểu đồ tỷ lệ 2 nhóm lỗi (hallucination vs inefficient planning).

---

## 5. Số liệu tham chiếu trích trực tiếp từ bài báo gốc

### 5.1. Lập trình - Table 1 & Table 2 (GPT-4)

| Benchmark | Base Pass@1 | Reflexion Pass@1 | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HumanEval (Python) | 0.80 (80.1%) | **0.91 (91.0%)** | 0.99 | 0.40 | 0.01 | 0.60 |
| MBPP (Python) | **0.80 (80.1%)** | 0.77 (77.1%) | 0.84 | 0.59 | 0.16 | 0.41 |
| HumanEval (Rust - 50 hardest) | 0.60 (60.0%) | **0.68 (68.0%)** | 0.87 | 0.37 | 0.13 | 0.63 |
| MBPP (Rust) | 0.71 (70.9%) | **0.75 (75.4%)** | 0.84 | 0.51 | 0.16 | 0.49 |
| Leetcode Hard (Python) | 7.5% | **15.0%** | - | - | - | - |

### 5.2. Ablation lập trình - Table 3 (HumanEval Rust - 50 bài khó nhất, GPT-4)

| Cấu hình | Test Generation | Self-Reflection | Pass@1 |
| :--- | :---: | :---: | :---: |
| Base model | False | False | 0.60 |
| Test generation omission | False | True | 0.52 |
| Self-reflection omission | True | False | 0.60 |
| Reflexion | True | True | **0.68** |

### 5.3. Đa mô hình trên HumanEval & HotPotQA - Table 4 & Table 5 (Phụ lục A)

- **Table 4 (HumanEval Python - `starchat-beta`, trung bình 8 lượt):** Baseline `0.26` (std `0.00481`) vs Reflexion `0.26` (std `0.00305`) -> không cải thiện ở mô hình yếu.
- **Table 5 (100 câu HotPotQA):**

| Thiết lập + Mô hình | Baseline Accuracy | Reflexion Accuracy | Mức tăng tuyệt đối |
| :--- | :---: | :---: | :---: |
| CoT (GT) + `text-davinci-003` | 0.60 | 0.77 | +17% |
| CoT (GT) + `gpt-3.5-turbo` | 0.57 | 0.71 | +14% |
| CoT (GT) + `gpt-4` | 0.68 | 0.80 | +12% |
| ReAct + `text-davinci-003` | 0.30 | 0.55 | +25% |
| ReAct + `gpt-3.5-turbo` | 0.26 | 0.38 | +12% |
| ReAct + `gpt-4` | 0.39 | 0.51 | +12% |

### 5.4. Các mốc tham chiếu định lượng khác

- **HotPotQA Episodic Memory Ablation (Fig. 4c):** `CoT (GT) EPM + Reflexion` vượt `CoT (GT) EPM` khoảng **+8%** tuyệt đối.
- **ALFWorld (134 môi trường, Fig. 3):** `ReAct + Reflexion (Heuristic)` hoàn thành **130/134** (~97%), vượt `ReAct only` **+22%** tuyệt đối sau 12 lượt thử; `ReAct only` chững lại ở lượt 6-7 với tỷ lệ ảo giác ~22%.
- **WebShop (100 yêu cầu, Fig. 6 - Phụ lục B.1):** `ReAct + Reflexion` không cải thiện đáng kể sau 4 lượt thử do không gian tìm kiếm mơ hồ đòi hỏi khám phá đa dạng.

---

## 6. Cấu trúc mã nguồn dự kiến và kiểm thử

### 6.1. Cấu trúc thư mục repository

```text
HTTM-cuoiki/
├── configs/                # File YAML/JSON cấu hình mô hình LLM và thí nghiệm
├── data/                   # Script tải và chuẩn hóa HumanEval, MBPP, HotPotQA (100 mẫu cố định)
├── docs/                   # Tài liệu phân tích yêu cầu và đặc tả kỹ thuật
├── notebooks/              # Notebook chạy thực nghiệm ALFWorld trên Colab (nếu dùng)
├── results/                # Log JSONL từng lượt thử, bảng tổng hợp CSV và biểu đồ 300 DPI
├── scripts/                # CLI chạy từng thí nghiệm, đánh giá, tổng hợp và vẽ biểu đồ
├── src/
│   ├── llm/
│   │   ├── client.py       # OpenAI-compatible client, retry, token accounting, disk cache
│   │   └── mock_client.py  # Client giả lập phục vụ unit test không tốn API
│   ├── core/
│   │   ├── memory.py       # EpisodicMemory (hàng đợi trượt dung lượng Omega)
│   │   ├── reflexion.py    # Vòng lặp Reflexion tổng quát (Actor, Evaluator, SelfReflector)
│   │   └── types.py        # Dataclass Trajectory, EvalResult, TrialRecord
│   ├── programming/
│   │   ├── sandbox.py      # Thực thi code tách tiến trình (subprocess + timeout) và lọc AST
│   │   ├── prompts.py      # Prompt sinh hàm, sinh unit test và self-reflection
│   │   └── agent.py        # ReflexionCodeAgent + bộ cờ Ablation Table 3
│   ├── reasoning/
│   │   ├── wiki_env.py     # Môi trường ReAct (Search/Lookup/Finish) trên Wikipedia/local corpus
│   │   ├── prompts.py      # Prompt 6-shot CoT, 2-shot ReAct, 2-shot Self-Reflection
│   │   ├── metrics.py      # Chuẩn hóa chuỗi, Exact Match và Token F1 theo HotPotQA
│   │   └── agent.py        # CoTAgent, ReActAgent, EPM và Reflexion wrappers
│   └── decision/           # (Tùy chọn) Wrapper môi trường ALFWorld + Heuristic/LLM Evaluator
├── tests/                  # Kiểm thử đơn vị chạy offline không cần API key
├── requirements.txt
└── README.md
```

### 6.2. Tiêu chí kiểm thử đơn vị bắt buộc trước khi chạy API thật

1. **Reflexion loop & stopping test:** Với `MockLLMClient`, kiểm tra vòng lặp dừng ngay khi `Evaluator` trả về `PASS`, dừng đúng tại `max_trials` khi liên tiếp thất bại và ghi đủ bản ghi từng lượt thử.
2. **Memory sliding window test:** Kiểm tra `EpisodicMemory` với $\Omega \in \{1, 2, 3\}$ chỉ giữ đúng $\Omega$ phản chiếu gần nhất theo thứ tự thời gian.
3. **Sandbox isolation & AST filter test:** Kiểm tra lọc bỏ test lỗi cú pháp, chặn vòng lặp vô hạn bằng `timeout` (ví dụ `while True: pass` bị ngắt sạch không treo tiến trình), và tách đúng pass/fail từng assertion.
4. **Confusion matrix test (TP/FN/FP/TN):** Kiểm tra tính toán chính xác $\text{FPR}_{\text{int}}$, $\text{FNR}_{\text{int}}$ và Pass@1 trên các trường hợp biên (test nội bộ pass nhưng test ground-truth fail -> FP).
5. **HotPotQA EM & ReAct parser test:** Kiểm tra chuẩn hóa EM khớp quy tắc gốc (bỏ `a/an/the`, dấu câu, hoa/thường) và parse đúng các hành động `Search[...]`, `Lookup[...]`, `Finish[...]`.
6. **Cache & token accounting test:** Gọi lặp cùng prompt phải hit disk cache và không gửi yêu cầu mạng thứ hai.

---

## 7. Rủi ro kỹ thuật và phương án xử lý

| Rủi ro | Nguyên nhân | Phương án xử lý |
| :--- | :--- | :--- |
| Biến động kết quả do tính ngẫu nhiên của LLM | Sampling ngẫu nhiên giữa các lần chạy | Đặt `temperature = 0.0` cho bước sinh chính (hoặc cố định seed/cấu hình), bật disk cache để tái lập 100% log khi phân tích lại. |
| Rò rỉ dữ liệu benchmark trên LLM thế hệ mới | HumanEval/MBPP đã xuất hiện nhiều trong dữ liệu huấn luyện của LLM sau 2023 khiến Base Pass@1 rất cao (gần bão hòa) | Song song với mô hình mạnh, đánh giá thêm trên **mô hình nhỏ (7B-8B)** hoặc tập con bài khó/ràng buộc chặt hơn để vẫn quan sát rõ biên độ cải thiện và vai trò của từng thành phần trong Ablation. |
| Bộ test tự sinh tạo nhiều False Positive (FP) | Mô hình chỉ viết test trường hợp dễ, bỏ sót biên (edge case) | Bám sát phát hiện ở Table 2 của bài gốc: đo tường minh tỷ lệ FP/FN, khảo sát ảnh hưởng của số test $n$ và phân tích định tính các ca FP trong phần Discussion. |
| Mã sinh ra gây treo máy hoặc thao tác tệp ngoài ý muốn | Lỗi vòng lặp vô hạn hoặc lệnh hệ thống trong mã sinh | Chạy trong tiến trình con có timeout cứng, thư mục làm việc tạm riêng biệt và kiểm tra cơ bản các import nguy hiểm trước khi chạy. |
| Chi phí và giới hạn tốc độ gọi API (Rate limit) | Chạy nhiều lượt thử trên hàng trăm bài | Triển khai exponential backoff, lưu checkpoint sau từng bài (resume được nếu ngắt giữa chừng), ước lượng trước tổng token trên tập mẫu nhỏ (10 bài) trước khi chạy toàn bộ. |
| Khó cài đặt `alfworld` / `textworld` trên Windows | Gói TextWorld yêu cầu trình biên dịch và thư viện Linux | Chạy Exp 1, 2, 3 trực tiếp trên Windows; tách Exp 4 (ALFWorld) sang notebook Colab/WSL2 nếu triển khai thêm nhánh ra quyết định tuần tự. |

---

## 8. Ánh xạ vào khung báo cáo IMRaD (12-15 trang)

- **Abstract (~0.5 trang):** Tóm tắt mục tiêu tái lập Reflexion, các tác vụ và LLM nền sử dụng, kết quả định lượng nổi bật và kết luận chính.
- **1. Introduction (~2 trang):** Đặt vấn đề về hạn chế của RL cập nhật trọng số với LLM, động lực tái lập và kiểm chứng Reflexion trên các thế hệ LLM hiện nay, cùng 4 câu hỏi thực nghiệm cụ thể của nghiên cứu.
- **2. Methods (~3.5-4 trang):** Trình bày 7 công thức cốt lõi và sơ đồ Algorithm 1, thiết kế hệ thống mô-đun (`Actor/Evaluator/SelfReflection/Memory`, sandbox thực thi), cùng cấu hình điều chỉnh cho từng thí nghiệm (Exp 1-4).
- **3. Results (~4-4.5 trang):** Báo cáo kết quả Pass@1, bảng TP/FN/FP/TN, bảng Ablation lập trình, đường cong Success@t trên HotPotQA (CoT-GT, EPM, ReAct), so sánh đa mô hình và đánh đổi Accuracy-Token.
- **4. Discussion & Conclusion (~2.5-3 trang):** Đối chiếu trực tiếp với Table 1-5 và Fig. 3-4 của bài gốc; giải thích sự khác biệt (tác động của thế hệ LLM nền, hiện tượng bão hòa benchmark, vai trò của tỷ lệ FP trên MBPP vs HumanEval, tính chất nổi trội của self-reflection); hạn chế và hướng phát triển.
- **References & Appendix ($\le 20$ trang):** Prompt đầy đủ cho từng tác vụ, cấu hình siêu tham số và bảng thống kê token/chi phí chi tiết, các ví dụ quỹ đạo thành công và thất bại (FP/FN, bẫy lặp phản chiếu).
