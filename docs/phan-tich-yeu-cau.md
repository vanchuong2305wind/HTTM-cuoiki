# Phân tích yêu cầu bài thi cuối kỳ

## 1. Thông tin chung

- **Môn học:** Hệ thống thông minh (HTTM) - Bài thi cuối kỳ
- **Đề tài nghiên cứu:** *Reflexion: Language Agents with Verbal Reinforcement Learning*
- **Tác giả & nguồn công bố:** Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao (Northeastern University, MIT, Princeton University), NeurIPS 2023
- **Tài liệu gốc:** https://arxiv.org/abs/2303.11366 (arXiv:2303.11366v4, 19 trang gồm 8 mục chính và Phụ lục A-D)
- **Kho mã nguồn tham khảo của tác giả:** https://github.com/noahshinn024/reflexion

## 2. Yêu cầu về nội dung và thực nghiệm

1. **Nghiên cứu và tái lập thực nghiệm:**
   - Nghiên cứu kỹ cơ chế học tăng cường bằng ngôn ngữ tự nhiên (Verbal Reinforcement Learning) trong bài báo *Reflexion*.
   - Tự triển khai hệ thống tác tử (agent) và tái lập một phần hoặc toàn bộ các thí nghiệm đã công bố trong bài báo gốc.
2. **Điều chỉnh theo tài nguyên tính toán:**
   - Được phép điều chỉnh cấu hình thực nghiệm (mô hình LLM nền, kích thước tập dữ liệu, số vòng thử tối đa, môi trường thực thi...) căn cứ vào tài nguyên và ngân sách API/phần cứng tiếp cận được.
   - Do Reflexion giữ nguyên trọng số LLM và tối ưu chính sách thông qua bộ nhớ ngữ cảnh (không cần fine-tuning trọng số), toàn bộ thực nghiệm có thể chạy trực tiếp trên máy cá nhân thông qua LLM API hoặc mô hình mã nguồn mở lượng tử hóa.
3. **So sánh và diễn giải kết quả:**
   - Báo cáo định lượng kết quả thu được trên từng tác vụ và từng cấu hình ablation.
   - So sánh trực tiếp với kết quả trong bài báo gốc và phân tích nguyên nhân dẫn đến sự tương đồng hoặc khác biệt (khác biệt thế hệ LLM nền, chất lượng bộ test tự sinh, tỷ lệ False Positive / False Negative, năng lực tự phản chiếu của mô hình lớn vs nhỏ).

## 3. Yêu cầu về báo cáo (cấu trúc IMRaD)

- **Định dạng:** Viết theo định dạng bài báo khoa học có cấu trúc **IMRaD** (*Introduction - Methods - Results - Discussion*) trên Microsoft Word Template của môn học.
- **Yêu cầu nội dung:**
  - Trình bày bài toán đặt ra, thiết kế và phương pháp triển khai của bản thân/nhóm, kết quả thực nghiệm tự đo đạc, diễn giải và bình luận kết quả.
  - Không viết theo kiểu mô tả hoặc tóm tắt lại bài báo gốc.
- **Độ dài và công thức toán học:**
  - Độ dài phần nội dung chính: **12 đến 15 trang**.
  - Chỉ giữ lại **5 đến 10 công thức quan trọng nhất** trong phần Methods để trình bày ý tưởng cốt lõi.
  - Các bảng số liệu chi tiết, prompt mẫu dài, ví dụ quỹ đạo (trajectory) minh họa đưa vào phần **Appendix** ở cuối báo cáo (phần Appendix không quá 20 trang).

## 4. Sản phẩm cần nộp

1. **Báo cáo:** Bản mềm và bản cứng in nộp lúc thi. Báo cáo dài hơn 15 trang thì đóng bìa mềm; từ 15 trang trở xuống chỉ cần bấm góc.
2. **Slide thuyết trình:** Bản mềm, tóm tắt ngắn gọn nội dung và kết quả chính của báo cáo.
3. **Mã nguồn:** File `.txt` chứa đường dẫn repository GitHub ghi nhận tiến trình thực hiện, bao gồm:
   - File `README.md` hướng dẫn cài đặt môi trường và chạy lại toàn bộ thực nghiệm.
   - Tập dữ liệu sử dụng (hoặc script tải và chuẩn bị dữ liệu).
   - Toàn bộ mã nguồn đã triển khai.

## 5. Trọng tâm bài báo gốc cần nghiên cứu và tái lập

### 5.1. Vấn đề bài báo giải quyết

Các tác tử ngôn ngữ (như ReAct, Chain-of-Thought) tương tác với môi trường bên ngoài qua hành động văn bản, nhưng khó học nhanh từ thử-và-sai (trial-and-error) bằng học tăng cường truyền thống vì tối ưu theo gradient đòi hỏi lượng mẫu lớn và chi phí fine-tuning LLM rất cao.

### 5.2. Cơ chế lõi của Reflexion

Thay vì cập nhật trọng số mô hình, Reflexion tham số hóa chính sách của tác tử bằng cặp $\theta = \{M_a, \text{mem}\}$ và sử dụng 3 mô-đun phối hợp qua nhiều lượt thử (trials):
1. **Actor ($M_a$):** Mô hình LLM sinh chuỗi suy luận và hành động (dùng Chain-of-Thought, ReAct hoặc Code Generator) dựa trên trạng thái hiện tại và bộ nhớ.
2. **Evaluator ($M_e$):** Chấm điểm quỹ đạo $\tau_t$ để trả về tín hiệu phần thưởng $r_t$ (Exact Match cho hỏi-đáp, heuristic hoặc LLM classifier cho ra quyết định tuần tự, bộ unit test tự sinh chạy trong sandbox cho lập trình).
3. **Self-Reflection ($M_{sr}$):** Khuếch đại tín hiệu thưởng thưa $r_t$ (đúng/sai) thành đoạn văn bản tự phản chiếu $sr_t$ chỉ rõ nguyên nhân lỗi và kế hoạch sửa đổi cho lượt sau (đóng vai trò như một "semantic gradient").
4. **Hệ thống bộ nhớ hai tầng:**
   - Bộ nhớ ngắn hạn: lịch sử quỹ đạo $\tau_t$ của lượt hiện tại.
   - Bộ nhớ dài hạn (episodic memory `mem`): hàng đợi trượt lưu tối đa $\Omega$ (thường 1 đến 3) phản chiếu gần nhất để đưa vào ngữ cảnh ở lượt thử tiếp theo.

### 5.3. Ba nhóm bài toán thực nghiệm trong bài báo gốc

1. **Lập trình sinh mã (Programming - Mục 4.3):** HumanEval, MBPP (Python & Rust) và LeetcodeHardGym; đánh giá Pass@1, ma trận nhầm lẫn bộ unit test tự sinh (TP/FN/FP/TN - Table 2) và Ablation bỏ sinh test / bỏ self-reflection (Table 3).
2. **Suy luận hỏi-đáp nhiều bước (Reasoning - Mục 4.2):** 100 câu hỏi HotPotQA với `CoT`, `CoT (GT)`, `ReAct`, kết hợp thí nghiệm đối chứng Episodic Memory (`EPM` vs `EPM + Reflexion` - Fig. 4c) và so sánh qua nhiều mô hình LLM (Table 5).
3. **Ra quyết định tuần tự (Sequential Decision-Making - Mục 4.1):** 134 tác vụ ALFWorld (TextWorld) trong tối đa 12 lượt thử, so sánh `ReAct` vs `ReAct + Reflexion (Heuristic)` vs `ReAct + Reflexion (LLM Evaluator)`, phân loại lỗi ảo giác (hallucination) và lập kế hoạch kém hiệu quả (Fig. 3).

## 6. Lộ trình thực hiện dự kiến

| Giai đoạn | Công việc chính | Đầu ra dự kiến |
| :--- | :--- | :--- |
| **Giai đoạn 1: Phân tích & Đặc tả** | Đọc kỹ bài báo gốc, xác định bộ thí nghiệm tái lập, chọn LLM backend và thiết kế kiến trúc hệ thống | `docs/phan-tich-yeu-cau.md`, `docs/spec-thuc-nghiem.md` |
| **Giai đoạn 2: Xây dựng framework Reflexion** | Cài đặt lớp giao tiếp LLM thống nhất, khung `Actor / Evaluator / SelfReflection / Memory`, sandbox thực thi code an toàn và các môi trường đánh giá | Mã nguồn trong `src/`, bộ unit test trong `tests/` |
| **Giai đoạn 3: Chạy thực nghiệm & Ablation** | Chạy tái lập trên HumanEval, MBPP (kèm Ablation Table 3 & phân tích TP/FP/FN/TN), HotPotQA (CoT, CoT-GT, EPM, ReAct), so sánh nhiều LLM nền và ALFWorld (nếu chạy trên Linux/Colab) | Log JSONL từng lượt thử, bảng tổng hợp và biểu đồ trong `results/` |
| **Giai đoạn 4: Phân tích, báo cáo & hoàn thiện** | Đối chiếu kết quả với bài báo gốc, phân tích lỗi định tính/định lượng, viết báo cáo IMRaD (12-15 trang + Appendix), làm slide và kiểm thử `README.md` | Báo cáo Word/PDF, Slide, repo GitHub hoàn chỉnh |
