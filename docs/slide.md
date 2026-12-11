---
marp: true
paginate: true
size: 16:9
title: Reflexion với bộ nhớ ưu tiên ghi chú có bằng chứng kiểm thử
description: Thuyết trình cuối kỳ môn Hệ thống thông minh
style: |
  section {
    font-family: "Times New Roman", "Liberation Serif", serif;
    font-size: 29px;
    line-height: 1.28;
    color: #20262b;
    background: #fff;
    border-top: 10px solid #173b57;
    padding: 56px 72px;
    justify-content: flex-start;
  }
  section.title { justify-content: center; border-top-width: 16px; }
  h1, h2, h3 { font-family: inherit; color: #173b57; line-height: 1.09; }
  h1 { font-size: 1.80em; margin: 0 0 0.42em; }
  h2 { font-size: 1.38em; margin: 0 0 0.42em; }
  p { margin: 0 0 0.65em; }
  li { margin-bottom: 0.42em; }
  blockquote { border-left: 5px solid #327674; color: #173b57; margin: 0.9em 0; padding: 0.35em 0.75em; }
  blockquote::before, blockquote::after { content: none; }
  blockquote p { margin: 0; }
  a { color: #23615d; }
  code { font-family: inherit; font-size: 0.94em; color: #173b57; }
  table { width: 100%; font-size: 0.85em; }
  table th, table td { border-color: #a9b9c1; }
  table th { background: #edf2f5; text-align: left; }
  footer { font-family: inherit; font-size: 0.54em; color: #435667; }
  section::after { color: #435667; font-size: 0.60em; }
---

<!-- _class: title -->
<!-- _paginate: false -->

# Reflexion với bộ nhớ ưu tiên ghi chú có bằng chứng kiểm thử

**Đánh giá ghép cặp trên HumanEval và HumanEval+**

Hệ thống thông minh · Báo cáo cuối kỳ

**Sinh viên** [Họ và tên] · **MSSV** [Mã sinh viên]

**Giảng viên** [Họ và tên] · **Lớp** [Lớp học phần]

---

## Câu hỏi nghiên cứu

Reflexion cho mô hình đọc lại ghi chú từ các lần thử trước để sửa mã. Khi ngữ cảnh có giới hạn, thứ tự chọn ghi chú có thể ảnh hưởng đến lời giải và chi phí.

> Với cùng mô hình và ngân sách bộ nhớ, cách ưu tiên theo bằng chứng kiểm thử có giữ được HumanEval+ Pass@1 với ít token hơn không?

- Đo **độ đúng** bằng test chuẩn trên lời giải cuối.
- Đo **chi phí** bằng token đầu vào và đầu ra do API báo.

---

<!-- _footer: "[1] Shinn và cộng sự, Reflexion, NeurIPS 2023, Mục 3 và 4.3." -->

## Vòng lặp Reflexion của bài gốc

**Đề bài → sinh test nội bộ → sinh mã → chạy test**

- **Còn lượt và có lỗi** → tự phản chiếu → lưu ghi chú → sửa và thử lại.
- **Đạt test hoặc hết lượt** → nộp một lời giải cuối cho bộ chấm chuẩn.
- Trọng số LLM cố định. Nhánh lập trình của bài gốc giữ một ghi chú gần nhất và sinh tối đa sáu test.

---

## Luồng của đồ án

**Chạy test → ghi chú gắn với test lỗi → chọn ghi chú → sửa mã → chạy lại cùng test**

1. Dùng test nội bộ thất bại đầu tiên làm mục tiêu cho ghi chú mới.
2. Đối chiếu kết quả từng test trước và sau lần sửa.
3. Ưu tiên ghi chú đã được đưa vào prompt nếu test mục tiêu chuyển **fail → pass** và mọi test từng đạt vẫn đạt.
4. Khi chật ngân sách, bỏ phần giải thích trước để giữ nguyên chỉ dẫn sửa.

---

## Một lượt cập nhật bộ nhớ

Ví dụ minh họa cho hàm đọc phần tử đầu của danh sách.

| Test nội bộ | Trước sửa | Sau sửa |
|---|---|---|
| Danh sách rỗng | Fail | Pass |
| Danh sách một phần tử | Pass | Pass |
| Danh sách nhiều phần tử | Pass | Pass |

> Ghi chú được ưu tiên. *Xử lý danh sách rỗng trước khi truy cập phần tử đầu.*

Nếu một test từng đạt bị lỗi, lượt sửa này không đủ điều kiện để nâng ưu tiên.

---

## Ba cấu hình so sánh

| Cấu hình | Cách chọn ghi chú |
|---|---|
| **Reflexion FIFO** | Giữ tối đa ba ghi chú gần nhất |
| **Smart Memory** | Xếp theo độ liên quan, mức độ lỗi và độ mới |
| **Smart Memory có bằng chứng** | Xếp theo bằng chứng trước, rồi dùng điểm Smart Memory |

Mỗi bài dùng chung **mô hình, test tự sinh và mã đầu tiên**. Tối đa **4 lượt**, **6 test nội bộ** và **3 ghi chú** mỗi bài.

---

## Chia dữ liệu và đo lường

- **32 bài phát triển**. Chọn 64 hoặc 128 token bộ nhớ ước tính, dùng FIFO làm mốc. Hai cấu hình Smart dùng chung mức đã chọn.
- **132 bài giữ lại**. Chạy ba cấu hình trên cùng ID, chia cố định với seed 42.
- **Chỉ số chính**. HumanEval+ Pass@1, dùng bản phát hành v0.1.10.
- **Chỉ số đối chiếu**. HumanEval Pass@1, token API trung bình mỗi bài và số bài được/mất trên từng cặp cấu hình.

---

## Kết quả kiểm chứng hiện có

| Kiểm chứng | Kết quả |
|---|---|
| Bộ kiểm thử dự án | **39/39** đạt |
| Báo cáo ba cấu hình và dấu vết trên web | Chạy qua với mô hình mô phỏng |
| Chấm lại lời giải tham chiếu bằng HumanEval+ | **163/164** đạt |
| Thực nghiệm trên tập giữ lại với LLM thật | Chưa có kết quả |

Lời giải tham chiếu HumanEval/160 gọi `eval()` và bị bộ lọc mã dừng trước khi chạy test.

---

## Cách đọc kết quả thực nghiệm

- **Bằng chứng trong bộ nhớ** đến từ test tự sinh. Bộ chấm chuẩn đo độ đúng của lời giải cuối.
- **Độ đúng và chi phí** cần đọc cùng nhau. Báo cáo chênh lệch theo điểm phần trăm và token trung bình.
- **So sánh theo cặp** chỉ ra bài nào được sửa đúng và bài nào bị sửa hỏng, kể cả khi hai tỷ lệ tổng bằng nhau.
- **Giới hạn hiện tại**. Chưa có số liệu từ LLM thật để kết luận về lợi ích.

---

## Tài liệu tham khảo

1. Shinn và cộng sự. [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366). NeurIPS, 2023.
2. Chen và cộng sự. [Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128). ICLR, 2024.
3. Liu và cộng sự. [Is Your Code Generated by ChatGPT Really Correct?](https://arxiv.org/abs/2305.01210). NeurIPS, 2023.
4. Zhang và cộng sự. [Agentic Context Engineering](https://arxiv.org/abs/2510.04618). ICLR, 2026.
5. Chen và cộng sự. [Revisit Self-Debugging with Self-Generated Tests](https://arxiv.org/abs/2501.12793). Bản tiền công bố, 2025.
