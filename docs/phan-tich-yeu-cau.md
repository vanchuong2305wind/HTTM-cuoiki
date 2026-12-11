# Reflexion trên HumanEval

Đồ án cuối kỳ môn Hệ thống thông minh tái lập nhánh sinh mã Python của bài báo *Reflexion: Language Agents with Verbal Reinforcement Learning* của Shinn và cộng sự, NeurIPS 2023. Câu hỏi chính là **LLM có thể dùng bài học từ lần thử trước để sửa mã tốt hơn không, và việc đó tốn thêm bao nhiêu token?** Nhóm chạy vòng lặp qua API và giữ nguyên trọng số mô hình. [Bài báo gốc, mục 4.3](https://arxiv.org/pdf/2303.11366#page=7)

## 1. Base và Reflexion chạy như thế nào?

**Base** là mốc đối chứng. LLM nhận đề HumanEval, viết mã một lần rồi nộp mã đó để chấm. **Reflexion** bắt đầu từ cùng lời giải đầu tiên, tự sinh tối đa 6 test nội bộ và có thể sửa mã thêm tối đa hai lần. Cấu hình FIFO giữ một ghi chú phản chiếu gần nhất.

~~~mermaid
flowchart TD
    A["Đề bài Python"] --> B["LLM sinh lời giải đầu tiên"]
    B --> C["Base nộp bản đầu"]
    A --> D["Reflexion tự sinh tối đa 6 test"]
    B --> E["Chạy bộ test nội bộ trên mã hiện tại"]
    D --> E
    E --> F{"Qua toàn bộ test hoặc đủ 3 lượt?"}
    F -->|"Chưa"| G["LLM phân tích lỗi và viết ghi chú"]
    G --> H["LLM đọc đề, mã cũ, kết quả test và ghi chú rồi viết lại hàm"]
    H --> E
    F -->|"Rồi"| I["Chọn bản qua nhiều test nhất, đồng điểm giữ bản sớm hơn"]
    C --> J["Chấm bằng HumanEval và HumanEval+"]
    I --> J
~~~

Mỗi lần sửa, LLM nhận **đề bài, mã ở lượt trước, các test đạt và trượt, cùng ghi chú đã lưu nếu có**. Nó trả về cả hàm Python để chương trình chạy lại cùng bộ test. Nếu phản hồi sửa mã rỗng, chương trình dùng lại bản trước. [Prompt sửa mã](../src/programming/prompts.py#L41) · [Xử lý phản hồi rỗng](../src/programming/sandbox.py#L55)

## 2. Từ phản hồi test thành bài học dùng lại

Thông báo `AssertionError` chỉ cho biết một điều kiện kiểm thử đã thất bại. Bước **tự phản chiếu** yêu cầu LLM đọc đề, mã và kết quả chạy để ghi lại nguyên nhân có thể xảy ra cùng một chỉ dẫn cụ thể cho lần sửa sau. Ghi chú sau đó được đưa vào prompt của LLM. [Prompt tự phản chiếu](../src/programming/prompts.py#L75)

| Cách dùng bộ nhớ | Nội dung lưu và cách dùng |
| --- | --- |
| **Reflexion FIFO** | Lưu đoạn phản chiếu dưới dạng văn bản. Lượt chạy chính giữ một ghi chú gần nhất. |
| **Smart Memory** | Tách thành loại lỗi, nguyên nhân và quy tắc sửa. Gắn với test mục tiêu và xếp hạng theo độ liên quan, mức độ nghiêm trọng và độ mới. |
| **Smart Memory có bằng chứng** | Ưu tiên ghi chú đã xuất hiện trong prompt khi test mục tiêu chuyển từ trượt sang đạt và tất cả test từng đạt vẫn đạt. |

Ví dụ, một ghi chú có thể viết *“Đề chỉ lấy số lẻ. Giữ điều kiện `current % 2 == 1` trước khi thêm phần tử. Nếu test kỳ vọng có số chẵn, đối chiếu lại test với đề.”* Chỉ dẫn này nêu rõ điều kiện cần giữ khi sửa. Trong cơ chế có bằng chứng, **kết quả trước và sau trên test nội bộ** là tín hiệu để xếp hạng ghi chú. Nếu chính test đặt sai kỳ vọng, tín hiệu này vẫn có thể dẫn đến quyết định sai. [Cấu trúc ghi chú và cập nhật bằng chứng](../src/core/smart_memory.py#L63)

## 3. Điểm, ngưỡng dừng và cách chọn bản nộp

| Bộ test | Dùng khi nào? |
| --- | --- |
| **Test tự sinh** | Trong vòng sửa. LLM tự tạo từ đề bài. Hệ thống thực thi chúng để phản hồi lỗi và xếp hạng các bản mã. |
| **HumanEval** | Sau khi đã chọn bản nộp. Dùng test gốc của bộ HumanEval Python. |
| **HumanEval+** | Sau khi đã chọn cùng bản nộp. Dùng EvalPlus v0.1.10 để kiểm tra thêm các đầu vào. |

Với $m>0$ test nội bộ đã chạy, bản mã ở lượt $t$ có điểm

$$
s_t = \frac{\text{số test mà bản mã lượt }t\text{ vượt qua}}{m}.
$$

- **Dừng sớm** khi qua toàn bộ test nội bộ, tức $s_t=1$. Lượt chạy chính thử tối đa **3 lượt sinh mã**, tính cả lời giải đầu tiên.
- **Chọn bản nộp** có $s_t$ cao nhất trong các lượt đã chạy. Nếu bằng điểm, giữ bản xuất hiện sớm hơn. Khi hết lượt, bản nộp có thể đạt $4/6$. Khi thiếu kết quả test nội bộ cho mọi lượt, hệ thống dùng bản cuối.
- **Tùy chọn ngưỡng thấp hơn** là `--score-threshold`. Ví dụ, ngưỡng $0{,}8$ tương ứng ít nhất 5/6 test nếu có 6 test. Lượt chính dùng điều kiện qua toàn bộ test để dừng sớm.
- **Tính Pass@1** bằng số bài mà bản nộp vượt qua toàn bộ test của bộ chấm chuẩn chia cho số bài đã chấm. Mỗi bài có một bản nộp. Hai bộ chấm cho hai tỷ lệ riêng.

[Điểm nội bộ và logic chọn mã](../src/programming/agent.py#L72) · [Điều kiện dừng](../src/core/reflexion.py#L139) · [Bộ chấm HumanEval+](../src/programming/humanevalplus.py)

## 4. Ví dụ thật từ HumanEval/123

Đề yêu cầu trả về **các số lẻ trong dãy Collatz**, sắp xếp tăng dần. Trong lần chạy với GPT-OSS 20B ở mức `low`, mô hình sinh ra cùng 6 test và cùng 3 bản mã trước và sau khi nhóm đổi quy tắc chọn lời giải.

| Lượt | Mã thay đổi thế nào? | Test nội bộ |
| --- | --- | ---: |
| 1 | Chỉ thêm phần tử vào kết quả nếu nó là số lẻ. | 4/6 |
| 2 | Viết gọn cách tính phần tử kế tiếp, giữ điều kiện lọc lẻ. | 4/6 |
| 3 | Bỏ bước lọc lẻ. Với đầu vào 5, hàm trả cả số chẵn. | 2/6 |

Hai lượt tự phản chiếu trả ghi chú rỗng, nên các lượt sửa trong log này dựa vào đề, mã trước và phản hồi test. Hai test tự sinh đánh trượt cả lời giải tham chiếu. Một test cho đầu vào 1.000 còn kỳ vọng danh sách chứa 1.000, 500 và 250, dù đề chỉ lấy số lẻ.

**Cách cũ nộp lượt 3 và trượt cả hai bộ chấm. Cách mới giữ lượt 1 và qua cả HumanEval lẫn HumanEval+.** Đây là ví dụ về hiệu quả của bước chọn bản nộp. Ghi chú ở mục 2 là ví dụ minh họa cho bài học có thể rút ra từ ca lỗi này. [Log lần chạy](../results/runs/groq_gpt_oss20b_low_humaneval123_selection_941a427b/records.jsonl)

## 5. Nhóm đo được gì?

Mốc hiện có là **96/164 bài hoàn tất** với GPT-OSS 20B và `reasoning_effort=low`. Để đo riêng cách chọn bản nộp, hai hàng Reflexion dùng cùng các bản mã và cùng test nội bộ. Hàng Base chấm bản mã đầu tiên của từng bài trong cùng lượt chạy.

| Cách nộp mã | HumanEval | HumanEval+ | Token trung bình/bài |
| --- | ---: | ---: | ---: |
| Base, nộp bản đầu tiên | 93/96 · 96,9% | **87/96 · 90,6%** | 467,2 |
| Reflexion FIFO, nộp bản cuối | 93/96 · 96,9% | 83/96 · 86,5% | 2.603,1 |
| Reflexion FIFO, chọn theo điểm test nội bộ | **94/96 · 97,9%** | 84/96 · 87,5% | 2.603,1 |

**Quy tắc mới tăng ròng một bài đúng trên mỗi bộ chấm so với nộp lượt cuối**, với cùng lượng token. Trên HumanEval+, Base vẫn đúng nhiều hơn ba bài và dùng ít token hơn. Ở `HumanEval/74`, cách chọn mới ưu tiên bản đạt 5/6 test nội bộ, nhưng bản đó trượt bộ chấm chuẩn, trong khi bản cuối đạt 3/6 lại qua được. [Bảng đối chiếu 96 bài và từng ID](../results/runs/groq_gpt_oss20b_low_humaneval164_20261211_122345/comparison_partial.json)

Trên **log 30 bài trước đó**, chấm lại cùng các mã đã sinh đưa HumanEval từ **23/30 lên 28/30** và HumanEval+ từ **23/30 lên 26/30** khi đổi cách chọn bản. Lượt 30 bài dùng cấu hình sinh mã khác, nên đây là phép đo trên log cũ. Bảng 1 của bài báo báo cáo **80,1%** cho Base GPT-4 và **91,0%** cho Reflexion trên HumanEval Python. Khi đối chiếu với tác giả, cần ghi rõ mô hình và số bài của mỗi lần chạy. [Bảng chấm lại 30 bài](../results/runs/groq_gpt_oss20b_low_humaneval164_20261211_122345/comparison_replay_30.json) · [Bảng 1 của bài báo](https://arxiv.org/pdf/2303.11366#page=7)

**Đối chứng Smart Memory** đã có script riêng để chạy cùng ID, mô hình, test nội bộ và mã khởi tạo giữa FIFO, Smart Memory và Smart Memory có bằng chứng. Thiết kế dùng 32 bài phát triển để chọn ngân sách 64 hoặc 128 token bộ nhớ ước tính, rồi đo Pass@1 và token API mỗi bài trên 132 bài giữ lại. Kết quả thực nghiệm thật cho phép so sánh này còn thiếu. [Script so sánh bộ nhớ](../scripts/run_memory_experiment.py)

## 6. Mở mã và chạy thử

Sau khi cài các phụ thuộc và đặt `GROQ_API_KEY` trong môi trường, có thể chạy bài đầu tiên của HumanEval với lệnh sau.

~~~bash
python scripts/run_programming.py --benchmark humaneval --mode reflexion --profile groq_gpt_oss20b --limit 1 --out-dir results/runs/demo_gpt_oss20b_low
~~~

`records.jsonl` lưu test tự sinh, mã và điểm từng lượt, ghi chú, `selected_trial` và kết quả hai bộ chấm. `summary.json` lưu cấu hình mô hình, Pass@1 và token trung bình. [Hướng dẫn chạy trong README](../README.md) · [Hồ sơ mô hình](../configs/models.yaml)

## 7. Yêu cầu báo cáo cuối kỳ

- Nhóm tự triển khai và tái lập một phần hoặc toàn bộ thực nghiệm của bài đã đăng ký. Có thể điều chỉnh mô hình, dữ liệu và số lượt theo tài nguyên. Báo cáo nêu kết quả nhóm đo được, đối chiếu với bài gốc và giải thích khác biệt.
- Viết báo cáo theo **IMRaD** gồm Giới thiệu, Phương pháp, Kết quả và Thảo luận. Dùng mẫu Word môn học, phần chính **12–15 trang** và giữ **5–10 công thức quan trọng** trong phần Phương pháp. Phụ lục tối đa **20 trang**.
- Chuẩn bị báo cáo bản mềm và bản in, slide, cùng file `.txt` chứa link GitHub. Bản in nộp lúc thi, dài hơn 15 trang thì đóng bìa mềm, từ 15 trang trở xuống thì bấm góc. README ghi tên học phần, lớp học phần, đề tài, thành viên và GitHub ID. Repo có hướng dẫn chạy, dữ liệu hoặc cách lấy dữ liệu, và mã nguồn.
- Chuẩn bị thư mục mang STT hai chữ số. Theo thông báo môn học, nhóm chia sẻ GitHub cho giảng viên trong khung **07:00–17:00 ngày 13/12/2026** và hạn nộp sản phẩm là **20:00 cùng ngày**. Buổi thi có **10 phút thuyết trình và 5 phút demo, hỏi đáp**. Mỗi thành viên trình bày được phần việc mình phụ trách.
