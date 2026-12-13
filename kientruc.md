# Kiến trúc đồ án Reflexion

Đồ án cho LLM giải bài Python, xem lại kết quả kiểm thử và thử sửa lời giải. Điều hệ thống học được sau một lượt là **ghi chú bằng văn bản**. Lượt sau đọc ghi chú trong prompt và tiếp tục dùng cùng mô hình với trọng số cố định. Phần mở rộng của nhóm là **lưu ghi chú có cấu trúc, ưu tiên ghi chú dựa trên kết quả kiểm thử và chọn bản mã để nộp**.

## 1. Nhìn toàn bộ hệ thống trước

~~~mermaid
flowchart TD
    Input["Đầu vào của một lượt chạy"] --> Kind{"Bạn đưa vào gì?"}
    Kind -->|"Đặc tả hàm Python"| Prog["Nhánh lập trình"]
    Kind -->|"Câu hỏi tự nhập hoặc đề HotPotQA"| QA["Nhánh hỏi đáp"]
    Prog --> Code["Sinh mã, chạy test nội bộ, sửa và chọn mã"]
    QA --> Answer["Đọc ngữ cảnh hoặc tra cứu, trả lời và đối chiếu"]
    Code --> Grade["Bộ chấm chuẩn chạy trên bản mã đã chọn"]
    Grade --> Log["Ghi lời giải, kết quả kiểm tra, số lượt và token"]
    Answer --> Log
~~~

Trong cả hai nhánh, **lượt 2 vẫn xử lý đúng bài hoặc câu hỏi ở lượt 1**. Lượt sau có thêm thông tin từ lần thử trước. Phần thông tin đó đi vào prompt dưới dạng văn bản, còn trọng số LLM giữ nguyên. Một bài mới bắt đầu với bộ nhớ mới trong cấu hình thực nghiệm chính. [Vòng lặp dùng chung](src/core/reflexion.py#L87)

## 2. Pipeline lập trình từ đề đến điểm cuối

**Giới hạn theo cấu hình.** Thực nghiệm FIFO trên 96 bài HumanEval trong báo cáo dùng tối đa **3 lượt**. [Demo HumanEval](web/app.py#L367) và [thí nghiệm đối chứng bộ nhớ](scripts/run_memory_experiment.py#L43) dùng tối đa **4 lượt**. Chỉ chế độ `evidence` đối chiếu từng test trước và sau từ lượt 2 để cập nhật bằng chứng cho ghi chú. Mỗi giới hạn đều tính cả lượt sinh mã đầu tiên.

~~~mermaid
flowchart TD
    P["Đề Python và tên hàm cần viết"] --> M{"Chạy Base hay Reflexion?"}
    M -->|"Base"| B["Gọi LLM một lần, lấy mã đầu"]
    M -->|"Reflexion"| T["Gọi LLM sinh test từ đề"]
    T --> F["Lọc cú pháp và giữ tối đa 6 test nội bộ"]
    F --> C["Gọi LLM sinh mã lần đầu từ đề"]
    C --> E["Chạy bản mã hiện tại trên bộ test nội bộ"]
    E --> S["Lưu danh sách test đạt và trượt, lỗi chạy và điểm của bản mã"]
    S --> D{"Đạt hết test hoặc đã hết lượt?"}
    D -->|"Còn lượt và có lỗi"| R["LLM đọc đề, mã hiện tại và phản hồi rồi viết bài học"]
    R --> K["Bộ nhớ lưu bài học và chọn ghi chú cho lượt sau"]
    K --> U["LLM đọc cùng đề, mã trước, phản hồi và ghi chú rồi viết bản sửa"]
    U --> E
    D -->|"Dừng"| X["Chọn bản có điểm test nội bộ cao nhất, hòa thì giữ bản sớm hơn"]
    X --> G["Chấm lời giải được chọn bằng HumanEval và HumanEval+"]
    B --> G
~~~

### Đầu vào và đầu ra của từng bước

| Bước | Nhận gì? | Hệ thống làm gì và trả ra gì? |
| --- | --- | --- |
| **1. Đọc đề** | Mô tả hàm và tên hàm cần viết | Chuyển phần đặc tả cho LLM. Bộ chấm chuẩn giữ riêng test và lời giải tham chiếu dùng để chấm. |
| **2. Sinh test nội bộ** | Đề và tên hàm | LLM tự đề xuất đầu vào và kết quả kỳ vọng. Bộ lọc giữ các câu kiểm thử hợp lệ về cấu trúc và cú pháp. Một bộ test được giữ cố định trong các lượt sửa của bài đó. |
| **3. Sinh mã lần đầu** | Cùng đề bài ở hai nhánh | LLM viết hàm. Phép đối chứng ghi lại chính bản mã đầu của Reflexion để đánh giá Base trên cùng điểm xuất phát. |
| **4. Chạy và chấm nội bộ** | Bản mã hiện tại và test đã sinh | Chương trình chạy các test và ghi từng test đạt hay trượt, lỗi thực thi nếu có, cùng tỷ lệ test đạt. |
| **5. Rút ra và lưu bài học** | Đề, mã, phản hồi test và ghi chú đã có | Nếu còn lượt sửa, LLM phân tích nguyên nhân khả dĩ và đưa ra một quy tắc cụ thể cho lần sau. |
| **6. Viết bản sửa** | Cùng đề, mã trước, phản hồi test và ghi chú được chọn | LLM viết lại hàm. Nếu phản hồi sửa mã rỗng, hệ thống giữ mã trước. Bản mã dùng ở lượt này được chạy trên cùng bộ test nội bộ. |
| **7. Chọn mã và chấm cuối** | Các bản mã cùng điểm nội bộ của chúng | Chọn bản mã để nộp trước. Sau đó HumanEval và HumanEval+ chấm cùng bản nộp để tính hai tỷ lệ Pass@1. |

**Cái gì báo rằng có vấn đề?** Evaluator thấy hành vi của mã không khớp điều kiện trong test. Ví dụ, mã từ chối đặt phòng trong khi test kỳ vọng cho đặt. LLM đọc thông tin đó để phân tích nguyên nhân. Nếu kỳ vọng của test tự sinh sai, phản hồi có thể khiến LLM sửa hỏng mã. Bộ lọc test hiện tại kiểm tra cú pháp và cấu trúc, còn xác minh ý nghĩa của kỳ vọng từ đặc tả là bước đề xuất thêm.

Lượt FIFO có số liệu dùng tối đa **3 lượt sinh mã**, gồm bản đầu và tối đa hai bản sửa. Khi qua toàn bộ test nội bộ, hệ thống dừng sớm. Khi hết lượt, nó chọn bản có điểm nội bộ cao nhất đã thấy. Base lấy ngay bản đầu để chấm. [Sinh test và chọn mã](src/programming/agent.py#L175) · [Chạy test nội bộ](src/programming/sandbox.py#L143) · [Điều kiện dừng](src/core/reflexion.py#L139)

### Ví dụ ngoài dữ liệu về ca đặt phòng 09:00–10:00

~~~text
08:00              09:00              10:00
|--- Ca đã đặt -----|--- Ca của bạn ----|
~~~

Quy định cho phép ca mới bắt đầu đúng lúc ca trước kết thúc. Vì vậy, **ca của bạn phải được chấp nhận**. Đây là kỳ vọng của test, suy ra trực tiếp từ quy định đặt phòng.

1. **Lần 1.** Giả sử mã tự sinh từ chối ca mới vì coi mốc 09:00 chung là trùng lịch. Base đưa bản này đi chấm. Với Reflexion, chương trình chạy test và ghi nhận ca tiếp giáp bị từ chối sai.
2. **Rút bài học.** LLM đọc đề và test trượt rồi ghi *“Khi ca mới bắt đầu đúng lúc ca cũ kết thúc, cả hai được phép tiếp giáp.”* Đây là quy tắc có thể áp dụng với các mốc giờ khác.
3. **Lần 2.** LLM giải lại cùng đề với ghi chú này. Mã sửa chấp nhận ca 09:00–10:00. Chạy lại ca 08:30–09:30 để kiểm tra rằng hệ thống vẫn từ chối ca thực sự trùng.
4. **Chọn mã.** Nếu trong ví dụ chỉ dùng hai test trên, bản đầu đạt 1/2 còn bản sửa đạt 2/2. Chọn bản sửa và đem đi chấm thêm trên các ca khác đã chuẩn bị riêng.

Đây là ví dụ minh họa để đọc luồng. Với một đề tự thiết kế, quy định đặt phòng là căn cứ để người viết test xác nhận kết quả kỳ vọng.

### So sánh với pipeline hỏi đáp Reflexion

Với câu hỏi tự nhập trên trang chính, người dùng chỉ cần nhập câu hỏi. Hệ thống tra web một lần nếu thiếu ngữ cảnh, rồi dùng lại tài liệu đó trong các lượt sửa. Với HotPotQA, tập dữ liệu đã cung cấp đáp án cho bộ chấm. [Mục 7](#7-pipeline-hỏi-đáp-và-tra-cứu-tài-liệu) mô tả chi tiết cách CoT và ReAct tìm thông tin.

~~~mermaid
flowchart TD
    A{"Nguồn câu hỏi?"} -->|Tự nhập| B{"Có ngữ cảnh?"}
    B -->|Có| C["Dùng tài liệu đã nhập"]
    B -->|Không| D["Tự động tra web"]
    D -->|Có nguồn| C1["Ghép các đoạn trích làm ngữ cảnh"]
    D -->|Không có nguồn| X["Dừng trước lượt 1 và báo chưa tìm được nguồn"]
    A -->|HotPotQA| E["CoT đọc đề hoặc ReAct tra cứu từng bước"]
    C --> F["Actor trả lời câu hỏi"]
    C1 --> F
    E --> F
    F --> G{"Có đáp án chuẩn?"}
    G -->|Có| H["Evaluator tính Exact Match và F1"]
    H -->|EM = 1| K["Trả câu trả lời đã khớp"]
    H -->|EM = 0| M{"Còn lượt và chưa chạm ngưỡng dừng?"}
    G -->|Không| I["Reviewer đối chiếu câu trả lời với tài liệu"]
    I -->|accept| J["Trả câu trả lời có căn cứ"]
    I -->|insufficient| L["Báo tài liệu chưa đủ thông tin"]
    I -->|revise hoặc uncertain| M
    M -->|Có| N["Reflector phân tích lỗi và viết ghi chú"]
    N --> O["Bộ nhớ chọn ghi chú cho lượt tiếp theo"]
    O --> P["Actor đọc lại cùng câu hỏi và ghi chú, tra cứu lại nếu dùng ReAct"]
    P --> F
    M -->|Không| Q["Có đáp án chuẩn thì trả bản cuối kèm điểm, nếu không thì báo chưa đủ căn cứ"]
~~~

**Hỏi đáp tự nhập** có tối đa **3 lượt** gồm một lần trả lời và hai lần sửa. `accept` cần trích dẫn kiểm chứng được trong ngữ cảnh. `insufficient` là kết luận thiếu dữ kiện, không phải xác nhận một đáp án đúng. Nếu sau lượt cuối vẫn cần sửa hoặc chưa xác minh được, giao diện báo “Chưa có câu trả lời đủ căn cứ.” [Luồng hiển thị từng bước](web/app.py#L173) · [Bộ rà soát](src/reasoning/review.py)

**HotPotQA với Reflexion** dừng khi EM bằng 1, khi sai 3 lượt liên tiếp hoặc khi hết số lượt cấu hình, tùy điều kiện nào đến trước. F1 đo mức trùng từ. Hệ thống trả câu trả lời ở lượt cuối và ghi F1 cao nhất để phân tích, không chọn lại câu có F1 cao nhất. [Cấu hình HotPotQA](web/app.py#L707) · [Kết quả từng lượt](src/reasoning/agent.py#L278)

## 3. Các thành phần trong code

| Thành phần | Trách nhiệm |
| --- | --- |
| [CLI](scripts/run_programming.py) và [web](web/app.py) | Nhận bài, cấu hình mô hình và cách chạy. Gọi runner và trả kết quả. |
| [Client LLM](src/llm/client.py) | Gửi prompt đến API theo [cấu hình mô hình](configs/models.yaml). Ghi số token và dùng cache để tái sử dụng phản hồi cùng cấu hình. |
| [Actor](src/programming/agent.py#L21) | Sinh mã lần đầu từ đề. Khi sửa, đọc thêm mã trước, phản hồi test và ghi chú. |
| [Evaluator](src/programming/agent.py#L67) | Chạy các test nội bộ trên bản mã hiện tại và ghi trạng thái đạt hoặc trượt của từng test. |
| [Self-Reflection](src/programming/agent.py#L89) | Yêu cầu LLM phân tích nguyên nhân có thể xảy ra và đề xuất quy tắc sửa để dùng lại. |
| [Runner](src/core/reflexion.py#L45) và [bộ nhớ](src/core/smart_memory.py#L63) | Điều phối các lượt, cập nhật bộ nhớ, chọn ghi chú đưa vào prompt và quyết định khi nào dừng. |
| [Bộ chấm HumanEval](src/programming/sandbox.py#L182) và [HumanEval+](src/programming/humanevalplus.py#L48) | Chấm lời giải đã được chọn. Kết quả dùng để tính Pass@1. |

## 4. Cách biến lỗi thành bài học dùng lại

~~~mermaid
flowchart TD
    Failure["Test nội bộ trượt và vẫn còn lượt"] --> Note["LLM viết loại lỗi, nguyên nhân và quy tắc sửa"]
    Note --> Store["Gắn ghi chú với test mục tiêu và lưu"]
    Store --> Rank["Xếp hạng ghi chú, chọn phần vừa ngân sách"]
    Rank --> Fix["Đưa ghi chú đã chọn vào prompt sửa mã"]
    Fix --> Run["Chạy lại cùng bộ test"]
    Run --> Evidence{"Test mục tiêu chuyển từ trượt sang đạt và mọi test từng đạt vẫn đạt?"}
    Evidence -->|"Có"| Prefer["Chế độ có bằng chứng ưu tiên ghi chú này ở lần truy xuất sau"]
    Evidence -->|"Chưa"| Track["Giữ kết quả đối chiếu. Bỏ trạng thái có bằng chứng nếu test mục tiêu trượt"]
~~~

1. **Ghi nhận lỗi.** Evaluator trả kết quả từng test và thông báo lỗi từ quá trình chạy.
2. **Viết bài học.** Với Smart Memory, LLM được yêu cầu trả ba trường là loại lỗi (`ErrorType`), nguyên nhân (`Cause`) và quy tắc sửa (`Rule`). Hệ thống gắn ghi chú với test nội bộ trượt đầu tiên để theo dõi.
3. **Chọn ghi chú để tái sử dụng.** Smart Memory xếp hạng theo công thức $P=0{,}45R+0{,}30S+0{,}25D$, trong đó $R$ là độ liên quan với bài và phản hồi hiện tại, $S$ là mức nghiêm trọng của lỗi, còn $D$ là độ mới của ghi chú. Các hệ số là mặc định trong code. Khi chật ngân sách bộ nhớ, hệ thống có thể bỏ phần giải thích và giữ quy tắc.
4. **Cập nhật bằng chứng sau lần sửa.** Trong chế độ Smart Memory có bằng chứng, ghi chú đã xuất hiện trong prompt được tăng ưu tiên nếu **test mục tiêu chuyển từ trượt sang đạt** và **mọi test từng đạt vẫn đạt**. Điều kiện này dùng các test nội bộ của bài hiện tại.

| Cấu hình | Cách lưu và chọn bài học |
| --- | --- |
| **FIFO** | Lưu nguyên văn ghi chú và dùng ghi chú gần nhất theo sức chứa. |
| **Smart Memory** | Lưu ghi chú có cấu trúc và chọn phần phù hợp đưa vào prompt theo ngân sách bộ nhớ. |
| **Smart Memory có bằng chứng** | Ưu tiên ghi chú có bằng chứng kiểm thử trước, rồi dùng điểm xếp hạng của Smart Memory. |

[Prompt phản chiếu có cấu trúc](src/programming/prompts.py#L96) · [Cấu trúc ghi chú](src/core/smart_memory.py#L63) · [Cập nhật bằng chứng và truy xuất](src/core/smart_memory.py#L188)

## 5. Test nào dùng để sửa, test nào dùng để chấm?

| Bộ test | Vai trò |
| --- | --- |
| **Test nội bộ do LLM sinh** | Chạy trong vòng sửa. Cung cấp phản hồi và điểm để chọn mã. Test tự sinh có thể đặt sai kết quả kỳ vọng. |
| **HumanEval** | Chấm bản nộp bằng test gốc sau khi đã chọn mã. Đây là chỉ số dùng để đối chiếu với bài báo. |
| **HumanEval+** | Chấm cùng bản nộp bằng bộ kiểm thử mở rộng, dựa trên bản phát hành EvalPlus v0.1.10. |

Khi chạy được $m>0$ test nội bộ, điểm của bản mã ở lượt $t$ là

$$
s_t = \frac{\text{số test nội bộ đạt ở lượt }t}{m}.
$$

**Dừng sớm** khi qua toàn bộ test nội bộ, tức $s_t=1$. Nếu chưa qua hết test, vòng sửa kết thúc khi hết số lượt. Hệ thống nộp bản có điểm cao nhất trong các bản đã được kiểm thử. Nếu bằng điểm, giữ bản xuất hiện sớm hơn. Nếu mọi lượt đều thiếu kết quả test nội bộ, nộp bản cuối. Sau khi chọn, mỗi bộ chấm chuẩn quyết định bài đó đạt hay trượt. **Pass@1** là số bài có bản nộp đạt chia cho tổng số bài đã chấm. [Tính điểm và chọn bản nộp](src/programming/agent.py#L67) · [Điều kiện dừng](src/core/reflexion.py#L139)

## 6. Ví dụ thật từ HumanEval/123

Đề yêu cầu lấy **các số lẻ** trong dãy Collatz. Lần chạy với GPT-OSS 20B ở mức `low` có ba bản mã.

| Lượt | Mã làm gì? | Test nội bộ đạt |
| --- | --- | ---: |
| 1 | Giữ điều kiện `current % 2 == 1` trước khi thêm phần tử. | 4/6 |
| 2 | Viết gọn bước tính số tiếp theo, giữ điều kiện lọc lẻ. | 4/6 |
| 3 | Bỏ điều kiện lọc lẻ. Với đầu vào 5, kết quả chứa cả số chẵn. | 2/6 |

Một test tự sinh kỳ vọng đầu ra cho đầu vào 1.000 chứa cả 1.000, 500 và 250. Bài học có thể ghi lại cho lượt sau là **giữ điều kiện lọc số lẻ và kiểm tra lại kỳ vọng nếu test đòi kết quả chứa số chẵn**. Đây là ví dụ minh họa cho nội dung ghi chú, còn lần chạy thật lưu hai ghi chú rỗng.

Cách nộp cũ lấy lượt 3 và trượt cả hai bộ chấm. Cách mới lấy lượt 1 vì đứng đầu theo điểm và xuất hiện sớm hơn bản đồng điểm. Lượt 1 **qua cả HumanEval và HumanEval+**. [Log ba lượt](results/runs/groq_gpt_oss20b_low_humaneval123_selection_941a427b/records.jsonl)

## 7. Pipeline hỏi đáp và tra cứu tài liệu

Sơ đồ dưới đây dành cho **HotPotQA có đáp án chuẩn**. Luồng tự nhập trên trang chính nằm ngay sau phần lập trình ở mục 2.

Nhánh hỏi đáp dùng chung vòng **trả lời → đánh giá → ghi chú → thử lại**. Bên trong mỗi lần trả lời, chế độ ReAct có thể tìm và đọc tài liệu qua nhiều bước. Một lượt trả lời có thể dùng nhiều lần tra cứu, còn lượt sau là lần trả lời lại **cùng câu hỏi**.

~~~mermaid
flowchart TD
    Q["Câu hỏi"] --> A{"Chọn cách trả lời"}
    A -->|"CoT"| C["LLM đọc câu hỏi, ngữ cảnh nếu được cấp và ghi chú nếu có"]
    A -->|"ReAct"| R["LLM đọc câu hỏi và chọn thao tác"]
    R -->|"Search"| S["Tìm đoạn văn cục bộ hoặc gọi API Wikipedia"]
    R -->|"Lookup"| L["Tìm từ khóa trên trang đã mở"]
    S --> O["Đưa đoạn văn tìm được về cho LLM"]
    L --> O
    O --> R
    R -->|"Finish hoặc hết số bước"| F["Kết thúc lượt trả lời"]
    C --> F
    F --> E["So với đáp án chuẩn đã có, ghi Exact Match và F1"]
    E --> D{"Đúng hoặc đã chạm giới hạn dừng?"}
    D -->|"Sai và còn lượt với Reflexion"| N["Xem lại câu hỏi và dấu vết tra cứu, viết ghi chú"]
    N --> A
    D -->|"Sai và còn lượt ở chế độ thường"| A
    D -->|"Dừng"| G["Trả kết quả và nhật ký"]
~~~

| Cần phân biệt | Cách dự án xử lý |
| --- | --- |
| **Nguồn để tìm thông tin** | ReAct dùng `Search` để tìm trang hoặc đoạn văn, rồi dùng `Lookup` để đọc chỗ chứa từ khóa. Mặc định tra các đoạn văn cục bộ. Chế độ `wikipedia` gọi API Wikipedia và có thể quay về dữ liệu cục bộ khi yêu cầu mạng lỗi. |
| **Đáp án để tính điểm** | HotPotQA có đáp án chuẩn trong dữ liệu. Nếu tự tạo đề trong chế độ chấm HotPotQA, cần cung cấp đáp án để tính EM và Token F1. Trang hỏi đáp tự nhập có thể chạy mà không cần đáp án chuẩn. |
| **Bài học cho lượt tiếp theo** | Nếu câu trả lời trượt và còn lượt ở chế độ Reflexion, LLM xem lại câu hỏi và dấu vết trả lời để ghi cách tìm hoặc đọc dữ liệu tốt hơn. Lượt sau tiếp tục trả lời cùng câu hỏi. |

[Actor và bộ chấm hỏi đáp](src/reasoning/agent.py#L15) · [Thao tác tra Wikipedia](src/reasoning/wiki_env.py#L116) · [Đầu vào cho câu hỏi tự nhập](web/app.py#L542)

### Ví dụ với câu World Cup 2022

**Câu hỏi** là *“Đội nào vô địch World Cup nam năm 2022?”*. ReAct có thể tìm bài về giải năm 2022 rồi đọc đoạn nói về nhà vô địch. Nếu lượt đầu trả **Pháp** và người dùng đã nhập **Argentina** làm đáp án chuẩn, bộ chấm cho trượt. Ghi chú cho lượt sau có thể là *“Đọc mục xếp hạng cuối cùng để xác định đội vô địch. Một đội đá chung kết có thể là á quân.”* Nguồn chính thức của FIFA xác nhận **Argentina**. [Trang kết quả FIFA](https://www.fifa.com/en/tournaments/mens/worldcup/qatar2022)

Với cùng câu hỏi trên trang chính, nếu để trống ngữ cảnh và không cung cấp đáp án, hệ thống tra web rồi rà soát câu trả lời theo các đoạn tìm được. Trạng thái được chấp nhận chỉ cho biết câu trả lời đã qua rà soát theo nguồn, không tương đương với EM bằng 1.

## 8. Phần đã đo và phần cần đối chứng

Lượt thật hiện có **96/164 bài** với GPT-OSS 20B ở mức `low`. Hai hàng Reflexion dưới đây được chấm trên cùng các bản mã đã sinh. Cột token gồm cả đầu vào và đầu ra API.

| Cách nộp | HumanEval | HumanEval+ | Token trung bình/bài |
| --- | ---: | ---: | ---: |
| Base, nộp bản đầu | 93/96 · 96,9% | **87/96 · 90,6%** | 467,2 |
| Reflexion FIFO, nộp bản cuối | 93/96 · 96,9% | 83/96 · 86,5% | 2.603,1 |
| Reflexion FIFO, chọn bằng điểm test nội bộ | **94/96 · 97,9%** | 84/96 · 87,5% | 2.603,1 |

Cách chọn mới tăng ròng **một bài đúng trên mỗi bộ chấm** so với nộp lượt cuối. Trên HumanEval+, Base vẫn dẫn **ba bài**. Bảng này đo tác động của **cách chọn bản mã** trong FIFO. Để kết luận **cách lưu và dùng lại bài học** có hiệu quả đến đâu, repo có thí nghiệm ghép cặp riêng cho FIFO, Smart Memory và Smart Memory có bằng chứng. Thí nghiệm đó đã có code và còn thiếu kết quả chạy thật. [Bảng đối chiếu từng bài](results/runs/groq_gpt_oss20b_low_humaneval164_20261211_122345/comparison_partial.json) · [Script đối chứng bộ nhớ](scripts/run_memory_experiment.py)

### Thí nghiệm bộ nhớ sẽ được chấm thế nào?

1. **Chọn ngân sách trên 32 bài phát triển.** So FIFO với Smart Memory ở mức 64 và 128 token bộ nhớ ước tính. Trong các mức có số bài đúng HumanEval+ ít nhất bằng FIFO, chọn mức dùng ít token API trung bình hơn. Nếu cả hai mức đều thấp hơn FIFO, ưu tiên số bài đúng cao hơn rồi mới so token.
2. **Đo trên 132 bài giữ lại.** Chạy FIFO, Smart Memory và Smart Memory có bằng chứng. Với từng ID, ba nhánh dùng cùng mô hình, test nội bộ, mã khởi tạo và giới hạn lượt. Hai nhánh Smart dùng chung mức ngân sách đã chọn.
3. **So cả chất lượng và tài nguyên.** Báo HumanEval Pass@1, HumanEval+ Pass@1 và số token đầu vào cộng đầu ra trung bình mỗi bài. Đếm số bài chuyển từ sai sang đúng và số bài chuyển theo chiều ngược lại để giải thích chênh lệch.

Ngân sách 64 hoặc 128 token áp dụng cho **phần ghi chú đưa vào prompt**. Token API mỗi bài được cộng qua tất cả các lần gọi mô hình. [Cách chọn ngân sách](scripts/run_memory_experiment.py#L69) · [Giao thức đánh giá](scripts/run_memory_experiment.py#L95)

## 9. Chạy thử và đọc log

Sau khi cài phụ thuộc và thiết lập biến môi trường `GROQ_API_KEY`, lệnh này chạy bài đầu tiên trong tập HumanEval.

~~~bash
python scripts/run_programming.py --benchmark humaneval --mode reflexion --profile groq_gpt_oss20b --limit 1 --out-dir results/runs/demo_gpt_oss20b_low
~~~

Mỗi dòng trong `records.jsonl` chứa test tự sinh, các bản mã, điểm từng lượt, ghi chú và trường `selected_trial` chỉ lượt được chọn, đánh số từ 0. Tệp `summary.json` ghi cấu hình mô hình, Pass@1 và token trung bình. [Hướng dẫn cài đặt](README.md#2-cài-đặt-môi-trường) · [Yêu cầu và phạm vi đồ án](docs/phan-tich-yeu-cau.md)
