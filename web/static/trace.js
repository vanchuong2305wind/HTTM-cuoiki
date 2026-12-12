const stepElement = id => document.getElementById(id);

function describeStep(event, strategy) {
  const fields = [];
  const add = (tag, value, className = "") => {
    const el = document.createElement(tag);
    el.textContent = value;
    el.className = className;
    fields.push(el);
    return el;
  };
  const detail = (label, text) => {
    const el = add("details", "");
    const summary = document.createElement("summary");
    summary.textContent = label;
    const p = document.createElement("p");
    p.textContent = text;
    el.append(summary, p);
  };
  let title;
  switch (event.kind) {
    case "input":
      title = strategy === "programming" ? "Tiếp nhận đề bài" : "Tiếp nhận câu hỏi";
      add("p", event.question, "step-value");
      if (event.task_id) {
        add("small", event.task_id + " · " + event.memory_label);
        detail("Xem đề gốc tiếng Anh", event.context);
      } else if (strategy.startsWith("react")) add("p", "Kho tra cứu cục bộ gồm " + event.pages + " đoạn văn.");
      else if (event.search_web) add("p", "Pipeline sẽ tra web để tìm nguồn đối chiếu.");
      else if (event.context) detail("Mở tài liệu cấp cho tác nhân", event.context);
      else add("p", "Tác nhân trả lời bằng kiến thức của mô hình.");
      break;
    case "sources":
      title = "Tra web · Nguồn đã đọc";
      if (!event.sources.length) add("p", "Công cụ tra web chưa mở được nguồn phù hợp.");
      for (const source of event.sources) {
        const link = add("a", source.title);
        link.href = source.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        detail("Xem văn bản dùng để đối chiếu", source.text);
      }
      break;
    case "lookup":
      title = event.action === "Search" ? "ReAct · Tìm trang" : event.action === "Lookup" ? "ReAct · Tìm trong trang" : "ReAct · Phản hồi của môi trường";
      add("p", event.action + "[" + event.query + "]", "step-value");
      add("small", "Kết quả môi trường trả về");
      add("p", event.observation);
      break;
    case "answer":
      title = "Actor · Gửi câu trả lời";
      add("p", event.answer || "Tác nhân trả về đáp án rỗng.", "step-value");
      break;
    case "test_pack":
      title = "Sinh test nội bộ";
      if (event.tests.length) {
        add("p", "Giữ lại " + event.tests.length + " test hợp lệ để kiểm tra lời giải qua các lượt.");
        detail("Xem test đã sinh", event.tests.join("\n"));
      } else {
        add("p", "Chưa sinh được test nội bộ hợp lệ.");
      }
      break;
    case "solution":
      title = "Actor · Đưa ra lời giải";
      if (event.summary) add("p", event.summary, "step-value");
      detail("Xem mã do Groq sinh", event.code);
      break;
    case "test_grade":
      title = "Evaluator · Chạy test nội bộ";
      add("p", event.total ? event.passed + "/" + event.total + " test đạt" : "Chưa có test thực thi", "step-value");
      if (event.failures.length) {
        detail("Xem các test trượt", event.failures.map(test => test.test + "\n" + test.error).join("\n\n"));
      }
      if (!event.total && event.feedback) add("p", event.feedback);
      if (event.evidence?.length) {
        detail("Xem bằng chứng kiểm thử", event.evidence.map(item =>
          item.rule + "\n" + item.target_test + "\n" +
          (item.before ? "Đạt" : "Trượt") + " → " + (item.after ? "Đạt" : "Trượt") +
          " · Test hồi quy: " + item.regressions.length +
          " · " + (item.supported ? "Có bằng chứng" : "Chưa có bằng chứng")).join("\n\n"));
      }
      break;
    case "submission":
      title = "Chọn bản nộp";
      add("p", "Nộp mã từ lượt " + event.trial + ".", "step-value");
      add("p", event.scored ? "Chọn bản có điểm test nội bộ cao nhất. Nếu hòa, lấy lượt sớm hơn."
        : "Chưa có điểm test nội bộ theo từng ca. Hệ thống dùng bản cuối.");
      break;
    case "grade": {
      if (event.details.review) {
        title = event.details.has_context ? "Evaluator · Đối chiếu tài liệu" : "Evaluator · Tự rà soát câu trả lời";
        const verdicts = {
          accept: event.details.has_context ? "Mô hình đánh giá có căn cứ" : "Chưa thấy lỗi rõ ràng",
          insufficient: "Tài liệu thiếu thông tin",
          revise: "Cần sửa",
          uncertain: "Chưa đủ căn cứ để kết luận",
        };
        add("p", verdicts[event.details.review], "step-value");
        add("p", event.feedback);
        if (event.details.quote) {
          add("small", "Trích dẫn từ tài liệu đầu vào");
          add("blockquote", event.details.quote);
        }
        add("small", event.details.check === "integer_precision" ? "Kiểm tra bằng phản ví dụ số nguyên lớn."
          : "Nhận xét do mô hình đưa ra trong bước rà soát.");
        break;
      }
      title = "Evaluator · Chấm câu trả lời";
      add("span", event.passed ? "Đạt" : "Trượt", "status " + (event.passed ? "pass" : "fail"));
      add("p", "Đáp án tác nhân gửi · " + (event.answer || "(rỗng)"));
      add("p", "Đáp án chuẩn · " + event.details.gold_answer);
      add("p", "Exact Match " + Number(event.details.exact_match) + "  ·  F1 " +
        event.details.f1.toLocaleString("vi-VN", {minimumFractionDigits: 2, maximumFractionDigits: 2}), "step-value");
      add("small", "EM kiểm tra khớp chính xác sau chuẩn hóa. F1 đo mức trùng từ.");
      break;
    }
    case "reflection":
      title = "Reflector · Rút kinh nghiệm";
      if (event.summary) {
        add("p", event.summary, "step-value");
        detail("Xem ghi chú gốc của Groq", event.text);
      } else {
        add("p", event.text || "Mô hình trả về ghi chú rỗng.", "step-value");
      }
      break;
    case "memory":
      title = "Chuẩn bị thông tin cho lượt mới";
      if (strategy.includes("epm")) {
        add("p", "EPM chuyển lịch sử lượt trước vào lần trả lời này.");
        add("p", "Đáp án đã gửi ở lượt trước · " + event.previous_answer);
      }
      if (strategy.includes("reflexion") || strategy === "programming") {
        const memoryLabels = {fifo: "FIFO", smart: "Smart Memory", evidence: "Smart Memory có bằng chứng"};
        add("small", memoryLabels[event.memory_type] + " · Ghi chú thực sự đưa vào lượt này");
        if (event.summary) {
          add("p", event.summary, "step-value");
          detail("Xem ghi chú gốc được đưa vào mô hình", event.notes.join("\n\n"));
        } else {
          add("p", event.notes.join("\n\n") || "Bộ nhớ trả về 0 ghi chú.", "step-value");
        }
      }
      break;
    case "done": {
      title = "Kết thúc bài toán";
      if ("standard_passed" in event) {
        add("p", "HumanEval · " + (event.standard_passed ? "Đạt" : "Trượt"), "step-value");
        add("p", "HumanEval+ · " + (event.plus_passed === null ? "Chưa chấm" : event.plus_passed ? "Đạt" : "Trượt"));
        add("small", "Số lượt thử · " + event.count + (event.tokens === undefined ? "" : "   |   Tổng token · " + event.tokens));
        break;
      }
      const reasons = {passed: "Đáp án khớp đáp án chuẩn.", max_trials: "Đã dùng hết số lượt.",
        consecutive_failures: "Đã đạt giới hạn số lượt thử.", stagnation: "Câu trả lời và phản hồi lỗi lặp lại.",
        no_sources: "Bạn có thể thử đặt câu hỏi cụ thể hơn hoặc dán một nguồn vào Ngữ cảnh."};
      const reviewReason = event.review === "insufficient" ? "Tài liệu thiếu thông tin để trả lời." :
        event.reason === "passed" ? "Câu trả lời đã qua bước rà soát." : "Dừng ở giới hạn thử lại. Câu trả lời vẫn cần kiểm chứng.";
      add("p", event.answer || "Đáp án rỗng", "step-value");
      add("p", event.self_review ? reviewReason : reasons[event.reason] || event.reason);
      add("small", "Số lượt trả lời · " + event.count + (event.tokens === null ? "" : "   |   Tổng token · " + event.tokens));
      if (event.evidence) detail("Mở bằng chứng đối chiếu", event.evidence);
      break;
    }
    case "error":
      title = "Lượt chạy bị gián đoạn";
      add("p", event.message, "error");
      break;
    default:
      throw new Error("Không đọc được loại bước của pipeline.");
  }
  return {title, fields};
}

function createPipelinePlayer(onStart) {
  const steps = [];
  let index = 0;
  let terminal = false;
  let phase = "";
  const prev = stepElement("step-prev");
  const next = stepElement("step-next");
  function controls() {
    prev.disabled = index === 0;
    next.disabled = index === steps.length - 1;
    stepElement("step-status").textContent = steps.at(-1).kind === "error" ? steps.at(-1).message :
      !terminal ? phase || (next.disabled ? "Đang chờ đầu ra tiếp theo…" : "") : "";
    stepElement("step-position").textContent = "Bước " + (index + 1) + (terminal ? " / " + steps.length : "") +
      (steps[index].trial ? "   ·   Lượt " + steps[index].trial : "");
  }
  function render() {
    const event = steps[index];
    const {title, fields} = describeStep(event, steps[0].strategy);
    stepElement("step-title").textContent = title;
    stepElement("step-output").replaceChildren(...fields);
    controls();
  }
  prev.onclick = () => { if (index > 0) { index--; render(); } };
  next.onclick = () => { if (index + 1 < steps.length) { index++; render(); } };
  function receive(event) {
    if (!steps.length && event.kind !== "input") throw new Error(event.message || "Thiếu đầu vào của lượt chạy.");
    if (event.kind === "progress") {
      const labels = {
        test_pack: "Đang chờ Groq sinh test nội bộ",
        solution: "Đang chờ Groq sinh mã",
        test_grade: "Đang chạy test nội bộ",
        reflection: "Đang chờ Groq viết ghi chú sửa lỗi",
        standard: "Đang chấm HumanEval",
        plus: "Đang chấm HumanEval+",
      };
      phase = labels[event.phase] + (event.trial ? " · Lượt " + event.trial : "") + "…";
      controls();
      return;
    }
    steps.push(event);
    phase = "";
    terminal = event.kind === "done" || event.kind === "error";
    if (steps.length === 1) {
      stepElement("pipeline-origin").textContent = event.recorded ? "Phát lại lượt Groq đã lưu · " + event.model
        : event.offline ? "Mô phỏng · phản hồi soạn sẵn" : event.model;
      onStart(event);
      render();
    } else {
      controls();
    }
  }
  return {receive, hasSteps: () => steps.length > 0, isComplete: () => terminal};
}

async function playPipeline(url, payload, onStart, signal) {
  const response = await fetch(url, {method: "POST", signal,
    headers: {"Content-Type": "application/json", Accept: "application/x-ndjson"}, body: JSON.stringify(payload)});
  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.error || "Không khởi động được lượt chạy.");
  }
  const player = createPipelinePlayer(onStart);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) if (line.trim()) player.receive(JSON.parse(line));
    }
    if (buffer.trim()) player.receive(JSON.parse(buffer));
    if (!player.isComplete()) throw new Error("Kết nối ngắt trước khi pipeline hoàn tất.");
  } catch (error) {
    if (!player.hasSteps() || signal?.aborted) throw error;
    player.receive({kind: "error", message: error.message});
  } finally {
    reader.releaseLock();
  }
}

const recording = stepElement("recording");
if (recording) {
  const player = createPipelinePlayer(() => {});
  JSON.parse(recording.textContent).forEach(player.receive);
}
