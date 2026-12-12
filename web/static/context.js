const byId = id => document.getElementById(id);
const samples = JSON.parse(byId("context-samples").textContent);
const choices = [...byId("sample-picker").querySelectorAll("button")];
const form = byId("context-form");
const output = byId("output");
const fields = ["document", "question", "reference"].map(byId);
let selected = choices[0].dataset.sample;
let editing = false;
let busy = false;
let customDraft = ["", "", ""];

function node(tag, text, className) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

function showPrompt(id, edit = !id) {
  if (!selected && editing) customDraft = fields.map(field => field.value);
  selected = id;
  editing = edit;
  const sample = samples[id];
  for (const button of choices) button.setAttribute("aria-pressed", String(button.dataset.sample === id));
  byId("run-error").hidden = true;
  byId("run-status").textContent = "";
  byId("preview").hidden = edit;
  byId("editor").hidden = !edit;
  byId("edit-sample").hidden = edit;
  fields.forEach((field, index) => {
    field.disabled = !edit;
    field.value = sample ? [sample.context, sample.question, sample.answer][index] : customDraft[index];
  });
  if (sample && !edit) {
    byId("sample-question").textContent = sample.question;
    byId("sample-document").textContent = sample.context;
    byId("sample-reference").textContent = sample.answer;
    byId("source-name").textContent = sample.source;
    const link = byId("source-link");
    link.hidden = !sample.source_url;
    if (sample.source_url) link.href = sample.source_url;
    else link.removeAttribute("href");
  }
  byId("mode-info").textContent = edit ? "LLM thật · Groq GPT-OSS 20B" : "Mô phỏng · phản hồi soạn sẵn";
  byId("run-button").textContent = edit ? "Gửi câu hỏi →" : "Chạy mô phỏng →";
}

function trialRow(trial, index, trials) {
  const row = document.createElement("li");
  const header = node("div", "", "trial-heading");
  header.append(node("h3", "Lượt " + (index + 1)));
  const verdict = trial.passed === null ? "Chưa chấm" : (trial.passed ? "Đạt" : "Trượt");
  header.append(node("span", verdict, "status " + (trial.passed ? "pass" : (trial.passed === false ? "fail" : ""))));
  row.append(header, node("p", trial.answer || "Phản hồi rỗng", "answer"));
  if (trial.passed !== null) {
    const f1 = trial.f1.toLocaleString("vi-VN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
    row.append(node("small", "Exact Match " + Number(trial.exact_match) + "  ·  F1 " + f1));
  }
  if (trial.memory_used.length) {
    const memory = document.createElement("details");
    memory.append(node("summary", "Xem ghi chú lượt này đã nhận"), node("p", trial.memory_used.join("\n\n")));
    row.append(memory);
  }
  if (trial.reflection) {
    const note = node("aside", "", "reflection");
    const usedNext = trials[index + 1]?.memory_used.includes(trial.reflection);
    note.append(node("strong", usedNext ? "Ghi chú chuyển sang lượt " + (index + 2) : "Ghi chú sau lượt trả lời"), node("p", trial.reflection));
    row.append(note);
  }
  return row;
}

function showResult(data) {
  byId("output-title").textContent = editing ? fields[1].value.trim() : samples[selected].question;
  byId("run-mode").textContent = data.offline_mock ? "Kết quả mô phỏng" : data.model;
  byId("comparison").textContent = data.reference ? "Đáp án chuẩn · " + data.reference : "Chưa có đáp án chuẩn để chấm.";
  byId("trace").replaceChildren(...data.trials.map(trialRow));
  byId("evidence").hidden = !data.evidence;
  byId("evidence").open = false;
  byId("evidence-text").textContent = data.evidence;
  form.hidden = true;
  output.hidden = false;
  byId("output-title").focus();
}

choices.forEach(button => button.addEventListener("click", () => showPrompt(button.dataset.sample)));
byId("edit-sample").addEventListener("click", () => {
  showPrompt(selected, true);
  fields[0].focus();
});
byId("back").addEventListener("click", () => {
  output.hidden = true;
  form.hidden = false;
  byId("run-button").focus();
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) return;
  const payload = editing ? {
    context: fields[0].value.trim(), question: fields[1].value.trim(), answer: fields[2].value.trim(),
    profile: "groq_gpt_oss20b", api_key: byId("groq-key").value.trim(),
  } : {sample_id: selected};
  busy = true;
  byId("controls").disabled = true;
  byId("run-error").hidden = true;
  const button = byId("run-button");
  const label = button.textContent;
  button.textContent = "Đang chạy…";
  byId("run-status").textContent = "Đang xử lý câu hỏi.";
  try {
    const response = await fetch("/api/context-demo", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Không chạy được câu hỏi.");
    showResult(data);
  } catch (error) {
    byId("run-error").textContent = error.message;
    byId("run-error").hidden = false;
  } finally {
    busy = false;
    byId("controls").disabled = false;
    button.textContent = label;
    byId("run-status").textContent = "";
  }
});
showPrompt(selected);
