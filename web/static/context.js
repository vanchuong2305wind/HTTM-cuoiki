const byId = id => document.getElementById(id);
const samples = JSON.parse(byId("context-samples").textContent);
const choices = [...byId("sample-picker").querySelectorAll("button")];
const form = byId("context-form");
const output = byId("output");
const fields = ["document", "question"].map(byId);
let selected = choices[0].dataset.sample;
let editing = false;
let busy = false;
let controller;
let customDraft = ["", ""];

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
  byId("live-sample").hidden = edit;
  fields.forEach((field, index) => {
    field.disabled = !edit;
    field.value = sample ? [sample.context, sample.question][index] : customDraft[index];
  });
  if (sample && !edit) {
    byId("sample-question").textContent = sample.question;
    byId("sample-document").textContent = sample.context;
    byId("source-name").textContent = sample.source;
    const link = byId("source-link");
    link.hidden = !sample.source_url;
    if (sample.source_url) link.href = sample.source_url;
    else link.removeAttribute("href");
  }
  byId("mode-info").textContent = edit ? "LLM thật · Groq GPT-OSS 20B" : "Mô phỏng · phản hồi soạn sẵn";
  byId("run-button").textContent = edit ? "Gửi câu hỏi →" : "Chạy mô phỏng →";
}

choices.forEach(button => button.addEventListener("click", () => showPrompt(button.dataset.sample)));
byId("back").addEventListener("click", () => {
  controller?.abort();
  output.hidden = true;
  form.hidden = false;
  byId("run-button").focus();
});
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy) return;
  const payload = editing ? {
    context: fields[0].value.trim(), question: fields[1].value.trim(),
  } : {sample_id: selected, live: event.submitter?.id === "live-sample"};
  busy = true;
  byId("controls").disabled = true;
  byId("run-error").hidden = true;
  const button = event.submitter || byId("run-button");
  const label = button.textContent;
  button.textContent = "Đang chạy…";
  byId("run-status").textContent = "Đang xử lý câu hỏi.";
  try {
    controller = new AbortController();
    await playPipeline("/api/context-demo", payload, () => {
      byId("output-title").textContent = editing ? fields[1].value.trim() : samples[selected].question;
      form.hidden = true;
      output.hidden = false;
      byId("output-title").focus();
    }, controller.signal);
  } catch (error) {
    if (error.name === "AbortError") return;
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
