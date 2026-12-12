const programming = id => document.getElementById(id);
const programmingForm = programming("programming-form");

if (programmingForm) {
  const problems = JSON.parse(programming("programming-problems").textContent);
  const task = programming("programming-task");
  const controls = programming("programming-controls");
  const button = programming("programming-run");
  const output = programming("programming-output");
  const error = programming("programming-error");

  function showProblem() {
    programming("programming-description").textContent = problems[task.value].description;
    programming("programming-prompt").textContent = problems[task.value].prompt;
    output.hidden = true;
    error.hidden = true;
  }
  task.addEventListener("change", showProblem);
  showProblem();

  programmingForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (controls.disabled) return;
    const payload = {task_id: task.value, memory_type: programming("programming-memory").value};
    controls.disabled = true;
    error.hidden = output.hidden = true;
    button.textContent = "Đang chạy…";
    try {
      await playPipeline("/api/demo/humaneval", payload, () => {
        output.hidden = false;
        programming("programming-heading").focus();
      });
    } catch (failure) {
      error.textContent = failure.message;
      error.hidden = false;
    } finally {
      controls.disabled = false;
      button.textContent = "Chạy Groq thật";
    }
  });
}
