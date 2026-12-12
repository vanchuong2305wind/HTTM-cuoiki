const qa = id => document.getElementById(id);
const explanations = {
  cot_gt_only: "Tác nhân đọc các đoạn bằng chứng chuẩn và gửi một đáp án.",
  cot_gt_reflexion: "Sau một đáp án sai, tác nhân viết ghi chú rồi đọc lại các đoạn bằng chứng.",
  cot_gt_epm: "Lượt sau nhận lại nội dung lượt trả lời trước để thử sửa đáp án.",
  cot_gt_epm_reflexion: "Lượt sau nhận cả nội dung lượt trước và ghi chú rút ra từ lỗi.",
  react_only: "Tác nhân tự tìm trang, đọc kết quả và gửi đáp án trong một lượt.",
  react_reflexion: "Sau một lượt tra cứu sai, tác nhân dùng ghi chú để chọn lại trang ở lượt sau.",
};

function updateSettings() {
  const live = qa("provider").value === "live";
  qa("key-option").hidden = !live;
  qa("memory-option").hidden = !qa("strategy").value.includes("reflexion");
  qa("strategy-info").textContent = explanations[qa("strategy").value];
  qa("provider-info").textContent = live ? "Câu trả lời và ghi chú do mô hình sinh khi chạy."
    : "Câu hỏi và tài liệu lấy từ bộ chuẩn. Phản hồi được soạn sẵn để minh họa. Bộ chấm tính EM và F1 trên đáp án gốc.";
  qa("qa-run").textContent = live ? "Chạy với Groq →" : "Chạy mô phỏng →";
}

if (qa("qa-form")) {
  qa("qa-form").addEventListener("change", () => {
    qa("qa-result").hidden = true;
    qa("qa-error").hidden = true;
    updateSettings();
  });
  qa("qa-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (qa("qa-controls").disabled) return;
    const offline = qa("provider").value === "mock";
    const payload = {domain: "reasoning", task_id: qa("qa-form").dataset.task,
      strategy: qa("strategy").value, memory_type: qa("memory-option").hidden ? "fifo" : qa("memory").value,
      memory_budget: 128, offline_mock: offline, profile: "groq_gpt_oss20b", env_mode: "local"};
    qa("qa-controls").disabled = true;
    qa("qa-run").textContent = "Đang xử lý…";
    qa("qa-error").hidden = qa("qa-result").hidden = true;
    try {
      await playPipeline("/api/run", payload, () => {
        qa("qa-result").hidden = false;
        qa("qa-heading").focus();
      });
    } catch (error) {
      qa("qa-error").textContent = error.message;
      qa("qa-error").hidden = false;
    } finally {
      qa("qa-controls").disabled = false;
      updateSettings();
    }
  });
  updateSettings();
}
