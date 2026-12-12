const state = {
  domain: "programming",
  progDataset: "humaneval",
  progMode: "reflexion",
  memoryType: "fifo",
  profiles: [],
  paperRef: null,
  currentTasks: [],
  selectedTaskId: "",
  selectedTask: null,
  activeRunName: null,
  activeRunFilter: "all",
  browserDataset: "humaneval",
  browserOffset: 0,
  browserLimit: 20,
  browserTotal: 0,
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

async function copyText(text, btnEl) {
  try {
    await navigator.clipboard.writeText(text);
    const label = btnEl.querySelector("span") || btnEl;
    const prev = label.textContent;
    label.textContent = "Đã chép";
    setTimeout(() => {
      label.textContent = prev;
    }, 1200);
  } catch {
    // Clipboard unavailable
  }
}

/* Top Navigation */
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    document.getElementById(`tab-${target}`).classList.add("active");
    if (target === "results") {
      loadMemoryReport();
      loadSavedRuns();
      loadFigures();
    } else if (target === "datasets") {
      loadDatasetBrowser();
    }
  });
});

/* Init */
async function init() {
  const cfg = await fetchJSON("/api/config");
  state.profiles = cfg.profiles || [];
  state.paperRef = cfg.paper_reference || {};

  const sel = document.getElementById("profile-select");
  sel.innerHTML = state.profiles
    .map((p) => `<option value="${esc(p.name)}">${esc(p.name)} — ${esc(p.model)}</option>`)
    .join("");
  updateProfileHint();
  renderPaperReferenceTables();
  syncModeControls();
  if (window.location.hash === "#results") {
    document.querySelector('.nav-tab[data-tab="results"]').click();
  }
  await loadTaskList();
}

function updateProfileHint() {
  const name = document.getElementById("profile-select").value;
  const p = state.profiles.find((x) => x.name === name);
  const hint = document.getElementById("profile-hint");
  if (!p) {
    hint.textContent = "";
    return;
  }
  const status = p.key_configured ? "khóa máy chủ đã cấu hình" : `chưa đặt ${p.api_key_env}`;
  hint.textContent = `${p.base_url} (${status})`;
}

document.getElementById("profile-select").addEventListener("change", updateProfileHint);

/* Domain Switch */
document.querySelectorAll("#domain-switch .seg-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    setDomain(btn.dataset.domain);
    await loadTaskList();
  });
});

function setMemoryType(memType) {
  state.memoryType = memType;
  document.getElementById("memory-type").value = memType;
  document.querySelectorAll("#memory-type-grid .choice-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mem === memType);
  });
  syncModeControls();
}

function setDomain(domain) {
  state.domain = domain;
  const evidenceBtn = document.querySelector('[data-mem="evidence"]');
  evidenceBtn.classList.toggle("hidden", domain !== "programming");
  if (domain !== "programming" && state.memoryType === "evidence") {
    setMemoryType("fifo");
  }
  document.querySelectorAll("#domain-switch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.domain === domain);
  });
  document.getElementById("memory-cap").value = "3";
  document.getElementById("max-trials").value = "4";
  document.getElementById("compare-btn-label").textContent =
    domain === "programming" ? "So sánh 3 bộ nhớ" : "So sánh 2 bộ nhớ";
  syncModeControls();
}

/* Programming Dataset Pills */
document.querySelectorAll("#prog-dataset-box .pill-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    setProgDataset(btn.dataset.ds);
    await loadTaskList();
  });
});

function setProgDataset(ds) {
  state.progDataset = ds;
  document.getElementById("prog-dataset").value = ds;
  document.querySelectorAll("#prog-dataset-box .pill-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.ds === ds);
  });
}

/* Programming Ablation Mode 2x2 Grid */
document.querySelectorAll("#prog-mode-grid .choice-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.progMode = btn.dataset.mode;
    document.getElementById("prog-mode").value = state.progMode;
    document.querySelectorAll("#prog-mode-grid .choice-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.progMode);
    });
  });
});

/* Memory Type Selector */
document.querySelectorAll("#memory-type-grid .choice-btn").forEach((btn) => {
  btn.addEventListener("click", () => setMemoryType(btn.dataset.mem));
});

function syncModeControls() {
  const isProg = state.domain === "programming";
  const useCustom = document.getElementById("use-custom").checked;
  const offline = document.getElementById("offline-mock").checked;
  const isSmartMem = state.memoryType !== "fifo";

  document.getElementById("prog-dataset-box").classList.toggle("hidden", !isProg || useCustom);
  document.getElementById("prog-strategy-box").classList.toggle("hidden", !isProg);
  document.getElementById("prog-extra-params").classList.toggle("hidden", !isProg);
  document.getElementById("qa-strategy-box").classList.toggle("hidden", isProg);
  document.getElementById("qa-extra-params").classList.toggle("hidden", isProg);
  document.getElementById("smart-mem-params").classList.toggle("hidden", !isSmartMem);

  document.getElementById("preset-task-box").classList.toggle("hidden", useCustom);
  document.getElementById("custom-prog-box").classList.toggle("hidden", !(useCustom && isProg));
  document.getElementById("custom-qa-box").classList.toggle("hidden", !(useCustom && !isProg));
  document.getElementById("llm-config-box").classList.toggle("hidden", offline);

  if (useCustom) {
    resetRunOutput();
    document.getElementById("preview-title").textContent = "Đề bài tự nhập";
    document.getElementById("preview-meta").textContent = isProg ? "Custom Python" : "Custom QA";
    document.getElementById("preview-body").textContent =
      "Nhập nội dung đề bài ở cột bên trái rồi nhấn Chạy thử nghiệm.";
  }
}

document.getElementById("use-custom").addEventListener("change", () => {
  syncModeControls();
  if (!document.getElementById("use-custom").checked && state.selectedTask) {
    renderTaskPreview(state.selectedTask);
  }
});

document.getElementById("offline-mock").addEventListener("change", syncModeControls);

/* Search & Prev/Next/Random Task Navigation */
let filterTimer = null;
const taskFilterEl = document.getElementById("task-filter");
const clearFilterBtn = document.getElementById("btn-clear-filter");

taskFilterEl.addEventListener("input", () => {
  clearFilterBtn.classList.toggle("hidden", !taskFilterEl.value.trim());
  clearTimeout(filterTimer);
  filterTimer = setTimeout(() => loadTaskList(), 180);
});

clearFilterBtn.addEventListener("click", async () => {
  taskFilterEl.value = "";
  clearFilterBtn.classList.add("hidden");
  await loadTaskList();
});

document.getElementById("btn-prev-task").addEventListener("click", async () => {
  if (!state.currentTasks.length) return;
  const idx = state.currentTasks.findIndex((t) => t.task_id === state.selectedTaskId);
  const nextIdx = idx <= 0 ? state.currentTasks.length - 1 : idx - 1;
  await selectTaskById(state.currentTasks[nextIdx].task_id);
});

document.getElementById("btn-next-task").addEventListener("click", async () => {
  if (!state.currentTasks.length) return;
  const idx = state.currentTasks.findIndex((t) => t.task_id === state.selectedTaskId);
  const nextIdx = idx < 0 || idx >= state.currentTasks.length - 1 ? 0 : idx + 1;
  await selectTaskById(state.currentTasks[nextIdx].task_id);
});

document.getElementById("btn-random-task").addEventListener("click", async () => {
  if (!state.currentTasks.length) return;
  const pick = state.currentTasks[Math.floor(Math.random() * state.currentTasks.length)];
  await selectTaskById(pick.task_id);
});

async function loadTaskList(preferredId = null) {
  const ds = state.domain === "programming" ? state.progDataset : "hotpotqa";
  const q = taskFilterEl.value.trim();
  const data = await fetchJSON(`/api/datasets/${ds}?limit=100&q=${encodeURIComponent(q)}`);
  state.currentTasks = data.items || [];

  const listEl = document.getElementById("task-list");
  if (!state.currentTasks.length) {
    listEl.innerHTML = `<div class="muted" style="padding:10px;font-size:12px">Không tìm thấy mẫu phù hợp.</div>`;
    return;
  }

  listEl.innerHTML = state.currentTasks
    .map((item) => {
      const sub = state.domain === "programming" ? `${item.entry_point}()` : item.question;
      return `
        <button type="button" class="task-row" data-id="${esc(item.task_id)}" role="option">
          <span class="task-row-id">${esc(item.task_id)}</span>
          <span class="task-row-sub">${esc(sub)}</span>
        </button>`;
    })
    .join("");

  listEl.querySelectorAll(".task-row").forEach((row) => {
    row.addEventListener("click", () => selectTaskById(row.dataset.id));
  });

  const targetId =
    preferredId && state.currentTasks.some((x) => x.task_id === preferredId)
      ? preferredId
      : state.currentTasks[0].task_id;
  await selectTaskById(targetId);
}

async function selectTaskById(taskId) {
  if (!taskId) return;
  state.selectedTaskId = taskId;
  document.getElementById("task-select").value = taskId;

  document.querySelectorAll("#task-list .task-row").forEach((row) => {
    const active = row.dataset.id === taskId;
    row.classList.toggle("active", active);
    if (active) row.scrollIntoView({ block: "nearest" });
  });

  const ds = state.domain === "programming" ? state.progDataset : "hotpotqa";
  const item = await fetchJSON(`/api/datasets/${ds}/${encodeURIComponent(taskId)}`);
  state.selectedTask = item;
  if (!document.getElementById("use-custom").checked) {
    renderTaskPreview(item);
  }
}

function resetRunOutput() {
  document.getElementById("result-area").classList.add("hidden");
  document.getElementById("compare-area").classList.add("hidden");
  document.getElementById("empty-result-note").classList.remove("hidden");
  document.getElementById("run-error").classList.add("hidden");
}

function renderTaskPreview(item) {
  resetRunOutput();
  const titleEl = document.getElementById("preview-title");
  const metaEl = document.getElementById("preview-meta");
  const bodyEl = document.getElementById("preview-body");

  if (state.domain === "programming") {
    titleEl.textContent = `${item.task_id} — ${item.entry_point}()`;
    metaEl.textContent = item.benchmark === "humaneval" ? "HumanEval / HumanEval+" : item.benchmark || "programming";
    bodyEl.textContent = item.prompt || "";
  } else {
    titleEl.textContent = `${item.task_id} (${item.type || "multi-hop"})`;
    metaEl.textContent = `Gold: ${item.answer}`;
    bodyEl.textContent = `Question: ${item.question}\n\n--- Ground-Truth Context ---\n${item.gt_context || ""}`;
  }
}

document.getElementById("btn-copy-prompt").addEventListener("click", (e) => {
  const text = document.getElementById("preview-body").textContent || "";
  copyText(text, e.currentTarget);
});

document.getElementById("reset-btn").addEventListener("click", resetRunOutput);
document.getElementById("btn-close-compare").addEventListener("click", () => {
  document.getElementById("compare-area").classList.add("hidden");
});

document.getElementById("btn-expand-all").addEventListener("click", () => {
  document.querySelectorAll("#trials-container details.trial-card").forEach((d) => (d.open = true));
});

document.getElementById("btn-collapse-all").addEventListener("click", () => {
  document.querySelectorAll("#trials-container details.trial-card").forEach((d) => (d.open = false));
});

function buildRunPayload(memoryTypeOverride = null) {
  const useCustom = document.getElementById("use-custom").checked;
  const memType = memoryTypeOverride || state.memoryType;
  const payload = {
    domain: state.domain,
    use_custom: useCustom,
    offline_mock: document.getElementById("offline-mock").checked,
    profile: document.getElementById("profile-select").value,
    api_key: document.getElementById("api-key").value,
    max_trials: Number(document.getElementById("max-trials").value),
    memory_capacity: Number(document.getElementById("memory-cap").value),
    memory_type: memType,
    memory_budget: Number(document.getElementById("memory-budget").value || 128),
    score_threshold: document.getElementById("score-threshold").value,
    stop_on_stagnation: memType !== "fifo" && document.getElementById("stop-on-stagnation").checked,
    temperature: Number(document.getElementById("temperature").value || 0),
  };

  if (state.domain === "programming") {
    payload.dataset = state.progDataset;
    payload.task_id = state.selectedTaskId;
    payload.mode = state.progMode;
    payload.max_tests = Number(document.getElementById("max-tests").value);
    if (useCustom) {
      payload.custom_entry_point = document.getElementById("custom-entry").value;
      payload.custom_prompt = document.getElementById("custom-prompt").value;
      payload.custom_test = document.getElementById("custom-test").value;
    }
  } else {
    payload.task_id = state.selectedTaskId;
    payload.strategy = document.getElementById("qa-strategy").value;
    payload.env_mode = document.getElementById("env-mode").value;
    if (useCustom) {
      payload.custom_question = document.getElementById("custom-question").value;
      payload.custom_answer = document.getElementById("custom-answer").value;
      payload.custom_context = document.getElementById("custom-context").value;
    }
  }
  return payload;
}

/* Primary Run Button */
document.getElementById("run-btn").addEventListener("click", async () => {
  const btn = document.getElementById("run-btn");
  const errBox = document.getElementById("run-error");
  errBox.classList.add("hidden");
  btn.disabled = true;
  btn.querySelector("span").textContent = "Đang chạy...";

  try {
    const result = await fetchJSON("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildRunPayload()),
    });
    renderRunResult(result);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.querySelector("span").textContent = "Chạy thử nghiệm";
  }
});

/* 3-way (Programming) or 2-way (Reasoning) Comparison */
document.getElementById("compare-btn").addEventListener("click", async () => {
  const btn = document.getElementById("compare-btn");
  const labelEl = document.getElementById("compare-btn-label");
  const prevLabel = labelEl.textContent;
  const errBox = document.getElementById("run-error");
  errBox.classList.add("hidden");
  btn.disabled = true;
  labelEl.textContent = "Đang đối chiếu...";

  try {
    const variants =
      state.domain === "programming"
        ? [
            { key: "fifo", label: "FIFO Gốc" },
            { key: "smart", label: "Smart Memory" },
            { key: "evidence", label: "Evidence Memory" },
          ]
        : [
            { key: "fifo", label: "FIFO Gốc" },
            { key: "smart", label: "Smart Memory" },
          ];

    const responses = await Promise.all(
      variants.map((v) =>
        fetchJSON("/api/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildRunPayload(v.key)),
        })
      )
    );
    renderComparePanel(variants.map((v, i) => ({ label: v.label, res: responses[i] })));
    renderRunResult(responses[responses.length - 1]);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    labelEl.textContent = prevLabel;
  }
});

function renderComparePanel(columns) {
  document.getElementById("empty-result-note").classList.add("hidden");
  const area = document.getElementById("compare-area");
  area.classList.remove("hidden");
  document.getElementById("compare-title").textContent =
    columns.length === 3
      ? "Đối chiếu trực tiếp: FIFO · Smart Memory · Evidence Memory"
      : "Đối chiếu trực tiếp: FIFO · Smart Memory";

  document.getElementById("compare-body").innerHTML = columns
    .map(({ label, res }) => {
      const isProg = res.domain === "programming";
      const ok = isProg ? res.gt_passed : res.passed;
      const badge = ok
        ? `<span class="badge badge-solid">PASS</span>`
        : `<span class="badge badge-outline">FAIL</span>`;
      const totalTok = (res.total_prompt_tokens || 0) + (res.total_completion_tokens || 0);
      const memStats = res.memory_stats || {};
      const memTotal = res.estimated_memory_tokens_total ?? memStats.memory_tokens_used ?? 0;
      const plusRow =
        typeof res.plus_passed === "boolean"
          ? `<div class="compare-kv"><span class="muted">HumanEval+</span><span class="mono"><strong>${res.plus_passed ? "PASS" : "FAIL"}</strong></span></div>`
          : "";
      const lastRef = (res.trials || []).find((t) => t.reflection)?.reflection || "Không cần phản chiếu";
      return `
        <div class="compare-col">
          <div class="compare-col-title"><span>${esc(label)}</span>${badge}</div>
          ${plusRow}
          <div class="compare-kv"><span class="muted">Lượt thử</span><span class="mono">${res.num_trials} (${esc(res.stop_reason || "done")})</span></div>
          <div class="compare-kv"><span class="muted">Tổng Token</span><span class="mono">${totalTok}</span></div>
          <div class="compare-kv"><span class="muted">Token bộ nhớ (ước tính)</span><span class="mono">${memTotal} tok</span></div>
          <div class="compare-kv"><span class="muted">Lọc trùng</span><span class="mono">${memStats.dedup_skipped || 0}</span></div>
          <div style="margin-top:8px;font-size:11.5px;line-height:1.45" class="muted">${esc(lastRef.slice(0, 140))}${lastRef.length > 140 ? "..." : ""}</div>
        </div>`;
    })
    .join("");
}

function renderRunResult(res) {
  document.getElementById("empty-result-note").classList.add("hidden");
  document.getElementById("result-area").classList.remove("hidden");

  const isProg = res.domain === "programming";
  const passed = isProg ? res.gt_passed : res.passed;
  const totalTokens = (res.total_prompt_tokens || 0) + (res.total_completion_tokens || 0);
  const badgeHtml = passed
    ? `<span class="badge badge-solid">PASS</span>`
    : `<span class="badge badge-outline">FAIL</span>`;
  const mockTag = res.offline_mock ? `<span class="badge badge-soft">OFFLINE</span>` : "";
  const memStats = res.memory_stats || {};
  const memTokens = res.estimated_memory_tokens_total ?? memStats.memory_tokens_used ?? 0;
  const memTag =
    res.memory_type === "evidence"
      ? `<span class="badge badge-outline">EVIDENCE ${memTokens}t</span>`
      : res.memory_type === "smart"
      ? `<span class="badge badge-outline">SMART ${memTokens}t</span>`
      : `<span class="badge badge-soft">FIFO</span>`;

  const plusLine =
    typeof res.plus_passed === "boolean"
      ? `<div class="metric-extra">HumanEval+ v0.1.10: <strong>${res.plus_passed ? "PASS" : "FAIL"}</strong></div>`
      : "";

  const metric3Label = isProg ? "Phân loại Test (Table 2)" : "Best Token F1";
  const metric3Val = isProg ? esc(res.cm_label || "N/A") : Number(res.best_f1 || 0).toFixed(3);

  document.getElementById("summary-strip").innerHTML = `
    <div class="metric-cell">
      <div class="metric-label">Ground-Truth</div>
      <div class="metric-value">${badgeHtml}${memTag}${mockTag}</div>
      ${plusLine}
    </div>
    <div class="metric-cell">
      <div class="metric-label">Số lượt thử</div>
      <div class="metric-value">${res.num_trials} <span class="metric-sub">${esc(res.stop_reason || "")}</span></div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">${metric3Label}</div>
      <div class="metric-value">${metric3Val}</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">Tổng Token</div>
      <div class="metric-value">${totalTokens} <span class="metric-sub">(${res.total_prompt_tokens}/${res.total_completion_tokens})</span></div>
    </div>
  `;

  const genBlock = document.getElementById("gen-tests-block");
  if (isProg && res.generated_tests && res.generated_tests.length) {
    genBlock.classList.remove("hidden");
    document.getElementById("gen-tests-count").textContent = `${res.generated_tests.length} assert`;
    document.getElementById("gen-tests-body").textContent = res.generated_tests.join("\n");
  } else {
    genBlock.classList.add("hidden");
  }

  const trialsEl = document.getElementById("trials-container");
  trialsEl.innerHTML = (res.trials || [])
    .map((tr, idx) => {
      const ev = tr.eval_result || {};
      const evBadge = ev.passed
        ? `<span class="badge badge-solid">EVAL PASS</span>`
        : `<span class="badge badge-outline">EVAL FAIL</span>`;
      const pipe = tr.reflection
        ? "Actor &rarr; Evaluator &rarr; Reflection &rarr; mem"
        : "Actor &rarr; Evaluator";

      const memHtml =
        tr.memory_used && tr.memory_used.length
          ? `<div class="sub-head"><span class="sub-label">Episodic Memory đầu vào (mem)</span></div>
             <ul class="memory-list">${tr.memory_used.map((m) => `<li>${esc(m)}</li>`).join("")}</ul>`
          : "";

      const outText = isProg
        ? tr.output
        : typeof tr.trajectory === "string"
        ? tr.trajectory
        : JSON.stringify(tr.trajectory, null, 2);

      const outputSection = isProg
        ? `<div class="sub-head">
             <span class="sub-label">Mã nguồn Actor sinh ra</span>
             <button type="button" class="btn btn-xs copy-trial-btn" data-idx="${idx}">Sao chép mã</button>
           </div>
           <pre class="code-view">${esc(outText)}</pre>`
        : `<div class="sub-head"><span class="sub-label">Quỹ đạo suy luận / hành động</span></div>
           <pre class="code-view">${esc(outText)}</pre>
           <div class="sub-head"><span class="sub-label">Câu trả lời trích xuất</span></div>
           <div class="mono" style="margin-bottom:4px;font-weight:600">${esc(tr.output || "(trống)")}</div>`;

      const fbHtml = ev.feedback
        ? `<div class="sub-head"><span class="sub-label">Phản hồi từ Evaluator</span></div>
           <pre class="code-view">${esc(ev.feedback)}</pre>`
        : "";

      const observations = (ev.details && ev.details.memory_evidence) || [];
      const evidenceHtml = observations.length
        ? `<div class="sub-head"><span class="sub-label">Kiểm chứng bằng chứng bộ nhớ (Evidence Audit)</span></div>` +
          observations
            .map((item) => {
              const supBadge = item.supported
                ? `<span class="badge badge-solid">CÓ BẰNG CHỨNG</span>`
                : `<span class="badge badge-outline">CHƯA XÁC NHẬN</span>`;
              return `
                <div class="evidence-item">
                  <div>${esc(item.rule)}</div>
                  <div class="evidence-meta">
                    <span><code>${esc(item.target_test)}</code> &middot; ${item.before ? "PASS" : "FAIL"} &rarr; ${item.after ? "PASS" : "FAIL"} &middot; Regression: ${(item.regressions || []).length}</span>
                    ${supBadge}
                  </div>
                </div>`;
            })
            .join("")
        : "";

      const refHtml = tr.reflection
        ? `<div class="sub-head"><span class="sub-label">Self-Reflection (sr_${tr.trial})</span></div>
           <div class="reflection-box">${esc(tr.reflection)}</div>`
        : "";

      return `
        <details class="trial-card" open>
          <summary>
            <div class="trial-head-left">
              <span class="trial-step-pill">TRIAL ${tr.trial}</span>
              <span class="pipeline-dots">${pipe}</span>
              <span class="mono muted" style="font-size:11px">${tr.prompt_tokens + tr.completion_tokens} tok &middot; ${Math.round(tr.latency_ms || 0)} ms</span>
            </div>
            <div>${evBadge}</div>
          </summary>
          <div class="trial-body">
            ${memHtml}
            ${outputSection}
            ${fbHtml}
            ${evidenceHtml}
            ${refHtml}
          </div>
        </details>`;
    })
    .join("");

  trialsEl.querySelectorAll(".copy-trial-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tr = res.trials[Number(btn.dataset.idx)];
      if (tr) copyText(tr.output || "", btn);
    });
  });
}

/* TAB 2: HumanEval+ Memory Experiment Report */
async function loadMemoryReport() {
  const sec = document.getElementById("memory-report-section");
  const wrap = document.getElementById("memory-report-wrap");
  try {
    const data = await fetchJSON("/api/memory-report");
    if (!data.available || !data.report) {
      sec.classList.add("hidden");
      return;
    }
    const rep = data.report;
    sec.classList.remove("hidden");
    document.getElementById("memory-report-meta").textContent =
      `${rep.benchmark} (${rep.humanevalplus_release}) · Model: ${rep.model} · Dev=${rep.dev_count} / Held-out=${rep.test_count} · Shared Budget=${rep.shared_memory_budget} tokens`;

    const rows = Object.entries(rep.test || {})
      .map(
        ([name, s]) => `
        <tr>
          <td class="mono"><strong>${esc(name)}</strong></td>
          <td class="num"><strong>${(s.humanevalplus_pass_at_1 * 100).toFixed(2)}%</strong></td>
          <td class="num">${(s.humaneval_pass_at_1 * 100).toFixed(2)}%</td>
          <td class="num">${Number(s.avg_total_tokens).toFixed(1)}</td>
          <td class="num">${Number(s.avg_estimated_memory_tokens).toFixed(1)}</td>
          <td class="num">${Number(s.avg_trials).toFixed(2)}</td>
          <td class="num">+${s.gains_vs_fifo} / -${s.losses_vs_fifo}</td>
        </tr>`
      )
      .join("");

    const d = rep.test_delta || {};
    const fmtSigned = (v, suffix = "") => `${v >= 0 ? "+" : ""}${Number(v || 0).toFixed(2)}${suffix}`;

    wrap.innerHTML = `
      <div class="table-wrap">
        <table class="booktabs">
          <thead>
            <tr>
              <th>Biến thể (Held-out)</th>
              <th class="num">HumanEval+</th>
              <th class="num">HumanEval</th>
              <th class="num">Tổng Token/bài</th>
              <th class="num">Mem Token/bài</th>
              <th class="num">Lượt TB</th>
              <th class="num">vs FIFO (+ / -)</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="delta-strip">
        <div class="delta-cell">
          <div class="metric-label">Evidence vs FIFO (HE+)</div>
          <div class="metric-value">${fmtSigned(d.evidence_vs_fifo_pp, " pp")}</div>
        </div>
        <div class="delta-cell">
          <div class="metric-label">Evidence vs Smart (HE+)</div>
          <div class="metric-value">${fmtSigned(d.evidence_vs_smart_pp, " pp")}</div>
        </div>
        <div class="delta-cell">
          <div class="metric-label">Chênh lệch Token vs FIFO</div>
          <div class="metric-value">${fmtSigned(d.evidence_vs_fifo_tokens, " tok")}</div>
        </div>
        <div class="delta-cell">
          <div class="metric-label">Gains / Losses vs Smart</div>
          <div class="metric-value">+${d.gains_vs_smart || 0} / -${d.losses_vs_smart || 0}</div>
        </div>
      </div>`;
  } catch {
    sec.classList.add("hidden");
  }
}

/* TAB 2: Paper Reference Tables */
function renderPaperReferenceTables() {
  const ref = state.paperRef;
  if (!ref) return;

  const pRows = (ref.programming_table1_table2 || [])
    .map(
      (r) => `
      <tr>
        <td>${esc(r.benchmark)}</td>
        <td class="num">${r.base.toFixed(1)}%</td>
        <td class="num"><strong>${r.reflexion.toFixed(1)}%</strong></td>
        <td class="num">${r.tp ?? "—"}</td>
        <td class="num">${r.fp ?? "—"}</td>
        <td class="num">${r.fn ?? "—"}</td>
        <td class="num">${r.tn ?? "—"}</td>
      </tr>`
    )
    .join("");
  document.getElementById("ref-table-prog").innerHTML = `
    <table class="booktabs">
      <thead>
        <tr>
          <th>Benchmark</th>
          <th class="num">Base</th>
          <th class="num">Reflexion</th>
          <th class="num">TP</th>
          <th class="num">FP</th>
          <th class="num">FN</th>
          <th class="num">TN</th>
        </tr>
      </thead>
      <tbody>${pRows}</tbody>
    </table>`;

  const aRows = (ref.programming_ablation_table3 || [])
    .map(
      (r) => `
      <tr>
        <td>${esc(r.approach)}</td>
        <td class="num">${r.test_gen ? "Có" : "Không"}</td>
        <td class="num">${r.self_reflection ? "Có" : "Không"}</td>
        <td class="num"><strong>${r.pass_at_1.toFixed(1)}%</strong></td>
      </tr>`
    )
    .join("");
  document.getElementById("ref-table-ablation").innerHTML = `
    <table class="booktabs">
      <thead>
        <tr>
          <th>Cấu hình</th>
          <th class="num">Test Gen</th>
          <th class="num">Reflection</th>
          <th class="num">Pass@1</th>
        </tr>
      </thead>
      <tbody>${aRows}</tbody>
    </table>`;

  const qRows = (ref.reasoning_table5 || [])
    .map(
      (r) => `
      <tr>
        <td>${esc(r.setup)}</td>
        <td class="num">${r.baseline.toFixed(1)}%</td>
        <td class="num"><strong>${r.reflexion.toFixed(1)}%</strong></td>
        <td class="num">${esc(r.delta)}</td>
      </tr>`
    )
    .join("");
  document.getElementById("ref-table-qa").innerHTML = `
    <table class="booktabs">
      <thead>
        <tr>
          <th>Thiết lập + Mô hình gốc</th>
          <th class="num">Baseline</th>
          <th class="num">Reflexion</th>
          <th class="num">Mức tăng</th>
        </tr>
      </thead>
      <tbody>${qRows}</tbody>
    </table>`;
}

document.getElementById("refresh-runs-btn").addEventListener("click", () => {
  loadMemoryReport();
  loadSavedRuns();
  loadFigures();
});

async function loadSavedRuns() {
  const wrap = document.getElementById("runs-table-wrap");
  const data = await fetchJSON("/api/runs");
  const runs = data.runs || [];

  if (!runs.length) {
    wrap.innerHTML = `<div class="empty-state" style="border:none"><div class="empty-title">Chưa có kết quả thực nghiệm nào</div><p>Chạy <code>scripts/run_programming.py</code>, <code>scripts/run_memory_experiment.py</code> hoặc <code>scripts/run_reasoning.py</code> để ghi nhận bảng số liệu.</p></div>`;
    return;
  }

  const rows = runs
    .map((r) => {
      const isProg = r.task_type === "programming";
      const metric = isProg
        ? `Pass@1: ${(r.pass_at_1 * 100).toFixed(1)}%` +
          (typeof r.plus_pass_at_1 === "number" ? ` · HE+: ${(r.plus_pass_at_1 * 100).toFixed(1)}%` : "")
        : `EM: ${(r.exact_match * 100).toFixed(1)}%`;
      const mem = r.memory_type || "fifo";
      const eff = r.acc_per_1k_tokens != null ? `${r.acc_per_1k_tokens}` : "—";
      return `
        <tr class="clickable" data-run="${esc(r.run_path)}">
          <td class="mono">${esc(r.run_name)}</td>
          <td>${esc(r.benchmark)}</td>
          <td class="mono">${esc(r.mode || r.strategy)}</td>
          <td class="mono">${esc(mem)}</td>
          <td class="mono">${esc(r.model)}</td>
          <td class="num">${r.n}</td>
          <td class="num"><strong>${metric}</strong></td>
          <td class="num">${r.avg_tokens_per_task}</td>
          <td class="num">${eff}</td>
        </tr>`;
    })
    .join("");

  wrap.innerHTML = `
    <div class="table-wrap">
      <table class="booktabs">
        <thead>
          <tr>
            <th>Run</th>
            <th>Benchmark</th>
            <th>Chế độ</th>
            <th>Bộ nhớ</th>
            <th>Mô hình</th>
            <th class="num">N</th>
            <th class="num">Hiệu năng</th>
            <th class="num">Token/mẫu</th>
            <th class="num">Eff / 1k tok</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;

  wrap.querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.activeRunName = tr.dataset.run;
      state.activeRunFilter = "all";
      document.querySelectorAll("#detail-filters .filter-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.filter === "all");
      });
      loadRunRecords();
    });
  });
}

document.querySelectorAll("#detail-filters .filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#detail-filters .filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.activeRunFilter = btn.dataset.filter;
    if (state.activeRunName) loadRunRecords();
  });
});

async function loadRunRecords() {
  const panel = document.getElementById("run-detail-panel");
  panel.classList.remove("hidden");
  document.getElementById("detail-run-title").textContent = `Log chi tiết: ${state.activeRunName}`;
  const data = await fetchJSON(
    `/api/runs/${encodeURIComponent(state.activeRunName)}/records?filter=${encodeURIComponent(state.activeRunFilter)}`
  );
  const list = document.getElementById("detail-records-list");

  if (!data.records.length) {
    list.innerHTML = `<div class="muted" style="padding:12px">Không có bản ghi nào khớp bộ lọc.</div>`;
    return;
  }

  list.innerHTML = data.records
    .map((rec) => {
      const isProg = "gt_passed" in rec;
      const passed = isProg ? rec.gt_passed : rec.passed;
      const badge = passed
        ? `<span class="badge badge-solid">PASS</span>`
        : `<span class="badge badge-outline">FAIL</span>`;
      const plusTag =
        typeof rec.plus_passed === "boolean"
          ? `<span class="badge ${rec.plus_passed ? "badge-solid" : "badge-outline"}">HE+ ${rec.plus_passed ? "PASS" : "FAIL"}</span>`
          : "";
      const subtitle = isProg ? rec.entry_point : (rec.question || "").slice(0, 90);
      const reflections = (rec.trials || [])
        .filter((t) => t.reflection)
        .map((t) => `<div class="reflection-box" style="margin-bottom:8px"><strong>Trial ${t.trial}:</strong> ${esc(t.reflection)}</div>`)
        .join("");

      return `
        <details class="record-item">
          <summary>
            <span><strong class="mono">${esc(rec.task_id)}</strong> — ${esc(subtitle)}</span>
            <span class="mono">trials=${rec.num_trials} ${badge} ${plusTag}</span>
          </summary>
          <div style="margin-top:10px">
            ${reflections || `<div class="muted" style="font-size:12px;margin-bottom:6px">Không có self-reflection trong phiên này.</div>`}
            <div class="sub-head"><span class="sub-label">Đầu ra cuối cùng</span></div>
            <pre class="code-view">${esc(isProg ? rec.final_code : rec.final_answer)}</pre>
          </div>
        </details>`;
    })
    .join("");
}

async function loadFigures() {
  const data = await fetchJSON("/api/figures");
  const sec = document.getElementById("figures-section");
  const grid = document.getElementById("figures-grid");
  const figs = data.figures || [];
  if (!figs.length) {
    sec.classList.add("hidden");
    return;
  }
  sec.classList.remove("hidden");
  grid.innerHTML = figs
    .map(
      (f) => `
      <div class="figure-card">
        <img src="/api/figures/${encodeURIComponent(f)}" alt="${esc(f)}" />
        <div class="figure-caption">${esc(f)}</div>
      </div>`
    )
    .join("");
}

/* TAB 3: Dataset Browser */
document.querySelectorAll("#browser-ds-pills .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.browserDataset = btn.dataset.ds;
    state.browserOffset = 0;
    document.querySelectorAll("#browser-ds-pills .pill-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.ds === state.browserDataset);
    });
    loadDatasetBrowser();
  });
});

let browserTimer = null;
document.getElementById("browser-search").addEventListener("input", () => {
  clearTimeout(browserTimer);
  browserTimer = setTimeout(() => {
    state.browserOffset = 0;
    loadDatasetBrowser();
  }, 180);
});

document.getElementById("page-prev").addEventListener("click", () => {
  state.browserOffset = Math.max(0, state.browserOffset - state.browserLimit);
  loadDatasetBrowser();
});

document.getElementById("page-next").addEventListener("click", () => {
  if (state.browserOffset + state.browserLimit < state.browserTotal) {
    state.browserOffset += state.browserLimit;
    loadDatasetBrowser();
  }
});

async function loadDatasetBrowser() {
  const q = document.getElementById("browser-search").value.trim();
  const url = `/api/datasets/${state.browserDataset}?offset=${state.browserOffset}&limit=${state.browserLimit}&q=${encodeURIComponent(q)}`;
  const data = await fetchJSON(url);
  state.browserTotal = data.total;

  const isProg = state.browserDataset !== "hotpotqa";
  const rows = (data.items || [])
    .map((item) => {
      if (isProg) {
        return `
          <tr>
            <td class="mono">${esc(item.task_id)}</td>
            <td class="mono">${esc(item.entry_point)}</td>
            <td>${esc(item.preview)}</td>
            <td class="num"><button type="button" class="btn btn-xs open-task-btn" data-id="${esc(item.task_id)}">Mở thử &rarr;</button></td>
          </tr>`;
      }
      return `
        <tr>
          <td class="mono">${esc(item.task_id)}</td>
          <td>${esc(item.question)}</td>
          <td class="mono">${esc(item.answer)}</td>
          <td class="mono">${esc(item.type)}</td>
          <td class="num"><button type="button" class="btn btn-xs open-task-btn" data-id="${esc(item.task_id)}">Mở thử &rarr;</button></td>
        </tr>`;
    })
    .join("");

  const head = isProg
    ? `<tr><th>Task ID</th><th>Entry Point</th><th>Mô tả</th><th class="num">Thao tác</th></tr>`
    : `<tr><th>Task ID</th><th>Câu hỏi</th><th>Đáp án</th><th>Loại</th><th class="num">Thao tác</th></tr>`;

  document.getElementById("browser-table-wrap").innerHTML = `
    <table class="booktabs">
      <thead>${head}</thead>
      <tbody>${rows || `<tr><td colspan="5" class="muted">Không có dữ liệu.</td></tr>`}</tbody>
    </table>`;

  const start = data.total ? state.browserOffset + 1 : 0;
  const end = Math.min(state.browserOffset + state.browserLimit, data.total);
  document.getElementById("page-info").textContent = `${start}-${end} / ${data.total}`;
  document.getElementById("page-prev").disabled = state.browserOffset === 0;
  document.getElementById("page-next").disabled = end >= data.total;

  document.querySelectorAll(".open-task-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const tid = btn.dataset.id;
      document.querySelector('.nav-tab[data-tab="runner"]').click();
      document.getElementById("use-custom").checked = false;
      const targetDomain = isProg ? "programming" : "reasoning";
      setDomain(targetDomain);
      if (isProg) {
        setProgDataset(state.browserDataset);
      }
      taskFilterEl.value = tid;
      clearFilterBtn.classList.remove("hidden");
      await loadTaskList(tid);
    });
  });
}

init();
