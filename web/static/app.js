const state = {
  domain: "programming",
  profiles: [],
  paperRef: null,
  currentTasks: [],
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

/* Navigation */
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    document.getElementById(`tab-${target}`).classList.add("active");
    if (target === "results") {
      loadSavedRuns();
      loadFigures();
    } else if (target === "datasets") {
      loadDatasetBrowser();
    }
  });
});

/* Initial config load */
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
  const status = p.key_configured ? "env key: OK" : `chưa đặt ${p.api_key_env}`;
  hint.textContent = `${p.base_url} (${status})`;
}

document.getElementById("profile-select").addEventListener("change", updateProfileHint);

/* Domain & mode switching */
document.querySelectorAll("#domain-switch .seg-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll("#domain-switch .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.domain = btn.dataset.domain;
    document.getElementById("memory-cap").value = state.domain === "programming" ? "1" : "3";
    document.getElementById("max-trials").value = state.domain === "programming" ? "3" : "4";
    syncModeControls();
    await loadTaskList();
  });
});

function syncModeControls() {
  const isProg = state.domain === "programming";
  const useCustom = document.getElementById("use-custom").checked;
  const offline = document.getElementById("offline-mock").checked;
  const isSmartMem = document.getElementById("memory-type").value === "smart";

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
    document.getElementById("preview-title").textContent = "Chế độ tự nhập đề bài";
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
document.getElementById("memory-type").addEventListener("change", syncModeControls);
document.getElementById("prog-dataset").addEventListener("change", loadTaskList);

let filterTimer = null;
document.getElementById("task-filter").addEventListener("input", () => {
  clearTimeout(filterTimer);
  filterTimer = setTimeout(loadTaskList, 200);
});

async function loadTaskList(preferredId = null) {
  const ds = state.domain === "programming" ? document.getElementById("prog-dataset").value : "hotpotqa";
  const q = document.getElementById("task-filter").value.trim();
  const data = await fetchJSON(`/api/datasets/${ds}?limit=100&q=${encodeURIComponent(q)}`);
  state.currentTasks = data.items || [];

  const sel = document.getElementById("task-select");
  if (!state.currentTasks.length) {
    sel.innerHTML = `<option value="">Không tìm thấy mẫu phù hợp</option>`;
    return;
  }

  sel.innerHTML = state.currentTasks
    .map((item) => {
      const label =
        state.domain === "programming"
          ? `${item.task_id} — ${item.entry_point}`
          : `${item.task_id} — ${item.question.slice(0, 56)}`;
      return `<option value="${esc(item.task_id)}">${esc(label)}</option>`;
    })
    .join("");

  if (preferredId && state.currentTasks.some((x) => x.task_id === preferredId)) {
    sel.value = preferredId;
  } else {
    sel.selectedIndex = 0;
  }
  await selectCurrentTask();
}

document.getElementById("task-select").addEventListener("change", selectCurrentTask);

async function selectCurrentTask() {
  const taskId = document.getElementById("task-select").value;
  if (!taskId) return;
  const ds = state.domain === "programming" ? document.getElementById("prog-dataset").value : "hotpotqa";
  const item = await fetchJSON(`/api/datasets/${ds}/${encodeURIComponent(taskId)}`);
  state.selectedTask = item;
  if (!document.getElementById("use-custom").checked) {
    renderTaskPreview(item);
  }
}

function resetRunOutput() {
  document.getElementById("result-area").classList.add("hidden");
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
    metaEl.textContent = item.benchmark || "programming";
    bodyEl.textContent = item.prompt || "";
  } else {
    titleEl.textContent = `${item.task_id} (${item.type || "multi-hop"} / ${item.level || ""})`;
    metaEl.textContent = `Gold: ${item.answer}`;
    bodyEl.textContent = `Question: ${item.question}\n\n--- Ground-Truth Context ---\n${item.gt_context || ""}`;
  }
}

/* Run one interactive Reflexion episode */
document.getElementById("run-btn").addEventListener("click", async () => {
  const btn = document.getElementById("run-btn");
  const errBox = document.getElementById("run-error");
  errBox.classList.add("hidden");
  btn.disabled = true;
  btn.textContent = "Đang chạy...";

  try {
    const useCustom = document.getElementById("use-custom").checked;
    const payload = {
      domain: state.domain,
      use_custom: useCustom,
      offline_mock: document.getElementById("offline-mock").checked,
      profile: document.getElementById("profile-select").value,
      api_key: document.getElementById("api-key").value,
      max_trials: Number(document.getElementById("max-trials").value),
      memory_capacity: Number(document.getElementById("memory-cap").value),
      memory_type: document.getElementById("memory-type").value,
      memory_budget: Number(document.getElementById("memory-budget").value || 160),
      score_threshold: document.getElementById("score-threshold").value,
      stop_on_stagnation:
        document.getElementById("memory-type").value === "smart" &&
        document.getElementById("stop-on-stagnation").checked,
      temperature: Number(document.getElementById("temperature").value || 0),
    };

    if (state.domain === "programming") {
      payload.dataset = document.getElementById("prog-dataset").value;
      payload.task_id = document.getElementById("task-select").value;
      payload.mode = document.getElementById("prog-mode").value;
      payload.max_tests = Number(document.getElementById("max-tests").value);
      if (useCustom) {
        payload.custom_entry_point = document.getElementById("custom-entry").value;
        payload.custom_prompt = document.getElementById("custom-prompt").value;
        payload.custom_test = document.getElementById("custom-test").value;
      }
    } else {
      payload.task_id = document.getElementById("task-select").value;
      payload.strategy = document.getElementById("qa-strategy").value;
      payload.env_mode = document.getElementById("env-mode").value;
      if (useCustom) {
        payload.custom_question = document.getElementById("custom-question").value;
        payload.custom_answer = document.getElementById("custom-answer").value;
        payload.custom_context = document.getElementById("custom-context").value;
      }
    }

    const result = await fetchJSON("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    renderRunResult(result);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Chạy thử nghiệm";
  }
});

function renderRunResult(res) {
  document.getElementById("empty-result-note").classList.add("hidden");
  document.getElementById("result-area").classList.remove("hidden");

  const isProg = res.domain === "programming";
  const passed = isProg ? res.gt_passed : res.passed;
  const totalTokens = (res.total_prompt_tokens || 0) + (res.total_completion_tokens || 0);
  const badgeHtml = passed
    ? `<span class="badge badge-solid">PASS</span>`
    : `<span class="badge badge-outline">FAIL</span>`;
  const mockTag = res.offline_mock ? ` <span class="badge badge-outline">OFFLINE MOCK</span>` : "";

  const metric3Label = isProg ? "Phân loại Test (Table 2)" : "Best Token F1";
  const metric3Val = isProg ? esc(res.cm_label || "N/A") : Number(res.best_f1 || 0).toFixed(3);
  const memStats = res.memory_stats || {};
  const memTag = res.memory_type === "smart"
    ? ` <span class="badge badge-outline">SMART MEM (${memStats.memory_tokens_used || 0}t)</span>`
    : "";
  const stopNote = res.stop_reason ? ` <span class="muted" style="font-size:11px;font-weight:400">(${esc(res.stop_reason)})</span>` : "";

  document.getElementById("summary-strip").innerHTML = `
    <div class="metric-cell">
      <div class="metric-label">Kết quả Ground-Truth</div>
      <div class="metric-value">${badgeHtml}${mockTag}${memTag}</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">Số lượt thử</div>
      <div class="metric-value">${res.num_trials}${stopNote}</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">${metric3Label}</div>
      <div class="metric-value">${metric3Val}</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">Tổng Token (in / out)</div>
      <div class="metric-value">${totalTokens} <span class="muted" style="font-size:11px;font-weight:400">(${res.total_prompt_tokens}/${res.total_completion_tokens})</span></div>
    </div>
  `;

  // Generated internal unit tests block (programming only)
  const genBlock = document.getElementById("gen-tests-block");
  if (isProg && res.generated_tests && res.generated_tests.length) {
    genBlock.classList.remove("hidden");
    document.getElementById("gen-tests-count").textContent = `${res.generated_tests.length} assert hợp lệ`;
    document.getElementById("gen-tests-body").textContent = res.generated_tests.join("\n");
  } else {
    genBlock.classList.add("hidden");
  }

  // Trials list
  const trialsEl = document.getElementById("trials-container");
  trialsEl.innerHTML = (res.trials || [])
    .map((tr) => {
      const ev = tr.eval_result || {};
      const evBadge = ev.passed
        ? `<span class="badge badge-solid">EVAL PASS</span>`
        : `<span class="badge badge-outline">EVAL FAIL</span>`;

      const memHtml =
        tr.memory_used && tr.memory_used.length
          ? `<div class="sub-label">Episodic Memory đầu vào (mem)</div>
             <ul class="memory-list">${tr.memory_used.map((m) => `<li>${esc(m)}</li>`).join("")}</ul>`
          : "";

      const outputSection = isProg
        ? `<div class="sub-label">Mã nguồn Actor sinh ra</div>
           <pre class="code-view">${esc(tr.output)}</pre>`
        : `<div class="sub-label">Quỹ đạo suy luận / hành động (Trajectory)</div>
           <pre class="code-view">${esc(typeof tr.trajectory === "string" ? tr.trajectory : JSON.stringify(tr.trajectory, null, 2))}</pre>
           <div class="sub-label">Câu trả lời trích xuất</div>
           <div class="mono" style="margin-bottom:6px">${esc(tr.output || "(trống)")}</div>`;

      const fbHtml = ev.feedback
        ? `<div class="sub-label">Phản hồi từ Evaluator</div>
           <pre class="code-view">${esc(ev.feedback)}</pre>`
        : "";

      const refHtml = tr.reflection
        ? `<div class="sub-label">Self-Reflection (sr_${tr.trial}) → lưu vào mem</div>
           <div class="reflection-box">${esc(tr.reflection)}</div>`
        : "";

      return `
        <div class="trial-card">
          <div class="trial-header">
            <span class="mono"><strong>TRIAL ${tr.trial}</strong> &middot; ${tr.prompt_tokens + tr.completion_tokens} tokens &middot; ${Math.round(tr.latency_ms || 0)} ms</span>
            <span>${evBadge}</span>
          </div>
          <div class="trial-body">
            ${memHtml}
            ${outputSection}
            ${fbHtml}
            ${refHtml}
          </div>
        </div>
      `;
    })
    .join("");
}

/* TAB 2: Results & Paper Reference */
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
  loadSavedRuns();
  loadFigures();
});

async function loadSavedRuns() {
  const wrap = document.getElementById("runs-table-wrap");
  const data = await fetchJSON("/api/runs");
  const runs = data.runs || [];

  if (!runs.length) {
    wrap.innerHTML = `<div class="empty-state">Chưa có phiên thực nghiệm nào trong <code>results/runs/</code>. Chạy <code>scripts/run_programming.py</code> hoặc <code>scripts/run_reasoning.py</code> để ghi nhận kết quả.</div>`;
    return;
  }

  const rows = runs
    .map((r) => {
      const isProg = r.task_type === "programming";
      const metric = isProg
        ? `Pass@1: ${(r.pass_at_1 * 100).toFixed(1)}%`
        : `EM: ${(r.exact_match * 100).toFixed(1)}% / F1: ${(r.avg_f1 * 100).toFixed(1)}%`;
      const extra = isProg ? `TP ${r.tp_rate.toFixed(2)} / FP ${r.fp_rate.toFixed(2)}` : `Ω=${r.memory_capacity}`;
      return `
        <tr class="clickable" data-run="${esc(r.run_name)}">
          <td class="mono">${esc(r.run_name)}</td>
          <td>${esc(r.benchmark)}</td>
          <td class="mono">${esc(r.mode || r.strategy)}</td>
          <td class="mono">${esc(r.model)}</td>
          <td class="num">${r.n}</td>
          <td class="num"><strong>${metric}</strong></td>
          <td class="num">${extra}</td>
          <td class="num">${r.avg_trials}</td>
          <td class="num">${r.avg_tokens_per_task}</td>
        </tr>`;
    })
    .join("");

  wrap.innerHTML = `
    <table class="booktabs">
      <thead>
        <tr>
          <th>Run</th>
          <th>Benchmark</th>
          <th>Chế độ</th>
          <th>Mô hình</th>
          <th class="num">N</th>
          <th class="num">Hiệu năng</th>
          <th class="num">Chi tiết</th>
          <th class="num">Lượt TB</th>
          <th class="num">Token/mẫu</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;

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
    list.innerHTML = `<div class="empty-state">Không có bản ghi nào khớp bộ lọc.</div>`;
    return;
  }

  list.innerHTML = data.records
    .map((rec) => {
      const isProg = "gt_passed" in rec;
      const passed = isProg ? rec.gt_passed : rec.passed;
      const badge = passed
        ? `<span class="badge badge-solid">PASS</span>`
        : `<span class="badge badge-outline">FAIL</span>`;
      const subtitle = isProg ? rec.entry_point : (rec.question || "").slice(0, 90);
      const reflections = (rec.trials || [])
        .filter((t) => t.reflection)
        .map((t) => `<div class="reflection-box"><strong>Trial ${t.trial}:</strong> ${esc(t.reflection)}</div>`)
        .join("");

      return `
        <details class="record-item">
          <summary>
            <span><strong class="mono">${esc(rec.task_id)}</strong> — ${esc(subtitle)}</span>
            <span class="mono">trials=${rec.num_trials} ${badge}</span>
          </summary>
          <div style="margin-top:10px">
            ${reflections || `<div class="muted" style="font-size:12px">Không có self-reflection trong phiên này.</div>`}
            <div class="sub-label">Đầu ra cuối cùng</div>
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

/* TAB 3: Dataset browser */
document.getElementById("browser-ds-select").addEventListener("change", (e) => {
  state.browserDataset = e.target.value;
  state.browserOffset = 0;
  loadDatasetBrowser();
});

let browserTimer = null;
document.getElementById("browser-search").addEventListener("input", () => {
  clearTimeout(browserTimer);
  browserTimer = setTimeout(() => {
    state.browserOffset = 0;
    loadDatasetBrowser();
  }, 200);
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
            <td class="num"><button type="button" class="btn-small open-task-btn" data-id="${esc(item.task_id)}">Mở thử</button></td>
          </tr>`;
      }
      return `
        <tr>
          <td class="mono">${esc(item.task_id)}</td>
          <td>${esc(item.question)}</td>
          <td class="mono">${esc(item.answer)}</td>
          <td class="mono">${esc(item.type)}</td>
          <td class="num"><button type="button" class="btn-small open-task-btn" data-id="${esc(item.task_id)}">Mở thử</button></td>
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
      // Switch to Runner tab and load this exact task
      document.querySelector('.nav-tab[data-tab="runner"]').click();
      document.getElementById("use-custom").checked = false;
      const targetDomain = isProg ? "programming" : "reasoning";
      state.domain = targetDomain;
      document.querySelectorAll("#domain-switch .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.domain === targetDomain);
      });
      document.getElementById("memory-cap").value = isProg ? "1" : "3";
      document.getElementById("max-trials").value = isProg ? "3" : "4";
      if (isProg) {
        document.getElementById("prog-dataset").value = state.browserDataset;
      }
      syncModeControls();
      document.getElementById("task-filter").value = tid;
      await loadTaskList(tid);
    });
  });
}

init();
