(() => {
  "use strict";

  const MAX_CHARS = 10000;
  const DONUT_CIRCUMFERENCE = 2 * Math.PI * 46; // ~289.03

  const VIEW_META = {
    dashboard: ["Dashboard", "AI-Powered Fake Review Detection Overview"],
    detector: ["Review Detector", "Single Review Check with Explainable AI"],
    batch: ["CSV Batch Detection", "Upload CSV datasets & generate PDF / CSV reports"],
    history: ["Review History", "Your private SQLite prediction history"],
    datasets: ["Dataset Manager", "Schema inspection, label validation & Kaggle datasets"],
  };

  const SAMPLE_REVIEWS = [
    {
      label: "Notebook sample",
      text: "Amazing product! Excellent quality. Highly recommended!",
    },
    {
      label: "Detailed feedback",
      text: "Bought this kettle last month and the lid hinge cracked after three weeks of daily boiling. Customer service replied in two days and sent a replacement lid, which fits much tighter now.",
    },
    {
      label: "Repetitive praise",
      text: "Love this! Well made, sturdy, and very comfortable. I love it! Very pretty.",
    },
    {
      label: "Generic 5-star hype",
      text: "Great product! Great quality! Great price! Five stars! Love it so much, definitely buy this again and tell all my friends!",
    },
  ];

  const ICONS = {
    genuine: `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>`,
    fake: `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
  };

  const state = {
    user: null,
    authMode: "login",
    activeView: "dashboard",
    activeBatchJobId: null,
    batchPage: 1,
    datasetsCache: [],
  };

  // Utility helpers
  const $ = (id) => document.getElementById(id);

  function escapeText(value) {
    return String(value ?? "");
  }

  let toastTimer = null;
  function showToast(message) {
    const toast = $("toast");
    toast.textContent = message;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.hidden = true;
    }, 3200);
  }

  function showBoxError(id, msg) {
    const el = $(id);
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.hidden = false;
    }
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.error || `Request failed (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  // Navigation
  function switchView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
    document.querySelectorAll(".nav-item").forEach((el) => el.classList.remove("active"));

    const viewEl = $(`view-${viewName}`);
    if (viewEl) viewEl.classList.add("active");

    const navBtn = document.querySelector(`.nav-item[data-view="${viewName}"]`);
    if (navBtn) navBtn.classList.add("active");

    const [title, subtitle] = VIEW_META[viewName] || ["HONEST_REVIEWER", ""];
    $("pageTitle").textContent = title;
    $("pageSubtitle").textContent = subtitle;

    // Close mobile sidebar
    $("sidebar").classList.remove("open");
    $("sidebarBackdrop").hidden = true;

    // Refresh view data
    if (viewName === "dashboard") loadDashboard();
    if (viewName === "history") loadHistory();
    if (viewName === "batch") loadBatchJobs();
    if (viewName === "datasets") loadDatasets();
  }

  // Auth UI
  function updateAuthUI() {
    const isAuth = Boolean(state.user);
    $("guestAuthArea").hidden = isAuth;
    $("userMenuArea").hidden = !isAuth;
    $("batchAuthGate").hidden = isAuth;
    $("historyAuthGate").hidden = isAuth;

    if (isAuth) {
      $("userName").textContent = state.user.full_name;
      $("userEmail").textContent = state.user.email;
      $("userAvatar").textContent = (state.user.full_name || "U").trim().charAt(0).toUpperCase();
    }
  }

  function openAuthModal(mode = "login") {
    state.authMode = mode;
    showBoxError("authError", "");
    const isReg = mode === "register";
    $("authModalTitle").textContent = isReg
      ? "Create your HONEST_REVIEWER account"
      : "Sign in to HONEST_REVIEWER";
    $("fullNameGroup").hidden = !isReg;
    $("authSubmitBtn").textContent = isReg ? "Create Account" : "Sign In";
    $("authPassword").setAttribute("autocomplete", isReg ? "new-password" : "current-password");
    document.querySelectorAll(".auth-tab").forEach((t) => {
      t.classList.toggle("active", t.dataset.authTab === mode);
    });
    $("authModal").hidden = false;
  }

  function closeAuthModal() {
    $("authModal").hidden = true;
    showBoxError("authError", "");
  }

  async function checkAuth() {
    try {
      const data = await apiJson("/api/auth/me");
      state.user = data.user || null;
    } catch {
      state.user = null;
    }
    updateAuthUI();
  }

  async function checkHealth() {
    try {
      await apiJson("/api/health");
      $("healthDot").classList.remove("offline");
      $("healthText").textContent = "Model Ready";
    } catch {
      $("healthDot").classList.add("offline");
      $("healthText").textContent = "Server Offline";
    }
  }

  // Dashboard
  function renderDonut(genuineCount, fakeCount) {
    const total = genuineCount + fakeCount;
    const gCircle = $("dashDonutGenuine");
    const fCircle = $("dashDonutFake");

    if (total === 0) {
      gCircle.style.strokeDasharray = `0 ${DONUT_CIRCUMFERENCE}`;
      fCircle.style.strokeDasharray = `0 ${DONUT_CIRCUMFERENCE}`;
      $("dashDonutTotal").textContent = "0";
      return;
    }

    const gLen = (genuineCount / total) * DONUT_CIRCUMFERENCE;
    const fLen = (fakeCount / total) * DONUT_CIRCUMFERENCE;

    gCircle.style.strokeDasharray = `${gLen} ${DONUT_CIRCUMFERENCE}`;
    gCircle.style.strokeDashoffset = "0";

    fCircle.style.strokeDasharray = `${fLen} ${DONUT_CIRCUMFERENCE}`;
    fCircle.style.strokeDashoffset = `${-gLen}`;

    $("dashDonutTotal").textContent = total.toLocaleString();
  }

  async function loadDashboard() {
    try {
      const data = await apiJson("/api/dashboard");
      const s = data.stats;
      const total = s.combined_total;
      const fakePct = total ? ((s.combined_fake / total) * 100).toFixed(1) : "0.0";
      const genPct = total ? ((s.combined_genuine / total) * 100).toFixed(1) : "0.0";

      $("kpiTotal").textContent = total.toLocaleString();
      $("kpiTotalSub").textContent = data.authenticated
        ? `${s.single_checks} single · ${s.batch_reviews_analyzed.toLocaleString()} batch`
        : "Sign in to save personal stats";
      $("kpiFake").textContent = s.combined_fake.toLocaleString();
      $("kpiFakePct").textContent = `${fakePct}% of analyzed`;
      $("kpiGenuine").textContent = s.combined_genuine.toLocaleString();
      $("kpiGenuinePct").textContent = `${genPct}% of analyzed`;
      $("kpiDatasets").textContent = s.datasets_count.toLocaleString();

      renderDonut(s.combined_genuine, s.combined_fake);
      $("dashLegendGenuine").textContent = `${s.combined_genuine.toLocaleString()} (${genPct}%)`;
      $("dashLegendFake").textContent = `${s.combined_fake.toLocaleString()} (${fakePct}%)`;
      $("dashLegendJobs").textContent = s.batch_jobs.toLocaleString();
      $("dashLegendConf").textContent = `${s.single_avg_confidence.toFixed(1)}%`;

      const listEl = $("dashRecentList");
      listEl.innerHTML = "";
      if (!data.authenticated) {
        const p = document.createElement("p");
        p.className = "empty-state";
        p.textContent = "Sign in to track your saved predictions and CSV batch reports.";
        listEl.appendChild(p);
        return;
      }

      if (!data.recent_predictions.length && !data.recent_jobs.length) {
        const p = document.createElement("p");
        p.className = "empty-state";
        p.textContent = "No activity yet. Analyze a review or upload a CSV to get started!";
        listEl.appendChild(p);
        return;
      }

      data.recent_predictions.forEach((item) => {
        const div = document.createElement("div");
        div.className = "mini-item";
        const text = document.createElement("span");
        text.className = "mini-item-text";
        text.textContent = item.review_text;
        const badge = document.createElement("span");
        badge.className = `badge ${item.is_fake ? "badge-fake" : "badge-genuine"}`;
        badge.textContent = `${item.is_fake ? "Fake" : "Genuine"} · ${item.confidence.toFixed(1)}%`;
        div.appendChild(text);
        div.appendChild(badge);
        listEl.appendChild(div);
      });
    } catch {
      // Quiet fail on dashboard load
    }
  }

  // Single Review Detector + Explainable AI
  function renderSamplePills() {
    const container = $("samplePills");
    container.innerHTML = "";
    SAMPLE_REVIEWS.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-pill";
      btn.textContent = sample.label;
      btn.addEventListener("click", () => {
        $("reviewInput").value = sample.text;
        updateCounters();
        showBoxError("singleError", "");
        $("reviewInput").focus();
      });
      container.appendChild(btn);
    });
  }

  function updateCounters() {
    const txt = $("reviewInput").value;
    const trimmed = txt.trim();
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    $("wordCount").textContent = `${words} ${words === 1 ? "word" : "words"}`;
    $("charCount").textContent = `${txt.length.toLocaleString()} / ${MAX_CHARS.toLocaleString()} chars`;
  }

  function renderXaiList(containerId, items, direction) {
    const el = $(containerId);
    el.innerHTML = "";
    if (!items || !items.length) {
      const empty = document.createElement("p");
      empty.className = "muted-small";
      empty.textContent = `No strong ${direction} signals matched the vocabulary.`;
      el.appendChild(empty);
      return;
    }

    const maxAbs = Math.max(...items.map((i) => Math.abs(i.impact)), 0.01);
    items.forEach((sig) => {
      const row = document.createElement("div");
      row.className = "xai-item";

      const head = document.createElement("div");
      head.className = "xai-row";
      const term = document.createElement("span");
      term.textContent = sig.term;
      const val = document.createElement("strong");
      val.className = direction === "fake" ? "text-fake" : "text-genuine";
      val.textContent = `${sig.impact > 0 ? "+" : "-"}${Math.abs(sig.impact).toFixed(3)}`;
      head.appendChild(term);
      head.appendChild(val);

      const track = document.createElement("div");
      track.className = "xai-bar-track";
      const fill = document.createElement("div");
      fill.className = `xai-bar-fill ${direction}`;
      fill.style.width = `${Math.min(100, (Math.abs(sig.impact) / maxAbs) * 100)}%`;
      track.appendChild(fill);

      row.appendChild(head);
      row.appendChild(track);
      el.appendChild(row);
    });
  }

  function renderSingleResult(data) {
    const isFake = Boolean(data.is_fake);
    const banner = $("verdictBanner");
    banner.classList.toggle("is-fake", isFake);
    banner.classList.toggle("is-genuine", !isFake);

    $("verdictIcon").innerHTML = isFake ? ICONS.fake : ICONS.genuine;
    $("verdictKicker").textContent = isFake
      ? "Model Class: CG (Computer-Generated)"
      : "Model Class: OR (Original)";
    $("verdictTitle").textContent = data.label;
    $("verdictDesc").textContent = isFake
      ? "Language patterns resemble computer-generated or deceptive reviews in the training data."
      : "Language patterns resemble genuine human-written product reviews in the training data.";
    $("verdictPct").textContent = `${Number(data.confidence).toFixed(1)}%`;

    const gPct = Number(data.probabilities.genuine || 0);
    const fPct = Number(data.probabilities.fake || 0);
    $("singleGenuinePct").textContent = `${gPct.toFixed(2)}%`;
    $("singleFakePct").textContent = `${fPct.toFixed(2)}%`;

    $("singleGenuineBar").style.width = "0%";
    $("singleFakeBar").style.width = "0%";
    $("singleResult").hidden = false;

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        $("singleGenuineBar").style.width = `${gPct}%`;
        $("singleFakeBar").style.width = `${fPct}%`;
      });
    });

    const exp = data.explanation || {};
    $("xaiVocabBadge").textContent = `${data.matched_vocab_count || 0} vocab matches`;
    renderXaiList("xaiFakeList", exp.fake_signals || [], "fake");
    renderXaiList("xaiGenuineList", exp.genuine_signals || [], "genuine");
    $("singleCleanedText").textContent = data.cleaned_text || "—";

    if (data.saved_to_history) {
      showToast("Prediction saved to your SQLite Review History.");
    }
  }

  // Review History
  async function loadHistory() {
    const body = $("historyTableBody");
    if (!state.user) {
      body.innerHTML = `<tr><td colspan="5" class="empty-cell">Sign in to view your saved history.</td></tr>`;
      return;
    }

    const q = $("historySearchInput").value.trim();
    const label = $("historyFilterSelect").value;
    try {
      const data = await apiJson(
        `/api/history?label=${encodeURIComponent(label)}&q=${encodeURIComponent(q)}`
      );
      body.innerHTML = "";
      if (!data.items.length) {
        body.innerHTML = `<tr><td colspan="5" class="empty-cell">No matching reviews in your history.</td></tr>`;
        return;
      }

      data.items.forEach((item) => {
        const tr = document.createElement("tr");

        const tdDate = document.createElement("td");
        tdDate.className = "mono-cell";
        tdDate.textContent = item.created_at;

        const tdPred = document.createElement("td");
        const badge = document.createElement("span");
        badge.className = `badge ${item.is_fake ? "badge-fake" : "badge-genuine"}`;
        badge.textContent = item.predicted_label;
        tdPred.appendChild(badge);

        const tdConf = document.createElement("td");
        tdConf.className = "mono-cell";
        tdConf.textContent = `${Number(item.confidence).toFixed(2)}%`;

        const tdText = document.createElement("td");
        tdText.className = "review-cell";
        tdText.textContent = item.review_text.slice(0, 180) + (item.review_text.length > 180 ? "..." : "");

        const tdAct = document.createElement("td");
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "link-btn text-fake";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          try {
            await apiJson(`/api/history/${item.id}`, { method: "DELETE" });
            showToast("History item deleted.");
            loadHistory();
          } catch (err) {
            showToast(err.message);
          }
        });
        tdAct.appendChild(delBtn);

        tr.append(tdDate, tdPred, tdConf, tdText, tdAct);
        body.appendChild(tr);
      });
    } catch (err) {
      showToast(err.message);
    }
  }

  // Batch CSV Detection & Reports
  async function loadBatchJobs() {
    const listEl = $("batchJobsList");
    if (!state.user) {
      listEl.innerHTML = `<p class="empty-state">Sign in to upload CSVs and view saved reports.</p>`;
      return;
    }

    try {
      const data = await apiJson("/api/batch/jobs");
      listEl.innerHTML = "";
      if (!data.jobs.length) {
        listEl.innerHTML = `<p class="empty-state">No batch reports yet. Upload a CSV above or run on deceptive-opinion.csv.</p>`;
        return;
      }

      data.jobs.forEach((job) => {
        const div = document.createElement("div");
        div.className = "job-item";

        const info = document.createElement("div");
        const name = document.createElement("strong");
        name.textContent = job.dataset_name;
        const meta = document.createElement("div");
        meta.className = "muted-small";
        meta.textContent = `${job.analyzed_reviews.toLocaleString()} analyzed · Fake ${job.fake_percentage}% · Genuine ${job.genuine_percentage}% · ${job.created_at}`;
        info.append(name, meta);

        const actions = document.createElement("div");
        actions.className = "btn-row";
        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "btn btn-outline btn-sm";
        openBtn.textContent = "View Report";
        openBtn.addEventListener("click", () => openBatchJob(job.id, 1));

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "link-btn text-fake";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          try {
            await apiJson(`/api/batch/jobs/${job.id}`, { method: "DELETE" });
            if (state.activeBatchJobId === job.id) {
              state.activeBatchJobId = null;
              $("batchReportContainer").hidden = true;
            }
            showToast("Batch report deleted.");
            loadBatchJobs();
          } catch (err) {
            showToast(err.message);
          }
        });

        actions.append(openBtn, delBtn);
        div.append(info, actions);
        listEl.appendChild(div);
      });
    } catch (err) {
      showToast(err.message);
    }
  }

  function renderBatchSummary(job) {
    $("batchReportContainer").hidden = false;
    $("batchReportTitle").textContent = `Report: ${job.dataset_name}`;
    $("batchReportMeta").textContent = `Review col: ${job.review_column} · Domain: ${job.domain_guess || "General"} · Analyzed ${job.created_at} UTC`;
    $("downloadCsvBtn").href = `/api/batch/jobs/${job.id}/download/csv`;
    $("downloadPdfBtn").href = `/api/batch/jobs/${job.id}/download/pdf`;

    $("bTotalRows").textContent = job.total_rows.toLocaleString();
    $("bSkippedFoot").textContent = `${job.skipped_reviews.toLocaleString()} skipped`;
    $("bFakeCount").textContent = job.fake_count.toLocaleString();
    $("bFakePct").textContent = `${Number(job.fake_percentage).toFixed(2)}%`;
    $("bGenuineCount").textContent = job.genuine_count.toLocaleString();
    $("bGenuinePct").textContent = `${Number(job.genuine_percentage).toFixed(2)}%`;
    $("bAvgConf").textContent = `${Number(job.avg_confidence).toFixed(2)}%`;
    $("bLabelStatus").textContent = job.has_authenticity_labels
      ? `Verified col: ${job.authenticity_column}`
      : "Unlabeled dataset";

    const warningsBox = $("batchWarningsBox");
    warningsBox.innerHTML = "";
    (job.warnings || []).forEach((w) => {
      const div = document.createElement("div");
      div.className = "warn-item";
      div.textContent = w;
      warningsBox.appendChild(div);
    });

    const evalBox = $("batchEvalBox");
    if (job.evaluation) {
      evalBox.hidden = false;
      $("bEvalAccBadge").textContent = `Accuracy: ${job.evaluation.accuracy.toFixed(2)}% (${job.evaluation.evaluated_count} rows)`;
      const tbody = $("bEvalTableBody");
      tbody.innerHTML = "";
      [job.evaluation.fake_class, job.evaluation.genuine_class].forEach((cls) => {
        const tr = document.createElement("tr");
        [cls.label, `${cls.precision.toFixed(2)}%`, `${cls.recall.toFixed(2)}%`, `${cls.f1.toFixed(2)}%`, String(cls.support)].forEach((val) => {
          const td = document.createElement("td");
          td.textContent = val;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    } else {
      evalBox.hidden = true;
    }
  }

  function renderBatchRows(rows) {
    const tbody = $("batchResultsBody");
    tbody.innerHTML = "";
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No rows match your filter.</td></tr>`;
      return;
    }

    rows.forEach((row) => {
      const tr = document.createElement("tr");

      const tdIdx = document.createElement("td");
      tdIdx.className = "mono-cell";
      tdIdx.textContent = row.row_index;

      const tdPred = document.createElement("td");
      const badge = document.createElement("span");
      if (row.is_fake === true) badge.className = "badge badge-fake";
      else if (row.is_fake === false) badge.className = "badge badge-genuine";
      else badge.className = "badge badge-warn";
      badge.textContent = row.predicted_label;
      tdPred.appendChild(badge);

      const tdConf = document.createElement("td");
      tdConf.className = "mono-cell";
      tdConf.textContent = row.confidence == null ? "—" : `${Number(row.confidence).toFixed(1)}%`;

      const tdTrue = document.createElement("td");
      tdTrue.className = "mono-cell";
      tdTrue.textContent = row.true_label || "—";

      const tdSig = document.createElement("td");
      tdSig.className = "mono-cell";
      tdSig.textContent = (row.top_signals || []).join(", ") || "—";

      const tdText = document.createElement("td");
      tdText.className = "review-cell";
      const txt = escapeText(row.original_text);
      tdText.textContent = txt.length > 160 ? txt.slice(0, 157) + "..." : txt;

      tr.append(tdIdx, tdPred, tdConf, tdTrue, tdSig, tdText);
      tbody.appendChild(tr);
    });
  }

  async function openBatchJob(jobId, page = 1) {
    state.activeBatchJobId = jobId;
    state.batchPage = page;
    const label = $("batchFilterSelect").value;
    const q = $("batchSearchInput").value.trim();

    try {
      const data = await apiJson(
        `/api/batch/jobs/${jobId}?page=${page}&per_page=25&label=${encodeURIComponent(label)}&q=${encodeURIComponent(q)}`
      );
      renderBatchSummary(data.job);
      renderBatchRows(data.rows);

      const pag = $("batchPagination");
      pag.innerHTML = "";
      const info = document.createElement("span");
      info.textContent = `Page ${data.pagination.page} of ${data.pagination.total_pages} (${data.pagination.total.toLocaleString()} matching rows)`;

      const btns = document.createElement("div");
      btns.className = "btn-row";
      const prev = document.createElement("button");
      prev.type = "button";
      prev.className = "btn btn-outline btn-sm";
      prev.textContent = "Previous";
      prev.disabled = data.pagination.page <= 1;
      prev.addEventListener("click", () => openBatchJob(jobId, page - 1));

      const next = document.createElement("button");
      next.type = "button";
      next.className = "btn btn-outline btn-sm";
      next.textContent = "Next";
      next.disabled = data.pagination.page >= data.pagination.total_pages;
      next.addEventListener("click", () => openBatchJob(jobId, page + 1));

      btns.append(prev, next);
      pag.append(info, btns);
    } catch (err) {
      showBoxError("batchError", err.message);
    }
  }

  async function uploadBatchCsv(file) {
    if (!state.user) {
      openAuthModal("login");
      return;
    }
    showBoxError("batchError", "");
    $("batchLoading").hidden = false;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const data = await apiJson("/api/batch/upload", { method: "POST", body: formData });
      showToast(`Analyzed ${data.job.analyzed_reviews.toLocaleString()} reviews from ${data.job.dataset_name}.`);
      await loadBatchJobs();
      await openBatchJob(data.job.id, 1);
    } catch (err) {
      showBoxError("batchError", err.message);
    } finally {
      $("batchLoading").hidden = true;
      $("batchFileInput").value = "";
    }
  }

  // Dataset Manager
  async function loadDatasets() {
    const grid = $("datasetsGrid");
    showBoxError("datasetError", "");
    try {
      const data = await apiJson("/api/datasets");
      state.datasetsCache = data.datasets;
      grid.innerHTML = "";

      data.datasets.forEach((ds) => {
        const meta = ds.metadata || {};
        const card = document.createElement("article");
        card.className = "dataset-card";

        const head = document.createElement("div");
        head.className = "dataset-card-head";
        const name = document.createElement("h4");
        name.className = "dataset-name";
        name.textContent = ds.name;
        const badge = document.createElement("span");
        if (ds.source_type === "original_training") {
          badge.className = "badge badge-blue";
          badge.textContent = "Original Training";
        } else if (ds.source_type === "project_dataset") {
          badge.className = "badge badge-purple";
          badge.textContent = "Kaggle Dataset";
        } else {
          badge.className = "badge badge-genuine";
          badge.textContent = "Uploaded";
        }
        head.append(name, badge);

        const stats = document.createElement("div");
        stats.className = "dataset-stats";
        [
          [ds.row_count.toLocaleString(), "Rows"],
          [String(ds.column_count), "Columns"],
          [String(ds.total_missing), "Missing"],
        ].forEach(([val, lbl]) => {
          const box = document.createElement("div");
          box.className = "ds-stat";
          const st = document.createElement("strong");
          st.textContent = val;
          const sp = document.createElement("span");
          sp.textContent = lbl;
          box.append(st, sp);
          stats.appendChild(box);
        });

        const metaList = document.createElement("div");
        metaList.className = "ds-meta-list";
        const lines = [
          `Path: ${ds.file_path} (${formatBytes(meta.file_size_bytes)})`,
          `Text Column: ${ds.review_column || "Not detected"} · Avg ${meta.avg_words || 0} words`,
          `Authenticity Labels: ${ds.has_authenticity_labels ? ds.authenticity_column : "None (Unlabeled)"}`,
          `Sentiment Cols (ignored): ${(ds.sentiment_columns || []).join(", ") || "None"}`,
          `Duplicates: ${ds.duplicate_rows} · Empty after clean: ${meta.empty_after_clean || 0}`,
          `Compatibility: ${meta.compatibility || "Verify separately"}`,
        ];
        lines.forEach((line) => {
          const p = document.createElement("div");
          p.textContent = line;
          metaList.appendChild(p);
        });

        const actions = document.createElement("div");
        actions.className = "btn-row";
        if (ds.source_type !== "original_training") {
          const runBtn = document.createElement("button");
          runBtn.type = "button";
          runBtn.className = "btn btn-primary btn-sm";
          runBtn.textContent = "Run Batch Analysis";
          runBtn.addEventListener("click", async () => {
            if (!state.user) {
              openAuthModal("login");
              return;
            }
            switchView("batch");
            $("batchLoading").hidden = false;
            showBoxError("batchError", "");
            try {
              const out = await apiJson(`/api/datasets/${ds.id}/analyze`, { method: "POST" });
              showToast(`Completed analysis on ${ds.name}.`);
              await loadBatchJobs();
              await openBatchJob(out.job.id, 1);
            } catch (err) {
              showBoxError("batchError", err.message);
            } finally {
              $("batchLoading").hidden = true;
            }
          });
          actions.appendChild(runBtn);
        } else {
          const tag = document.createElement("span");
          tag.className = "badge badge-warn";
          tag.textContent = "Protected Original (Read-Only)";
          actions.appendChild(tag);
        }

        if (!ds.is_protected && state.user) {
          const delBtn = document.createElement("button");
          delBtn.type = "button";
          delBtn.className = "link-btn text-fake";
          delBtn.textContent = "Remove";
          delBtn.addEventListener("click", async () => {
            try {
              await apiJson(`/api/datasets/${ds.id}`, { method: "DELETE" });
              showToast("Dataset removed.");
              loadDatasets();
            } catch (err) {
              showBoxError("datasetError", err.message);
            }
          });
          actions.appendChild(delBtn);
        }

        card.append(head, stats, metaList, actions);
        grid.appendChild(card);
      });
    } catch (err) {
      showBoxError("datasetError", err.message);
    }
  }

  // Event bindings
  function bindEvents() {
    // Sidebar nav & shortcut buttons
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.goto));
    });

    // Mobile drawer
    $("mobileMenuBtn").addEventListener("click", () => {
      $("sidebar").classList.add("open");
      $("sidebarBackdrop").hidden = false;
    });
    $("sidebarBackdrop").addEventListener("click", () => {
      $("sidebar").classList.remove("open");
      $("sidebarBackdrop").hidden = true;
    });

    // Auth buttons & modal
    $("openLoginBtn").addEventListener("click", () => openAuthModal("login"));
    $("openRegisterBtn").addEventListener("click", () => openAuthModal("register"));
    $("batchSignInBtn").addEventListener("click", () => openAuthModal("login"));
    $("historySignInBtn").addEventListener("click", () => openAuthModal("login"));
    $("closeAuthModal").addEventListener("click", closeAuthModal);
    $("authModal").addEventListener("click", (e) => {
      if (e.target === $("authModal")) closeAuthModal();
    });

    document.querySelectorAll(".auth-tab").forEach((tab) => {
      tab.addEventListener("click", () => openAuthModal(tab.dataset.authTab));
    });

    $("authForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBoxError("authError", "");
      const email = $("authEmail").value.trim();
      const password = $("authPassword").value;
      const full_name = $("authFullName").value.trim();

      const endpoint = state.authMode === "register" ? "/api/auth/register" : "/api/auth/login";
      const body = state.authMode === "register" ? { full_name, email, password } : { email, password };

      $("authSubmitBtn").disabled = true;
      try {
        const data = await apiJson(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        state.user = data.user;
        updateAuthUI();
        closeAuthModal();
        $("authForm").reset();
        showToast(data.message);
        switchView(state.activeView);
      } catch (err) {
        showBoxError("authError", err.message);
      } finally {
        $("authSubmitBtn").disabled = false;
      }
    });

    $("logoutBtn").addEventListener("click", async () => {
      await apiJson("/api/auth/logout", { method: "POST" });
      state.user = null;
      state.activeBatchJobId = null;
      $("batchReportContainer").hidden = true;
      updateAuthUI();
      showToast("Signed out.");
      switchView(state.activeView);
    });

    // Single review detector
    $("reviewInput").addEventListener("input", updateCounters);
    $("reviewInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        $("singleForm").requestSubmit();
      }
    });
    $("singleClearBtn").addEventListener("click", () => {
      $("reviewInput").value = "";
      updateCounters();
      showBoxError("singleError", "");
      $("singleResult").hidden = true;
    });
    $("singleForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBoxError("singleError", "");
      const review = $("reviewInput").value.trim();
      if (!review) {
        showBoxError("singleError", "Please enter a product review before clicking Check Review.");
        return;
      }

      $("singleSubmitBtn").disabled = true;
      $("singleSpinner").hidden = false;
      $("singleBtnLabel").textContent = "Analyzing...";
      try {
        const data = await apiJson("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ review }),
        });
        renderSingleResult(data);
      } catch (err) {
        showBoxError("singleError", err.message);
      } finally {
        $("singleSubmitBtn").disabled = false;
        $("singleSpinner").hidden = true;
        $("singleBtnLabel").textContent = "Check Review";
      }
    });

    // Batch CSV dropzone & controls
    const dropzone = $("batchDropzone");
    $("batchChooseBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      $("batchFileInput").click();
    });
    dropzone.addEventListener("click", () => $("batchFileInput").click());
    $("batchFileInput").addEventListener("change", (e) => {
      if (e.target.files[0]) uploadBatchCsv(e.target.files[0]);
    });
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer.files[0]) uploadBatchCsv(e.dataTransfer.files[0]);
    });

    $("quickAnalyzeDeceptiveBtn").addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!state.user) {
        openAuthModal("login");
        return;
      }
      if (!state.datasetsCache.length) await loadDatasets();
      const target = state.datasetsCache.find((d) => d.name.toLowerCase().includes("deceptive"));
      if (!target) {
        showBoxError("batchError", "deceptive-opinion.csv was not found in datasets/.");
        return;
      }
      showBoxError("batchError", "");
      $("batchLoading").hidden = false;
      try {
        const out = await apiJson(`/api/datasets/${target.id}/analyze`, { method: "POST" });
        showToast("Analyzed deceptive-opinion.csv with your original model.");
        await loadBatchJobs();
        await openBatchJob(out.job.id, 1);
      } catch (err) {
        showBoxError("batchError", err.message);
      } finally {
        $("batchLoading").hidden = true;
      }
    });

    $("refreshJobsBtn").addEventListener("click", loadBatchJobs);
    $("batchFilterSelect").addEventListener("change", () => {
      if (state.activeBatchJobId) openBatchJob(state.activeBatchJobId, 1);
    });
    let batchSearchTimer = null;
    $("batchSearchInput").addEventListener("input", () => {
      clearTimeout(batchSearchTimer);
      batchSearchTimer = setTimeout(() => {
        if (state.activeBatchJobId) openBatchJob(state.activeBatchJobId, 1);
      }, 280);
    });

    // History controls
    $("historyFilterSelect").addEventListener("change", loadHistory);
    let histTimer = null;
    $("historySearchInput").addEventListener("input", () => {
      clearTimeout(histTimer);
      histTimer = setTimeout(loadHistory, 260);
    });
    $("clearAllHistoryBtn").addEventListener("click", async () => {
      if (!state.user) return;
      if (!confirm("Delete all saved single-review checks from your history?")) return;
      try {
        await apiJson("/api/history", { method: "DELETE" });
        showToast("Review history cleared.");
        loadHistory();
      } catch (err) {
        showToast(err.message);
      }
    });

    // Dataset upload
    $("uploadDatasetBtn").addEventListener("click", () => {
      if (!state.user) {
        openAuthModal("login");
        return;
      }
      $("datasetUploadInput").click();
    });
    $("datasetUploadInput").addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      showBoxError("datasetError", "");
      const fd = new FormData();
      fd.append("file", file);
      try {
        await apiJson("/api/datasets/upload", { method: "POST", body: fd });
        showToast(`Dataset '${file.name}' added and inspected.`);
        loadDatasets();
      } catch (err) {
        showBoxError("datasetError", err.message);
      } finally {
        e.target.value = "";
      }
    });
  }

  // Boot
  async function init() {
    renderSamplePills();
    updateCounters();
    bindEvents();
    await Promise.all([checkHealth(), checkAuth()]);
    loadDashboard();
    loadDatasets();
  }

  init();
})();
