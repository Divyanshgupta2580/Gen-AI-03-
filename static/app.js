(() => {
  const fileInput = document.getElementById("fileInput");
  const dropzone = document.getElementById("dropzone");
  const uploadStatus = document.getElementById("uploadStatus");
  const docCount = document.getElementById("docCount");
  const docList = document.getElementById("docList");
  const analysisPanel = document.getElementById("analysisPanel");
  const docStats = document.getElementById("docStats");
  const docTopics = document.getElementById("docTopics");
  const docSections = document.getElementById("docSections");
  const docSummary = document.getElementById("docSummary");
  const activeDocTitle = document.getElementById("activeDocTitle");
  const activeDocMeta = document.getElementById("activeDocMeta");
  const quickActions = document.getElementById("quickActions");
  const chatMessages = document.getElementById("chatMessages");
  const chatForm = document.getElementById("chatForm");
  const questionInput = document.getElementById("questionInput");
  const askBtn = document.getElementById("askBtn");

  const llmProvider = document.getElementById("llmProvider");
  const apiKeyRow = document.getElementById("apiKeyRow");
  const modelRow = document.getElementById("modelRow");
  const llmApiKey = document.getElementById("llmApiKey");
  const llmModel = document.getElementById("llmModel");
  const topKInput = document.getElementById("topK");
  const topKVal = document.getElementById("topKVal");
  const minScoreInput = document.getElementById("minScore");
  const minScoreVal = document.getElementById("minScoreVal");

  const viewAllChunksBtn = document.getElementById("viewAllChunksBtn");
  const chunksModal = document.getElementById("chunksModal");
  const closeModalBtn = document.getElementById("closeModalBtn");
  const chunkFilterInput = document.getElementById("chunkFilterInput");
  const modalChunksList = document.getElementById("modalChunksList");

  let activeDocId = null;
  let cachedChunks = [];

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function highlightTerms(text, terms) {
    let html = escapeHtml(text);
    if (!terms || !terms.length) return html;
    const sorted = [...terms].sort((a, b) => b.length - a.length);
    for (const term of sorted) {
      if (term.length < 2) continue;
      const escapedTerm = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(`\\b(${escapedTerm}\\w*)`, "gi");
      html = html.replace(re, "<mark>$1</mark>");
    }
    return html;
  }

  function setStatus(msg, kind = "") {
    uploadStatus.textContent = msg;
    uploadStatus.className = `status-line ${kind}`.trim();
  }

  llmProvider.addEventListener("change", () => {
    const val = llmProvider.value;
    const needsLlm = val !== "local";
    apiKeyRow.hidden = !needsLlm || val === "ollama";
    modelRow.hidden = !needsLlm;
  });

  topKInput.addEventListener("input", () => {
    topKVal.textContent = topKInput.value;
  });

  minScoreInput.addEventListener("input", () => {
    minScoreVal.textContent = Number(minScoreInput.value).toFixed(2);
  });

  async function refreshDocList() {
    const resp = await fetch("/api/documents");
    const docs = await resp.json();
    docCount.textContent = docs.length;
    docList.innerHTML = "";

    if (!docs.length) {
      docList.innerHTML = '<li class="empty-hint">No documents uploaded yet.</li>';
      return;
    }

    for (const d of docs) {
      const li = document.createElement("li");
      li.className = `doc-item ${d.document_id === activeDocId ? "active" : ""}`;
      li.innerHTML = `
        <div style="min-width:0;flex:1">
          <div class="doc-item-name">${escapeHtml(d.filename)}</div>
          <div class="doc-item-meta">${escapeHtml(d.file_type.toUpperCase())} &middot; ${d.total_chunks} chunks &middot; ${d.total_words} words</div>
        </div>
        <button type="button" class="btn-delete" title="Delete document">&times;</button>
      `;
      li.addEventListener("click", (e) => {
        if (e.target.classList.contains("btn-delete")) return;
        selectDocument(d.document_id);
      });
      li.querySelector(".btn-delete").addEventListener("click", async () => {
        await fetch(`/api/documents/${d.document_id}`, { method: "DELETE" });
        if (activeDocId === d.document_id) {
          activeDocId = null;
          analysisPanel.hidden = true;
          quickActions.hidden = true;
          questionInput.disabled = true;
          askBtn.disabled = true;
          activeDocTitle.textContent = "Select or upload a document to begin";
          activeDocMeta.textContent = "Answers are strictly grounded in the uploaded document.";
        }
        await refreshDocList();
      });
      docList.appendChild(li);
    }
  }

  async function selectDocument(docId) {
    const resp = await fetch(`/api/documents/${docId}`);
    if (!resp.ok) return;
    const analysis = await resp.json();
    activeDocId = docId;

    analysisPanel.hidden = false;
    quickActions.hidden = false;
    questionInput.disabled = false;
    askBtn.disabled = false;

    activeDocTitle.textContent = analysis.filename;
    activeDocMeta.textContent = `Indexed ${analysis.total_chunks} chunks (${analysis.total_words} words) — ready for grounded Q&A.`;

    const stats = [
      ["Words", analysis.total_words.toLocaleString()],
      ["Chunks", analysis.total_chunks],
      ["Characters", analysis.total_chars.toLocaleString()],
      ["Pages", analysis.total_pages ?? "N/A"],
    ];
    docStats.innerHTML = stats
      .map(
        ([label, val]) =>
          `<div class="stat-box"><div class="stat-label">${escapeHtml(label)}</div><div class="stat-val">${escapeHtml(val)}</div></div>`
      )
      .join("");

    docTopics.innerHTML = analysis.key_topics.length
      ? analysis.key_topics.map((t) => `<span class="topic-tag">${escapeHtml(t)}</span>`).join("")
      : '<span class="empty-hint">No topics extracted</span>';

    docSections.innerHTML = analysis.sections.length
      ? analysis.sections.map((s) => `<li>${escapeHtml(s)}</li>`).join("")
      : '<li class="empty-hint">Single section</li>';

    docSummary.textContent = analysis.summary;

    await refreshDocList();
    questionInput.focus();
  }

  async function uploadFile(file) {
    if (!file) return;
    setStatus(`Analyzing "${file.name}"...`);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok) {
        setStatus(data.detail || "Upload failed.", "error");
        return;
      }
      setStatus(`Indexed "${data.filename}" (${data.total_chunks} chunks).`, "ok");
      chatMessages.innerHTML = "";
      await selectDocument(data.document_id);
    } catch (err) {
      const hint = err.message === "Failed to fetch"
        ? "Cannot reach server (is uvicorn running on port 8000?)"
        : err.message;
      setStatus(`Upload error: ${hint}`, "error");
    }
  }

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      uploadFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      uploadFile(e.dataTransfer.files[0]);
    }
  });

  function formatAnswerWithCitations(answerText, msgIndex) {
    let html = escapeHtml(answerText);
    html = html.replace(/\[(C\d+)\]/g, (_, cid) => {
      return `<button type="button" class="cite-btn" data-target="chunk-${msgIndex}-${cid}">[${cid}]</button>`;
    });
    return html;
  }

  let messageCounter = 0;

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "msg msg-user";
    div.textContent = text;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function appendBotMessage(data) {
    messageCounter += 1;
    const msgIdx = messageCounter;
    const wrapper = document.createElement("div");
    wrapper.className = "msg msg-bot";

    const statusBadge = data.answered
      ? '<span class="badge badge-grounded">Relevant Answer</span>'
      : '<span class="badge badge-rejected">Not Found in Document</span>';

    const confPct = Math.round((data.confidence || 0) * 100);
    const chunksHtml = (data.relevant_chunks || [])
      .map((rc) => {
        const c = rc.chunk;
        const pageLabel = c.page_number ? `Page ${c.page_number}` : "";
        const secLabel = c.section && c.section !== pageLabel ? c.section : "";
        const loc = [pageLabel, secLabel].filter(Boolean).join(" &middot; ");
        const termsText = rc.matched_terms && rc.matched_terms.length
          ? `Matched: ${rc.matched_terms.join(", ")}`
          : "";
        return `
          <div class="chunk-card" id="chunk-${msgIdx}-${escapeHtml(c.chunk_id)}">
            <div class="chunk-card-header">
              <div>
                <span class="chunk-id-badge">${escapeHtml(c.chunk_id)}</span>
                <span class="chunk-meta-info">${loc ? escapeHtml(loc) + " &middot; " : ""}Score: ${rc.score.toFixed(2)}</span>
              </div>
              <span class="chunk-meta-info">${escapeHtml(termsText)}</span>
            </div>
            <div class="chunk-text">${highlightTerms(c.text, rc.matched_terms)}</div>
          </div>
        `;
      })
      .join("");

    const m = data.metrics || { hits: 0, top_k: 4, hit_rate: 0, rrs: 0, correctness: 0, groundedness: 0 };
    const scoreClass = (val) => (val >= 0.7 ? "metric-good" : val >= 0.35 ? "metric-mid" : "metric-low");
    const metricsHtml = `
      <div class="metrics-bar" aria-label="Answer Evaluation Metrics">
        <div class="metric-item">
          <span class="metric-label">Hits</span>
          <span class="metric-value ${m.hits > 0 ? "metric-good" : "metric-low"}">${m.hits} / ${m.top_k}</span>
        </div>
        <div class="metric-item">
          <span class="metric-label">RRS</span>
          <span class="metric-value ${scoreClass(m.rrs)}">${Number(m.rrs).toFixed(2)}</span>
        </div>
        <div class="metric-item">
          <span class="metric-label">Correctness</span>
          <span class="metric-value ${scoreClass(m.correctness)}">${Math.round(m.correctness * 100)}%</span>
        </div>
        <div class="metric-item">
          <span class="metric-label">Groundedness</span>
          <span class="metric-value ${scoreClass(m.groundedness)}">${Math.round(m.groundedness * 100)}%</span>
        </div>
      </div>
    `;

    wrapper.innerHTML = `
      <div class="bot-meta">
        ${statusBadge}
        <span class="badge badge-mode">Mode: ${escapeHtml(data.mode)}</span>
        <span class="badge badge-mode">Confidence: ${confPct}%</span>
      </div>
      <div class="bot-answer">${formatAnswerWithCitations(data.answer, msgIdx)}</div>
      ${metricsHtml}
      ${
        chunksHtml
          ? `<div class="chunks-section">
               <div class="chunks-title">Relevant Supporting Chunks (${data.relevant_chunks.length})</div>
               ${chunksHtml}
             </div>`
          : ""
      }
    `;

    wrapper.querySelectorAll(".cite-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = document.getElementById(btn.dataset.target);
        if (!target) return;
        wrapper.querySelectorAll(".chunk-card").forEach((el) => el.classList.remove("highlighted"));
        target.classList.add("highlighted");
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });

    chatMessages.appendChild(wrapper);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  async function submitQuestion(question) {
    if (!activeDocId || !question.trim()) return;
    appendUserMessage(question);
    questionInput.value = "";
    askBtn.disabled = true;

    const payload = {
      document_id: activeDocId,
      question: question.trim(),
      top_k: Number(topKInput.value),
      min_score: Number(minScoreInput.value),
      llm_provider: llmProvider.value === "local" ? null : llmProvider.value,
      llm_api_key: llmApiKey.value.trim() || null,
      llm_model: llmModel.value.trim() || null,
    };

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        appendBotMessage({
          answered: false,
          mode: "error",
          confidence: 0,
          answer: data.detail || "Failed to process question.",
          relevant_chunks: [],
        });
      } else {
        appendBotMessage(data);
      }
    } catch (err) {
      appendBotMessage({
        answered: false,
        mode: "error",
        confidence: 0,
        answer: `Network error: ${err.message}`,
        relevant_chunks: [],
      });
    } finally {
      askBtn.disabled = false;
      questionInput.focus();
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion(questionInput.value);
  });

  quickActions.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      submitQuestion(chip.dataset.q);
    });
  });

  function renderModalChunks(chunks) {
    if (!chunks.length) {
      modalChunksList.innerHTML = '<p class="empty-hint">No matching chunks.</p>';
      return;
    }
    modalChunksList.innerHTML = chunks
      .map((c) => {
        const meta = [c.page_number ? `Page ${c.page_number}` : "", c.section || ""]
          .filter(Boolean)
          .join(" &middot; ");
        return `
          <div class="chunk-card">
            <div class="chunk-card-header">
              <span class="chunk-id-badge">${escapeHtml(c.chunk_id)}</span>
              <span class="chunk-meta-info">${escapeHtml(meta)} &middot; ${c.word_count} words</span>
            </div>
            <div class="chunk-text">${escapeHtml(c.text)}</div>
          </div>
        `;
      })
      .join("");
  }

  viewAllChunksBtn.addEventListener("click", async () => {
    if (!activeDocId) return;
    const resp = await fetch(`/api/documents/${activeDocId}/chunks`);
    cachedChunks = await resp.json();
    chunkFilterInput.value = "";
    renderModalChunks(cachedChunks);
    chunksModal.showModal();
  });

  closeModalBtn.addEventListener("click", () => chunksModal.close());
  chunkFilterInput.addEventListener("input", () => {
    const q = chunkFilterInput.value.toLowerCase().trim();
    if (!q) {
      renderModalChunks(cachedChunks);
      return;
    }
    renderModalChunks(
      cachedChunks.filter(
        (c) =>
          c.text.toLowerCase().includes(q) ||
          (c.section && c.section.toLowerCase().includes(q)) ||
          c.chunk_id.toLowerCase().includes(q)
      )
    );
  });

  refreshDocList();
})();
