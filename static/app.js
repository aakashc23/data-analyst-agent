/*
 * static/app.js — browser app for the Data Analyst Agent.
 *
 * State kept in localStorage:
 *   daa_session  current session id
 *   daa_dataset  active dataset {id, name, rows, columns}
 *   daa_recent   recent chats [{id, title, updated}]
 *   daa_key      access key (only when the server requires one)
 *   daa_theme    "light" | "dark"
 */
(function () {
  "use strict";

  var esc = Markdown.escapeHtml;
  var $ = function (id) { return document.getElementById(id); };

  var els = {
    thread: $("thread"), messages: $("messages"), input: $("input"), send: $("sendBtn"),
    composer: $("composer"), chip: $("composerChip"), fileInput: $("fileInput"),
    datasetSlot: $("datasetSlot"), recentList: $("recentList"), chatTitle: $("chatTitle"),
    statusDot: $("statusDot"), statusText: $("statusText"), keyBtn: $("keyBtn"),
    themeBtn: $("themeBtn"), keyModal: $("keyModal"), keyInput: $("keyInput"),
    lightbox: $("lightbox"), lightboxImg: $("lightboxImg"), lightboxDownload: $("lightboxDownload"),
    toasts: $("toasts")
  };

  var store = {
    get: function (k, fallback) {
      try { var v = localStorage.getItem(k); return v === null ? fallback : JSON.parse(v); }
      catch (e) { return fallback; }
    },
    set: function (k, v) {
      if (v === null || v === undefined) localStorage.removeItem(k);
      else localStorage.setItem(k, JSON.stringify(v));
    }
  };

  var state = {
    sessionId: store.get("daa_session", null),
    dataset: store.get("daa_dataset", null),
    recent: store.get("daa_recent", []),
    accessKey: store.get("daa_key", ""),
    keyRequired: false,
    busy: false
  };

  function icon(name, size) {
    size = size || 16;
    return '<svg width="' + size + '" height="' + size + '"><use href="#i-' + name + '"/></svg>';
  }

  // ── Networking ───────────────────────────────────────────────────────────

  function api(path, options) {
    options = options || {};
    var headers = Object.assign({}, options.headers || {});
    if (state.accessKey) headers["X-Access-Key"] = state.accessKey;
    return fetch(path, Object.assign({}, options, { headers: headers })).then(function (r) {
      if (r.status === 401) {
        openKeyModal();
        var err = new Error("An access key is required.");
        err.status = 401;
        throw err;
      }
      return r;
    });
  }

  function readJson(r) {
    return r.json().catch(function () { return {}; }).then(function (data) {
      if (!r.ok) {
        var detail = typeof data.detail === "string" ? data.detail : "Request failed (HTTP " + r.status + ")";
        var err = new Error(detail);
        err.status = r.status;
        throw err;
      }
      return data;
    });
  }

  // ── Toasts ───────────────────────────────────────────────────────────────

  function toast(message, kind) {
    var t = document.createElement("div");
    t.className = "toast" + (kind === "bad" ? " bad" : "");
    t.textContent = message;
    els.toasts.appendChild(t);
    setTimeout(function () { t.remove(); }, kind === "bad" ? 9000 : 3800);
  }

  // ── Rendering: messages ──────────────────────────────────────────────────

  function scrollToBottom() {
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  // Long answers are read from the top, so bring the start of the new message into view
  function scrollToStart(el) {
    els.messages.scrollTop = Math.max(0, el.offsetTop - els.thread.offsetTop - 12);
  }

  function clearThread() {
    els.thread.innerHTML = "";
  }

  function removeWelcome() {
    var w = els.thread.querySelector(".welcome");
    if (w) w.remove();
  }

  function addUser(text) {
    removeWelcome();
    var div = document.createElement("div");
    div.className = "msg user";
    div.innerHTML = '<div class="bubble"></div>';
    div.firstChild.textContent = text;
    els.thread.appendChild(div);
    scrollToBottom();
    return div;
  }

  function agentShell(extraClass) {
    removeWelcome();
    var div = document.createElement("div");
    div.className = "msg agent" + (extraClass ? " " + extraClass : "");
    div.innerHTML = '<div class="avatar">' + icon("spark", 16) + '</div><div class="body"><div class="card"></div></div>';
    els.thread.appendChild(div);
    return div;
  }

  function chartsHtml(urls) {
    if (!urls || !urls.length) return "";
    return '<div class="charts' + (urls.length === 1 ? " single" : "") + '">' + urls.map(function (u) {
      return '<button class="chart" type="button" data-src="' + esc(u) + '" title="Click to enlarge">' +
        '<img src="' + esc(u) + '" alt="Chart created by the agent" loading="lazy"></button>';
    }).join("") + "</div>";
  }

  function addAnswer(text, charts, meta) {
    var div = agentShell();
    var card = div.querySelector(".card");
    card.innerHTML = '<div class="md">' + Markdown.render(text || "_(no answer)_") + "</div>" + chartsHtml(charts);
    var footer = document.createElement("div");
    footer.className = "msg-footer";
    footer.innerHTML = '<button class="icon-btn copy-answer" type="button" title="Copy answer">' + icon("copy") + "</button>" +
      (meta ? '<span class="meta">' + esc(meta) + "</span>" : "");
    footer.querySelector(".copy-answer").addEventListener("click", function (e) {
      copyText(text, e.currentTarget);
    });
    div.querySelector(".body").appendChild(footer);
    scrollToStart(div);
    return div;
  }

  function addError(message) {
    var div = agentShell("error");
    div.querySelector(".card").textContent = message;
    scrollToBottom();
  }

  function addThinking(label) {
    var div = agentShell("pending");
    var card = div.querySelector(".card");
    card.innerHTML = '<div class="thinking"><span class="dots"><i></i><i></i><i></i></span>' +
      "<span>" + esc(label || "Analysing — the agent may write and run code a few times") + '</span><span class="elapsed">0s</span></div>';
    var started = Date.now();
    var el = card.querySelector(".elapsed");
    var timer = setInterval(function () { el.textContent = Math.round((Date.now() - started) / 1000) + "s"; }, 1000);
    scrollToBottom();
    return { remove: function () { clearInterval(timer); div.remove(); } };
  }

  function copyText(text, button) {
    var done = function () {
      if (!button) return;
      var old = button.innerHTML;
      button.innerHTML = button.classList.contains("icon-btn") ? icon("check") : "Copied";
      setTimeout(function () { button.innerHTML = old; }, 1400);
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(done, function () { toast("Could not copy", "bad"); });
    } else {
      var ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy"); done(); } catch (e) { toast("Could not copy", "bad"); }
      ta.remove();
    }
  }

  // ── Rendering: welcome screen ────────────────────────────────────────────

  // Problems the product solves, shown as "problem → what the agent does"
  var SOLVES = [
    { icon: "warn", title: "Messy data you can't trust",
      text: "Every upload gets an instant health check: duplicates, missing values, outliers, ID columns and typos are flagged before you analyse anything." },
    { icon: "code", title: "Hours of formulas and pandas",
      text: "Ask in plain English. The agent writes the Python, runs it on your real file and fixes its own errors when code fails." },
    { icon: "chart", title: "Charts take too long",
      text: "Ask for a chart and it appears in the chat, ready to enlarge or download as PNG. No spreadsheet wrangling." },
    { icon: "shield", title: "AI that invents numbers",
      text: "Answers come from code executed on your data, not from the model's memory. The code is shown, so you can check it." },
    { icon: "doc", title: "Findings that are hard to share",
      text: "One click turns the whole conversation, with answers and charts, into a Markdown report you can send or paste anywhere." },
    { icon: "lock", title: "Private by design",
      text: "Runs on your own server, behind an access key. Code runs in a sandbox with internet blocked, and it can use a local model too." }
  ];

  var STEPS = [
    { n: "1", title: "Upload", text: "CSV, Excel, JSON or Parquet up to 25 MB, or use the sample." },
    { n: "2", title: "Ask", text: "“Which region grew fastest?” “Why are returns rising?”" },
    { n: "3", title: "Get answers", text: "Numbers, charts, the code behind them and a shareable report." }
  ];

  // Generic prompts that work on any table; they use the sample if no file is loaded
  var PROMPT_GROUPS = [
    { label: "Explore", icon: "spark", prompts: [
      "Give me an overview of this dataset and the 3 most important insights",
      "Which columns are most strongly related to each other?"
    ]},
    { label: "Visualise", icon: "chart", prompts: [
      "Plot the most important trend over time as a line chart",
      "Show the biggest categories as a bar chart"
    ]},
    { label: "Clean", icon: "warn", prompts: [
      "Find duplicates, missing values and suspicious values, and tell me how to fix them",
      "Which rows look like data-entry mistakes?"
    ]},
    { label: "Explain", icon: "doc", prompts: [
      "Explain the main drivers of the key metric in simple terms",
      "Write a short executive summary of this data for my manager"
    ]}
  ];

  function renderWelcome() {
    clearThread();
    var w = document.createElement("div");
    w.className = "welcome";
    w.innerHTML =
      '<div class="welcome-badge">' + icon("spark", 13) + " AI data analyst · runs real Python on your files</div>" +
      "<h1>Your AI data analyst.<br><span class=\"grad\">Upload a file, ask anything.</span></h1>" +
      '<p class="lead">Turn a spreadsheet into answers, charts and a report in seconds, without writing formulas or code. ' +
      "Every number is computed by Python running on your actual data.</p>" +

      '<div class="start-cards">' +
      '<button class="start-card primary" type="button" data-action="upload"><span class="file-icon">' + icon("upload", 20) +
      '</span><span><span class="sc-title">Upload your data</span><span class="sc-sub">CSV, Excel, JSON or Parquet · or drop a file anywhere</span></span></button>' +
      '<button class="start-card" type="button" data-action="sample"><span class="file-icon">' + icon("table", 20) +
      '</span><span><span class="sc-title">Try it with sample data</span><span class="sc-sub">600 retail orders with real-world data problems</span></span></button>' +
      "</div>" +

      '<section class="w-section"><h2>What it solves</h2><div class="solves">' +
      SOLVES.map(function (s) {
        return '<div class="solve"><span class="solve-icon">' + icon(s.icon, 18) + "</span><div><strong>" + esc(s.title) +
          "</strong><p>" + esc(s.text) + "</p></div></div>";
      }).join("") + "</div></section>" +

      '<section class="w-section"><h2>How it works</h2><div class="steps">' +
      STEPS.map(function (s) {
        return '<div class="step"><span class="step-n">' + s.n + "</span><strong>" + esc(s.title) + "</strong><p>" + esc(s.text) + "</p></div>";
      }).join("") + "</div></section>" +

      '<section class="w-section"><h2>Try asking</h2><p class="w-note">Uses the sample dataset if you haven\u2019t uploaded one.</p>' +
      '<div class="prompt-groups">' +
      PROMPT_GROUPS.map(function (g) {
        return '<div class="prompt-group"><div class="pg-label">' + icon(g.icon, 14) + " " + esc(g.label) + "</div>" +
          g.prompts.map(function (q) {
            return '<button class="prompt-chip" type="button" data-needs-data="1">' + esc(q) + "</button>";
          }).join("") + "</div>";
      }).join("") + "</div></section>" +

      '<p class="w-foot">Built with FastAPI, MCP tool calling, pandas, matplotlib and ChromaDB memory · ' +
      '<button class="link-btn" type="button" data-action="about">What it can and can\u2019t do</button></p>';
    els.thread.appendChild(w);
    els.messages.scrollTop = 0;
  }

  // ── Rendering: dataset profile ───────────────────────────────────────────

  function fmt(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "number") return v.toLocaleString(undefined, { maximumFractionDigits: 2 });
    return esc(v);
  }

  function columnSummary(c) {
    if (c.kind === "numeric") return "mean " + fmt(c.mean) + " · median " + fmt(c.median) + " · " + fmt(c.min) + " – " + fmt(c.max);
    if (c.kind === "datetime") return fmt(c.min) + " → " + fmt(c.max);
    return (c.top_values || []).slice(0, 3).map(function (t) { return esc(t.value) + " (" + t.count + ")"; }).join(", ");
  }

  function renderProfile(name, p) {
    var rows = p.column_profiles.map(function (c) {
      return "<tr><td class=\"col-name\">" + esc(c.name) + '</td><td><span class="kind ' + c.kind + '">' + c.kind + "</span></td>" +
        '<td><div class="miss"><div class="miss-bar"><i style="width:' + Math.min(100, c.missing_pct) + '%"></i></div><span>' +
        c.missing_pct + "%</span></div></td>" +
        '<td class="num">' + c.unique.toLocaleString() + '</td><td class="col-summary">' + columnSummary(c) + "</td></tr>";
    }).join("");

    var corr = p.correlations.length
      ? '<div class="insight-row"><span class="label">Strongest correlations</span>' +
        p.correlations.slice(0, 3).map(function (c) {
          return '<span class="pill">' + esc(c.a) + " ↔ " + esc(c.b) + " · r = " + c.r + "</span>";
        }).join("") + "</div>"
      : "";

    var warn = p.warnings.length
      ? '<div class="warnings"><strong>' + icon("warn", 15) + " Data quality</strong><ul>" +
        p.warnings.map(function (w) { return "<li>" + esc(w) + "</li>"; }).join("") + "</ul></div>"
      : "";

    var cols = p.preview.length ? Object.keys(p.preview[0]) : [];
    var preview = cols.length
      ? '<details class="preview"><summary>Preview first ' + p.preview.length + ' rows</summary><div class="cols-table"><table><tr>' +
        cols.map(function (c) { return "<th>" + esc(c) + "</th>"; }).join("") + "</tr>" +
        p.preview.map(function (r) {
          return "<tr>" + cols.map(function (c) { return "<td>" + esc(r[c]) + "</td>"; }).join("") + "</tr>";
        }).join("") + "</table></div></details>"
      : "";

    var div = agentShell("profile");
    var scrollTarget = div;
    div.querySelector(".card").innerHTML =
      "<h3>" + esc(name) + '</h3><div class="profile-sub">Instant profile · computed without the AI model</div>' +
      '<div class="stats">' +
      '<div class="stat"><b>' + p.rows.toLocaleString() + "</b><span>rows</span></div>" +
      '<div class="stat"><b>' + p.columns + "</b><span>columns</span></div>" +
      '<div class="stat"><b>' + p.missing_cells.toLocaleString() + "</b><span>missing cells</span></div>" +
      '<div class="stat"><b>' + p.duplicate_rows.toLocaleString() + "</b><span>duplicate rows</span></div></div>" +
      '<div class="cols-table"><table><tr><th>Column</th><th>Type</th><th>Missing</th><th class="num">Unique</th><th>Summary</th></tr>' +
      rows + "</table></div>" + corr + warn + preview +
      '<div class="suggest-title">Try asking</div><div class="suggest">' +
      p.suggested_questions.map(function (q) {
        return '<button class="prompt-chip" type="button">' + esc(q) + "</button>";
      }).join("") + "</div>";
    scrollToStart(scrollTarget);
  }

  // ── Sidebar ──────────────────────────────────────────────────────────────

  function renderDataset() {
    var d = state.dataset;
    if (!d) {
      els.datasetSlot.innerHTML =
        '<div class="dropzone"><span class="file-icon" style="margin:0 auto">' + icon("upload", 18) + "</span>" +
        "<strong>Upload a dataset</strong>CSV · Excel · JSON · Parquet" +
        '<button class="btn btn-sm" type="button" data-action="upload">Choose file</button>' +
        '<div style="margin-top:8px"><button class="link-btn" type="button" data-action="sample">or try the sample dataset</button></div></div>';
      els.chip.classList.remove("on");
      els.chip.innerHTML = "";
      els.input.placeholder = "Ask a question about data…";
      return;
    }
    els.datasetSlot.innerHTML =
      '<div class="dataset-card"><div class="dataset-head"><span class="file-icon">' + icon("table", 18) + "</span>" +
      '<div style="min-width:0"><div class="dataset-name" title="' + esc(d.name) + '">' + esc(d.name) + "</div>" +
      '<div class="dataset-meta">' + (d.rows || 0).toLocaleString() + " rows · " + (d.columns || 0) + " columns</div></div></div>" +
      '<div class="dataset-actions"><button class="btn btn-sm" type="button" data-action="profile">View profile</button>' +
      '<button class="btn btn-sm" type="button" data-action="upload">Replace</button></div></div>';
    els.chip.classList.add("on");
    els.chip.innerHTML = '<span class="chip">' + icon("table", 13) + "<span>" + esc(d.name) + "</span>" +
      '<button type="button" data-action="clear-dataset" title="Stop using this dataset">' + icon("x", 13) + "</button></span>";
    els.input.placeholder = "Ask about " + d.name + "…";
  }

  function setDataset(d) {
    state.dataset = d;
    store.set("daa_dataset", d);
    renderDataset();
  }

  function renderRecent() {
    if (!state.recent.length) {
      els.recentList.innerHTML = '<li class="recent-empty">Your analyses will appear here.</li>';
      return;
    }
    els.recentList.innerHTML = state.recent.map(function (r) {
      return '<li><button class="recent-item' + (r.id === state.sessionId ? " active" : "") + '" type="button" data-session="' +
        esc(r.id) + '" title="' + esc(r.title) + '">' + esc(r.title) + "</button></li>";
    }).join("");
  }

  function rememberChat(id, firstQuestion) {
    var existing = state.recent.filter(function (r) { return r.id === id; })[0];
    var title = existing ? existing.title : firstQuestion.replace(/\s+/g, " ").slice(0, 60);
    state.recent = [{ id: id, title: title, updated: Date.now() }]
      .concat(state.recent.filter(function (r) { return r.id !== id; }))
      .slice(0, 20);
    store.set("daa_recent", state.recent);
    els.chatTitle.textContent = title;
    renderRecent();
  }

  function setSession(id) {
    state.sessionId = id;
    store.set("daa_session", id);
    var r = state.recent.filter(function (x) { return x.id === id; })[0];
    els.chatTitle.textContent = r ? r.title : "New analysis";
    renderRecent();
  }

  // ── Actions ──────────────────────────────────────────────────────────────

  function newChat() {
    setSession(null);
    renderWelcome();
    closeNav();
    els.input.focus();
  }

  function loadSession(id) {
    closeNav();
    setSession(id);
    clearThread();
    var pending = addThinking("Loading conversation");
    api("/sessions/" + encodeURIComponent(id) + "/history")
      .then(readJson)
      .then(function (entries) {
        pending.remove();
        if (!entries.length) {
          renderWelcome();
          toast("This conversation is no longer stored on the server.");
          state.recent = state.recent.filter(function (r) { return r.id !== id; });
          store.set("daa_recent", state.recent);
          setSession(null);
          return;
        }
        entries.forEach(function (e) {
          addUser(e.question);
          addAnswer(e.answer, e.charts, formatTime(e.time) + (e.dataset ? " · " + e.dataset : ""));
        });
      })
      .catch(function (err) {
        pending.remove();
        renderWelcome();
        if (err.status !== 401) toast(err.message, "bad");
      });
  }

  function formatTime(iso) {
    var d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  }

  function useDatasetResponse(data) {
    setDataset({ id: data.dataset_id, name: data.name, rows: data.profile.rows, columns: data.profile.columns });
    renderProfile(data.name, data.profile);
  }

  function uploadFile(file) {
    if (!file) return;
    closeNav();
    addUser("Uploaded " + file.name);
    var pending = addThinking("Reading and profiling " + file.name);
    var body = new FormData();
    body.append("file", file);
    api("/datasets", { method: "POST", body: body })
      .then(readJson)
      .then(function (data) { pending.remove(); useDatasetResponse(data); })
      .catch(function (err) { pending.remove(); addError("Upload failed: " + err.message); });
  }

  function loadSample() {
    closeNav();
    addUser("Load the sample dataset");
    var pending = addThinking("Loading and profiling the sample dataset");
    api("/datasets/sample", { method: "POST" })
      .then(readJson)
      .then(function (data) { pending.remove(); useDatasetResponse(data); })
      .catch(function (err) { pending.remove(); addError("Could not load the sample: " + err.message); });
  }

  function showProfile() {
    if (!state.dataset) return;
    closeNav();
    api("/datasets/" + state.dataset.id)
      .then(readJson)
      .then(function (data) { renderProfile(data.name, data.profile); })
      .catch(function (err) {
        if (err.status === 404) { setDataset(null); toast("That dataset is gone from the server. Upload it again.", "bad"); }
        else if (err.status !== 401) toast(err.message, "bad");
      });
  }

  // Data prompts from the welcome screen: load the sample first if nothing is loaded
  function askAboutData(question) {
    if (state.dataset) return ask(question);
    addUser("Load the sample dataset");
    var pending = addThinking("Loading the sample dataset");
    api("/datasets/sample", { method: "POST" })
      .then(readJson)
      .then(function (data) {
        pending.remove();
        setDataset({ id: data.dataset_id, name: data.name, rows: data.profile.rows, columns: data.profile.columns });
        addAnswer("Loaded **" + data.name + "** (" + data.profile.rows.toLocaleString() + " rows × " + data.profile.columns +
          " columns). Click **View profile** in the sidebar to see its health check.", [], "Sample dataset");
        ask(question);
      })
      .catch(function (err) { pending.remove(); addError("Could not load the sample: " + err.message); });
  }

  function ask(question) {
    question = (question || "").trim();
    if (!question || state.busy) return;
    state.busy = true;
    updateSend();
    addUser(question);
    var pending = addThinking();

    api("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: question, session_id: state.sessionId, dataset_id: state.dataset ? state.dataset.id : null })
    })
      .then(readJson)
      .then(function (data) {
        pending.remove();
        setSession(data.session_id);
        rememberChat(data.session_id, question);
        var meta = data.duration_seconds + "s · " + data.tool_calls_made + " tool call" + (data.tool_calls_made === 1 ? "" : "s") +
          (data.charts && data.charts.length ? " · " + data.charts.length + " chart" + (data.charts.length === 1 ? "" : "s") : "");
        addAnswer(data.response, data.charts, meta);
      })
      .catch(function (err) {
        pending.remove();
        if (err.status === 404 && state.dataset) {
          setDataset(null);
          addError("The dataset is no longer on the server (it may have restarted). Upload it again and re-ask.");
        } else if (err.status === 401) {
          addError("Enter the access key, then send your question again.");
        } else {
          addError(err.message || "Something went wrong.");
        }
      })
      .then(function () {
        state.busy = false;
        updateSend();
        els.input.focus();
      });
  }

  function downloadReport() {
    if (!state.sessionId) { toast("Ask at least one question first."); return; }
    api("/sessions/" + encodeURIComponent(state.sessionId) + "/report")
      .then(function (r) {
        if (!r.ok) throw new Error("Could not create the report (HTTP " + r.status + ")");
        return r.blob();
      })
      .then(function (blob) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "analysis-report-" + state.sessionId + ".md";
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
        toast("Report downloaded");
      })
      .catch(function (err) { if (err.status !== 401) toast(err.message, "bad"); });
  }

  // ── Health / theme / key ─────────────────────────────────────────────────

  function checkHealth() {
    fetch("/health").then(function (r) { return r.json(); }).then(function (h) {
      var chip = $("modelChip");
      chip.hidden = false;
      chip.className = "model-chip" + (h.llm_reachable ? "" : " bad");
      $("modelName").textContent = prettyModel(h.model);
      chip.title = h.llm_reachable ? "Answers by " + h.model + " (" + h.provider + ")" : (h.detail || "The language model is not reachable");
      if (!h.llm_reachable && h.detail) toast("AI model problem: " + h.detail, "bad");
      $("aboutModel").textContent = h.model + " via " + (h.provider === "openai" ? "an OpenAI-compatible API (e.g. Groq)" : "local Ollama");
      els.statusDot.className = "dot " + (h.llm_reachable ? "ok" : "bad");
      els.statusText.textContent = h.llm_reachable ? "Online" : "AI offline";
      els.statusText.parentElement.title = h.llm_reachable
        ? "Connected to " + h.model + " (" + h.provider + ")"
        : (h.detail || "The language model is not reachable. Check the server's LLM settings.");
      state.keyRequired = !!h.access_key_required;
      els.keyBtn.hidden = !state.keyRequired;
      if (state.keyRequired && !state.accessKey) openKeyModal();
    }).catch(function () {
      els.statusDot.className = "dot bad";
      els.statusText.textContent = "Server unreachable";
    });
  }

  // "llama-3.3-70b-versatile" → "Llama 3.3 70B", "openai/gpt-oss-120b" → "GPT-OSS 120B"
  function prettyModel(id) {
    var raw = String(id || "");
    var base = raw.split("/").pop().replace(/[-_](versatile|instant|preview|instruct|chat|it)$/i, "");
    if (!base) return raw;
    var words = base.split(/[-_]/).filter(Boolean).map(function (w) {
      if (/^\d+(\.\d+)?b$/i.test(w)) return w.toUpperCase();
      if (/^(gpt|oss)$/i.test(w)) return w.toUpperCase();
      return w.charAt(0).toUpperCase() + w.slice(1);
    });
    return words.join(" ").replace(/^GPT OSS/, "GPT-OSS");
  }

  function applyThemeIcon() {
    var dark = document.documentElement.dataset.theme === "dark";
    els.themeBtn.innerHTML = icon(dark ? "sun" : "moon", 18) + '<span class="sr-only">Toggle theme</span>';
  }

  function toggleTheme() {
    var next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("daa_theme", next);
    applyThemeIcon();
  }

  function openKeyModal() {
    els.keyInput.value = state.accessKey || "";
    els.keyModal.classList.add("open");
    setTimeout(function () { els.keyInput.focus(); }, 30);
  }

  function closeKeyModal() { els.keyModal.classList.remove("open"); }

  function openAbout() {
    closeNav();
    $("aboutModal").classList.add("open");
  }

  function closeAbout() { $("aboutModal").classList.remove("open"); }

  // ── Mobile navigation ────────────────────────────────────────────────────

  function closeNav() { document.body.classList.remove("nav-open"); }

  // ── Composer ─────────────────────────────────────────────────────────────

  function autoGrow() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px";
  }

  function updateSend() {
    els.send.disabled = state.busy || !els.input.value.trim();
  }

  // ── Events ───────────────────────────────────────────────────────────────

  els.composer.addEventListener("submit", function (e) {
    e.preventDefault();
    var q = els.input.value;
    els.input.value = "";
    autoGrow();
    updateSend();
    ask(q);
  });
  els.input.addEventListener("input", function () { autoGrow(); updateSend(); });
  els.input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.composer.requestSubmit();
    }
  });

  // One delegated click handler for buttons created at runtime
  document.addEventListener("click", function (e) {
    var t = e.target.closest("button, [data-action]");
    if (!t) return;
    var action = t.getAttribute("data-action");
    if (action === "upload") return els.fileInput.click();
    if (action === "sample") return loadSample();
    if (action === "profile") return showProfile();
    if (action === "clear-dataset") return setDataset(null);
    if (action === "about") return openAbout();
    if (t.classList.contains("prompt-chip")) {
      return t.hasAttribute("data-needs-data") ? askAboutData(t.textContent) : ask(t.textContent);
    }
    if (t.classList.contains("recent-item")) return loadSession(t.getAttribute("data-session"));
    if (t.classList.contains("copy-code")) {
      var code = t.closest(".code").querySelector("code").textContent;
      return copyText(code, t);
    }
    if (t.classList.contains("chart")) {
      var src = t.getAttribute("data-src");
      els.lightboxImg.src = src;
      els.lightboxDownload.href = src;
      els.lightboxDownload.setAttribute("download", src.split("/").pop());
      els.lightbox.classList.add("open");
    }
  });

  $("newChat").addEventListener("click", newChat);
  $("attachBtn").addEventListener("click", function () { els.fileInput.click(); });
  $("reportBtn").addEventListener("click", downloadReport);
  $("menuBtn").addEventListener("click", function () { document.body.classList.add("nav-open"); });
  $("scrim").addEventListener("click", closeNav);
  els.themeBtn.addEventListener("click", toggleTheme);
  els.keyBtn.addEventListener("click", openKeyModal);
  $("keyCancel").addEventListener("click", closeKeyModal);
  $("aboutBtn").addEventListener("click", openAbout);
  $("aboutClose").addEventListener("click", closeAbout);
  $("aboutModal").addEventListener("click", function (e) { if (e.target.id === "aboutModal") closeAbout(); });
  $("keyForm").addEventListener("submit", function (e) {
    e.preventDefault();
    state.accessKey = els.keyInput.value.trim();
    store.set("daa_key", state.accessKey);
    closeKeyModal();
    toast("Access key saved");
    if (state.sessionId && !els.thread.querySelector(".msg")) loadSession(state.sessionId);
  });
  els.fileInput.addEventListener("change", function () {
    uploadFile(els.fileInput.files[0]);
    els.fileInput.value = "";
  });

  $("lightboxClose").addEventListener("click", function () { els.lightbox.classList.remove("open"); });
  els.lightbox.addEventListener("click", function (e) { if (e.target === els.lightbox) els.lightbox.classList.remove("open"); });
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    els.lightbox.classList.remove("open");
    closeKeyModal();
    closeAbout();
    closeNav();
  });

  // Drag & drop a dataset anywhere
  var dragDepth = 0;
  function hasFiles(e) { return e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types, "Files") !== -1; }
  window.addEventListener("dragenter", function (e) {
    if (!hasFiles(e)) return;
    e.preventDefault(); dragDepth++; document.body.classList.add("dragging");
  });
  window.addEventListener("dragleave", function () {
    if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); }
  });
  window.addEventListener("dragover", function (e) { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", function (e) {
    if (!hasFiles(e)) return;
    e.preventDefault(); dragDepth = 0; document.body.classList.remove("dragging");
    uploadFile(e.dataTransfer.files[0]);
  });

  // ── Start ────────────────────────────────────────────────────────────────

  applyThemeIcon();
  renderDataset();
  renderRecent();
  checkHealth();
  if (state.sessionId) loadSession(state.sessionId);
  else renderWelcome();
})();
