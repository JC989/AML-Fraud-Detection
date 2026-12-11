"use strict";

const DEFAULT_API_URL = "https://aml-fraud-detection-dx21.onrender.com";
const DEFAULT_DAY = 9;
const ALERT_PAGE_SIZE = 10;
const MODEL_NAMES = { gbt: "GBT", graphsage: "GraphSAGE", gat: "GAT", "temporal-gine": "TemporalGINE" };
const startDay = () => {
  const requested = new URLSearchParams(location.search).get("day");
  return requested !== null && /^\d+$/.test(requested) ? Number(requested) : DEFAULT_DAY;
};
const modelLabel = (modelId) => {
  const match = /^(.+)-seed-(\d+)$/.exec(String(modelId ?? ""));
  if (!match) return modelId ? String(modelId) : "Model";
  return `${MODEL_NAMES[match[1]] ?? match[1]} · seed ${match[2]}`;
};
const state = {
  apiUrl: new URLSearchParams(location.search).get("api") || localStorage.getItem("amlApiUrl") || DEFAULT_API_URL,
  page: "alerts",
  alerts: [],
  alertLimit: ALERT_PAGE_SIZE,
  alertQuery: "",
  scoredDay: "latest",
  model: null,
  selectedId: null,
  transaction: null,
  detailTab: "context",
  activity: {},
  network: null,
  related: null,
  relatedError: null,
  leadModel: "gat",
  leadEvidence: null,
  filters: { day: startDay() },
  busy: false,
};

const content = document.getElementById("app-content");
const byId = (id) => document.getElementById(id);
const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));
const number = (value, digits = 2) => {
  if (value === null || value === undefined || value === "") return "—";
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits }) : "—";
};
const scoreText = (value, digits = 4) => {
  if (value === null || value === undefined || value === "") return "—";
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(digits) : "—";
};

function setConnection(status, message) {
  const dot = byId("connection-dot");
  dot.className = `status-dot ${status}`;
  byId("connection-label").textContent = message;
}

const PAGE_TITLES = { alerts: "Overview", unscored: "Unscored", results: "Model results", compare: "Compare models" };

function setPage(page) {
  state.page = page;
  document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.page === page));
  byId("crumb-current").textContent = PAGE_TITLES[page] ?? "Overview";
  if (page === "alerts") renderAlerts();
  else if (page === "results" || page === "compare") showResults(page);
  else loadUnscored();
}

function showResults(page) {
  ResultsView.show(page, {
    request,
    container: content,
    onError: (error) => showError("Could not load model results", error, `retry-${page}`),
  });
}

function endpoint(path, params = {}) {
  const url = new URL(`${state.apiUrl.replace(/\/+$/, "")}${path}`);
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") url.searchParams.set(key, value);
  });
  return url.toString();
}

async function request(path, { params = {}, method = "GET", body } = {}) {
  let response;
  try {
    response = await fetch(endpoint(path, params), {
      method,
      headers: body === undefined ? { Accept: "application/json" } : { Accept: "application/json", "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    throw new Error(`Could not reach ${state.apiUrl}. Check that the scoring API is running and allows requests from this frontend. ${error.message}`);
  }
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API returned ${response.status} ${response.statusText}${detail ? `: ${detail.slice(0, 350)}` : ""}`);
  }
  if (method === "POST") return null;
  try {
    return await response.json();
  } catch {
    throw new Error(`The API returned invalid JSON for ${path}.`);
  }
}

function readItems(response, key = "items") {
  if (!response || !Array.isArray(response[key])) throw new Error(`Expected a "${key}" list in the API response.`);
  if (response[key].some((item) => !item || typeof item !== "object" || Array.isArray(item))) {
    throw new Error(`Expected each entry in "${key}" to be an object.`);
  }
  return response[key];
}

function showError(title, error, retryAction = "retry-alerts") {
  const safeTitle = escapeHTML(title);
  const safeMessage = escapeHTML(error instanceof Error ? error.message : error);
  content.innerHTML = `<section class="page-wrap"><div class="state-card error-state">
    <h2>${safeTitle}</h2><p>The frontend is running, but live data is unavailable. No demo transactions are shown.</p>
    <div class="error-detail">${safeMessage}</div>
    <button class="button button-primary" type="button" data-action="${retryAction}" style="margin-top:15px;padding:8px 12px;font-size:10px">Try again</button>
  </div></section>`;
  setConnection("error", "API unavailable");
}

function startLoading(label = "Loading live data…") {
  content.innerHTML = `<div class="loading-state"><span class="spinner"></span><span>${escapeHTML(label)}</span></div>`;
}

function collectFilters(form) {
  const data = new FormData(form);
  const params = {};
  const day = String(data.get("day") || "").trim();
  const rawMinScore = String(data.get("score_min") || "").trim();
  const rawMaxScore = String(data.get("score_max") || "").trim();
  const rawMinAmount = String(data.get("amount_min") || "").trim();
  const rawMaxAmount = String(data.get("amount_max") || "").trim();
  const minScore = Number(rawMinScore);
  const maxScore = Number(rawMaxScore);
  const minAmount = Number(rawMinAmount);
  const maxAmount = Number(rawMaxAmount);
  if (day && (!/^\d+$/.test(day) || !Number.isSafeInteger(Number(day)))) throw new Error("Scored day must be a non-negative integer.");
  if (!rawMinScore || !rawMaxScore || !Number.isFinite(minScore) || !Number.isFinite(maxScore) || minScore < 0 || maxScore > 1 || minScore > maxScore) throw new Error("Ranking score bounds must be between 0 and 1, with the minimum no greater than the maximum.");
  if (!rawMinAmount || !rawMaxAmount || !Number.isFinite(minAmount) || !Number.isFinite(maxAmount) || minAmount < 0 || maxAmount < 0) throw new Error("Amount bounds must be non-negative numbers.");
  if (maxAmount > 0 && maxAmount < minAmount) throw new Error("Maximum amount must be greater than or equal to minimum amount.");
  if (day) params.day = Number(day);
  params.score_min = minScore;
  params.score_max = maxScore;
  params.amount_min = minAmount;
  if (maxAmount > 0) params.amount_max = maxAmount;
  for (const name of ["payment_format", "currency", "bank"]) {
    const value = String(data.get(name) || "").trim();
    if (value) params[name] = value;
  }
  return params;
}

async function loadAlerts(params = state.filters) {
  state.filters = params;
  startLoading("Loading ranked alerts…");
  try {
    const response = await request("/alerts", { params });
    state.alerts = readItems(response);
    state.alertLimit = ALERT_PAGE_SIZE;
    state.alertQuery = "";
    state.scoredDay = response.day ?? "latest";
    state.model = response.model ?? null;
    byId("model-caption").textContent = modelLabel(state.model);
    state.selectedId = state.alerts.length ? state.alerts[0].edge_id ?? null : null;
    state.transaction = null;
    state.activity = {};
    state.network = null;
    state.related = null;
    setConnection("connected", "API connected");
    byId("unscored-count").textContent = "↗";
    renderAlerts();
    if (state.selectedId !== null) await loadTransaction(state.selectedId);
  } catch (error) {
    showError("Waiting for the scoring API", error);
  }
}

function histogram(alerts) {
  const bins = Array(10).fill(0);
  alerts.forEach((alert) => {
    if (alert.score === null || alert.score === undefined || alert.score === "") return;
    const value = Number(alert.score);
    if (Number.isFinite(value) && value >= 0 && value <= 1) bins[Math.min(Math.floor(value * 10), 9)] += 1;
  });
  return bins;
}

function renderHistogram(alerts) {
  const bins = histogram(alerts);
  const width = 480, height = 172, left = 30, right = 10, top = 14, bottom = 28;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;
  const max = Math.max(1, ...bins);
  const bars = bins.map((value, index) => {
    const slot = plotWidth / bins.length;
    const barHeight = (value / max) * (plotHeight - 8);
    const x = left + index * slot + 5;
    const y = top + plotHeight - barHeight;
    return `<rect class="chart-bar" x="${x}" y="${y}" width="${slot - 10}" height="${barHeight}" rx="3"><title>${(index / 10).toFixed(1)}–${((index + 1) / 10).toFixed(1)}: ${value} alerts</title></rect>
      <text class="chart-bar-label" x="${x + (slot - 10) / 2}" y="${height - 8}" text-anchor="middle">${(index / 10).toFixed(1)}</text>`;
  }).join("");
  const grid = [0, .5, 1].map((fraction) => {
    const y = top + plotHeight - plotHeight * fraction;
    return `<line class="chart-gridline" x1="${left}" y1="${y}" x2="${width - right}" y2="${y}"/>
      <text class="chart-axis-label" x="${left - 7}" y="${y + 3}" text-anchor="end">${Math.round(max * fraction)}</text>`;
  }).join("");
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Alert count by ranking score band">${grid}${bars}</svg>`;
}

function renderScatter(alerts) {
  const points = alerts.map((item) => ({
    x: Number(item.amount_paid), y: Number(item.amount_received),
    currency: String(item.payment_currency || "Unknown"),
  })).filter((item, index) => {
    const alert = alerts[index];
    return alert.amount_paid != null && alert.amount_received != null && Number.isFinite(item.x) && item.x >= 0 && Number.isFinite(item.y) && item.y >= 0;
  });
  if (!points.length) return `<div class="table-empty">Amount values are not available for this queue.</div>`;
  const width = 620, height = 172, left = 43, right = 12, top = 13, bottom = 26;
  const plotW = width - left - right, plotH = height - top - bottom;
  const maxX = Math.max(1, ...points.map((point) => point.x));
  const maxY = Math.max(1, ...points.map((point) => point.y));
  const palette = ["#24c8b7", "#68a7ff", "#f0ad55", "#bf8af0", "#f17b83", "#72c995"];
  const currencies = [...new Set(points.map((point) => point.currency))];
  const grid = [0, .5, 1].map((fraction) => {
    const y = top + plotH - plotH * fraction;
    const x = left + plotW * fraction;
    return `<line class="chart-gridline" x1="${left}" y1="${y}" x2="${width - right}" y2="${y}"/>
      <line class="chart-gridline" x1="${x}" y1="${top}" x2="${x}" y2="${top + plotH}"/>`;
  }).join("");
  const circles = points.map((point) => {
    const cx = left + point.x / maxX * plotW;
    const cy = top + plotH - point.y / maxY * plotH;
    const color = palette[currencies.indexOf(point.currency) % palette.length];
    return `<circle class="chart-point" cx="${cx}" cy="${cy}" r="3.5" fill="${color}"><title>Sent ${number(point.x)} · received ${number(point.y)} · ${escapeHTML(point.currency)}</title></circle>`;
  }).join("");
  const labels = `<text class="chart-axis-label" x="${left}" y="${height - 6}">0</text>
    <text class="chart-axis-label" x="${width - right}" y="${height - 6}" text-anchor="end">${number(maxX, 0)}</text>
    <text class="chart-axis-label" x="${left - 5}" y="${top + 3}" text-anchor="end">${number(maxY, 0)}</text>
    <text class="chart-axis-label" x="${left - 5}" y="${top + plotH}" text-anchor="end">0</text>`;
  const legend = currencies.map((currency, index) => `<span><i class="legend-swatch" style="background:${palette[index % palette.length]}"></i>${escapeHTML(currency)}</span>`).join("");
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Amount sent compared with amount received">${grid}${circles}${labels}</svg><div class="chart-legend">${legend}</div>`;
}

function alertTable(alerts) {
  if (!alerts.length) return `<div class="table-empty">No flagged transactions match these filters.</div>`;
  const rows = alerts.map((item) => {
    const id = item.edge_id;
    const selected = String(id) === String(state.selectedId) ? " selected" : "";
    return `<tr class="alert-row${selected}" data-action="select-alert" data-id="${escapeHTML(id)}" tabindex="0">
      <td class="mono">${escapeHTML(id ?? "—")}</td>
      <td><span class="score-pill">${scoreText(item.score)}</span></td>
      <td>${number(item.amount_paid)} ${escapeHTML(item.payment_currency || "")}</td>
      <td>${number(item.amount_received)} ${escapeHTML(item.receiving_currency || "")}</td>
      <td>${escapeHTML(item.payment_format || "—")}</td>
      <td>${escapeHTML(item.sender || "—")}</td><td>${escapeHTML(item.receiver || "—")}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Transaction</th><th>Ranking score</th><th>Amount sent</th><th>Amount received</th><th>Format</th><th>Sender</th><th>Receiver</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

const alertSearchText = (item) => [
  item.edge_id, scoreText(item.score), number(item.amount_paid), item.payment_currency, number(item.amount_received),
  item.receiving_currency, item.payment_format, item.sender, item.receiver,
].join(" ").toLowerCase();

// The alert table shows the top rows with a pager; a search covers every alert in the queue.
function alertQueue() {
  const query = state.alertQuery.trim().toLowerCase();
  const total = state.alerts.length;
  if (query) {
    const matches = state.alerts.filter((item) => alertSearchText(item).includes(query));
    const note = `<div class="queue-toolbar" style="margin:10px 0 0"><small>${matches.length.toLocaleString()} of ${total.toLocaleString()} alerts match “${escapeHTML(state.alertQuery.trim())}”.</small></div>`;
    return matches.length ? alertTable(matches) + note : `<div class="table-empty">No alerts match “${escapeHTML(state.alertQuery.trim())}”.</div>`;
  }
  const shown = Math.min(state.alertLimit, total);
  const button = (action, label) => `<button class="button" type="button" data-action="${action}" style="padding:7px 11px;font-size:10px">${label}</button>`;
  const controls = [
    shown < total ? button("alerts-more", `▾ Show ${Math.min(ALERT_PAGE_SIZE, total - shown)} more`) : "",
    shown < total ? button("alerts-all", `Show all (${total.toLocaleString()})`) : "",
    shown > ALERT_PAGE_SIZE ? button("alerts-fewer", "▴ Show fewer") : "",
  ].join("");
  const pager = total > ALERT_PAGE_SIZE
    ? `<div class="queue-toolbar" style="margin:10px 0 0"><small>Showing ${shown.toLocaleString()} of ${total.toLocaleString()}</small><div style="display:flex;gap:8px">${controls}</div></div>`
    : "";
  return alertTable(state.alerts.slice(0, shown)) + pager;
}

function renderAlertQueue() {
  const container = byId("alert-table");
  if (container) container.innerHTML = alertQueue();
}

function renderAlerts() {
  if (state.page !== "alerts") return;
  const scores = state.alerts.map((item) => item.score == null || item.score === "" ? NaN : Number(item.score)).filter(Number.isFinite);
  const top = scores.length ? Math.max(...scores).toFixed(3) : "—";
  const first = state.alerts[0];
  content.innerHTML = `<div class="page-wrap">
    <div class="page-heading"><div><div class="eyebrow">Daily review · ${escapeHTML(modelLabel(state.model))}</div><h1>AML Command Center</h1>
      <p class="page-subtitle">Monitor and investigate suspicious transaction activity.</p></div>
      <div class="day-chip">Scored day <strong>${escapeHTML(state.scoredDay)}</strong></div></div>
    <div class="ranking-note"><span class="note-icon">ⓘ</span><span><strong>Ranking aid, not a verdict.</strong> Scores rank transactions for review. They are not probabilities and do not explain why a transaction was flagged.</span></div>
    <section class="metrics-grid" aria-label="Alert summary">
      <article class="metric-card"><div class="metric-label">Flagged transactions</div><div class="metric-value">${state.alerts.length.toLocaleString()}</div><div class="metric-sub">Transactions in the current queue</div></article>
      <article class="metric-card"><div class="metric-label">Highest ranking score</div><div class="metric-value metric-accent">${top}</div><div class="metric-sub">Highest score among filtered alerts</div></article>
      <article class="metric-card"><div class="metric-label">Top alert amount</div><div class="metric-value">${first ? `${number(first.amount_paid)} <span style="font-size:12px">${escapeHTML(first.payment_currency || "")}</span>` : "—"}</div><div class="metric-sub">${first ? "Highest-ranked transaction" : "No transaction selected"}</div></article>
    </section>
    <section class="chart-grid" aria-label="Alert charts">
      <article class="panel"><div class="panel-heading"><div><h2>Ranking score distribution</h2><p class="panel-caption">Alert counts by score band · ranking aid only</p></div></div>
        <div class="chart-wrap">${state.alerts.length ? renderHistogram(state.alerts) : `<div class="table-empty">No score data to chart.</div>`}</div></article>
      <article class="panel"><div class="panel-heading"><div><h2>Amount sent vs. received</h2><p class="panel-caption">Flagged transactions · color indicates payment currency</p></div></div>
        <div class="chart-wrap">${renderScatter(state.alerts)}</div></article>
    </section>
    <section>
      <div class="section-heading"><h2>Flagged transactions</h2><span class="table-count">${state.alerts.length.toLocaleString()} results · highest score first</span></div>
      <div class="queue-toolbar"><small>Select a transaction to review its context and history.</small><input id="alert-search" class="search-input" type="search" placeholder="Search ID, sender, receiver…" aria-label="Search current alerts" value="${escapeHTML(state.alertQuery)}"></div>
      <div id="alert-table">${alertQueue()}</div>
    </section>
    <section id="transaction-detail" class="panel detail-section">${renderDetail()}</section>
  </div>`;
  if (state.detailTab === "network" && state.related) NetworkView.mount(state.related);
}

function renderDetail() {
  if (state.selectedId === null) return `<div class="table-empty">Select a transaction to open its review details.</div>`;
  const tabs = [["context", "Transaction context"], ["activity", "Party activity"], ["network", "Network"], ["action", "Case action"]];
  const tabBar = `<div class="tab-list" role="tablist">${tabs.map(([id, label]) => `<button type="button" role="tab" class="tab-button${state.detailTab === id ? " active" : ""}" data-action="detail-tab" data-tab="${id}" aria-selected="${state.detailTab === id}">${label}</button>`).join("")}</div>`;
  let body = `<div class="loading-state"><span class="spinner"></span><span>Loading transaction context…</span></div>`;
  if (state.detailTab === "context") body = state.transaction ? renderContext() : `<div class="table-empty">Loading transaction context…</div>`;
  if (state.detailTab === "activity") body = renderActivity();
  if (state.detailTab === "network") body = renderNetwork();
  if (state.detailTab === "action") body = renderCaseAction();
  return `<div class="detail-title-row"><h2>Transaction review</h2><span class="mono">${escapeHTML(state.selectedId)}</span></div>${tabBar}<div id="detail-panel">${body}</div>`;
}

function renderContext() {
  const tx = state.transaction;
  if (!tx) return `<div class="table-empty">Loading transaction context…</div>`;
  const score = state.alerts.find((item) => String(item.edge_id) === String(state.selectedId))?.score;
  const signals = Array.isArray(tx.signals) ? tx.signals : [];
  return `<p class="muted-copy">Observed transaction attributes only; these are not the model's reasons for flagging the transaction.</p>
    <div class="detail-grid">
      <div class="detail-metric"><span>Amount sent</span><strong>${number(tx.amount_paid)} ${escapeHTML(tx.payment_currency || "")}</strong></div>
      <div class="detail-metric"><span>Amount received</span><strong>${number(tx.amount_received)} ${escapeHTML(tx.receiving_currency || "")}</strong></div>
      <div class="detail-metric"><span>Payment format</span><strong>${escapeHTML(tx.payment_format || "—")}</strong></div>
      <div class="detail-metric"><span>Ranking score</span><strong>${scoreText(score)}</strong></div>
    </div>
    <div class="party-grid"><div class="party-card"><span>Sender</span><strong>${escapeHTML(tx.sender ?? tx.sender_node_id ?? "—")}</strong></div><div class="party-card"><span>Receiver</span><strong>${escapeHTML(tx.receiver ?? tx.receiver_node_id ?? "—")}</strong></div></div>
    <div class="panel-heading"><div><h2>Observed attributes</h2><p class="panel-caption">Transaction-level signals, not model explanations.</p></div></div>
    ${signals.length ? `<div class="signal-list">${signals.map((signal) => `<span class="signal-chip">${escapeHTML(signal)}</span>`).join("")}</div>` : `<p class="muted-copy">No plain-language transaction attributes are available.</p>`}`;
}

function lineChart(items) {
  const width = 700, height = 190, left = 42, right = 14, top = 14, bottom = 28;
  const sent = items.map((item) => Number(item.sent_amount) || 0);
  const received = items.map((item) => Number(item.received_amount) || 0);
  const max = Math.max(1, ...sent, ...received);
  const plotW = width - left - right, plotH = height - top - bottom;
  const path = (values) => values.map((value, index) => `${index ? "L" : "M"}${left + (values.length < 2 ? .5 : index / (values.length - 1)) * plotW},${top + plotH - value / max * plotH}`).join(" ");
  const grid = [0, .5, 1].map((fraction) => {
    const y = top + plotH - plotH * fraction;
    return `<line class="chart-gridline" x1="${left}" y1="${y}" x2="${width - right}" y2="${y}"/>`;
  }).join("");
  const step = Math.max(1, Math.ceil(items.length / 7));
  const labels = items.map((item, index) => index % step === 0 || index === items.length - 1
    ? `<text class="chart-axis-label" x="${left + (items.length < 2 ? .5 : index / (items.length - 1)) * plotW}" y="${height - 8}" text-anchor="middle">${escapeHTML(item.day ?? index)}</text>` : "").join("");
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Daily sent and received amounts">${grid}
    <path d="${path(sent)}" fill="none" stroke="#19c6b5" stroke-width="2"/>
    <path d="${path(received)}" fill="none" stroke="#68a9ff" stroke-width="2"/>${labels}</svg>
    <div class="chart-legend"><span><i class="legend-swatch" style="background:#19c6b5"></i>Sent</span><span><i class="legend-swatch" style="background:#68a9ff"></i>Received</span></div>`;
}

function renderActivity() {
  if (!state.transaction) return `<div class="table-empty">Waiting for transaction details…</div>`;
  const parties = [
    ["Sender", state.transaction.sender_node_id],
    ["Receiver", state.transaction.receiver_node_id],
  ];
  return `<p class="muted-copy">Only transactions before the scored day are included, matching the model's causal history.</p>
    ${parties.map(([label, nodeId], index) => {
      if (nodeId == null) return `<article class="panel activity-card"><p class="muted-copy">The API did not provide a ${label.toLowerCase()} node ID.</p></article>`;
      const activity = state.activity[index];
      if (activity?.error) return `<article class="panel activity-card"><h2>${label} · ${escapeHTML(nodeId)}</h2><p class="error-detail">${escapeHTML(activity.error)}</p></article>`;
      if (!activity) return `<article class="panel activity-card"><h2>${label} · ${escapeHTML(nodeId)}</h2><div class="loading-state"><span class="spinner"></span><span>Loading prior-day activity…</span></div></article>`;
      const daily = activity.daily_activity;
      const counterparties = activity.counterparties;
      const passThrough = activity.pass_through_events;
      return `<article class="panel activity-card"><div class="panel-heading"><div><h2>${label} · <span class="mono">${escapeHTML(nodeId)}</span></h2><p class="panel-caption">Daily activity before scored day ${escapeHTML(state.transaction.day ?? state.scoredDay)}</p></div></div>
        ${daily.length ? `<div class="activity-chart">${lineChart(daily)}</div>` : `<p class="muted-copy">No prior-day activity is available.</p>`}
        <div class="detail-grid"><div class="detail-metric"><span>Burst days</span><strong>${Array.isArray(activity.burst_days) ? activity.burst_days.length : 0}</strong></div><div class="detail-metric"><span>Pass-through events</span><strong>${escapeHTML(activity.pass_through_count ?? 0)}</strong></div></div>
        ${Array.isArray(activity.burst_days) && activity.burst_days.length ? `<p class="muted-copy">Burst days: ${activity.burst_days.map(escapeHTML).join(", ")}</p>` : ""}
        ${renderDataTable("Counterparties", counterparties)}
        ${renderDataTable("Possible pass-through events", passThrough)}</article>`;
    }).join("")}`;
}

function renderDataTable(title, rows) {
  if (!Array.isArray(rows) || rows.length === 0) return `<div class="panel-heading"><div><h2>${title}</h2><p class="panel-caption">No records in the available history.</p></div></div>`;
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  return `<div class="panel-heading" style="margin-top:14px"><div><h2>${title}</h2></div></div><div class="table-wrap"><table><thead><tr>${columns.map((key) => `<th>${escapeHTML(key.replaceAll("_", " "))}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${columns.map((key) => `<td>${escapeHTML(row[key] ?? "—")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function renderNetwork() {
  if (state.related) return NetworkView.render(state.related, state.leadEvidence);
  if (!state.network) return `<div class="loading-state"><span class="spinner"></span><span>Loading transaction network…</span></div>`;
  const edges = state.network;
  if (!edges.length) return `<div class="table-empty">No counterparty transactions are available for this network.</div>`;
  const valid = edges.map((edge) => ({
    source: edge.sender_node_id ?? edge.src_node_id ?? edge.sender,
    target: edge.receiver_node_id ?? edge.dst_node_id ?? edge.receiver,
    edge,
  })).filter((item) => item.source != null && item.target != null);
  if (!valid.length) return `<div class="table-empty">The API returned links without sender/receiver node IDs.</div>`;
  const nodeNames = [...new Set(valid.flatMap((item) => [String(item.source), String(item.target)]))];
  const cx = 450, cy = 140, rx = 330, ry = 92;
  const positions = new Map(nodeNames.map((name, index) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * index / nodeNames.length);
    return [name, { x: cx + Math.cos(angle) * rx, y: cy + Math.sin(angle) * ry }];
  }));
  const defs = `<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#19b9aa"/></marker><marker id="arrow-flagged" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#ed7378"/></marker></defs>`;
  const links = valid.map(({ source, target, edge }) => {
    const from = positions.get(String(source)), to = positions.get(String(target));
    const flagged = Boolean(edge.flagged);
    const selected = String(edge.edge_id) === String(state.selectedId);
    const colorClass = `${flagged ? " flagged" : ""}${selected ? " selected" : ""}`;
    const mx = (from.x + to.x) / 2, my = (from.y + to.y) / 2;
    const detail = `${edge.edge_id == null ? "" : `#${edge.edge_id}`}${edge.score == null ? "" : ` · ${edge.score}`}`;
    return `<g><line class="network-edge${colorClass}" x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" marker-end="url(#${flagged ? "arrow-flagged" : "arrow"})"/><text class="network-edge-label" x="${mx}" y="${my - 5}" text-anchor="middle">${escapeHTML(detail)}</text></g>`;
  }).join("");
  const nodes = nodeNames.map((name) => {
    const point = positions.get(name);
    const selected = String(state.transaction?.sender_node_id) === name || String(state.transaction?.receiver_node_id) === name;
    return `<g><circle class="network-node${selected ? " selected-node" : ""}" cx="${point.x}" cy="${point.y}" r="15"/><text class="network-label" x="${point.x}" y="${point.y + 31}" text-anchor="middle">${escapeHTML(name.length > 22 ? `${name.slice(0, 20)}…` : name)}</text></g>`;
  }).join("");
  const fallbackNote = state.relatedError ? `<p class="muted-copy">Related leads are unavailable: ${escapeHTML(state.relatedError)}</p>` : "";
  return `${fallbackNote}<p class="muted-copy">Directed links show money flow. Flagged transactions are highlighted.</p><svg class="network-svg" viewBox="0 0 900 280" role="img" aria-label="Directed counterparty transaction network">${defs}${links}${nodes}</svg>
    <div style="height:12px"></div>${renderDataTable("Network transactions", edges)}`;
}

function renderCaseAction() {
  return `<p class="muted-copy">Record a review decision. The API should persist the reviewer and decision timestamp.</p>
    <form id="case-action-form">
      <div class="form-grid">
        <div class="form-field"><label for="decision">Decision</label><select id="decision" name="decision"><option value="escalate">Escalate</option><option value="false_positive">False positive</option><option value="needs_info">Needs more information</option></select></div>
        <div class="form-field"><label for="reviewer">Reviewer</label><input id="reviewer" name="reviewer" required autocomplete="name" placeholder="Your name"></div>
        <div class="form-field full"><label for="notes">Notes</label><textarea id="notes" name="notes" placeholder="Add context for the next reviewer…"></textarea></div>
      </div>
      <div class="form-actions"><button class="button button-primary" type="submit">Save decision</button><span id="case-message" class="inline-message" role="status"></span></div>
    </form>`;
}

async function loadTransaction(id) {
  if (id == null) return;
  state.transaction = null;
  if (state.page === "alerts") renderAlerts();
  try {
    const response = await request(`/transactions/${encodeURIComponent(id)}`, { params: { day: state.scoredDay } });
    const transaction = response && response.transaction && typeof response.transaction === "object" ? response.transaction : response;
    if (!transaction || typeof transaction !== "object" || Array.isArray(transaction)) throw new Error("Expected transaction details in the API response.");
    if (String(state.selectedId) !== String(id)) return;
    state.transaction = transaction;
    renderAlerts();
    if (state.detailTab === "activity") loadPartyActivity();
    if (state.detailTab === "network") loadNetwork();
  } catch (error) {
    if (String(state.selectedId) === String(id)) showError("Could not load transaction details", error);
  }
}

async function loadPartyActivity() {
  if (!state.transaction) return;
  const tx = state.transaction;
  const ids = [tx.sender_node_id, tx.receiver_node_id];
  state.activity = {};
  renderAlerts();
  await Promise.all(ids.map(async (nodeId, index) => {
    if (nodeId == null) return;
    try {
      const result = await request(`/accounts/${encodeURIComponent(nodeId)}/activity`, { params: { before_day: tx.day ?? state.scoredDay } });
      if (!result || typeof result !== "object" || Array.isArray(result)) throw new Error("Expected account activity in the API response.");
      state.activity[index] = {
        daily_activity: readItems(result, "daily_activity"),
        counterparties: readItems(result, "counterparties"),
        pass_through_events: readItems(result, "pass_through_events"),
        ...result,
      };
    } catch (error) {
      state.activity[index] = { error: error.message };
    }
  }));
  if (state.detailTab === "activity") renderAlerts();
}

async function loadNetwork() {
  state.network = null;
  state.related = null;
  state.relatedError = null;
  renderAlerts();
  const id = state.selectedId;
  try {
    if (!state.leadEvidence) state.leadEvidence = await request("/model-comparison").catch(() => null);
    const related = await request(`/transactions/${encodeURIComponent(id)}/related`, { params: { day: state.scoredDay, lead_model: state.leadModel } });
    if (String(state.selectedId) !== String(id)) return;
    state.related = related;
    if (state.detailTab === "network") renderAlerts();
    return;
  } catch (error) {
    if (String(state.selectedId) !== String(id)) return;
    state.relatedError = error.message;
  }
  try {
    const result = await request(`/transactions/${encodeURIComponent(state.selectedId)}/network`, { params: { day: state.scoredDay } });
    state.network = readItems(result, "edges");
  } catch (error) {
    state.network = [{ load_error: error.message }];
    renderNetworkError(error);
    return;
  }
  if (state.detailTab === "network") renderAlerts();
}

function renderNetworkError(error) {
  const panel = document.getElementById("detail-panel");
  if (panel) panel.innerHTML = `<div class="state-card error-state"><h2>Could not load network</h2><p>${escapeHTML(error.message)}</p><button class="button" type="button" data-action="retry-network" style="margin-top:12px;padding:8px 10px;font-size:10px">Try again</button></div>`;
}

async function loadUnscored(dayText = state.scoredDay === "latest" ? "" : String(state.scoredDay)) {
  state.page = "unscored";
  document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.page === "unscored"));
  byId("crumb-current").textContent = "Unscored";
  startLoading("Loading unscored transactions…");
  const params = {};
  if (dayText !== "") {
    if (!/^\d+$/.test(dayText) || !Number.isSafeInteger(Number(dayText))) {
      showError("Invalid scored day", "Scored day must be a non-negative integer.", "retry-unscored");
      return;
    }
    params.day = Number(dayText);
  }
  try {
    const items = readItems(await request("/unscored", { params }));
    setConnection("connected", "API connected");
    byId("unscored-count").textContent = items.length.toLocaleString();
    content.innerHTML = `<div class="page-wrap"><div class="page-heading"><div><div class="eyebrow">Review coverage</div><h1>Could not score</h1><p class="page-subtitle">Transactions rejected for an unseen currency or payment format.</p></div></div>
      <div class="ranking-note"><span class="note-icon">ⓘ</span><span>These transactions were not scored because their categories were outside the model's training vocabulary. Review them separately; they are not ranked by model score.</span></div>
      <form class="unscored-toolbar" id="unscored-form"><label>Scored day<input type="number" min="0" step="1" name="day" placeholder="Latest day" value="${escapeHTML(dayText)}"></label><button class="button button-primary" type="submit">Load day</button></form>
      <section class="panel"><div class="section-heading" style="margin-top:0"><h2>Unscored transactions</h2><span class="table-count">${items.length.toLocaleString()} transactions</span></div>${renderGenericTable(items, "No unscored transactions were reported.")}</section></div>`;
  } catch (error) {
    showError("Could not load unscored transactions", error, "retry-unscored");
  }
}

function renderGenericTable(items, emptyMessage) {
  if (!items.length) return `<div class="table-empty">${escapeHTML(emptyMessage)}</div>`;
  const columns = [...new Set(items.flatMap((item) => Object.keys(item)))];
  return `<div class="table-wrap"><table><thead><tr>${columns.map((key) => `<th>${escapeHTML(key.replaceAll("_", " "))}</th>`).join("")}</tr></thead><tbody>${items.map((item) => `<tr>${columns.map((key) => `<td>${escapeHTML(item[key] ?? "—")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

document.addEventListener("click", async (event) => {
  const target = event.target.closest("[data-page], [data-action]");
  if (!target) return;
  if (target.dataset.page) {
    event.preventDefault();
    setPage(target.dataset.page);
    return;
  }
  const { action } = target.dataset;
  if (action === "select-alert") {
    state.selectedId = target.dataset.id;
    state.transaction = null;
    state.activity = {};
    state.network = null;
    state.related = null;
    state.detailTab = "context";
    renderAlerts();
    await loadTransaction(state.selectedId);
  } else if (action === "detail-tab") {
    state.detailTab = target.dataset.tab;
    renderAlerts();
    if (state.detailTab === "activity") await loadPartyActivity();
    if (state.detailTab === "network") await loadNetwork();
  } else if (action === "retry-alerts") {
    await loadAlerts();
  } else if (action === "retry-unscored") {
    await loadUnscored();
  } else if (action === "alerts-more" || action === "alerts-all" || action === "alerts-fewer") {
    if (action === "alerts-more") state.alertLimit += ALERT_PAGE_SIZE;
    if (action === "alerts-all") state.alertLimit = state.alerts.length;
    if (action === "alerts-fewer") state.alertLimit = ALERT_PAGE_SIZE;
    renderAlertQueue();
    if (action === "alerts-fewer") byId("alert-table")?.scrollIntoView({ block: "nearest" });
  } else if (action === "retry-results" || action === "retry-compare") {
    showResults(action.slice("retry-".length));
  } else if (action === "retry-network") {
    await loadNetwork();
  }
});

document.addEventListener("keydown", (event) => {
  if ((event.key === "Enter" || event.key === " ") && event.target.matches(".alert-row")) {
    event.preventDefault();
    event.target.click();
  }
});

document.addEventListener("submit", async (event) => {
  if (event.target.id === "filters-form") {
    event.preventDefault();
    try {
      state.filters = collectFilters(event.target);
      await loadAlerts(state.filters);
    } catch (error) {
      showError("Check your filters", error);
    }
  } else if (event.target.id === "unscored-form") {
    event.preventDefault();
    await loadUnscored(String(new FormData(event.target).get("day") || "").trim());
  } else if (event.target.id === "case-action-form") {
    event.preventDefault();
    const formData = new FormData(event.target);
    const reviewer = String(formData.get("reviewer") || "").trim();
    const message = byId("case-message");
    if (!reviewer) {
      message.textContent = "Enter a reviewer before saving.";
      message.classList.add("error");
      return;
    }
    message.textContent = "Saving…";
    message.classList.remove("error");
    try {
      await request(`/transactions/${encodeURIComponent(state.selectedId)}/case-actions`, {
        method: "POST",
        body: { decision: formData.get("decision"), reviewer, notes: String(formData.get("notes") || "").trim() },
      });
      message.textContent = "Case action saved.";
    } catch (error) {
      message.textContent = error.message;
      message.classList.add("error");
    }
  }
});

document.addEventListener("change", async (event) => {
  if (event.target.matches("[data-nv-lead]")) {
    state.leadModel = event.target.value;
    await loadNetwork();
  }
});

document.addEventListener("input", (event) => {
  if (event.target.id === "alert-search") {
    state.alertQuery = event.target.value;
    renderAlertQueue();
  }
});

byId("save-api").addEventListener("click", async () => {
  const value = byId("api-url").value.trim().replace(/\/+$/, "");
  try {
    const parsed = new URL(value);
    if (!["http:", "https:"].includes(parsed.protocol)) throw new Error("Use an http or https API URL.");
    state.apiUrl = value;
    localStorage.setItem("amlApiUrl", value);
    setConnection("", "Connecting to API");
    await loadAlerts();
  } catch (error) {
    showError("Invalid API endpoint", error);
  }
});

byId("mobile-filter-toggle").addEventListener("click", (event) => {
  const isOpen = document.querySelector(".sidebar").classList.toggle("mobile-open");
  event.currentTarget.setAttribute("aria-expanded", String(isOpen));
});

byId("api-url").value = state.apiUrl;
byId("filter-day").value = state.filters.day;
loadAlerts();
