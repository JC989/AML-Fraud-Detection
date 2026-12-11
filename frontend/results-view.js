"use strict";

// Model results and comparison pages. Data comes from GET /model-results (per-model
// summaries) and GET /model-comparison (GBT against each GNN on the shared edges build).
const ResultsView = (() => {
  // Fixed entity order and colors; a model keeps its color on every chart.
  const MODELS = [
    { id: "gbt", name: "GBT", color: "#338ced" },
    { id: "temporal-gine", name: "TemporalGINE", color: "#e76624" },
    { id: "graphsage", name: "GraphSAGE", color: "#00a888" },
    { id: "gat", name: "GAT", color: "#d28e05" },
  ];
  const GNNS = MODELS.slice(1);
  const PATTERNS = ["fan-in", "fan-out", "gather-scatter", "scatter-gather", "cycle", "random", "bipartite", "stack"];
  let cache = null;

  const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[char]));
  const fixed = (value, digits = 3) => (Number.isFinite(value) ? value.toFixed(digits) : "—");
  const pct = (value, digits = 1) => (Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "—");
  const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
  const sampleSd = (values) => {
    if (values.length < 2) return NaN;
    const center = mean(values);
    return Math.sqrt(values.reduce((sum, value) => sum + (value - center) ** 2, 0) / (values.length - 1));
  };

  function injectStyles() {
    if (document.getElementById("results-view-styles")) return;
    const style = document.createElement("style");
    style.id = "results-view-styles";
    style.textContent = `
      .rv-chart { width: 100%; height: auto; display: block; }
      .rv-chart .rv-grid { stroke: rgba(130,164,191,.1); stroke-width: 1; }
      .rv-chart .rv-axis { fill: #6f8598; font: 9px "Segoe UI", Arial, sans-serif; }
      .rv-chart .rv-label { fill: #bdcbd6; font: 10px "Segoe UI", Arial, sans-serif; }
      .rv-chart .rv-value { fill: #d5e0e8; font: 600 9px Consolas, monospace; }
      .rv-chart .rv-err { stroke: #d5e0e8; stroke-width: 1.5; }
      .rv-chart .rv-hit { fill: transparent; cursor: default; }
      .rv-chart .rv-hit:hover + .rv-bar, .rv-chart .rv-bar:hover { filter: brightness(1.25); }
      .rv-legend { display: flex; flex-wrap: wrap; gap: 14px; margin: 2px 0 10px; color: var(--muted); font-size: 9px; }
      .rv-legend i { display: inline-block; width: 10px; height: 10px; margin-right: 5px; vertical-align: -1px; border-radius: 2px; }
      .rv-tooltip { position: fixed; z-index: 50; pointer-events: none; padding: 7px 9px; border: 1px solid var(--line); border-radius: 5px;
        background: #0a1726; color: #d5e0e8; font-size: 10px; line-height: 1.5; box-shadow: 0 6px 18px rgba(0,0,0,.35); }
      .rv-note { margin: 10px 0 0; color: #71879a; font-size: 9px; line-height: 1.6; }
      .rv-section { margin-top: 14px; }
      .rv-table td.num, .rv-table th.num { text-align: right; font-family: Consolas, monospace; }
      .rv-swatch { display: inline-block; width: 8px; height: 8px; margin-right: 6px; border-radius: 2px; }
      .rv-verdict { color: var(--muted); }
      .rv-details { margin-top: 10px; }
      .rv-details summary { color: #8196a8; font-size: 9px; cursor: pointer; }`;
    document.head.appendChild(style);
  }

  // Horizontal bar chart. groups: [{ label, bars: [{ value, error?, color, text, tip }] }].
  function barChart(groups, { max, ticks, format, barHeight = 12, labelWidth = 130 }) {
    const width = 1000;
    const right = 52;
    const plotW = width - labelWidth - right;
    const gap = 2;
    const groupGap = 14;
    const top = 6;
    let y = top;
    const x = (value) => labelWidth + (Math.max(0, value) / max) * plotW;
    const marks = [];
    groups.forEach((group) => {
      const groupH = group.bars.length * barHeight + (group.bars.length - 1) * gap;
      marks.push(`<text class="rv-label" x="${labelWidth - 10}" y="${y + groupH / 2 + 3.5}" text-anchor="end">${escape(group.label)}</text>`);
      group.bars.forEach((bar) => {
        const x1 = x(bar.value);
        const w = Math.max(x1 - labelWidth, 0);
        const r = Math.min(4, w, barHeight / 2);
        const path = `M${labelWidth} ${y}H${labelWidth + w - r}Q${labelWidth + w} ${y} ${labelWidth + w} ${y + r}V${y + barHeight - r}Q${labelWidth + w} ${y + barHeight} ${labelWidth + w - r} ${y + barHeight}H${labelWidth}Z`;
        const tip = escape(bar.tip);
        marks.push(`<rect class="rv-hit" data-rv-tip="${tip}" x="${labelWidth}" y="${y - 1}" width="${plotW + right}" height="${barHeight + 2}"/>`);
        marks.push(`<path class="rv-bar" data-rv-tip="${tip}" d="${path}" fill="${bar.color}"/>`);
        let end = x1;
        if (Number.isFinite(bar.error)) {
          const lo = x(bar.value - bar.error);
          const hi = x(bar.value + bar.error);
          const mid = y + barHeight / 2;
          marks.push(`<line class="rv-err" x1="${lo}" x2="${hi}" y1="${mid}" y2="${mid}"/><line class="rv-err" x1="${hi}" x2="${hi}" y1="${mid - 3}" y2="${mid + 3}"/><line class="rv-err" x1="${lo}" x2="${lo}" y1="${mid - 3}" y2="${mid + 3}"/>`);
          end = hi;
        }
        if (bar.text) marks.push(`<text class="rv-value" x="${end + 5}" y="${y + barHeight / 2 + 3}">${escape(bar.text)}</text>`);
        y += barHeight + gap;
      });
      y += groupGap - gap;
    });
    const height = y - groupGap + 22;
    const axis = ticks.map((tick) => `<line class="rv-grid" x1="${x(tick)}" x2="${x(tick)}" y1="${top - 4}" y2="${height - 16}"/><text class="rv-axis" x="${x(tick)}" y="${height - 4}" text-anchor="middle">${escape(format(tick))}</text>`).join("");
    return `<svg class="rv-chart" viewBox="0 0 ${width} ${height}" role="img">${axis}${marks.join("")}</svg>`;
  }

  const legend = (items) => `<div class="rv-legend">${items.map((item) => `<span><i style="background:${item.color}"></i>${escape(item.name)}</span>`).join("")}</div>`;

  function table(headers, rows) {
    return `<div class="table-wrap"><table class="rv-table"><thead><tr>${headers.map((h) => `<th class="${h.num ? "num" : ""}">${escape(h.label)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((row) => `<tr>${row.map((cell, index) => `<td class="${headers[index].num ? "num" : ""}">${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }

  const modelCell = (model) => `<span class="rv-swatch" style="background:${model.color}"></span>${escape(model.name)}`;

  async function loadData(request) {
    if (cache) return cache;
    const [results, comparison] = await Promise.all([request("/model-results"), request("/model-comparison")]);
    const summaries = Object.fromEntries((results.results ?? []).map((item) => [item.family, item.metrics]));
    const pairs = Object.fromEntries((comparison.comparisons ?? []).map((item) => [item.models.b, item]));
    if (!GNNS.every((model) => pairs[model.id] && summaries[model.id])) throw new Error("Model results are incomplete: every GNN needs a summary and a GBT comparison report.");
    cache = { summaries, pairs, reference: pairs[GNNS[0].id] };
    return cache;
  }

  // One row per model; GBT numbers come from the comparison reports (shared edges build).
  function modelRows(data) {
    const gbtRuns = data.reference.reference_test_pr_auc_by_seed ?? [];
    const gbtHead = data.reference.mean.headline.a;
    return MODELS.map((model) => {
      const summary = data.summaries[model.id] ?? {};
      if (model.id === "gbt") {
        return {
          model, prAuc: mean(gbtRuns), prAucSd: sampleSd(gbtRuns), valPrAuc: summary.validation_pr_auc?.mean,
          precision: gbtHead.precision, recall: gbtHead.recall, schemes: data.reference.mean.attempts.detected.a,
          originalPrAuc: summary.test_pr_auc,
        };
      }
      return {
        model, prAuc: summary.test_pr_auc?.mean, prAucSd: summary.test_pr_auc?.std, valPrAuc: summary.validation_pr_auc?.mean,
        precision: summary.test_precision_at_budget?.mean, recall: summary.test_recall_at_budget?.mean,
        schemes: data.pairs[model.id].mean.attempts.detected.b,
      };
    });
  }

  function heading(eyebrow, title, subtitle) {
    return `<div class="page-heading"><div><div class="eyebrow">${escape(eyebrow)}</div><h1>${escape(title)}</h1><p class="page-subtitle">${escape(subtitle)}</p></div></div>`;
  }

  function renderResults(data) {
    const rows = modelRows(data);
    const gbt = rows[0];
    const chart = barChart(
      rows.map((row) => ({
        label: row.model.name,
        bars: [{
          value: row.prAuc, error: row.prAucSd, color: row.model.color, text: fixed(row.prAuc),
          tip: `${row.model.name} · test PR-AUC ${fixed(row.prAuc)} ± ${fixed(row.prAucSd)} (mean ± SD, ${data.reference.seeds} seeds)`,
        }],
      })),
      { max: 0.45, ticks: [0, 0.1, 0.2, 0.3, 0.4], format: (tick) => tick.toFixed(1), barHeight: 18, labelWidth: 100 },
    );
    const tableRows = rows.map((row) => [
      modelCell(row.model), `${fixed(row.prAuc)} ± ${fixed(row.prAucSd)}`, fixed(row.valPrAuc),
      fixed(row.precision), fixed(row.recall), pct(row.schemes),
    ]);
    const original = gbt.originalPrAuc ? `${fixed(gbt.originalPrAuc.mean)} ± ${fixed(gbt.originalPrAuc.std)}` : "—";
    return `<div class="page-wrap">${heading("Model evaluation · HI-Small test split", "Model results", "Five seeds per model, each scored once on the test split.")}
      <section class="panel"><div class="panel-heading"><div><h2>Test PR-AUC</h2><p class="panel-caption">Mean over seeds; whiskers show ± 1 SD. Higher is better.</p></div></div>${chart}</section>
      <section class="panel rv-section"><div class="panel-heading"><div><h2>All metrics</h2><p class="panel-caption">Precision and recall use a threshold that flags 0.1% of validation transactions, applied unchanged to test.</p></div></div>
        ${table([
          { label: "Model" }, { label: "Test PR-AUC", num: true }, { label: "Validation PR-AUC", num: true },
          { label: "Precision at budget", num: true }, { label: "Recall at budget", num: true }, { label: "Schemes detected", num: true },
        ], tableRows)}
        <p class="rv-note">Schemes detected: share of the test split's laundering attempts (dataset patterns file) with at least one flagged transaction.
          GBT is scored on the shared edges build used by every model here; on the build it was trained on, its test PR-AUC is ${escape(original)}.</p></section></div>`;
  }

  function renderCompare(data) {
    const ref = data.reference.mean;
    const patternGroups = PATTERNS.filter((name) => ref.patterns[name]?.attempts).map((name) => ({
      label: `${name} (${ref.patterns[name].attempts})`,
      bars: MODELS.map((model) => {
        const value = model.id === "gbt" ? ref.patterns[name].attempts_detected.a : data.pairs[model.id].mean.patterns[name].attempts_detected.b;
        return { value, color: model.color, tip: `${model.name} · ${name}: ${pct(value)} of ${ref.patterns[name].attempts} attempts detected` };
      }),
    }));
    const patternTable = table(
      [{ label: "Pattern (attempts)" }, ...MODELS.map((model) => ({ label: model.name, num: true }))],
      patternGroups.map((group) => [escape(group.label), ...group.bars.map((bar) => pct(bar.value))]),
    );

    const combineRows = GNNS.map((model) => {
      const pair = data.pairs[model.id];
      const decision = pair.decision;
      const alertsRatio = pair.mean.overlap.union_alerts / pair.mean.headline.a.alerts;
      return [
        modelCell(model),
        `${decision.seeds_stack_beats_a_recall}/${pair.seeds}`,
        `${decision.seeds_stack_attempt_gain}/${pair.seeds}`,
        `<span class="rv-verdict">${decision.supported ? "Supported" : "Not supported"}</span>`,
        pct(pair.mean.attempts.detected.stack),
        `${pct(pair.mean.attempts.union_detected)} at ${alertsRatio.toFixed(1)}× alerts`,
      ];
    });

    const expansionGroups = GNNS.map((model) => {
      const pair = data.pairs[model.id];
      const expansion = pair.mean.case_expansion;
      const leads = Math.round(expansion.b_linked.leads);
      return {
        label: `${model.name} (${pair.case_expansion_seed_wins}/${pair.seeds} seeds)`,
        bars: [
          { value: expansion.b_linked.precision, color: model.color, text: fixed(expansion.b_linked.precision, 2), tip: `${model.name} leads: precision ${fixed(expansion.b_linked.precision, 2)} on ~${leads} leads per seed` },
          { value: expansion.a_ranked_linked.precision, color: MODELS[0].color, text: fixed(expansion.a_ranked_linked.precision, 2), tip: `GBT's own ranking, same ~${leads} leads: precision ${fixed(expansion.a_ranked_linked.precision, 2)}` },
        ],
      };
    });

    return `<div class="page-wrap">${heading("Model evaluation · GBT against each GNN", "Compare models", "Test split, mean of five seeds. Every model is scored on the same edges build.")}
      <section class="panel"><div class="panel-heading"><div><h2>Schemes detected by pattern type</h2><p class="panel-caption">Share of laundering attempts with at least one flagged transaction, at the 0.1% alert budget. Attempt counts in brackets.</p></div></div>
        ${legend(MODELS)}${barChart(patternGroups, { max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: (tick) => `${tick * 100}%`, barHeight: 8, labelWidth: 140 })}
        <details class="rv-details"><summary>Show as table</summary>${patternTable}</details></section>
      <section class="panel rv-section"><div class="panel-heading"><div><h2>Combining a GNN with GBT</h2><p class="panel-caption">A logistic stack of both models' scores, fit on validation. It is supported only if it beats GBT's test recall, or detects at least 3 points more attempts, in ${data.reference.decision.seeds_needed} of ${data.reference.seeds} seeds.</p></div></div>
        ${table([
          { label: "GNN" }, { label: "Stack beats GBT recall", num: true }, { label: "Stack adds schemes", num: true },
          { label: "Verdict" }, { label: "Stack schemes detected", num: true }, { label: "Union with GBT", num: true },
        ], combineRows)}
        <p class="rv-note">GBT alone detects ${pct(ref.attempts.detected.a)} of attempts. Alerting on either model (union) detects more attempts, at the alert cost shown.</p></section>
      <section class="panel rv-section"><div class="panel-heading"><div><h2>Ranking related transactions</h2><p class="panel-caption">Transactions that share an account with an earlier or same-day GBT alert and that GBT did not flag. Each GNN's flagged transactions are compared with the same number ranked by GBT's own score.</p></div></div>
        ${legend([...GNNS.map((model) => ({ name: `${model.name} leads`, color: model.color })), { name: "GBT's own ranking", color: MODELS[0].color }])}
        ${barChart(expansionGroups, { max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], format: (tick) => tick.toFixed(2), barHeight: 14, labelWidth: 170 })}
        <p class="rv-note">Precision: share of leads that are laundering. Seed counts give how many of the five seeds the GNN beat GBT's own ranking.
          This analysis was defined after the TemporalGINE results were known, and three GNNs were tested; GAT is used to rank related transactions in the network view.</p></section></div>`;
  }

  let tooltip = null;
  document.addEventListener("mousemove", (event) => {
    const mark = event.target.closest?.("[data-rv-tip]");
    if (!mark) { if (tooltip) tooltip.hidden = true; return; }
    if (!tooltip) {
      tooltip = document.createElement("div");
      tooltip.className = "rv-tooltip";
      document.body.appendChild(tooltip);
    }
    tooltip.textContent = mark.dataset.rvTip;
    tooltip.hidden = false;
    tooltip.style.left = `${Math.min(event.clientX + 12, window.innerWidth - tooltip.offsetWidth - 8)}px`;
    tooltip.style.top = `${event.clientY + 14}px`;
  });

  async function show(page, { request, container, onError }) {
    injectStyles();
    container.innerHTML = `<div class="loading-state"><span class="spinner"></span><span>Loading model results…</span></div>`;
    try {
      const data = await loadData(request);
      container.innerHTML = page === "compare" ? renderCompare(data) : renderResults(data);
    } catch (error) {
      onError(error);
    }
  }

  return { show };
})();
