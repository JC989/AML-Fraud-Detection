"use strict";

// Network view for one alert: accounts are nodes, transactions are directed edges.
// The alert sits at the center; related same-day transactions are ranked by the lead
// model (GAT) using GET /transactions/{edge_id}/related.
const NetworkView = (() => {
  const LEAD_LABEL = { gat: "GAT", graphsage: "GraphSAGE", gbt: "GBT", "temporal-gine": "TemporalGINE" };
  const LEAD_CHOICES = ["gat", "graphsage", "temporal-gine"];
  let cy = null;

  const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[char]));
  const score = (value) => (value === null || value === undefined ? "—" : Number(value).toFixed(4));
  const amount = (item) => `${Number(item.amount_paid).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${item.payment_currency ?? ""}`;
  const leadName = (modelId) => LEAD_LABEL[String(modelId ?? "").replace(/-seed-\d+$/, "")] ?? String(modelId ?? "Lead model");
  const color = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

  function injectStyles() {
    if (document.getElementById("network-view-styles")) return;
    const style = document.createElement("style");
    style.id = "network-view-styles";
    style.textContent = `
      .nv-layout { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(260px, 1fr); gap: 12px; }
      .nv-graph { height: 440px; border: 1px solid var(--line); border-radius: 6px; background: rgba(255,255,255,.015); }
      .nv-legend { display: flex; flex-wrap: wrap; gap: 14px; margin: 6px 0 10px; color: var(--muted); font-size: 9px; }
      .nv-legend i { display: inline-block; width: 18px; height: 3px; margin-right: 5px; vertical-align: middle; border-radius: 2px; }
      .nv-list { max-height: 440px; overflow: auto; border: 1px solid var(--line); border-radius: 6px; }
      .nv-list table { width: 100%; }
      .nv-row { cursor: pointer; }
      .nv-row:hover, .nv-row.active { background: rgba(25,198,181,.08); }
      .nv-tag { display: inline-block; padding: 2px 5px; border-radius: 3px; font: 600 8px Consolas, monospace; }
      .nv-tag.lead { color: var(--amber); background: rgba(240,173,85,.12); }
      .nv-tag.alert { color: var(--red); background: rgba(241,109,114,.12); }
      .nv-picker { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 8px; color: var(--muted); font-size: 10px; }
      .nv-picker select { padding: 5px 8px; border: 1px solid var(--line); border-radius: 5px; background: #0a1726; color: var(--text); font-size: 10px; }
      .nv-detail { min-height: 16px; margin-top: 8px; color: var(--muted); font-size: 10px; }
      @media (max-width: 900px) { .nv-layout { grid-template-columns: 1fr; } }`;
    document.head.appendChild(style);
  }

  function tag(item) {
    if (item.lead) return `<span class="nv-tag lead">Lead</span>`;
    if (item.flagged) return `<span class="nv-tag alert">Alert</span>`;
    return "";
  }

  // One-line evidence for the chosen lead model, from GET /model-comparison.
  function evidence(family, comparison) {
    const pair = (comparison?.comparisons ?? []).find((item) => item.models?.b === family);
    const expansion = pair?.mean?.case_expansion;
    if (!expansion) return "";
    return `${leadName(family)} leads: precision ${expansion.b_linked.precision.toFixed(2)} against ${expansion.a_ranked_linked.precision.toFixed(2)} for GBT's own ranking, better in ${pair.case_expansion_seed_wins}/${pair.seeds} seeds.`;
  }

  function picker(data, comparison) {
    const current = String(data.lead_model ?? "").replace(/-seed-\d+$/, "");
    const options = LEAD_CHOICES.map((family) => `<option value="${family}"${family === current ? " selected" : ""}>${escape(leadName(family))}${family === "gat" ? " (recommended)" : ""}</option>`).join("");
    return `<div class="nv-picker"><label>Rank related by <select data-nv-lead aria-label="Model that ranks related transactions">${options}</select></label>
      <span>${escape(evidence(current, comparison))}</span></div>`;
  }

  function render(data, comparison) {
    injectStyles();
    const items = Array.isArray(data.items) ? data.items : [];
    const lead = leadName(data.lead_model);
    const leads = items.filter((item) => item.lead).length;
    const capped = data.candidates > items.length ? ` Showing the top ${items.length} of ${data.candidates}.` : "";
    const ranked = [...items].sort((a, b) => a.lead_rank - b.lead_rank);
    const rows = ranked.map((item) => `<tr class="nv-row" data-nv-edge="${escape(item.edge_id)}">
        <td class="mono">${escape(item.lead_rank)}</td><td class="mono">${escape(item.edge_id)}</td>
        <td>${escape(item.hop)}</td><td class="mono">${score(item.lead_score)}</td>
        <td class="mono">${score(item.score)}</td><td>${tag(item)}</td></tr>`).join("");
    const list = items.length
      ? `<div class="nv-list"><table><thead><tr><th>Rank</th><th>Transaction</th><th>Hop</th><th>${escape(lead)}</th><th>GBT</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`
      : `<div class="table-empty">No other transactions share an account with this alert on day ${escape(data.day)}.</div>`;
    return `${picker(data, comparison)}<p class="muted-copy">Same-day transactions within ${escape(data.hops)} shared accounts of this alert, ranked by ${escape(lead)}.
        ${leads} ${leads === 1 ? "is a lead" : "are leads"} (flagged by ${escape(lead)}, not by GBT).${capped} Arrows show money flow.</p>
      <div class="nv-legend"><span><i style="background:var(--red)"></i>Selected alert</span><span><i style="background:var(--amber)"></i>${escape(lead)} lead</span>
        <span><i style="background:#c75a63;opacity:.7"></i>Other GBT alert</span><span><i style="background:var(--blue);opacity:.6"></i>Related, shaded by ${escape(lead)} rank</span></div>
      <div class="nv-layout"><div><div id="nv-graph" class="nv-graph" role="img" aria-label="Transaction network around the selected alert"></div><div id="nv-detail" class="nv-detail"></div></div>${list}</div>`;
  }

  function describe(item) {
    if (!item) return "";
    const role = item.hop === 0 ? "Selected alert" : `Hop ${item.hop} · ${leadName(item.leadModel)} rank ${item.lead_rank}`;
    return `${escape(role)} · <span class="mono">${escape(item.edge_id)}</span> · ${escape(item.sender)} → ${escape(item.receiver)} · ${escape(amount(item))} · ${escape(item.payment_format)} · GBT ${score(item.score)} · ${escape(leadName(item.leadModel))} ${score(item.lead_score)}`;
  }

  function select(edgeId) {
    if (!cy) return;
    const edge = cy.getElementById(`e${edgeId}`);
    if (edge.empty()) return;
    cy.elements().unselect();
    edge.select();
    cy.animate({ center: { eles: edge }, duration: 250 });
    document.querySelectorAll(".nv-row").forEach((row) => row.classList.toggle("active", row.dataset.nvEdge === String(edgeId)));
    const detail = document.getElementById("nv-detail");
    if (detail) detail.innerHTML = describe(edge.data("item"));
  }

  function mount(data) {
    const container = document.getElementById("nv-graph");
    if (cy) { cy.destroy(); cy = null; }
    if (!container || typeof cytoscape !== "function" || !data.center) return;
    const center = { ...data.center, leadModel: data.lead_model };
    const items = (data.items ?? []).map((item) => ({ ...item, leadModel: data.lead_model }));
    const total = Math.max(items.length, 1);

    // Ring 0 holds the alert's accounts; other accounts sit at the lowest hop that reaches them.
    const ring = new Map([[center.sender_node_id, 0], [center.receiver_node_id, 0]]);
    const names = new Map([[center.sender_node_id, center.sender], [center.receiver_node_id, center.receiver]]);
    items.forEach((item) => {
      [[item.sender_node_id, item.sender], [item.receiver_node_id, item.receiver]].forEach(([id, name]) => {
        if (!ring.has(id) || ring.get(id) > item.hop) ring.set(id, item.hop);
        names.set(id, name);
      });
    });
    const nodes = [...ring].map(([id, level]) => ({
      data: { id: `n${id}`, label: String(names.get(id) ?? id).split(" · ").pop(), level },
    }));
    const edge = (item, kind) => ({
      data: {
        id: `e${item.edge_id}`, source: `n${item.sender_node_id}`, target: `n${item.receiver_node_id}`,
        kind, shade: 0.25 + 0.65 * (1 - (item.lead_rank - 1) / total), item,
      },
    });
    const edges = [edge(center, "center"), ...items.map((item) => edge(item, item.lead ? "lead" : item.flagged ? "alert" : "related"))];

    const red = color("--red", "#f16d72");
    const amber = color("--amber", "#f0ad55");
    const blue = color("--blue", "#66a9ff");
    const teal = color("--teal", "#19c6b5");
    cy = cytoscape({
      container,
      elements: [...nodes, ...edges],
      wheelSensitivity: 0.3,
      layout: {
        name: "concentric", concentric: (node) => 10 - node.data("level"), levelWidth: () => 1,
        minNodeSpacing: 28, padding: 24, animate: false,
      },
      style: [
        { selector: "node", style: {
          width: 14, height: 14, "background-color": "#2a4256", "border-width": 1, "border-color": "#3d5a72",
          label: "data(label)", color: "#8fa5b8", "font-size": 8, "text-valign": "bottom", "text-margin-y": 4,
        } },
        { selector: "node[level = 0]", style: { width: 22, height: 22, "background-color": "#0f3a3a", "border-color": teal, "border-width": 2, color: "#d8e6f0" } },
        { selector: "edge", style: {
          width: 1.6, "curve-style": "bezier", "target-arrow-shape": "triangle", "arrow-scale": 0.8,
          "line-color": blue, "target-arrow-color": blue, opacity: "data(shade)",
        } },
        { selector: "edge[kind = 'alert']", style: { "line-color": "#c75a63", "target-arrow-color": "#c75a63", width: 2.2, opacity: 0.75 } },
        { selector: "edge[kind = 'lead']", style: { "line-color": amber, "target-arrow-color": amber, width: 3.4, opacity: 1 } },
        { selector: "edge[kind = 'center']", style: { "line-color": red, "target-arrow-color": red, width: 5, opacity: 1, "z-index": 10 } },
        { selector: "edge:selected", style: { "overlay-color": "#ffffff", "overlay-opacity": 0.18, "overlay-padding": 4 } },
      ],
    });
    cy.on("tap", "edge", (event) => select(event.target.data("item").edge_id));
    select(center.edge_id);
  }

  document.addEventListener("click", (event) => {
    const row = event.target.closest("[data-nv-edge]");
    if (row) select(row.dataset.nvEdge);
  });

  return { render, mount };
})();
