"""Streamlit frontend for the GNN transaction review workflow."""

from __future__ import annotations

import os
from html import escape
from typing import Any

import streamlit as st

from api import ApiClient, ApiError


st.set_page_config(
    page_title="Signal | Transaction review",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #e8f1fb;
        --muted: #91a5bd;
        --line: #1b304a;
        --canvas: #071426;
        --panel: #0c1d32;
        --teal: #16c9be;
        --teal-soft: #10373e;
        --amber: #f3b34d;
        --amber-soft: #382c1e;
    }
    .stApp {
        background: radial-gradient(ellipse at 70% -15%, #102b46 0, transparent 38%),
                    var(--canvas);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(7, 20, 38, .82); }
    [data-testid="stSidebar"] {
        background: #081629; border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
    .block-container { max-width: 1540px; padding-top: 1.5rem; padding-bottom: 3rem; }
    h1, h2, h3, p, label, button, [data-testid="stMetricValue"] {
        font-family: 'Segoe UI', Inter, sans-serif;
    }
    h1 { letter-spacing: -0.04em; font-weight: 700; color: #f4f8ff; }
    h2, h3 { letter-spacing: -0.025em; color: #e6eff9; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #10243b, #0b1b2f);
        border: 1px solid #1b3450; border-radius: 11px;
        padding: .8rem 1rem; box-shadow: 0 8px 22px rgba(0,0,0,.14);
    }
    [data-testid="stMetricLabel"] { color: #9aadc2; font-size: .76rem; }
    [data-testid="stMetricValue"] { color: #f4f8ff; font-size: 1.5rem; }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line); border-radius: 9px; overflow: hidden;
    }
    div[data-testid="stTabs"] button { font-weight: 600; color: #9bb0c8; }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--teal); border-bottom-color: var(--teal);
    }
    [data-testid="stSidebar"] [data-baseweb="input"] > div,
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #0d2037; border-color: #203851;
    }
    [data-testid="stSidebar"] input { color: var(--ink); }
    [data-testid="stSidebar"] [role="radiogroup"] label { color: #a9bbce; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        color: var(--teal); background: #10243b;
    }
    [data-testid="stAlert"] { border: 1px solid #24415d; background: #10233a; }
    [data-testid="stExpander"] {
        background: #0c1d32; border: 1px solid var(--line); border-radius: 9px;
    }
    .brand-lockup { display:flex; align-items:center; gap:.65rem; margin:.2rem 0 1.35rem; }
    .brand-mark {
        display:grid; place-items:center; width:2.2rem; height:2.2rem;
        border-radius:9px; color:#062130; background:var(--teal); font-size:1.15rem;
        box-shadow: 0 0 18px rgba(22,201,190,.22);
    }
    .brand-name { font-size:1.05rem; font-weight:700; color:#f0f5fb; }
    .brand-caption { color:var(--muted); font-size:.72rem; margin-top:.08rem; }
    .eyebrow {
        color:var(--teal); font:500 .68rem Consolas, monospace;
        letter-spacing:.13em; text-transform:uppercase; margin-bottom:.35rem;
    }
    .score-note {
        background:rgba(243,179,77,.09); border:1px solid rgba(243,179,77,.23);
        border-radius:8px; color:#e7c68e; padding:.58rem .85rem;
        margin:.45rem 0 1rem; font-size:.83rem;
    }
    .connection-card {
        background:linear-gradient(145deg, #10243b, #0a1a2d);
        border:1px solid #1c3652; border-radius:12px;
        padding:1.35rem 1.55rem; margin:1rem 0; max-width:900px;
        box-shadow:0 12px 30px rgba(0,0,0,.17);
    }
    .connection-kicker {
        color:var(--amber); font:500 .68rem Consolas, monospace;
        letter-spacing:.13em; text-transform:uppercase;
    }
    .connection-card h3 { margin:.6rem 0; color:var(--ink); }
    .connection-card p { color:var(--muted); line-height:1.6; margin-bottom:.4rem; }
    .signal {
        display:inline-block; background:var(--teal-soft); color:#5ce1d7;
        padding:.35rem .65rem; margin:.15rem .3rem .15rem 0; border-radius:20px;
        font-size:.82rem; font-weight:600;
    }
    [data-testid="stButton"] > button,
    [data-testid="stFormSubmitButton"] > button {
        border-radius:7px; border-color:#24506b;
    }
    [data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background:#0eaaa4; border-color:#0eaaa4; color:#041a25;
    }
    .mono { font-family:Consolas, monospace; }
    .muted { color:var(--muted); }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_api_error(error: ApiError) -> None:
    st.markdown(
        '<section class="connection-card">'
        '<div class="connection-kicker">Live data connection</div>'
        '<h3>No data found</h3>'
        '<p>Alert data is not available yet. '
        'Start the backend service, then reload this page. No demo transactions are shown.</p></section>',
        unsafe_allow_html=True,
    )
    st.info(
        "The app requests results from the local FastAPI scoring service at "
        "`http://localhost:8000` by default. Set `AML_API_URL` if the backend "
        "uses another address."
    )
    with st.expander("Connection details"):
        st.code(str(error))


def read_items(response: Any, key: str = "items") -> list[dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get(key), list):
        raise ApiError(f"Expected a '{key}' list in the backend response.")
    items = response[key]
    if any(not isinstance(item, dict) for item in items):
        raise ApiError(f"Expected each entry in '{key}' to be an object.")
    return items


def read_object(response: Any, key: str) -> dict[str, Any]:
    if not isinstance(response, dict) or not isinstance(response.get(key), dict):
        raise ApiError(f"Expected a '{key}' object in the backend response.")
    return response[key]


def format_amount(value: Any) -> str:
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def score_histogram(alerts: list[dict[str, Any]]) -> list[int]:
    bins = [0] * 10
    for alert in alerts:
        try:
            score = float(alert["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= score <= 1:
            bins[min(int(score * 10), 9)] += 1
    return bins


def show_queue(api: ApiClient, model_id: str) -> None:
    st.markdown(
        f'<div class="eyebrow">Daily review · {escape(model_id)}</div>',
        unsafe_allow_html=True,
    )
    st.title("Alert queue")
    st.markdown(
        '<div class="score-note"><strong>Ranking aid, not a verdict.</strong> '
        'Scores range from 0 to 1 and order transactions for review. They are '
        'not probabilities and do not explain why a transaction was flagged.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Queue filters")
        day_text = st.text_input("Scored day", help="Leave blank to use the latest day.")
        score_min, score_max = st.slider(
            "Ranking score", 0.0, 1.0, (0.0, 1.0), 0.01
        )
        amount_min = st.number_input("Minimum amount", min_value=0.0, value=0.0)
        amount_max = st.number_input(
            "Maximum amount · 0 means no limit", min_value=0.0, value=0.0
        )
        payment_format = st.text_input("Payment format")
        currency = st.text_input("Currency")
        bank = st.text_input("Bank")

    if day_text and not day_text.isdigit():
        st.warning("Scored day must be a non-negative integer.")
        return
    if amount_max > 0 and amount_max < amount_min:
        st.warning("Maximum amount must be greater than or equal to minimum amount.")
        return

    params: dict[str, Any] = {
        "score_min": score_min,
        "score_max": score_max,
        "amount_min": amount_min,
        "model": model_id,
    }
    if day_text:
        params["day"] = int(day_text)
    if amount_max > 0:
        params["amount_max"] = amount_max
    for name, value in (
        ("payment_format", payment_format),
        ("currency", currency),
        ("bank", bank),
    ):
        if value.strip():
            params[name] = value.strip()

    try:
        response = api.get("/alerts", **params)
        alerts = read_items(response)
    except ApiError as error:
        show_api_error(error)
        return

    scored_day = response.get("day", "latest")
    scores = []
    for item in alerts:
        try:
            scores.append(float(item["score"]))
        except (KeyError, TypeError, ValueError):
            continue
    top_score = f"{max(scores):.3f}" if scores else "—"
    first = alerts[0] if alerts else {}

    st.caption(f"Scored day: {scored_day} · ranked highest score first")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Flagged transactions", f"{len(alerts):,}")
    metric_cols[1].metric("Highest ranking score", top_score)
    metric_cols[2].metric(
        "Top alert amount",
        (
            f"{format_amount(first.get('amount_paid'))} "
            f"{first.get('payment_currency', '')}".strip()
            if first else "—"
        ),
    )

    if alerts:
        chart_cols = st.columns(2)
        with chart_cols[0]:
            with st.container(border=True):
                st.markdown("#### Ranking score distribution")
                st.caption("Alert counts by score band · ranking aid only")
                score_rows = [
                    {
                        "Score band": f"{index / 10:.1f}–{(index + 1) / 10:.1f}",
                        "Flagged alerts": count,
                    }
                    for index, count in enumerate(score_histogram(alerts))
                ]
                st.bar_chart(
                    score_rows,
                    x="Score band",
                    y="Flagged alerts",
                    height=210,
                )
        with chart_cols[1]:
            with st.container(border=True):
                st.markdown("#### Amount sent vs received")
                st.caption(
                    "Flagged transactions · color shows payment currency"
                )
                amount_rows = [
                    {
                        "Amount sent": item.get("amount_paid"),
                        "Amount received": item.get("amount_received"),
                        "Payment currency": item.get("payment_currency", "Unknown"),
                    }
                    for item in alerts
                    if item.get("amount_paid") is not None
                    and item.get("amount_received") is not None
                ]
                if amount_rows:
                    st.scatter_chart(
                        amount_rows,
                        x="Amount sent",
                        y="Amount received",
                        color="Payment currency",
                        height=210,
                    )
                else:
                    st.caption("Amount values are not available for this queue.")

        st.subheader("Flagged transactions · highest score first")
        st.dataframe(
            alerts,
            hide_index=True,
            width="stretch",
            column_config={
                "edge_id": st.column_config.TextColumn("Transaction ID"),
                "score": st.column_config.NumberColumn(
                    "Ranking score", format="%.4f",
                    help="A ranking aid only; not a probability or verdict.",
                ),
                "amount_paid": st.column_config.NumberColumn("Amount sent", format="%.2f"),
                "amount_received": st.column_config.NumberColumn(
                    "Amount received", format="%.2f"
                ),
            },
        )
        edge_ids = [item["edge_id"] for item in alerts if "edge_id" in item]
        if edge_ids:
            selected_id = st.selectbox(
                "Open transaction", edge_ids, format_func=str, key="selected-edge"
            )
            selected_alert = next(
                item for item in alerts if item.get("edge_id") == selected_id
            )
            show_transaction(
                api, selected_id, scored_day, selected_alert.get("score"), model_id
            )
        else:
            st.warning("The backend response did not include edge_id values.")
    else:
        st.info("No flagged transactions match these filters.")


def show_transaction(
    api: ApiClient, edge_id: Any, day: Any, score: Any, model_id: str
) -> None:
    try:
        response = api.get(f"/transactions/{edge_id}", day=day, model=model_id)
        transaction = (
            read_object(response, "transaction")
            if isinstance(response, dict) and "transaction" in response
            else response
        )
        if not isinstance(transaction, dict):
            raise ApiError("Expected transaction details in the backend response.")
    except ApiError as error:
        show_api_error(error)
        return

    st.divider()
    st.markdown(
        f'<div class="eyebrow">Transaction · {escape(str(edge_id))}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="score-note">The score helps prioritize review. '
        'It is not a probability, verdict, or explanation.</div>',
        unsafe_allow_html=True,
    )
    detail_tabs = st.tabs(
        ["Context", "Party activity", "Network", "Case action"]
    )

    with detail_tabs[0]:
        show_transaction_context(transaction, score)

    with detail_tabs[1]:
        show_party_activity(api, transaction, day)

    with detail_tabs[2]:
        show_network(api, edge_id, day, model_id)

    with detail_tabs[3]:
        show_case_action(api, edge_id)


def show_transaction_context(transaction: dict[str, Any], score: Any) -> None:
    st.subheader("Transaction context")
    st.caption("These are transaction attributes, not the model's reasons for flagging it.")
    amount_cols = st.columns(4)
    amount_cols[0].metric(
        "Amount sent",
        f"{format_amount(transaction.get('amount_paid'))} "
        f"{transaction.get('payment_currency', '')}".strip(),
    )
    amount_cols[1].metric(
        "Amount received",
        f"{format_amount(transaction.get('amount_received'))} "
        f"{transaction.get('receiving_currency', '')}".strip(),
    )
    amount_cols[2].metric(
        "Payment format", transaction.get("payment_format", "—")
    )
    try:
        score_text = f"{float(score):.4f}"
    except (TypeError, ValueError):
        score_text = "—"
    amount_cols[3].metric(
        "Ranking score",
        score_text,
        help="Used to prioritize review; not a probability or verdict.",
    )

    parties = st.columns(2)
    parties[0].markdown("**Sender**")
    parties[0].write(transaction.get("sender", transaction.get("sender_node_id", "—")))
    parties[1].markdown("**Receiver**")
    parties[1].write(
        transaction.get("receiver", transaction.get("receiver_node_id", "—"))
    )

    signals = transaction.get("signals", [])
    st.markdown("**Observed attributes**")
    if signals:
        st.markdown(
            " ".join(
                f'<span class="signal">{escape(str(signal))}</span>'
                for signal in signals
            ),
            unsafe_allow_html=True,
        )
    else:
        st.info("No plain-language transaction attributes are available.")


def show_party_activity(api: ApiClient, transaction: dict[str, Any], day: Any) -> None:
    st.subheader("Each party's recent activity")
    st.caption(
        "Only transactions before the scored day are included, matching the "
        "model's causal history."
    )
    activity_day = transaction.get("day", day)
    for label, node_id in (
        ("Sender", transaction.get("sender_node_id")),
        ("Receiver", transaction.get("receiver_node_id")),
    ):
        if node_id is None:
            st.info(f"The backend must provide a {label.lower()} node ID.")
            continue
        st.markdown(f"#### {label} · `{node_id}`")
        try:
            activity = api.get(
                f"/accounts/{node_id}/activity", before_day=activity_day
            )
            if not isinstance(activity, dict):
                raise ApiError("Expected account activity in the backend response.")
            daily = read_items(activity, "daily_activity")
            counterparties = read_items(activity, "counterparties")
            pass_through = read_items(activity, "pass_through_events")

            if daily:
                st.line_chart(
                    daily,
                    x="day",
                    y=["sent_amount", "received_amount"],
                    height=230,
                )
                st.caption("Daily sent and received amounts before the scored day.")
            else:
                st.info("No prior-day activity is available.")

            stats = st.columns(2)
            stats[0].metric("Burst days", len(activity.get("burst_days", [])))
            stats[1].metric(
                "Pass-through events", activity.get("pass_through_count", 0)
            )
            if activity.get("burst_days"):
                st.caption(f"Burst days: {', '.join(map(str, activity['burst_days']))}")
            with st.expander(f"{label} counterparties and pass-through activity"):
                st.markdown("**Counterparties**")
                if counterparties:
                    st.dataframe(
                        counterparties, hide_index=True, width="stretch"
                    )
                else:
                    st.caption("No counterparties in the available history.")
                if pass_through:
                    st.markdown("**Possible pass-through events**")
                    st.dataframe(
                        pass_through, hide_index=True, width="stretch"
                    )
        except ApiError as error:
            show_api_error(error)


def dot_escape(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def network_dot(edges: list[dict[str, Any]], selected_id: Any) -> str | None:
    statements = [
        "digraph transaction_network {",
        'graph [rankdir=LR, bgcolor="transparent", pad="0.2"];',
        'node [shape=box, style=filled, fillcolor="#10243b", '
        'fontcolor="#e8f1fb", color="#28516b"];',
        'edge [fontcolor="#a9bbce", fontname="Arial"];',
    ]
    has_link = False
    for edge in edges:
        source = edge.get("sender_node_id", edge.get("src_node_id", edge.get("sender")))
        target = edge.get(
            "receiver_node_id", edge.get("dst_node_id", edge.get("receiver"))
        )
        if source is None or target is None:
            continue
        has_link = True
        source_id = dot_escape(source)
        target_id = dot_escape(target)
        flagged = bool(edge.get("flagged", False))
        color = "#ef655f" if flagged else "#16c9be"
        width = "2.7" if str(edge.get("edge_id")) == str(selected_id) else "1.4"
        edge_id = edge.get("edge_id", "")
        score = edge.get("score")
        detail = f"#{edge_id}" if edge_id != "" else "transaction"
        if score is not None:
            detail += f" · {score}"
        label = dot_escape(detail)
        statements.append(
            f'"{source_id}" -> "{target_id}" '
            f'[color="{color}", penwidth="{width}", label="{label}"];'
        )
    statements.append("}")
    return "\n".join(statements) if has_link else None


def show_network(api: ApiClient, edge_id: Any, day: Any, model_id: str) -> None:
    st.subheader("Transaction network")
    st.caption(
        "Directed links show money flow. Flagged transactions are highlighted; "
        "look for fan-out, fan-in, and possible pass-through paths."
    )
    try:
        network = api.get(
            f"/transactions/{edge_id}/network", day=day, model=model_id
        )
        edges = read_items(network, "edges")
        dot = network_dot(edges, edge_id)
        if dot:
            st.graphviz_chart(dot, width="stretch")
        elif edges:
            st.info("The backend returned links without sender/receiver node IDs.")
        else:
            st.info("No counterparty transactions are available for this network.")
        if edges:
            st.dataframe(
                edges,
                hide_index=True,
                width="stretch",
                column_config={
                    "flagged": st.column_config.CheckboxColumn(
                        "Flagged", help="Flag status from the scoring output."
                    ),
                    "score": st.column_config.NumberColumn(
                        "Ranking score", format="%.4f"
                    ),
                },
            )
    except ApiError as error:
        show_api_error(error)


def show_case_action(api: ApiClient, edge_id: Any) -> None:
    st.subheader("Record a case action")
    st.caption("The backend should persist the reviewer and decision timestamp.")
    with st.form(f"case-action-{edge_id}"):
        decision = st.selectbox(
            "Decision", ["escalate", "false_positive", "needs_info"]
        )
        reviewer = st.text_input("Reviewer")
        notes = st.text_area("Notes", placeholder="Add context for the next reviewer.")
        submitted = st.form_submit_button("Save decision", type="primary")
    if submitted:
        if not reviewer.strip():
            st.warning("Enter a reviewer before saving this action.")
        else:
            try:
                api.post(
                    f"/transactions/{edge_id}/case-actions",
                    {
                        "decision": decision,
                        "reviewer": reviewer.strip(),
                        "notes": notes.strip(),
                    },
                )
                st.success("Case action saved.")
            except ApiError as error:
                show_api_error(error)


def show_unscored(api: ApiClient, model_id: str) -> None:
    st.markdown('<div class="eyebrow">Review coverage</div>', unsafe_allow_html=True)
    st.title("Could not score")
    st.caption(
        "Transactions rejected because their currency or payment format was not "
        "in the model's training vocabulary."
    )
    day_text = st.text_input(
        "Scored day", key="unscored-day", help="Leave blank to use the latest day."
    )
    if day_text and not day_text.isdigit():
        st.warning("Scored day must be a non-negative integer.")
        return
    params: dict[str, Any] = {"model": model_id}
    if day_text:
        params["day"] = int(day_text)
    try:
        items = read_items(api.get("/unscored", **params))
    except ApiError as error:
        show_api_error(error)
        return
    st.metric("Transactions needing review", f"{len(items):,}")
    if items:
        st.dataframe(items, hide_index=True, width="stretch")
    else:
        st.success("No unscored transactions were reported.")


def model_label(package: dict[str, Any]) -> str:
    return f"{package['family']} · seed {package['seed']}"


def show_model_comparison(api: ApiClient, packages: list[dict[str, Any]]) -> None:
    st.markdown('<div class="eyebrow">Aligned test cases</div>', unsafe_allow_html=True)
    st.title("Compare model scores")
    st.caption(
        "Each model scores the same test-split transaction IDs for the selected day. "
        "Rows are joined by edge_id; labels are not included."
    )
    ready = [package for package in packages if package.get("scoring_ready")]
    package_ids = [package["id"] for package in ready]
    labels = {package["id"]: model_label(package) for package in ready}
    preferred_families = {"gbt", "graphsage", "temporal-gine"}
    defaults = [
        package["id"]
        for package in ready
        if package["seed"] == 0 and package["family"] in preferred_families
    ]
    selected_models = st.multiselect(
        "Model packages",
        options=package_ids,
        default=defaults,
        format_func=lambda model_id: labels[model_id],
    )
    selected_limitations = [
        package["scoring_note"]
        for package in ready
        if package["id"] in selected_models and package.get("scoring_note")
    ]
    if selected_limitations:
        st.warning("Scoring limitation: " + " ".join(selected_limitations))
    day_text = st.text_input(
        "Scored day", key="comparison-day", help="Leave blank to use the latest test day."
    )
    if day_text and not day_text.isdigit():
        st.warning("Scored day must be a non-negative integer.")
        return
    if len(selected_models) < 2:
        st.info("Select at least two model packages to compare.")
        return

    offset = st.number_input(
        "Result offset", min_value=0, value=0, step=100, key="comparison-offset"
    )
    try:
        result = api.compare_scores(
            selected_models,
            day=int(day_text) if day_text else None,
            limit=100,
            offset=int(offset),
        )
        items = read_items(result)
    except ApiError as error:
        show_api_error(error)
        return

    st.caption(
        f"Day {result['day']} · {result['count']:,} aligned test transactions · "
        f"showing {len(items):,} from offset {result['offset']:,}"
    )
    if not items:
        st.info("No aligned transactions are available at this offset.")
        return
    rows = []
    for item in items:
        row: dict[str, Any] = {"edge_id": item["edge_id"]}
        for model_id in result["models"]:
            value = item["scores"][model_id]
            row[f"{labels.get(model_id, model_id)} score"] = value["score"]
            row[f"{labels.get(model_id, model_id)} flagged"] = value["flagged"]
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")


def show_model_results(api: ApiClient) -> None:
    st.markdown('<div class="eyebrow">Trained package metrics</div>', unsafe_allow_html=True)
    st.title("Model evaluation results")
    st.caption(
        "These are the metrics saved with the trained packages. Blank values "
        "indicate metrics that were not saved or evaluated; TemporalGINE's test "
        "metrics are not evaluated in the current package."
    )
    try:
        response = api.model_results()
    except ApiError as error:
        show_api_error(error)
        return
    if not isinstance(response, dict) or not isinstance(response.get("results"), list):
        raise ApiError("Expected model evaluation results from the backend.")

    rows = []
    seed_rows = []
    for result in response["results"]:
        family = result.get("family", "unknown")
        metrics = result.get("metrics")
        if not isinstance(metrics, dict):
            rows.append(
                {
                    "Model": family,
                    "Validation PR-AUC": None,
                    "Validation PR-AUC std": None,
                    "Test PR-AUC": None,
                    "Test PR-AUC std": None,
                    "Test precision @ budget": None,
                    "Test recall @ budget": None,
                }
            )
            continue
        validation = metrics.get("validation_pr_auc") or {}
        test = metrics.get("test_pr_auc")
        test_precision = metrics.get("test_precision_at_budget")
        test_recall = metrics.get("test_recall_at_budget")
        rows.append(
            {
                "Model": family,
                "Validation PR-AUC": validation.get("mean"),
                "Validation PR-AUC std": validation.get("std"),
                "Test PR-AUC": test.get("mean") if test else None,
                "Test PR-AUC std": test.get("std") if test else None,
                "Test precision @ budget": (
                    test_precision.get("mean")
                    if test_precision
                    else None
                ),
                "Test recall @ budget": (
                    test_recall.get("mean")
                    if test_recall
                    else None
                ),
            }
        )
        for seed, seed_metrics in (metrics.get("per_seed") or {}).items():
            seed_validation = seed_metrics.get("validation") or {}
            seed_test = seed_metrics.get("test") or {}
            seed_rows.append(
                {
                    "Model": family,
                    "Seed": int(seed),
                    "Validation PR-AUC": seed_validation.get("pr_auc"),
                    "Test PR-AUC": seed_test.get("pr_auc"),
                    "Test precision @ budget": seed_test.get(
                        "precision_at_budget"
                    ),
                    "Test recall @ budget": seed_test.get(
                        "recall_at_budget"
                    ),
                }
            )

    st.subheader("Across-seed summary")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.subheader("Per-seed results")
    st.dataframe(seed_rows, hide_index=True, width="stretch")


def main() -> None:
    api = ApiClient(os.getenv("AML_API_URL", "http://localhost:8000"))
    try:
        status = api.models()
    except ApiError as error:
        show_api_error(error)
        return
    packages = status.get("models")
    if not isinstance(packages, list):
        raise ApiError("Expected a model package catalog from the backend.")
    available = [
        package
        for package in packages
        if isinstance(package, dict) and isinstance(package.get("id"), str)
    ]
    selectable = [package for package in available if package.get("scoring_ready")]
    available_ids = [package["id"] for package in selectable]
    if not available_ids:
        st.error("No trained model packages are ready for scoring.")
        return
    selected_default = status.get("selected_model")
    selected_index = (
        available_ids.index(selected_default)
        if selected_default in available_ids
        else 0
    )
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">◈</div>'
            '<div><div class="brand-name">Signal</div>'
            '<div class="brand-caption">AML transaction review</div></div></div>',
            unsafe_allow_html=True,
        )
        model_id = st.selectbox(
            "Scoring model",
            available_ids,
            index=selected_index,
            format_func=lambda model_id: next(
                model_label(package)
                for package in selectable
                if package["id"] == model_id
            ),
        )
        selected_package = next(
            package for package in selectable if package["id"] == model_id
        )
        if selected_package.get("scoring_note"):
            st.warning(selected_package["scoring_note"])
        page = st.radio(
            "Workspace",
            ["Alert queue", "Compare models", "Model results", "Could not score"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Trained AML model review")

    if page == "Alert queue":
        show_queue(api, model_id)
    elif page == "Compare models":
        show_model_comparison(api, available)
    elif page == "Model results":
        show_model_results(api)
    else:
        show_unscored(api, model_id)


if __name__ == "__main__":
    main()
