"""Streamlit shell for the TemporalGINE transaction review dashboard."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from api import ApiClient, ApiError


st.set_page_config(page_title="AML Transaction Review", layout="wide")


def show_api_error(error: ApiError) -> None:
    st.error(f"Could not load data from the backend. {error}")
    st.caption("Start the FastAPI service and check AML_API_URL, then retry.")


def read_items(response: Any, key: str = "items") -> list[dict[str, Any]]:
    if not isinstance(response, dict) or not isinstance(response.get(key), list):
        raise ApiError(f"Expected a '{key}' list in the backend response.")
    return response[key]


def read_object(response: Any, key: str) -> dict[str, Any]:
    if not isinstance(response, dict) or not isinstance(response.get(key), dict):
        raise ApiError(f"Expected a '{key}' object in the backend response.")
    return response[key]


def show_queue(api: ApiClient) -> None:
    st.header("Daily alert queue")
    st.caption(
        "Flagged transactions are ordered by model score. The score is a ranking "
        "aid (0–1), not a probability, verdict, or explanation."
    )

    with st.sidebar:
        st.subheader("Queue filters")
        day_text = st.text_input("Scored day (blank for latest)", value="")
        score_min, score_max = st.slider("Score range", 0.0, 1.0, (0.0, 1.0), 0.01)
        amount_min = st.number_input("Minimum amount", min_value=0.0, value=0.0)
        amount_max = st.number_input(
            "Maximum amount (0 = no upper limit)", min_value=0.0, value=0.0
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
    st.caption(f"Scored day: {scored_day} · {len(alerts)} flagged transactions")
    if not alerts:
        st.info("No flagged transactions match these filters.")
        return

    st.dataframe(
        alerts,
        hide_index=True,
        use_container_width=True,
        column_config={
            "score": st.column_config.NumberColumn(
                "Ranking score", format="%.4f", help="Ranking aid only; not a probability."
            ),
            "amount_paid": st.column_config.NumberColumn("Amount sent", format="%.2f"),
            "amount_received": st.column_config.NumberColumn(
                "Amount received", format="%.2f"
            ),
        },
    )

    edge_ids = [item["edge_id"] for item in alerts if "edge_id" in item]
    if not edge_ids:
        st.warning("The backend response did not include edge_id values.")
        return
    selected_id = st.selectbox("Review transaction", edge_ids, format_func=str)
    show_transaction(api, selected_id, scored_day)


def show_transaction(api: ApiClient, edge_id: Any, day: Any) -> None:
    try:
        response = api.get(f"/transactions/{edge_id}", day=day)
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

    st.subheader(f"Transaction {edge_id}")
    st.caption("Score is a ranking aid for review, not a verdict.")
    detail_tabs = st.tabs(
        ["Transaction context", "Party activity", "Network view", "Case action"]
    )

    with detail_tabs[0]:
        st.write(transaction)
        signals = transaction.get("signals", [])
        st.markdown("**Transaction attributes (not model explanations)**")
        if signals:
            st.write(", ".join(str(signal) for signal in signals))
        else:
            st.info("No plain-language transaction signals are available.")

    with detail_tabs[1]:
        sender_id = transaction.get("sender_node_id")
        receiver_id = transaction.get("receiver_node_id")
        activity_day = transaction.get("day", day)
        if sender_id is None or receiver_id is None:
            st.info("The backend must provide sender_node_id and receiver_node_id.")
        else:
            for label, node_id in (("Sender", sender_id), ("Receiver", receiver_id)):
                st.markdown(f"**{label} · {node_id}**")
                try:
                    activity = api.get(
                        f"/accounts/{node_id}/activity", before_day=activity_day
                    )
                    if not isinstance(activity, dict):
                        raise ApiError("Expected account activity in the backend response.")
                    daily_activity = read_items(activity, "daily_activity")
                    if daily_activity:
                        st.line_chart(
                            daily_activity,
                            x="day",
                            y=["sent_amount", "received_amount"],
                        )
                    else:
                        st.info("No prior-day activity is available.")
                    st.dataframe(
                        read_items(activity, "counterparties"),
                        hide_index=True,
                        use_container_width=True,
                    )
                    st.caption(
                        f"Burst days: {activity.get('burst_days', [])} · "
                        f"Pass-through events: {activity.get('pass_through_count', 0)}"
                    )
                    pass_through = read_items(activity, "pass_through_events")
                    if pass_through:
                        st.dataframe(
                            pass_through,
                            hide_index=True,
                            use_container_width=True,
                        )
                except ApiError as error:
                    show_api_error(error)

    with detail_tabs[2]:
        try:
            network = api.get(f"/transactions/{edge_id}/network", day=day)
            network_edges = read_items(network, "edges")
            if network_edges:
                st.dataframe(
                    network_edges,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "flagged": st.column_config.CheckboxColumn(
                            "Flagged", help="Flag status from the scoring output."
                        )
                    },
                )
                st.caption(
                    "Follow the directed sender → receiver links to inspect fan-out, "
                    "fan-in, and possible pass-through paths."
                )
            else:
                st.info("No counterparty transactions are available for this day.")
        except ApiError as error:
            show_api_error(error)

    with detail_tabs[3]:
        st.caption("The backend should record the authenticated reviewer and decision time.")
        with st.form(f"case-action-{edge_id}"):
            decision = st.selectbox(
                "Decision", ["escalate", "false_positive", "needs_info"]
            )
            reviewer = st.text_input("Reviewer")
            notes = st.text_area("Notes")
            submitted = st.form_submit_button("Save case action")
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


def show_unscored(api: ApiClient) -> None:
    st.header("Could not score")
    st.caption("Transactions rejected for unseen currency or payment format.")
    day_text = st.text_input("Scored day (blank for latest)", key="unscored-day")
    if day_text and not day_text.isdigit():
        st.warning("Scored day must be a non-negative integer.")
        return
    params = {"day": int(day_text)} if day_text else {}
    try:
        response = api.get("/unscored", **params)
        items = read_items(response)
    except ApiError as error:
        show_api_error(error)
        return
    if items:
        st.dataframe(items, hide_index=True, use_container_width=True)
    else:
        st.info("No unscored transactions were reported.")


def main() -> None:
    api = ApiClient(os.getenv("AML_API_URL", "http://localhost:8000"))
    st.title("AML Transaction Review")
    st.caption("TemporalGINE daily alert review · Backend: FastAPI")
    page = st.sidebar.radio("Workspace", ["Alert queue", "Could not score"])
    if page == "Alert queue":
        show_queue(api)
    else:
        show_unscored(api)


if __name__ == "__main__":
    main()
