"""Build causal tabular feature tables (train/val/test.parquet) for XGBoost GBT.

Follows docs/CONTRACTS.md §2-§4:
- Excludes raw Timestamp and labels (is_laundering) from model features.
- Derives edge_day = Timestamp // 86400.
- For every transaction on day d across train, val, and test, computes causal
  historical node activity strictly from earlier days (event_day < d) for both
  src_node_id and dst_node_id. Day-0 rows receive exact zeros for all
  historical features.
- Preserves integer category IDs matching categorical_maps.json for XGBoost
  native categorical splitting (enable_categorical=True).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

# Add the repository root to sys.path so direct script invocation
# (`python ml/gbt-pipeline/01_build_gbt_tables.py`) can import `ml.config`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.config import (
    EDGE_CATEGORICAL_COLS,
    EDGE_CONTINUOUS_COLS,
    EDGES_PATH,
    NODE_FEATURE_COLS,
    NODE_LOG1P_COLS,
)

# Canonical day duration from docs/CONTRACTS.md §4 (floor(Timestamp / 86400)).
DAY_SECONDS = 86_400
# Mirror the 20 node behavioral features for both transaction endpoints using
# strictly earlier days (event_day < d) so GBT matches GNN information access.
SRC_HISTORICAL_COLS = [f"src_{col}" for col in NODE_FEATURE_COLS]
DST_HISTORICAL_COLS = [f"dst_{col}" for col in NODE_FEATURE_COLS]
# Ordered model input schema: edge continuous + edge categorical + src/dst causal history.
FEATURE_COLS = list(EDGE_CONTINUOUS_COLS) + list(EDGE_CATEGORICAL_COLS) + SRC_HISTORICAL_COLS + DST_HISTORICAL_COLS


def validate_inputs(preprocessing_dir: Path) -> tuple[dict, dict]:
    """Ensure categorical_maps.json and manifest.json exist and are valid."""
    cat_path = preprocessing_dir / "categorical_maps.json"
    manifest_path = preprocessing_dir / "manifest.json"
    if not cat_path.exists():
        raise FileNotFoundError(f"missing categorical_maps.json: {cat_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest.json: {manifest_path}")
    cat_maps = json.loads(cat_path.read_text())
    for key in ("payment_format", "currency", "receiving_currency"):
        if not isinstance(cat_maps.get(key), dict) or not cat_maps[key]:
            raise ValueError(f"invalid or empty categorical map '{key}' in {cat_path}")
    manifest = json.loads(manifest_path.read_text())
    # Refuse to build tables if upstream preprocessing used a different causal rule.
    if manifest.get("causal_rule_version") != "causal-day-v1":
        raise ValueError(
            f"unexpected causal_rule_version in {manifest_path}: {manifest.get('causal_rule_version')}"
        )
    return cat_maps, manifest


def build_tables(
    edges_path: Path,
    preprocessing_dir: Path,
    output_dir: Path,
    scalers_out: Path | None = None,
) -> dict[str, int]:
    """Build train.parquet, val.parquet, test.parquet and feature_scalers.json."""
    cat_maps, _ = validate_inputs(preprocessing_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    # Materialize base edge projection with canonical edge_day = floor(Timestamp / 86400).
    # Keep log_amount in DOUBLE until after cumulative variance/sum computations so
    # multi-million-row accumulations do not suffer float32 cancellation, while casting
    # static per-edge continuous inputs to FLOAT to keep output Parquet files compact.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE edges_day AS
        SELECT
            edge_id::BIGINT AS edge_id,
            src_node_id::BIGINT AS src_node_id,
            dst_node_id::BIGINT AS dst_node_id,
            Timestamp::BIGINT AS Timestamp,
            (Timestamp // {DAY_SECONDS})::BIGINT AS edge_day,
            y::INTEGER AS y,
            split::VARCHAR AS split,
            log_amount::DOUBLE AS log_amount,
            log_amount_received::DOUBLE AS log_amount_received,
            is_cross_currency::FLOAT AS is_cross_currency,
            is_cross_bank::FLOAT AS is_cross_bank,
            is_self_loop::FLOAT AS is_self_loop,
            hour_sin::FLOAT AS hour_sin,
            hour_cos::FLOAT AS hour_cos,
            dow_sin::FLOAT AS dow_sin,
            dow_cos::FLOAT AS dow_cos,
            log_gap_src_prev_out::FLOAT AS log_gap_src_prev_out,
            log_gap_src_prev_in::FLOAT AS log_gap_src_prev_in,
            log_gap_dst_prev_in::FLOAT AS log_gap_dst_prev_in,
            log_src_out_24h::FLOAT AS log_src_out_24h,
            log_dst_in_24h::FLOAT AS log_dst_in_24h,
            payment_format_id::INTEGER AS payment_format_id,
            currency_id::INTEGER AS currency_id,
            receiving_currency_id::INTEGER AS receiving_currency_id
        FROM read_parquet(?)
        """,
        [str(edges_path)],
    )

    # Validate categorical IDs fall within categorical_maps.json domain.
    domain_checks = [
        ("payment_format_id", len(cat_maps["payment_format"])),
        ("currency_id", len(cat_maps["currency"])),
        ("receiving_currency_id", len(cat_maps["receiving_currency"])),
    ]
    for col, size in domain_checks:
        bad = con.execute(
            f"SELECT count(*) FROM edges_day WHERE {col} IS NULL OR {col} < 0 OR {col} >= {size}"
        ).fetchone()[0]
        if bad:
            raise ValueError(f"{col} has {bad} out-of-range IDs relative to categorical_maps.json (size={size})")

    # Daily per-node outgoing and incoming aggregates.
    # Leaving daily_max_log_sent NULL on days without outgoing activity (via LEFT JOIN
    # below) ensures cumulative max(...) OVER w ignores receive-only days cleanly.
    # Pass-through ratio mirrors 02_build_graph.py by excluding self-loops from the
    # denominator and counting outgoing transfers within 24h of a prior incoming transfer.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE daily_out AS
        SELECT
            src_node_id AS node_id,
            edge_day,
            count(*)::BIGINT AS daily_out,
            count(DISTINCT dst_node_id)::BIGINT AS daily_fanout,
            sum(log_amount)::DOUBLE AS daily_sum_log_sent,
            sum(log_amount * log_amount)::DOUBLE AS daily_sum_log_sent_sq,
            max(log_amount)::DOUBLE AS daily_max_log_sent,
            sum(is_cross_bank::BIGINT)::DOUBLE AS daily_cross_bank_out,
            sum(is_cross_currency::BIGINT)::DOUBLE AS daily_cross_currency_out,
            sum(is_self_loop::BIGINT)::DOUBLE AS daily_self_loop_out,
            coalesce(sum((log_gap_src_prev_in < ln(1.0 + {DAY_SECONDS}))::BIGINT) FILTER (WHERE is_self_loop = 0), 0)::DOUBLE AS daily_pt_num,
            (count(*) FILTER (WHERE is_self_loop = 0))::DOUBLE AS daily_pt_den
        FROM edges_day
        GROUP BY src_node_id, edge_day
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_in AS
        SELECT
            dst_node_id AS node_id,
            edge_day,
            count(*)::BIGINT AS daily_in,
            count(DISTINCT src_node_id)::BIGINT AS daily_fanin,
            sum(log_amount)::DOUBLE AS daily_sum_log_recv,
            sum(log_amount * log_amount)::DOUBLE AS daily_sum_log_recv_sq,
            max(log_amount)::DOUBLE AS daily_max_log_recv
        FROM edges_day
        GROUP BY dst_node_id, edge_day
        """
    )

    # First-seen day tables give exact O(E) cumulative distinct counts without a
    # quadratic event_day < d self-join: each (node, counterparty) or (node, currency)
    # contributes +1 only on its first active day, so prefix sums over earlier days
    # equal exact historical count(DISTINCT ...).
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_new_cp AS
        SELECT node_id, first_day AS edge_day, count(*)::BIGINT AS daily_new_cp
        FROM (
            SELECT src_node_id AS node_id, dst_node_id, min(edge_day) AS first_day
            FROM edges_day
            GROUP BY src_node_id, dst_node_id
        )
        GROUP BY node_id, first_day
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_new_sc AS
        SELECT node_id, first_day AS edge_day, count(*)::BIGINT AS daily_new_sc
        FROM (
            SELECT src_node_id AS node_id, currency_id, min(edge_day) AS first_day
            FROM edges_day
            GROUP BY src_node_id, currency_id
        )
        GROUP BY node_id, first_day
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE daily_new_rc AS
        SELECT node_id, first_day AS edge_day, count(*)::BIGINT AS daily_new_rc
        FROM (
            SELECT dst_node_id AS node_id, currency_id, min(edge_day) AS first_day
            FROM edges_day
            GROUP BY dst_node_id, currency_id
        )
        GROUP BY node_id, first_day
        """
    )

    # Enumerate every (node_id, edge_day) that appears as either src or dst so
    # downstream equi-joins find a row even when a node only sends or only receives on day d.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE active_node_days AS
        SELECT src_node_id AS node_id, edge_day FROM edges_day
        UNION
        SELECT dst_node_id AS node_id, edge_day FROM edges_day
        """
    )

    # Accumulate strictly over preceding days (ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING).
    # Because active_node_days is unique on (node_id, edge_day) and ordered by edge_day,
    # 1 PRECEDING guarantees strictly earlier days (event_day < d), and first active day = 0.
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE node_day_cum AS
        WITH joined AS (
            SELECT
                a.node_id,
                a.edge_day,
                coalesce(o.daily_out, 0) AS daily_out,
                coalesce(o.daily_fanout, 0) AS daily_fanout,
                coalesce(o.daily_sum_log_sent, 0.0) AS daily_sum_log_sent,
                coalesce(o.daily_sum_log_sent_sq, 0.0) AS daily_sum_log_sent_sq,
                o.daily_max_log_sent AS daily_max_log_sent,
                coalesce(o.daily_cross_bank_out, 0.0) AS daily_cross_bank_out,
                coalesce(o.daily_cross_currency_out, 0.0) AS daily_cross_currency_out,
                coalesce(o.daily_self_loop_out, 0.0) AS daily_self_loop_out,
                coalesce(o.daily_pt_num, 0.0) AS daily_pt_num,
                coalesce(o.daily_pt_den, 0.0) AS daily_pt_den,
                coalesce(i.daily_in, 0) AS daily_in,
                coalesce(i.daily_fanin, 0) AS daily_fanin,
                coalesce(i.daily_sum_log_recv, 0.0) AS daily_sum_log_recv,
                coalesce(i.daily_sum_log_recv_sq, 0.0) AS daily_sum_log_recv_sq,
                i.daily_max_log_recv AS daily_max_log_recv,
                coalesce(cp.daily_new_cp, 0) AS daily_new_cp,
                coalesce(sc.daily_new_sc, 0) AS daily_new_sc,
                coalesce(rc.daily_new_rc, 0) AS daily_new_rc
            FROM active_node_days a
            LEFT JOIN daily_out o ON o.node_id = a.node_id AND o.edge_day = a.edge_day
            LEFT JOIN daily_in i ON i.node_id = a.node_id AND i.edge_day = a.edge_day
            LEFT JOIN daily_new_cp cp ON cp.node_id = a.node_id AND cp.edge_day = a.edge_day
            LEFT JOIN daily_new_sc sc ON sc.node_id = a.node_id AND sc.edge_day = a.edge_day
            LEFT JOIN daily_new_rc rc ON rc.node_id = a.node_id AND rc.edge_day = a.edge_day
        ),
        cum AS (
            SELECT
                node_id,
                edge_day,
                coalesce(sum(daily_out) OVER w, 0)::DOUBLE AS out_degree,
                coalesce(sum(daily_in) OVER w, 0)::DOUBLE AS in_degree,
                coalesce(sum(daily_new_cp) OVER w, 0)::DOUBLE AS unique_counterparties,
                coalesce(sum(daily_sum_log_sent) OVER w, 0.0)::DOUBLE AS sum_log_sent,
                coalesce(sum(daily_sum_log_recv) OVER w, 0.0)::DOUBLE AS sum_log_recv,
                coalesce(sum(daily_sum_log_sent_sq) OVER w, 0.0)::DOUBLE AS sum_log_sent_sq,
                coalesce(sum(daily_sum_log_recv_sq) OVER w, 0.0)::DOUBLE AS sum_log_recv_sq,
                (coalesce(sum(daily_new_sc) OVER w, 0) + coalesce(sum(daily_new_rc) OVER w, 0))::DOUBLE AS currency_diversity,
                coalesce(max(daily_max_log_sent) OVER w, 0.0)::DOUBLE AS max_log_sent,
                coalesce(max(daily_max_log_recv) OVER w, 0.0)::DOUBLE AS max_log_recv,
                coalesce(sum(daily_cross_bank_out) OVER w, 0.0)::DOUBLE AS cum_cross_bank,
                coalesce(sum(daily_cross_currency_out) OVER w, 0.0)::DOUBLE AS cum_cross_currency,
                coalesce(sum(daily_self_loop_out) OVER w, 0.0)::DOUBLE AS cum_self_loop,
                coalesce(sum(daily_pt_num) OVER w, 0.0)::DOUBLE AS cum_pt_num,
                coalesce(sum(daily_pt_den) OVER w, 0.0)::DOUBLE AS cum_pt_den,
                coalesce(sum((daily_out > 0)::BIGINT) OVER w, 0)::DOUBLE AS active_days_out,
                coalesce(max(daily_out) OVER w, 0)::DOUBLE AS max_daily_out,
                coalesce(max(daily_fanout) OVER w, 0)::DOUBLE AS max_daily_fanout,
                coalesce(max(daily_fanin) OVER w, 0)::DOUBLE AS max_daily_fanin
            FROM joined
            WINDOW w AS (PARTITION BY node_id ORDER BY edge_day ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT
            node_id,
            edge_day,
            out_degree::FLOAT AS out_degree,
            in_degree::FLOAT AS in_degree,
            unique_counterparties::FLOAT AS unique_counterparties,
            sum_log_sent::FLOAT AS sum_log_sent,
            sum_log_recv::FLOAT AS sum_log_recv,
            (CASE WHEN out_degree > 0 THEN sum_log_sent / out_degree ELSE 0.0 END)::FLOAT AS mean_log_sent,
            (CASE WHEN in_degree > 0 THEN sum_log_recv / in_degree ELSE 0.0 END)::FLOAT AS mean_log_recv,
            currency_diversity::FLOAT AS currency_diversity,
            max_log_sent::FLOAT AS max_log_sent,
            max_log_recv::FLOAT AS max_log_recv,
            -- Exact sample standard deviation from sufficient statistics (n, sum_x, sum_x2);
            -- greatest(0.0, ...) guards against tiny negative float rounding on identical values.
            (CASE WHEN out_degree > 1 THEN sqrt(greatest(0.0, (sum_log_sent_sq - (sum_log_sent * sum_log_sent) / out_degree) / (out_degree - 1.0))) ELSE 0.0 END)::FLOAT AS std_log_sent,
            (CASE WHEN in_degree > 1 THEN sqrt(greatest(0.0, (sum_log_recv_sq - (sum_log_recv * sum_log_recv) / in_degree) / (in_degree - 1.0))) ELSE 0.0 END)::FLOAT AS std_log_recv,
            (CASE WHEN out_degree > 0 THEN cum_cross_bank / out_degree ELSE 0.0 END)::FLOAT AS cross_bank_out_ratio,
            (CASE WHEN out_degree > 0 THEN cum_cross_currency / out_degree ELSE 0.0 END)::FLOAT AS cross_currency_out_ratio,
            (CASE WHEN out_degree > 0 THEN cum_self_loop / out_degree ELSE 0.0 END)::FLOAT AS self_loop_ratio,
            (CASE WHEN cum_pt_den > 0 THEN cum_pt_num / cum_pt_den ELSE 0.0 END)::FLOAT AS pass_through_ratio,
            active_days_out::FLOAT AS active_days_out,
            max_daily_out::FLOAT AS max_daily_out,
            max_daily_fanout::FLOAT AS max_daily_fanout,
            max_daily_fanin::FLOAT AS max_daily_fanin
        FROM cum
        """
    )

    src_select = ", ".join(f"s.{col} AS src_{col}" for col in NODE_FEATURE_COLS)
    dst_select = ", ".join(f"d.{col} AS dst_{col}" for col in NODE_FEATURE_COLS)
    edge_cont_select = ", ".join(f"e.{col}::FLOAT AS {col}" for col in EDGE_CONTINUOUS_COLS)
    edge_cat_select = ", ".join(f"e.{col}::INTEGER AS {col}" for col in EDGE_CATEGORICAL_COLS)

    # Materialize per-transaction tabular rows, deliberately dropping raw Timestamp,
    # src_node_id, dst_node_id, and split so they cannot enter model features.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE gbt_features AS
        SELECT
            e.edge_id,
            e.edge_day,
            e.y,
            e.split,
            {edge_cont_select},
            {edge_cat_select},
            {src_select},
            {dst_select}
        FROM edges_day e
        JOIN node_day_cum s ON s.node_id = e.src_node_id AND s.edge_day = e.edge_day
        JOIN node_day_cum d ON d.node_id = e.dst_node_id AND d.edge_day = e.edge_day
        """
    )

    # Write deterministic (edge_day, edge_id)-ordered split tables for train/val/test.
    select_cols = ", ".join(["edge_id", "edge_day", "y", *FEATURE_COLS])
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        out_path = output_dir / f"{split}.parquet"
        con.execute(
            f"""
            COPY (
                SELECT {select_cols}
                FROM gbt_features
                WHERE split = '{split}'
                ORDER BY edge_day, edge_id
            ) TO '{out_path.resolve()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        n_rows = con.execute(
            "SELECT count(*) FROM gbt_features WHERE split = ?", [split]
        ).fetchone()[0]
        counts[split] = int(n_rows)
        print(f"wrote {out_path} ({n_rows:,} rows)")

    # Record exact feature schema and train-only summary statistics (no scaling applied for tree splits).
    continuous_cols = list(EDGE_CONTINUOUS_COLS) + SRC_HISTORICAL_COLS + DST_HISTORICAL_COLS
    agg_exprs = []
    for col in continuous_cols:
        agg_exprs.append(f"avg({col}::DOUBLE)")
        agg_exprs.append(f"coalesce(stddev_pop({col}::DOUBLE), 0.0)")
    stats_row = con.execute(
        f"SELECT {', '.join(agg_exprs)} FROM gbt_features WHERE split = 'train'"
    ).fetchone()
    train_means = [float(stats_row[2 * i]) for i in range(len(continuous_cols))]
    train_stds = [float(stats_row[2 * i + 1]) for i in range(len(continuous_cols))]

    scaler_payload = {
        "format": "gbt-scalers-v1",
        "fit_split": "train",
        "scaling": "none",
        "categorical_handling": "enable_categorical",
        "day_seconds": DAY_SECONDS,
        "node_feature_cols": list(NODE_FEATURE_COLS),
        "node_log1p_cols": list(NODE_LOG1P_COLS),
        "edge_continuous_cols": list(EDGE_CONTINUOUS_COLS),
        "edge_categorical_cols": list(EDGE_CATEGORICAL_COLS),
        "src_historical_cols": SRC_HISTORICAL_COLS,
        "dst_historical_cols": DST_HISTORICAL_COLS,
        "feature_cols": FEATURE_COLS,
        "continuous_cols": continuous_cols,
        "train_mean": train_means,
        "train_std": train_stds,
    }
    scaler_text = json.dumps(scaler_payload, indent=2) + "\n"

    out_scalers_path = output_dir / "feature_scalers.json"
    out_scalers_path.write_text(scaler_text)
    print(f"wrote {out_scalers_path}")

    if scalers_out is not None:
        scalers_out.parent.mkdir(parents=True, exist_ok=True)
        scalers_out.write_text(scaler_text)
        print(f"wrote {scalers_out}")
    elif not (preprocessing_dir / "feature_scalers.json").exists():
        # Populate preprocessing_dir only if static pipeline has not already created scalers-v1.
        preproc_scalers = preprocessing_dir / "feature_scalers.json"
        preproc_scalers.write_text(scaler_text)
        print(f"wrote {preproc_scalers}")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal GBT train/val/test parquet tables")
    parser.add_argument("--edges", type=Path, default=EDGES_PATH)
    parser.add_argument("--preprocessing-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/gbt-pipeline"))
    parser.add_argument("--scalers-out", type=Path, default=None)
    args = parser.parse_args()
    preprocessing_dir = args.preprocessing_dir or args.edges.parent
    build_tables(args.edges, preprocessing_dir, args.output_dir, args.scalers_out)


if __name__ == "__main__":
    main()
