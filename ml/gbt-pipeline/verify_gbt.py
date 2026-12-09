"""Verify GBT preprocessing outputs, zero NaN/Inf, day-0 zeros, and causal boundaries."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

# Allow direct CLI execution (`python ml/gbt-pipeline/verify_gbt.py`) to resolve `ml.config`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.config import EDGE_CATEGORICAL_COLS, EDGE_CONTINUOUS_COLS, NODE_FEATURE_COLS

DAY_SECONDS = 86_400
SRC_HISTORICAL_COLS = [f"src_{col}" for col in NODE_FEATURE_COLS]
DST_HISTORICAL_COLS = [f"dst_{col}" for col in NODE_FEATURE_COLS]
HISTORICAL_COLS = SRC_HISTORICAL_COLS + DST_HISTORICAL_COLS
FEATURE_COLS = list(EDGE_CONTINUOUS_COLS) + list(EDGE_CATEGORICAL_COLS) + HISTORICAL_COLS
# Raw timestamps, labels, node IDs, and raw amounts must never appear in GBT feature tables.
FORBIDDEN_COLS = {"Timestamp", "is_laundering", "split", "src_node_id", "dst_node_id", "amount_paid", "amount_received"}


def require(ok: bool, message: str) -> None:
    """Raise AssertionError with a clear diagnostic when a contract check fails."""
    if not ok:
        raise AssertionError(message)


def verify_preprocessing(preprocessing_dir: Path) -> dict:
    """Verify preprocessing package JSONs required by docs/CONTRACTS.md §2 & §7."""
    for name in ("feature_scalers.json", "categorical_maps.json", "manifest.json"):
        path = preprocessing_dir / name
        require(path.exists(), f"Missing preprocessing artifact: {path}")

    # Accept either static's scalers-v1 or GBT's gbt-scalers-v1, provided both
    # were fit on train only and match the configured continuous edge schema.
    scalers = json.loads((preprocessing_dir / "feature_scalers.json").read_text())
    require(scalers.get("fit_split") == "train", "feature_scalers.json must be fit on train")
    require(
        scalers.get("edge_continuous_cols") == list(EDGE_CONTINUOUS_COLS),
        "edge_continuous_cols mismatch in feature_scalers.json",
    )

    cat_maps = json.loads((preprocessing_dir / "categorical_maps.json").read_text())
    for key in ("payment_format", "currency", "receiving_currency"):
        require(isinstance(cat_maps.get(key), dict) and len(cat_maps[key]) > 0, f"Invalid categorical map for {key}")

    manifest = json.loads((preprocessing_dir / "manifest.json").read_text())
    require(manifest.get("causal_rule_version") == "causal-day-v1", "Unexpected causal_rule_version in manifest.json")
    print(f"[PASS] preprocessing package files verified in {preprocessing_dir}")
    return cat_maps


def verify_split_table(
    parquet_path: Path,
    expected_split: str,
    cat_maps: dict,
    con: duckdb.DuckDBPyConnection,
    edges_loaded: bool,
) -> int:
    """Verify schema, finiteness, categorical bounds, day-0 zeros, and causal boundaries."""
    require(parquet_path.exists(), f"Missing GBT table: {parquet_path}")
    tbl = f"gbt_{expected_split}"
    con.execute(f"CREATE OR REPLACE TEMP TABLE {tbl} AS SELECT * FROM read_parquet(?)", [str(parquet_path)])

    # Enforce exact column ordering so XGBoost feature alignment matches inference.
    cols = [row[0] for row in con.execute(f"DESCRIBE {tbl}").fetchall()]
    expected_cols = ["edge_id", "edge_day", "y", *FEATURE_COLS]
    require(cols == expected_cols, f"{parquet_path.name}: unexpected columns {cols}")
    require(not (set(cols) & FORBIDDEN_COLS), f"{parquet_path.name}: forbidden columns present")

    n_rows = int(con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0])
    require(n_rows > 0, f"{parquet_path.name}: empty split table")

    bad_y = con.execute(f"SELECT count(*) FROM {tbl} WHERE y IS NULL OR y NOT IN (0, 1)").fetchone()[0]
    require(bad_y == 0, f"{parquet_path.name}: {bad_y} non-binary labels")

    bad_day = con.execute(f"SELECT count(*) FROM {tbl} WHERE edge_day IS NULL OR edge_day < 0").fetchone()[0]
    require(bad_day == 0, f"{parquet_path.name}: {bad_day} invalid edge_day values")

    # Zero NULL/NaN/Inf across all numeric columns.
    numeric_cols = ["edge_id", "edge_day", "y", *EDGE_CONTINUOUS_COLS, *HISTORICAL_COLS]
    nan_checks = " OR ".join(
        f"{c} IS NULL OR isnan({c}::DOUBLE) OR isinf({c}::DOUBLE)" for c in numeric_cols
    )
    bad_num = con.execute(f"SELECT count(*) FROM {tbl} WHERE {nan_checks}").fetchone()[0]
    require(bad_num == 0, f"{parquet_path.name}: {bad_num} NULL/NaN/Inf values")

    # Categorical bounds check.
    cat_sizes = {
        "payment_format_id": len(cat_maps["payment_format"]),
        "currency_id": len(cat_maps["currency"]),
        "receiving_currency_id": len(cat_maps["receiving_currency"]),
    }
    for col, size in cat_sizes.items():
        bad_cat = con.execute(
            f"SELECT count(*) FROM {tbl} WHERE {col} IS NULL OR {col} < 0 OR {col} >= {size}"
        ).fetchone()[0]
        require(bad_cat == 0, f"{parquet_path.name}: {bad_cat} out-of-range {col} values")

    # Day-0 rows must have exact zero for all historical features.
    day0_nonzero = " OR ".join(f"{c} <> 0" for c in HISTORICAL_COLS)
    bad_day0 = con.execute(
        f"SELECT count(*) FROM {tbl} WHERE edge_day = 0 AND ({day0_nonzero})"
    ).fetchone()[0]
    require(bad_day0 == 0, f"{parquet_path.name}: {bad_day0} day-0 rows have non-zero historical features")

    if edges_loaded:
        # Split row count and edge_id identity must match edges.parquet.
        edge_count = int(
            con.execute("SELECT count(*) FROM ref_edges WHERE split = ?", [expected_split]).fetchone()[0]
        )
        require(n_rows == edge_count, f"{parquet_path.name}: row count {n_rows} != edges.parquet {edge_count}")

        mismatch_ids = con.execute(
            f"""
            SELECT count(*) FROM {tbl} t
            FULL OUTER JOIN (SELECT edge_id, edge_day FROM ref_edges WHERE split = ?) e
              ON t.edge_id = e.edge_id
            WHERE t.edge_id IS NULL OR e.edge_id IS NULL OR t.edge_day <> e.edge_day
            """,
            [expected_split],
        ).fetchone()[0]
        require(mismatch_ids == 0, f"{parquet_path.name}: edge_id or edge_day mismatch with edges.parquet")

        # Causal boundary verification (event_day < d): compare against independently
        # recomputed DuckDB prefix aggregates strictly from prior days so any
        # same-day (event_day == d) or future (event_day > d) leakage fails loudly.
        # Relative tolerance on sums accounts for float32 storage precision.
        causal_violations = con.execute(
            f"""
            SELECT count(*) FROM {tbl} t
            JOIN ref_edges e ON e.edge_id = t.edge_id
            JOIN ref_node_day s ON s.node_id = e.src_node_id AND s.edge_day = t.edge_day
            JOIN ref_node_day d ON d.node_id = e.dst_node_id AND d.edge_day = t.edge_day
            WHERE t.src_out_degree <> s.out_degree
               OR t.src_in_degree <> s.in_degree
               OR t.dst_out_degree <> d.out_degree
               OR t.dst_in_degree <> d.in_degree
               OR t.src_unique_counterparties <> s.unique_counterparties
               OR t.dst_unique_counterparties <> d.unique_counterparties
               OR t.src_active_days_out <> s.active_days_out
               OR t.src_max_daily_out <> s.max_daily_out
               OR abs(t.src_sum_log_sent - s.sum_log_sent) > greatest(1e-3, 1e-4 * abs(s.sum_log_sent))
               OR abs(t.dst_sum_log_recv - d.sum_log_recv) > greatest(1e-3, 1e-4 * abs(d.sum_log_recv))
            """
        ).fetchone()[0]
        require(
            causal_violations == 0,
            f"{parquet_path.name}: causal violation detected in {causal_violations} rows (same-day/future leakage)",
        )

    print(f"[PASS] {parquet_path.name}: {n_rows:,} rows, 0 NaN/Inf, day-0 zeros & causal boundaries verified")
    return n_rows


def _prepare_reference_edges(con: duckdb.DuckDBPyConnection, edges_path: Path) -> None:
    """Build exact reference causal counts/sums strictly from edges with event_day < d."""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ref_edges AS
        SELECT
            edge_id::BIGINT AS edge_id,
            src_node_id::BIGINT AS src_node_id,
            dst_node_id::BIGINT AS dst_node_id,
            (Timestamp // {DAY_SECONDS})::BIGINT AS edge_day,
            log_amount::DOUBLE AS log_amount,
            split::VARCHAR AS split
        FROM read_parquet(?)
        """,
        [str(edges_path)],
    )
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE ref_node_day AS
        WITH active AS (
            SELECT src_node_id AS node_id, edge_day FROM ref_edges
            UNION
            SELECT dst_node_id AS node_id, edge_day FROM ref_edges
        ),
        dout AS (
            SELECT src_node_id AS node_id, edge_day, count(*)::BIGINT AS daily_out, sum(log_amount) AS daily_sum_sent
            FROM ref_edges GROUP BY 1, 2
        ),
        din AS (
            SELECT dst_node_id AS node_id, edge_day, count(*)::BIGINT AS daily_in, sum(log_amount) AS daily_sum_recv
            FROM ref_edges GROUP BY 1, 2
        ),
        dcp AS (
            SELECT node_id, first_day AS edge_day, count(*)::BIGINT AS daily_new_cp
            FROM (SELECT src_node_id AS node_id, dst_node_id, min(edge_day) AS first_day FROM ref_edges GROUP BY 1, 2)
            GROUP BY 1, 2
        ),
        joined AS (
            SELECT
                a.node_id,
                a.edge_day,
                coalesce(o.daily_out, 0) AS daily_out,
                coalesce(o.daily_sum_sent, 0.0) AS daily_sum_sent,
                coalesce(i.daily_in, 0) AS daily_in,
                coalesce(i.daily_sum_recv, 0.0) AS daily_sum_recv,
                coalesce(c.daily_new_cp, 0) AS daily_new_cp
            FROM active a
            LEFT JOIN dout o ON o.node_id = a.node_id AND o.edge_day = a.edge_day
            LEFT JOIN din i ON i.node_id = a.node_id AND i.edge_day = a.edge_day
            LEFT JOIN dcp c ON c.node_id = a.node_id AND c.edge_day = a.edge_day
        )
        SELECT
            node_id,
            edge_day,
            coalesce(sum(daily_out) OVER w, 0)::FLOAT AS out_degree,
            coalesce(sum(daily_in) OVER w, 0)::FLOAT AS in_degree,
            coalesce(sum(daily_new_cp) OVER w, 0)::FLOAT AS unique_counterparties,
            coalesce(sum(daily_sum_sent) OVER w, 0.0)::DOUBLE AS sum_log_sent,
            coalesce(sum(daily_sum_recv) OVER w, 0.0)::DOUBLE AS sum_log_recv,
            coalesce(sum((daily_out > 0)::BIGINT) OVER w, 0)::FLOAT AS active_days_out,
            coalesce(max(daily_out) OVER w, 0)::FLOAT AS max_daily_out
        FROM joined
        WINDOW w AS (PARTITION BY node_id ORDER BY edge_day ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        """
    )


def verify_all(data_dir: Path, preprocessing_dir: Path, edges_path: Path | None = None) -> dict[str, int]:
    """Run all GBT preprocessing and causal table verification checks."""
    cat_maps = verify_preprocessing(preprocessing_dir)
    data_scalers = data_dir / "feature_scalers.json"
    if data_scalers.exists():
        payload = json.loads(data_scalers.read_text())
        require(payload.get("fit_split") == "train", f"{data_scalers}: fit_split must be train")
        require(payload.get("feature_cols") == FEATURE_COLS, f"{data_scalers}: feature_cols mismatch")

    # Resolve edges.parquet relative to preprocessing_dir unless explicitly overridden.
    resolved_edges = edges_path or (preprocessing_dir / "edges.parquet")
    if edges_path is not None and not resolved_edges.exists():
        raise FileNotFoundError(f"Missing edges.parquet: {resolved_edges}")

    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    edges_loaded = resolved_edges.exists()
    if edges_loaded:
        _prepare_reference_edges(con, resolved_edges)

    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        counts[split] = verify_split_table(data_dir / f"{split}.parquet", split, cat_maps, con, edges_loaded)

    if edges_loaded:
        total_edges = int(con.execute("SELECT count(*) FROM ref_edges").fetchone()[0])
        require(
            sum(counts.values()) == total_edges,
            f"Split count sum {sum(counts.values())} != edges.parquet total {total_edges}",
        )

    print("=== ALL GBT PIPELINE CHECKS PASSED ===")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify GBT preprocessing and causal tabular artifacts")
    parser.add_argument("--data-dir", type=Path, default=Path("data/gbt-pipeline"))
    parser.add_argument("--preprocessing-dir", type=Path, default=Path("data/parquet"))
    parser.add_argument("--edges", type=Path, default=None)
    args = parser.parse_args()
    verify_all(args.data_dir, args.preprocessing_dir, args.edges)


if __name__ == "__main__":
    main()
