"""Compare two models' test scores to decide whether combining them is worthwhile.

Model A is the reference model and model B the candidate addition. Model "stack" is
a logistic regression on both models' log-odds, fit on validation. Thresholds are
set on validation and applied unchanged to test (docs/CONTRACTS.md, section 5).

Sections, per seed and averaged over seeds:
1. overlap: test laundering caught by A only, B only, both, or neither.
2. attempts: laundering attempts from the dataset's patterns file that have at least
   one flagged test transaction. An investigation opens on the whole attempt.
3. patterns: transaction recall and attempt detection by pattern type.
4. budgets: recall and precision at several alert budgets.
5. new_accounts: results for transactions whose sender or receiver first appears that day.
6. case_expansion: B's alerts that A did not raise, split by whether they share an account
   with a transaction A flagged on the same day or earlier (an open case). Two controls show
   whether B adds value there: every unflagged transaction linked to an open case, and the
   same number of linked transactions ranked by A's own score.

Decision rule: combining is supported if, at the contract budget, the stack beats A's
test recall in at least 80% of seeds, or detects at least MIN_ATTEMPT_GAIN more
attempts (as a share of all attempts) than A in at least 80% of seeds.

Both models' scores must come from the same edges.parquet build (docs/CONTRACTS.md, section 2).
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import EDGES_PATH, NODES_PATH
from ml.eval import metrics

DAY_SECONDS = 86400
DEFAULT_BUDGETS = (metrics.ALERT_BUDGET, 0.0025, 0.005, 0.01)
MIN_ATTEMPT_GAIN = 0.03
MIN_SEED_SHARE = 0.8
MODELS = ("a", "b", "stack")


def parse_patterns(lines) -> pd.DataFrame:
    """One row per transaction in the patterns file, with its attempt number and pattern type."""
    rows, attempt, pattern = [], -1, None
    for line in lines:
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            attempt += 1
            pattern = line.split(" - ", 1)[1].split(":")[0].strip().lower()
        elif line and not line.startswith("END LAUNDERING ATTEMPT"):
            f = line.split(",")
            rows.append({
                "attempt": attempt, "pattern": pattern, "time": f[0],
                "from_bank": f[1], "from_account": f[2], "to_bank": f[3], "to_account": f[4],
                "amount_received": float(f[5]), "amount_paid": float(f[7]), "payment_format": f[9],
            })
    return pd.DataFrame(rows)


def match_patterns(patterns: pd.DataFrame, edges_path: Path, nodes_path: Path, origin: datetime) -> tuple[pd.DataFrame, dict]:
    """Map pattern rows to edge IDs. Returns (edge_id, attempt, pattern) rows and match counts."""
    p = patterns.copy()
    p["Timestamp"] = [int((datetime.strptime(t, "%Y/%m/%d %H:%M") - origin).total_seconds()) for t in p["time"]]
    p["row"] = np.arange(len(p))
    con = duckdb.connect()
    con.register("p", p)
    matched = con.execute(
        """
        SELECT p.row, e.edge_id, e.y, p.attempt, p.pattern FROM p
        JOIN read_parquet(?) s ON s.Bank_ID = p.from_bank AND s.Account_String = p.from_account
        JOIN read_parquet(?) d ON d.Bank_ID = p.to_bank AND d.Account_String = p.to_account
        JOIN read_parquet(?) e ON e.src_node_id = s.node_id AND e.dst_node_id = d.node_id
         AND e.Timestamp = p.Timestamp AND e.payment_format = p.payment_format
         AND round(e.amount_paid, 2) = round(p.amount_paid, 2)
         AND round(e.amount_received, 2) = round(p.amount_received, 2)
        """,
        [str(nodes_path), str(nodes_path), str(edges_path)],
    ).df()
    stats = {
        "pattern_rows": len(p),
        "rows_matched": int(matched["row"].nunique()),
        "matched_edges_not_laundering": int((matched.drop_duplicates("edge_id")["y"] == 0).sum()),
    }
    return matched[["edge_id", "attempt", "pattern"]].drop_duplicates(), stats


def load_edges(edges_path: Path) -> pd.DataFrame:
    """Validation and test transactions, with a flag for a sender or receiver first seen that day."""
    return duckdb.execute(
        f"""
        WITH e AS (SELECT edge_id, y, split, Timestamp // {DAY_SECONDS} AS day, src_node_id, dst_node_id
                   FROM read_parquet(?)),
        first AS (SELECT node, min(day) AS first_day FROM
                  (SELECT src_node_id AS node, day FROM e UNION ALL SELECT dst_node_id, day FROM e) GROUP BY node)
        SELECT e.edge_id, e.y, e.split, e.day, e.src_node_id, e.dst_node_id, (fs.first_day = e.day OR fd.first_day = e.day) AS new_account
        FROM e JOIN first fs ON fs.node = e.src_node_id JOIN first fd ON fd.node = e.dst_node_id
        WHERE e.split IN ('val', 'test') ORDER BY e.edge_id
        """,
        [str(edges_path)],
    ).df()


def load_split(edges: pd.DataFrame, a_dir: Path, b_dir: Path, split: str) -> pd.DataFrame:
    """One row per transaction in ``split`` with both models' scores."""
    rows = edges[edges["split"] == split]
    df = rows
    for col, run_dir in (("a", a_dir), ("b", b_dir)):
        scores = duckdb.execute(
            "SELECT edge_id, score FROM read_parquet(?)", [str(run_dir / f"scores_{split}.parquet")]
        ).df()
        df = df.merge(scores.rename(columns={"score": col}), on="edge_id", how="inner")
    if len(df) != len(rows):
        raise ValueError(
            f"{split}: scores cover {len(df)} of {len(rows)} transactions; "
            "both models must be built from this edges.parquet"
        )
    return df.reset_index(drop=True)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def _stack_features(df: pd.DataFrame) -> np.ndarray:
    la, lb = _logit(df["a"]), _logit(df["b"])
    return np.column_stack([la, lb, la * lb])


def fit_stack(val: pd.DataFrame):
    """Logistic regression on both models' log-odds and their product, fit on validation."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(_stack_features(val), val["y"].to_numpy())
    return lambda df: model.decision_function(_stack_features(df))


def case_expansion(test: pd.DataFrame, flag_a: np.ndarray, flag_b: np.ndarray) -> dict:
    """Section 6: B's extra alerts as leads inside A's open cases, with two controls."""
    y = test["y"].to_numpy().astype(bool)
    day = test["day"].to_numpy()
    src, dst = test["src_node_id"].to_numpy(), test["dst_node_id"].to_numpy()
    # First day each account appears in a transaction A flagged; NaN if never.
    opened = pd.Series(np.concatenate([day[flag_a], day[flag_a]])).groupby(
        np.concatenate([src[flag_a], dst[flag_a]])).min()
    first = np.fmin(pd.Series(src).map(opened).to_numpy(float), pd.Series(dst).map(opened).to_numpy(float))
    linked = (first <= day) & ~flag_a
    leads = flag_b & ~flag_a

    def part(sel):
        n, hits = int(sel.sum()), int((sel & y).sum())
        return {"leads": n, "laundering": hits, "precision": hits / n if n else 0.0}

    b_linked = leads & linked
    # Control: A ranks the linked transactions itself, taking as many leads as B gives.
    a_scores = np.where(linked, test["a"].to_numpy(), -np.inf)
    a_top = np.zeros(len(y), bool)
    if b_linked.any():
        a_top[np.argsort(-a_scores)[: int(b_linked.sum())]] = True
    b_only = leads & y
    return {
        "b_linked": part(b_linked), "b_unlinked": part(leads & ~linked),
        "all_linked": part(linked), "a_ranked_linked": part(a_top & linked),
        "b_only_catches_linked": float((b_only & linked).sum() / b_only.sum()) if b_only.any() else 0.0,
        "recall_added": float(b_linked[y].mean()) if y.any() else 0.0,
    }


def evaluate_seed(val: pd.DataFrame, test: pd.DataFrame, attempts: pd.DataFrame, budgets=DEFAULT_BUDGETS) -> dict:
    """All sections for one seed. ``budgets[0]`` is the contract budget."""
    val, test = val.copy(), test.copy()
    stack = fit_stack(val)
    val["stack"], test["stack"] = stack(val), stack(test)
    y = test["y"].to_numpy().astype(bool)
    flags = {
        (m, r): test[m].to_numpy() >= metrics.threshold_at_budget(val[m].to_numpy(), r)
        for m in MODELS for r in budgets
    }
    head = {m: flags[(m, budgets[0])] for m in MODELS}

    def at(mask, subset=None):
        sel = np.ones(len(y), bool) if subset is None else subset
        alerts, hits, pos = int(mask[sel].sum()), int((mask & y)[sel].sum()), int(y[sel].sum())
        return {"alerts": alerts, "recall": hits / pos if pos else 0.0, "precision": hits / alerts if alerts else 0.0}

    out = {"headline": {m: at(head[m]) for m in MODELS}}
    for m in ("a", "stack"):
        out["headline"][m]["pr_auc"] = metrics.pr_auc(y, test[m])

    fa, fb = head["a"], head["b"]
    out["overlap"] = {
        "positives": int(y.sum()),
        "both": int((fa & fb & y).sum()), "a_only": int((fa & ~fb & y).sum()),
        "b_only": int((fb & ~fa & y).sum()), "neither": int((~fa & ~fb & y).sum()),
        "union_alerts": int((fa | fb).sum()), "union_recall": float((fa | fb)[y].mean()) if y.any() else 0.0,
    }

    flag_frame = pd.DataFrame({"edge_id": test["edge_id"], **{m: head[m] for m in MODELS}})
    att = attempts.merge(flag_frame, on="edge_id")
    per_attempt = att.groupby(["attempt", "pattern"])[list(MODELS)].max().reset_index()
    out["attempts"] = {
        "attempts": len(per_attempt),
        "detected": {m: float(per_attempt[m].mean()) if len(per_attempt) else 0.0 for m in MODELS},
        "union_detected": float((per_attempt["a"] | per_attempt["b"]).mean()) if len(per_attempt) else 0.0,
    }

    pos = flag_frame[y].copy()
    pattern_of = attempts[["edge_id", "pattern"]].drop_duplicates()
    pos = pos.merge(pattern_of, on="edge_id", how="left").fillna({"pattern": "none"})
    out["patterns"] = {}
    for name, grp in pos.groupby("pattern"):
        entry = {"positives": int(grp["edge_id"].nunique()),
                 "recall": {m: float(grp.drop_duplicates("edge_id")[m].mean()) for m in MODELS}}
        att_grp = per_attempt[per_attempt["pattern"] == name]
        if len(att_grp):
            entry["attempts"] = len(att_grp)
            entry["attempts_detected"] = {m: float(att_grp[m].mean()) for m in MODELS}
        out["patterns"][name] = entry

    out["budgets"] = {str(r): {m: at(flags[(m, r)]) for m in MODELS} for r in budgets}

    new = test["new_account"].to_numpy().astype(bool)
    out["new_accounts"] = {
        name: {"transactions": int(sel.sum()), "positives": int(y[sel].sum()),
               **{m: at(head[m], sel) for m in MODELS}}
        for name, sel in (("new", new), ("existing", ~new))
    }
    out["case_expansion"] = case_expansion(test, head["a"], head["b"])
    return out


def decide(results: list[dict]) -> dict:
    """Apply the decision rule from the module docstring."""
    needed = math.ceil(MIN_SEED_SHARE * len(results))
    stack_wins = sum(r["headline"]["stack"]["recall"] > r["headline"]["a"]["recall"] for r in results)
    attempt_wins = sum(
        r["attempts"]["detected"]["stack"] - r["attempts"]["detected"]["a"] >= MIN_ATTEMPT_GAIN for r in results
    )
    return {
        "seeds_needed": needed, "seeds_stack_beats_a_recall": stack_wins,
        "seeds_stack_attempt_gain": attempt_wins, "supported": stack_wins >= needed or attempt_wins >= needed,
    }


def mean_over_seeds(results: list[dict]):
    """Average every number across seeds, keeping the nested structure."""
    first = results[0]
    if isinstance(first, dict):
        return {k: mean_over_seeds([r[k] for r in results]) for k in first if all(k in r for r in results)}
    return float(np.mean(results))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a-dir", required=True, help="model A run folder pattern with {seed}")
    p.add_argument("--b-dir", required=True, help="model B run folder pattern with {seed}")
    p.add_argument("--a-name", default="a")
    p.add_argument("--b-name", default="b")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--edges", type=Path, default=EDGES_PATH)
    p.add_argument("--nodes", type=Path, default=NODES_PATH)
    p.add_argument("--patterns", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True, help="manifest.json with the time origin")
    p.add_argument("--out", type=Path, default=Path("runs/compare/compare.json"))
    args = p.parse_args()

    origin = datetime.fromisoformat(json.loads(args.manifest.read_text())["time_origin"])
    attempts, match_stats = match_patterns(
        parse_patterns(args.patterns.read_text().splitlines()), args.edges, args.nodes, origin
    )
    edges = load_edges(args.edges)
    results = {}
    for seed in args.seeds:
        a_dir, b_dir = (Path(d.format(seed=seed)) for d in (args.a_dir, args.b_dir))
        val, test = (load_split(edges, a_dir, b_dir, s) for s in ("val", "test"))
        results[seed] = evaluate_seed(val, test, attempts)
        h = results[seed]["headline"]
        print(f"seed {seed}: recall a={h['a']['recall']:.3f} b={h['b']['recall']:.3f} stack={h['stack']['recall']:.3f}")

    report = {
        "models": {"a": args.a_name, "b": args.b_name, "stack": f"{args.a_name}+{args.b_name} stack"},
        "pattern_matching": match_stats,
        "decision": decide(list(results.values())),
        "mean": mean_over_seeds(list(results.values())),
        "per_seed": {str(s): r for s, r in results.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pattern_matching": match_stats, "decision": report["decision"]}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
