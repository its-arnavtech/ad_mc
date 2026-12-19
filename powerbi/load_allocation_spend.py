"""Publish the exact Phase 5 candidate spend vectors for Power BI.

The source is the newest successful Workflow run whose persisted simulation
results exactly match the current gold sweep. This avoids regenerating any
candidate or implying that rounded chart values are the tested split.

Run from the repository root after refreshing Databricks credentials:
    python powerbi/load_allocation_spend.py --dry-run
    python powerbi/load_allocation_spend.py
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "databricks"))
sys.path.insert(0, str(ROOT / "simulation"))

from phase5_artifacts import load_persisted_candidates  # noqa: E402

DEFAULT_JOB_ID = 94493651519110
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_candidates(sweep: pd.DataFrame, candidates: pd.DataFrame) -> tuple[list[str], float]:
    """Check the complete allocation/channel grid before touching gold."""
    if sweep.duplicated(["allocation_id", "scenario_id"]).any():
        raise ValueError("duplicate gold sweep key")
    if candidates.allocation_id.duplicated().any():
        raise ValueError("duplicate candidate allocation_id")
    if set(candidates.allocation_id) != set(sweep.allocation_id):
        raise ValueError("candidate IDs do not match gold sweep")
    spend_cols = sorted(c for c in candidates if c.startswith("spend_"))
    if len(spend_cols) != 5 or any(not IDENT.fullmatch(c) for c in spend_cols):
        raise ValueError(f"expected five safe spend columns, got {spend_cols}")
    spend = candidates[spend_cols].astype(float).to_numpy()
    budgets = sweep.total_spend.dropna().astype(float).unique()
    if len(budgets) != 1 or not np.isfinite(budgets[0]) or budgets[0] <= 0:
        raise ValueError("gold sweep must have one positive budget")
    budget = float(budgets[0])
    if not np.isfinite(spend).all() or (spend < 0).any():
        raise ValueError("candidate spend contains invalid values")
    if not np.allclose(spend.sum(axis=1), budget, rtol=0, atol=1e-6):
        raise ValueError("candidate spend does not sum to the gold budget")
    return spend_cols, budget


def main(argv: list[str] | None = None) -> None:
    from _common import get_client, resolve_warehouse_id, sql

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="ad_mc_poc")
    parser.add_argument("--phase5-job-id", type=int, default=DEFAULT_JOB_ID)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not IDENT.fullmatch(args.catalog):
        parser.error("catalog must be a simple SQL identifier")

    w = get_client()
    wid = resolve_warehouse_id(w)
    gold = f"{args.catalog}.gold"
    table = f"{gold}.allocation_channel_spend"
    columns, values = sql(w, wid, f"""
        SELECT allocation_id, scenario_id, total_spend,
               mean_revenue, std_revenue, var_95, cvar_95, expected_roas
        FROM {gold}.allocation_sweep_results
    """)
    sweep = pd.DataFrame(values, columns=columns)
    candidates, run_id = load_persisted_candidates(
        w, sweep, catalog=args.catalog, phase5_job_id=args.phase5_job_id)
    spend_cols, budget = validate_candidates(sweep, candidates)
    print(f"matched Phase 5 run {run_id}: {len(candidates)} allocations, "
          f"{len(spend_cols)} channels, budget ${budget:,.2f}")
    if args.dry_run:
        print("dry run: no gold table modified")
        return

    sql(w, wid, f"""
        CREATE TABLE IF NOT EXISTS {table} (
            allocation_id STRING NOT NULL COMMENT 'Exact Phase 5 candidate id',
            channel_id STRING NOT NULL COMMENT 'Funded channel',
            channel_spend DOUBLE NOT NULL COMMENT 'Exact tested spend amount',
            spend_share DOUBLE NOT NULL COMMENT 'Channel spend divided by total budget',
            total_spend DOUBLE NOT NULL COMMENT 'Budget, repeated for reconciliation',
            phase5_workflow_run_id BIGINT NOT NULL COMMENT 'Run whose candidate parquet matches current gold'
        ) USING DELTA
        COMMENT 'One row per tested allocation and channel; exact persisted Phase 5 candidate spend.'
    """)
    base = f"/Volumes/{args.catalog}/bronze/landing/phase5/run_{run_id}"
    entries = ", ".join(
        f"'{col.removeprefix('spend_')}', c.`{col}`" for col in spend_cols)
    sql(w, wid, f"""
        WITH candidates AS (
            SELECT * FROM read_files('{base}/stage1_candidates.parquet', format => 'parquet')
            UNION ALL
            SELECT * FROM read_files('{base}/stage2_candidates.parquet', format => 'parquet')
        )
        INSERT OVERWRITE {table}
        (allocation_id, channel_id, channel_spend, spend_share,
         total_spend, phase5_workflow_run_id)
        SELECT c.allocation_id, x.channel_id, CAST(x.channel_spend AS DOUBLE),
               CAST(x.channel_spend AS DOUBLE) / {budget}, {budget}, {run_id}
        FROM candidates c, LATERAL explode(map({entries})) AS x(channel_id, channel_spend)
    """)
    _, checks = sql(w, wid, f"""
        SELECT COUNT(*) AS rows, COUNT(DISTINCT allocation_id) AS allocations,
               COUNT(DISTINCT channel_id) AS channels,
               SUM(CASE WHEN channel_spend < 0 OR channel_spend IS NULL
                         OR spend_share < 0 OR spend_share IS NULL THEN 1 ELSE 0 END) AS bad_rows,
               MAX(ABS(spend_sum - total_spend)) AS max_spend_gap,
               MAX(ABS(share_sum - 1.0)) AS max_share_gap
        FROM (
            SELECT allocation_id, channel_id, channel_spend, spend_share, total_spend,
                   SUM(channel_spend) OVER (PARTITION BY allocation_id) AS spend_sum,
                   SUM(spend_share) OVER (PARTITION BY allocation_id) AS share_sum
            FROM {table}
        )
    """)
    row = checks[0]
    expected = len(candidates) * len(spend_cols)
    if (int(row[0]), int(row[1]), int(row[2]), int(row[3])) != (
            expected, len(candidates), len(spend_cols), 0):
        raise RuntimeError(f"allocation spend row check failed: {row}")
    if float(row[4]) > 1e-6 or float(row[5]) > 1e-9:
        raise RuntimeError(f"allocation spend reconciliation failed: {row}")
    print(f"verified {expected} gold channel-spend rows; max spend gap {row[4]}")


if __name__ == "__main__":
    main()
