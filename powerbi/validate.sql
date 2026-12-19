-- Run after create_views.sql. Each query below should return bad_count = 0.
-- The last query reports row counts for comparison with the current baseline.

SELECT 'duplicate candidate cells' AS check_name, COUNT(*) AS bad_count
FROM (SELECT cell_key FROM ad_mc_poc.gold.pbi_candidate_explorer
      GROUP BY cell_key HAVING COUNT(*) <> 1);

SELECT 'candidate cells without five channels or balanced budget' AS check_name,
       COUNT(*) AS bad_count
FROM (
  SELECT e.cell_key
  FROM ad_mc_poc.gold.pbi_candidate_explorer e
  LEFT JOIN ad_mc_poc.gold.pbi_candidate_mix m ON m.cell_key = e.cell_key
  GROUP BY e.cell_key
  HAVING COUNT(m.channel_id) <> 5
     OR ABS(SUM(m.channel_spend) - MAX(e.total_spend)) > 0.000001
     OR ABS(SUM(m.spend_share) - 1) > 0.000000001
);

SELECT 'duplicate recommendation keys' AS check_name, COUNT(*) AS bad_count
FROM (SELECT rec_key FROM ad_mc_poc.gold.pbi_recommendations
      GROUP BY rec_key HAVING COUNT(*) <> 1);

SELECT 'recommendations without five reconciling channels' AS check_name,
       COUNT(*) AS bad_count
FROM (
  SELECT r.rec_key
  FROM ad_mc_poc.gold.pbi_recommendations r
  LEFT JOIN ad_mc_poc.gold.pbi_recommendation_channels c
    ON r.rec_key = c.rec_key
  GROUP BY r.rec_key
  HAVING COUNT(c.channel_id) <> 5
     OR ABS(SUM(c.channel_spend) - MAX(r.total_spend)) > 0.000001
     OR ABS(SUM(c.mean_revenue_contribution) - MAX(r.mean_revenue)) > 0.000001
     OR ABS(SUM(c.std_revenue_component) - MAX(r.std_revenue)) > 0.000001
);

SELECT 'allocation-spend and attribution run mismatch' AS check_name,
       CASE WHEN MAX(run_status) = 'Run IDs match' THEN 0 ELSE 1 END AS bad_count
FROM ad_mc_poc.gold.pbi_data_status;

SELECT sweep_rows, tested_allocations, frontier_rows, recommendation_rows,
       candidate_channel_rows, contribution_rows,
       spend_run_id, contribution_run_id, run_status
FROM ad_mc_poc.gold.pbi_data_status;
