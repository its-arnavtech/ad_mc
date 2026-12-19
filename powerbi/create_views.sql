-- Run in the Databricks SQL editor after load_allocation_spend.py succeeds.
-- These are presentation views over existing gold, not new simulation results.
-- If the catalog differs, replace ad_mc_poc throughout before running.

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_scenarios AS
SELECT scenario_id, scenario_name, description, cvr_multiplier,
       cpc_multiplier, revenue_multiplier, net_revenue_factor,
       CASE scenario_id
         WHEN 'seasonal_peak' THEN 1 WHEN 'normal' THEN 2
         WHEN 'recession' THEN 3 ELSE 4 END AS scenario_sort
FROM ad_mc_poc.bronze.scenario_definitions;

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_objectives AS
SELECT 'mean_revenue vs std_revenue' AS objective_pair,
       'Revenue vs volatility' AS objective_label,
       'Revenue volatility' AS risk_label, 'Lower is better' AS risk_direction,
       1 AS objective_sort
UNION ALL
SELECT 'mean_revenue vs var_95', 'Revenue vs 5th percentile',
       '5th percentile revenue', 'Higher is better', 2
UNION ALL
SELECT 'mean_revenue vs cvar_95', 'Revenue vs worst 5% average',
       'Average of worst 5% revenue', 'Higher is better', 3;

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_candidate_explorer AS
WITH pick_labels AS (
    SELECT scenario_id, objective_pair, allocation_id,
           concat_ws(' / ', sort_array(collect_set(recommendation))) AS recommendation_labels
    FROM ad_mc_poc.gold.frontier_recommendations
    GROUP BY scenario_id, objective_pair, allocation_id
)
SELECT concat_ws('|', s.scenario_id, o.objective_pair, s.allocation_id) AS cell_key,
       s.allocation_id, s.scenario_id, o.objective_pair,
       s.stage, s.family, s.n_paths, s.total_spend,
       s.mean_revenue, s.se_mean_revenue, s.std_revenue,
       s.median_revenue, s.var_95, s.cvar_95, s.expected_roas,
       CASE o.objective_pair
         WHEN 'mean_revenue vs std_revenue' THEN s.std_revenue
         WHEN 'mean_revenue vs var_95' THEN s.var_95
         ELSE s.cvar_95 END AS risk_axis_value,
       f.rank_by_return,
       CASE WHEN f.allocation_id IS NULL THEN false ELSE true END AS is_efficient,
       CASE WHEN p.allocation_id IS NULL THEN false ELSE true END AS is_recommended,
       p.recommendation_labels,
       s.extrapolation_floor_applied, s.n_channels_floored
FROM ad_mc_poc.gold.allocation_sweep_results s
CROSS JOIN ad_mc_poc.gold.pbi_objectives o
LEFT JOIN ad_mc_poc.gold.efficient_frontier f
  ON s.scenario_id = f.scenario_id
 AND o.objective_pair = f.objective_pair
 AND s.allocation_id = f.allocation_id
LEFT JOIN pick_labels p
  ON s.scenario_id = p.scenario_id
 AND o.objective_pair = p.objective_pair
 AND s.allocation_id = p.allocation_id;

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_candidate_mix AS
SELECT e.cell_key, a.allocation_id, a.channel_id,
       a.channel_spend, a.spend_share, a.total_spend,
       a.phase5_workflow_run_id
FROM ad_mc_poc.gold.pbi_candidate_explorer e
JOIN ad_mc_poc.gold.allocation_channel_spend a
  ON e.allocation_id = a.allocation_id;

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_recommendations AS
SELECT concat_ws('|', r.scenario_id, r.objective_pair, r.recommendation) AS rec_key,
       r.scenario_id, r.objective_pair, r.recommendation, r.allocation_id,
       r.mean_revenue, r.std_revenue, r.var_95, r.cvar_95, r.expected_roas,
       r.n_efficient, r.balanced_is_degenerate,
       r.nearest_neighbour_gap, r.ordering_unresolved,
       r.extrapolation_floor_applied,
       s.total_spend, s.n_paths, s.stage, s.family,
       normal.mean_revenue AS normal_mean_revenue,
       (r.mean_revenue / normal.mean_revenue) - 1 AS revenue_change_vs_normal
FROM ad_mc_poc.gold.frontier_recommendations r
JOIN ad_mc_poc.gold.allocation_sweep_results s
  ON r.allocation_id = s.allocation_id
 AND r.scenario_id = s.scenario_id
JOIN ad_mc_poc.gold.allocation_sweep_results normal
  ON r.allocation_id = normal.allocation_id
 AND normal.scenario_id = 'normal';

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_recommendation_channels AS
SELECT concat_ws('|', c.scenario_id, c.objective_pair, c.recommendation) AS rec_key,
       c.channel_id, c.channel_spend, c.spend_share,
       c.mean_revenue_contribution, c.revenue_share,
       c.std_revenue_component, c.std_risk_share,
       c.phase5_workflow_run_id, c.attribution_method
FROM ad_mc_poc.gold.recommendation_channel_contributions c;

CREATE OR REPLACE VIEW ad_mc_poc.gold.pbi_data_status AS
SELECT
  (SELECT COUNT(*) FROM ad_mc_poc.gold.allocation_sweep_results) AS sweep_rows,
  (SELECT COUNT(DISTINCT allocation_id) FROM ad_mc_poc.gold.allocation_sweep_results) AS tested_allocations,
  (SELECT COUNT(*) FROM ad_mc_poc.gold.efficient_frontier) AS frontier_rows,
  (SELECT COUNT(*) FROM ad_mc_poc.gold.frontier_recommendations) AS recommendation_rows,
  (SELECT COUNT(*) FROM ad_mc_poc.gold.allocation_channel_spend) AS candidate_channel_rows,
  (SELECT COUNT(*) FROM ad_mc_poc.gold.recommendation_channel_contributions) AS contribution_rows,
  (SELECT MAX(phase5_workflow_run_id) FROM ad_mc_poc.gold.allocation_channel_spend) AS spend_run_id,
  (SELECT MAX(phase5_workflow_run_id) FROM ad_mc_poc.gold.recommendation_channel_contributions) AS contribution_run_id,
  CASE WHEN
    (SELECT COUNT(DISTINCT phase5_workflow_run_id) FROM ad_mc_poc.gold.allocation_channel_spend) = 1
    AND (SELECT COUNT(DISTINCT phase5_workflow_run_id) FROM ad_mc_poc.gold.recommendation_channel_contributions) = 1
    AND (SELECT MAX(phase5_workflow_run_id) FROM ad_mc_poc.gold.allocation_channel_spend)
      = (SELECT MAX(phase5_workflow_run_id) FROM ad_mc_poc.gold.recommendation_channel_contributions)
  THEN 'Run IDs match' ELSE 'Check refresh' END AS run_status;
