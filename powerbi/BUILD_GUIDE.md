# Build the ad budget Power BI report

## What this report answers

The business question is: **How should a fixed $500,000 ad budget be split
across five channels, given the model's expected revenue and downside risk?**
The budget's time period was never specified, so label it **“$500,000 model
budget (period unspecified)”** everywhere. These are modelled outcomes from
synthetic history, not observed campaign returns or a causal forecast.

Use this report for three decisions: compare the tested splits, examine the
model's named recommendations, and see how the *same* split behaves in four
assumed scenarios. Do not sum revenue across splits or scenarios: each row is
an alternative way of spending the same budget.

Power BI calls the multi-page interactive artifact a **report**. After
publishing it, you can pin its executive page to a Service **dashboard**.

## 1. Prepare Databricks

Install the repository's Python dependencies with `pip install -r requirements.txt`
if this checkout does not already have them.

1. In Databricks, open **your username > Settings > Developer > Access tokens
   > Manage > Generate new token**. Create a token for the local scripts with
   **Other APIs** scopes `sql`, `jobs`, and `files`: the loader queries the SQL
   warehouse, checks Workflow runs, and downloads their candidate files. A
   separate token with the **BI Tools** preset is a clean choice for the Power
   BI connector. Set a lifetime you can maintain. These API scopes limit what
   the token can call; they do not grant data permissions beyond your user.
   Keep both tokens out of the repository and chat.
2. In PowerShell, from the repository root, run:

   ```powershell
   databricks configure --profile DEFAULT --host https://dbc-236f6036-39b4.cloud.databricks.com
   databricks current-user me --profile DEFAULT
   ```

   Paste the **local-script token** only when the CLI prints
   `Databricks Token:`. On Windows the profile is saved in
   `%USERPROFILE%\.databrickscfg`. A successful `current-user` response
   confirms the **CLI** connection. Power BI asks separately for the BI Tools
   token when it connects. An existing `DATABRICKS_TOKEN` environment variable
   can override the profile; clear or update it if the CLI still uses an old
   token.
3. Confirm the Phase 5 Workflow's gold tables still exist. Run the allocation
   mix loader first in read-only mode, then publish its small new table:

   ```powershell
   python powerbi/load_allocation_spend.py --dry-run
   python powerbi/load_allocation_spend.py
   ```

   The loader finds a successful Workflow run whose candidate and result files
   exactly match live gold. It refuses to publish a different run's splits.
   It writes `gold.allocation_channel_spend`, one row per tested split and
   channel, without changing the existing result tables.
4. In Databricks SQL Editor, run [create_views.sql](create_views.sql), then
   [validate.sql](validate.sql). Every `bad_count` should be zero. The existing
   run's expected counts are 971 allocations, 3,884 sweep rows, 519 frontier
   rows, 36 recommendation rows and 180 recommendation-channel rows. The new
   allocation spend table should have 4,855 rows. The views should have 11,652
   candidate explorer rows and 58,260 candidate mix rows. Treat these as a
   baseline, not permanent constants if the search settings later change.
5. Copy the SQL warehouse's **Server hostname** and **HTTP path** from its
   Connection details page. The path is specific to the warehouse; the
   workspace URL alone is not enough. See the [Databricks token scope
   documentation](https://docs.databricks.com/aws/en/dev-tools/auth/pat) and
   [workspace API scope list](https://docs.databricks.com/api/workspace/scopes)
   if the UI names change.

## 2. Import into Power BI Desktop

Use a current Power BI Desktop installation. Create the two parameters and
seven queries in [POWER_QUERY.md](POWER_QUERY.md). Choose **Import** mode:
these summary views are small, and report clicks will not run new Databricks
queries. Import stores a snapshot; refresh it after the Databricks outputs
change. In the Power BI credential dialog, choose **Personal Access Token**
for this AWS Databricks workspace.

In Model view, make these one-to-many relationships, all **single direction**
from left to right:

| One side | Many side | Key |
|---|---|---|
| `pbi_scenarios` | `pbi_candidate_explorer` | `scenario_id` |
| `pbi_scenarios` | `pbi_recommendations` | `scenario_id` |
| `pbi_objectives` | `pbi_candidate_explorer` | `objective_pair` |
| `pbi_objectives` | `pbi_recommendations` | `objective_pair` |
| `pbi_candidate_explorer` | `pbi_candidate_mix` | `cell_key` |
| `pbi_recommendations` | `pbi_recommendation_channels` | `rec_key` |

Leave `pbi_data_status` disconnected. The keys on the left are unique. Do not
relate the two channel tables to each other. Those tables repeat a split once
per channel, so summing their allocation-level revenue would multiply it by
five. Use the measures in [MEASURES.dax](MEASURES.dax), which read the revenue
from the one-row parent table.

Set `scenario_name` to sort by `scenario_sort`, and `objective_label` to sort
by `objective_sort`. Format spend and revenue as dollars, ROAS as `0.00x`
(custom format if available), shares and `revenue_change_vs_normal` as
percentages, and 10,000 paths as a whole number. Give negative risk components
a signed display; a negative contribution is possible and should not be
silently forced to zero.

Create this calculated column in `pbi_candidate_explorer` for the scatter
legend:

```dax
Point Class =
SWITCH(TRUE(),
    pbi_candidate_explorer[is_recommended], "Recommended",
    pbi_candidate_explorer[is_efficient], "Efficient",
    "Other tested split")
```

## 3. Build the five pages

Use a 16:9 canvas, one dark text colour on a light background, and the same
scenario colours throughout: normal blue, seasonal peak teal, recession amber,
platform change red. Put the title, the selected scenario and risk definition,
and the “synthetic model” disclosure in the top band of every decision page.
Avoid a 3D chart and avoid decorative gauges; they make close choices harder
to compare. Add alt text and descriptive visual titles. Import
[theme.json](theme.json) from **View > Themes > Browse for themes**, then set
the exact scenario and point-class colours in each visual's Data colors; the
theme supplies the common palette but does not bind colours to names.

### Page 1 — Decision summary

- Add slicers from `pbi_scenarios[scenario_name]` and
  `pbi_objectives[objective_label]`, both **single select**. Start at
  **Normal** and **Revenue vs volatility**.
- Add a slicer from `pbi_recommendations[recommendation]`, single select,
  initially **balanced**. Its three values mean maximum expected revenue,
  minimum risk, and a compromise point on the efficient frontier.
- Four cards: `Recommendation Revenue`, `Recommendation ROAS`,
  `Recommendation 5th Percentile`, and
  `Recommendation Worst 5 Percent Average`. Put “modelled, at $500,000” in
  the card subtitle. The 5th percentile is a low outcome that 95% of simulated
  outcomes exceeded; the worst 5% average is more severe.
- A compact table with the three recommendation names, allocation ID,
  expected revenue, ROAS, volatility, 5th percentile, worst 5% average,
  `ordering_unresolved`, and `extrapolation_floor_applied`. The table makes
  the choice and its warning flags visible together.
- A text card using `Recommendation Review Flag`. Add a permanent note:
  “Scenarios and diminishing returns are assumed; rankings are model
  comparisons, not proof of causal lift.”

### Page 2 — Frontier explorer

- Keep scenario and objective slicers single select. Add cards for
  `Tested Allocations`, `Efficient Allocations`, and
  `Recommended Allocations`.
- Use a **scatter chart** with X = `risk_axis_value`, Y = `mean_revenue`,
  Details = `allocation_id`, Legend = `Point Class`. Set both numeric fields
  to **Don't summarize**. Each dot is one tested split under one scenario and
  one risk definition. Use `Risk Axis Title` and `Risk Direction` in a dynamic
  chart title or adjacent text: lower volatility is better, while higher
  5th-percentile and worst-5%-average revenue are better.
- Tooltip: allocation ID, stage, family, ROAS, volatility, 5th percentile,
  worst 5% average, `recommendation_labels`, and
  `extrapolation_floor_applied`. Colour Recommended, Efficient and Other in
  that priority. Never call all efficient points “best”: no other tested
  point beats one on both axes at once, but there is still a tradeoff.
- Below the scatter, add a horizontal bar chart using
  `pbi_candidate_mix[channel_id]` and `Selected Candidate Spend`. Select a
  single dot to see its **exact** five-channel mix. Set visual interactions
  so the scatter filters this bar, and show a “select one split” instruction
  while no dot is selected. The five bars must sum to the budget.

### Page 3 — Same-split stress test

- Use an allocation-ID slicer from `pbi_candidate_explorer[allocation_id]`
  set to **single select**. Filter objective to one choice, initially
  Revenue vs volatility. **Do not filter to one scenario** on this page.
- Build a clustered column chart: axis `pbi_scenarios[scenario_name]`, values
  average `pbi_candidate_explorer[mean_revenue]` and average
  `pbi_candidate_explorer[var_95]`. There is one row per scenario after the
  allocation and objective filters. Label the two series “Expected revenue”
  and “5th-percentile revenue”, not “profit”.
- Put a table beside it with scenario, ROAS, volatility, worst 5% average,
  and the evidence-floor flag. This compares **the same split** across all
  four scenarios. Comparing each scenario's separately optimized pick would
  answer a different question.
- Add the scenario multipliers from `pbi_scenarios` in a small information
  panel. They are assumptions, not probabilities. Do not compute a blended
  “expected scenario” without defensible scenario probabilities.

### Page 4 — Recommendation and channel detail

- Use single-select scenario, objective, and recommendation slicers. Cards
  for `Recommendation Revenue`, `Recommendation ROAS`, and
  `Recommendation Review Flag`.
- Three aligned horizontal bar charts by `pbi_recommendation_channels[channel_id]`:
  `Recommended Channel Spend`, `Recommended Channel Revenue Contribution`,
  and `Recommended Channel Risk Component`. Keep channel order identical.
  The first two sum to budget and modelled revenue; the signed risk components
  sum to the recommendation's revenue volatility.
- Add a table with spend share, revenue share, and `std_risk_share` for exact
  values. Say “contribution within this model”, not “incremental lift”:
  attribution describes the model's output, not what would happen if that
  channel were changed in a real campaign.

### Page 5 — Method and data status

- Cards from `pbi_data_status`: tested allocations, sweep rows, frontier rows,
  recommendation rows, `run_status`, and both run IDs. A “Check refresh”
  status should be a red stop sign for decision use.
- Show the four scenarios and their conversion-rate, cost-per-click and
  revenue-per-conversion multipliers. Add short definitions: expected revenue
  is the average of 10,000 simulated outcomes; volatility is their spread;
  VaR-95 is the 5th-percentile revenue; CVaR-95 is the mean of the lowest
  5%. `n_paths` belongs in a tooltip or method card.
- State the limits plainly: the history is synthetic; the diminishing-returns
  curve was chosen rather than confirmed from the history; scenario strengths
  are judgment calls; the budget period is unspecified; and attribution is
  descriptive, not causal. A close-ranking flag means the Monte Carlo noise
  does not clearly separate a recommendation from its nearest neighbour.
  The spend-floor flag means pricing reached the edge of observed spend.

## 4. Validate the Power BI result

After the first Import, use a table visual or Data view to check 4 scenarios,
3 objectives, 11,652 candidate cells, 58,260 candidate-channel cells,
36 recommendation rows, and 180 recommendation-channel rows for the current
run. Check one `cell_key` has exactly five mix rows and one `rec_key` has
exactly five contribution rows. On page 2, selecting one dot should make the
five spend bars sum to $500,000. On page 4, the five revenue contributions
should equal its recommendation revenue and the signed risk components should
equal its volatility. Compare those totals to Databricks `validate.sql`.

Check that a scenario slicer changes both the frontier and recommendation
pages. Check the objective slicer changes the frontier membership and risk
axis. Check that a recommendation flag is visible even when its numbers look
attractive. If a visual shows 5x revenue, it is summing a channel table and
needs the parent-table measure above.

## 5. Publish and refresh

Save the Power BI report as an editable `.pbix` or `.pbip` in your Power BI
workspace. Publish it to the Power BI Service workspace available to your
account. Configure the Databricks source credential in the semantic model's
Service settings, then run **Refresh now** and reopen the report to check its
cards. If desired, pin the Decision summary page or its main visuals to a
Service dashboard. Sharing and some workspaces require a suitable Power BI
license; a personal workspace is enough to build and inspect your own report.

The Databricks Phase 5 Workflow currently has **no schedule**. A Power BI
refresh alone simply imports the last gold results. For a new model run, use
this order:

1. Run the five-task Phase 5 Workflow and wait for `gold_aggregate` to succeed.
2. Run `python powerbi/load_allocation_spend.py` for exact candidate mixes.
3. Run `python simulation/load_channel_contributions.py` for the new run's
   recommendation attribution.
4. Run `powerbi/validate.sql`; confirm zero issues and matching run IDs.
5. Refresh the Power BI semantic model, then check page 5 before sharing.

Do not set a frequent Power BI schedule until this complete upstream sequence
is automated. Free Edition compute and quotas can also interrupt scheduled
refresh. Import is suitable here because the final tables contain thousands,
not millions, of rows.

## Official connector references

- [Microsoft: Databricks Power Query connector](https://learn.microsoft.com/en-us/power-query/connectors/databricks-azure)
- [Databricks: connect Power BI Desktop](https://docs.databricks.com/aws/en/partners/bi/power-bi/desktop)
- [Microsoft: scheduled refresh](https://learn.microsoft.com/en-us/power-bi/connect-data/refresh-scheduled-refresh)
- [Microsoft: dashboards and pinned live pages](https://learn.microsoft.com/en-us/power-bi/create-reports/service-dashboard-pin-live-tile-from-report)
