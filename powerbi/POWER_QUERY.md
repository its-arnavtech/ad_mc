# Power Query setup

In Power BI Desktop, create two **Text** parameters:

- `pHost` = `dbc-236f6036-39b4.cloud.databricks.com` (hostname only, no `https://`)
- `pHttpPath` = the SQL warehouse HTTP path copied from Databricks > SQL Warehouses > your warehouse > Connection details. It looks like `/sql/1.0/warehouses/<id>`.

Create a blank query called `GetGoldView`, open **Advanced Editor**, and paste:

```powerquery
(viewName as text) as table =>
let
    Source = Databricks.Catalogs(
        pHost,
        pHttpPath,
        [Catalog=null, Database=null, Implementation="2.0"]
    ),
    Catalog = Source{[Name="ad_mc_poc", Kind="Database"]}[Data],
    Gold = Catalog{[Name="gold", Kind="Schema"]}[Data],
    View = Gold{[Name=viewName]}[Data]
in
    View
```

Create seven more blank queries with these names and one-line expressions:

```powerquery
// pbi_scenarios
= GetGoldView("pbi_scenarios")

// pbi_objectives
= GetGoldView("pbi_objectives")

// pbi_candidate_explorer
= GetGoldView("pbi_candidate_explorer")

// pbi_candidate_mix
= GetGoldView("pbi_candidate_mix")

// pbi_recommendations
= GetGoldView("pbi_recommendations")

// pbi_recommendation_channels
= GetGoldView("pbi_recommendation_channels")

// pbi_data_status
= GetGoldView("pbi_data_status")
```

The comments above are labels; paste only each `= GetGoldView(...)` expression
into its own blank query's formula bar. Disable load for `GetGoldView`, and
enable load for the seven data queries. Select **Import** when Power BI asks for
storage mode. Use **Personal Access Token** in Power BI's credential dialog;
credentials are stored by Power BI, not in this file.

Set `*_id`, `*_key`, `family`, `recommendation`, labels, and status to **Text**;
money and share columns to **Decimal number**; `n_paths`, `stage`, ranks,
counts and run IDs to **Whole number**; flags to **True/False**. Set percentages
and currency display formats in the model after loading, not by converting them
to text here. If the Navigator exposes a view with `Kind="Table"`, the
name-only lookup above still works.

The current Databricks connector uses ADBC for new connections. The explicit
`Implementation="2.0"` option makes this project's choice visible in source.
