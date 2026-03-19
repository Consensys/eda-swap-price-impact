# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %%
from google.cloud import bigquery
import polars as pl
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# %%
# Load the BigQuery Jupyter magic extension for running SQL directly in notebook cells
# %load_ext google.cloud.bigquery

# %%
client = bigquery.Client()

# %%
# Define table names
quotes_table = "dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received"
completed_table = "dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_completed"

# Fetch the schemas using BigQuery client
quotes_schema = client.get_table(quotes_table).schema
completed_schema = client.get_table(completed_table).schema

# Print the schemas for analysis
print(f"Schema for {quotes_table}:")
for field in quotes_schema:
    print(f"  {field.name}: {field.field_type}")

print(f"\nSchema for {completed_table}:")
for field in completed_schema:
    print(f"  {field.name}: {field.field_type}")

# %% [markdown]
# # Whitelisted Swap Pair Analysis & Price Impact Volatility Study
#
# This document sets up data pulls and analytics to evaluate and monitor the following, in line with the whitelist/priority-pair proposal and business requirements:
#
# 1. **Assessment of High-Liquidity Swap Pairs**  
#    *Objective:* Confirm that the proposed whitelisted swap pairs (base asset ↔ top-50 by market cap) exhibit high liquidity, in part reflected by “no quote” events being rare.
#
# 2. **Volatility Analysis**  
#    *Objective:* For high-profile market stress days (e.g., Oct 10, 2025 Trump tariff market shock), compute per-pair max price impact, with special attention on high-priority whitelisted pairs (base asset ↔ top-15).
#
# 3. **Per-Pair Price Impact Ceilings**  
#    *Objective:* Propose, for each whitelisted-pair tier (High/Medium/Low), the ceiling of "normal" price impact. Quotes above this threshold should be flagged for filtering/warning.
#
# ---
# Please note:
# - The whitelist and tiers (including asset addresses) should be loaded from the provided companion spreadsheet, **Swap_Whitelist_Top50.xlsx**.
# - Not all market/asset metadata may be in the current tables, so some joins with external data or pre-processing may be needed.
# - “Quotes count” and “price impact” are available in the quotes table.
# - Symbol-to-address mapping may require normalization.
#
# ---

# %% [markdown]
# ## 1. Load Whitelist: Base/Counters, Address Normalization, Priority Tiers
#
# *The whitelist (top 50 asset list, pair matrix with tiers, summary) must be parsed and loaded into Python. If running this in production, reading from the source spreadsheet or a normalized asset mapping table is required. For demonstration, let's assume a Python list is prepared for the prioritized pairs and their asset addresses.*
#
# Replace with actual XLSX read/transform in practice
# W_BASE_ASSETS = [
#     "ETH", "USDT", "USDC", "SOL", "BTC", "TRON", "DAI"
# ]
# TOP_50_COINGECKO = [
#     # ... symbols, or addresses, from Swap_Whitelist_Top50.xlsx ...
# ]
# WHITELIST_PAIRS = [
#     # (base_symbol, counter_symbol, priority_tier)
#     # Example: ("ETH", "ARB", "High"), ...
# ]
#
# Asset symbol <-> address mapping would need to be loaded for both tables

# %%
DUNE_KEY = "dabWY494mZFgtXfl3G6htWPFMInEo8Ir"

# %%
import os
import datetime
from dune_client.client import DuneClient
from dune_client.query import QueryBase
from dune_client.types import QueryParameter

def get_top_50_tokens_by_market_cap_at_date(date_str, max_backward_days=7):
    """
    Fetches the top 50 tokens by global market cap for a given date using Dune Analytics.

    Uses the `prices.usd_latest` / `coinpaprika` data available in Dune's
    data catalog, which includes BTC, SOL, XRP and all major non-EVM tokens
    that were missing from the BigQuery ecosystem-partitioned table.

    The Dune query is created dynamically via the API (no pre-saved query ID needed),
    using a date parameter with fuzzy fallback across max_backward_days.

    Args:
        date_str: Target date in 'YYYY-MM-DD' format.
        max_backward_days: Days to walk back if target date has no data.

    Returns:
        pd.DataFrame with columns: symbol, name, price, market_cap, market_cap_rank, date
    """
    dune = DuneClient(api_key=DUNE_KEY)

    base_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()

    # Build a list of candidate dates as SQL date literals for the IN clause
    candidate_dates_sql = ", ".join(
        f"DATE '{base_date - datetime.timedelta(days=d)}'"
        for d in range(max_backward_days + 1)
    )

    # Dune's `prices.usd` table has global coverage including BTC, SOL, XRP.
    # We pick the most recent available date <= date_str with enough tokens,
    # rank by market cap (approximated as price * supply where available,
    # or use the built-in `market_cap_usd` column in coinpaprika tables).
    sql = f"""
        WITH candidates AS (
            SELECT
                symbol,
                name,
                contract_address,
                price,
                market_cap_usd          AS market_cap,
                DATE(timestamp)         AS date,
                ROW_NUMBER() OVER (
                    PARTITION BY DATE(timestamp), symbol
                    ORDER BY timestamp DESC
                ) AS rn_dedup
            FROM prices.usd
            WHERE DATE(timestamp) IN ({candidate_dates_sql})
              AND market_cap_usd IS NOT NULL
              AND market_cap_usd > 0
        ),
        deduped AS (
            SELECT *
            FROM candidates
            WHERE rn_dedup = 1
        ),
        dated_counts AS (
            SELECT
                date,
                COUNT(*) AS token_count
            FROM deduped
            GROUP BY date
        ),
        -- Pick the most recent date that has at least 40 tokens
        best_date AS (
            SELECT date
            FROM dated_counts
            WHERE token_count >= 40
            ORDER BY date DESC
            LIMIT 1
        ),
        ranked AS (
            SELECT
                d.symbol,
                d.name,
                d.price,
                d.market_cap,
                d.date,
                ROW_NUMBER() OVER (ORDER BY d.market_cap DESC) AS market_cap_rank
            FROM deduped d
            INNER JOIN best_date b ON d.date = b.date
        )
        SELECT
            symbol,
            name,
            price,
            market_cap,
            market_cap_rank,
            date
        FROM ranked
        WHERE market_cap_rank <= 50
        ORDER BY market_cap_rank ASC
    """

    query = dune.create_query(
        name=f"Top 50 tokens by market cap — {date_str}",
        query_sql=sql,
        is_private=True,
    )
    query_id = query.base.query_id
    print(f"Created Dune query ID: {query_id}")

    try:
        df = dune.run_query_dataframe(
            query=QueryBase(query_id=query_id),
            performance="medium",
        )
    finally:
        # Clean up the ephemeral query so it doesn't clutter your Dune account
        dune.archive_query(query_id)

    if df.empty:
        print(f"Warning: No results returned for {date_str} (or {max_backward_days} days prior).")
        return df

    used_date = df["date"].iloc[0]
    if str(used_date) != date_str:
        print(f"Note: Used fallback date {used_date} (requested {date_str}).")

    print(f"Returned {len(df)} tokens for date {used_date}.")
    return df


# Usage
df = get_top_50_tokens_by_market_cap_at_date("2025-10-12")
df

# %%
# Parameters
# Add negative price impact bins as well as the positive ones.
price_impact_bins = [
    float("-inf"), -0.10, -0.05, -0.01, 0, 0.01, 0.05, 0.10, 0.20, 0.30, 0.40, float("inf")
]  # bins: <−10%, −10% to −5%, −5% to −1%, −1% to 0%, 0–1%, ...

bin_labels = [
    "<-10%", "-10% to -5%", "-5% to -1%", "-1% to 0%", "0–1%", "1-5%", "5-10%", "10-20%", "20-30%", "30-40%", ">40%"
]
start_date = "2025-09-01"

# Query price_impact binned counts per day, including negative bins
PRICE_IMPACT_DIST_QUERY = f"""
SELECT
  DATE(timestamp) AS date,
  SUM(CASE WHEN price_impact < -0.10 THEN 1 ELSE 0 END)                             AS lt_neg10pct,
  SUM(CASE WHEN price_impact >= -0.10 AND price_impact < -0.05 THEN 1 ELSE 0 END)   AS neg10_neg5pct,
  SUM(CASE WHEN price_impact >= -0.05 AND price_impact < -0.01 THEN 1 ELSE 0 END)   AS neg5_neg1pct,
  SUM(CASE WHEN price_impact >= -0.01 AND price_impact < 0 THEN 1 ELSE 0 END)       AS neg1_0pct,
  SUM(CASE WHEN price_impact >= 0 AND price_impact <= 0.01 THEN 1 ELSE 0 END)       AS le_1pct,
  SUM(CASE WHEN price_impact > 0.01 AND price_impact <= 0.05 THEN 1 ELSE 0 END)     AS _1_5pct,
  SUM(CASE WHEN price_impact > 0.05 AND price_impact <= 0.10 THEN 1 ELSE 0 END)     AS _5_10pct,
  SUM(CASE WHEN price_impact > 0.10 AND price_impact <= 0.20 THEN 1 ELSE 0 END)     AS _10_20pct,
  SUM(CASE WHEN price_impact > 0.20 AND price_impact <= 0.30 THEN 1 ELSE 0 END)     AS _20_30pct,
  SUM(CASE WHEN price_impact > 0.30 AND price_impact <= 0.40 THEN 1 ELSE 0 END)     AS _30_40pct,
  SUM(CASE WHEN price_impact > 0.40 THEN 1 ELSE 0 END)                              AS gt_40pct,
  COUNT(*) AS total_quotes
FROM `{quotes_table}`
WHERE DATE(timestamp) >= @start_date
GROUP BY date
ORDER BY date ASC
"""

# Run the query
job_config = bigquery.QueryJobConfig(
    query_parameters=[
        bigquery.ScalarQueryParameter("start_date", "DATE", start_date)
    ]
)
price_impact_dist_df = client.query(PRICE_IMPACT_DIST_QUERY, job_config=job_config).to_dataframe()



# %%
from plotnine import (
    ggplot, aes, geom_bar, labs, theme, scale_fill_brewer, guides, guide_legend, facet_wrap, scale_x_datetime, element_text
)
import pandas as pd

# Ensure date column is datetime for correct axis formatting
price_impact_dist_df = price_impact_dist_df.copy()
price_impact_dist_df["date"] = pd.to_datetime(price_impact_dist_df["date"])

# Prepare plot columns and melt to long format for plotnine stacking
# Update mapping for new negative price impact bins
bin_column_map = {
    "<-10%": "lt_neg10pct",
    "-10% to -5%": "neg10_neg5pct",
    "-5% to -1%": "neg5_neg1pct",
    "-1% to 0%": "neg1_0pct",
    "0–1%": "le_1pct",
    "1-5%": "_1_5pct",
    "5-10%": "_5_10pct",
    "10-20%": "_10_20pct",
    "20-30%": "_20_30pct",
    "30-40%": "_30_40pct",
    ">40%": "gt_40pct"
}
plot_columns = [bin_column_map[label] for label in bin_labels]

# Aggregate to week (starting Monday, like before)
price_impact_dist_df_weekly = (
    price_impact_dist_df
    .set_index("date")[plot_columns]
    # .resample("W-MON", label="left", closed="left")
    # .sum()
    .reset_index()
)

# Melt for stacked area/bar plot
plot_df_long = price_impact_dist_df_weekly.melt(
    id_vars="date",
    value_vars=plot_columns,
    var_name="price_bin",
    value_name="swap_count"
)

# Map back to user-facing bin labels
inv_bin_column_map = {v: k for k, v in bin_column_map.items()}
plot_df_long["price_bin"] = plot_df_long["price_bin"].map(inv_bin_column_map)
plot_df_long["price_bin"] = pd.Categorical(plot_df_long["price_bin"], categories=bin_labels, ordered=True)

# Plot with plotnine (ggplot-style)
from plotnine import theme_tufte, theme_538, theme_set
theme_set(theme_538())

from plotnine.scales import scale_y_continuous

def human_format(nums):
    """Vectorized number formatter for plotnine scale labels. Accepts scalar or list-like."""
    import numpy as np
    # If a single number, wrap in list for uniform application
    if isinstance(nums, (int, float, np.integer, np.floating)):
        nums = [nums]
    def fmt(num):
        for unit in ['', 'K', 'M', 'B', 'T']:
            if abs(num) < 1000.0:
                return "%d%s" % (num, unit)
            num /= 1000.0
        return "%.1f%s" % (num, 'P')
    return [fmt(num) for num in nums]

(
    ggplot(plot_df_long, aes(x="date", y="swap_count", fill="price_bin"))
    + geom_bar(stat="identity", position="stack")
    + labs(
        x="",
        y="Number of Swaps",
        fill="Price Impact",
        title="Weekly Price Impact Distribution"
    )
    + scale_fill_brewer(type="qual", palette="Paired")
    + scale_y_continuous(labels=human_format)
    + theme(
        axis_text_x=element_text(rotation=35, ha="right"),
        figure_size=(10, 6),
        legend_title=element_text(size=10, weight="bold"),
        legend_position=(0.02, .98), # upper left by plot coords
        legend_justification=(0, 1)
    )
    + guides(fill=guide_legend(title="Price Impact"))
)


# %% [markdown]
# ## 6. Per-Pair Price Impact Breakdown by Bin
#
# Query the quotes dataset for all pairs, broken down by price impact bin.
# This lets us see which pairs land in each bin (e.g. "1-5%") and how many quotes each pair generated.

# %%
# %%bigquery pair_bin_df --params {"start_date": "2025-09-01"}
SELECT
  -- Split token_address_source and token_address_destination into chain and ID components
  SPLIT(token_address_source, '/')[OFFSET(0)] AS address_token_chain_source,
  SPLIT(token_address_source, '/')[OFFSET(1)] AS address_token_id_source,
  SPLIT(token_address_destination, '/')[OFFSET(0)] AS address_token_chain_destination,
  SPLIT(token_address_destination, '/')[OFFSET(1)] AS address_token_id_destination,
  CASE
    WHEN abs(price_impact) <= 0.01                              THEN '1_le_1pct'
    WHEN abs(price_impact) > 0.01 AND abs(price_impact) <= 0.05     THEN '2_1_5pct'
    WHEN abs(price_impact) > 0.05 AND abs(price_impact) <= 0.10     THEN '3_5_10pct'
    WHEN abs(price_impact) > 0.10 AND abs(price_impact) <= 0.20     THEN '4_10_20pct'
    WHEN abs(price_impact) > 0.20 AND abs(price_impact) <= 0.30     THEN '5_20_30pct'
    WHEN abs(price_impact) > 0.30 AND abs(price_impact) <= 0.40     THEN '6_30_40pct'
    ELSE                                                       '7_gt_40pct'
  END AS price_bin_key,
  COUNT(*) AS quote_count
FROM dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received
WHERE DATE(timestamp) >= @start_date
  AND price_impact IS NOT NULL
GROUP BY token_address_source, token_address_destination, price_bin_key
ORDER BY price_bin_key ASC, quote_count DESC

# %%
# Map canonical chain IDs to human-readable chain names
CHAIN_ID_TO_NAME = {
    "eip155:1": "Ethereum",
    "eip155:56": "BNB Chain",
    "eip155:137": "Polygon",
    "eip155:8453": "Base",
    "eip155:42161": "Arbitrum",
    "eip155:59144": "Linea",
    "eip155:43114": "Avalanche",
    "eip155:143": "Kava",
    "eip155:10": "Optimism",
    "bip122:000000000019d6689c085ae165831e93": "Bitcoin",
    "eip155:324": "zkSync",
    "tron:728126428": "TRON",
    "eip155:1329": "Loopring",
    "eip155:4326": "Celo",
    "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp": "Solana",
    "eip155:999": "HyperEVM"
    # Add more as needed
}

NATIVE_ASSET_TO_SYMBOL = {
    "slip44": "ETH",
    "solana": "SOL",
    "tron": "TRX",
    "eip155:1": "ETH",
    "eip155:56": "BNB",
    "eip155:137": "MATIC",
    "slip44:60": "DOGE",
    "slip44:8217": "AVAX",
    "slip44:100": "XRP",
    "slip44:1966": "BSC",
    "slip44:1329": "LOOP",
    "slip44:42161": "ARB",
    
    
}

(pair_bin_df
    .dropna(subset=["address_token_chain_destination", "address_token_id_destination"])
    .assign(
        network_source = lambda df: df['address_token_chain_source'].map(CHAIN_ID_TO_NAME).fillna('Unknown'),
        network_destination = lambda df: df['address_token_chain_destination'].map(CHAIN_ID_TO_NAME).fillna('Unknown'),
    )
    # .query('network_destination == "Unknown"') # to find any unknown networks, solution was to drop NaNs
    .assign(
        source_symbol = lambda df: df['address_token_id_source'].map(NATIVE_ASSET_TO_SYMBOL).fillna('Unknown'),
        destination_symbol = lambda df: df['address_token_id_destination'].map(NATIVE_ASSET_TO_SYMBOL).fillna('Unknown'),
    )
)

# %%
import pandas as pd
pd.set_option('display.max_colwidth', None)
print(f"Rows returned: {len(pair_bin_df)}")
pair_bin_df.head()

# %%
# Map canonical chain IDs to human-readable chain names
CHAIN_ID_TO_NAME = {
    "eip155:1": "Ethereum",
    "eip155:56": "BNB Chain",
    "eip155:137": "Polygon",
    "eip155:8453": "Base",
    "eip155:42161": "Arbitrum",
    "eip155:59144": "Linea",
    "eip155:43114": "Avalanche",
    "eip155:143": "Kava",
    "eip155:10": "Optimism",
    "bip122:000000000019d6689c085ae165831e93": "Bitcoin",
    "eip155:324": "zkSync",
    "tron:728126428": "TRON",
    "eip155:1329": "Loopring",
    "eip155:4326": "Celo",
    "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp": "Solana",
    "eip155:999": "HyperEVM"
    # Add more as needed
}

address_chain_counts = (
    pair_bin_df["address_token_chain_source"]
    .map(CHAIN_ID_TO_NAME)
    .fillna(pair_bin_df["address_token_chain_source"])  # fallback to raw value if unknown
    .value_counts()
)

address_chain_counts


# %%
# Readable bin label mapping (sort key prefix → display label)
BIN_KEY_TO_LABEL = {
    "1_le_1pct":    "≤1%",
    "2_1_5pct":     "1-5%",
    "3_5_10pct":    "5-10%",
    "4_10_20pct":   "10-20%",
    "5_20_30pct":   "20-30%",
    "6_30_40pct":   "30-40%",
    "7_gt_40pct":   ">40%",
}
pair_bin_df["price_bin"] = pair_bin_df["price_bin_key"].map(BIN_KEY_TO_LABEL)
pair_bin_df["price_bin"] = pd.Categorical(
    pair_bin_df["price_bin"], categories=list(BIN_KEY_TO_LABEL.values()), ordered=True
)

# Total quotes per pair (across all bins) for context
total_per_pair = (
    pair_bin_df.groupby(["token_address_source", "token_address_destination"])["quote_count"]
    .sum()
    .rename("total_quotes")
    .reset_index()
)
pair_bin_df = pair_bin_df.merge(total_per_pair, on=["token_address_source", "token_address_destination"])
pair_bin_df["pct_of_pair_total"] = pair_bin_df["quote_count"] / pair_bin_df["total_quotes"]

pair_bin_df.head(10)

# %%
pair_bin_df.head(20)[['token_address_source', 'token_address_destination']]

# %%
# --- Export ---
# Single CSV: all pairs × bins in one file, sorted by bin then quote_count desc
export_cols = [
    "price_bin",
    "token_address_source",
    "token_address_destination",
    "quote_count",
    "total_quotes",
    "pct_of_pair_total",
]
pair_bin_export = (
    pair_bin_df[export_cols]
    .sort_values(["price_bin", "quote_count"], ascending=[True, False])
)
pair_bin_export.to_csv("pair_price_impact_bins.csv", index=False)
print("Exported pair_price_impact_bins.csv")

# %%
# --- Visualization with matplotlib (horizontal bar chart, not plotnine) ---
# For each bin, show the top-N pairs by quote count as a horizontal bar chart.
# Panels (facets) = one per bin, so the charts stay readable.

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

TOP_N = 15  # pairs to show per bin

bins_ordered = list(BIN_KEY_TO_LABEL.values())
n_bins = len(bins_ordered)

fig, axes = plt.subplots(
    nrows=n_bins,
    ncols=1,
    figsize=(11, 4 * n_bins),
    constrained_layout=True,
)

# If only one bin, axes may not be an array
if n_bins == 1:
    axes = [axes]

for ax, bin_label in zip(axes, bins_ordered):
    subset = (
        pair_bin_df[pair_bin_df["price_bin"] == bin_label]
        .nlargest(TOP_N, "quote_count")
        .copy()
    )
    subset["pair"] = (
        subset["token_address_source"].str[:8] + "…"
        + " / "
        + subset["token_address_destination"].str[:8] + "…"
    )
    subset = subset.sort_values("quote_count", ascending=True)  # bars from smallest to largest

    bars = ax.barh(subset["pair"], subset["quote_count"], color="#4878d0", edgecolor="white")
    ax.set_title(f"Price Impact Bin: {bin_label} — Top {TOP_N} pairs by quote count", fontsize=12, fontweight="bold")
    ax.set_xlabel("Quote Count")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines[["top", "right"]].set_visible(False)

    # Annotate bars with count
    for bar, count in zip(bars, subset["quote_count"]):
        ax.text(
            bar.get_width() + bar.get_width() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count):,}",
            va="center", ha="left", fontsize=8
        )

plt.suptitle(f"Quote Distribution by Price Impact Bin (since {start_date})", fontsize=14, fontweight="bold", y=1.005)
plt.show()

# %% [markdown]
# ## 2. Query: “No Quotes” Events for Whitelisted Pairs
#
# This query calculates the rate at which “no quotes” are returned for each whitelisted pair, as a proxy for liquidity/coverage risk.
#
# > **Note:** Not all “no quotes” will be totally absent (could be quotes_count = 0, best_quote_provider is NULL or quotes_list empty/NULL).
# > Depending on the data, further logic may be needed to robustly detect no-quote events.
#
# *(Please review column value semantics on your data before production use; consider time window filters as needed.)*

# %%
NO_QUOTES_QUERY = f"""
SELECT
  token_address_source,
  token_address_destination,
  COUNT(*) AS total_swaps,
  SUM(CASE WHEN quotes_count IS NULL OR quotes_count = 0 THEN 1 ELSE 0 END) AS no_quote_count,
  SAFE_DIVIDE(SUM(CASE WHEN quotes_count IS NULL OR quotes_count = 0 THEN 1 ELSE 0 END), COUNT(*)) AS no_quote_rate
FROM `{quotes_table}`
WHERE
  -- Use actual source/dest address and normalization
  (token_address_source, token_address_destination) IN UNNEST(@whitelist_pairs)
GROUP BY token_address_source, token_address_destination
ORDER BY no_quote_rate DESC
"""

# -- Usage Example --
# job_config = bigquery.QueryJobConfig(
#     query_parameters=[
#         bigquery.ArrayQueryParameter("whitelist_pairs", "STRUCT<token_address_source STRING, token_address_destination STRING>", whitelist_pairs_as_tuples)
#     ]
# )
# no_quotes_df = client.query(NO_QUOTES_QUERY, job_config=job_config).to_dataframe()

# %% [markdown]
# ## 3. Volatility Analysis: Price Impact During Market Events
#
# Focus: Calculate the maximum observed price impact per *whitelisted* pair during key shock periods (e.g., October 10, 2025).
#
# > **Limitation:** Precise time windows for “market shock” need to be specified in the query.
# > Only observed swaps going through the MM/bridge aggregator will be visible.
#
# For each pair and for each priority tier (esp. "High"), we extract the largest price impact quote during selected volatile periods.

# %%
MARKET_EVENT_DATES = [
    # Insert tuples, e.g. ("2025-10-10", "2025-10-12")
    # list of (start_date, end_date) per event
]

PRICE_IMPACT_EVENT_QUERY = f"""
SELECT
  token_address_source,
  token_address_destination,
  MAX(price_impact) AS max_price_impact,
  COUNT(*) AS tx_count,
  ANY_VALUE(provider) AS sample_provider
FROM `{quotes_table}`
WHERE
  (token_address_source, token_address_destination) IN UNNEST(@whitelist_pairs)
  AND DATE(timestamp) BETWEEN @event_start AND @event_end
  -- Optionally, restrict to best_quote_provider or successful quotes if desired
GROUP BY token_address_source, token_address_destination
ORDER BY max_price_impact DESC
"""

# For each market event, run with relevant date window param
# e.g. for (start, end) in MARKET_EVENT_DATES ...

# %% [markdown]
# ## 4. Propose Per-Pair Price Impact Thresholds by Priority Tier
#
# After data collection, thresholds can be set using e.g. 99th percentile, or “max in stress window plus buffer”, for each pair and tier.  
# Quotes exceeding this ceiling are “anomalous” and candidates for further filtering.
#
# The code below builds a per-pair distribution using recent months (as baseline), for statistical thresholding.
#

# %%
PAIR_THRESHOLDS_QUERY = f"""
SELECT
  token_address_source,
  token_address_destination,
  APPROX_QUANTILES(price_impact, 100)[OFFSET(99)] AS pct_99_price_impact,
  MAX(price_impact) AS max_price_impact_last_90d,
  COUNT(*) AS quote_samples
FROM `{quotes_table}`
WHERE
  (token_address_source, token_address_destination) IN UNNEST(@whitelist_pairs)
  AND DATE(timestamp) >= DATE_SUB(CURRENT_DATE(), INTERVAL 90 DAY)
GROUP BY token_address_source, token_address_destination
"""

# The output can be joined with the previous event maxes and whitelist priority to recommend ceilings by tier.

# %% [markdown]
# ## 5. Discussion & Next Steps
#
# - **Address mapping:** If swap logs store addresses, mapping these to asset symbols for reporting will be key.
# - **Volatility/market shock windows:** Should be tuned to your known shock periods; requires incident input.
# - **Whitelist maintenance:** Asset lists and tiers should be revised quarterly; process can be automated from market cap APIs plus CoinGecko or similar.
# - **Data limitations:** Only swaps attempted through the aggregator are visible; market-wide liquidity is not fully observable.
# - **Further actions:** After setting ceilings, implement monitoring and flagging logic for future anomaly detection in quote pipelines.

# %%
