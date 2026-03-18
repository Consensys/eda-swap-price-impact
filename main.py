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
def get_top_50_token_whitelist_at_date(client, date_str):
    """
    Fetches a whitelist of tokens that were in the top 50 by market cap on a given date from the CoinGecko table.
    
    Args:
        client: BigQuery client.
        date_str: Date string in 'YYYY-MM-DD' format.
    
    Returns:
        List of dicts with at least 'id', 'symbol', and 'contract_address' per token (if available).
    """
    coingecko_table = "dataorg-prod.raw_coingecko.coin_markets_top_coins"
    query = f"""
        SELECT
            id,
            symbol,
            name,
            market_cap_rank,
            ingestion_date
        FROM `{coingecko_table}`
        WHERE market_cap_rank IS NOT NULL
          AND ingestion_date = @date
        ORDER BY market_cap_rank ASC
        LIMIT 50
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("date", "DATE", date_str)
        ]
    )
    df = client.query(query, job_config=job_config).to_dataframe()
    whitelist = df.to_dict("records")
    return whitelist

# Example usage:
# For example, to get the whitelist on 2024-06-10:
top_50_whitelist = get_top_50_token_whitelist_at_date(client, "2025-10-12")
top_50_whitelist

# %%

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
