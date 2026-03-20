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
        y="Number of Quotes",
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
# %%bigquery
SELECT
    address
    , symbol
    , name
    # , 'Ethereum' AS local_network_name
FROM dataorg-prod.core_data.core__blockchain__polygon__fct_tokens
where address = "0x0000000000000000000000000000000000001010"


# %%
# %%bigquery pair_bin_df --params {"start_date": "2025-09-01"}
CREATE TEMP FUNCTION hexToTron(address STRING)
RETURNS STRING
LANGUAGE js
OPTIONS (library=["gs://blockchain-etl-bigquery/ethers.js"])
AS r"""
  function encode58(buffer) {
    const ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
    const digits = [0];
    for (let i = 0; i < buffer.length; i++) {
      for (let j = 0; j < digits.length; j++) digits[j] <<= 8;
      digits[0] += buffer[i];
      let carry = 0;
      for (let j = 0; j < digits.length; ++j) {
        digits[j] += carry;
        carry = (digits[j] / 58) | 0;
        digits[j] %= 58;
      }
      while (carry) {
        digits.push(carry % 58);
        carry = (carry / 58) | 0;
      }
    }
    for (let i = 0; buffer[i] === 0 && i < buffer.length - 1; i++) digits.push(0);
    return digits.reverse().map((digit) => ALPHABET[digit]).join("");
  }

  function sha256(msgBytes) {
    const msgHex = ethers.utils.hexlify(msgBytes);
    const hashHex = ethers.utils.sha256(msgHex);
    return ethers.utils.arrayify(hashHex);
  }

  addressBytes = ethers.utils.arrayify('0x' + address.replace(/^0x/, '41'))
  checkSum = sha256(sha256(addressBytes)).slice(0, 4);
  return encode58(new Uint8Array([...addressBytes, ...checkSum]));
""";

CREATE TEMP FUNCTION solanaBase58ToHex(b58 STRING)
RETURNS STRING
LANGUAGE js
AS r"""
  const ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
  const alphabetMap = {};
  for (let i = 0; i < ALPHABET.length; i++) alphabetMap[ALPHABET[i]] = i;

  const bytes = [0];
  for (let i = 0; i < b58.length; i++) {
    const value = alphabetMap[b58[i]];
    if (value === undefined) return null;
    for (let j = 0; j < bytes.length; j++) bytes[j] *= 58;
    bytes[0] += value;
    let carry = 0;
    for (let j = 0; j < bytes.length; j++) {
      bytes[j] += carry;
      carry = Math.floor(bytes[j] / 256);
      bytes[j] %= 256;
    }
    while (carry) {
      bytes.push(carry % 256);
      carry = Math.floor(carry / 256);
    }
  }
  for (let i = 0; b58[i] === '1' && i < b58.length - 1; i++) bytes.push(0);
  return bytes.reverse().map(b => b.toString(16).padStart(2, '0')).join('');
""";

CREATE TEMP FUNCTION hexToSolanaBase58(hexAddr STRING)
RETURNS STRING
LANGUAGE js
AS r"""
  function encodeBase58(buffer) {
    const ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
    const digits = [0];
    
    for (let i = 0; i < buffer.length; i++) {
      for (let j = 0; j < digits.length; j++) digits[j] <<= 8;
      digits[0] += buffer[i];
      let carry = 0;
      for (let j = 0; j < digits.length; ++j) {
        digits[j] += carry;
        carry = (digits[j] / 58) | 0;
        digits[j] %= 58;
      }
      while (carry) {
        digits.push(carry % 58);
        carry = (carry / 58) | 0;
      }
    }
    
    // Add leading zeros
    for (let i = 0; buffer[i] === 0 && i < buffer.length - 1; i++) {
      digits.push(0);
    }
    
    return digits.reverse().map((digit) => ALPHABET[digit]).join("");
  }

  // Convert hex string to bytes
  const cleanHex = hexAddr.replace(/^0x/, '');
  const bytes = [];
  for (let i = 0; i < cleanHex.length; i += 2) {
    bytes.push(parseInt(cleanHex.substr(i, 2), 16));
  }
  
  // Encode to base58
  return encodeBase58(bytes);
""";

WITH quote_selection AS (
    SELECT
      SPLIT(token_address_source, '/')[OFFSET(0)]      AS address_token_chain_source,
      SPLIT(token_address_source, '/')[OFFSET(1)]      AS address_token_id_source,
      SPLIT(token_address_destination, '/')[OFFSET(0)] AS address_token_chain_destination,
      SPLIT(token_address_destination, '/')[OFFSET(1)] AS address_token_id_destination,
      CASE
        WHEN ABS(price_impact) <= 0.01                              THEN '1_le_1pct'
        WHEN ABS(price_impact) > 0.01 AND ABS(price_impact) <= 0.05 THEN '2_1_5pct'
        WHEN ABS(price_impact) > 0.05 AND ABS(price_impact) <= 0.10 THEN '3_5_10pct'
        WHEN ABS(price_impact) > 0.10 AND ABS(price_impact) <= 0.20 THEN '4_10_20pct'
        WHEN ABS(price_impact) > 0.20 AND ABS(price_impact) <= 0.30 THEN '5_20_30pct'
        WHEN ABS(price_impact) > 0.30 AND ABS(price_impact) <= 0.40 THEN '6_30_40pct'
        ELSE                                                             '7_gt_40pct'
      END AS price_bin_key,
      COUNT(*) AS quote_count
    FROM dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received
    WHERE DATE(timestamp) >= @start_date
      AND price_impact IS NOT NULL
    GROUP BY token_address_source, token_address_destination, price_bin_key
    ORDER BY price_bin_key ASC, quote_count DESC
),

all_token_metadata AS (
    SELECT
      LOWER(address) AS address
      , symbol
      , name
      , 'Linea' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__linea__fct_tokens
    UNION ALL
    SELECT
      LOWER(address) AS address
      , symbol
      , name
      , 'Ethereum' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__ethereum__fct_tokens
    UNION ALL
    SELECT
      LOWER(address) AS address
      , symbol
      , name
      , 'BNB Chain' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__bsc__fct_tokens
    UNION ALL
    SELECT
      LOWER(address) AS address
      , symbol
      , name
      , 'Polygon' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__polygon__fct_tokens
    UNION ALL
    SELECT
      LOWER(address)
      , symbol
      , name
      , 'Base' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__base__fct_tokens
    UNION ALL
    SELECT
      LOWER(address)
      , symbol
      , name
      , 'Arbitrum' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__arbitrum__fct_tokens
    UNION ALL
    SELECT
      LOWER(address)
      , symbol
      , name
      , 'Avalanche' AS local_network_name 
    FROM dataorg-prod.core_data.core__blockchain__avalanche__fct_tokens
    UNION ALL
    SELECT
      LOWER(address)
      , symbol
      , name
      , 'Optimism' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__optimism__fct_tokens
    UNION ALL
    SELECT
      LOWER(address)
      , symbol
      , name
      , 'zkSync' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__zksync__fct_tokens
    UNION ALL
    SELECT
      address
      , symbol
      , name
      , 'SEI' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__sei__fct_tokens
    UNION ALL
    SELECT
      CASE
        -- If it starts with 0x, it's already hex
        WHEN STARTS_WITH(token_address, '0x') 
          THEN LOWER(token_address)
        -- If it doesn't, assume it's native base58 and convert to hex
        ELSE 
          CONCAT('0x', LOWER(solanaBase58ToHex(token_address)))
      END AS address
      , symbol
      , name
      , 'Solana' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__solana__fct_tokens    UNION ALL
    SELECT
      LOWER(hexToTron(contract_address)) AS address
      , symbol
      , name
      , 'TRON' AS local_network_name
    FROM dataorg-prod.dune_datashare.tokens_tron_erc20 -- Convert hex to Base58Check format for matching
),

token_address_parsed AS (
    SELECT
      *,
      -- Map chain namespace+id to human-readable name (mirrors CHAIN_ID_TO_NAME)
      CASE address_token_chain_source
        WHEN 'eip155:1'     THEN 'Ethereum'
        WHEN 'eip155:56'    THEN 'BNB Chain'
        WHEN 'eip155:137'   THEN 'Polygon'
        WHEN 'eip155:8453'  THEN 'Base'
        WHEN 'eip155:42161' THEN 'Arbitrum'
        WHEN 'eip155:59144' THEN 'Linea'
        WHEN 'eip155:43114' THEN 'Avalanche'
        WHEN 'eip155:10'    THEN 'Optimism'
        WHEN 'eip155:324'   THEN 'zkSync'
        WHEN 'solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp' THEN 'Solana'
        WHEN 'eip155:1329'  THEN 'SEI'
        WHEN 'tron:728126428'    THEN 'TRON'
        ELSE NULL
      END AS network_source,
      CASE address_token_chain_destination
        WHEN 'eip155:1'     THEN 'Ethereum'
        WHEN 'eip155:56'    THEN 'BNB Chain'
        WHEN 'eip155:137'   THEN 'Polygon'
        WHEN 'eip155:8453'  THEN 'Base'
        WHEN 'eip155:42161' THEN 'Arbitrum'
        WHEN 'eip155:59144' THEN 'Linea'
        WHEN 'eip155:43114' THEN 'Avalanche'
        WHEN 'eip155:10'    THEN 'Optimism'
        WHEN 'eip155:324'   THEN 'zkSync'
        WHEN 'solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp' THEN 'Solana'
        WHEN 'eip155:1329'  THEN 'SEI'
        WHEN 'tron:728126428'    THEN 'TRON'
        ELSE NULL
      END AS network_destination,
      -- Extract the ERC20 contract address from "erc20:0xabc..." tokens
      CASE
        WHEN STARTS_WITH(address_token_id_source, 'erc20:')
        THEN LOWER( -- metadata table is all lower, but quotes not always lower
          SPLIT(address_token_id_source, ':')[OFFSET(1)])
      END AS source_erc20_address,
      CASE
        WHEN STARTS_WITH(address_token_id_destination, 'erc20:')
        THEN LOWER( -- metadata table is all lower, but quotes not always lower
          SPLIT(address_token_id_destination, ':')[OFFSET(1)])
      END AS destination_erc20_address,
      -- Extract TRC20 contract address from "trc20:TMwFHYXLJaRUPeW6421aqXL4ZEzPRFGkGT" tokens
      -- Already in Base58Check format from the token IDs
      CASE
        WHEN STARTS_WITH(address_token_id_source, 'trc20:')
        THEN LOWER( -- metadata table is all lower, but quotes not always lower
          SPLIT(address_token_id_source, ':')[OFFSET(1)])
      END AS source_trc20_address,
      CASE
        WHEN STARTS_WITH(address_token_id_destination, 'trc20:')
        THEN LOWER( -- metadata table is all lower, but quotes not always lower
          SPLIT(address_token_id_destination, ':')[OFFSET(1)])
      END AS destination_trc20_address,
      -- Hex to Base58 is lossy with our function, so do it here
      CASE
        WHEN STARTS_WITH(address_token_id_source, 'token:')
        THEN CONCAT('0x', LOWER(solanaBase58ToHex(SPLIT(address_token_id_source, ':')[OFFSET(1)])))
      END AS source_solana_address,
      CASE
        WHEN STARTS_WITH(address_token_id_destination, 'token:')
        THEN CONCAT('0x', LOWER(solanaBase58ToHex(SPLIT(address_token_id_destination, ':')[OFFSET(1)])))
      END AS destination_solana_address
    FROM quote_selection
)

SELECT
  t.*,
  COALESCE(src_meta.symbol, src_slip44.symbol, src_trc20_meta.symbol, src_solana_meta.symbol)  AS source_symbol,
  COALESCE(src_meta.name, src_slip44.name, src_trc20_meta.name, src_solana_meta.name)        AS source_name,
  COALESCE(dst_meta.symbol, dst_slip44.symbol, dst_trc20_meta.symbol, dst_solana_meta.symbol)  AS destination_symbol,
  COALESCE(dst_meta.name, dst_slip44.name, dst_trc20_meta.name, dst_solana_meta.name)        AS destination_name
FROM token_address_parsed t
LEFT JOIN `dataorg-prod.dbt_mandrade.slip-44` as src_slip44
  ON CAST(src_slip44.slip44 AS STRING) = SPLIT(t.address_token_id_source, ':')[OFFSET(1)]
  AND STARTS_WITH(t.address_token_id_source, 'slip44:')
LEFT JOIN `dataorg-prod.dbt_mandrade.slip-44` as dst_slip44
  ON CAST(dst_slip44.slip44 AS STRING) = SPLIT(t.address_token_id_destination, ':')[OFFSET(1)]
  AND STARTS_WITH(t.address_token_id_destination, 'slip44:')
LEFT JOIN all_token_metadata AS src_meta
  ON  src_meta.local_network_name = t.network_source
  AND src_meta.address            = t.source_erc20_address
LEFT JOIN all_token_metadata AS dst_meta
  ON  dst_meta.local_network_name = t.network_destination
  AND dst_meta.address            = t.destination_erc20_address
LEFT JOIN all_token_metadata AS src_trc20_meta
  ON  src_trc20_meta.local_network_name = 'TRON'
  AND src_trc20_meta.address            = t.source_trc20_address
LEFT JOIN all_token_metadata AS dst_trc20_meta
  ON  dst_trc20_meta.local_network_name = 'TRON'
  AND dst_trc20_meta.address            = t.destination_trc20_address
LEFT JOIN all_token_metadata AS src_solana_meta
  ON  src_solana_meta.local_network_name = 'Solana'
  AND src_solana_meta.address            = t.source_solana_address
LEFT JOIN all_token_metadata AS dst_solana_meta
  ON  dst_solana_meta.local_network_name = 'Solana'
  AND dst_solana_meta.address            = t.destination_solana_address

# %%
pd.set_option('display.max_colwidth', None)

# %%
# %%bigquery
CREATE TEMP FUNCTION solanaBase58ToHex(b58 STRING)
RETURNS STRING
LANGUAGE js
AS r"""
  const ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
  const alphabetMap = {};
  for (let i = 0; i < ALPHABET.length; i++) alphabetMap[ALPHABET[i]] = i;

  const bytes = [0];
  for (let i = 0; i < b58.length; i++) {
    const value = alphabetMap[b58[i]];
    if (value === undefined) return null;
    for (let j = 0; j < bytes.length; j++) bytes[j] *= 58;
    bytes[0] += value;
    let carry = 0;
    for (let j = 0; j < bytes.length; j++) {
      bytes[j] += carry;
      carry = Math.floor(bytes[j] / 256);
      bytes[j] %= 256;
    }
    while (carry) {
      bytes.push(carry % 256);
      carry = Math.floor(carry / 256);
    }
  }
  for (let i = 0; b58[i] === '1' && i < b58.length - 1; i++) bytes.push(0);
  return bytes.reverse().map(b => b.toString(16).padStart(2, '0')).join('');
""";

CREATE TEMP FUNCTION hexToSolanaBase58(hexAddr STRING)
RETURNS STRING
LANGUAGE js
AS r"""
  function encodeBase58(buffer) {
    const ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
    const digits = [0];
    
    for (let i = 0; i < buffer.length; i++) {
      for (let j = 0; j < digits.length; j++) digits[j] <<= 8;
      digits[0] += buffer[i];
      let carry = 0;
      for (let j = 0; j < digits.length; ++j) {
        digits[j] += carry;
        carry = (digits[j] / 58) | 0;
        digits[j] %= 58;
      }
      while (carry) {
        digits.push(carry % 58);
        carry = (carry / 58) | 0;
      }
    }
    
    // Add leading zeros
    for (let i = 0; buffer[i] === 0 && i < buffer.length - 1; i++) {
      digits.push(0);
    }
    
    return digits.reverse().map((digit) => ALPHABET[digit]).join("");
  }

  // Convert hex string to bytes
  const cleanHex = hexAddr.replace(/^0x/, '');
  const bytes = [];
  for (let i = 0; i < cleanHex.length; i += 2) {
    bytes.push(parseInt(cleanHex.substr(i, 2), 16));
  }
  
  // Encode to base58
  return encodeBase58(bytes);
""";

# SELECT
#     *
# FROM `dataorg-prod.core_data.core__blockchain__solana__fct_tokens`
# # WHERE token_address = solanaBase58ToHex('HRss2mWjzKpkAKhuGEwHpuevKW7sq2y9LWDy9qjWUxdd')
# LIMIT 5

# SELECT CONCAT('0x', LOWER(solanaBase58ToHex('HRss2mWjzKpkAKhuGEwHpuevKW7sq2y9LWDy9qjWUxdd'))) AS address 
SELECT
  token_address AS original_hex,
  hashed_evm_address,
  symbol,
  CONCAT('0x', LOWER(solanaBase58ToHex(hexToSolanaBase58(token_address)))) AS roundtrip_hex,
  token_address = CONCAT('0x', LOWER(solanaBase58ToHex(hexToSolanaBase58(token_address)))) AS matches
FROM dataorg-prod.core_data.core__blockchain__solana__fct_tokens
LIMIT 10
OFFSET 32

# %% [markdown]
# ### ⚠️ Test what networks are causing issues when doing token symbol lookups

# %%
(pair_bin_df
    .query("network_source == 'Solana'")
    .query("source_symbol == source_symbol")
    # ['network_source']
    # .value_counts()
    # .sum()
)

# %%
95704/(731837+95704)

# %%
(pair_bin_df
    .query("destination_symbol == destination_symbol")
    ['network_destination']
    .value_counts()
    .sum()
)

# %%
88970/(732351+88970)

# %%
(pair_bin_df
    .query("network_source == 'Solana'")
    .query("source_symbol != source_symbol")
    .iloc[0]
)

# %%
(pair_bin_df
    .query("address_token_chain_source.str.startswith('tron:')", engine='python')
    .iloc[-1]
)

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

# Build slip44:N -> symbol from CSV
slip44_df = pd.read_csv('slip44.csv')
slip44_symbol_map = {
    f"slip44:{row.slip44}": row.symbol
    for row in slip44_df.itertuples()
    if row.symbol  # skip empty symbols
}

slip44_name_map = {
    f"slip44:{row.slip44}": row.name
    for row in slip44_df.itertuples()
    if row.name  # skip empty names
}

# Manual entries for non-slip44 keys + any overrides
# MANUAL_OVERRIDES = {
#     "solana": "SOL",
#     "tron":   "TRX",
#     "eip155:1":     "ETH",
#     "eip155:56":    "BNB",
#     "eip155:137":   "MATIC",
#     "eip155:42161": "ARB",
#     "eip155:43114": "AVAX",
# }

# NATIVE_ASSET_TO_SYMBOL = {**slip44_symbol_map, **MANUAL_OVERRIDES}


(pair_bin_df
    .dropna(subset=["address_token_chain_destination", "address_token_id_destination"])
    .assign(
        network_source = lambda df: 
            df['address_token_chain_source'].map(CHAIN_ID_TO_NAME).fillna('Unknown'),
        network_destination = lambda df: 
            df['address_token_chain_destination'].map(CHAIN_ID_TO_NAME).fillna('Unknown'),
    )
    # .query('network_destination == "Unknown"') # to find any unknown networks, solution was to drop NaNs
    .assign(
        source_symbol = lambda df: df['address_token_id_source'].map(slip44_symbol_map).fillna('Unknown'),
        destination_symbol = lambda df: df['address_token_id_destination'].map(slip44_symbol_map).fillna('Unknown'),
        source_name = lambda df: df['address_token_id_source'].map(slip44_name_map).fillna('Unknown'),
        destination_name = lambda df: df['address_token_id_destination'].map(slip44_name_map).fillna('Unknown'),
    )
    .query('source_symbol == "Unknown" or destination_symbol == "Unknown"')
)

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

# %% [markdown]
# ## 4. Propose Per-Pair Price Impact Thresholds by Priority Tier
#
# After data collection, thresholds can be set using e.g. 99th percentile, or “max in stress window plus buffer”, for each pair and tier.  
# Quotes exceeding this ceiling are “anomalous” and candidates for further filtering.
#
# The code below builds a per-pair distribution using recent months (as baseline), for statistical thresholding.
#

# %% [markdown]
# ## 5. Discussion & Next Steps
#
# - **Address mapping:** If swap logs store addresses, mapping these to asset symbols for reporting will be key.
# - **Volatility/market shock windows:** Should be tuned to your known shock periods; requires incident input.
# - **Whitelist maintenance:** Asset lists and tiers should be revised quarterly; process can be automated from market cap APIs plus CoinGecko or similar.
# - **Data limitations:** Only swaps attempted through the aggregator are visible; market-wide liquidity is not fully observable.
# - **Further actions:** After setting ceilings, implement monitoring and flagging logic for future anomaly detection in quote pipelines.
