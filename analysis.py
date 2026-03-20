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

# %% [markdown]
# # Volatility Analysis: Peak Price Impact During Market Stress Events
#
# **Objective:** Determine peak price impact on whitelisted pairs during extreme market
# stress, using October 10, 2025 (Trump tariff shock) as the primary event window.
#
# **Focus:** High-priority pairs (base asset ↔ top-11 counter-assets by market cap).
#
# **Reference baseline:** September 2025 (calm pre-shock period).
#
# **Current production threshold:** A warning fires when `ABS(price_impact) > 25%`.
# This analysis establishes what peak price impact actually looks like under stress,
# informing whether that ceiling is appropriate and what per-tier thresholds to propose.

# %%
from google.cloud import bigquery
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# %%
client = bigquery.Client()
quotes_table = "dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received"

CURRENT_THRESHOLD = "0.25"  # ABS(price_impact) level that currently triggers a warning

# Primary stress event window: Trump tariff shock
STRESS_START      = "2025-10-07"
STRESS_END        = "2025-10-14"
STRESS_FOCUS_DATE = "2025-10-10"

# Calm pre-event baseline
BASELINE_START = "2025-09-01"
BASELINE_END   = "2025-09-30"

# %% [markdown]
# ## 1. Load Whitelist and Slip44 Coverage
#
# Map each whitelist asset to its `slip44:{N}` token ID where possible.
# Assets that are ERC-20 / TRC-20 / SPL tokens only (e.g., USDT, USDC, DAI, LINK)
# will not have a slip44 ID — their symbols are resolved via the on-chain metadata
# tables inside the BigQuery query (same approach as the pair_bin_df query in main.py).

# %%
whitelist_df = pd.read_csv("Swap_Whitelist_Top50.csv")
slip44_df    = pd.read_csv("slip44.csv")

print(f"Whitelist: {len(whitelist_df)} pairs")
print(whitelist_df["tier"].value_counts())

# %%
# Build symbol → slip44 token_id used in the quotes table ("slip44:{N}")
# Take the first (lowest-numbered, most established) entry per symbol.
symbol_to_slip44_id: dict[str, str] = (
    slip44_df
    .dropna(subset=["symbol"])
    .sort_values("slip44")
    .groupby("symbol")["slip44"]
    .first()
    .apply(lambda n: f"slip44:{int(n)}")
    .to_dict()
)

# Supplemental overrides for assets whose slip44 IDs are valid but absent from
# the local slip44.csv (e.g. high-numbered entries like ADA=1815).
# Edit this dict to add or correct any entry without touching the CSV.
SLIP44_OVERRIDES: dict[str, str] = {
    "ADA":  "slip44:1815",
    "HBAR": "slip44:3030",
    "SUI":  "slip44:784",
    # Add more here as needed, e.g.:
    # "ATOM": "slip44:118",
    # "AVAX": "slip44:9005",
    # "DOT":  "slip44:354",  # already in CSV, but can override here
}

# Overrides take precedence over CSV-derived values
symbol_to_slip44_id = {**symbol_to_slip44_id, **SLIP44_OVERRIDES}

all_whitelist_symbols = sorted(
    set(whitelist_df["base_asset_symbol"]) | set(whitelist_df["counter_asset_symbol"])
)

slip44_coverage = (
    pd.DataFrame({"symbol": all_whitelist_symbols})
    .assign(
        slip44_token_id = lambda df: df["symbol"].map(symbol_to_slip44_id),
        has_slip44      = lambda df: df["slip44_token_id"].notna(),
        matching_strategy = lambda df: df["has_slip44"].map(
            {True: "slip44 (native coin)", False: "erc20/trc20/spl — resolved via metadata join"}
        ),
    )
    .set_index("symbol")
)

print("\nSlip44 coverage for whitelist assets:")
print(slip44_coverage[["slip44_token_id", "matching_strategy"]].to_string())

# %% [markdown]
# ## 2. Volatility Query
#
# Pulls per-pair, per-day price impact statistics for a given date window.
# Reuses the same JS UDFs and token metadata CTEs as `main.py` for symbol resolution —
# no need to pre-resolve token addresses for the whitelist.
#
# Key stats per (date, source_token, destination_token):
# - `peak_abs_price_impact`: MAX(ABS(price_impact)) — the stress ceiling
# - `p99_abs_price_impact`, `p95_abs_price_impact`: tail percentiles
# - `quotes_above_current_threshold`: how many quotes would have triggered today's 25% warning
# - `pct_above_current_threshold`: fraction of quotes above the 25% threshold

# %%
# %load_ext google.cloud.bigquery

# %%
quotes_table

# %%
# %%bigquery stress_df --params {"query_start": "2025-10-07", "query_end": "2025-10-14", "current_threshold": "0.25"}
-- ######################## UDFs ########################
-- #### - hexToTron                                  ####
-- #### - solanaBase58ToHex                          ####
-- #### - hexToSolanaBase58                          ####
-- ######################## UDFs ########################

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
    for (let i = 0; buffer[i] === 0 && i < buffer.length - 1; i++) digits.push(0);
    return digits.reverse().map((digit) => ALPHABET[digit]).join("");
  }
  const cleanHex = hexAddr.replace(/^0x/, '');
  const bytes = [];
  for (let i = 0; i < cleanHex.length; i += 2) {
    bytes.push(parseInt(cleanHex.substr(i, 2), 16));
  }
  return encodeBase58(bytes);
""";

-- ######################## QUERY ####################
WITH quote_stats AS (
    SELECT
      DATE(timestamp)                                                 AS date,
      SPLIT(token_address_source, '/')[OFFSET(0)]                     AS address_token_chain_source,
      SPLIT(token_address_source, '/')[OFFSET(1)]                     AS address_token_id_source,
      SPLIT(token_address_destination, '/')[OFFSET(0)]                AS address_token_chain_destination,
      SPLIT(token_address_destination, '/')[OFFSET(1)]                AS address_token_id_destination,
      COUNT(*)                                                        AS quote_count,
      MAX(price_impact)                                               AS max_price_impact,
      MIN(price_impact)                                               AS min_price_impact,
      MAX(ABS(price_impact))                                          AS peak_abs_price_impact,
      AVG(ABS(price_impact))                                          AS avg_abs_price_impact,
      APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(95)]       AS p95_abs_price_impact,
      APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(99)]       AS p99_abs_price_impact,
      COUNTIF(ABS(price_impact) > CAST(@current_threshold AS FLOAT64))  AS quotes_above_current_threshold,
      SAFE_DIVIDE(
        COUNTIF(ABS(price_impact) > CAST(@current_threshold AS FLOAT64)), COUNT(*)
      )                                                               AS pct_above_current_threshold
    FROM `dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received`
    WHERE DATE(timestamp) BETWEEN @query_start AND @query_end
      AND price_impact IS NOT NULL
    GROUP BY 1, 2, 3, 4, 5
),

all_token_metadata AS (
    SELECT LOWER(address) AS address, symbol, name, 'Linea'     AS local_network_name 
      FROM dataorg-prod.core_data.core__blockchain__linea__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'Ethereum'   AS local_network_name 
      FROM dataorg-prod.core_data.core__blockchain__ethereum__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'BNB Chain'  AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__bsc__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'Polygon'    AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__polygon__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'Base'       AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__base__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'Arbitrum'   AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__arbitrum__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'Avalanche'  AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__avalanche__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'Optimism'   AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__optimism__fct_tokens
    UNION ALL SELECT LOWER(address), symbol, name, 'zkSync'     AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__zksync__fct_tokens
    UNION ALL SELECT address,        symbol, name, 'SEI'        AS local_network_name
      FROM dataorg-prod.core_data.core__blockchain__sei__fct_tokens
    UNION ALL
    -- Special conditions for Solana and TRON since they have token_address
    -- that requires decoding
    SELECT
      CASE
        WHEN STARTS_WITH(token_address, '0x') THEN LOWER(token_address)
        ELSE CONCAT('0x', LOWER(solanaBase58ToHex(token_address)))
      END AS address,
      symbol, name, 'Solana' AS local_network_name
    FROM dataorg-prod.core_data.core__blockchain__solana__fct_tokens
    UNION ALL
    SELECT LOWER(hexToTron(contract_address)), symbol, name, 'TRON' AS local_network_name
    FROM dataorg-prod.dune_datashare.tokens_tron_erc20
),

token_address_parsed AS (
    SELECT
      *,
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
        WHEN 'tron:728126428' THEN 'TRON'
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
        WHEN 'tron:728126428' THEN 'TRON'
        ELSE NULL
      END AS network_destination,
      CASE WHEN STARTS_WITH(address_token_id_source, 'erc20:')
        THEN LOWER(SPLIT(address_token_id_source, ':')[OFFSET(1)])
      END AS source_erc20_address,
      CASE WHEN STARTS_WITH(address_token_id_destination, 'erc20:')
        THEN LOWER(SPLIT(address_token_id_destination, ':')[OFFSET(1)])
      END AS destination_erc20_address,
      CASE WHEN STARTS_WITH(address_token_id_source, 'trc20:')
        THEN LOWER(SPLIT(address_token_id_source, ':')[OFFSET(1)])
      END AS source_trc20_address,
      CASE WHEN STARTS_WITH(address_token_id_destination, 'trc20:')
        THEN LOWER(SPLIT(address_token_id_destination, ':')[OFFSET(1)])
      END AS destination_trc20_address,
      CASE WHEN STARTS_WITH(address_token_id_source, 'token:')
        THEN CONCAT('0x', LOWER(solanaBase58ToHex(SPLIT(address_token_id_source, ':')[OFFSET(1)])))
      END AS source_solana_address,
      CASE WHEN STARTS_WITH(address_token_id_destination, 'token:')
        THEN CONCAT('0x', LOWER(solanaBase58ToHex(SPLIT(address_token_id_destination, ':')[OFFSET(1)])))
      END AS destination_solana_address
    FROM quote_stats
)

SELECT
  t.*,
  COALESCE(src_meta.symbol, src_slip44.symbol, src_trc20_meta.symbol, src_solana_meta.symbol) AS source_symbol,
  COALESCE(src_meta.name,   src_slip44.name,   src_trc20_meta.name,   src_solana_meta.name)   AS source_name,
  COALESCE(dst_meta.symbol, dst_slip44.symbol, dst_trc20_meta.symbol, dst_solana_meta.symbol) AS destination_symbol,
  COALESCE(dst_meta.name,   dst_slip44.name,   dst_trc20_meta.name,   dst_solana_meta.name)   AS destination_name
FROM token_address_parsed t
LEFT JOIN `dataorg-prod.dbt_mandrade.slip-44` AS src_slip44
  ON CAST(src_slip44.slip44 AS STRING) = SPLIT(t.address_token_id_source, ':')[OFFSET(1)]
  AND STARTS_WITH(t.address_token_id_source, 'slip44:')
LEFT JOIN `dataorg-prod.dbt_mandrade.slip-44` AS dst_slip44
  ON CAST(dst_slip44.slip44 AS STRING) = SPLIT(t.address_token_id_destination, ':')[OFFSET(1)]
  AND STARTS_WITH(t.address_token_id_destination, 'slip44:')
LEFT JOIN all_token_metadata AS src_meta
  ON src_meta.local_network_name = t.network_source
  AND src_meta.address = t.source_erc20_address
LEFT JOIN all_token_metadata AS dst_meta
  ON dst_meta.local_network_name = t.network_destination
  AND dst_meta.address = t.destination_erc20_address
LEFT JOIN all_token_metadata AS src_trc20_meta
  ON src_trc20_meta.local_network_name = 'TRON'
  AND src_trc20_meta.address = t.source_trc20_address
LEFT JOIN all_token_metadata AS dst_trc20_meta
  ON dst_trc20_meta.local_network_name = 'TRON'
  AND dst_trc20_meta.address = t.destination_trc20_address
LEFT JOIN all_token_metadata AS src_solana_meta
  ON src_solana_meta.local_network_name = 'Solana'
  AND src_solana_meta.address = t.source_solana_address
LEFT JOIN all_token_metadata AS dst_solana_meta
  ON dst_solana_meta.local_network_name = 'Solana'
  AND dst_solana_meta.address = t.destination_solana_address
ORDER BY t.peak_abs_price_impact DESC



# %%
print(f"Stress query returned {len(stress_df):,} rows ({stress_df['date'].nunique()} days)")

# %%
# --- Run stress window query (Oct 7–14, 2025 — includes the Oct 10 shock) ---
job_config = bigquery.QueryJobConfig(
    query_parameters=[
        bigquery.ScalarQueryParameter("query_start", "DATE", STRESS_START),
        bigquery.ScalarQueryParameter("query_end",   "DATE", STRESS_END),
    ]
)
stress_df = client.query(VOLATILITY_QUERY, job_config=job_config).to_dataframe()
print(f"Stress query returned {len(stress_df):,} rows ({stress_df['date'].nunique()} days)")

# %%
# --- Run baseline query (September 2025) ---
# Same query, different date range. Results are per-pair per-day (same structure).
job_config_baseline = bigquery.QueryJobConfig(
    query_parameters=[
        bigquery.ScalarQueryParameter("query_start", "DATE", BASELINE_START),
        bigquery.ScalarQueryParameter("query_end",   "DATE", BASELINE_END),
    ]
)
baseline_df = client.query(VOLATILITY_QUERY, job_config=job_config_baseline).to_dataframe()
print(f"Baseline query returned {len(baseline_df):,} rows ({baseline_df['date'].nunique()} days)")

# %% [markdown]
# ## 3. Match Results to Whitelist by Symbol
#
# The query resolves symbols via the metadata joins. We now match returned
# (source_symbol, destination_symbol) pairs against the whitelist, in both
# directions (base→counter and counter→base are the same logical pair).
#
# Multiple network variants of the same token (e.g., USDT on ETH vs. USDT on BSC)
# will produce multiple rows per symbol pair — we take the max stats across networks
# since we care about worst-case exposure.

# %%
BASE_ASSETS    = set(whitelist_df["base_asset_symbol"].unique())
COUNTER_ASSETS = set(whitelist_df["counter_asset_symbol"].unique())

def tag_whitelist_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add whitelist metadata (tier, base_asset, counter_asset) to a query result df.
    Matches in both swap directions: base→counter and counter→base.
    Returns only rows that match the whitelist.
    """
    # Build lookup: frozenset({base, counter}) → (tier, base, counter)
    pair_meta = {
        frozenset({row.base_asset_symbol, row.counter_asset_symbol}): row
        for row in whitelist_df.drop_duplicates(
            subset=["base_asset_symbol", "counter_asset_symbol"]
        ).itertuples()
    }

    matched_rows = []
    for _, row in df.iterrows():
        src, dst = row.get("source_symbol"), row.get("destination_symbol")
        if pd.isna(src) or pd.isna(dst):
            continue
        key = frozenset({src, dst})
        meta = pair_meta.get(key)
        if meta is None:
            continue
        matched_rows.append({
            **row.to_dict(),
            "tier":             meta.tier,
            "base_asset":       meta.base_asset_symbol,
            "counter_asset":    meta.counter_asset_symbol,
            "pair_label":       f"{meta.base_asset_symbol}/{meta.counter_asset_symbol}",
        })

    return pd.DataFrame(matched_rows)


stress_matched   = tag_whitelist_pairs(stress_df)
baseline_matched = tag_whitelist_pairs(baseline_df)

print(f"Stress: {len(stress_matched):,} whitelist-matched rows")
print(f"Baseline: {len(baseline_matched):,} whitelist-matched rows")
print(f"\nUnique pairs found in stress data:\n{stress_matched['pair_label'].value_counts().head(20)}")

# %%
# Aggregate across network variants:
# For stress, keep per-day rows but take max across networks for each (date, pair_label).
stress_per_day = (
    stress_matched
    .groupby(["date", "tier", "base_asset", "counter_asset", "pair_label"], as_index=False)
    .agg(
        quote_count                  = ("quote_count",                  "sum"),
        peak_abs_price_impact        = ("peak_abs_price_impact",        "max"),
        p99_abs_price_impact         = ("p99_abs_price_impact",         "max"),
        p95_abs_price_impact         = ("p95_abs_price_impact",         "max"),
        avg_abs_price_impact         = ("avg_abs_price_impact",         "mean"),
        quotes_above_current_threshold = ("quotes_above_current_threshold", "sum"),
        pct_above_current_threshold  = ("pct_above_current_threshold",  "max"),
    )
)

# For baseline, aggregate across the entire month + network variants.
baseline_agg = (
    baseline_matched
    .groupby(["tier", "base_asset", "counter_asset", "pair_label"], as_index=False)
    .agg(
        baseline_quote_count         = ("quote_count",          "sum"),
        baseline_peak_abs            = ("peak_abs_price_impact", "max"),
        baseline_p99_abs             = ("p99_abs_price_impact",  "max"),
        baseline_avg_abs             = ("avg_abs_price_impact",  "mean"),
    )
)

# %% [markdown]
# ## 4. Stress Day Analysis: October 10, 2025
#
# Focus on the peak day. Join with baseline to compute the stress multiplier
# (how much worse was Oct 10 vs. the calm September baseline).

# %%
oct10_df = (
    stress_per_day[stress_per_day["date"].astype(str) == STRESS_FOCUS_DATE]
    .merge(baseline_agg, on=["tier", "base_asset", "counter_asset", "pair_label"], how="left")
    .assign(
        stress_multiplier = lambda df:
            df["peak_abs_price_impact"] / df["baseline_p99_abs"].replace(0, np.nan),
        exceeds_current_threshold = lambda df:
            df["peak_abs_price_impact"] > CURRENT_THRESHOLD,
    )
    .sort_values("peak_abs_price_impact", ascending=False)
)

print(f"Pairs with data on {STRESS_FOCUS_DATE}: {len(oct10_df)}")
print(f"Pairs EXCEEDING current {CURRENT_THRESHOLD:.0%} threshold: "
      f"{oct10_df['exceeds_current_threshold'].sum()}")

display_cols = [
    "tier", "pair_label", "quote_count",
    "peak_abs_price_impact", "p99_abs_price_impact",
    "baseline_p99_abs", "stress_multiplier",
    "pct_above_current_threshold", "exceeds_current_threshold",
]
print("\n--- High-tier pairs on Oct 10 ---")
print(
    oct10_df[oct10_df["tier"] == "High"][display_cols]
    .to_string(index=False, float_format="{:.3f}".format)
)

# %%
# Full stress window: worst day per pair across Oct 7-14
stress_peak = (
    stress_per_day
    .groupby(["tier", "base_asset", "counter_asset", "pair_label"], as_index=False)
    .agg(
        stress_peak_abs        = ("peak_abs_price_impact", "max"),
        stress_peak_date       = ("peak_abs_price_impact",
                                  lambda s: stress_per_day.loc[s.idxmax(), "date"]),
        stress_p99_abs         = ("p99_abs_price_impact",  "max"),
        stress_total_quotes    = ("quote_count",           "sum"),
        stress_pct_above_threshold = ("pct_above_current_threshold", "max"),
    )
    .merge(baseline_agg, on=["tier", "base_asset", "counter_asset", "pair_label"], how="left")
    .assign(
        stress_multiplier = lambda df:
            df["stress_peak_abs"] / df["baseline_p99_abs"].replace(0, np.nan),
        exceeds_threshold = lambda df:
            df["stress_peak_abs"] > CURRENT_THRESHOLD,
    )
    .sort_values(["tier", "stress_peak_abs"], ascending=[True, False])
)

print("Pairs exceeding current threshold in stress window by tier:")
print(stress_peak.groupby("tier")["exceeds_threshold"].sum())

# %% [markdown]
# ## 5. Visualization: Peak Price Impact by Pair (Stress Window)
#
# High-priority pairs sorted by worst observed price impact.
# Dashed line at 25% = current production warning threshold.

# %%
TIER_ORDER  = ["High", "Medium", "Low"]
TIER_COLORS = {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#1f77b4"}

high_df = stress_peak[stress_peak["tier"] == "High"].copy()

fig, ax = plt.subplots(figsize=(11, max(5, len(high_df) * 0.45)), constrained_layout=True)

sorted_df = high_df.sort_values("stress_peak_abs", ascending=True)
colors    = [TIER_COLORS["High"]] * len(sorted_df)

bars = ax.barh(
    sorted_df["pair_label"],
    sorted_df["stress_peak_abs"] * 100,   # convert to %
    color=colors,
    edgecolor="white",
    height=0.6,
)

# Annotate with the peak date
for bar, (_, row) in zip(bars, sorted_df.iterrows()):
    ax.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{row['stress_peak_abs']:.1%}  ({row.get('stress_peak_date', '')})",
        va="center", ha="left", fontsize=8, color="#333333",
    )

# Baseline p99 as scatter overlay
ax.scatter(
    sorted_df["baseline_p99_abs"] * 100,
    sorted_df["pair_label"],
    color="black", marker="|", s=80, linewidths=2,
    zorder=5, label="Sep baseline p99",
)

# Current 25% threshold
ax.axvline(
    CURRENT_THRESHOLD * 100,
    color="#2ca02c", linestyle="--", linewidth=1.5,
    label=f"Current threshold ({CURRENT_THRESHOLD:.0%})",
)

ax.set_xlabel("Peak ABS Price Impact (%)")
ax.set_title(
    f"High-Priority Pairs — Peak Price Impact\n"
    f"Stress window: {STRESS_START} → {STRESS_END}  |  Baseline: Sep 2025",
    fontsize=12, fontweight="bold",
)
ax.legend(loc="lower right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))

plt.savefig("volatility_high_tier_stress.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: volatility_high_tier_stress.png")

# %% [markdown]
# ## 6. Full-Window Summary Table (All Tiers)
#
# Stress peak vs. baseline p99 across all whitelisted pairs that had data.
# This table feeds directly into the threshold proposal in the next section.

# %%
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", "{:.4f}".format)

summary_cols = [
    "tier", "pair_label",
    "stress_peak_abs", "stress_p99_abs",
    "baseline_p99_abs", "baseline_avg_abs",
    "stress_multiplier", "stress_pct_above_threshold",
    "exceeds_threshold",
]

(
    stress_peak[summary_cols]
    .sort_values(["tier", "stress_peak_abs"], ascending=[True, False])
    .reset_index(drop=True)
)
