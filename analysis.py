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
# %load_ext google.cloud.bigquery

# %%
client = bigquery.Client()
quotes_table = "dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received"

CURRENT_THRESHOLD = "0.25"  # ABS(price_impact) level that currently triggers a warning

# Primary stress event window: Trump tariff shock
STRESS_START      = "2026-02-03"
STRESS_END        = "2026-02-07"
STRESS_FOCUS_DATE = "2026-02-05"

# Calm pre-event baseline
BASELINE_START = "2025-12-08"
BASELINE_END   = "2026-01-11"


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

# Edit this dict to add or correct any entry without touching the CSV.
SLIP44_OVERRIDES: dict[str, str] = {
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
#  - `peak_abs_price_impact`: `MAX(ABS(price_impact))` — the highest observed absolute price impact for the pair/day (the "stress ceiling")
#  - `p99_abs_price_impact`, `p95_abs_price_impact`: 99th and 95th percentiles of ABS(price_impact), showing the behavior of the most extreme 1%/5% quotes
#  - `quotes_above_current_threshold`: the count of quotes where ABS(price_impact) exceeded the current 25% warning level
#  - `pct_above_current_threshold`: the percentage of quotes above the 25% threshold for that pair/day

# %%
(stress_df
    .assign(date=lambda df: pd.to_datetime(df['date']))
    .set_index('date')
    [['avg_abs_price_impact']]
).plot(kind='hist')

# %%
# %%bigquery stress_df --params {"query_start": "2026-02-03", "query_end": "2025-02-07", "current_threshold": "0.25"}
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
-- ######################## QUERY ####################
-- ######################## QUERY ####################
-- ######################## QUERY ####################
-- ######################## QUERY ####################

WITH quote_stats AS (
SELECT
  DATE(timestamp) AS date,
  SPLIT(token_address_source, '/')[SAFE_OFFSET(0)] AS address_token_chain_source,
  SPLIT(token_address_source, '/')[SAFE_OFFSET(1)] AS address_token_id_source,
  SPLIT(token_address_destination, '/')[SAFE_OFFSET(0)] AS address_token_chain_destination,
  SPLIT(token_address_destination, '/')[SAFE_OFFSET(1)] AS address_token_id_destination,
  COUNT(*) AS quote_count,
  MAX(price_impact) AS max_price_impact,
  MIN(price_impact) AS min_price_impact,
  MAX(ABS(price_impact)) AS peak_abs_price_impact,
  AVG(ABS(price_impact)) AS avg_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(70)] AS p70_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(80)] AS p80_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(90)] AS p90_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(95)] AS p95_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(99)] AS p99_abs_price_impact,
  COUNTIF(ABS(price_impact) > 0.25) AS quotes_above_current_threshold,
  SAFE_DIVIDE(
      COUNTIF(ABS(price_impact) > 0.25), COUNT(*)
  ) AS pct_above_current_threshold
FROM `dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received`
WHERE DATE(timestamp) >= '2026-02-03'
    AND DATE(timestamp) <= '2026-02-07'
    AND price_impact IS NOT NULL
    AND ABS(price_impact) <= 1.0   -- cap at 100%: values above are data artefacts
GROUP BY 1, 2, 3, 4, 5
HAVING COUNT(*) >= 10              -- exclude pairs with too few quotes to be meaningful
),

all_token_metadata AS (
SELECT LOWER(address) AS address, symbol, name, 'Linea'     AS local_network_name 
  FROM dataorg-prod.core_data.core__blockchain__linea__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Ethereum'   AS local_network_name 
  FROM dataorg-prod.core_data.core__blockchain__ethereum__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'BNB Chain'  AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__bsc__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Polygon'    AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__polygon__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Base'       AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__base__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Arbitrum'   AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__arbitrum__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Avalanche'  AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__avalanche__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Optimism'   AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__optimism__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'zkSync'     AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__zksync__fct_tokens
UNION ALL SELECT address,         symbol, name, 'SEI'        AS local_network_name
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
stress_df.sort_values('quote_count', ascending=False)

# %% [markdown]
# #### Run Baseline

# %%
# %%bigquery baseline_df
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
-- ######################## QUERY ####################
-- ######################## QUERY ####################
-- ######################## QUERY ####################
-- ######################## QUERY ####################

WITH quote_stats AS (
SELECT
  DATE(timestamp) AS date,
  SPLIT(token_address_source, '/')[SAFE_OFFSET(0)] AS address_token_chain_source,
  SPLIT(token_address_source, '/')[SAFE_OFFSET(1)] AS address_token_id_source,
  SPLIT(token_address_destination, '/')[SAFE_OFFSET(0)] AS address_token_chain_destination,
  SPLIT(token_address_destination, '/')[SAFE_OFFSET(1)] AS address_token_id_destination,
  COUNT(*) AS quote_count,
  MAX(price_impact) AS max_price_impact,
  MIN(price_impact) AS min_price_impact,
  MAX(ABS(price_impact)) AS peak_abs_price_impact,
  AVG(ABS(price_impact)) AS avg_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(70)] AS p70_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(80)] AS p80_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(90)] AS p90_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(95)] AS p95_abs_price_impact,
  APPROX_QUANTILES(ABS(price_impact), 100)[SAFE_OFFSET(99)] AS p99_abs_price_impact,
  COUNTIF(ABS(price_impact) > 0.25) AS quotes_above_current_threshold,
  SAFE_DIVIDE(
      COUNTIF(ABS(price_impact) > 0.25), COUNT(*)
  ) AS pct_above_current_threshold
FROM `dataorg-prod.raw_segment_metamask_mobile.unified_swap_bridge_quotes_received`
WHERE DATE(timestamp) >= '2025-12-08' 
    AND DATE(timestamp) <= '2026-01-11'
    AND price_impact IS NOT NULL
    AND ABS(price_impact) <= 1.0   -- cap at 100%: values above are data artefacts
GROUP BY 1, 2, 3, 4, 5
HAVING COUNT(*) >= 10              -- exclude pairs with too few quotes to be meaningful
),

all_token_metadata AS (
SELECT LOWER(address) AS address, symbol, name, 'Linea'     AS local_network_name 
  FROM dataorg-prod.core_data.core__blockchain__linea__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Ethereum'   AS local_network_name 
  FROM dataorg-prod.core_data.core__blockchain__ethereum__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'BNB Chain'  AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__bsc__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Polygon'    AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__polygon__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Base'       AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__base__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Arbitrum'   AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__arbitrum__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Avalanche'  AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__avalanche__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'Optimism'   AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__optimism__fct_tokens
UNION ALL SELECT LOWER(address),  symbol, name, 'zkSync'     AS local_network_name
  FROM dataorg-prod.core_data.core__blockchain__zksync__fct_tokens
UNION ALL SELECT address,         symbol, name, 'SEI'        AS local_network_name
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
# Note: see @analysis.ipynb (121-125) -- update quantiles if column list changes.
stress_per_day = (
    stress_matched
    .groupby(["date", "tier", "base_asset", "counter_asset", "pair_label"], as_index=False)
    .agg(
        quote_count                    = ("quote_count",                  "sum"),
        peak_abs_price_impact          = ("peak_abs_price_impact",        "max"),
        p99_abs_price_impact           = ("p99_abs_price_impact",         "max"),
        p95_abs_price_impact           = ("p95_abs_price_impact",         "max"),
        avg_abs_price_impact           = ("avg_abs_price_impact",         "mean"),
        quotes_above_current_threshold = ("quotes_above_current_threshold", "sum"),
        pct_above_current_threshold    = ("pct_above_current_threshold",  "max"),
        p70_abs_price_impact           = ("p70_abs_price_impact",         "max"),
        p80_abs_price_impact           = ("p80_abs_price_impact",         "max"),
        p90_abs_price_impact           = ("p90_abs_price_impact",         "max"),
    )
)

# For baseline, aggregate across the entire month + network variants.
# Note: see @analysis.ipynb (121-125) -- update quantiles if column list changes.
baseline_agg = (
    baseline_matched
    .groupby(["tier", "base_asset", "counter_asset", "pair_label"], as_index=False)
    .agg(
        baseline_quote_count   = ("quote_count",                "sum"),
        baseline_peak_abs      = ("peak_abs_price_impact",      "max"),
        baseline_p99_abs       = ("p99_abs_price_impact",       "max"),
        baseline_avg_abs       = ("avg_abs_price_impact",       "mean"),
        baseline_p70_abs       = ("p70_abs_price_impact",       "max"),
        baseline_p80_abs       = ("p80_abs_price_impact",       "max"),
        baseline_p90_abs       = ("p90_abs_price_impact",       "max"),
    )
)

# %%
stress_per_day.to_csv("daily_stress_data.csv")
baseline_agg.to_csv("baseline_data.csv")

# %% [markdown]
# ## 4. Stress Day Analysis: Feb 5-6, 2025
#
# Focus on the peak day. Join with baseline to compute the stress multiplier
# (how much worse was Feb 5-6 vs. the calm December baseline).

# %%
# Show all rows for Feb 5 *and* Feb 6, 2026, with expanded percentiles columns.
df_feb5_feb6 = (
    stress_per_day
    .assign(date=pd.to_datetime(stress_per_day["date"]))
    .set_index('date')
    .loc['2026-02-05':'2026-02-06']
    .reset_index()
)

if df_feb5_feb6.empty:
    print("No stress day data available for Feb 5-6, 2026.")
    display(df_feb5_feb6)
else:
    # Expanded columns to show all percentiles and stats of interest
    show_cols = [
        "date", "tier", "pair_label", "base_asset", "counter_asset", "quote_count",
        "peak_abs_price_impact",
        "p99_abs_price_impact",
        "p95_abs_price_impact",
        "p90_abs_price_impact",
        "p80_abs_price_impact",
        "p70_abs_price_impact",
        "avg_abs_price_impact",
        "pct_above_current_threshold"
    ]
    # Sort for easy reading
    display(df_feb5_feb6[show_cols].sort_values(
        ["date", "tier", "peak_abs_price_impact"], ascending=[True, True, False]
    ).reset_index(drop=True))

df_feb5_feb6.to_csv("feb5_feb6_focus_data.csv")

# %%
# Full stress window: worst day per pair across Feb 3-7

# Ensure correct dtypes to avoid comparison errors
stress_per_day_clean = stress_per_day.copy()
for col in [
    "peak_abs_price_impact",
    "p99_abs_price_impact",
    "p95_abs_price_impact",
    "p90_abs_price_impact",
    "p80_abs_price_impact",
    "p70_abs_price_impact",
    "pct_above_current_threshold",
    "quote_count"
]:
    if col in stress_per_day_clean.columns:
        stress_per_day_clean[col] = pd.to_numeric(stress_per_day_clean[col], errors="coerce")

# Also ensure CURRENT_THRESHOLD is float, and baseline_agg columns are correct type
CURRENT_THRESHOLD_FLOAT = float(CURRENT_THRESHOLD)
baseline_agg_clean = baseline_agg.copy()
for col in [
    "baseline_p99_abs",
    "baseline_p95_abs",
    "baseline_p90_abs",
    "baseline_p80_abs",
    "baseline_p70_abs",
    "baseline_pct_above_threshold"
]:
    if col in baseline_agg_clean.columns:
        baseline_agg_clean[col] = pd.to_numeric(baseline_agg_clean[col], errors="coerce")

group_cols = ["tier", "base_asset", "counter_asset", "pair_label"]

# Aggregate stress data per pair across window
agg_df = (
    stress_per_day_clean
    .groupby(group_cols, as_index=False)
    .agg(
        stress_peak_abs        = ("peak_abs_price_impact", "max"),
        stress_peak_date       = ("peak_abs_price_impact", lambda s: stress_per_day_clean.loc[s.idxmax(), "date"]),
        stress_p99_abs         = ("p99_abs_price_impact",  "max"),
        stress_p95_abs         = ("p95_abs_price_impact",  "max"),
        stress_p90_abs         = ("p90_abs_price_impact",  "max"),
        stress_p80_abs         = ("p80_abs_price_impact",  "max"),
        stress_p70_abs         = ("p70_abs_price_impact",  "max"),
        stress_total_quotes    = ("quote_count",           "sum"),
        stress_pct_above_threshold = ("pct_above_current_threshold", "max"),
    )
)

# Merge and assign calculated columns, with dtype safety
stress_peak = (
    agg_df
    .merge(baseline_agg_clean, on=group_cols, how="left")
)

# Replace 0s in baseline quantiles to avoid division by zero, coerce floats
for col in [
    "baseline_p99_abs",
    "baseline_p95_abs",
    "baseline_p90_abs",
    "baseline_p80_abs",
    "baseline_p70_abs"
    "baseline_pct_above_threshold"
]:
    if col in stress_peak.columns:
        stress_peak[col] = pd.to_numeric(stress_peak[col], errors="coerce").replace(0, np.nan)

stress_peak["stress_peak_abs"] = pd.to_numeric(stress_peak["stress_peak_abs"], errors="coerce")
stress_peak["stress_multiplier"] = stress_peak["stress_peak_abs"] / stress_peak["baseline_p99_abs"]

# Add "exceeds_threshold" at each percentile, plus for peak
percentile_cols = [
    ("stress_peak_abs",      None),
    ("stress_p99_abs",  "baseline_p99_abs"),
    ("stress_p95_abs",  "baseline_p95_abs"),
    ("stress_p90_abs",  "baseline_p90_abs"),
    ("stress_p80_abs",  "baseline_p80_abs"),
    ("stress_p70_abs",  "baseline_p70_abs"),
]

for stress_col, baseline_col in percentile_cols:
    # Compare to current threshold rather than baseline, as asked
    stress_peak[f"exceeds_threshold_{stress_col}"] = (
        pd.to_numeric(stress_peak[stress_col], errors="coerce") > CURRENT_THRESHOLD_FLOAT
    )

stress_peak = stress_peak.sort_values(["tier", "stress_peak_abs"], ascending=[True, False])

print("Number of pairs exceeding current threshold during stress window, for each percentile statistic and by tier:")
for stress_col, _ in percentile_cols:
    colname = f"exceeds_threshold_{stress_col}"
    print(f"\n--- {stress_col.replace('stress_','').replace('_abs','').upper()} ---")
    print(stress_peak.groupby("tier")[colname].sum())

# Also report baseline_pct_above_threshold per pair for reference
if "baseline_pct_above_threshold" in stress_peak.columns:
    print("\nSample of baseline_pct_above_threshold (by tier):")
    tiers = stress_peak["tier"].unique()
    for tier in tiers:
        sample = stress_peak.loc[stress_peak["tier"] == tier, 
                                 ["pair_label", "baseline_pct_above_threshold"]].head(7)
        print(f"\nTier: {tier}")
        print(sample.reset_index(drop=True))

# %% [markdown]
# ## 5. Visualization: Peak Price Impact by Pair (Stress Window)
#
# High-priority pairs sorted by worst observed price impact.
# Dashed line at 25% = current production warning threshold.

# %%
high_df.columns

# %%
high_df = stress_peak[stress_peak["tier"] == "High"].copy()

sorted_df = high_df.sort_values("stress_peak_abs", ascending=True)
colors    = [TIER_COLORS["High"]] * len(sorted_df)

TIER_ORDER  = ["High", "Medium", "Low"]
TIER_COLORS = {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#1f77b4"}

fig, ax = plt.subplots(figsize=(7, max(5, len(high_df) * 0.45)), constrained_layout=True, dpi=180)

bars = ax.barh(
    sorted_df["pair_label"],
    sorted_df["stress_pct_above_threshold"] * 100,   # convert to %
    color=colors,
    edgecolor="white",
    height=0.6,
)

# Annotate with the peak date
for bar, (_, row) in zip(bars, sorted_df.iterrows()):
    ax.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"Total Quotes: {row['stress_total_quotes']}",
        va="center", ha="left", fontsize=8, color="#333333",
    )

# # Baseline quantile overlays - now labeled by the new baseline window per @analysis.ipynb (131-132)
# baseline_marker_specs = [
#     # (column name, display label, color, zorder)
#     ("baseline_p70_abs", "Dec 8, 2025 - Jan 11, 2026 p70", "#6b6ecf", 3),
#     ("baseline_p80_abs", "Dec 8, 2025 - Jan 11, 2026 p80", "#9c9ede", 4),
#     ("baseline_p90_abs", "Dec 8, 2025 - Jan 11, 2026 p90", "#636363", 5),
#     ("baseline_p95_abs", "Dec 8, 2025 - Jan 11, 2026 p95", "#252525", 6),
#     ("baseline_p99_abs", "Dec 8, 2025 - Jan 11, 2026 p99", "black", 7),
# ]

# for col, label, c, z in baseline_marker_specs:
#     if col in sorted_df.columns:
#         ax.scatter(
#             sorted_df[col] * 100,
#             sorted_df["pair_label"],
#             color=c, marker="|", s=80, linewidths=2,
#             zorder=z, label=label,
#         )


ax.set_xlabel("Percent of Quotes Above 25% Price Impact Threshold")
ax.set_title(
    f"High-Priority Pairs — Quotes Above 25% Price Impact\n"
    f"Stress window: {STRESS_START} → {STRESS_END}",
    fontsize=12, fontweight="bold",
)
ax.legend(loc="lower right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))

plt.savefig("volatility_high_tier_stress.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: volatility_high_tier_stress.png")

# %%
high_df.columns

# %%
TIER_ORDER  = ["High", "Medium", "Low"]
TIER_COLORS = {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#1f77b4"}

high_df = stress_peak[stress_peak["tier"] == "High"].copy()

fig, ax = plt.subplots(figsize=(7, max(5, len(high_df) * 0.45)), constrained_layout=True, dpi=180)

sorted_df = high_df.sort_values("stress_peak_abs", ascending=True)
colors    = [TIER_COLORS["High"]] * len(sorted_df)

bars = ax.barh(
    sorted_df["pair_label"],
    sorted_df["baseline_p80_abs"] * 100,   # convert to %
    color=colors,
    edgecolor="white",
    height=0.6,
)

# Annotate with the peak date
for bar, (_, row) in zip(bars, sorted_df.iterrows()):
    ax.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"Total Quotes: {row['stress_total_quotes']}",
        va="center", ha="left", fontsize=8, color="#333333",
    )


ax.set_xlabel("Percent of Quotes Above 25% Price Impact Threshold")
ax.set_title(
    f"High-Priority Pairs — Peak Price Impact\n"
    f"Stress window: {STRESS_START} → {STRESS_END}  |  Baseline: Dec 8, 2025 – Jan 11, 2026",
    fontsize=12, fontweight="bold",
)
ax.legend(loc="lower right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))

# plt.savefig("volatility_high_tier_stress.png", dpi=150, bbox_inches="tight")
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
    "stress_peak_abs", "stress_p99_abs", "stress_p95_abs", "stress_p90_abs", "stress_p80_abs", "stress_p70_abs",
    "baseline_p99_abs", "baseline_p90_abs", "baseline_p80_abs", "baseline_p70_abs",
    "baseline_avg_abs", "stress_avg_abs",
    "stress_multiplier", "stress_pct_above_threshold",
]

# Remove columns that aren't in the DataFrame
summary_cols_available = [col for col in summary_cols if col in stress_peak.columns]

(
    stress_peak[summary_cols_available]
    .sort_values(["tier", "stress_peak_abs"], ascending=[True, False])
    .reset_index(drop=True)
).to_csv("stress_peak_summary.csv")


# %% [markdown]
# ## 7. Charts: Stress vs Baseline Price Impact — Tier Comparison
#
# Four visualizations answering:
# **"What price impact is observed during high-stress periods, how does it compare
# to baseline, and how does this differ between High, Medium, and Low tier tokens?"**
#
# Can be re-run independently as long as the four CSVs from sections 3–6 exist.

# %%
import matplotlib.patches as mpatches
import matplotlib.dates as mdates

# Load from pre-saved CSVs
_sp = pd.read_csv("stress_peak_summary.csv", index_col=0)
_ds = pd.read_csv("daily_stress_data.csv",   index_col=0)

TIER_ORDER  = ["High", "Medium", "Low"]
TIER_COLORS = {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#1f77b4"}
THRESHOLD   = 0.25

for _col in _sp.columns:
    if _col not in {"tier", "pair_label", "base_asset", "counter_asset", "stress_peak_date"}:
        _sp[_col] = pd.to_numeric(_sp[_col], errors="coerce")

_ds["date"] = pd.to_datetime(_ds["date"])
for _col in ["p99_abs_price_impact", "peak_abs_price_impact"]:
    _ds[_col] = pd.to_numeric(_ds[_col], errors="coerce")

# %% [markdown]
# ### Chart 1: Distribution of stress peak vs baseline P99, by tier
#
# Each box summarises the spread of price impact values across whitelisted pairs.
# Solid fill = stress peak during Feb 3–7; hatched = baseline P99 (Dec 8 – Jan 11).
# Whiskers cover the 10th–90th percentile; dots are outlier pairs.

# %%
fig, ax = plt.subplots(figsize=(10, 6), dpi=180, constrained_layout=True)

positions_stress   = [1, 4, 7]
positions_baseline = [2, 5, 8]

def _box_and_label(ax, vals, pos, facecolor, alpha, hatch="", median_color="white", pair_labels=None, tier=None, which="stress"):
    # Compute outliers based on 10th–90th percentiles
    q10 = np.percentile(vals, 10) if len(vals) > 0 else np.nan
    q90 = np.percentile(vals, 90) if len(vals) > 0 else np.nan
    # Indices of outliers
    outlier_idx = []
    outlier_vals = []
    if len(vals) > 0:
        indices = np.arange(len(vals))
        outlier_idx = indices[(vals < q10) | (vals > q90)]
        outlier_vals = vals[(vals < q10) | (vals > q90)]

    # Draw boxplot
    bp = ax.boxplot(
        vals, positions=[pos], widths=0.7,
        patch_artist=True, notch=False, whis=(10, 90),
        boxprops    =dict(facecolor=facecolor, alpha=alpha, hatch=hatch),
        medianprops =dict(color=median_color, linewidth=2.5),
        whiskerprops=dict(color=facecolor, linewidth=1.5),
        capprops    =dict(color=facecolor, linewidth=1.5),
        flierprops  =dict(marker=".", color=facecolor, alpha=0.6, markersize=5),
    )

    # Label outlier points
    if pair_labels is not None and len(outlier_idx) > 0:
        outlier_labels = np.array(pair_labels)[outlier_idx]
        for x, y, label in zip(np.full_like(outlier_vals, pos, dtype=float), outlier_vals, outlier_labels):
            # Slight vertical offset if more than one with the same y
            ax.annotate(
                label, 
                (x, y),
                xytext=(6, 0), textcoords="offset points",
                fontsize=7 if which=="stress" else 7, color="black", 
                va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.7)
            )

for i, tier in enumerate(TIER_ORDER):
    td    = _sp[_sp["tier"] == tier]
    color = TIER_COLORS[tier]
    s_vals = td["stress_p70_abs"].dropna() * 100
    b_vals = td["baseline_p70_abs"].dropna() * 100
    stress_labels = td.loc[td["stress_p70_abs"].notna(), "pair_label"]
    baseline_labels = td.loc[td["baseline_p70_abs"].notna(), "pair_label"]
    _box_and_label(ax, s_vals.values, positions_stress[i],   color, 0.85, pair_labels=stress_labels.values, tier=tier, which="stress")
    _box_and_label(ax, b_vals.values, positions_baseline[i], color, 0.35, hatch="//", median_color=color, pair_labels=baseline_labels.values, tier=tier, which="baseline")

ax.axhline(THRESHOLD * 100, color="black", linestyle="--", linewidth=1.5)
tick_centers = [(a + b) / 2 for a, b in zip(positions_stress, positions_baseline)]
ax.set_xticks(tick_centers)
ax.set_xticklabels(TIER_ORDER, fontsize=12, fontweight="bold")
ax.set_ylabel("70% Percentile Price Impact")
ax.set_title(
    "Price Impact Distribution: Stress vs Baseline P70 PER PAIR — By Tier\n"
    "Stress: Feb 3–7, 2026  |  Baseline: Dec 8, 2025 – Jan 11, 2026\n"
    "Box = IQR  |  Whiskers = 10th–90th pct  |  Dots = outlier pairs with pair label",
    fontweight="bold", fontsize=11,
)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f}%"))
ax.spines[["top", "right"]].set_visible(False)
stress_patch   = mpatches.Patch(color="gray", alpha=0.8,  label="Stress peak (Feb 3–7)")
baseline_patch = mpatches.Patch(color="gray", alpha=0.35, hatch="//", label="Baseline P99 (Dec 8 – Jan 11)")
thresh_line    = plt.Line2D([0], [0], color="black", linestyle="--", label="25% current threshold")
ax.legend(handles=[stress_patch, baseline_patch, thresh_line], fontsize=9, loc="upper right")
plt.savefig("chart1_tier_stress_vs_baseline_dist.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Chart 2: Per-pair peak stress price impact, all tiers
#
# Horizontal bars sorted by tier then by peak impact ascending (worst at top per tier).
# Black tick marks show the baseline P99 for that pair (where available).
# Dashed line = current 25% production threshold.

# %%
_plot.columns

# %%
from plotnine import (
    ggplot, aes, geom_bar, geom_point, geom_vline, scale_fill_manual,
    theme_minimal, theme, element_text, element_blank, xlab, ylab, ggtitle
)
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

# Prepare data for all plots:
_tier_rank = {t: i for i, t in enumerate(TIER_ORDER)}
_plot = (
    _sp
    .assign(_rank=_sp["tier"].map(_tier_rank))
    .sort_values(["_rank", "stress_peak_abs"], ascending=[True, True])
    .reset_index(drop=True)
)
_plot["y_label"] = "[" + _plot["tier"].str[0] + "] " + _plot["pair_label"]

# Chart 1: Per-pair stress_peak_abs bar, with baseline_p99_abs as a tick on bar
data1 = _plot.copy()
data1["stress_peak_abs_percent"] = data1["stress_peak_abs"] * 100
data1["baseline_p99_abs_percent"] = data1["baseline_p99_abs"] * 100

# Chart 2: Per-pair stress_p99_abs bar, with baseline_p90_abs as a tick
data2 = _plot.copy()
data2["stress_p99_abs_percent"] = data2["stress_p99_abs"] * 100
data2["baseline_p90_abs_percent"] = data2["baseline_p90_abs"] * 100

# Chart 3: Per-pair stress_p95_abs bar, with baseline_p80_abs as a tick
data3 = _plot.copy()
data3["stress_p95_abs_percent"] = data3["stress_p95_abs"] * 100
data3["baseline_p80_abs_percent"] = data3["baseline_p80_abs"] * 100

tier_palette = {t: TIER_COLORS[t] for t in TIER_ORDER}

# Figure layout for 3 horizontal subplots using matplotlib + plotnine
n = len(_plot)
fig = plt.figure(figsize=(18, max(8, n * 0.22)), dpi=150)
gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1], wspace=0.20)

plots = [
    # 1. PEAK bar + baseline P99 tick
    ggplot(data1, aes(y="y_label", x="stress_peak_abs_percent", fill="tier")) +
        geom_bar(stat="identity", width=0.7, alpha=0.82, show_legend=True) +
        geom_point(
            data=data1[data1["baseline_p99_abs"].notna()],
            mapping=aes(x="baseline_p99_abs_percent", y="y_label"),
            color="black", shape="|", size=5
        ) +
        geom_vline(xintercept=THRESHOLD * 100, linetype="dashed", color="black") +
        scale_fill_manual(values=tier_palette) +
        xlab("ABS Price Impact (%)") + ylab(None) +
        ggtitle(
            "Peak ABS Price Impact (Stress Window)\nBaseline P99 as black tick"
        ) +
        theme_minimal() +
        theme(
            legend_position='bottom',
            axis_text_y=element_text(size=7),
            figure_size=(6, max(8, n * 0.22)),
            plot_title=element_text(weight="bold"),
        ),
    # 2. stress_p99_abs bar + baseline_p90_abs as tick
    ggplot(data2, aes(y="y_label", x="stress_p99_abs_percent", fill="tier")) +
        geom_bar(stat="identity", width=0.7, alpha=0.82, show_legend=False) +
        geom_point(
            data=data2[data2["baseline_p90_abs"].notna()],
            mapping=aes(x="baseline_p90_abs_percent", y="y_label"),
            color="black", shape="|", size=5
        ) +
        geom_vline(xintercept=THRESHOLD * 100, linetype="dashed", color="black") +
        scale_fill_manual(values=tier_palette) +
        xlab("ABS Price Impact (%)") + ylab(None) +
        ggtitle(
            "99th Percentile ABS Price Impact (Stress)\nBaseline P90 as black tick"
        ) +
        theme_minimal() +
        theme(
            legend_position='none',
            axis_text_y=element_blank(),
            figure_size=(6, max(8, n * 0.22)),
            plot_title=element_text(weight="bold"),
        ),
    # 3. stress_p95_abs bar + baseline_p80_abs as tick
    ggplot(data3, aes(y="y_label", x="stress_p95_abs_percent", fill="tier")) +
        geom_bar(stat="identity", width=0.7, alpha=0.82, show_legend=False) +
        geom_point(
            data=data3[data3["baseline_p80_abs"].notna()],
            mapping=aes(x="baseline_p80_abs_percent", y="y_label"),
            color="black", shape="|", size=5
        ) +
        geom_vline(xintercept=THRESHOLD * 100, linetype="dashed", color="black") +
        scale_fill_manual(values=tier_palette) +
        xlab("ABS Price Impact (%)") + ylab(None) +
        ggtitle(
            "95th Percentile ABS Price Impact (Stress)\nBaseline P80 as black tick"
        ) +
        theme_minimal() +
        theme(
            legend_position='none',
            axis_text_y=element_blank(),
            figure_size=(6, max(8, n * 0.22)),
            plot_title=element_text(weight="bold"),
        )
]

for i, p in enumerate(plots):
    ax = fig.add_subplot(gs[0, i])
    # p._draw_using_figure(fig, [ax])

plt.suptitle(
    "Per-Pair Price Impact During Stress Window (Feb 3–7, 2026)\n"
    "[H]igh | [M]edium | [L]ow Tiers   |   Dashed line = 25% threshold   |   Black tick = Baseline Quantile",
    fontsize=16, fontweight="bold", y=1.03
)
plt.tight_layout()
plt.savefig("chart2_per_pair_stress_plotnine.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Chart 3: Stress multiplier by tier
#
# `stress_multiplier = stress_peak / baseline_P99`.
# Values > 1× mean the stress peak exceeded the 99th-percentile of normal activity.
# Log scale used because the range spans several orders of magnitude.
# Strip shows individual pairs; shaded bar = IQR; horizontal line = median.

# %%
_mult = _sp[_sp["stress_multiplier"].notna() & (_sp["stress_multiplier"] > 0)].copy()

fig, ax = plt.subplots(figsize=(8, 5), dpi=150, constrained_layout=True)
rng = np.random.default_rng(42)

for i, tier in enumerate(TIER_ORDER):
    td    = _mult[_mult["tier"] == tier]["stress_multiplier"]
    color = TIER_COLORS[tier]
    if len(td) < 2:
        continue
    q25, med, q75 = np.percentile(td, [25, 50, 75])
    ax.fill_betweenx([q25, q75], i - 0.3, i + 0.3, color=color, alpha=0.25, zorder=1)
    ax.hlines(med, i - 0.3, i + 0.3, color=color, linewidth=2.5, zorder=2)
    jitter = rng.uniform(-0.22, 0.22, len(td))
    ax.scatter(np.full(len(td), i) + jitter, td,
               color=color, alpha=0.75, s=35, zorder=3, edgecolors="none")

ax.axhline(1.0, color="black", linestyle="--", linewidth=1.5, label="1× (stress = baseline P99)")
ax.set_yscale("log")
ax.set_xticks(range(len(TIER_ORDER)))
ax.set_xticklabels(TIER_ORDER, fontsize=12, fontweight="bold")
ax.set_ylabel("Stress multiplier  (log scale)")
ax.set_title(
    "Stress Multiplier by Tier: stress peak ÷ baseline P99\n"
    "Stress: Feb 3–7, 2026  |  Baseline: Dec 8, 2025 – Jan 11, 2026",
    fontweight="bold", fontsize=11,
)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=9)
plt.savefig("chart3_stress_multiplier_by_tier.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Chart 4: Daily evolution of median P99 price impact, by tier
#
# Shows how the stress built up and dissipated across the Feb 3–7 window.
# Each point is the median P99 across all whitelisted pairs in that tier for that day.

# %%
_ds

# %%
import matplotlib.dates as mdates

# For each tier, boxplot price impact distribution per day (not just mean)
fig, ax = plt.subplots(figsize=(11, 6), dpi=180, constrained_layout=True)

# Prepare data for boxplot: for each date, for each tier, get list of price impacts
dates_sorted = sorted(_ds["date"].unique())
date_labels = [pd.to_datetime(dt).strftime("%b %d") for dt in dates_sorted]

positions = {}
outlier_annotations = []
for i, tier in enumerate(TIER_ORDER):
    # For each date, grab impacts for this tier, order days, prepare for boxplotting and annotation
    data = []
    date_pos = []
    datum_indices = []  # hold DataFrame indices for outlier mapping
    for j, date in enumerate(dates_sorted):
        subset = _ds[( _ds["date"] == date) & (_ds["tier"] == tier)].reset_index()
        datum = subset["avg_abs_price_impact"] * 100
        if len(datum) > 0:
            data.append(datum)
            date_pos.append(j + i*(0.18) - 0.18)
            datum_indices.append(subset)
        else:
            datum_indices.append(None)
    if data:
        bp = ax.boxplot(
            data,
            positions=date_pos,
            widths=0.15,
            patch_artist=True,
            boxprops=dict(facecolor=TIER_COLORS[tier], color=TIER_COLORS[tier], alpha=0.36),
            medianprops=dict(color=TIER_COLORS[tier], linewidth=2),
            whiskerprops=dict(color=TIER_COLORS[tier], alpha=0.65),
            flierprops=dict(markerfacecolor=TIER_COLORS[tier], marker='o', alpha=0.3, markersize=4),
            capprops=dict(color=TIER_COLORS[tier], alpha=0.65),
            showfliers=True,
        )
        positions[tier] = date_pos
        # --- Annotate outlier points with pair_label ---
        # bp["fliers"] is a list of Line2D, one per box
        for box_num, flier in enumerate(bp["fliers"]):
            # Sometimes a date may have no outlier (empty array)
            outlier_yval = flier.get_ydata()
            outlier_xval = flier.get_xdata()
            if len(outlier_yval) == 0:
                continue
            subset = datum_indices[box_num]
            if subset is None:
                continue
            data_this_box = data[box_num]
            # Outlier definition: default is 1.5*IQR, compute it explicitly
            q1 = np.percentile(data_this_box, 25)
            q3 = np.percentile(data_this_box, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (data_this_box < lower) | (data_this_box > upper)
            # For each outlier, fetch pair_label and annotate
            outlier_indices = np.where(outlier_mask)[0]
            for ox, oy in zip(outlier_xval, outlier_yval):
                # Find which value this is in the data, to get the label
                idxes = (np.abs(data_this_box.values - oy) < 1e-8).nonzero()[0]
                # Handle possible duplicates (multiple pairs at same value)
                for idx in idxes:
                    if idx in outlier_indices:
                        pair_label = subset.iloc[idx]["pair_label"] if "pair_label" in subset.columns else ""
                        # Avoid overlapping labels: apply vertical nudge
                        nudge = (outlier_xval == ox).sum() * 0.02  # basic separation if needed
                        ax.annotate(
                            f"{pair_label}",
                            xy=(ox, oy),
                            xycoords='data',
                            xytext=(3, 3+nudge),
                            textcoords='offset points',
                            fontsize=7,
                            fontweight='bold',
                            color=TIER_COLORS[tier],
                            bbox=dict(boxstyle="round,pad=0.15", fc="#ffffffdd", ec=TIER_COLORS[tier], lw=0.3),
                            zorder=11,
                        )

# Draw threshold line
ax.axhline(THRESHOLD * 100, color="black", linestyle="--", linewidth=1.5, label="25% threshold")

# Custom x-ticks: group ticks in each cluster in the middle of the cluster for each date
xticks = [i for i in range(len(dates_sorted))]
ax.set_xticks(xticks)
ax.set_xticklabels(date_labels, fontsize=12, fontweight="bold")

ax.set_ylabel("ABS Price Impact across pairs (%)")
ax.set_title(
    "Daily ABS Price Impact by Tier (Boxplot) — Stress Window Feb 3–7, 2026",
    fontweight="bold", fontsize=11,
)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f}%"))
ax.spines[["top", "right"]].set_visible(False)

# Custom legend
legend_patches = [plt.Line2D([0], [0], color=TIER_COLORS[tier], lw=8, label=tier) for tier in TIER_ORDER]
legend_patches.append(plt.Line2D([0], [0], color="black", linestyle="--", lw=2, label="25% threshold"))
ax.legend(handles=legend_patches, fontsize=9)

# plt.savefig("chart4_daily_tier_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
