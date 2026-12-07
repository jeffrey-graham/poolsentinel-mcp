#!/usr/bin/env node
/**
 * Builds compact browser-ready data assets (`docs/data/snapshot.json`, `docs/data/model.json`)
 * and mirrors the zero-dependency `src/inference.mjs` into `docs/inference.mjs`.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { extractPoolFeatures } from "../src/inference.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const docsDir = path.join(ROOT, "docs");
const docsDataDir = path.join(docsDir, "data");
fs.mkdirSync(docsDataDir, { recursive: true });

const enriched = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "enriched_pools.json"), "utf8"));
const ohlcvMap = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "pool_ohlcv_hourly.json"), "utf8"));
const modelRaw = fs.readFileSync(path.join(ROOT, "model", "poolsentinel_ensemble_v1.json"), "utf8");

// Precompute exact 20 causal features from full hourly OHLCV so browser JS achieves 100% identical scores
// without shipping the multi-MB raw OHLCV matrix to GitHub Pages!
const compactPools = (enriched.pools || []).map((p) => {
  const bars = ohlcvMap[p.pool_address] || null;
  const features = extractPoolFeatures(p, bars).map((v) => Number(v.toFixed(6)));
  const spark = Array.isArray(bars) ? bars.slice(-24).map((b) => Number(b[4])) : [];
  return {
    pool_address: p.pool_address,
    name: p.name,
    dex_name: p.dex_name,
    base_mint: p.base_mint,
    base_symbol: p.base_symbol,
    coingecko_coin_id: p.coingecko_coin_id || p.token_info?.coingecko_coin_id || null,
    pool_created_at: p.pool_created_at,
    base_token_price_usd: p.base_token_price_usd,
    fdv_usd: p.fdv_usd,
    reserve_in_usd: p.reserve_in_usd,
    price_change_percentage: p.price_change_percentage,
    volume_usd: p.volume_usd,
    transactions: { h1: p.transactions?.h1 || {}, h24: p.transactions?.h24 || {} },
    cohorts: p.cohorts || [],
    source_digest: p.source_digest || null,
    ohlcv_digest: p.ohlcv_digest || null,
    token_info: p.token_info || {},
    top_holders: {
      n_holders_listed: p.top_holders?.n_holders_listed || 0,
      top1_non_lp_pct: p.top_holders?.top1_non_lp_pct || 0,
      top5_non_lp_pct: p.top_holders?.top5_non_lp_pct || 0,
      top10_non_lp_pct: p.top_holders?.top10_non_lp_pct || 0,
      hhi_non_lp: p.top_holders?.hhi_non_lp || 0,
      digest: p.top_holders?.digest || null,
    },
    solana_rpc: p.solana_rpc || {},
    trade_stats: p.trade_stats || {},
    cex_reference: p.cex_reference || null,
    features,
    sparkline_24h: spark,
  };
});

// Keep top 40 Solana ecosystem reference coins for grounded ecosystem context
const topRef = Object.fromEntries(
  Object.entries(enriched.ref_prices || {})
    .sort((a, b) => Number(b[1].market_cap || 0) - Number(a[1].market_cap || 0))
    .slice(0, 40)
);

const snapshotOut = {
  summary: enriched.summary,
  ref_prices: topRef,
  pools: compactPools,
};

fs.writeFileSync(path.join(docsDataDir, "snapshot.json"), JSON.stringify(snapshotOut));
fs.writeFileSync(path.join(docsDataDir, "model.json"), modelRaw);
fs.copyFileSync(path.join(ROOT, "src", "inference.mjs"), path.join(docsDir, "inference.mjs"));

const snapKb = (fs.statSync(path.join(docsDataDir, "snapshot.json")).size / 1024).toFixed(1);
const modKb = (fs.statSync(path.join(docsDataDir, "model.json")).size / 1024).toFixed(1);
console.log(`Built docs assets: snapshot.json=${snapKb} KB (${compactPools.length} pools), model.json=${modKb} KB, docs/inference.mjs synced.`);
