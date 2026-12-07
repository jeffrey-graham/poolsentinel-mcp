/**
 * Core Autonomous Grounded Agent Engine for PoolSentinel MCP.
 * Implements 6 grounded Solana + CoinGecko agent tools with cryptographic SHA-256 provenance:
 *   1. screenSolanaToken       — Full due-diligence memo + ML 24h crash score + RPC authority check
 *   2. evaluateSwapFirewall    — Pre-trade quote check + AMM slippage + spam-TVL firewall (ALLOW|CAP_SIZE|QUARANTINE|HARD_BLOCK)
 *   3. scoutNewSolanaPools     — Autonomous new-pool & megafilter screener dropping active-authority & spam traps
 *   4. auditSolanaWallet       — Live Solana Mainnet RPC SPL/Token-2022 treasury policy audit + rebalance draft
 *   5. simulateGuardedSolanaTx — Live Solana RPC $0-spend guardrail Memo transaction simulation
 *   6. explainMarketMove       — Grounded "Why did it move?" dossier linking every figure to CoinGecko provenance
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { CoinGeckoClient } from "./coingecko.mjs";
import { evaluateFirewallPolicy, extractPoolFeatures, predictEnsemble } from "./inference.mjs";
import {
  fetchWalletHoldingsOnChain,
  inspectMintOnChain,
  isValidSolanaPubkey,
  simulateGuardrailMemoTx,
} from "./solana_rpc.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");

const KNOWN_SOL_MINTS = {
  SOL: "So11111111111111111111111111111111111111112",
  WSOL: "So11111111111111111111111111111111111111112",
  USDC: "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
  USDT: "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
  JUP: "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN",
  JITOSOL: "J1toso1uCk3RLmjorhTtrVwY9HJ7X8V9yYac6Y7kGCPn",
  BONK: "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",
  PYTH: "HZ1JovNiVvGrGNiiYvEozEVgZ58xaU3RKwX8eACQBCt3",
  WIF: "EKpQGSJtjMFqKZ9KQanSqYXRcF8fBopzLHYxdM65zcjm",
  RAY: "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R",
  MSOL: "mSoLzYCxHdYgdzU16g5QSh3i5K3z3KZK7ytfqcJm7So",
};

const STABLECOIN_MINTS = new Set([
  "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v", // USDC
  "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB", // USDT
  "2b1kV6DkPAnxd5ixfnxCpjxmKwqjjaYmCZfHsFu24GXo", // PYUSD
  "USDSwr9ApdHk5bvJKMjzff41FfuX8bSxdKcR81vTwcA",  // USDS
]);

function fmtUsd(v) {
  const n = Number(v || 0);
  if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `$${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `$${(n / 1e3).toFixed(1)}K`;
  if (n >= 1) return `$${n.toFixed(2)}`;
  return `$${n.toPrecision(4)}`;
}

export class PoolSentinelEngine {
  constructor(options = {}) {
    this.cg = options.cgClient || new CoinGeckoClient(options.apiKey);
    const modelPath = options.modelPath || path.join(ROOT_DIR, "model", "poolsentinel_ensemble_v1.json");
    const snapshotPath = options.snapshotPath || path.join(ROOT_DIR, "data", "enriched_pools.json");
    const ohlcvPath = options.ohlcvPath || path.join(ROOT_DIR, "data", "pool_ohlcv_hourly.json");

    this.model = JSON.parse(fs.readFileSync(modelPath, "utf8"));
    this.snapshot = JSON.parse(fs.readFileSync(snapshotPath, "utf8"));
    this.ohlcvMap = fs.existsSync(ohlcvPath) ? JSON.parse(fs.readFileSync(ohlcvPath, "utf8")) : {};
    this.pools = this.snapshot.pools || [];
    this.refPrices = this.snapshot.ref_prices || {};
  }

  getModelMetadata() {
    return {
      model_version: this.model.model_version,
      trained_at_utc: this.model.trained_at_utc,
      feature_names: this.model.feature_names,
      metrics: this.model.metrics,
      feature_importance: this.model.feature_importance.slice(0, 10),
      snapshot_summary: this.snapshot.summary,
    };
  }

  findPoolInSnapshot(query) {
    if (!query) return this.pools[0] || null;
    const q = String(query).trim();
    const qLower = q.toLowerCase();
    const mappedMint = KNOWN_SOL_MINTS[q.toUpperCase()];

    // 1. Exact pool_address or base_mint match (prefer highest-volume pool if multiple)
    const exact = this.pools
      .filter(
        (p) =>
          p.pool_address === q ||
          p.base_mint === q ||
          (mappedMint && p.base_mint === mappedMint)
      )
      .sort((a, b) => Number(b.volume_usd?.h24 || 0) - Number(a.volume_usd?.h24 || 0));
    if (exact.length) return exact[0];

    // 2. Exact base_symbol match
    const symMatch = this.pools
      .filter((p) => (p.base_symbol || "").toLowerCase() === qLower)
      .sort((a, b) => Number(b.volume_usd?.h24 || 0) - Number(a.volume_usd?.h24 || 0));
    if (symMatch.length) return symMatch[0];

    // 3. Substring match on pool name or symbol
    const partial = this.pools
      .filter(
        (p) =>
          (p.name || "").toLowerCase().includes(qLower) ||
          (p.base_symbol || "").toLowerCase().includes(qLower)
      )
      .sort((a, b) => Number(b.volume_usd?.h24 || 0) - Number(a.volume_usd?.h24 || 0));
    return partial[0] || null;
  }

  async resolvePoolLiveOrSnapshot(query, { preferLive = true } = {}) {
    const provenance = [];
    const snapped = this.findPoolInSnapshot(query);
    const mintCandidate =
      KNOWN_SOL_MINTS[String(query || "").trim().toUpperCase()] ||
      (isValidSolanaPubkey(String(query || "").trim()) ? String(query).trim() : snapped?.base_mint || null);

    // If user supplied a live CoinGecko key AND an explicit mint not in snapshot (or preferLive forced with live key)
    if (preferLive && this.cg.hasLiveKey() && mintCandidate && !snapped) {
      try {
        const poolsRes = await this.cg.fetchSolanaTokenPools(mintCandidate);
        provenance.push(poolsRes.provenance);
        const topItem = (poolsRes.data?.data || [])[0];
        if (topItem) {
          const attrs = topItem.attributes || {};
          const [tiRes, thRes, ohRes, rpcInfo] = await Promise.all([
            this.cg.fetchSolanaTokenInfo(mintCandidate).catch(() => null),
            this.cg.fetchSolanaTopHolders(mintCandidate).catch(() => null),
            this.cg.fetchPoolOhlcvHour(attrs.address, 72).catch(() => null),
            inspectMintOnChain(mintCandidate).catch(() => null),
          ]);
          if (tiRes?.provenance) provenance.push(tiRes.provenance);
          if (thRes?.provenance) provenance.push(thRes.provenance);
          if (ohRes?.provenance) provenance.push(ohRes.provenance);
          if (rpcInfo?.provenance) provenance.push(rpcInfo.provenance);

          const holders = thRes?.data?.data?.attributes?.holders || [];
          const nonLp = holders
            .filter((h) => String(h.label || "").toUpperCase() !== "LP")
            .map((h) => Number(h.percentage || 0));
          const liveBars = (ohRes?.data?.data?.attributes?.ohlcv_list || [])
            .map((r) => r.slice(0, 6).map(Number))
            .sort((a, b) => a[0] - b[0]);

          const ta = tiRes?.data?.data?.attributes || {};
          const pool = {
            pool_address: attrs.address,
            name: attrs.name || mintCandidate.slice(0, 8),
            dex_id: topItem.relationships?.dex?.data?.id || "solana-dex",
            dex_name: topItem.relationships?.dex?.data?.id || "Solana DEX",
            base_mint: mintCandidate,
            base_symbol: ta.symbol || (attrs.name || "").split("/")[0].trim(),
            coingecko_coin_id: ta.coingecko_coin_id || null,
            pool_created_at: attrs.pool_created_at || null,
            base_token_price_usd: Number(attrs.base_token_price_usd || 0),
            fdv_usd: Number(attrs.fdv_usd || 0),
            market_cap_usd: Number(attrs.market_cap_usd || 0),
            reserve_in_usd: Number(attrs.reserve_in_usd || 0),
            price_change_percentage: Object.fromEntries(
              Object.entries(attrs.price_change_percentage || {}).map(([k, v]) => [k, Number(v || 0)])
            ),
            volume_usd: Object.fromEntries(
              Object.entries(attrs.volume_usd || {}).map(([k, v]) => [k, Number(v || 0)])
            ),
            transactions: attrs.transactions || {},
            token_info: {
              gt_score: Number(ta.gt_score || 0),
              coingecko_coin_id: ta.coingecko_coin_id || null,
              has_website: Boolean(ta.websites?.length),
              has_twitter: Boolean(ta.twitter_handle),
            },
            top_holders: {
              n_holders_listed: holders.length,
              top1_non_lp_pct: nonLp[0] || 0,
              top5_non_lp_pct: nonLp.slice(0, 5).reduce((a, b) => a + b, 0),
              top10_non_lp_pct: nonLp.slice(0, 10).reduce((a, b) => a + b, 0),
              hhi_non_lp: nonLp.slice(0, 20).reduce((a, b) => a + Math.pow(b / 100, 2), 0),
            },
            solana_rpc: rpcInfo || {},
            trade_stats: {},
          };
          return { pool, bars: liveBars, mode: "live_coingecko_and_rpc", provenance };
        }
      } catch {
        // Fall through cleanly to snapshot + live RPC enrichment
      }
    }

    if (!snapped) {
      throw new Error(
        `Token/pool '${query}' not found in verified CoinGecko snapshot (${this.pools.length} pools). Pass COINGECKO_API_KEY for live lookup of arbitrary Solana mints.`
      );
    }

    provenance.push({
      source: "CoinGecko Analyst API (verified snapshot)",
      attribution: "Data by CoinGecko",
      fetched_at_utc: this.snapshot.summary.fetched_at_utc,
      solana_rpc_slot: this.snapshot.summary.solana_rpc_slot,
      pool_digest_sha256: snapped.source_digest || null,
      token_info_digest_sha256: snapped.token_info?.digest || null,
      top_holders_digest_sha256: snapped.top_holders?.digest || null,
      ohlcv_digest_sha256: snapped.ohlcv_digest || null,
    });

    return {
      pool: snapped,
      bars: this.ohlcvMap[snapped.pool_address] || null,
      mode: "verified_coingecko_analyst_snapshot",
      provenance,
    };
  }

  scorePool(pool, bars = null, policyOptions = {}) {
    const features = extractPoolFeatures(pool, bars);
    const ml = predictEnsemble(this.model, features);
    const firewall = evaluateFirewallPolicy(pool, ml, policyOptions);
    return { features, ml, firewall };
  }

  // Tool 1: Token Due-Diligence Agent
  async screenSolanaToken(query, { liveRpcRefresh = false } = {}) {
    const resolved = await this.resolvePoolLiveOrSnapshot(query);
    const pool = { ...resolved.pool };
    const provenance = [...resolved.provenance];

    if (liveRpcRefresh && isValidSolanaPubkey(pool.base_mint)) {
      try {
        const liveRpc = await inspectMintOnChain(pool.base_mint, "mainnet");
        pool.solana_rpc = liveRpc;
        provenance.push(liveRpc.provenance);
      } catch {
        // Keep snapshot RPC verification
      }
    }

    const { ml, firewall } = this.scorePool(pool, resolved.bars, { tradeSizeUsd: 2500 });
    const th = pool.top_holders || {};
    const rpc = pool.solana_rpc || {};
    const ts = pool.trade_stats || {};
    const pc = pool.price_change_percentage || {};

    const memoLines = [
      `# PoolSentinel Due-Diligence Memo: ${pool.base_symbol} (${pool.name})`,
      `**Verdict:** \`${firewall.verdict}\` | **Risk Score:** \`${firewall.risk_score_0_100}/100\` | **ML 24h Crash Prob:** \`${(ml.crash_prob_24h * 100).toFixed(1)}%\` (LGBM ${(ml.components.lgbm * 100).toFixed(1)}%, Neural MLP ${(ml.components.neural_mlp * 100).toFixed(1)}%, Linear ${(ml.components.linear * 100).toFixed(1)}%)`,
      ``,
      `## Grounded Market & On-Chain Telemetry (Data by CoinGecko + Solana Mainnet RPC)`,
      `- **Mint:** \`${pool.base_mint}\` | **Pool:** \`${pool.pool_address}\` (${pool.dex_name})`,
      `- **Spot Price:** ${fmtUsd(pool.base_token_price_usd)} (1h: ${Number(pc.h1 || 0).toFixed(2)}%, 6h: ${Number(pc.h6 || 0).toFixed(2)}%, 24h: ${Number(pc.h24 || 0).toFixed(2)}%)`,
      `- **Liquidity & Volume:** Reserve ${fmtUsd(pool.reserve_in_usd)} | 24h Vol ${fmtUsd(pool.volume_usd?.h24)} | FDV ${fmtUsd(pool.fdv_usd)} | Max Safe Swap (2% impact cap): **${fmtUsd(firewall.max_safe_trade_usd)}**`,
      `- **Solana On-Chain Authorities (${rpc.token_program || "SPL"}):** mintAuthority=\`${rpc.mint_authority_active ? "ACTIVE (" + rpc.mint_authority + ")" : "REVOKED"}\`, freezeAuthority=\`${rpc.freeze_authority_active ? "ACTIVE (" + rpc.freeze_authority + ")" : "REVOKED"}\``,
      `- **Holder Concentration (CoinGecko Top Holders):** Top-1 Non-LP \`${Number(th.top1_non_lp_pct || 0).toFixed(2)}%\` | Top-10 Non-LP \`${Number(th.top10_non_lp_pct || 0).toFixed(2)}%\` | HHI \`${Number(th.hhi_non_lp || 0).toFixed(4)}\``,
      ts.n_trades
        ? `- **Trade Tape Forensics (${ts.n_trades} tx):** Unique wallets \`${ts.unique_wallets}\` (${(ts.wallet_diversity_ratio * 100).toFixed(1)}% diversity), Top wallet share \`${(ts.top_wallet_trade_share * 100).toFixed(1)}%\`, Buy vol share \`${(ts.buy_vol_share * 100).toFixed(1)}%\``
        : `- **Trade Tape Forensics:** Derived from CoinGecko pool transaction counters`,
      ``,
      `## Risk Findings`,
      ...(firewall.hard_blocks.length ? firewall.hard_blocks.map((b) => `- **HARD BLOCK:** ${b}`) : ["- No hard-block invariants triggered."]),
      ...(firewall.warnings.length ? firewall.warnings.map((w) => `- **WARNING:** ${w}`) : ["- No secondary policy warnings triggered."]),
      ``,
      `## Cryptographic Provenance`,
      `- Mode: \`${resolved.mode}\` | Snapshot/RPC Slot: \`${this.snapshot.summary.solana_rpc_slot}\` | Pool SHA-256: \`${String(pool.source_digest || "live").slice(0, 16)}...\``,
    ];

    return {
      tool: "screen_solana_token",
      mode: resolved.mode,
      token: {
        symbol: pool.base_symbol,
        name: pool.name,
        mint: pool.base_mint,
        pool_address: pool.pool_address,
        dex: pool.dex_name,
        coingecko_coin_id: pool.coingecko_coin_id || pool.token_info?.coingecko_coin_id || null,
        price_usd: pool.base_token_price_usd,
        reserve_usd: pool.reserve_in_usd,
        volume_24h_usd: pool.volume_usd?.h24 || 0,
        fdv_usd: pool.fdv_usd,
        price_change_pct: pc,
      },
      solana_rpc: rpc,
      top_holders: th,
      trade_stats: ts,
      ml_prediction: ml,
      firewall,
      memo_markdown: memoLines.join("\n"),
      provenance,
    };
  }

  // Tool 2: Pre-Trade Swap Firewall
  async evaluateSwapFirewall({
    mintOrPool,
    tradeSizeUsd = 2500,
    quotedPriceUsd = null,
    maxSlippagePct = 2.0,
    maxQuoteGapPct = 3.0,
  }) {
    const resolved = await this.resolvePoolLiveOrSnapshot(mintOrPool);
    const { ml, firewall } = this.scorePool(resolved.pool, resolved.bars, {
      tradeSizeUsd,
      quotedPriceUsd,
      maxSlippagePct,
      maxQuoteGapPct,
    });

    const recommendedAction =
      firewall.verdict === "ALLOW"
        ? `PROCEED: Execute $${Number(tradeSizeUsd).toLocaleString()} swap on ${resolved.pool.dex_name} with <= ${maxSlippagePct}% slippage guard.`
        : firewall.verdict === "CAP_SIZE"
          ? `REDUCE SIZE: Split or cap swap to <= $${firewall.max_safe_trade_usd.toLocaleString()} (requested $${Number(tradeSizeUsd).toLocaleString()} implies ${firewall.est_price_impact_pct}% AMM impact).`
          : firewall.verdict === "QUARANTINE"
            ? `HOLD FOR MANUAL REVIEW: Elevated hazard (${(ml.crash_prob_24h * 100).toFixed(1)}% ML 24h crash prob or authority/wash anomaly). Max experimental cap $${firewall.max_safe_trade_usd.toLocaleString()}.`
            : `BLOCK EXECUTION: Do NOT sign swap. Hard safety invariant breached (${firewall.hard_blocks[0] || "extreme ML crash risk"}).`;

    return {
      tool: "evaluate_swap_firewall",
      mode: resolved.mode,
      input: { mintOrPool, tradeSizeUsd, quotedPriceUsd, maxSlippagePct, maxQuoteGapPct },
      pool_snapshot: {
        name: resolved.pool.name,
        pool_address: resolved.pool.pool_address,
        base_mint: resolved.pool.base_mint,
        dex: resolved.pool.dex_name,
        coingecko_onchain_price_usd: resolved.pool.base_token_price_usd,
        coingecko_cex_price_usd: resolved.pool.cex_reference?.current_price || null,
        reserve_usd: resolved.pool.reserve_in_usd,
        volume_24h_usd: resolved.pool.volume_usd?.h24 || 0,
      },
      ml_prediction: ml,
      firewall,
      recommended_action: recommendedAction,
      provenance: resolved.provenance,
    };
  }

  // Tool 3: Autonomous New-Pool & Megafilter Scout
  scoutNewSolanaPools({
    minReserveUsd = 25_000,
    minVolume24hUsd = 10_000,
    maxCrashProb = 0.45,
    blockActiveAuthorities = true,
    limit = 12,
  } = {}) {
    const passed = [];
    const rejected = [];

    for (const pool of this.pools) {
      const bars = this.ohlcvMap[pool.pool_address] || null;
      const { ml, firewall } = this.scorePool(pool, bars, { tradeSizeUsd: 1000 });
      const rpc = pool.solana_rpc || {};
      const reasons = [];

      if (firewall.is_phantom_spam_tvl) reasons.push("PHANTOM_SPAM_TVL");
      if (Number(pool.reserve_in_usd || 0) < minReserveUsd) reasons.push(`RESERVE<${minReserveUsd}`);
      if (Number(pool.volume_usd?.h24 || 0) < minVolume24hUsd) reasons.push(`VOL24H<${minVolume24hUsd}`);
      if (ml.crash_prob_24h > maxCrashProb) reasons.push(`ML_CRASH_PROB>${(maxCrashProb * 100).toFixed(0)}%`);
      if (blockActiveAuthorities && rpc.freeze_authority_active && !pool.coingecko_coin_id) reasons.push("ACTIVE_FREEZE_AUTH");
      if (blockActiveAuthorities && rpc.mint_authority_active && !pool.coingecko_coin_id) reasons.push("ACTIVE_MINT_AUTH");

      const item = {
        pool_address: pool.pool_address,
        base_mint: pool.base_mint,
        symbol: pool.base_symbol,
        name: pool.name,
        dex: pool.dex_name,
        price_usd: pool.base_token_price_usd,
        reserve_usd: Math.round(pool.reserve_in_usd || 0),
        volume_24h_usd: Math.round(pool.volume_usd?.h24 || 0),
        change_24h_pct: Number(pool.price_change_percentage?.h24 || 0),
        ml_crash_prob_24h: ml.crash_prob_24h,
        verdict: firewall.verdict,
        max_safe_trade_usd: firewall.max_safe_trade_usd,
        top10_non_lp_pct: Number(pool.top_holders?.top10_non_lp_pct || 0),
        mint_authority_active: Boolean(rpc.mint_authority_active),
        freeze_authority_active: Boolean(rpc.freeze_authority_active),
        token_program: rpc.token_program || "SPL-Token",
        cohorts: pool.cohorts || [],
        reject_reasons: reasons,
      };

      if (reasons.length === 0) passed.push(item);
      else rejected.push(item);
    }

    passed.sort((a, b) => a.ml_crash_prob_24h - b.ml_crash_prob_24h || b.volume_24h_usd - a.volume_24h_usd);
    rejected.sort((a, b) => b.ml_crash_prob_24h - a.ml_crash_prob_24h);

    return {
      tool: "scout_new_solana_pools",
      policy: { minReserveUsd, minVolume24hUsd, maxCrashProb, blockActiveAuthorities },
      summary: {
        total_scanned: this.pools.length,
        passed_count: passed.length,
        rejected_count: rejected.length,
        spam_tvl_traps_blocked: rejected.filter((r) => r.reject_reasons.includes("PHANTOM_SPAM_TVL")).length,
        active_authority_blocked: rejected.filter(
          (r) => r.reject_reasons.includes("ACTIVE_MINT_AUTH") || r.reject_reasons.includes("ACTIVE_FREEZE_AUTH")
        ).length,
      },
      approved_opportunities: passed.slice(0, limit),
      top_blocked_hazards: rejected.slice(0, 8),
      provenance: {
        source: "CoinGecko Analyst API (megafilter + trending_pools + new_pools) + Solana Mainnet RPC",
        attribution: "Data by CoinGecko",
        fetched_at_utc: this.snapshot.summary.fetched_at_utc,
        solana_rpc_slot: this.snapshot.summary.solana_rpc_slot,
      },
    };
  }

  // Tool 4: Live Solana Wallet & DAO Treasury Auditor
  async auditSolanaWallet({
    pubkey,
    maxSingleTokenPct = 40.0,
    minStablecoinPct = 20.0,
    network = "mainnet",
  }) {
    const chainData = await fetchWalletHoldingsOnChain(pubkey, network);
    const provenance = [...chainData.provenance];

    // Price SOL + all held SPL/Token-2022 mints from live CoinGecko API (if key set) or verified snapshot
    let solPrice = Number(this.refPrices?.solana?.current_price || 0);
    if (!solPrice) {
      const solPool = this.findPoolInSnapshot("SOL");
      solPrice = Number(solPool?.base_token_price_usd || solPool?.quote_token_price_usd || 100);
    }
    const mintPrices = new Map();
    for (const p of this.pools) {
      if (p.base_mint && p.base_token_price_usd > 0) {
        mintPrices.set(p.base_mint, {
          price: p.base_token_price_usd,
          symbol: p.base_symbol,
          reserve_usd: p.reserve_in_usd || 0,
        });
      }
    }
    mintPrices.set(KNOWN_SOL_MINTS.USDC, { price: 1.0, symbol: "USDC", reserve_usd: 1e8 });
    mintPrices.set(KNOWN_SOL_MINTS.USDT, { price: 1.0, symbol: "USDT", reserve_usd: 1e8 });

    if (this.cg.hasLiveKey()) {
      try {
        const sp = await this.cg.fetchSolUsdPrice();
        if (sp.data?.solana?.usd) solPrice = Number(sp.data.solana.usd);
        provenance.push(sp.provenance);
        const heldMints = chainData.token_holdings.map((h) => h.mint);
        if (heldMints.length) {
          const mp = await this.cg.fetchSimpleSolanaPrices(heldMints);
          const pricesObj = mp.data?.data?.attributes?.token_prices || {};
          for (const [m, px] of Object.entries(pricesObj)) {
            if (Number(px) > 0) {
              const prev = mintPrices.get(m) || { symbol: m.slice(0, 6), reserve_usd: 0 };
              mintPrices.set(m, { ...prev, price: Number(px) });
            }
          }
          if (mp.provenance) provenance.push(mp.provenance);
        }
      } catch {
        // Use verified snapshot prices
      }
    }

    const positions = [
      {
        mint: KNOWN_SOL_MINTS.SOL,
        symbol: "SOL",
        token_program: "Native",
        ui_amount: Number(chainData.sol_balance.toFixed(6)),
        price_usd: solPrice,
        value_usd: Number((chainData.sol_balance * solPrice).toFixed(2)),
        is_stablecoin: false,
      },
    ];

    for (const h of chainData.token_holdings) {
      const info = mintPrices.get(h.mint);
      const px = STABLECOIN_MINTS.has(h.mint) ? 1.0 : Number(info?.price || 0);
      positions.push({
        mint: h.mint,
        symbol: info?.symbol || (STABLECOIN_MINTS.has(h.mint) ? "STABLE" : h.mint.slice(0, 6)),
        token_program: h.token_program,
        ui_amount: Number(h.ui_amount.toFixed(6)),
        price_usd: px,
        value_usd: Number((h.ui_amount * px).toFixed(2)),
        is_stablecoin: STABLECOIN_MINTS.has(h.mint),
      });
    }

    positions.sort((a, b) => b.value_usd - a.value_usd);
    const totalUsd = positions.reduce((a, p) => a + p.value_usd, 0);
    const stableUsd = positions.filter((p) => p.is_stablecoin).reduce((a, p) => a + p.value_usd, 0);
    const stablePct = totalUsd > 0 ? (100.0 * stableUsd) / totalUsd : 0.0;

    const enrichedPositions = positions.map((p) => ({
      ...p,
      weight_pct: totalUsd > 0 ? Number(((100.0 * p.value_usd) / totalUsd).toFixed(2)) : 0,
    }));

    const breaches = [];
    const rebalanceActions = [];
    if (totalUsd > 0 && stablePct < minStablecoinPct) {
      const needed = Math.round(((minStablecoinPct - stablePct) / 100.0) * totalUsd);
      breaches.push(`STABLECOIN_RUNWAY_LOW: Stablecoins are ${stablePct.toFixed(1)}% vs policy floor ${minStablecoinPct}%.`);
      rebalanceActions.push(`Draft Squads/multisig rebalance: rotate ~$${needed.toLocaleString()} from overweight non-stable holdings into USDC.`);
    }
    for (const p of enrichedPositions) {
      if (!p.is_stablecoin && p.weight_pct > maxSingleTokenPct) {
        const trimUsd = Math.round(((p.weight_pct - maxSingleTokenPct) / 100.0) * totalUsd);
        breaches.push(`SINGLE_TOKEN_CONCENTRATION: ${p.symbol} is ${p.weight_pct}% vs policy cap ${maxSingleTokenPct}%.`);
        rebalanceActions.push(`Trim ~$${trimUsd.toLocaleString()} of ${p.symbol} (${p.mint}) in size-capped tranches via PoolSentinel firewall.`);
      }
    }

    return {
      tool: "audit_solana_wallet",
      wallet: pubkey,
      network,
      slot: chainData.slot,
      total_value_usd: Number(totalUsd.toFixed(2)),
      stablecoin_pct: Number(stablePct.toFixed(2)),
      policy: { maxSingleTokenPct, minStablecoinPct },
      policy_status: breaches.length ? "ACTION_REQUIRED" : "COMPLIANT",
      breaches,
      rebalance_plan: rebalanceActions,
      positions: enrichedPositions.slice(0, 25),
      provenance,
    };
  }

  // Tool 5: Live Solana Pre-Execution Guardrail Transaction Simulator
  async simulateGuardedSolanaTx({
    mintOrPool,
    tradeSizeUsd = 1000,
    feePayerPubkey = "5tzFkiKscXHK5ZXCGbXZxdw7gTjjD1mBwuoFbhUvuAi9",
    network = "mainnet",
  }) {
    const fw = await this.evaluateSwapFirewall({ mintOrPool, tradeSizeUsd });
    const digestShort = String(fw.provenance?.[0]?.pool_digest_sha256 || fw.provenance?.[0]?.sha256 || "live").slice(0, 12);
    const memoText = `PoolSentinel|v1|${fw.firewall.verdict}|${fw.pool_snapshot.base_mint.slice(0, 8)}|usd=${tradeSizeUsd}|cap=${fw.firewall.max_safe_trade_usd}|p24=${fw.ml_prediction.crash_prob_24h}|cg=${digestShort}`;
    const sim = await simulateGuardrailMemoTx({ feePayerPubkey, memoText, network });
    return {
      tool: "simulate_guarded_solana_tx",
      firewall_verdict: fw.firewall.verdict,
      max_safe_trade_usd: fw.firewall.max_safe_trade_usd,
      ml_crash_prob_24h: fw.ml_prediction.crash_prob_24h,
      solana_simulation: sim,
      provenance: [...fw.provenance, sim.provenance],
    };
  }

  // Tool 6: Grounded "Why Did It Move?" Market Dossier
  async explainMarketMove(query) {
    const resolved = await this.resolvePoolLiveOrSnapshot(query);
    const pool = resolved.pool;
    const { ml, firewall } = this.scorePool(pool, resolved.bars, { tradeSizeUsd: 1000 });
    const pc = pool.price_change_percentage || {};
    const tx24 = pool.transactions?.h24 || {};
    const tx1 = pool.transactions?.h1 || {};
    const buys24 = Number(tx24.buys || 0);
    const sells24 = Number(tx24.sells || 0);
    const buyRatio24 = buys24 + sells24 > 0 ? (100.0 * buys24) / (buys24 + sells24) : 50.0;
    const vol24 = Number(pool.volume_usd?.h24 || 0);
    const vol1 = Number(pool.volume_usd?.h1 || 0);
    const volAccel = vol24 > 0 ? vol1 / (vol24 / 24.0) : 0;

    // Grounded Solana ecosystem context from CoinGecko /coins/markets
    const ecoCoins = Object.values(this.refPrices);
    const ecoSorted = [...ecoCoins].sort((a, b) => b.price_change_24h - a.price_change_24h);
    const solRef = this.refPrices.solana || null;

    const drivers = [];
    if (Math.abs(Number(pc.h24 || 0)) >= 20) {
      drivers.push(
        `Large 24h move (${Number(pc.h24).toFixed(1)}%) with 1h momentum at ${Number(pc.h1 || 0).toFixed(1)}% and 6h at ${Number(pc.h6 || 0).toFixed(1)}%.`
      );
    } else {
      drivers.push(
        `Modest 24h range (${Number(pc.h24 || 0).toFixed(1)}%, 1h: ${Number(pc.h1 || 0).toFixed(1)}%).`
      );
    }
    drivers.push(
      `Order-flow balance: ${buys24.toLocaleString()} buys vs ${sells24.toLocaleString()} sells (${buyRatio24.toFixed(1)}% buy count) on ${fmtUsd(vol24)} 24h volume (1h run-rate ${volAccel.toFixed(2)}x 24h average).`
    );
    if (pool.trade_stats?.n_trades) {
      drivers.push(
        `Recent ${pool.trade_stats.n_trades}-trade tape shows ${pool.trade_stats.unique_wallets} unique wallets (${(pool.trade_stats.wallet_diversity_ratio * 100).toFixed(1)}% diversity) and ${(pool.trade_stats.buy_vol_share * 100).toFixed(1)}% USD buy volume share.`
      );
    }
    if (solRef) {
      drivers.push(
        `Solana ecosystem benchmark: SOL is ${solRef.price_change_24h >= 0 ? "+" : ""}${solRef.price_change_24h.toFixed(2)}% over 24h at ${fmtUsd(solRef.current_price)} (top Solana gainer: ${ecoSorted[0]?.symbol} ${ecoSorted[0]?.price_change_24h?.toFixed(1)}%).`
      );
    }

    return {
      tool: "explain_market_move",
      mode: resolved.mode,
      token: {
        symbol: pool.base_symbol,
        name: pool.name,
        mint: pool.base_mint,
        pool_address: pool.pool_address,
        price_usd: pool.base_token_price_usd,
        price_change_pct: pc,
        volume_24h_usd: vol24,
        reserve_usd: pool.reserve_in_usd,
      },
      order_flow: {
        buys_24h: buys24,
        sells_24h: sells24,
        buy_count_pct: Number(buyRatio24.toFixed(2)),
        buys_1h: Number(tx1.buys || 0),
        sells_1h: Number(tx1.sells || 0),
        hourly_volume_accel_x: Number(volAccel.toFixed(2)),
        trade_stats: pool.trade_stats || {},
      },
      ecosystem_context: {
        sol_price_usd: solRef?.current_price || null,
        sol_change_24h_pct: solRef?.price_change_24h || null,
        top_solana_gainers: ecoSorted.slice(0, 3).map((c) => ({ symbol: c.symbol, change_24h_pct: c.price_change_24h })),
        top_solana_laggards: ecoSorted.slice(-3).reverse().map((c) => ({ symbol: c.symbol, change_24h_pct: c.price_change_24h })),
      },
      ml_forward_risk: ml,
      firewall_verdict: firewall.verdict,
      grounded_drivers: drivers,
      provenance: resolved.provenance,
    };
  }
}
