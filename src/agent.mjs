#!/usr/bin/env node
/**
 * PoolSentinel Autonomous Solana Agent CLI.
 * Zero external npm dependencies. Works immediately on bundled verified CoinGecko Analyst
 * snapshot and automatically upgrades to live CoinGecko API when COINGECKO_API_KEY is set.
 */

import { PoolSentinelEngine } from "./engine.mjs";
import { startHttpServer, startStdioServer } from "./mcp_server.mjs";

function argVal(flag, fallback = null) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && process.argv[idx + 1] ? process.argv[idx + 1] : fallback;
}

async function runDemo(engine) {
  console.log("=== PoolSentinel MCP Autonomous Agent Demo (Data by CoinGecko + Solana RPC) ===\n");
  const meta = engine.getModelMetadata();
  console.log(
    `[ML Ensemble] ${meta.model_version} | Unseen-Pool 5-Fold GroupKFold: ROC-AUC=${meta.metrics.oof_ensemble_calibrated.roc_auc}, PR-AUC=${meta.metrics.oof_ensemble_calibrated.pr_auc}, Brier=${meta.metrics.oof_ensemble_calibrated.brier}, ECE=${meta.metrics.oof_ensemble_calibrated.ece_10bin}`
  );
  console.log(
    `[Dataset] ${meta.snapshot_summary.enriched_pools} Solana pools enriched | ${meta.snapshot_summary.unique_mints_verified_on_solana_rpc} mints verified on Solana Mainnet RPC slot ${meta.snapshot_summary.solana_rpc_slot}\n`
  );

  const scout = engine.scoutNewSolanaPools({ limit: 5 });
  console.log(
    `[1/4 Autonomous Pool Scout] Scanned ${scout.summary.total_scanned} pools -> ${scout.summary.passed_count} passed policy, ${scout.summary.rejected_count} blocked (${scout.summary.spam_tvl_traps_blocked} phantom spam TVL, ${scout.summary.active_authority_blocked} active mint/freeze authority)`
  );
  for (const p of scout.approved_opportunities.slice(0, 3)) {
    console.log(
      `   PASS  ${p.symbol.padEnd(10)} ${p.dex.padEnd(16)} res=$${p.reserve_usd.toLocaleString().padStart(10)} vol24=$${p.volume_24h_usd.toLocaleString().padStart(10)} p_crash=${(p.ml_crash_prob_24h * 100).toFixed(1)}% cap=$${p.max_safe_trade_usd.toLocaleString()}`
    );
  }
  for (const b of scout.top_blocked_hazards.slice(0, 3)) {
    console.log(
      `   BLOCK ${b.symbol.padEnd(10)} ${b.dex.padEnd(16)} res=$${b.reserve_usd.toLocaleString().padStart(10)} p_crash=${(b.ml_crash_prob_24h * 100).toFixed(1)}% reasons=[${b.reject_reasons.join(", ")}]`
    );
  }

  const sampleGood = scout.approved_opportunities[0]?.pool_address || "SOL";
  console.log("\n[2/4 Pre-Trade Swap Firewall — Bad Router Quote Intercept Test]");
  const goodPool = engine.findPoolInSnapshot(sampleGood);
  const badQuote = Number(goodPool.base_token_price_usd) * 1.095; // +9.5% bad router quote
  const fw = await engine.evaluateSwapFirewall({
    mintOrPool: sampleGood,
    tradeSizeUsd: 5000,
    quotedPriceUsd: badQuote,
  });
  console.log(`   Pool: ${fw.pool_snapshot.name} | Verdict: ${fw.firewall.verdict} | Quote Gap: ${fw.firewall.quote_gap_vs_pool_pct}% | Action: ${fw.recommended_action}`);

  console.log("\n[3/4 Grounded Due-Diligence Memo]");
  const dd = await engine.screenSolanaToken(sampleGood);
  console.log(dd.memo_markdown);

  console.log("\n[4/4 Grounded 'Why Did It Move?' Dossier]");
  const mv = await engine.explainMarketMove(sampleGood);
  for (const d of mv.grounded_drivers) console.log(`   - ${d}`);
}

async function main() {
  const args = process.argv.slice(2);
  const engine = new PoolSentinelEngine();

  if (args.includes("--mcp")) {
    startStdioServer(engine);
    return;
  }
  if (args.includes("--http")) {
    startHttpServer(engine, Number(argVal("--port", "8787")));
    return;
  }
  if (args.includes("--screen")) {
    const out = await engine.screenSolanaToken(argVal("--screen", "SOL"), { liveRpcRefresh: args.includes("--live-rpc") });
    console.log(args.includes("--json") ? JSON.stringify(out, null, 2) : out.memo_markdown);
    return;
  }
  if (args.includes("--firewall")) {
    const out = await engine.evaluateSwapFirewall({
      mintOrPool: argVal("--firewall", "SOL"),
      tradeSizeUsd: Number(argVal("--size", "2500")),
      quotedPriceUsd: argVal("--quote") ? Number(argVal("--quote")) : null,
      maxSlippagePct: Number(argVal("--max-slippage", "2.0")),
    });
    console.log(JSON.stringify(out, null, 2));
    return;
  }
  if (args.includes("--scout")) {
    const out = engine.scoutNewSolanaPools({ limit: Number(argVal("--limit", "10")) });
    console.log(JSON.stringify(out, null, 2));
    return;
  }
  if (args.includes("--audit-wallet")) {
    const out = await engine.auditSolanaWallet({ pubkey: argVal("--audit-wallet", "") });
    console.log(JSON.stringify(out, null, 2));
    return;
  }
  if (args.includes("--simulate")) {
    const out = await engine.simulateGuardedSolanaTx({
      mintOrPool: argVal("--simulate", "SOL"),
      tradeSizeUsd: Number(argVal("--size", "1000")),
      network: argVal("--network", "mainnet"),
    });
    console.log(JSON.stringify(out, null, 2));
    return;
  }
  if (args.includes("--explain")) {
    const out = await engine.explainMarketMove(argVal("--explain", "SOL"));
    console.log(JSON.stringify(out, null, 2));
    return;
  }

  await runDemo(engine);
}

main().catch((err) => {
  console.error(`[PoolSentinel Error] ${err?.message || err}`);
  process.exit(1);
});
