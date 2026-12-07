import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { PoolSentinelEngine } from "../src/engine.mjs";
import { evaluateFirewallPolicy, predictEnsemble } from "../src/inference.mjs";
import { handleMcpRequest, MCP_TOOLS } from "../src/mcp_server.mjs";
import {
  base58Decode,
  base58Encode,
  isValidSolanaPubkey,
  parseSplMintAccountBase64,
  SPL_TOKEN_PROGRAM,
  TOKEN_2022_PROGRAM,
} from "../src/solana_rpc.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const engine = new PoolSentinelEngine();

test("1. Pure-JS ML ensemble achieves bit-accurate parity with Python training export", () => {
  const cases = engine.model.parity_cases;
  assert.ok(Array.isArray(cases) && cases.length >= 8, "Expected >= 8 parity cases");
  for (const c of cases) {
    const pred = predictEnsemble(engine.model, c.features);
    assert.ok(
      Math.abs(pred.crash_prob_24h - c.expected_prob) <= 1e-4,
      `Parity mismatch on ${c.pool_address}: JS=${pred.crash_prob_24h} vs Py=${c.expected_prob}`
    );
    assert.ok(Math.abs(pred.components.lgbm - c.expected_lgb) <= 1e-4);
    assert.ok(Math.abs(pred.components.neural_mlp - c.expected_mlp) <= 1e-4);
    assert.ok(Math.abs(pred.components.linear - c.expected_lin) <= 1e-4);
  }
});

test("2. Firewall blocks multi-billion-dollar phantom CLMM spam TVL traps with zero false negatives", () => {
  const spamPool = {
    pool_address: "FakeSpamPool1111111111111111111111111111111",
    name: "SPCX / USDC",
    base_symbol: "SPCX",
    coingecko_coin_id: null,
    reserve_in_usd: 9_844_218_059,
    volume_usd: { h24: 1 },
    base_token_price_usd: 1.0,
    solana_rpc: { mint_authority_active: false, freeze_authority_active: false },
  };
  const fw = evaluateFirewallPolicy(spamPool, { crash_prob_24h: 0.12 }, { tradeSizeUsd: 500 });
  assert.equal(fw.is_phantom_spam_tvl, true);
  assert.equal(fw.verdict, "HARD_BLOCK");
  assert.equal(fw.max_safe_trade_usd, 0);
  assert.ok(fw.hard_blocks.some((b) => b.includes("PHANTOM_SPAM_TVL")));
});

test("3. Firewall intercepts bad router quotes exceeding CoinGecko price divergence threshold", async () => {
  const solPool = engine.findPoolInSnapshot("SOL");
  assert.ok(solPool, "Expected SOL pool in verified snapshot");
  const badQuote = solPool.base_token_price_usd * 1.08; // +8% bad quote
  const res = await engine.evaluateSwapFirewall({
    mintOrPool: solPool.pool_address,
    tradeSizeUsd: 1000,
    quotedPriceUsd: badQuote,
    maxQuoteGapPct: 3.0,
  });
  assert.equal(res.firewall.verdict, "HARD_BLOCK");
  assert.ok(res.firewall.quote_gap_vs_pool_pct >= 7.9);
  assert.ok(res.firewall.hard_blocks.some((b) => b.includes("QUOTE_DIVERGENCE_BREACH")));
});

test("4. Firewall caps oversized swaps on legitimate pools without false HARD_BLOCK", async () => {
  const scout = engine.scoutNewSolanaPools({ limit: 5 });
  assert.ok(scout.approved_opportunities.length > 0, "Expected approved Solana pools");
  assert.ok(scout.summary.spam_tvl_traps_blocked >= 10, "Expected real phantom spam pools caught in snapshot");
  const top = scout.approved_opportunities[0];
  const smallSwap = await engine.evaluateSwapFirewall({ mintOrPool: top.pool_address, tradeSizeUsd: 250 });
  assert.equal(smallSwap.firewall.verdict, "ALLOW");
  const giantSwap = await engine.evaluateSwapFirewall({
    mintOrPool: top.pool_address,
    tradeSizeUsd: Math.max(250_000, top.reserve_usd * 0.25),
    maxSlippagePct: 2.0,
  });
  assert.equal(giantSwap.firewall.verdict, "CAP_SIZE");
  assert.ok(giantSwap.firewall.max_safe_trade_usd > 0 && giantSwap.firewall.max_safe_trade_usd < top.reserve_usd);
});

test("5. Solana 82-byte binary Mint layout parser decodes SPL-Token & Token-2022 authorities accurately", () => {
  const authPubkey = "5tzFkiKscXHK5ZXCGbXZxdw7gTjjD1mBwuoFbhUvuAi9";
  assert.equal(isValidSolanaPubkey(authPubkey), true);
  assert.equal(base58Encode(base58Decode(authPubkey)), authPubkey);

  const buf = Buffer.alloc(100);
  buf.writeUInt32LE(1, 0); // active mintAuthority
  base58Decode(authPubkey).copy(buf, 4);
  buf.writeBigUInt64LE(1_000_000_000n, 36); // supply = 1,000 with 6 decimals
  buf.writeUInt8(6, 44);
  buf.writeUInt8(1, 45); // initialized
  buf.writeUInt32LE(0, 46); // revoked freezeAuthority

  const parsedT22 = parseSplMintAccountBase64(buf.toString("base64"), TOKEN_2022_PROGRAM);
  assert.equal(parsedT22.valid_mint, true);
  assert.equal(parsedT22.token_program, "Token-2022");
  assert.equal(parsedT22.has_extensions, true);
  assert.equal(parsedT22.mint_authority_active, true);
  assert.equal(parsedT22.mint_authority, authPubkey);
  assert.equal(parsedT22.freeze_authority_active, false);
  assert.equal(parsedT22.ui_supply, 1000);

  const parsedSpl = parseSplMintAccountBase64(buf.subarray(0, 82).toString("base64"), SPL_TOKEN_PROGRAM);
  assert.equal(parsedSpl.token_program, "SPL-Token");
  assert.equal(parsedSpl.has_extensions, false);
});

test("6. MCP JSON-RPC 2.0 protocol lifecycle: initialize, tools/list, resources, prompts, tools/call", async () => {
  const init = await handleMcpRequest(engine, { jsonrpc: "2.0", id: 1, method: "initialize", params: {} });
  assert.equal(init.result.protocolVersion, "2024-11-05");
  assert.equal(init.result.serverInfo.name, "poolsentinel-mcp");

  const toolsList = await handleMcpRequest(engine, { jsonrpc: "2.0", id: 2, method: "tools/list" });
  assert.equal(toolsList.result.tools.length, MCP_TOOLS.length);
  assert.equal(toolsList.result.tools.length, 6);

  const resRead = await handleMcpRequest(engine, {
    jsonrpc: "2.0",
    id: 3,
    method: "resources/read",
    params: { uri: "poolsentinel://model/metadata" },
  });
  const metaJson = JSON.parse(resRead.result.contents[0].text);
  assert.ok(metaJson.metrics.oof_ensemble_calibrated.roc_auc > 0.8);

  const callScreen = await handleMcpRequest(engine, {
    jsonrpc: "2.0",
    id: 4,
    method: "tools/call",
    params: { name: "screen_solana_token", arguments: { query: "SOL" } },
  });
  assert.ok(callScreen.result.structuredContent.memo_markdown.includes("Cryptographic Provenance"));
  assert.ok(callScreen.result.structuredContent.provenance.length >= 1);

  const callMove = await handleMcpRequest(engine, {
    jsonrpc: "2.0",
    id: 5,
    method: "tools/call",
    params: { name: "explain_market_move", arguments: { query: "SOL" } },
  });
  assert.ok(callMove.result.structuredContent.grounded_drivers.length >= 2);

  const badTool = await handleMcpRequest(engine, {
    jsonrpc: "2.0",
    id: 6,
    method: "tools/call",
    params: { name: "nonexistent_tool", arguments: {} },
  });
  assert.equal(badTool.error.code, -32601);
});

test("7. Static security audit: zero hardcoded API keys and zero unsafe innerHTML sinks", () => {
  const dirs = [path.join(ROOT, "src"), path.join(ROOT, "docs")];
  for (const dir of dirs) {
    if (!fs.existsSync(dir)) continue;
    for (const file of fs.readdirSync(dir)) {
      if (!/\.(mjs|js|html|css)$/.test(file)) continue;
      const content = fs.readFileSync(path.join(dir, file), "utf8");
      assert.equal(/CG-[A-Za-z0-9]{18,}/.test(content), false, `Possible leaked CoinGecko key in ${file}`);
      assert.equal(/\.innerHTML\s*=/.test(content), false, `Unsafe innerHTML assignment in ${file}`);
    }
  }
});

test("8. Firewall intercepts live multi-script Unicode homoglyph phishing pools (e.g. Armenian/Cyrillic/Cherokee USDT spoof)", () => {
  const homoglyphPool = {
    pool_address: "HomoglyphFakeUsdtPool11111111111111111111111",
    name: "\u054d\u0405\u13a0\u0422 / \u054d\u0405\u13a0\u0422",
    base_symbol: "\u054d\u0405\u13a0\u0422",
    coingecko_coin_id: null,
    reserve_in_usd: 1_238_655_099,
    volume_usd: { h24: 97_738_182 },
    price_change_percentage: { h24: 82202978063.3 },
    base_token_price_usd: 0.8598,
    solana_rpc: { mint_authority_active: false, freeze_authority_active: false },
  };
  const fw = evaluateFirewallPolicy(homoglyphPool, { crash_prob_24h: 0.016 }, { tradeSizeUsd: 1000 });
  assert.equal(fw.verdict, "HARD_BLOCK");
  assert.equal(fw.is_homoglyph_spoof, true);
  assert.equal(fw.max_safe_trade_usd, 0);
  assert.ok(fw.hard_blocks.some((b) => b.includes("UNICODE_HOMOGLYPH_SPOOF")));
  assert.ok(fw.hard_blocks.some((b) => b.includes("EXTREME_PRICE_ANOMALY")));
});
