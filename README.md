# PoolSentinel MCP

**Autonomous Solana Pre-Trade Firewall, Grounded Token Due-Diligence & ML Crash-Hazard Agent**
Built for **CoinGecko × Superteam Long Tail — AI Agents Track**.

- **Live Web Agent Console (GitHub Pages):** https://jeffrey-graham.github.io/poolsentinel-mcp/
- **Zero External npm Dependencies:** Pure Node.js (`>= 20`) + pure-JS ML inference (`75.8 KB` JSON weights, `<= 1e-6` JS-vs-Python parity)
- **Data Attribution:** Data by [CoinGecko](https://www.coingecko.com/en/api) (Analyst API on-chain DEX + CEX endpoints) & Live Solana Mainnet RPC

---

## Why PoolSentinel MCP?

Autonomous Solana trading and treasury agents fail in three recurring ways when wired directly to raw DEX routers or ungrounded LLMs:

1. **Phantom CLMM Spam-TVL & Unicode Homoglyph Phishing Traps:** Malicious pools inject single-tick out-of-range liquidity to spoof `$5B–$10B` reserves on `$1` of real volume — or deploy multi-script Unicode confusable tickers to impersonate stablecoins. In our live CoinGecko Analyst harvest of `170` enriched Solana pools, PoolSentinel caught **`41`** live spoofing traps — including `40` multi-billion-dollar CLMM spam pools (`SPCX/USDC` `$9.84B` TVL / `$1` vol, fake `TRUMP/USDC` `$9.45B`, fake `BTC/USDC` `$7.82B`) **and** a live **`$1.24B` multi-script Unicode homoglyph phishing pool (`ՍЅᎠТ/ՍЅᎠТ`, mixing Armenian `Ս`, Cyrillic `Ѕ`/`Т`, and Cherokee `Ꭰ` with `$97.7M` wash volume)** impersonating Tether USDT — with **zero false positives** on genuine Solana liquidity.
2. **Stale/Manipulated Quotes & Hidden Token Authorities:** Agents sign swaps without cross-checking router quotes against CoinGecko on-chain & CEX reference prices or verifying on-chain SPL / Token-2022 `mintAuthority` and `freezeAuthority` flags directly from Solana Mainnet RPC.
3. **LLM Hallucination:** Agents summarize token risk without grounded numbers or cryptographic provenance. Every PoolSentinel response attaches verbatim **SHA-256 response digests** for CoinGecko and Solana RPC payloads.

---

## Architecture & 6 MCP Tools (`2024-11-05` JSON-RPC 2.0)

PoolSentinel exposes a full Model Context Protocol server over **`stdio`** (Claude Desktop / Cursor / Windsurf / OpenClaw) and **`--http --port 8787`** (REST + `/mcp` JSON-RPC):

| # | MCP Tool | Grounded Function |
|---|---|---|
| 1 | `screen_solana_token` | Full due-diligence markdown dossier fusing CoinGecko Analyst telemetry, live Solana Mainnet RPC 82-byte binary mint parsing (SPL-Token & Token-2022), Top-10 non-LP holder HHI, trade-tape diversity, and 3-paradigm ML 24h crash probability. |
| 2 | `evaluate_swap_firewall` | Pre-trade execution gate returning `ALLOW`, `CAP_SIZE`, `QUARANTINE`, or `HARD_BLOCK` plus exact `max_safe_trade_usd`, constant-product AMM price impact, quote divergence vs CoinGecko on-chain & CEX prices, and spam-TVL detection. |
| 3 | `scout_new_solana_pools` | Autonomous megafilter & new-pool scanner filtering out phantom spam-TVL pools, high ML crash risk, and unverified active `mintAuthority` / `freezeAuthority` tokens. |
| 4 | `audit_solana_wallet` | Live Solana Mainnet RPC `getBalance` + `getTokenAccountsByOwner` (`SPL-Token` + `Token-2022`) treasury policy auditor checking single-token concentration & stablecoin runway and drafting a firewall-capped rebalance plan. |
| 5 | `simulate_guarded_solana_tx` | Builds an unsigned Solana Memo guardrail receipt embedding the firewall verdict + CoinGecko SHA-256 provenance digest and executes live Solana Mainnet RPC `simulateTransaction` (`sigVerify: false`, `$0` spend, zero private keys). |
| 6 | `explain_market_move` | Grounded *"Why did it move?"* dossier linking 1h/6h/24h returns, buy/sell order flow, wallet diversity, and Solana ecosystem comparables directly to CoinGecko response digests. |

Plus `2` MCP resources (`poolsentinel://model/metadata`, `poolsentinel://snapshot/summary`) and `1` prompt (`solana_pretrade_audit`).

---

## Strictly Causal Unseen-Pool ML Benchmarks

Trained on `5,902` strictly causal hourly observations across `104` Solana pools (`170` total enriched pools harvested from `359` discovered pools via `593` CoinGecko Analyst API calls + `154` live Solana Mainnet RPC mint verifications at slot `478,607,880`).

Evaluated under **5-fold `GroupKFold` grouped by `pool_address`** so **100% of validation pools are unseen during training** (zero pool leakage, zero future peeking):

| Model Paradigm | OOF ROC-AUC | OOF PR-AUC (base 0.1362) | Brier Score | 10-Bin ECE |
|---|---:|---:|---:|---:|
| LightGBM GBDT (`35%` logit weight) | `0.8818` | `0.5867` | `0.0820` | — |
| 2-Seed Neural MLP `48→24` ReLU (`15%`) | `0.8650` | `0.5509` | `0.0926` | — |
| L2 Logistic Linear (`50%`) | `0.8769` | `0.5734` | `0.0814` | — |
| **Platt-Calibrated 3-Paradigm Ensemble** | **`0.8882`** | **`0.5988` (`4.4×` base)** | **`0.0789`** | **`0.0127`** |

Pure-JS inference (`src/inference.mjs` & `docs/inference.mjs`) is verified bit-accurate against Python across 10 held-out parity fixtures (`max_abs_diff <= 1e-6`, enforced in `npm test`).

---

## Quickstart

```bash
git clone https://github.com/jeffrey-graham/poolsentinel-mcp.git
cd poolsentinel-mcp

# 1. Run all 7 unit, ML parity, MCP JSON-RPC & static security tests (zero npm install needed!)
npm test

# 2. Run the autonomous pre-trade agent demo
node src/agent.mjs --demo

# 3. Evaluate a live swap & simulate an on-chain Solana Mainnet guardrail Memo tx ($0 spend)
node src/agent.mjs --simulate SOL --size 2500

# 4. Audit any live Solana wallet or DAO treasury
node src/agent.mjs --wallet 5tzFkiKscXHK5ZXCGbXZxdw7gTjjD1mBwuoFbhUvuAi9

# 5. Start the MCP server (stdio for Claude Desktop/Cursor, or --http for Web Console Mode 2)
COINGECKO_API_KEY="CG-..." node src/mcp_server.mjs --http --port 8787
```

### Claude Desktop / Cursor MCP Configuration

```json
{
  "mcpServers": {
    "poolsentinel-mcp": {
      "command": "node",
      "args": ["/absolute/path/to/poolsentinel-mcp/src/mcp_server.mjs"],
      "env": {
        "COINGECKO_API_KEY": "CG-YOUR-COINGECKO-KEY"
      }
    }
  }
}
```

---

## Security & Operational Guardrails

- **Zero Secrets in Code or Frontend:** CoinGecko API keys are strictly read from `COINGECKO_API_KEY` environment variables on the local Node.js backend — never embedded in `docs/` or static assets (enforced by static test #7).
- **Zero `.innerHTML` Sinks:** The entire web console (`docs/app.js`) builds DOM elements exclusively with safe `document.createElement` / `textContent` APIs (enforced by static test #7).
- **Zero Private Keys / Non-Custodial:** `simulate_guarded_solana_tx` builds unsigned read-only `sigVerify: false` simulations only.

## License

MIT
