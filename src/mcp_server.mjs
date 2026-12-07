#!/usr/bin/env node
/**
 * PoolSentinel MCP — Model Context Protocol (2024-11-05) JSON-RPC 2.0 Server.
 *
 * Supports two zero-dependency transports:
 *   1. `stdio` (default): plug directly into Claude Desktop, Cursor, Windsurf, or OpenClaw.
 *      Supports both Content-Length framed LSP/MCP messages AND newline-delimited JSON-RPC.
 *   2. `--http --port 8787`: local HTTP JSON-RPC endpoint (`/mcp`) + REST API (`/api/*`)
 *      so the PoolSentinel Web Console upgrades automatically to live local CoinGecko + Solana RPC mode.
 */

import http from "node:http";
import { PoolSentinelEngine } from "./engine.mjs";

const PROTOCOL_VERSION = "2024-11-05";
const SERVER_INFO = { name: "poolsentinel-mcp", version: "1.0.0" };

export const MCP_TOOLS = [
  {
    name: "screen_solana_token",
    description:
      "Run grounded due diligence on any Solana token or pool using CoinGecko Analyst data, live Solana Mainnet RPC SPL/Token-2022 authority verification, and PoolSentinel's 3-paradigm ML 24h crash ensemble. Every metric links to SHA-256 provenance.",
    inputSchema: {
      type: "object",
      properties: {
        query: {
          type: "string",
          description: "Solana token mint address, pool address, or ticker symbol (e.g. 'SOL', 'JUP', 'BONK', or mint pubkey).",
        },
        live_rpc_refresh: {
          type: "boolean",
          description: "When true, also queries live Solana Mainnet RPC getAccountInfo for fresh mint/freeze authority verification.",
          default: false,
        },
      },
      required: ["query"],
    },
  },
  {
    name: "evaluate_swap_firewall",
    description:
      "Pre-trade execution firewall for Solana agents: compares a proposed swap quote against CoinGecko onchain & CEX market prices, computes AMM price impact vs pool reserves, detects phantom CLMM spam TVL & wash trading, and returns ALLOW | CAP_SIZE | QUARANTINE | HARD_BLOCK plus exact max safe USD size.",
    inputSchema: {
      type: "object",
      properties: {
        mint_or_pool: { type: "string", description: "Solana token mint, pool address, or ticker symbol." },
        trade_size_usd: { type: "number", description: "Proposed swap size in USD.", default: 2500 },
        quoted_price_usd: {
          type: "number",
          description: "Optional router/DEX quoted execution price in USD to check for oracle divergence.",
        },
        max_slippage_pct: { type: "number", description: "Max allowed AMM price impact % (default 2.0).", default: 2.0 },
        max_quote_gap_pct: { type: "number", description: "Max allowed quote vs CoinGecko price divergence % (default 3.0).", default: 3.0 },
      },
      required: ["mint_or_pool"],
    },
  },
  {
    name: "scout_new_solana_pools",
    description:
      "Autonomous Solana new-pool & megafilter scout: filters live CoinGecko Solana pools against reserve, volume, ML 24h crash probability, spam-TVL, and Solana RPC mint/freeze authority policies.",
    inputSchema: {
      type: "object",
      properties: {
        min_reserve_usd: { type: "number", default: 25000 },
        min_volume_24h_usd: { type: "number", default: 10000 },
        max_crash_prob: { type: "number", default: 0.45 },
        block_active_authorities: { type: "boolean", default: true },
        limit: { type: "integer", default: 10 },
      },
    },
  },
  {
    name: "audit_solana_wallet",
    description:
      "Live Solana Mainnet RPC wallet & DAO treasury auditor: reads native SOL + SPL + Token-2022 balances, values them via CoinGecko, evaluates stablecoin runway & single-token concentration policies, and drafts a size-capped rebalance plan.",
    inputSchema: {
      type: "object",
      properties: {
        pubkey: { type: "string", description: "Base58 Solana wallet or Squads vault public key." },
        max_single_token_pct: { type: "number", default: 40.0 },
        min_stablecoin_pct: { type: "number", default: 20.0 },
        network: { type: "string", enum: ["mainnet", "devnet"], default: "mainnet" },
      },
      required: ["pubkey"],
    },
  },
  {
    name: "simulate_guarded_solana_tx",
    description:
      "Builds an unsigned Solana guardrail receipt transaction (Memo program) embedding the firewall verdict + CoinGecko provenance digest and dry-runs it via live Solana RPC simulateTransaction ($0 spend, zero private keys).",
    inputSchema: {
      type: "object",
      properties: {
        mint_or_pool: { type: "string", description: "Solana token mint, pool address, or ticker." },
        trade_size_usd: { type: "number", default: 1000 },
        fee_payer_pubkey: {
          type: "string",
          description: "Base58 fee payer public key for read-only sigVerify=false simulation.",
          default: "5tzFkiKscXHK5ZXCGbXZxdw7gTjjD1mBwuoFbhUvuAi9",
        },
        network: { type: "string", enum: ["mainnet", "devnet"], default: "mainnet" },
      },
      required: ["mint_or_pool"],
    },
  },
  {
    name: "explain_market_move",
    description:
      "Grounded 'Why did it move?' agent dossier combining CoinGecko 1h/6h/24h returns, buy/sell order flow, unique-wallet diversity, Solana ecosystem comparables, and ML forward crash risk — every metric traced to CoinGecko provenance.",
    inputSchema: {
      type: "object",
      properties: {
        query: { type: "string", description: "Solana token mint, pool address, or ticker." },
      },
      required: ["query"],
    },
  },
];

export const MCP_RESOURCES = [
  {
    uri: "poolsentinel://model/metadata",
    name: "PoolSentinel ML Ensemble Metadata & Unseen-Pool CV Benchmarks",
    mimeType: "application/json",
    description: "5-fold GroupKFold unseen-pool ROC-AUC, PR-AUC, Brier, ECE, and feature importances for PoolSentinel v1.",
  },
  {
    uri: "poolsentinel://snapshot/summary",
    name: "Verified CoinGecko Analyst + Solana Mainnet RPC Snapshot Summary",
    mimeType: "application/json",
    description: "Harvest summary, Solana RPC slot, active mint/freeze authority counts, and SHA-256 provenance digests.",
  },
];

export const MCP_PROMPTS = [
  {
    name: "solana_pretrade_audit",
    description: "Standard multi-step agent workflow: screen token -> run swap firewall -> simulate guardrail tx before signing.",
    arguments: [
      { name: "mint_or_ticker", description: "Solana token mint or ticker", required: true },
      { name: "trade_size_usd", description: "Planned USD trade size", required: false },
    ],
  },
];

export async function handleMcpRequest(engine, req) {
  if (!req || typeof req !== "object" || req.jsonrpc !== "2.0") {
    return {
      jsonrpc: "2.0",
      id: req?.id ?? null,
      error: { code: -32600, message: "Invalid JSON-RPC 2.0 request" },
    };
  }

  const { id, method, params = {} } = req;

  // Notifications have no id and expect no response
  if (method === "notifications/initialized" || method === "notifications/cancelled") {
    return null;
  }

  try {
    if (method === "initialize") {
      return {
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: PROTOCOL_VERSION,
          serverInfo: SERVER_INFO,
          capabilities: {
            tools: { listChanged: false },
            resources: { listChanged: false },
            prompts: { listChanged: false },
          },
        },
      };
    }
    if (method === "ping") {
      return { jsonrpc: "2.0", id, result: {} };
    }
    if (method === "tools/list") {
      return { jsonrpc: "2.0", id, result: { tools: MCP_TOOLS } };
    }
    if (method === "resources/list") {
      return { jsonrpc: "2.0", id, result: { resources: MCP_RESOURCES } };
    }
    if (method === "resources/read") {
      const uri = params.uri;
      if (uri === "poolsentinel://model/metadata") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            contents: [{ uri, mimeType: "application/json", text: JSON.stringify(engine.getModelMetadata(), null, 2) }],
          },
        };
      }
      if (uri === "poolsentinel://snapshot/summary") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            contents: [{ uri, mimeType: "application/json", text: JSON.stringify(engine.snapshot.summary, null, 2) }],
          },
        };
      }
      return { jsonrpc: "2.0", id, error: { code: -32602, message: `Unknown resource URI: ${uri}` } };
    }
    if (method === "prompts/list") {
      return { jsonrpc: "2.0", id, result: { prompts: MCP_PROMPTS } };
    }
    if (method === "prompts/get") {
      if (params.name === "solana_pretrade_audit") {
        const tok = params.arguments?.mint_or_ticker || "SOL";
        const usd = params.arguments?.trade_size_usd || "2500";
        return {
          jsonrpc: "2.0",
          id,
          result: {
            description: "Grounded 3-step Solana pre-trade safety audit",
            messages: [
              {
                role: "user",
                content: {
                  type: "text",
                  text: `Audit Solana asset ${tok} for a $${usd} trade: (1) call screen_solana_token, (2) call evaluate_swap_firewall, and (3) call simulate_guarded_solana_tx. Report every CoinGecko and Solana RPC SHA-256 provenance digest verbatim.`,
                },
              },
            ],
          },
        };
      }
      return { jsonrpc: "2.0", id, error: { code: -32602, message: `Unknown prompt: ${params.name}` } };
    }
    if (method === "tools/call") {
      const toolName = params.name;
      const args = params.arguments || {};
      let payload;
      if (toolName === "screen_solana_token") {
        payload = await engine.screenSolanaToken(args.query, { liveRpcRefresh: Boolean(args.live_rpc_refresh) });
      } else if (toolName === "evaluate_swap_firewall") {
        payload = await engine.evaluateSwapFirewall({
          mintOrPool: args.mint_or_pool,
          tradeSizeUsd: args.trade_size_usd ?? 2500,
          quotedPriceUsd: args.quoted_price_usd ?? null,
          maxSlippagePct: args.max_slippage_pct ?? 2.0,
          maxQuoteGapPct: args.max_quote_gap_pct ?? 3.0,
        });
      } else if (toolName === "scout_new_solana_pools") {
        payload = engine.scoutNewSolanaPools({
          minReserveUsd: args.min_reserve_usd ?? 25000,
          minVolume24hUsd: args.min_volume_24h_usd ?? 10000,
          maxCrashProb: args.max_crash_prob ?? 0.45,
          blockActiveAuthorities: args.block_active_authorities ?? true,
          limit: args.limit ?? 10,
        });
      } else if (toolName === "audit_solana_wallet") {
        payload = await engine.auditSolanaWallet({
          pubkey: args.pubkey,
          maxSingleTokenPct: args.max_single_token_pct ?? 40.0,
          minStablecoinPct: args.min_stablecoin_pct ?? 20.0,
          network: args.network ?? "mainnet",
        });
      } else if (toolName === "simulate_guarded_solana_tx") {
        payload = await engine.simulateGuardedSolanaTx({
          mintOrPool: args.mint_or_pool,
          tradeSizeUsd: args.trade_size_usd ?? 1000,
          feePayerPubkey: args.fee_payer_pubkey ?? "5tzFkiKscXHK5ZXCGbXZxdw7gTjjD1mBwuoFbhUvuAi9",
          network: args.network ?? "mainnet",
        });
      } else if (toolName === "explain_market_move") {
        payload = await engine.explainMarketMove(args.query);
      } else {
        return { jsonrpc: "2.0", id, error: { code: -32601, message: `Unknown tool: ${toolName}` } };
      }
      return {
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
          structuredContent: payload,
        },
      };
    }

    return { jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } };
  } catch (err) {
    return {
      jsonrpc: "2.0",
      id,
      result: {
        isError: true,
        content: [{ type: "text", text: `Error: ${err?.message || String(err)}` }],
      },
    };
  }
}

export function startStdioServer(engine) {
  let buffer = Buffer.alloc(0);
  let useFraming = null;

  const sendReply = (msg) => {
    if (!msg) return;
    const json = JSON.stringify(msg);
    if (useFraming) {
      const byteLen = Buffer.byteLength(json, "utf8");
      process.stdout.write(`Content-Length: ${byteLen}\r\n\r\n${json}`);
    } else {
      process.stdout.write(json + "\n");
    }
  };

  const processBuffer = async () => {
    while (buffer.length > 0) {
      const strPreview = buffer.subarray(0, Math.min(buffer.length, 64)).toString("utf8");
      if (strPreview.startsWith("Content-Length:")) {
        useFraming = true;
        const headerEnd = buffer.indexOf("\r\n\r\n");
        if (headerEnd === -1) return;
        const header = buffer.subarray(0, headerEnd).toString("utf8");
        const m = header.match(/Content-Length:\s*(\d+)/i);
        if (!m) {
          buffer = buffer.subarray(headerEnd + 4);
          continue;
        }
        const len = Number(m[1]);
        if (buffer.length < headerEnd + 4 + len) return;
        const body = buffer.subarray(headerEnd + 4, headerEnd + 4 + len).toString("utf8");
        buffer = buffer.subarray(headerEnd + 4 + len);
        try {
          const reply = await handleMcpRequest(engine, JSON.parse(body));
          sendReply(reply);
        } catch (err) {
          sendReply({ jsonrpc: "2.0", id: null, error: { code: -32700, message: err.message } });
        }
      } else {
        if (useFraming === null) useFraming = false;
        const nl = buffer.indexOf("\n");
        if (nl === -1) return;
        const line = buffer.subarray(0, nl).toString("utf8").trim();
        buffer = buffer.subarray(nl + 1);
        if (!line) continue;
        try {
          const reply = await handleMcpRequest(engine, JSON.parse(line));
          sendReply(reply);
        } catch (err) {
          sendReply({ jsonrpc: "2.0", id: null, error: { code: -32700, message: err.message } });
        }
      }
    }
  };

  let chain = Promise.resolve();
  process.stdin.on("data", (chunk) => {
    buffer = Buffer.concat([buffer, chunk]);
    chain = chain.then(processBuffer);
  });
}

export function startHttpServer(engine, port = 8787, host = "127.0.0.1") {
  const server = http.createServer(async (req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type");
    if (req.method === "OPTIONS") {
      res.writeHead(204);
      res.end();
      return;
    }

    const url = new URL(req.url || "/", `http://${host}:${port}`);
    const sendJson = (code, obj) => {
      res.writeHead(code, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify(obj));
    };

    try {
      if (req.method === "GET" && url.pathname === "/api/health") {
        return sendJson(200, {
          status: "ok",
          server: SERVER_INFO,
          live_coingecko_key: engine.cg.hasLiveKey(),
          pools_loaded: engine.pools.length,
          model_version: engine.model.model_version,
        });
      }
      if (req.method === "GET" && url.pathname === "/api/scout") {
        return sendJson(200, engine.scoutNewSolanaPools({ limit: Number(url.searchParams.get("limit") || 15) }));
      }
      if (req.method === "GET" && url.pathname === "/api/screen") {
        const q = url.searchParams.get("q") || "SOL";
        return sendJson(200, await engine.screenSolanaToken(q, { liveRpcRefresh: url.searchParams.get("rpc") === "1" }));
      }
      if (req.method === "GET" && url.pathname === "/api/audit-wallet") {
        const pubkey = url.searchParams.get("pubkey") || "";
        return sendJson(200, await engine.auditSolanaWallet({ pubkey }));
      }
      if (req.method === "POST" && url.pathname === "/mcp") {
        const chunks = [];
        for await (const c of req) chunks.push(c);
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        const reply = await handleMcpRequest(engine, body);
        return sendJson(200, reply || { ok: true });
      }
      sendJson(404, { error: "Not found" });
    } catch (err) {
      sendJson(500, { error: err?.message || String(err) });
    }
  });

  server.listen(port, host, () => {
    process.stderr.write(`[PoolSentinel MCP] HTTP/JSON-RPC listening on http://${host}:${port} (live_cg_key=${engine.cg.hasLiveKey()})\n`);
  });
  return server;
}

const isMain = process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, "/"));
if (isMain) {
  const engine = new PoolSentinelEngine();
  if (process.argv.includes("--http")) {
    const pIdx = process.argv.indexOf("--port");
    const port = pIdx >= 0 ? Number(process.argv[pIdx + 1]) : 8787;
    startHttpServer(engine, port);
  } else {
    startStdioServer(engine);
  }
}
