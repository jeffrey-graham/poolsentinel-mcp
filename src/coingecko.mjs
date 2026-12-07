/**
 * Zero-dependency CoinGecko API client with cryptographic SHA-256 response provenance ledger.
 * Never embeds or logs API keys. Reads strictly from COINGECKO_API_KEY / COINGECKO_PRO_API_KEY.
 */

import crypto from "node:crypto";

const PRO_BASE = "https://pro-api.coingecko.com/api/v3";
const DEMO_BASE = "https://api.coingecko.com/api/v3";

export class CoinGeckoClient {
  constructor(apiKey = null) {
    this.apiKey = (apiKey || process.env.COINGECKO_API_KEY || process.env.COINGECKO_PRO_API_KEY || "").trim();
    this.isPro = this.apiKey.startsWith("CG-") && (process.env.COINGECKO_TIER || "pro").toLowerCase() !== "demo";
    this.baseUrl = this.apiKey && this.isPro ? PRO_BASE : DEMO_BASE;
  }

  hasLiveKey() {
    return Boolean(this.apiKey);
  }

  async getJson(path, params = {}) {
    const url = new URL(`${this.baseUrl}/${path.replace(/^\/+/, "")}`);
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
    }
    const headers = {
      Accept: "application/json",
      "User-Agent": "PoolSentinel-MCP/1.0",
    };
    if (this.apiKey) {
      headers[this.isPro ? "x-cg-pro-api-key" : "x-cg-demo-api-key"] = this.apiKey;
    }

    const resp = await fetch(url, { headers, signal: AbortSignal.timeout(15_000) });
    const rawText = await resp.text();
    if (!resp.ok) {
      throw new Error(`CoinGecko HTTP ${resp.status} on ${path}: ${rawText.slice(0, 180)}`);
    }
    const sha256 = crypto.createHash("sha256").update(rawText).digest("hex");
    return {
      data: JSON.parse(rawText),
      provenance: {
        source: "CoinGecko API",
        attribution: "Data by CoinGecko",
        endpoint: path,
        params,
        fetched_at_utc: new Date().toISOString(),
        sha256,
      },
    };
  }

  async fetchSolanaTokenPools(mintAddress) {
    return this.getJson(`/onchain/networks/solana/tokens/${mintAddress}/pools`, {
      include: "base_token,quote_token,dex",
      page: 1,
    });
  }

  async fetchSolanaTokenInfo(mintAddress) {
    return this.getJson(`/onchain/networks/solana/tokens/${mintAddress}/info`);
  }

  async fetchSolanaTopHolders(mintAddress) {
    return this.getJson(`/onchain/networks/solana/tokens/${mintAddress}/top_holders`, { holders: "top" });
  }

  async fetchPoolOhlcvHour(poolAddress, limit = 72) {
    return this.getJson(`/onchain/networks/solana/pools/${poolAddress}/ohlcv/hour`, {
      aggregate: 1,
      limit,
    });
  }

  async fetchPoolTrades(poolAddress) {
    return this.getJson(`/onchain/networks/solana/pools/${poolAddress}/trades`);
  }

  async fetchSimpleSolanaPrices(mintAddresses) {
    if (!mintAddresses.length) return { data: {}, provenance: null };
    return this.getJson("/onchain/simple/networks/solana/token_price/" + mintAddresses.slice(0, 30).join(","));
  }

  async fetchSolUsdPrice() {
    return this.getJson("/simple/price", { ids: "solana", vs_currencies: "usd", include_24hr_change: "true" });
  }
}
