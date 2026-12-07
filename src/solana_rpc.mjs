/**
 * Zero-dependency Solana Mainnet/Devnet JSON-RPC client for PoolSentinel MCP.
 * Performs live on-chain SPL Token & Token-2022 mint authority parsing, wallet/DAO
 * treasury holding audits, and $0-spend pre-execution transaction simulation.
 */

import crypto from "node:crypto";

export const SPL_TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
export const TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";
export const MEMO_PROGRAM_ID = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr";

const DEFAULT_RPC_ENDPOINTS = {
  mainnet: [
    process.env.SOLANA_MAINNET_RPC || "https://solana-rpc.publicnode.com",
    "https://api.mainnet-beta.solana.com",
  ],
  devnet: [
    process.env.SOLANA_DEVNET_RPC || "https://api.devnet.solana.com",
  ],
};

const B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const B58_MAP = new Map([...B58_ALPHABET].map((ch, idx) => [ch, idx]));

export function base58Encode(bytes) {
  let n = 0n;
  for (const b of bytes) n = (n << 8n) + BigInt(b);
  const chars = [];
  while (n > 0n) {
    chars.push(B58_ALPHABET[Number(n % 58n)]);
    n /= 58n;
  }
  for (const b of bytes) {
    if (b === 0) chars.push("1");
    else break;
  }
  return chars.reverse().join("") || "1";
}

export function base58Decode(str) {
  let n = 0n;
  for (const ch of str) {
    const v = B58_MAP.get(ch);
    if (v === undefined) throw new Error(`Invalid Base58 character: ${ch}`);
    n = n * 58n + BigInt(v);
  }
  const hex = n.toString(16);
  const padded = hex.length % 2 ? "0" + hex : hex;
  const raw = n === 0n ? [] : [...Buffer.from(padded, "hex")];
  let zeros = 0;
  for (const ch of str) {
    if (ch === "1") zeros++;
    else break;
  }
  return Buffer.concat([Buffer.alloc(zeros), Buffer.from(raw)]);
}

function encodeCompactU16(val) {
  const out = [];
  let v = val;
  while (true) {
    let elem = v & 0x7f;
    v >>= 7;
    if (v === 0) {
      out.push(elem);
      break;
    }
    out.push(elem | 0x80);
  }
  return Buffer.from(out);
}

export function isValidSolanaPubkey(str) {
  if (typeof str !== "string" || str.length < 32 || str.length > 44) return false;
  try {
    return base58Decode(str).length === 32;
  } catch {
    return false;
  }
}

export function parseSplMintAccountBase64(dataB64, owner) {
  const buf = Buffer.from(dataB64, "base64");
  if (buf.length < 82) return { valid_mint: false, owner };
  const mintAuthOpt = buf.readUInt32LE(0);
  const mintAuth = mintAuthOpt === 1 ? base58Encode(buf.subarray(4, 36)) : null;
  const supply = buf.readBigUInt64LE(36);
  const decimals = buf.readUInt8(44);
  const isInitialized = buf.readUInt8(45) === 1;
  const freezeAuthOpt = buf.readUInt32LE(46);
  const freezeAuth = freezeAuthOpt === 1 ? base58Encode(buf.subarray(50, 82)) : null;
  const isToken2022 = owner === TOKEN_2022_PROGRAM;
  return {
    valid_mint: isInitialized,
    token_program: isToken2022 ? "Token-2022" : owner === SPL_TOKEN_PROGRAM ? "SPL-Token" : owner,
    is_token_2022: isToken2022,
    has_extensions: isToken2022 && buf.length > 82,
    mint_authority_active: mintAuth !== null,
    mint_authority: mintAuth,
    freeze_authority_active: freezeAuth !== null,
    freeze_authority: freezeAuth,
    raw_supply: supply.toString(),
    decimals,
    ui_supply: decimals <= 18 ? Number(supply) / Math.pow(10, decimals) : null,
  };
}

export async function solanaRpcCall(method, params, network = "mainnet") {
  const endpoints = DEFAULT_RPC_ENDPOINTS[network] || DEFAULT_RPC_ENDPOINTS.mainnet;
  let lastErr = null;
  for (const url of endpoints) {
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", "User-Agent": "PoolSentinel-MCP/1.0" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
        signal: AbortSignal.timeout(12_000),
      });
      if (!resp.ok) {
        lastErr = new Error(`HTTP ${resp.status} from ${url}`);
        continue;
      }
      const rawText = await resp.text();
      const parsed = JSON.parse(rawText);
      if (parsed.error) {
        lastErr = new Error(`RPC error ${parsed.error.code}: ${parsed.error.message}`);
        continue;
      }
      return {
        result: parsed.result,
        rpc_url: url,
        fetched_at_utc: new Date().toISOString(),
        sha256: crypto.createHash("sha256").update(rawText).digest("hex"),
      };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error(`Solana RPC call ${method} failed`);
}

export async function inspectMintOnChain(mintAddress, network = "mainnet") {
  if (!isValidSolanaPubkey(mintAddress)) {
    throw new Error(`Invalid Solana mint address: ${mintAddress}`);
  }
  const { result, rpc_url, fetched_at_utc, sha256 } = await solanaRpcCall(
    "getAccountInfo",
    [mintAddress, { encoding: "base64", commitment: "confirmed" }],
    network
  );
  const val = result && result.value;
  if (!val || !Array.isArray(val.data) || typeof val.data[0] !== "string") {
    return {
      mint: mintAddress,
      rpc_found: false,
      valid_mint: false,
      slot: result?.context?.slot ?? null,
      provenance: { source: "Solana RPC", rpc_url, method: "getAccountInfo", fetched_at_utc, sha256 },
    };
  }
  const decoded = parseSplMintAccountBase64(val.data[0], val.owner);
  return {
    mint: mintAddress,
    rpc_found: true,
    ...decoded,
    slot: result?.context?.slot ?? null,
    provenance: { source: "Solana RPC", rpc_url, method: "getAccountInfo", fetched_at_utc, sha256 },
  };
}

export async function fetchWalletHoldingsOnChain(walletAddress, network = "mainnet") {
  if (!isValidSolanaPubkey(walletAddress)) {
    throw new Error(`Invalid Solana wallet address: ${walletAddress}`);
  }
  const [balRes, splRes, t22Res] = await Promise.all([
    solanaRpcCall("getBalance", [walletAddress, { commitment: "confirmed" }], network),
    solanaRpcCall(
      "getTokenAccountsByOwner",
      [walletAddress, { programId: SPL_TOKEN_PROGRAM }, { encoding: "jsonParsed", commitment: "confirmed" }],
      network
    ),
    solanaRpcCall(
      "getTokenAccountsByOwner",
      [walletAddress, { programId: TOKEN_2022_PROGRAM }, { encoding: "jsonParsed", commitment: "confirmed" }],
      network
    ).catch(() => ({ result: { value: [] }, rpc_url: null, fetched_at_utc: new Date().toISOString(), sha256: null })),
  ]);

  const lamports = Number(balRes.result?.value || 0);
  const solBalance = lamports / 1e9;
  const holdingsByMint = new Map();

  for (const [programLabel, res] of [
    ["SPL-Token", splRes],
    ["Token-2022", t22Res],
  ]) {
    for (const acc of res.result?.value || []) {
      const info = acc?.account?.data?.parsed?.info;
      const ta = info?.tokenAmount;
      if (!info?.mint || !ta) continue;
      const ui = Number(ta.uiAmount || 0);
      if (ui <= 0) continue;
      const prev = holdingsByMint.get(info.mint) || {
        mint: info.mint,
        ui_amount: 0,
        decimals: Number(ta.decimals || 0),
        token_program: programLabel,
      };
      prev.ui_amount += ui;
      holdingsByMint.set(info.mint, prev);
    }
  }

  return {
    wallet: walletAddress,
    network,
    slot: balRes.result?.context?.slot ?? null,
    sol_balance: solBalance,
    token_holdings: [...holdingsByMint.values()],
    provenance: [
      { source: "Solana RPC", method: "getBalance", rpc_url: balRes.rpc_url, fetched_at_utc: balRes.fetched_at_utc, sha256: balRes.sha256 },
      { source: "Solana RPC", method: "getTokenAccountsByOwner(SPL)", rpc_url: splRes.rpc_url, fetched_at_utc: splRes.fetched_at_utc, sha256: splRes.sha256 },
    ],
  };
}

/**
 * Build an unsigned legacy Solana transaction containing an on-chain Memo guardrail receipt
 * and dry-run it via live `simulateTransaction` (sigVerify=false, $0 spend, zero private keys).
 */
export async function simulateGuardrailMemoTx({ feePayerPubkey, memoText, network = "mainnet" }) {
  if (!isValidSolanaPubkey(feePayerPubkey)) {
    throw new Error(`Invalid feePayerPubkey: ${feePayerPubkey}`);
  }
  const bhRes = await solanaRpcCall("getLatestBlockhash", [{ commitment: "confirmed" }], network);
  const blockhash = bhRes.result?.value?.blockhash;
  if (!blockhash) throw new Error("Failed to fetch recent Solana blockhash");

  const payerBytes = base58Decode(feePayerPubkey);
  const memoProgBytes = base58Decode(MEMO_PROGRAM_ID);
  const bhBytes = base58Decode(blockhash);
  const memoData = Buffer.from(String(memoText).slice(0, 220), "utf8");

  // Legacy Message: header [1 sig, 0 ro-signed, 1 ro-unsigned], 2 account keys, blockhash, 1 instruction
  const message = Buffer.concat([
    Buffer.from([1, 0, 1]),
    encodeCompactU16(2),
    payerBytes,
    memoProgBytes,
    bhBytes,
    encodeCompactU16(1),
    Buffer.from([1]), // programIdIndex = 1 (MemoSq4...)
    encodeCompactU16(1),
    Buffer.from([0]), // accountIndex 0 = feePayer
    encodeCompactU16(memoData.length),
    memoData,
  ]);

  // Wire Transaction: 1 placeholder 64-byte signature (sigVerify=false simulation) + message
  const wireTx = Buffer.concat([encodeCompactU16(1), Buffer.alloc(64), message]);
  const txBase64 = wireTx.toString("base64");

  const simRes = await solanaRpcCall(
    "simulateTransaction",
    [txBase64, { encoding: "base64", sigVerify: false, replaceRecentBlockhash: true, commitment: "confirmed" }],
    network
  );
  const simVal = simRes.result?.value || {};
  return {
    network,
    fee_payer: feePayerPubkey,
    blockhash,
    slot: simRes.result?.context?.slot ?? bhRes.result?.context?.slot ?? null,
    memo_text: memoData.toString("utf8"),
    simulation_ok: simVal.err === null,
    simulation_err: simVal.err ?? null,
    units_consumed: simVal.unitsConsumed ?? null,
    logs: simVal.logs || [],
    wire_tx_bytes: wireTx.length,
    provenance: {
      source: "Solana RPC",
      rpc_url: simRes.rpc_url,
      method: "getLatestBlockhash + simulateTransaction",
      fetched_at_utc: simRes.fetched_at_utc,
      sha256: simRes.sha256,
    },
  };
}
