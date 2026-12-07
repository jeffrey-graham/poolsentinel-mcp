import { evaluateFirewallPolicy, predictEnsemble } from "./inference.mjs";

const SPL_TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
const TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";
const STABLECOIN_MINTS = new Set([
  "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
  "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",
  "2b1kV6DkPAnxd5ixfnxCpjxmKwqjjaYmCZfHsFu24GXo",
  "USDSwr9ApdHk5bvJKMjzff41FfuX8bSxdKcR81vTwcA",
]);
const SOLANA_RPC_ENDPOINTS = [
  "https://solana-rpc.publicnode.com",
  "https://api.mainnet-beta.solana.com",
];
const BASE58_RE = /^[1-9A-HJ-NP-Za-km-z]{32,44}$/;

const state = {
  snapshot: null,
  model: null,
  scoredPools: [],
  byAddress: new Map(),
  activeFilter: "all",
  selectedPoolAddress: null,
  localMcpOnline: false,
  localMcpLiveKey: false,
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = String(v);
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, String(v));
  }
  for (const ch of children.flat()) {
    if (ch == null) continue;
    node.appendChild(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  }
  return node;
}

function fmtUsd(v) {
  const n = Number(v || 0);
  if (!Number.isFinite(n) || n === 0) return "$0";
  const abs = Math.abs(n);
  const sign = n < 0 ? "-" : "";
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(1)}K`;
  if (abs >= 1) return `${sign}$${abs.toFixed(2)}`;
  if (abs >= 0.0001) return `${sign}$${abs.toFixed(5)}`;
  return `${sign}$${abs.toExponential(2)}`;
}

function fmtPct(v, digits = 1) {
  const n = Number(v || 0);
  if (!Number.isFinite(n)) return "0.0%";
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}%`;
}

function verdictBadge(verdict) {
  const cls =
    verdict === "ALLOW"
      ? "badge badge-allow"
      : verdict === "CAP_SIZE"
        ? "badge badge-cap"
        : verdict === "QUARANTINE"
          ? "badge badge-quarantine"
          : "badge badge-block";
  return el("span", { class: cls, text: verdict });
}

function authBadge(rpc) {
  if (!rpc || !rpc.valid_mint) return el("span", { class: "badge badge-neutral", text: "RPC Unchecked" });
  const tags = [];
  if (rpc.mint_authority_active) tags.push("MINT");
  if (rpc.freeze_authority_active) tags.push("FREEZE");
  const prog = rpc.token_program === "Token-2022" ? "T22" : "SPL";
  if (tags.length === 0) {
    return el("span", { class: "badge badge-allow", text: `${prog} · Revoked` });
  }
  return el("span", { class: "badge badge-quarantine", text: `${prog} · ${tags.join("+")}` });
}

function setActiveTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${tabId}`);
  });
}

async function detectLocalMcp() {
  const pill = document.getElementById("pill-mode");
  if (window.location.hostname !== "127.0.0.1" && window.location.hostname !== "localhost") {
    pill.textContent = "Verified Snapshot + Live Solana RPC";
    return;
  }
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 800);
  try {
    const resp = await fetch("http://127.0.0.1:8787/api/health", { signal: ctrl.signal });
    if (resp.ok) {
      const data = await resp.json();
      if (data.status === "ok") {
        state.localMcpOnline = true;
        state.localMcpLiveKey = Boolean(data.live_coingecko_key);
        pill.textContent = state.localMcpLiveKey
          ? "Mode 2: Local MCP + Live CoinGecko Key"
          : "Mode 2: Local MCP Server (:8787)";
        return;
      }
    }
  } catch {
    // Local MCP HTTP server not started; fall back cleanly to standalone mode
  } finally {
    clearTimeout(timer);
  }
  pill.textContent = "Verified Snapshot + Live Solana RPC";
}

function populatePoolSelects() {
  const fwSelect = document.getElementById("fw-pool");
  const memoSelect = document.getElementById("memo-pool");
  fwSelect.replaceChildren();
  memoSelect.replaceChildren();

  const sortedForSelect = [...state.scoredPools].sort((a, b) => {
    const rank = { ALLOW: 0, CAP_SIZE: 1, QUARANTINE: 2, HARD_BLOCK: 3 };
    return (
      (rank[a.firewall.verdict] ?? 4) - (rank[b.firewall.verdict] ?? 4) ||
      Number(b.pool.volume_usd?.h24 || 0) - Number(a.pool.volume_usd?.h24 || 0)
    );
  });

  for (const item of sortedForSelect) {
    const p = item.pool;
    const label = `${p.name} [${p.dex_name}] — ${item.firewall.verdict} (${(item.ml.crash_prob_24h * 100).toFixed(1)}% ML)`;
    fwSelect.appendChild(el("option", { value: p.pool_address, text: label }));
    memoSelect.appendChild(el("option", { value: p.pool_address, text: label }));
  }

  const defaultSol =
    state.scoredPools.find((x) => x.pool.base_symbol === "SOL" && x.firewall.verdict === "ALLOW") ||
    sortedForSelect[0];
  if (defaultSol) {
    state.selectedPoolAddress = defaultSol.pool.pool_address;
    fwSelect.value = state.selectedPoolAddress;
    memoSelect.value = state.selectedPoolAddress;
  }
}

function renderKpis() {
  const summary = state.snapshot.summary || {};
  const spamCount = state.scoredPools.filter((x) => x.firewall.is_phantom_spam_tvl).length;
  const allowCount = state.scoredPools.filter((x) => x.firewall.verdict === "ALLOW").length;
  const ens = state.model.metrics?.oof_ensemble_calibrated || {};

  document.getElementById("pill-slot").textContent = `Solana Slot ${Number(summary.solana_rpc_slot || 0).toLocaleString()}`;
  document.getElementById("pill-auc").textContent = `OOF ROC-AUC ${Number(ens.roc_auc || 0).toFixed(4)}`;

  document.getElementById("kpi-pools").textContent = String(state.scoredPools.length);
  document.getElementById("kpi-pools-sub").textContent = `${allowCount} ALLOW · ${summary.total_discovered_pools || state.scoredPools.length} discovered`;
  document.getElementById("kpi-spam").textContent = String(spamCount);
  document.getElementById("kpi-rpc").textContent = String(summary.unique_mints_verified_on_solana_rpc || 0);
  document.getElementById("kpi-rpc-sub").textContent = `${summary.mints_with_active_mint_authority || 0} mint · ${summary.mints_with_active_freeze_authority || 0} freeze · ${summary.mints_token_2022 || 0} T22`;
  document.getElementById("kpi-roc").textContent = Number(ens.roc_auc || 0).toFixed(4);
  document.getElementById("kpi-roc-sub").textContent = `PR-AUC ${Number(ens.pr_auc || 0).toFixed(3)} · ECE ${Number(ens.ece_10bin || 0).toFixed(4)}`;
}

function renderScoutTable() {
  const query = (document.getElementById("scout-search").value || "").trim().toLowerCase();
  const sortBy = document.getElementById("scout-sort").value;
  const tbody = document.getElementById("scout-tbody");
  tbody.replaceChildren();

  let rows = state.scoredPools.filter((item) => {
    const p = item.pool;
    const rpc = p.solana_rpc || {};
    if (state.activeFilter === "allow" && item.firewall.verdict !== "ALLOW") return false;
    if (state.activeFilter === "spam" && !item.firewall.is_phantom_spam_tvl) return false;
    if (state.activeFilter === "highrisk" && item.ml.crash_prob_24h < 0.55) return false;
    if (state.activeFilter === "auth" && !(rpc.mint_authority_active || rpc.freeze_authority_active)) return false;

    if (query) {
      const hay = `${p.name || ""} ${p.base_symbol || ""} ${p.dex_name || ""} ${p.pool_address || ""} ${p.base_mint || ""}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  rows.sort((a, b) => {
    if (sortBy === "verdict_vol") {
      const rank = { ALLOW: 0, CAP_SIZE: 1, QUARANTINE: 2, HARD_BLOCK: 3 };
      return (
        (rank[a.firewall.verdict] ?? 4) - (rank[b.firewall.verdict] ?? 4) ||
        Number(b.pool.volume_usd?.h24 || 0) - Number(a.pool.volume_usd?.h24 || 0)
      );
    }
    if (sortBy === "risk_desc") return b.ml.crash_prob_24h - a.ml.crash_prob_24h;
    if (sortBy === "vol_desc") return Number(b.pool.volume_usd?.h24 || 0) - Number(a.pool.volume_usd?.h24 || 0);
    if (sortBy === "res_desc") return Number(b.pool.reserve_in_usd || 0) - Number(a.pool.reserve_in_usd || 0);
    return a.ml.crash_prob_24h - b.ml.crash_prob_24h || Number(b.pool.volume_usd?.h24 || 0) - Number(a.pool.volume_usd?.h24 || 0);
  });

  document.getElementById("scout-count-badge").textContent = `${rows.length} / ${state.scoredPools.length} pools`;

  const displayRows = rows.slice(0, 120);
  for (const item of displayRows) {
    const p = item.pool;
    const chg24 = Number(p.price_change_percentage?.h24 || 0);
    const chgColor = chg24 >= 0 ? "var(--allow)" : "var(--danger)";
    const probPct = `${(item.ml.crash_prob_24h * 100).toFixed(1)}%`;
    const probColor =
      item.ml.crash_prob_24h >= 0.55
        ? "var(--danger)"
        : item.ml.crash_prob_24h >= 0.30
          ? "var(--warn)"
          : "var(--allow)";

    const pairCell = el(
      "td",
      {},
      el("div", { style: { fontWeight: "700" }, text: p.name || p.base_symbol }),
      el("div", {
        style: { fontSize: "11px", color: "var(--muted)", fontFamily: "var(--mono)" },
        text: `${p.base_mint ? `${p.base_mint.slice(0, 6)}…${p.base_mint.slice(-4)}` : p.pool_address.slice(0, 10)} · ${fmtUsd(p.base_token_price_usd)}`,
      })
    );

    const tr = el(
      "tr",
      {
        onClick: () => {
          state.selectedPoolAddress = p.pool_address;
          document.getElementById("fw-pool").value = p.pool_address;
          document.getElementById("memo-pool").value = p.pool_address;
          document.getElementById("fw-quote").value = "";
          runFirewallUi();
          renderMemoUi(p.pool_address);
          setActiveTab("firewall");
        },
      },
      pairCell,
      el("td", { text: p.dex_name || "Solana DEX" }),
      el("td", {}, verdictBadge(item.firewall.verdict)),
      el("td", { class: "num", style: { color: probColor, fontWeight: "700" }, text: probPct }),
      el("td", { class: "num", text: fmtUsd(p.reserve_in_usd) }),
      el("td", { class: "num", text: fmtUsd(p.volume_usd?.h24) }),
      el("td", { class: "num", style: { color: chgColor }, text: fmtPct(chg24, 1) }),
      el("td", { class: "num", text: fmtUsd(item.firewall.max_safe_trade_usd) }),
      el("td", {}, authBadge(p.solana_rpc))
    );
    tbody.appendChild(tr);
  }

  if (displayRows.length === 0) {
    tbody.appendChild(
      el(
        "tr",
        {},
        el("td", {
          colspan: "9",
          style: { textAlign: "center", color: "var(--muted)", padding: "24px" },
          text: "No Solana pools match the current filter.",
        })
      )
    );
  }
}

function runFirewallUi() {
  const addr = document.getElementById("fw-pool").value;
  const item = state.byAddress.get(addr);
  const out = document.getElementById("fw-output");
  out.replaceChildren();
  if (!item) return;

  const tradeSizeUsd = Math.max(1, Number(document.getElementById("fw-size").value || 2500));
  const rawQuote = document.getElementById("fw-quote").value.trim();
  const quotedPriceUsd = rawQuote !== "" && Number.isFinite(Number(rawQuote)) ? Number(rawQuote) : null;
  const maxSlippagePct = Math.max(0.1, Number(document.getElementById("fw-slip").value || 2.0));

  const fw = evaluateFirewallPolicy(item.pool, item.ml, {
    tradeSizeUsd,
    quotedPriceUsd,
    maxSlippagePct,
    maxQuoteGapPct: 3.0,
  });
  const p = item.pool;

  const actionText =
    fw.verdict === "ALLOW"
      ? `PROCEED — Execute ${fmtUsd(tradeSizeUsd)} swap on ${p.dex_name} with <= ${maxSlippagePct}% slippage guard.`
      : fw.verdict === "CAP_SIZE"
        ? `CAP SIZE — Split or reduce swap to <= ${fmtUsd(fw.max_safe_trade_usd)} (requested ${fmtUsd(tradeSizeUsd)} implies ${fw.est_price_impact_pct}% AMM impact).`
        : fw.verdict === "QUARANTINE"
          ? `QUARANTINE — Elevated ML crash hazard (${(item.ml.crash_prob_24h * 100).toFixed(1)}%) or on-chain authority/wash anomaly. Experimental cap ${fmtUsd(fw.max_safe_trade_usd)}.`
          : `HARD BLOCK — Do NOT sign swap. Hard execution-safety invariant breached.`;

  const verdictColor =
    fw.verdict === "ALLOW"
      ? "var(--allow)"
      : fw.verdict === "CAP_SIZE"
        ? "var(--warn)"
        : fw.verdict === "QUARANTINE"
          ? "#fb923c"
          : "var(--danger)";

  const openMemoBtn = el("button", {
    class: "btn-secondary",
    type: "button",
    text: "Open Grounded Due-Diligence Memo →",
    onClick: () => {
      document.getElementById("memo-pool").value = p.pool_address;
      renderMemoUi(p.pool_address);
      setActiveTab("memo");
    },
  });

  const banner = el(
    "div",
    { class: "verdict-banner", style: { borderColor: verdictColor } },
    el(
      "div",
      { class: "verdict-headline" },
      el("div", { class: "verdict-big", style: { color: verdictColor }, text: `${fw.verdict} · Risk ${fw.risk_score_0_100}/100` }),
      openMemoBtn
    ),
    el("div", { style: { fontSize: "13.5px", color: "var(--text)" }, text: actionText }),
    el(
      "div",
      { class: "kv-grid" },
      el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "ML 24h Crash Prob" }), el("div", { class: "kv-v", text: `${(item.ml.crash_prob_24h * 100).toFixed(2)}%` })),
      el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Max Safe Trade (2% Cap)" }), el("div", { class: "kv-v", text: fmtUsd(fw.max_safe_trade_usd) })),
      el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Est. AMM Price Impact" }), el("div", { class: "kv-v", text: `${fw.est_price_impact_pct.toFixed(2)}%` })),
      el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "CoinGecko Onchain Spot" }), el("div", { class: "kv-v", text: fmtUsd(p.base_token_price_usd) })),
      el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Quote Divergence vs Spot" }), el("div", { class: "kv-v", text: quotedPriceUsd != null ? `${fw.quote_gap_vs_pool_pct.toFixed(2)}%` : "0.00% (spot)" })),
      el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Reported Reserve / 24h Vol" }), el("div", { class: "kv-v", text: `${fmtUsd(p.reserve_in_usd)} / ${fmtUsd(p.volume_usd?.h24)}` }))
    )
  );

  const list = el("ul", { class: "finding-list" });
  for (const hb of fw.hard_blocks) {
    list.appendChild(el("li", { class: "finding-item finding-block", text: `HARD BLOCK — ${hb}` }));
  }
  for (const w of fw.warnings) {
    list.appendChild(el("li", { class: "finding-item finding-warn", text: `WARNING — ${w}` }));
  }
  if (fw.hard_blocks.length === 0 && fw.warnings.length === 0) {
    list.appendChild(
      el("li", {
        class: "finding-item finding-ok",
        text: `PASS — All hard invariants satisfied: healthy reserve-to-volume ratio, spot-aligned quote, Solana RPC authorities verified (${p.solana_rpc?.token_program || "SPL-Token"}), and low 24h ML crash hazard.`,
      })
    );
  }

  out.appendChild(banner);
  out.appendChild(list);
}

function applyFirewallPreset(preset) {
  const pools = state.scoredPools;
  const fwPool = document.getElementById("fw-pool");
  const fwSize = document.getElementById("fw-size");
  const fwQuote = document.getElementById("fw-quote");
  const fwSlip = document.getElementById("fw-slip");

  if (preset === "safe_sol") {
    const target = pools.find((x) => x.pool.base_symbol === "SOL" && x.firewall.verdict === "ALLOW") || pools.find((x) => x.firewall.verdict === "ALLOW");
    if (target) fwPool.value = target.pool.pool_address;
    fwSize.value = "2500";
    fwQuote.value = "";
    fwSlip.value = "2.0";
  } else if (preset === "bad_quote") {
    const target = pools.find((x) => x.pool.base_symbol === "SOL" && x.firewall.verdict === "ALLOW") || pools[0];
    if (target) {
      fwPool.value = target.pool.pool_address;
      fwSize.value = "2500";
      fwQuote.value = (Number(target.pool.base_token_price_usd || 100) * 1.095).toFixed(4);
      fwSlip.value = "2.0";
    }
  } else if (preset === "spam_tvl") {
    const target =
      pools.find((x) => x.firewall.is_phantom_spam_tvl && (x.pool.base_symbol || "").toUpperCase().includes("SPCX")) ||
      pools.find((x) => x.firewall.is_phantom_spam_tvl);
    if (target) fwPool.value = target.pool.pool_address;
    fwSize.value = "1000";
    fwQuote.value = "";
    fwSlip.value = "2.0";
  } else if (preset === "oversize") {
    const target =
      pools.find((x) => x.firewall.verdict === "ALLOW" && Number(x.pool.reserve_in_usd || 0) < 5_000_000) ||
      pools.find((x) => x.firewall.verdict === "ALLOW");
    if (target) fwPool.value = target.pool.pool_address;
    fwSize.value = "250000";
    fwQuote.value = "";
    fwSlip.value = "2.0";
  }
  runFirewallUi();
}

function buildSparklineSvg(values) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 360 72");
  svg.setAttribute("width", "100%");
  svg.setAttribute("height", "72");
  svg.style.display = "block";
  svg.style.background = "var(--bg)";
  svg.style.border = "1px solid var(--border)";
  svg.style.borderRadius = "8px";
  svg.style.marginBottom = "14px";

  const clean = (values || []).map(Number).filter((v) => Number.isFinite(v) && v > 0);
  if (clean.length < 2) return svg;

  const min = Math.min(...clean);
  const max = Math.max(...clean);
  const span = Math.max(1e-12, max - min);
  const pts = clean
    .map((v, i) => {
      const x = 10 + (i / (clean.length - 1)) * 340;
      const y = 62 - ((v - min) / span) * 50;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const up = clean[clean.length - 1] >= clean[0];
  const poly = document.createElementNS(ns, "polyline");
  poly.setAttribute("fill", "none");
  poly.setAttribute("stroke", up ? "#14f195" : "#f43f5e");
  poly.setAttribute("stroke-width", "2.2");
  poly.setAttribute("points", pts);
  svg.appendChild(poly);
  return svg;
}

function renderBarRow(label, pctValue, colorOverride = null) {
  const fill = el("div", {
    class: "bar-fill",
    style: {
      width: `${Math.max(1, Math.min(100, pctValue))}%`,
      background: colorOverride || undefined,
    },
  });
  return el(
    "div",
    { class: "bar-row" },
    el("span", { text: label }),
    el("div", { class: "bar-track" }, fill),
    el("span", { class: "num", text: `${pctValue.toFixed(1)}%` })
  );
}

function renderMemoUi(poolAddress) {
  const item = state.byAddress.get(poolAddress) || state.scoredPools[0];
  if (!item) return;
  const p = item.pool;
  const ml = item.ml;
  const fw = item.firewall;
  const rpc = p.solana_rpc || {};
  const th = p.top_holders || {};
  const ts = p.trade_stats || {};
  const pc = p.price_change_percentage || {};
  const tx24 = p.transactions?.h24 || {};
  const buys24 = Number(tx24.buys || 0);
  const sells24 = Number(tx24.sells || 0);
  const buyPct = buys24 + sells24 > 0 ? (100 * buys24) / (buys24 + sells24) : 50;
  const solRef = state.snapshot.ref_prices?.solana || null;

  const lines = [
    `# PoolSentinel Grounded Dossier: ${p.base_symbol} (${p.name})`,
    `Verdict: ${fw.verdict} | Risk Score: ${fw.risk_score_0_100}/100 | ML 24h Crash Prob: ${(ml.crash_prob_24h * 100).toFixed(2)}%`,
    ``,
    `## 1. Market & Liquidity Telemetry (Data by CoinGecko)`,
    `- Pool Address:  ${p.pool_address} (${p.dex_name})`,
    `- Base Mint:     ${p.base_mint || "N/A"}`,
    `- Spot Price:    ${fmtUsd(p.base_token_price_usd)} (1h: ${fmtPct(pc.h1, 2)}, 6h: ${fmtPct(pc.h6, 2)}, 24h: ${fmtPct(pc.h24, 2)})`,
    `- Reserve / Vol: ${fmtUsd(p.reserve_in_usd)} reserve | ${fmtUsd(p.volume_usd?.h24)} 24h vol | FDV ${fmtUsd(p.fdv_usd)}`,
    `- Safe Cap (2%): ${fmtUsd(fw.max_safe_trade_usd)} max single swap`,
    p.cex_reference?.current_price
      ? `- CEX Oracle:    ${fmtUsd(p.cex_reference.current_price)} (${p.coingecko_coin_id}, gap ${fw.dex_vs_cex_gap_pct?.toFixed(2) ?? "0.00"}%)`
      : `- CEX Oracle:    Not listed on major CoinGecko CEX market index`,
    ``,
    `## 2. Solana Mainnet RPC Verification (Slot ${state.snapshot.summary?.solana_rpc_slot})`,
    `- Token Program: ${rpc.token_program || "SPL-Token"}${rpc.has_extensions ? " (Token-2022 Extensions)" : ""}`,
    `- Mint Auth:     ${rpc.mint_authority_active ? `ACTIVE (${rpc.mint_authority})` : "REVOKED (immutable supply)"}`,
    `- Freeze Auth:   ${rpc.freeze_authority_active ? `ACTIVE (${rpc.freeze_authority})` : "REVOKED"}`,
    ``,
    `## 3. Why Did It Move? & Microstructure Forensics`,
    `- Order Flow:    ${buys24.toLocaleString()} buys vs ${sells24.toLocaleString()} sells (${buyPct.toFixed(1)}% buy count)`,
    `- Top Holders:   Top-1 Non-LP ${Number(th.top1_non_lp_pct || 0).toFixed(2)}% | Top-10 Non-LP ${Number(th.top10_non_lp_pct || 0).toFixed(2)}% | HHI ${Number(th.hhi_non_lp || 0).toFixed(4)}`,
    ts.n_trades
      ? `- Trade Tape:    ${ts.n_trades} recent tx · ${ts.unique_wallets} unique wallets (${(ts.wallet_diversity_ratio * 100).toFixed(1)}% diversity) · ${(ts.buy_vol_share * 100).toFixed(1)}% buy USD share`
      : `- Trade Tape:    Aggregated via CoinGecko pool transaction telemetry`,
    solRef
      ? `- Ecosystem Ref: SOL ${fmtUsd(solRef.current_price)} (${fmtPct(solRef.price_change_24h, 2)} 24h)`
      : `- Ecosystem Ref: Solana mainnet DEX snapshot`,
    ``,
    `## 4. Cryptographic SHA-256 Provenance`,
    `- Snapshot UTC:  ${state.snapshot.summary?.fetched_at_utc}`,
    `- Pool SHA-256:  ${p.source_digest || "N/A"}`,
    `- OHLCV SHA-256: ${p.ohlcv_digest || "N/A"}`,
    `- Holders Hash:  ${th.digest || "N/A"}`,
  ];

  document.getElementById("memo-text").textContent = lines.join("\n");

  const box = document.getElementById("memo-breakdown");
  box.replaceChildren();

  if (Array.isArray(p.sparkline_24h) && p.sparkline_24h.length >= 2) {
    box.appendChild(el("div", { style: { fontSize: "11px", color: "var(--muted)", marginBottom: "6px", textTransform: "uppercase" }, text: "24-Hour CoinGecko Hourly Close Sparkline" }));
    box.appendChild(buildSparklineSvg(p.sparkline_24h));
  }

  box.appendChild(el("div", { style: { fontSize: "11px", color: "var(--muted)", marginBottom: "8px", textTransform: "uppercase" }, text: "3-Paradigm Ensemble Crash Probabilities" }));
  box.appendChild(renderBarRow("LightGBM GBDT (35%)", ml.components.lgbm * 100));
  box.appendChild(renderBarRow("Neural MLP 2-Seed (15%)", ml.components.neural_mlp * 100));
  box.appendChild(renderBarRow("L2 Logistic Linear (50%)", ml.components.linear * 100));
  const calColor = ml.crash_prob_24h >= 0.55 ? "var(--danger)" : ml.crash_prob_24h >= 0.3 ? "var(--warn)" : "var(--allow)";
  box.appendChild(renderBarRow("Platt Calibrated Final", ml.crash_prob_24h * 100, calColor));

  const provGrid = el(
    "div",
    { class: "kv-grid", style: { marginTop: "16px" } },
    el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Verdict" }), el("div", { class: "kv-v" }, verdictBadge(fw.verdict))),
    el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Solana Authority" }), el("div", { class: "kv-v" }, authBadge(rpc))),
    el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "GT Metadata Score" }), el("div", { class: "kv-v", text: `${Number(p.token_info?.gt_score || 0).toFixed(1)} / 100` }))
  );
  box.appendChild(provGrid);
}

async function solanaRpcBrowser(method, params, customRpc = "") {
  const endpoints = customRpc ? [customRpc, ...SOLANA_RPC_ENDPOINTS] : SOLANA_RPC_ENDPOINTS;
  let lastErr = null;
  for (const endpoint of endpoints) {
    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const json = await resp.json();
      if (json.error) throw new Error(json.error.message || JSON.stringify(json.error));
      return { endpoint, result: json.result };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("All Solana RPC endpoints failed");
}

function renderWalletAuditResult(out, data, sourceLabel) {
  out.replaceChildren();
  const compliant = data.policy_status === "COMPLIANT";
  const bannerColor = compliant ? "var(--allow)" : "var(--warn)";

  out.appendChild(
    el(
      "div",
      { class: "verdict-banner", style: { borderColor: bannerColor } },
      el(
        "div",
        { class: "verdict-headline" },
        el("div", {
          class: "verdict-big",
          style: { color: bannerColor },
          text: `${data.policy_status} · ${fmtUsd(data.total_value_usd)}`,
        }),
        el("span", { class: "badge badge-neutral", text: `${sourceLabel} · Slot ${Number(data.slot || 0).toLocaleString()}` })
      ),
      el(
        "div",
        { class: "kv-grid" },
        el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Total Priced Value" }), el("div", { class: "kv-v", text: fmtUsd(data.total_value_usd) })),
        el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Stablecoin Runway" }), el("div", { class: "kv-v", text: `${Number(data.stablecoin_pct || 0).toFixed(2)}%` })),
        el("div", { class: "kv-box" }, el("div", { class: "kv-k", text: "Positions Detected" }), el("div", { class: "kv-v", text: String((data.positions || []).length) }))
      )
    )
  );

  const list = el("ul", { class: "finding-list" });
  for (const b of data.breaches || []) {
    list.appendChild(el("li", { class: "finding-item finding-block", text: `POLICY BREACH — ${b}` }));
  }
  for (const act of data.rebalance_plan || []) {
    list.appendChild(el("li", { class: "finding-item finding-warn", text: `REBALANCE ACTION — ${act}` }));
  }
  if (!data.breaches?.length) {
    list.appendChild(el("li", { class: "finding-item finding-ok", text: "COMPLIANT — Wallet satisfies single-token concentration cap and stablecoin runway floor." }));
  }
  out.appendChild(list);

  const tbody = el("tbody");
  for (const pos of (data.positions || []).slice(0, 15)) {
    tbody.appendChild(
      el(
        "tr",
        {},
        el("td", { style: { fontWeight: "700" }, text: pos.symbol }),
        el("td", { style: { fontFamily: "var(--mono)", color: "var(--muted)" }, text: `${pos.mint.slice(0, 6)}…${pos.mint.slice(-4)}` }),
        el("td", { text: pos.token_program }),
        el("td", { class: "num", text: Number(pos.ui_amount || 0).toLocaleString(undefined, { maximumFractionDigits: 4 }) }),
        el("td", { class: "num", text: pos.price_usd > 0 ? fmtUsd(pos.price_usd) : "Unpriced" }),
        el("td", { class: "num", text: fmtUsd(pos.value_usd) }),
        el("td", { class: "num", text: `${Number(pos.weight_pct || 0).toFixed(2)}%` })
      )
    );
  }
  out.appendChild(
    el(
      "div",
      { class: "table-wrap", style: { marginTop: "14px" } },
      el(
        "table",
        {},
        el(
          "thead",
          {},
          el(
            "tr",
            {},
            el("th", { text: "Asset" }),
            el("th", { text: "Mint" }),
            el("th", { text: "Program" }),
            el("th", { class: "num", text: "Balance" }),
            el("th", { class: "num", text: "Price" }),
            el("th", { class: "num", text: "Value USD" }),
            el("th", { class: "num", text: "Weight" })
          )
        ),
        tbody
      )
    )
  );
}

async function runWalletAuditUi() {
  const pubkey = (document.getElementById("wallet-pubkey").value || "").trim();
  const maxSingleTokenPct = Math.max(5, Math.min(100, Number(document.getElementById("wallet-cap").value || 40)));
  const minStablecoinPct = Math.max(0, Math.min(100, Number(document.getElementById("wallet-stable").value || 20)));
  const customRpc = (document.getElementById("wallet-rpc")?.value || "").trim();
  const out = document.getElementById("wallet-output");

  if (!BASE58_RE.test(pubkey)) {
    out.replaceChildren(el("div", { class: "finding-item finding-block", text: "Invalid Base58 Solana public key." }));
    return;
  }

  out.replaceChildren(el("div", { class: "finding-item", text: `Querying live Solana Mainnet RPC for ${pubkey}…` }));

  try {
    if (state.localMcpOnline) {
      const resp = await fetch(`http://127.0.0.1:8787/api/audit-wallet?pubkey=${encodeURIComponent(pubkey)}`);
      if (resp.ok) {
        const data = await resp.json();
        renderWalletAuditResult(out, data, "Local MCP + Live Solana RPC");
        return;
      }
    }

    const balRes = await solanaRpcBrowser("getBalance", [pubkey, { commitment: "confirmed" }], customRpc);
    let splRes = null;
    let t22Res = null;
    let tokenScanLimited = false;
    if (customRpc) {
      try {
        [splRes, t22Res] = await Promise.all([
          solanaRpcBrowser("getTokenAccountsByOwner", [pubkey, { programId: SPL_TOKEN_PROGRAM }, { encoding: "jsonParsed", commitment: "confirmed" }], customRpc),
          solanaRpcBrowser("getTokenAccountsByOwner", [pubkey, { programId: TOKEN_2022_PROGRAM }, { encoding: "jsonParsed", commitment: "confirmed" }], customRpc),
        ]);
      } catch {
        tokenScanLimited = true;
      }
    } else {
      tokenScanLimited = true;
    }

    const solPrice = Number(state.snapshot.ref_prices?.solana?.current_price || 100);
    const mintPrices = new Map();
    for (const item of state.scoredPools) {
      const p = item.pool;
      if (p.base_mint && p.base_token_price_usd > 0) {
        mintPrices.set(p.base_mint, { price: Number(p.base_token_price_usd), symbol: p.base_symbol });
      }
    }
    mintPrices.set("EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v", { price: 1.0, symbol: "USDC" });
    mintPrices.set("Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB", { price: 1.0, symbol: "USDT" });

    const solBal = Number(balRes.result?.value || 0) / 1e9;
    const positions = [
      {
        mint: "So11111111111111111111111111111111111111112",
        symbol: "SOL",
        token_program: "Native",
        ui_amount: solBal,
        price_usd: solPrice,
        value_usd: solBal * solPrice,
        is_stablecoin: false,
      },
    ];

    const appendAccs = (accs, progLabel) => {
      for (const acc of accs || []) {
        const info = acc?.account?.data?.parsed?.info;
        const ui = Number(info?.tokenAmount?.uiAmount || 0);
        if (!info?.mint || ui <= 0) continue;
        const mInfo = mintPrices.get(info.mint);
        const isStable = STABLECOIN_MINTS.has(info.mint);
        const px = isStable ? 1.0 : Number(mInfo?.price || 0);
        positions.push({
          mint: info.mint,
          symbol: mInfo?.symbol || (isStable ? "STABLE" : info.mint.slice(0, 6)),
          token_program: progLabel,
          ui_amount: ui,
          price_usd: px,
          value_usd: ui * px,
          is_stablecoin: isStable,
        });
      }
    };
    appendAccs(splRes?.result?.value, "SPL-Token");
    appendAccs(t22Res?.result?.value, "Token-2022");

    positions.sort((a, b) => b.value_usd - a.value_usd);
    const totalUsd = positions.reduce((a, p) => a + p.value_usd, 0);
    const stableUsd = positions.filter((p) => p.is_stablecoin).reduce((a, p) => a + p.value_usd, 0);
    const stablePct = totalUsd > 0 ? (100 * stableUsd) / totalUsd : 0;

    const enriched = positions.map((p) => ({
      ...p,
      weight_pct: totalUsd > 0 ? (100 * p.value_usd) / totalUsd : 0,
    }));

    const breaches = [];
    const rebalancePlan = [];
    if (totalUsd > 0 && stablePct < minStablecoinPct) {
      const needed = Math.round(((minStablecoinPct - stablePct) / 100) * totalUsd);
      breaches.push(`STABLECOIN_RUNWAY_LOW: Stablecoins are ${stablePct.toFixed(1)}% vs floor ${minStablecoinPct}%.`);
      rebalancePlan.push(`Rotate ~${fmtUsd(needed)} from overweight non-stable holdings into USDC via size-capped tranches.`);
    }
    for (const p of enriched) {
      if (!p.is_stablecoin && p.weight_pct > maxSingleTokenPct) {
        const trim = Math.round(((p.weight_pct - maxSingleTokenPct) / 100) * totalUsd);
        breaches.push(`SINGLE_TOKEN_CONCENTRATION: ${p.symbol} is ${p.weight_pct.toFixed(1)}% vs cap ${maxSingleTokenPct}%.`);
        rebalancePlan.push(`Trim ~${fmtUsd(trim)} of ${p.symbol} (${p.mint}) respecting PoolSentinel's 2% slippage ceiling.`);
      }
    }

    renderWalletAuditResult(
      out,
      {
        slot: balRes.result?.context?.slot || 0,
        total_value_usd: totalUsd,
        stablecoin_pct: stablePct,
        policy_status: breaches.length ? "ACTION_REQUIRED" : "COMPLIANT",
        breaches,
        rebalance_plan: rebalancePlan,
        positions: enriched,
      },
      `Live Browser RPC (${new URL(balRes.endpoint).hostname})`
    );
    if (tokenScanLimited) {
      out.appendChild(
        el("div", {
          class: "finding-item",
          style: { marginTop: "10px", color: "var(--muted)" },
          text: "Browser Public-RPC Scope: Native SOL balance & live slot verified directly from Solana Mainnet. Free CORS public RPCs restrict full SPL/Token-2022 secondary-index scans (getTokenAccountsByOwner); supply a custom RPC URL above or run local MCP mode ('node src/mcp_server.mjs --http --port 8787') for full SPL + Token-2022 indexing.",
        })
      );
    }
  } catch (err) {
    out.replaceChildren(
      el("div", {
        class: "finding-item finding-block",
        text: `Live Solana RPC query failed (${err?.message || String(err)}). Retry or run local MCP mode ('node src/mcp_server.mjs --http --port 8787').`,
      })
    );
  }
}

function renderMcpAndMlTab() {
  const m = state.model.metrics || {};
  const ens = m.oof_ensemble_calibrated || {};
  const box = document.getElementById("ml-metrics-box");
  box.replaceChildren();

  const rows = [
    ["LightGBM GBDT (35% weight)", m.oof_lgb],
    ["2-Seed Neural MLP 48→24 ReLU (15%)", m.oof_mlp],
    ["L2 Logistic Linear (50% weight)", m.oof_linear],
    ["Platt Calibrated 3-Paradigm Ensemble", ens],
  ];

  const tbody = el("tbody");
  for (const [name, stat] of rows) {
    const isBest = name.includes("Ensemble");
    tbody.appendChild(
      el(
        "tr",
        { style: isBest ? { background: "rgba(20, 241, 149, 0.08)", fontWeight: "700" } : {} },
        el("td", { text: name }),
        el("td", { class: "num", text: Number(stat?.roc_auc || 0).toFixed(4) }),
        el("td", { class: "num", text: Number(stat?.pr_auc || 0).toFixed(4) }),
        el("td", { class: "num", text: Number(stat?.brier || 0).toFixed(4) })
      )
    );
  }

  box.appendChild(
    el(
      "div",
      { class: "table-wrap" },
      el(
        "table",
        {},
        el(
          "thead",
          {},
          el(
            "tr",
            {},
            el("th", { text: "Model (Unseen-Pool 5-Fold GroupKFold)" }),
            el("th", { class: "num", text: "ROC-AUC" }),
            el("th", { class: "num", text: "PR-AUC" }),
            el("th", { class: "num", text: "Brier" })
          )
        ),
        tbody
      )
    )
  );
  box.appendChild(
    el("div", {
      style: { fontSize: "12px", color: "var(--muted)", marginTop: "8px", fontFamily: "var(--mono)" },
      text: `Dataset: ${Number(m.n_samples || 0).toLocaleString()} causal hourly samples · ${m.n_unique_pools || 0} pools · Base crash rate ${(Number(m.positive_crash_rate || 0) * 100).toFixed(2)}% · 10-bin ECE ${Number(ens.ece_10bin || 0).toFixed(4)}`,
    })
  );

  const impBox = document.getElementById("ml-importance-bars");
  impBox.replaceChildren();
  const topImp = (state.model.feature_importance || []).slice(0, 10);
  const maxGain = Math.max(1, ...topImp.map((x) => Number(x.gain_pct || 0)));
  for (const row of topImp) {
    const pct = Number(row.gain_pct || 0);
    const fill = el("div", { class: "bar-fill", style: { width: `${Math.max(2, (pct / maxGain) * 100)}%` } });
    impBox.appendChild(
      el(
        "div",
        { class: "bar-row" },
        el("span", { text: row.feature }),
        el("div", { class: "bar-track" }, fill),
        el("span", { class: "num", text: `${pct.toFixed(1)}%` })
      )
    );
  }

  document.getElementById("mcp-config-snippet").textContent = JSON.stringify(
    {
      mcpServers: {
        "poolsentinel-mcp": {
          command: "node",
          args: ["/path/to/poolsentinel-mcp/src/mcp_server.mjs"],
          env: {
            COINGECKO_API_KEY: "CG-YOUR-COINGECKO-KEY",
          },
        },
      },
    },
    null,
    2
  );
}

function wireEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  document.querySelectorAll("#scout-chips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#scout-chips .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.activeFilter = chip.dataset.filter;
      renderScoutTable();
    });
  });

  document.getElementById("scout-search").addEventListener("input", renderScoutTable);
  document.getElementById("scout-sort").addEventListener("change", renderScoutTable);

  document.getElementById("fw-run").addEventListener("click", runFirewallUi);
  document.getElementById("fw-pool").addEventListener("change", () => {
    document.getElementById("fw-quote").value = "";
    runFirewallUi();
  });
  document.querySelectorAll("#fw-presets .chip").forEach((chip) => {
    chip.addEventListener("click", () => applyFirewallPreset(chip.dataset.preset));
  });

  document.getElementById("memo-pool").addEventListener("change", (e) => renderMemoUi(e.target.value));

  document.getElementById("wallet-run").addEventListener("click", runWalletAuditUi);
  document.querySelectorAll("#wallet-presets .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("wallet-pubkey").value = chip.dataset.wallet;
      runWalletAuditUi();
    });
  });
}

async function boot() {
  wireEvents();
  const [snapResp, modResp] = await Promise.all([fetch("./data/snapshot.json"), fetch("./data/model.json")]);
  if (!snapResp.ok || !modResp.ok) {
    throw new Error(`Failed loading grounded data assets (${snapResp.status}/${modResp.status})`);
  }
  state.snapshot = await snapResp.json();
  state.model = await modResp.json();

  state.scoredPools = (state.snapshot.pools || []).map((pool) => {
    const ml = predictEnsemble(state.model, pool.features);
    const firewall = evaluateFirewallPolicy(pool, ml, { tradeSizeUsd: 2500 });
    return { pool, ml, firewall };
  });
  state.byAddress = new Map(state.scoredPools.map((x) => [x.pool.pool_address, x]));

  renderKpis();
  populatePoolSelects();
  renderScoutTable();
  runFirewallUi();
  renderMemoUi(state.selectedPoolAddress);
  renderMcpAndMlTab();
  await detectLocalMcp();
}

boot().catch((err) => {
  const pill = document.getElementById("pill-mode");
  if (pill) pill.textContent = `Boot Error: ${err?.message || String(err)}`;
});
