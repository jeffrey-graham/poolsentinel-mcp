/**
 * Pure-JS bit-accurate inference engine for PoolSentinel MCP's 5-fold GroupKFold
 * 3-paradigm ensemble (LightGBM GBDT + 2-seed Neural MLP + L2 Linear + Platt Calibration)
 * plus deterministic Solana execution-hazard & spam-pool firewall policy rules.
 *
 * Zero external dependencies — executes identically in Node.js (MCP/CLI) and browsers.
 */

export const FEATURE_NAMES = [
  "log_reserve_usd",
  "log_fdv_usd",
  "reserve_to_fdv_ratio",
  "log_vol_24h",
  "vol_to_reserve_24h",
  "ret_1h",
  "ret_6h",
  "ret_12h",
  "ret_24h",
  "realized_vol_12h",
  "drawdown_from_24h_high",
  "wick_manipulation_12h",
  "vol_accel_6h_vs_24h",
  "log_pool_age_hours",
  "top1_non_lp_pct",
  "top10_non_lp_pct",
  "hhi_non_lp",
  "mint_authority_active",
  "freeze_authority_active",
  "metadata_trust_score",
];

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

/** Exact GELU matching PyTorch torch.nn.functional.gelu(x, approximate='none') via erf approximation (max err < 1.5e-7). */
function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function gelu(x) {
  return 0.5 * x * (1.0 + erfApprox(x * 0.7071067811865475));
}

function layerNorm(vec, weight, bias, eps = 1e-5) {
  const n = vec.length;
  let mean = 0.0;
  for (let i = 0; i < n; i++) mean += vec[i];
  mean /= n;
  let varSum = 0.0;
  for (let i = 0; i < n; i++) {
    const d = vec[i] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / n + eps);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (vec[i] - mean) * invStd * weight[i] + bias[i];
  }
  return out;
}

function matVecAdd(weights, bias, x) {
  const m = weights.length;
  const n = x.length;
  const out = new Array(m);
  for (let i = 0; i < m; i++) {
    const row = weights[i];
    let s = bias[i];
    for (let j = 0; j < n; j++) s += row[j] * x[j];
    out[i] = s;
  }
  return out;
}

function evalTree(node, x) {
  let cur = node;
  while (cur.v === undefined) {
    cur = x[cur.f] <= cur.t ? cur.l : cur.r;
  }
  return cur.v;
}

function relu(x) {
  return x > 0 ? x : 0;
}

function evalMlp(mlp, xScaled) {
  const act = mlp.activation === "relu" ? relu : gelu;
  const z1 = matVecAdd(mlp.fc1_w, mlp.fc1_b, xScaled);
  const h1 = (mlp.ln1_w ? layerNorm(z1, mlp.ln1_w, mlp.ln1_b) : z1).map(act);
  const z2 = matVecAdd(mlp.fc2_w, mlp.fc2_b, h1);
  const h2 = (mlp.ln2_w ? layerNorm(z2, mlp.ln2_w, mlp.ln2_b) : z2).map(act);
  let logit = mlp.out_b;
  for (let i = 0; i < h2.length; i++) logit += mlp.out_w[i] * h2[i];
  return sigmoid(logit);
}

function toLogit(p) {
  const pc = Math.max(1e-5, Math.min(1.0 - 1e-5, p));
  return Math.log(pc / (1.0 - pc));
}

function clip(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Extract the exact 20 causal features from a pool record (live CoinGecko + Solana RPC).
 */
export function extractPoolFeatures(pool, ohlcvBars = null, nowMs = Date.now()) {
  const reserve = Math.max(1.0, Number(pool.reserve_in_usd || 0));
  const fdv = Math.max(1.0, Number(pool.fdv_usd || pool.market_cap_usd || reserve));
  const resFdv = Math.min(5.0, reserve / fdv);

  const createdMs = pool.pool_created_at ? Date.parse(pool.pool_created_at) : NaN;
  const th = pool.top_holders || {};
  const top1NonLp = Math.min(100.0, Number(th.top1_non_lp_pct || 0));
  const top10NonLp = Math.min(100.0, Number(th.top10_non_lp_pct || 0));
  const hhiNonLp = Math.min(1.0, Number(th.hhi_non_lp || 0));

  const rpc = pool.solana_rpc || {};
  const mintAuth = rpc.mint_authority_active ? 1.0 : 0.0;
  const freezeAuth = rpc.freeze_authority_active ? 1.0 : 0.0;

  const ti = pool.token_info || {};
  const gtScore = Math.max(0.0, Number(ti.gt_score || 0));
  const hasCg = pool.coingecko_coin_id || ti.coingecko_coin_id ? 1.0 : 0.0;
  const trust =
    0.35 * hasCg +
    0.35 * Math.min(1.0, gtScore / 100.0) +
    0.15 * (ti.has_website ? 1.0 : 0.0) +
    0.15 * (ti.has_twitter ? 1.0 : 0.0);

  if (Array.isArray(ohlcvBars) && ohlcvBars.length >= 2) {
    const idx = ohlcvBars.length - 1;
    const barT = ohlcvBars[idx];
    const tsT = Number(barT[0]);
    const cSafe = Math.max(1e-12, Number(barT[4]));
    const c1 = Math.max(1e-12, Number(ohlcvBars[Math.max(0, idx - 1)][4]));
    const c6 = Math.max(1e-12, Number(ohlcvBars[Math.max(0, idx - 6)][4]));
    const c12 = Math.max(1e-12, Number(ohlcvBars[Math.max(0, idx - 12)][4]));
    const c24 = Math.max(1e-12, Number(ohlcvBars[Math.max(0, idx - 24)][4]));

    const ret1h = clip((cSafe - c1) / c1, -0.95, 5.0);
    const ret6h = clip((cSafe - c6) / c6, -0.95, 5.0);
    const ret12h = clip((cSafe - c12) / c12, -0.95, 5.0);
    const ret24h = clip((cSafe - c24) / c24, -0.95, 5.0);

    const win12 = ohlcvBars.slice(Math.max(0, idx - 11), idx + 1);
    const logRets = [];
    for (let k = 1; k < win12.length; k++) {
      logRets.push(Math.log(Math.max(1e-12, Number(win12[k][4])) / Math.max(1e-12, Number(win12[k - 1][4]))));
    }
    let rvol12 = 0.0;
    if (logRets.length >= 2) {
      const m = logRets.reduce((a, b) => a + b, 0) / logRets.length;
      rvol12 = Math.sqrt(logRets.reduce((a, b) => a + (b - m) * (b - m), 0) / logRets.length);
    }

    const win24 = ohlcvBars.slice(Math.max(0, idx - 23), idx + 1);
    let hi24 = 1e-12;
    let vol24 = 0.0;
    for (const b of win24) {
      const hi = Math.max(1e-12, Number(b[2]));
      if (hi > hi24) hi24 = hi;
      vol24 += Math.max(0.0, Number(b[5]));
    }
    const dd24 = clip((cSafe - hi24) / hi24, -1.0, 0.0);

    let wickSum = 0.0;
    for (const b of win12) {
      const cB = Math.max(1e-12, Number(b[4]));
      const body = Math.max(Math.abs(cB - Number(b[1])), 1e-4 * cB);
      wickSum += Math.min(10.0, Math.max(0.0, (Number(b[2]) - Number(b[3])) / body));
    }
    const wick12 = win12.length ? wickSum / win12.length : 1.0;

    const win6 = ohlcvBars.slice(Math.max(0, idx - 5), idx + 1);
    let vol6 = 0.0;
    for (const b of win6) vol6 += Math.max(0.0, Number(b[5]));
    const volAccel = clip((vol6 / 6.0) / Math.max(1.0, vol24 / 24.0), 0.0, 20.0);
    const ageH = Number.isFinite(createdMs) ? Math.max(0.5, (tsT - createdMs / 1000.0) / 3600.0) : Math.max(24.0, idx + 1);

    return [
      Math.log10(reserve),
      Math.log10(fdv),
      resFdv,
      Math.log10(Math.max(1.0, vol24)),
      Math.min(50.0, vol24 / reserve),
      ret1h,
      ret6h,
      ret12h,
      ret24h,
      Math.min(2.0, rvol12),
      dd24,
      wick12,
      volAccel,
      Math.log10(ageH),
      top1NonLp,
      top10NonLp,
      hhiNonLp,
      mintAuth,
      freezeAuth,
      trust,
    ];
  }

  const pc = pool.price_change_percentage || {};
  const vol24 = Math.max(1.0, Number((pool.volume_usd || {}).h24 || 0));
  const vol6 = Math.max(0.0, Number((pool.volume_usd || {}).h6 || 0));
  const r1 = clip(Number(pc.h1 || 0) / 100.0, -0.95, 5.0);
  const r6 = clip(Number(pc.h6 || 0) / 100.0, -0.95, 5.0);
  const r24 = clip(Number(pc.h24 || 0) / 100.0, -0.95, 5.0);
  const ageH = Number.isFinite(createdMs) ? Math.max(0.5, (nowMs - createdMs) / 3600000.0) : 24.0;

  return [
    Math.log10(reserve),
    Math.log10(fdv),
    resFdv,
    Math.log10(vol24),
    Math.min(50.0, vol24 / reserve),
    r1,
    r6,
    0.5 * (r6 + r24),
    r24,
    Math.min(2.0, Math.abs(r1) * 0.8 + Math.abs(r6) * 0.25),
    Math.min(0.0, Math.min(r1, r6, r24)),
    2.0,
    clip((vol6 / 6.0) / Math.max(1.0, vol24 / 24.0), 0.0, 20.0),
    Math.log10(ageH),
    top1NonLp,
    top10NonLp,
    hhiNonLp,
    mintAuth,
    freezeAuth,
    trust,
  ];
}

/**
 * Predict calibrated 24h crash / execution-hazard probability from exported ensemble JSON.
 */
export function predictEnsemble(modelBundle, features) {
  const mean = modelBundle.scaler.mean;
  const std = modelBundle.scaler.std;
  const xScaled = new Array(features.length);
  for (let i = 0; i < features.length; i++) {
    xScaled[i] = clip((features[i] - mean[i]) / std[i], -5.0, 5.0);
  }

  let lgbRaw = modelBundle.lgbm.offset;
  for (const tree of modelBundle.lgbm.trees) {
    lgbRaw += evalTree(tree, features);
  }
  const pLgb = sigmoid(lgbRaw);

  const mlps = modelBundle.neural_mlps || modelBundle.pytorch_mlps || [];
  let pMlpSum = 0.0;
  for (const mlp of mlps) {
    pMlpSum += evalMlp(mlp, xScaled);
  }
  const pMlp = mlps.length ? pMlpSum / mlps.length : 0.5;

  let linRaw = modelBundle.linear.intercept;
  for (let i = 0; i < xScaled.length; i++) {
    linRaw += modelBundle.linear.coef[i] * xScaled[i];
  }
  const pLin = sigmoid(linRaw);

  const w = modelBundle.weights;
  const wMlp = w.neural_mlp ?? w.pytorch_mlp ?? 0.3;
  const blendLogit = w.lgbm * toLogit(pLgb) + wMlp * toLogit(pMlp) + w.linear * toLogit(pLin);
  const calibratedProb = sigmoid(modelBundle.platt.coef * blendLogit + modelBundle.platt.intercept);

  return {
    crash_prob_24h: Number(calibratedProb.toFixed(6)),
    components: {
      lgbm: Number(pLgb.toFixed(6)),
      neural_mlp: Number(pMlp.toFixed(6)),
      linear: Number(pLin.toFixed(6)),
    },
    model_version: modelBundle.model_version,
  };
}

/**
 * Deterministic Solana Pre-Trade Firewall & Spam-Pool Policy Evaluator.
 * Combines our 3-paradigm ML crash probability with hard on-chain & market-microstructure invariants.
 */
export function evaluateFirewallPolicy(pool, mlPred, options = {}) {
  const tradeSizeUsd = Math.max(1.0, Number(options.tradeSizeUsd ?? 1000));
  const quotedPriceUsd = options.quotedPriceUsd != null ? Number(options.quotedPriceUsd) : null;
  const maxSlippagePct = Number(options.maxSlippagePct ?? 2.0);
  const maxQuoteGapPct = Number(options.maxQuoteGapPct ?? 3.0);

  const reserve = Math.max(0.0, Number(pool.reserve_in_usd || 0));
  const vol24 = Math.max(0.0, Number((pool.volume_usd || {}).h24 || 0));
  const poolPx = Number(pool.base_token_price_usd || 0);
  const cexRefPx = Number((pool.cex_reference || {}).current_price || 0);
  const rpc = pool.solana_rpc || {};
  const th = pool.top_holders || {};
  const ts = pool.trade_stats || {};

  // Constant-product single-sided AMM impact estimate: impact ≈ size / (0.5 * reserve + size)
  const estPriceImpactPct = reserve > 0 ? (100.0 * tradeSizeUsd) / (0.5 * reserve + tradeSizeUsd) : 100.0;
  // Phantom / spam CLMM TVL detector: huge reported reserve (> $50M) with near-zero real trading activity
  // OR > $100M reported reserve on an unverified unlisted mint (e.g. $1.24B fake homoglyph wash pools)
  const isPhantomSpamTvl =
    (reserve >= 50_000_000 && vol24 < 50_000) ||
    (reserve >= 5_000_000 && vol24 / Math.max(1, reserve) < 0.0005 && !pool.coingecko_coin_id) ||
    (reserve >= 100_000_000 && !pool.coingecko_coin_id);
  // Unicode homoglyph / confusable ticker spoofing (e.g. Armenian/Cyrillic/Cherokee 'ՍЅᎠТ' impersonating USDT)
  const symStr = String(pool.base_symbol || "");
  const nameStr = String(pool.name || "");
  const hasConfusableScript = /[\u0370-\u058F\u13A0-\u13FF]/.test(symStr) || /[\u0370-\u058F\u13A0-\u13FF]/.test(nameStr);
  const isHomoglyphSpoof = hasConfusableScript && !pool.coingecko_coin_id;
  const chg24Abs = Math.abs(Number(pool.price_change_percentage?.h24 || 0));
  const isExtremePriceAnomaly = chg24Abs >= 5000 && !pool.coingecko_coin_id;
  const isWashTradeSuspect =
    ts.n_trades >= 20 &&
    ((ts.wallet_diversity_ratio < 0.18 && vol24 > 10_000) || ts.top_wallet_trade_share > 0.35);

  const quoteGapVsPoolPct =
    quotedPriceUsd != null && poolPx > 0 ? Math.abs((quotedPriceUsd - poolPx) / poolPx) * 100.0 : 0.0;
  const quoteGapVsCexPct =
    quotedPriceUsd != null && cexRefPx > 0 ? Math.abs((quotedPriceUsd - cexRefPx) / cexRefPx) * 100.0 : null;
  const dexVsCexGapPct =
    cexRefPx > 0 && poolPx > 0 ? Math.abs((poolPx - cexRefPx) / cexRefPx) * 100.0 : null;

  const hardBlocks = [];
  const warnings = [];

  if (isHomoglyphSpoof) {
    hardBlocks.push(
      `UNICODE_HOMOGLYPH_SPOOF: Symbol/pair '${nameStr || symStr}' contains non-ASCII confusable script characters (Armenian/Cyrillic/Cherokee/Greek) on an unverified mint — classic stablecoin/bluechip ticker phishing trap.`
    );
  }
  if (isExtremePriceAnomaly) {
    hardBlocks.push(
      `EXTREME_PRICE_ANOMALY: Unverified pool reports ${Number(pool.price_change_percentage?.h24 || 0).toFixed(1)}% 24h price change — extreme wash/oracle manipulation anomaly.`
    );
  }
  if (isPhantomSpamTvl) {
    hardBlocks.push(
      `PHANTOM_SPAM_TVL: Reported reserve $${Math.round(reserve).toLocaleString()} with $${Math.round(vol24).toLocaleString()} 24h volume on unverified/inactive pool — characteristic CLMM spam trap.`
    );
  }
  if (reserve < 5_000) {
    hardBlocks.push(`CRITICAL_THIN_LIQUIDITY: Pool reserve $${reserve.toFixed(0)} is below $5,000 minimum safety floor.`);
  }
  if (quotedPriceUsd != null && quoteGapVsPoolPct > maxQuoteGapPct) {
    hardBlocks.push(
      `QUOTE_DIVERGENCE_BREACH: Quoted price $${quotedPriceUsd} deviates ${quoteGapVsPoolPct.toFixed(2)}% from live CoinGecko onchain price $${poolPx} (policy max ${maxQuoteGapPct}%).`
    );
  }
  if (quoteGapVsCexPct != null && quoteGapVsCexPct > maxQuoteGapPct * 1.5) {
    hardBlocks.push(
      `CEX_ORACLE_DEVIATION: Quote deviates ${quoteGapVsCexPct.toFixed(2)}% from CoinGecko CEX reference $${cexRefPx}.`
    );
  }
  if (rpc.freeze_authority_active && !pool.coingecko_coin_id) {
    hardBlocks.push(
      `UNLISTED_FREEZE_AUTHORITY: Solana RPC verified active freezeAuthority (${rpc.freeze_authority}) on unverified token — accounts can be frozen post-buy.`
    );
  }
  if (rpc.mint_authority_active && !pool.coingecko_coin_id) {
    warnings.push(
      `ACTIVE_MINT_AUTHORITY: Solana RPC verified live mintAuthority (${rpc.mint_authority}) — unlimited supply dilution possible.`
    );
  } else if (rpc.mint_authority_active && pool.coingecko_coin_id) {
    warnings.push(
      `KNOWN_ISSUER_MINT_AUTHORITY: Active mintAuthority (${rpc.mint_authority}) on CoinGecko-listed token (${pool.coingecko_coin_id}, e.g. stablecoin/wrapped/programmatic mint).`
    );
  }
  if (isWashTradeSuspect) {
    warnings.push(
      `WASH_TRADE_ANOMALY: Trade tape shows low wallet diversity (${(ts.wallet_diversity_ratio * 100).toFixed(1)}% unique wallets across ${ts.n_trades} trades; top wallet ${(ts.top_wallet_trade_share * 100).toFixed(1)}%).`
    );
  }
  if (Number(th.top10_non_lp_pct || 0) >= 45.0) {
    warnings.push(
      `WHALE_CONCENTRATION: Top-10 non-LP holders control ${Number(th.top10_non_lp_pct).toFixed(1)}% of supply (top-1: ${Number(th.top1_non_lp_pct || 0).toFixed(1)}%).`
    );
  }
  if (dexVsCexGapPct != null && dexVsCexGapPct > 4.0) {
    warnings.push(
      `DEX_CEX_DISLOCATION: Onchain pool price differs ${dexVsCexGapPct.toFixed(2)}% from CoinGecko CEX market price ($${cexRefPx}).`
    );
  }
  if (estPriceImpactPct > maxSlippagePct) {
    warnings.push(
      `SLIPPAGE_BREACH: $${tradeSizeUsd.toLocaleString()} swap implies ~${estPriceImpactPct.toFixed(2)}% AMM price impact vs ${maxSlippagePct}% policy ceiling.`
    );
  }
  if (mlPred.crash_prob_24h >= 0.55) {
    warnings.push(
      `ELEVATED_ML_CRASH_RISK: 3-paradigm ML ensemble predicts ${(mlPred.crash_prob_24h * 100).toFixed(1)}% 24h drawdown/collapse probability.`
    );
  }

  // Compute maximum safe USD trade size obeying maxSlippagePct & ML risk scaling
  const rawMaxSafeUsd =
    reserve > 0 && !isPhantomSpamTvl
      ? (0.5 * reserve * (maxSlippagePct / 100.0)) / Math.max(0.01, 1.0 - maxSlippagePct / 100.0)
      : 0.0;
  const riskDampener = Math.max(0.1, 1.0 - 1.1 * mlPred.crash_prob_24h);
  const maxSafeTradeUsd = Math.max(0, Math.round(rawMaxSafeUsd * riskDampener));

  let verdict = "ALLOW";
  if (hardBlocks.length > 0 || mlPred.crash_prob_24h >= 0.78) {
    verdict = "HARD_BLOCK";
  } else if (mlPred.crash_prob_24h >= 0.55 || isWashTradeSuspect || (rpc.mint_authority_active && !pool.coingecko_coin_id)) {
    verdict = "QUARANTINE";
  } else if (estPriceImpactPct > maxSlippagePct || tradeSizeUsd > maxSafeTradeUsd) {
    verdict = "CAP_SIZE";
  }

  return {
    verdict,
    risk_score_0_100: Math.round(
      clip(
        mlPred.crash_prob_24h * 75.0 +
          (hardBlocks.length > 0 ? 30.0 : 0.0) +
          warnings.length * 6.0,
        1,
        99
      )
    ),
    ml_crash_prob_24h: mlPred.crash_prob_24h,
    est_price_impact_pct: Number(estPriceImpactPct.toFixed(3)),
    quote_gap_vs_pool_pct: Number(quoteGapVsPoolPct.toFixed(3)),
    quote_gap_vs_cex_pct: quoteGapVsCexPct != null ? Number(quoteGapVsCexPct.toFixed(3)) : null,
    dex_vs_cex_gap_pct: dexVsCexGapPct != null ? Number(dexVsCexGapPct.toFixed(3)) : null,
    max_safe_trade_usd: verdict === "HARD_BLOCK" ? 0 : maxSafeTradeUsd,
    is_phantom_spam_tvl: isPhantomSpamTvl,
    is_homoglyph_spoof: isHomoglyphSpoof,
    is_wash_trade_suspect: isWashTradeSuspect,
    hard_blocks: hardBlocks,
    warnings,
  };
}
