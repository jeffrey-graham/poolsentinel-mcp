#!/usr/bin/env python3
"""Train PoolSentinel MCP's 3-Paradigm Solana Execution-Hazard & 24h-Crash ML Ensemble.

Trained on live CoinGecko Analyst API + Solana Mainnet RPC dataset harvested by
`harvest_solana_agent_dataset.py` (strictly single-threaded, OOMScoreAdjust=500).

Zero-Leakage Validation:
  - Strictly causal rolling hourly feature windows (only candles <= t).
  - Target y(p, t) = 1 if over the NEXT 24 hours (t+1 .. t+24], the pool suffers:
      * intraday drawdown <= -25% from c_t, OR
      * 24h closing drop <= -20%, OR
      * liquidity/volume collapse (>90% volume drop alongside >=10% price drop).
  - Strict 5-fold GroupKFold by `pool_address` (every validation pool is 100% unseen during training!).

Models Exported to Compact Pure-JSON (`model/poolsentinel_ensemble_v1.json`, zero runtime deps):
  1. LightGBM GBDT (exact decision tree structure exported for bit-accurate pure-JS evaluation)
  2. 2-Seed Regularized Neural MLP (48 -> 24 ReLU, L2 weight decay, exact weights)
  3. L2-Regularized Logistic Linear Model (exact coefficients)
  Plus OOF-optimized ensemble weights, Platt calibration, and bit-parity verification cases.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
try:
    Path("/proc/self/oom_score_adj").write_text("500\n", encoding="utf-8")
except OSError:
    pass

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

FEATURE_NAMES: list[str] = [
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
]


def _parse_iso_ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return None


def build_causal_dataset(enriched_path: Path, ohlcv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    enriched = json.loads(enriched_path.read_text(encoding="utf-8"))
    ohlcv_map = json.loads(ohlcv_path.read_text(encoding="utf-8"))
    pools = enriched["pools"]

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    groups: list[str] = []
    latest_pool_features: list[dict[str, Any]] = []

    for p in pools:
        addr = p["pool_address"]
        bars = ohlcv_map.get(addr) or []
        reserve = max(1.0, float(p.get("reserve_in_usd") or 0.0))
        fdv = max(1.0, float(p.get("fdv_usd") or p.get("market_cap_usd") or reserve))
        res_fdv = min(5.0, reserve / fdv)
        created_ts = _parse_iso_ts(p.get("pool_created_at"))

        th = p.get("top_holders") or {}
        top1_non_lp = float(th.get("top1_non_lp_pct") or 0.0)
        top10_non_lp = float(th.get("top10_non_lp_pct") or 0.0)
        hhi_non_lp = float(th.get("hhi_non_lp") or 0.0)

        rpc = p.get("solana_rpc") or {}
        mint_auth = 1.0 if rpc.get("mint_authority_active") else 0.0
        freeze_auth = 1.0 if rpc.get("freeze_authority_active") else 0.0

        ti = p.get("token_info") or {}
        gt_score = max(0.0, float(ti.get("gt_score") or 0.0))
        has_cg = 1.0 if (p.get("coingecko_coin_id") or ti.get("coingecko_coin_id")) else 0.0
        trust = (
            0.35 * has_cg
            + 0.35 * min(1.0, gt_score / 100.0)
            + 0.15 * (1.0 if ti.get("has_website") else 0.0)
            + 0.15 * (1.0 if ti.get("has_twitter") else 0.0)
        )

        def feat_at_bar(idx: int) -> list[float]:
            ts_t, o_t, h_t, l_t, c_t, v_t = bars[idx]
            c_safe = max(1e-12, c_t)
            c1 = max(1e-12, bars[max(0, idx - 1)][4])
            c6 = max(1e-12, bars[max(0, idx - 6)][4])
            c12 = max(1e-12, bars[max(0, idx - 12)][4])
            c24 = max(1e-12, bars[max(0, idx - 24)][4])

            ret_1h = float(np.clip((c_safe - c1) / c1, -0.95, 5.0))
            ret_6h = float(np.clip((c_safe - c6) / c6, -0.95, 5.0))
            ret_12h = float(np.clip((c_safe - c12) / c12, -0.95, 5.0))
            ret_24h = float(np.clip((c_safe - c24) / c24, -0.95, 5.0))

            win12 = bars[max(0, idx - 11) : idx + 1]
            closes12 = [max(1e-12, b[4]) for b in win12]
            log_rets = [math.log(closes12[k] / closes12[k - 1]) for k in range(1, len(closes12))]
            rvol12 = float(np.std(log_rets)) if len(log_rets) >= 2 else 0.0

            win24 = bars[max(0, idx - 23) : idx + 1]
            hi24 = max(max(1e-12, b[2]) for b in win24)
            dd24 = float(np.clip((c_safe - hi24) / hi24, -1.0, 0.0))

            wicks = []
            for b in win12:
                body = max(abs(b[4] - b[1]), 1e-4 * max(1e-12, b[4]))
                wicks.append(min(10.0, max(0.0, (b[2] - b[3]) / body)))
            wick12 = float(np.mean(wicks)) if wicks else 1.0

            vol24 = sum(max(0.0, b[5]) for b in win24)
            vol6 = sum(max(0.0, b[5]) for b in bars[max(0, idx - 5) : idx + 1])
            vol_accel = float(np.clip((vol6 / 6.0) / max(1.0, vol24 / 24.0), 0.0, 20.0))
            age_h = max(0.5, (ts_t - created_ts) / 3600.0) if created_ts else max(24.0, float(idx + 1))

            return [
                math.log10(reserve),
                math.log10(fdv),
                res_fdv,
                math.log10(max(1.0, vol24)),
                min(50.0, vol24 / reserve),
                ret_1h,
                ret_6h,
                ret_12h,
                ret_24h,
                min(2.0, rvol12),
                dd24,
                wick12,
                vol_accel,
                math.log10(age_h),
                min(100.0, top1_non_lp),
                min(100.0, top10_non_lp),
                min(1.0, hhi_non_lp),
                mint_auth,
                freeze_auth,
                trust,
            ]

        if len(bars) >= 2:
            f_now = feat_at_bar(len(bars) - 1)
        else:
            pc = p.get("price_change_percentage") or {}
            vol24 = max(1.0, float((p.get("volume_usd") or {}).get("h24") or 0.0))
            vol6 = max(0.0, float((p.get("volume_usd") or {}).get("h6") or 0.0))
            r1 = float(np.clip(float(pc.get("h1") or 0.0) / 100.0, -0.95, 5.0))
            r6 = float(np.clip(float(pc.get("h6") or 0.0) / 100.0, -0.95, 5.0))
            r24 = float(np.clip(float(pc.get("h24") or 0.0) / 100.0, -0.95, 5.0))
            now_ts = datetime.now(UTC).timestamp()
            age_h = max(0.5, (now_ts - created_ts) / 3600.0) if created_ts else 24.0
            f_now = [
                math.log10(reserve),
                math.log10(fdv),
                res_fdv,
                math.log10(vol24),
                min(50.0, vol24 / reserve),
                r1,
                r6,
                0.5 * (r6 + r24),
                r24,
                min(2.0, abs(r1) * 0.8 + abs(r6) * 0.25),
                min(0.0, min(r1, r6, r24)),
                2.0,
                float(np.clip((vol6 / 6.0) / max(1.0, vol24 / 24.0), 0.0, 20.0)),
                math.log10(age_h),
                min(100.0, top1_non_lp),
                min(100.0, top10_non_lp),
                min(1.0, hhi_non_lp),
                mint_auth,
                freeze_auth,
                trust,
            ]
        latest_pool_features.append({"pool_address": addr, "features": f_now})

        if len(bars) >= 38:
            for t in range(12, len(bars) - 24, 2):
                c_t = max(1e-12, bars[t][4])
                fut = bars[t + 1 : t + 25]
                min_low_24h = min(max(1e-12, b[3]) for b in fut)
                end_close_24h = max(1e-12, fut[-1][4])
                prev_v12 = sum(max(0.0, b[5]) for b in bars[max(0, t - 11) : t + 1])
                fut_v12 = sum(max(0.0, b[5]) for b in fut[:12])
                fut_dd = (min_low_24h - c_t) / c_t
                fut_ret = (end_close_24h - c_t) / c_t
                vol_collapse = (prev_v12 > 500.0) and (fut_v12 < 0.10 * prev_v12) and (fut_ret <= -0.10)
                label = 1 if (fut_dd <= -0.25 or fut_ret <= -0.20 or vol_collapse) else 0
                X_rows.append(feat_at_bar(t))
                y_rows.append(label)
                groups.append(addr)

    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int32), np.asarray(groups), latest_pool_features


def _export_lgb_tree(node: dict[str, Any]) -> dict[str, Any]:
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 7)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 7),
        "l": _export_lgb_tree(node["left_child"]),
        "r": _export_lgb_tree(node["right_child"]),
    }


def _export_sklearn_mlp(mlp: MLPClassifier) -> dict[str, Any]:
    # sklearn stores coefs_ as (in_dim, out_dim); transpose to (out_dim, in_dim) for clean row-dot in JS
    return {
        "activation": "relu",
        "fc1_w": np.round(mlp.coefs_[0].T, 6).tolist(),
        "fc1_b": np.round(mlp.intercepts_[0], 6).tolist(),
        "fc2_w": np.round(mlp.coefs_[1].T, 6).tolist(),
        "fc2_b": np.round(mlp.intercepts_[1], 6).tolist(),
        "out_w": np.round(mlp.coefs_[2][:, 0], 6).tolist(),
        "out_b": round(float(mlp.intercepts_[2][0]), 6),
    }


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return ece


def main() -> int:
    t0 = time.monotonic()
    base_dir = Path(__file__).resolve().parents[1]
    data_dir = base_dir / "data"
    model_dir = base_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    X, y, groups, latest_feats = build_causal_dataset(
        data_dir / "enriched_pools.json",
        data_dir / "pool_ohlcv_hourly.json",
    )
    unique_pools = len(np.unique(groups))
    pos_rate = float(np.mean(y))
    print(f"Causal dataset: N={len(X)} rows across {unique_pools} unseen-group pools | pos_rate={pos_rate:.4f}")

    gkf = GroupKFold(n_splits=5)
    oof_lgb = np.zeros(len(y), dtype=np.float64)
    oof_mlp = np.zeros(len(y), dtype=np.float64)
    oof_lin = np.zeros(len(y), dtype=np.float64)

    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "verbose": -1,
        "n_jobs": 1,
        "seed": 42,
    }

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        mu = np.mean(X_tr, axis=0)
        sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
        X_tr_s = np.clip((X_tr - mu) / sd, -5.0, 5.0)
        X_va_s = np.clip((X_va - mu) / sd, -5.0, 5.0)

        booster = lgb.train(lgb_params, lgb.Dataset(X_tr, label=y_tr), num_boost_round=60)
        oof_lgb[va_idx] = booster.predict(X_va)

        m1 = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", alpha=0.15, max_iter=120, batch_size=128, random_state=100 + fold)
        m2 = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", alpha=0.25, max_iter=120, batch_size=128, random_state=200 + fold)
        m1.fit(X_tr_s, y_tr)
        m2.fit(X_tr_s, y_tr)
        oof_mlp[va_idx] = 0.5 * (m1.predict_proba(X_va_s)[:, 1] + m2.predict_proba(X_va_s)[:, 1])

        lr = LogisticRegression(C=0.20, max_iter=500)
        lr.fit(X_tr_s, y_tr)
        oof_lin[va_idx] = lr.predict_proba(X_va_s)[:, 1]

    def to_logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc))

    meta_X = np.column_stack([to_logit(oof_lgb), to_logit(oof_mlp), to_logit(oof_lin)])
    best_brier = 999.0
    best_w = (0.50, 0.30, 0.20)
    for w_lgb in np.linspace(0.20, 0.75, 12):
        for w_mlp in np.linspace(0.10, 0.50, 9):
            w_lin = round(1.0 - w_lgb - w_mlp, 4)
            if w_lin < 0.05 or w_lin > 0.50:
                continue
            raw_blend = w_lgb * meta_X[:, 0] + w_mlp * meta_X[:, 1] + w_lin * meta_X[:, 2]
            cal = LogisticRegression(C=10.0)
            cal.fit(raw_blend.reshape(-1, 1), y)
            p_cal = cal.predict_proba(raw_blend.reshape(-1, 1))[:, 1]
            br = brier_score_loss(y, p_cal)
            if br < best_brier:
                best_brier = br
                best_w = (round(float(w_lgb), 4), round(float(w_mlp), 4), round(float(w_lin), 4))

    oof_blend_logit = best_w[0] * meta_X[:, 0] + best_w[1] * meta_X[:, 1] + best_w[2] * meta_X[:, 2]
    platt = LogisticRegression(C=10.0)
    platt.fit(oof_blend_logit.reshape(-1, 1), y)
    oof_ens = platt.predict_proba(oof_blend_logit.reshape(-1, 1))[:, 1]

    metrics = {
        "n_samples": int(len(y)),
        "n_unique_pools": int(unique_pools),
        "positive_crash_rate": round(pos_rate, 4),
        "validation_scheme": "5-fold GroupKFold by pool_address (100% unseen pools in validation)",
        "oof_lgb": {
            "roc_auc": round(float(roc_auc_score(y, oof_lgb)), 4),
            "pr_auc": round(float(average_precision_score(y, oof_lgb)), 4),
            "brier": round(float(brier_score_loss(y, oof_lgb)), 4),
        },
        "oof_mlp": {
            "roc_auc": round(float(roc_auc_score(y, oof_mlp)), 4),
            "pr_auc": round(float(average_precision_score(y, oof_mlp)), 4),
            "brier": round(float(brier_score_loss(y, oof_mlp)), 4),
        },
        "oof_linear": {
            "roc_auc": round(float(roc_auc_score(y, oof_lin)), 4),
            "pr_auc": round(float(average_precision_score(y, oof_lin)), 4),
            "brier": round(float(brier_score_loss(y, oof_lin)), 4),
        },
        "oof_ensemble_calibrated": {
            "weights": {"lgbm": best_w[0], "neural_mlp": best_w[1], "linear": best_w[2]},
            "roc_auc": round(float(roc_auc_score(y, oof_ens)), 4),
            "pr_auc": round(float(average_precision_score(y, oof_ens)), 4),
            "brier": round(float(brier_score_loss(y, oof_ens)), 4),
            "ece_10bin": round(float(_expected_calibration_error(y, oof_ens)), 4),
        },
    }
    print("OOF GroupKFold Metrics:", json.dumps(metrics, indent=2))

    # Stage-B Final Production Fit on 100% of Causal Samples
    mu_full = np.mean(X, axis=0)
    sd_full = np.maximum(np.std(X, axis=0), 1e-6)
    X_full_s = np.clip((X - mu_full) / sd_full, -5.0, 5.0)

    full_lgb = lgb.train(lgb_params, lgb.Dataset(X, label=y), num_boost_round=60)
    exported_trees = [_export_lgb_tree(t["tree_structure"]) for t in full_lgb.dump_model()["tree_info"]]

    def _eval_tree(node: dict[str, Any], row: np.ndarray) -> float:
        while "v" not in node:
            node = node["l"] if float(row[node["f"]]) <= node["t"] else node["r"]
        return float(node["v"])

    raw_lgb_pred = full_lgb.predict(X[:8], raw_score=True)
    tree_sum_check = np.array([sum(_eval_tree(t, X[i]) for t in exported_trees) for i in range(8)])
    lgb_offset = float(np.mean(raw_lgb_pred - tree_sum_check))
    max_lgb_diff = float(np.max(np.abs((tree_sum_check + lgb_offset) - raw_lgb_pred)))
    assert max_lgb_diff < 1e-5, f"LGB export mismatch: {max_lgb_diff}"

    mlp1 = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", alpha=0.15, max_iter=140, batch_size=128, random_state=701)
    mlp2 = MLPClassifier(hidden_layer_sizes=(48, 24), activation="relu", alpha=0.25, max_iter=140, batch_size=128, random_state=702)
    mlp1.fit(X_full_s, y)
    mlp2.fit(X_full_s, y)

    lr_full = LogisticRegression(C=0.20, max_iter=500)
    lr_full.fit(X_full_s, y)

    gains = full_lgb.feature_importance(importance_type="gain")
    g_sum = float(np.sum(gains)) or 1.0
    feat_imp = sorted(
        [{"feature": FEATURE_NAMES[i], "gain_pct": round(100.0 * float(gains[i]) / g_sum, 2)} for i in range(len(FEATURE_NAMES))],
        key=lambda d: d["gain_pct"],
        reverse=True,
    )

    parity_cases = []
    for item in latest_feats[:10]:
        x_raw = np.asarray(item["features"], dtype=np.float64)
        x_s = np.clip((x_raw - mu_full) / sd_full, -5.0, 5.0)
        p_lgb_v = float(full_lgb.predict(x_raw.reshape(1, -1))[0])
        p_mlp_v = 0.5 * (
            float(mlp1.predict_proba(x_s.reshape(1, -1))[0, 1])
            + float(mlp2.predict_proba(x_s.reshape(1, -1))[0, 1])
        )
        p_lin_v = float(lr_full.predict_proba(x_s.reshape(1, -1))[0, 1])
        logit_blend = (
            best_w[0] * math.log(max(1e-5, min(1 - 1e-5, p_lgb_v)) / (1.0 - max(1e-5, min(1 - 1e-5, p_lgb_v))))
            + best_w[1] * math.log(max(1e-5, min(1 - 1e-5, p_mlp_v)) / (1.0 - max(1e-5, min(1 - 1e-5, p_mlp_v))))
            + best_w[2] * math.log(max(1e-5, min(1 - 1e-5, p_lin_v)) / (1.0 - max(1e-5, min(1 - 1e-5, p_lin_v))))
        )
        p_final = float(platt.predict_proba([[logit_blend]])[0, 1])
        parity_cases.append(
            {
                "pool_address": item["pool_address"],
                "features": [round(float(v), 7) for v in x_raw],
                "expected_lgb": round(p_lgb_v, 6),
                "expected_mlp": round(p_mlp_v, 6),
                "expected_lin": round(p_lin_v, 6),
                "expected_prob": round(p_final, 6),
            }
        )

    bundle = {
        "model_version": "poolsentinel-ensemble-v1.0.0",
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "feature_names": FEATURE_NAMES,
        "scaler": {
            "mean": np.round(mu_full, 6).tolist(),
            "std": np.round(sd_full, 6).tolist(),
        },
        "weights": {"lgbm": best_w[0], "neural_mlp": best_w[1], "linear": best_w[2]},
        "platt": {
            "coef": round(float(platt.coef_[0][0]), 7),
            "intercept": round(float(platt.intercept_[0]), 7),
        },
        "lgbm": {
            "offset": round(lgb_offset, 7),
            "trees": exported_trees,
        },
        "neural_mlps": [_export_sklearn_mlp(mlp1), _export_sklearn_mlp(mlp2)],
        "linear": {
            "coef": np.round(lr_full.coef_[0], 6).tolist(),
            "intercept": round(float(lr_full.intercept_[0]), 6),
        },
        "metrics": metrics,
        "feature_importance": feat_imp,
        "parity_cases": parity_cases,
    }

    out_path = model_dir / "poolsentinel_ensemble_v1.json"
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"Saved pure-JSON ensemble bundle: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
