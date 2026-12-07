#!/usr/bin/env python3
"""Harvest live Solana DEX pool, OHLCV, trade-tape, holder, and Solana RPC authority dataset.

Uses CoinGecko Analyst API (pro-api.coingecko.com/api/v3) + live Solana Mainnet RPC
(getMultipleAccounts) to build a real, verifiable dataset for training PoolSentinel MCP's
Colab-GPU Liquidity-Drain / Execution-Hazard ML Ensemble AND grounding its bundled snapshot.

Security:
  - Reads CoinGecko API key strictly from ~/.config/coingecko/analyst_api_key (never printed/saved).
  - Never saves raw credentials or personal info.
  - Respects host RAM guardrails (single-threaded, OOMScoreAdjust=500).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

# Self-tag OOM score per host stability guardrails
try:
    Path("/proc/self/oom_score_adj").write_text("500\n", encoding="utf-8")
except OSError:
    pass

KEY_PATH = Path.home() / ".config" / "coingecko" / "analyst_api_key"
CG_BASE = "https://pro-api.coingecko.com/api/v3"
SOL_RPC_URLS = (
    "https://solana-rpc.publicnode.com",
    "https://api.mainnet-beta.solana.com",
)
OUT_DIR = Path(__file__).resolve().parents[1] / "data"
SPL_TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"


def load_cg_key() -> str:
    raw = KEY_PATH.read_text(encoding="utf-8").strip()
    return raw.splitlines()[0].split("=")[-1].strip().strip('"').strip("'")


class CoinGeckoHarvester:
    def __init__(self, api_key: str) -> None:
        self.sess = requests.Session()
        self.sess.headers.update(
            {
                "x-cg-pro-api-key": api_key,
                "Accept": "application/json",
                "User-Agent": "PoolSentinel-MCP-Harvester/1.0",
            }
        )
        self.calls_made = 0
        self.last_call = 0.0

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> tuple[dict[str, Any] | list[Any] | None, str | None]:
        url = f"{CG_BASE}/{path.lstrip('/')}"
        for attempt in range(4):
            gap = 0.14 - (time.monotonic() - self.last_call)
            if gap > 0:
                time.sleep(gap)
            self.last_call = time.monotonic()
            try:
                r = self.sess.get(url, params=params, timeout=(10.0, 20.0))
                self.calls_made += 1
                if r.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code == 404:
                    return None, None
                if 500 <= r.status_code < 600:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                digest = hashlib.sha256(r.content).hexdigest()
                return r.json(), digest
            except requests.RequestException:
                time.sleep(1.5 * (attempt + 1))
        return None, None


def _b58encode(data: bytes) -> str:
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n = int.from_bytes(data, "big")
    out = []
    while n > 0:
        n, rem = divmod(n, 58)
        out.append(alphabet[rem])
    for b in data:
        if b == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out)) or "1"


def parse_spl_mint_account(data_b64: str, owner: str) -> dict[str, Any]:
    """Decode exact SPL Token / Token-2022 82-byte Mint header layout."""
    raw = base64.b64decode(data_b64)
    if len(raw) < 82:
        return {"valid_mint": False, "owner": owner}
    mint_auth_opt = struct.unpack_from("<I", raw, 0)[0]
    mint_auth = _b58encode(raw[4:36]) if mint_auth_opt == 1 else None
    supply = struct.unpack_from("<Q", raw, 36)[0]
    decimals = raw[44]
    is_initialized = bool(raw[45])
    freeze_auth_opt = struct.unpack_from("<I", raw, 46)[0]
    freeze_auth = _b58encode(raw[50:82]) if freeze_auth_opt == 1 else None
    is_token_2022 = owner == TOKEN_2022_PROGRAM
    has_extensions = is_token_2022 and len(raw) > 82
    return {
        "valid_mint": is_initialized,
        "token_program": "Token-2022" if is_token_2022 else ("SPL-Token" if owner == SPL_TOKEN_PROGRAM else owner),
        "is_token_2022": is_token_2022,
        "has_extensions": has_extensions,
        "mint_authority_active": mint_auth is not None,
        "mint_authority": mint_auth,
        "freeze_authority_active": freeze_auth is not None,
        "freeze_authority": freeze_auth,
        "raw_supply": str(supply),
        "decimals": int(decimals),
        "ui_supply": supply / (10 ** decimals) if decimals <= 18 else None,
    }


def fetch_solana_mint_authorities(mints: list[str]) -> tuple[dict[str, dict[str, Any]], int | None]:
    """Batch-verify SPL / Token-2022 mint & freeze authorities live on Solana Mainnet RPC."""
    results: dict[str, dict[str, Any]] = {}
    slot_seen: int | None = None
    sess = requests.Session()
    sess.headers.update({"Content-Type": "application/json", "User-Agent": "PoolSentinel-MCP/1.0"})

    chunk_size = 50
    for i in range(0, len(mints), chunk_size):
        chunk = mints[i : i + chunk_size]
        payload = {
            "jsonrpc": "2.0",
            "id": i + 1,
            "method": "getMultipleAccounts",
            "params": [chunk, {"encoding": "base64", "commitment": "confirmed"}],
        }
        resp_json = None
        for rpc_url in SOL_RPC_URLS:
            try:
                r = sess.post(rpc_url, json=payload, timeout=(10.0, 20.0))
                if r.status_code == 200:
                    j = r.json()
                    if "result" in j and j["result"]:
                        resp_json = j["result"]
                        break
            except requests.RequestException:
                continue
        if not resp_json:
            continue
        if slot_seen is None:
            slot_seen = (resp_json.get("context") or {}).get("slot")
        vals = resp_json.get("value") or []
        for mint, acc in zip(chunk, vals):
            if not acc or not isinstance(acc, dict):
                results[mint] = {"valid_mint": False, "rpc_found": False}
                continue
            data_field = acc.get("data")
            owner = str(acc.get("owner") or "")
            if isinstance(data_field, list) and data_field and isinstance(data_field[0], str):
                parsed = parse_spl_mint_account(data_field[0], owner)
                parsed["rpc_found"] = True
                results[mint] = parsed
            else:
                results[mint] = {"valid_mint": False, "rpc_found": True, "owner": owner}
        time.sleep(0.25)
    return results, slot_seen


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        x = float(v)
        return x if (x == x and abs(x) < 1e30) else default
    except (TypeError, ValueError):
        return default


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    key = load_cg_key()
    cg = CoinGeckoHarvester(key)

    fetched_at = datetime.now(UTC).isoformat()
    pools_by_addr: dict[str, dict[str, Any]] = {}
    included_tokens: dict[str, dict[str, Any]] = {}
    included_dexes: dict[str, str] = {}
    provenance_digests: dict[str, str] = {}

    # 1. Pull diverse Solana pool cohorts: trending, new, megafilter high-vol, high-tx, high-reserve, low-age
    list_queries: list[tuple[str, str, dict[str, Any]]] = []
    for pg in range(1, 6):
        list_queries.append((f"trending_p{pg}", "/onchain/networks/solana/trending_pools", {"include": "base_token,quote_token,dex", "page": pg}))
    for pg in range(1, 6):
        list_queries.append((f"new_pools_p{pg}", "/onchain/networks/solana/new_pools", {"include": "base_token,quote_token,dex", "page": pg}))
    for sort_key in ("h24_volume_usd_desc", "h24_tx_count_desc", "reserve_in_usd_desc", "pool_created_at_desc"):
        for pg in range(1, 4):
            list_queries.append((
                f"megafilter_{sort_key}_p{pg}",
                "/onchain/pools/megafilter",
                {"networks": "solana", "sort": sort_key, "page": pg, "include": "base_token,quote_token,dex"},
            ))

    for tag, ep, params in list_queries:
        body, digest = cg.get_json(ep, params)
        if not isinstance(body, dict):
            continue
        if digest:
            provenance_digests[tag] = digest
        for inc in body.get("included") or []:
            if inc.get("type") == "token":
                included_tokens[inc["id"]] = inc.get("attributes") or {}
            elif inc.get("type") == "dex":
                included_dexes[inc["id"]] = (inc.get("attributes") or {}).get("name") or inc["id"]
        for item in body.get("data") or []:
            attrs = item.get("attributes") or {}
            addr = attrs.get("address")
            if not addr:
                continue
            rel = item.get("relationships") or {}
            base_id = ((rel.get("base_token") or {}).get("data") or {}).get("id") or ""
            quote_id = ((rel.get("quote_token") or {}).get("data") or {}).get("id") or ""
            dex_id = ((rel.get("dex") or {}).get("data") or {}).get("id") or ""
            entry = pools_by_addr.get(addr)
            if entry is None:
                pools_by_addr[addr] = {
                    "pool_address": addr,
                    "name": attrs.get("name") or "",
                    "dex_id": dex_id,
                    "dex_name": included_dexes.get(dex_id, dex_id),
                    "base_mint": base_id.split("_", 1)[1] if "_" in base_id else base_id,
                    "quote_mint": quote_id.split("_", 1)[1] if "_" in quote_id else quote_id,
                    "base_symbol": (included_tokens.get(base_id) or {}).get("symbol") or (attrs.get("name") or "").split("/")[0].strip(),
                    "quote_symbol": (included_tokens.get(quote_id) or {}).get("symbol") or "",
                    "coingecko_coin_id": (included_tokens.get(base_id) or {}).get("coingecko_coin_id"),
                    "pool_created_at": attrs.get("pool_created_at"),
                    "base_token_price_usd": _f(attrs.get("base_token_price_usd")),
                    "quote_token_price_usd": _f(attrs.get("quote_token_price_usd")),
                    "fdv_usd": _f(attrs.get("fdv_usd")),
                    "market_cap_usd": _f(attrs.get("market_cap_usd")),
                    "reserve_in_usd": _f(attrs.get("reserve_in_usd")),
                    "price_change_percentage": {k: _f(v) for k, v in (attrs.get("price_change_percentage") or {}).items()},
                    "volume_usd": {k: _f(v) for k, v in (attrs.get("volume_usd") or {}).items()},
                    "transactions": attrs.get("transactions") or {},
                    "cohorts": [tag.split("_p")[0]],
                    "source_digest": digest,
                }
            else:
                cohort = tag.split("_p")[0]
                if cohort not in entry["cohorts"]:
                    entry["cohorts"].append(cohort)

    all_pools = list(pools_by_addr.values())
    print(f"Collected {len(all_pools)} unique Solana pools in {cg.calls_made} CoinGecko calls.")

    # 2. Fetch Solana Ecosystem CEX/Market Reference Prices (for Price-Divergence Firewall!)
    ref_prices: dict[str, dict[str, Any]] = {}
    for pg in range(1, 4):
        body, digest = cg.get_json(
            "/coins/markets",
            {"vs_currency": "usd", "category": "solana-ecosystem", "per_page": 100, "page": pg, "price_change_percentage": "1h,24h,7d"},
        )
        if isinstance(body, list):
            if digest:
                provenance_digests[f"solana_ecosystem_markets_p{pg}"] = digest
            for c in body:
                cid = c.get("id")
                if cid:
                    ref_prices[cid] = {
                        "id": cid,
                        "symbol": str(c.get("symbol") or "").upper(),
                        "name": c.get("name"),
                        "current_price": _f(c.get("current_price")),
                        "market_cap": _f(c.get("market_cap")),
                        "total_volume": _f(c.get("total_volume")),
                        "price_change_1h": _f(c.get("price_change_percentage_1h_in_currency")),
                        "price_change_24h": _f(c.get("price_change_percentage_24h")),
                        "price_change_7d": _f(c.get("price_change_percentage_7d_in_currency")),
                    }

    # 3. Select diverse enrichment set of 180 pools:
    #    top 60 by 24h volume + 60 trending + 60 newest/mid-cap/anomalous (gives balanced ML positives & negatives!)
    by_vol = sorted(all_pools, key=lambda p: p["volume_usd"].get("h24", 0.0), reverse=True)
    by_new = [p for p in all_pools if "new_pools" in p["cohorts"] or "megafilter_pool_created_at_desc" in p["cohorts"]]
    by_trend = [p for p in all_pools if "trending" in p["cohorts"]]
    by_res = sorted(all_pools, key=lambda p: p["reserve_in_usd"], reverse=True)

    selected_addrs: list[str] = []
    seen_sel: set[str] = set()
    for bucket, lim in ((by_trend, 65), (by_vol, 65), (by_new, 65), (by_res, 40)):
        cnt = 0
        for p in bucket:
            a = p["pool_address"]
            if a not in seen_sel:
                seen_sel.add(a)
                selected_addrs.append(a)
                cnt += 1
                if cnt >= lim:
                    break
    selected_pools = [pools_by_addr[a] for a in selected_addrs[:180]]
    print(f"Selected {len(selected_pools)} diverse pools for OHLCV + Token Info + Holders + Trades + Solana RPC enrichment.")

    # 4. Enrich distinct base mints with Token Info + Top Holders
    unique_mints = list(dict.fromkeys(p["base_mint"] for p in selected_pools if len(p["base_mint"]) >= 32))
    token_info_map: dict[str, dict[str, Any]] = {}
    top_holders_map: dict[str, dict[str, Any]] = {}

    for idx, mint in enumerate(unique_mints):
        ti_body, ti_dig = cg.get_json(f"/onchain/networks/solana/tokens/{mint}/info")
        if isinstance(ti_body, dict) and isinstance(ti_body.get("data"), dict):
            ta = ti_body["data"].get("attributes") or {}
            token_info_map[mint] = {
                "name": ta.get("name"),
                "symbol": ta.get("symbol"),
                "decimals": ta.get("decimals"),
                "coingecko_coin_id": ta.get("coingecko_coin_id"),
                "gt_score": _f(ta.get("gt_score"), -1.0),
                "has_website": bool(ta.get("websites")),
                "has_twitter": bool(ta.get("twitter_handle")),
                "has_telegram": bool(ta.get("telegram_handle")),
                "has_discord": bool(ta.get("discord_url")),
                "holders_count": int(((ta.get("holders") or {}).get("count")) or 0) if isinstance(ta.get("holders"), dict) else 0,
                "digest": ti_dig,
            }

        th_body, th_dig = cg.get_json(f"/onchain/networks/solana/tokens/{mint}/top_holders", {"holders": "top"})
        if isinstance(th_body, dict) and isinstance(th_body.get("data"), dict):
            ha = th_body["data"].get("attributes") or {}
            holders = ha.get("holders") or []
            non_lp_pcts = [_f(h.get("percentage")) for h in holders if (h.get("label") or "").upper() != "LP"]
            all_pcts = [_f(h.get("percentage")) for h in holders]
            top1_non_lp = non_lp_pcts[0] if non_lp_pcts else 0.0
            top5_non_lp = sum(non_lp_pcts[:5])
            top10_non_lp = sum(non_lp_pcts[:10])
            hhi_non_lp = sum((x / 100.0) ** 2 for x in non_lp_pcts[:20])
            top_holders_map[mint] = {
                "n_holders_listed": len(holders),
                "top1_pct": all_pcts[0] if all_pcts else 0.0,
                "top1_non_lp_pct": round(top1_non_lp, 4),
                "top5_non_lp_pct": round(top5_non_lp, 4),
                "top10_non_lp_pct": round(top10_non_lp, 4),
                "hhi_non_lp": round(hhi_non_lp, 6),
                "top_3_preview": holders[:3],
                "digest": th_dig,
            }
        if (idx + 1) % 40 == 0:
            print(f"  enriched {idx+1}/{len(unique_mints)} mints ({cg.calls_made} CG calls)...")

    # 5. Live Solana Mainnet RPC verification of mint/freeze authorities for ALL unique mints!
    rpc_auth_map, sol_slot = fetch_solana_mint_authorities(unique_mints)
    print(f"Solana Mainnet RPC verified {len(rpc_auth_map)} mints at slot {sol_slot}.")

    # 6. Fetch 168-hour OHLCV + recent trades for each selected pool
    ohlcv_records: dict[str, list[list[float]]] = {}
    trade_stats: dict[str, dict[str, Any]] = {}
    for idx, p in enumerate(selected_pools):
        addr = p["pool_address"]
        oh_body, oh_dig = cg.get_json(f"/onchain/networks/solana/pools/{addr}/ohlcv/hour", {"aggregate": 1, "limit": 168})
        oh_list = (((oh_body or {}).get("data") or {}).get("attributes") or {}).get("ohlcv_list") if isinstance(oh_body, dict) else None
        if isinstance(oh_list, list) and oh_list:
            # Sort chronologically ascending [ts, o, h, l, c, v]
            cleaned = sorted([[_f(x) for x in row[:6]] for row in oh_list if len(row) >= 6], key=lambda r: r[0])
            ohlcv_records[addr] = cleaned
            p["ohlcv_hours"] = len(cleaned)
            p["ohlcv_digest"] = oh_dig
        else:
            p["ohlcv_hours"] = 0

        # Fetch recent trades for top 90 pools (wash-trade & wallet diversity metrics)
        if idx < 90:
            td_body, td_dig = cg.get_json(f"/onchain/networks/solana/pools/{addr}/trades")
            td_list = (td_body.get("data") or []) if isinstance(td_body, dict) else []
            if td_list:
                wallets = [((t.get("attributes") or {}).get("tx_from_address") or "") for t in td_list]
                kinds = [((t.get("attributes") or {}).get("kind") or "") for t in td_list]
                vols = [_f((t.get("attributes") or {}).get("volume_in_usd")) for t in td_list]
                uniq_w = len(set(w for w in wallets if w))
                n_td = len(td_list)
                # Wash-trade proxy: 1 - unique_wallets / total_trades + top-wallet share
                from collections import Counter
                wc = Counter(w for w in wallets if w)
                top_w_share = (wc.most_common(1)[0][1] / n_td) if wc else 0.0
                buy_vol = sum(v for k, v in zip(kinds, vols) if k == "buy")
                sell_vol = sum(v for k, v in zip(kinds, vols) if k == "sell")
                trade_stats[addr] = {
                    "n_trades": n_td,
                    "unique_wallets": uniq_w,
                    "wallet_diversity_ratio": round(uniq_w / max(1, n_td), 4),
                    "top_wallet_trade_share": round(top_w_share, 4),
                    "buy_vol_share": round(buy_vol / max(1e-6, buy_vol + sell_vol), 4),
                    "median_trade_usd": round(sorted(vols)[n_td // 2], 2) if vols else 0.0,
                    "max_trade_usd": round(max(vols), 2) if vols else 0.0,
                    "digest": td_dig,
                }
        if (idx + 1) % 45 == 0:
            print(f"  enriched {idx+1}/{len(selected_pools)} pools OHLCV/trades ({cg.calls_made} CG calls)...")

    # Attach enriched metadata onto pools
    for p in selected_pools:
        mint = p["base_mint"]
        p["token_info"] = token_info_map.get(mint, {})
        p["top_holders"] = top_holders_map.get(mint, {})
        p["solana_rpc"] = rpc_auth_map.get(mint, {})
        p["trade_stats"] = trade_stats.get(p["pool_address"], {})
        cid = p.get("coingecko_coin_id") or p["token_info"].get("coingecko_coin_id")
        if cid and cid in ref_prices:
            p["cex_reference"] = ref_prices[cid]
            ref_px = ref_prices[cid]["current_price"]
            if ref_px > 0 and p["base_token_price_usd"] > 0:
                p["cex_price_gap_pct"] = round(100.0 * (p["base_token_price_usd"] - ref_px) / ref_px, 4)

    summary = {
        "fetched_at_utc": fetched_at,
        "solana_rpc_slot": sol_slot,
        "coingecko_calls_used": cg.calls_made,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "total_discovered_pools": len(all_pools),
        "enriched_pools": len(selected_pools),
        "pools_with_ohlcv": len(ohlcv_records),
        "pools_with_48h_plus_ohlcv": sum(1 for v in ohlcv_records.values() if len(v) >= 48),
        "unique_mints_verified_on_solana_rpc": len(rpc_auth_map),
        "mints_with_active_mint_authority": sum(1 for v in rpc_auth_map.values() if v.get("mint_authority_active")),
        "mints_with_active_freeze_authority": sum(1 for v in rpc_auth_map.values() if v.get("freeze_authority_active")),
        "mints_token_2022": sum(1 for v in rpc_auth_map.values() if v.get("is_token_2022")),
        "provenance_digests": provenance_digests,
    }

    (OUT_DIR / "harvest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "enriched_pools.json").write_text(
        json.dumps({"summary": summary, "ref_prices": ref_prices, "pools": selected_pools}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "pool_ohlcv_hourly.json").write_text(json.dumps(ohlcv_records), encoding="utf-8")
    print("\n=== HARVEST COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
