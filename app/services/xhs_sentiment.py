import asyncio
import html
import json
import logging
import math
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from cachetools import TTLCache

from app.core.config import settings
from app.schemas.xhs_index import (
    XhsAssetHeat,
    XhsCheckinCreateRequest,
    XhsCheckinItem,
    XhsDimensionBreakdown,
    XhsHistoryPoint,
    XhsHotTopic,
    XhsOverviewResponse,
    XhsPolarity,
    XhsTrackedAssetKey,
    XhsZone,
)
from app.services.market_data import DEFAULT_HEADERS, market_data_service

logger = logging.getLogger(__name__)

ASSET_LABELS: Dict[str, str] = {
    "ALL": "全市场情绪",
    "US": "美股科技",
    "GOLD": "黄金资产",
    "CRYPTO": "比特币/加密",
    "CN": "A股科技",
    "HK": "恒生科技",
}

HEAT_LEVEL_SCORES: Dict[int, float] = {
    1: 14.0,
    2: 34.0,
    3: 54.0,
    4: 78.0,
    5: 95.0,
}

TRACKED_ETFS: List[Dict[str, str]] = [
    {"code": "513100", "tx": "sh513100", "name": "纳指ETF", "asset": "US"},
    {"code": "513500", "tx": "sh513500", "name": "标普500ETF", "asset": "US"},
    {"code": "518880", "tx": "sh518880", "name": "黄金ETF", "asset": "GOLD"},
    {"code": "513180", "tx": "sh513180", "name": "恒生科技ETF", "asset": "HK"},
    {"code": "588000", "tx": "sh588000", "name": "科创50ETF", "asset": "CN"},
]

TRACKED_ASSETS: List[Dict[str, Optional[str]]] = [
    {"key": "US", "name": "美股科技", "symbol": "NDX", "etfCode": "513100", "etfName": "纳指ETF"},
    {"key": "GOLD", "name": "黄金资产", "symbol": "SHGOLD", "etfCode": "518880", "etfName": "黄金ETF"},
    {"key": "CRYPTO", "name": "比特币/加密", "symbol": "BTCUSD", "etfCode": None, "etfName": None},
    {"key": "CN", "name": "A股科技", "symbol": "SH000688", "etfCode": "588000", "etfName": "科创50ETF"},
    {"key": "HK", "name": "恒生科技", "symbol": "HSTECH", "etfCode": "513180", "etfName": "恒生科技ETF"},
]

ASSET_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "GOLD": (
        "黄金", "金价", "金饰", "金条", "周大福", "囤金", "买金", "贵金属", "足金", "老铺黄金",
        "GOLD", "XAU", "GOLD PRICE", "BULLION",
    ),
    "CRYPTO": (
        "比特币", "BTC", "以太坊", "虚拟币", "加密货币", "币圈", "爆仓", "数字货币",
        "BITCOIN", "CRYPTO", "ETHEREUM", "ETH", "SOLANA", "CRYPTOCURRENCY",
    ),
    "US": (
        "纳斯达克", "纳指", "美股", "英伟达", "标普", "道指", "美联储", "华尔街", "科技股",
        "NASDAQ", "S&P", "SP500", "NVIDIA", "NVDA", "WALL STREET", "FED", "FEDERAL RESERVE",
        "DOW JONES", "TREASURY", "YIELD", "TESLA", "APPLE", "RATE CUT", "TARIFF",
    ),
    "CN": (
        "A股", "大盘", "上证", "股市", "牛市", "基金", "开户", "券商", "涨停", "跌停", "散户", "科创板", "亏麻",
        "CHINA STOCK", "CSI 300", "SHANGHAI",
    ),
    "HK": (
        "港股", "恒生", "恒科", "中概股",
        "HANG SENG", "HONG KONG STOCK", "ALIBABA", "TENCENT", "BABA",
    ),
}

GENERIC_FINANCE_KEYWORDS: Tuple[str, ...] = (
    "理财", "定投", "股票", "炒股", "暴富", "晒收益", "翻倍", "梭哈", "踏空", "回本", "割肉", "解套",
    "STOCK", "MARKET", "EARNINGS", "IPO", "ETF", "INFLATION", "INTEREST RATE", "BOND", "INVESTOR", "RALLY", "TRADING",
)

EUPHORIA_KEYWORDS: Tuple[str, ...] = (
    "新高", "暴涨", "大涨", "狂飙", "疯抢", "抢购", "排队", "牛市", "翻倍", "开户", "暴富", "涨停", "冲破", "突破",
    "SURGE", "SURGES", "SURGING", "SOAR", "SOARS", "SOARING", "RALLY", "RALLIES", "RALLYING",
    "RECORD HIGH", "ALL-TIME HIGH", "ATH", "BOOM", "BULL", "JUMP", "JUMPS", "GAIN", "GAINS", "HIGHEST", "BREAKOUT",
)

PANIC_KEYWORDS: Tuple[str, ...] = (
    "暴跌", "大跌", "崩盘", "跳水", "爆仓", "跌停", "亏麻", "腰斩", "割肉", "熔断", "血亏", "抛售",
    "CRASH", "CRASHES", "PLUNGE", "PLUNGES", "PLUNGING", "TUMBLE", "TUMBLES", "SLUMP", "SLUMPS",
    "DROP", "DROPS", "FALL", "FALLS", "SELLOFF", "SELL-OFF", "RECESSION", "PANIC", "LIQUIDATION", "TANKING",
)


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def _zone_from_score(score: float) -> XhsZone:
    if score < 30.0:
        return "冰点冷清"
    if score < 55.0:
        return "理性温和"
    if score < 75.0:
        return "破圈升温"
    return "擦鞋童警报"


def _score_etf_premium(premium_pct: float) -> float:
    """将 ETF 场内溢价率映射为 0-100 散户抢筹分值（折价冷清 -> 高溢价过热）。"""
    pts = [
        (-3.0, 4.0),
        (-1.0, 14.0),
        (0.0, 32.0),
        (1.0, 45.0),
        (2.5, 60.0),
        (5.0, 78.0),
        (10.0, 94.0),
        (16.0, 100.0),
    ]
    if premium_pct <= pts[0][0]:
        return pts[0][1]
    if premium_pct >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= premium_pct <= x1:
            t = (premium_pct - x0) / (x1 - x0)
            return round(y0 + t * (y1 - y0), 1)
    return 50.0


def _score_stretch(ma20_dist_pct: float, rsi14: float) -> float:
    """结合 MA20 偏离率与 RSI(14) 映射为 0-100 技术面超买温度。"""
    dist_score = _clamp(50.0 + ma20_dist_pct * 4.5, 5.0, 98.0)
    rsi_score = _clamp((rsi14 - 20.0) / 60.0 * 100.0, 4.0, 98.0)
    return round(dist_score * 0.55 + rsi_score * 0.45, 1)


def _compute_rsi14(closes: pd.Series) -> pd.Series:
    delta = closes.diff()
    gain = delta.clip(lower=0.0).rolling(window=14, min_periods=5).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=14, min_periods=5).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _kw_match(title: str, upper_title: str, kw: str) -> bool:
    if kw.isascii():
        # 短英文词使用词边界匹配，避免把 FED / ETH / ATH 误匹配到无关单词内部
        pattern = r"(?<![A-Z0-9])" + re.escape(kw.upper()) + r"(?![A-Z0-9])"
        return re.search(pattern, upper_title) is not None
    return kw in title


def _classify_headline(title: str, default_asset: Optional[str] = None) -> Tuple[Optional[str], XhsPolarity]:
    matched_key: Optional[str] = None
    upper_title = title.upper()
    for asset_key, keywords in ASSET_KEYWORDS.items():
        if any(_kw_match(title, upper_title, kw) for kw in keywords):
            matched_key = asset_key
            break
    if not matched_key and any(_kw_match(title, upper_title, kw) for kw in GENERIC_FINANCE_KEYWORDS):
        matched_key = "ALL"
    if not matched_key and default_asset:
        matched_key = default_asset

    if not matched_key:
        return None, "neutral"

    if any(_kw_match(title, upper_title, kw) for kw in PANIC_KEYWORDS):
        return matched_key, "panic"
    if any(_kw_match(title, upper_title, kw) for kw in EUPHORIA_KEYWORDS):
        return matched_key, "euphoria"
    if re.search(r"\+\d+(?:\.\d+)?%", upper_title):
        return matched_key, "euphoria"
    if re.search(r"-\d+(?:\.\d+)?%", upper_title):
        return matched_key, "panic"
    return matched_key, "neutral"


class XhsSentimentService:
    """付鹏「小红书指数 · 散户破圈情绪雷达」多源代理 + 主观风向标打卡服务"""

    _overview_cache: TTLCache = TTLCache(maxsize=4, ttl=300)
    _locks: Dict[int, asyncio.Lock] = {}

    def __init__(self) -> None:
        default_db = Path(__file__).resolve().parents[2] / "data" / "xhs_sentiment.db"
        self._db_path = Path(os.getenv("XHS_DB_PATH", str(default_db)))
        self._init_db()

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        if loop_id not in cls._locks:
            cls._locks[loop_id] = asyncio.Lock()
        return cls._locks[loop_id]

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS xhs_checkins (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    date_key TEXT NOT NULL,
                    asset_key TEXT NOT NULL,
                    heat_level INTEGER NOT NULL,
                    score REAL NOT NULL,
                    observation TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    objective_score REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS xhs_daily_snapshots (
                    date_key TEXT PRIMARY KEY,
                    objective_score REAL NOT NULL,
                    etf_premium_avg REAL,
                    social_buzz_score REAL,
                    market_stretch_score REAL,
                    global_sentiment_score REAL,
                    hot_hits INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def invalidate_cache(self) -> None:
        self._overview_cache.clear()

    def list_checkins(self, limit: int = 20) -> List[XhsCheckinItem]:
        with sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, date_key, asset_key, heat_level, score,
                       observation, tags_json, objective_score
                FROM xhs_checkins
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()

        items: List[XhsCheckinItem] = []
        for row in rows:
            try:
                tags = json.loads(row[7] or "[]")
            except Exception:
                tags = []
            asset_key = row[3] if row[3] in ASSET_LABELS else "ALL"
            items.append(
                XhsCheckinItem(
                    id=int(row[0]),
                    createdAt=str(row[1]),
                    dateKey=str(row[2]),
                    assetKey=asset_key,  # type: ignore[arg-type]
                    assetLabel=ASSET_LABELS.get(asset_key, "全市场情绪"),
                    heatLevel=int(row[4]),
                    score=round(float(row[5]), 1),
                    observation=str(row[6]),
                    tags=[str(t) for t in tags][:5],
                    objectiveScoreAtTime=round(float(row[8]), 1) if row[8] is not None else None,
                )
            )
        return items

    def create_checkin(
        self, req: XhsCheckinCreateRequest, objective_score: Optional[float] = None
    ) -> XhsCheckinItem:
        now = datetime.now()
        created_at = now.strftime("%Y-%m-%d %H:%M:%S")
        date_key = now.strftime("%Y-%m-%d")
        score = HEAT_LEVEL_SCORES.get(req.heatLevel, 54.0)
        clean_tags = [t.strip()[:20] for t in req.tags if t and t.strip()][:5]
        clean_obs = req.observation.strip()

        with sqlite3.connect(self._db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO xhs_checkins (
                    created_at, date_key, asset_key, heat_level, score,
                    observation, tags_json, objective_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    date_key,
                    req.assetKey,
                    req.heatLevel,
                    score,
                    clean_obs,
                    json.dumps(clean_tags, ensure_ascii=False),
                    objective_score,
                ),
            )
            new_id = int(cur.lastrowid)
            conn.commit()

        self.invalidate_cache()
        return XhsCheckinItem(
            id=new_id,
            createdAt=created_at,
            dateKey=date_key,
            assetKey=req.assetKey,
            assetLabel=ASSET_LABELS.get(req.assetKey, "全市场情绪"),
            heatLevel=req.heatLevel,
            score=score,
            observation=clean_obs,
            tags=clean_tags,
            objectiveScoreAtTime=round(objective_score, 1) if objective_score is not None else None,
        )

    def delete_checkin(self, checkin_id: int) -> bool:
        with sqlite3.connect(self._db_path) as conn:
            cur = conn.execute("DELETE FROM xhs_checkins WHERE id = ?", (checkin_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            self.invalidate_cache()
        return deleted

    def _save_daily_snapshot(
        self,
        date_key: str,
        objective_score: float,
        etf_premium_avg: Optional[float],
        social_buzz_score: float,
        market_stretch_score: float,
        global_sentiment_score: float,
        hot_hits: int,
    ) -> None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO xhs_daily_snapshots (
                        date_key, objective_score, etf_premium_avg, social_buzz_score,
                        market_stretch_score, global_sentiment_score, hot_hits, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(date_key) DO UPDATE SET
                        objective_score = excluded.objective_score,
                        etf_premium_avg = excluded.etf_premium_avg,
                        social_buzz_score = excluded.social_buzz_score,
                        market_stretch_score = excluded.market_stretch_score,
                        global_sentiment_score = excluded.global_sentiment_score,
                        hot_hits = excluded.hot_hits,
                        updated_at = excluded.updated_at
                    """,
                    (
                        date_key,
                        objective_score,
                        etf_premium_avg,
                        social_buzz_score,
                        market_stretch_score,
                        global_sentiment_score,
                        hot_hits,
                        now_str,
                    ),
                )
                conn.commit()
        except Exception as exc:
            logger.warning("Failed to save daily XHS snapshot: %s", exc)

    def _load_daily_snapshots(self) -> Dict[str, Dict[str, Any]]:
        result: Dict[str, Dict[str, Any]] = {}
        try:
            with sqlite3.connect(self._db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT date_key, objective_score, etf_premium_avg
                    FROM xhs_daily_snapshots
                    ORDER BY date_key DESC
                    LIMIT 90
                    """
                ).fetchall()
            for r in rows:
                result[str(r[0])] = {
                    "objectiveScore": float(r[1]),
                    "etfPremiumAvg": float(r[2]) if r[2] is not None else None,
                }
        except Exception as exc:
            logger.warning("Failed to load daily XHS snapshots: %s", exc)
        return result

    def _compute_subjective_anchor(
        self, checkins: List[XhsCheckinItem]
    ) -> Tuple[Optional[float], float]:
        """近 7 天主观打卡按指数衰减合成主观锚点，最高占综合指数 20% 权重。"""
        if not checkins:
            return None, 0.0
        now = datetime.now()
        weighted_sum = 0.0
        total_decay = 0.0
        recent_count = 0
        for item in checkins:
            try:
                dt = datetime.strptime(item.createdAt, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
            if age_days > 7.0:
                continue
            decay = math.exp(-age_days * math.log(2.0) / 3.0)
            weighted_sum += item.score * decay
            total_decay += decay
            recent_count += 1

        if total_decay <= 0.0 or recent_count == 0:
            return None, 0.0

        subj_score = round(weighted_sum / total_decay, 1)
        weight = round(min(0.20, 0.08 + 0.12 * min(1.0, total_decay / 1.5)), 2)
        return subj_score, weight

    async def _fetch_etf_premiums(
        self, client: httpx.AsyncClient
    ) -> Dict[str, Dict[str, Any]]:
        """并发拉取腾讯 ETF 现价 + 东财 F10 最新官方净值，计算真实场内溢价率。"""
        tx_codes = ",".join(item["tx"] for item in TRACKED_ETFS)
        spots: Dict[str, float] = {}
        try:
            resp = await client.get(
                f"https://qt.gtimg.cn/q={tx_codes}",
                headers=DEFAULT_HEADERS,
                timeout=6.0,
            )
            resp.raise_for_status()
            for line in resp.text.strip().splitlines():
                m = re.match(r'^v_([a-z]{2}\d{6})="(.+)";?$', line.strip())
                if not m:
                    continue
                tx_key, body = m.group(1), m.group(2)
                parts = body.split("~")
                if len(parts) > 3 and parts[3]:
                    try:
                        val = float(parts[3])
                        if val > 0:
                            spots[tx_key] = val
                    except ValueError:
                        pass
        except Exception as exc:
            logger.warning("Tencent ETF spot fetch failed: %s", exc)

        async def _fetch_nav(etf: Dict[str, str]) -> Tuple[str, Optional[float], Optional[str]]:
            try:
                r = await client.get(
                    "https://api.fund.eastmoney.com/f10/lsjz",
                    params={"fundCode": etf["code"], "pageIndex": 1, "pageSize": 3},
                    headers={**DEFAULT_HEADERS, "Referer": "https://fundf10.eastmoney.com/"},
                    timeout=6.0,
                )
                r.raise_for_status()
                rows = ((r.json() or {}).get("Data") or {}).get("LSJZList") or []
                for row in rows:
                    dwjz = row.get("DWJZ")
                    if dwjz:
                        nav_val = float(dwjz)
                        if nav_val > 0:
                            return etf["code"], nav_val, str(row.get("FSRQ") or "")
            except Exception as exc:
                logger.warning("Eastmoney NAV fetch failed [%s]: %s", etf["code"], exc)
            return etf["code"], None, None

        nav_results = await asyncio.gather(*(_fetch_nav(e) for e in TRACKED_ETFS))
        nav_map = {code: (nav, fsrq) for code, nav, fsrq in nav_results}

        out: Dict[str, Dict[str, Any]] = {}
        for etf in TRACKED_ETFS:
            code = etf["code"]
            spot = spots.get(etf["tx"])
            nav, fsrq = nav_map.get(code, (None, None))
            if spot and nav and nav > 0:
                premium = round((spot - nav) / nav * 100.0, 2)
                out[code] = {
                    "code": code,
                    "name": etf["name"],
                    "asset": etf["asset"],
                    "spot": spot,
                    "nav": nav,
                    "navDate": fsrq,
                    "premiumPct": premium,
                    "score": _score_etf_premium(premium),
                }
        return out

    async def _fetch_overseas_pulse(
        self, client: httpx.AsyncClient
    ) -> Tuple[List[Tuple[str, str, int, Optional[str]]], List[str]]:
        """通过 Cloudflare Worker (pulse.nextify.cn) 聚合海外公开热搜、应用商店与社区/维基热度。"""
        pulse_url = (settings.GLOBAL_PULSE_URL or "").strip()
        if not pulse_url:
            return [], []
        headers = dict(DEFAULT_HEADERS)
        if settings.GLOBAL_PULSE_TOKEN:
            headers["X-Pulse-Token"] = settings.GLOBAL_PULSE_TOKEN
        try:
            r = await client.get(pulse_url, headers=headers, timeout=9.0)
            r.raise_for_status()
            payload = r.json() or {}
            items = payload.get("items") or []
            sources = [str(s) for s in (payload.get("sources") or []) if s]
            rows: List[Tuple[str, str, int, Optional[str]]] = []
            allowed = {
                "Google US",
                "Google 财经",
                "Hacker News",
                "CoinGecko",
                "App Store US",
                "App Store CN",
                "ApeWisdom",
                "Wikipedia",
            }
            for item in items:
                if not isinstance(item, dict):
                    continue
                platform = str(item.get("platform") or "").strip()
                title = html.unescape(str(item.get("title") or "")).strip()
                if platform not in allowed or not title:
                    continue
                try:
                    rank = max(1, int(item.get("rank") or 1))
                except (TypeError, ValueError):
                    rank = 1
                raw_hint = item.get("assetHint")
                asset_hint = str(raw_hint).strip().upper() if raw_hint else None
                if asset_hint not in {"US", "GOLD", "CRYPTO", "CN", "HK", "ALL"}:
                    asset_hint = None
                rows.append((platform, title, rank, asset_hint))
            return rows, sources
        except Exception as exc:
            logger.warning("Overseas pulse fetch failed (%s): %s", pulse_url, exc)
            return [], []

    async def _fetch_hot_searches(
        self, client: httpx.AsyncClient
    ) -> Tuple[List[XhsHotTopic], Dict[str, int], float, List[str]]:
        """并发抓取国内（百度/微博/头条）+ 海外中转（Google/HN/CoinGecko）公开热榜，捕捉双边破圈讨论度。"""
        sources_ok: List[str] = []

        async def _baidu() -> List[Tuple[str, int]]:
            try:
                r = await client.get(
                    "https://top.baidu.com/api/board",
                    params={"platform": "wise", "tab": "realtime"},
                    headers=DEFAULT_HEADERS,
                    timeout=5.5,
                )
                r.raise_for_status()
                cards = ((r.json() or {}).get("data") or {}).get("cards") or []
                titles: List[Tuple[str, int]] = []
                rank = 0
                for card in cards:
                    for block in card.get("content") or []:
                        nested = block.get("content") if isinstance(block, dict) else None
                        items = nested if isinstance(nested, list) else [block]
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            word = str(item.get("word") or item.get("query") or "").strip()
                            if word:
                                rank += 1
                                titles.append((word, rank))
                if titles:
                    sources_ok.append("百度热搜")
                return titles[:45]
            except Exception as exc:
                logger.warning("Baidu hot search failed: %s", exc)
                return []

        async def _weibo() -> List[Tuple[str, int]]:
            try:
                r = await client.get(
                    "https://weibo.com/ajax/side/hotSearch",
                    headers={**DEFAULT_HEADERS, "Referer": "https://weibo.com/"},
                    timeout=5.5,
                )
                r.raise_for_status()
                realtime = ((r.json() or {}).get("data") or {}).get("realtime") or []
                titles: List[Tuple[str, int]] = []
                for idx, item in enumerate(realtime[:45], start=1):
                    if not isinstance(item, dict):
                        continue
                    word = str(item.get("note") or item.get("word") or "").strip()
                    if word:
                        titles.append((word, idx))
                if titles:
                    sources_ok.append("微博热搜")
                return titles
            except Exception as exc:
                logger.warning("Weibo hot search failed: %s", exc)
                return []

        async def _toutiao() -> List[Tuple[str, int]]:
            try:
                r = await client.get(
                    "https://www.toutiao.com/hot-event/hot-board/",
                    params={"origin": "toutiao_pc"},
                    headers=DEFAULT_HEADERS,
                    timeout=5.5,
                )
                r.raise_for_status()
                items = (r.json() or {}).get("data") or []
                titles: List[Tuple[str, int]] = []
                for idx, item in enumerate(items[:45], start=1):
                    if not isinstance(item, dict):
                        continue
                    word = str(item.get("Title") or "").strip()
                    if word:
                        titles.append((word, idx))
                if titles:
                    sources_ok.append("头条热榜")
                return titles
            except Exception as exc:
                logger.warning("Toutiao hot board failed: %s", exc)
                return []

        async def _appstore_cn() -> List[Tuple[str, int]]:
            cn_apps = ("同花顺", "东方财富", "蚂蚁财富", "雪球", "大智慧", "通达信", "富途", "老虎", "天天基金", "涨乐财富通")
            try:
                r = await client.get(
                    "https://rss.applemarketingtools.com/api/v2/cn/apps/top-free/50/apps.json",
                    headers=DEFAULT_HEADERS,
                    timeout=5.5,
                )
                r.raise_for_status()
                results = ((r.json() or {}).get("feed") or {}).get("results") or []
                hits: List[Tuple[str, int]] = []
                for idx, app in enumerate(results, start=1):
                    if not isinstance(app, dict):
                        continue
                    name = str(app.get("name") or "").strip()
                    if name and any(kw in name for kw in cn_apps):
                        hits.append((f"{name} 冲进国区免费榜 #{idx}", idx))
                if hits:
                    sources_ok.append("App Store CN")
                return hits
            except Exception as exc:
                logger.debug("Direct App Store CN RSS fetch skipped: %s", exc)
                return []

        baidu_list, weibo_list, toutiao_list, cn_app_list, overseas_res = await asyncio.gather(
            _baidu(), _weibo(), _toutiao(), _appstore_cn(), self._fetch_overseas_pulse(client)
        )
        overseas_rows, overseas_sources = overseas_res
        for src in overseas_sources:
            if src not in sources_ok:
                sources_ok.append(src)

        cn_topics: List[XhsHotTopic] = []
        global_topics: List[XhsHotTopic] = []
        seen_titles = set()
        asset_hits: Dict[str, int] = {k: 0 for k in ("US", "GOLD", "CRYPTO", "CN", "HK", "ALL")}
        buzz_points = 0.0

        cn_batches: List[Tuple[Any, List[Tuple[str, int]]]] = [
            ("微博热搜", weibo_list),
            ("百度热搜", baidu_list),
            ("头条热榜", toutiao_list),
        ]
        for platform_name, rows in cn_batches:
            for title, rank in rows:
                norm = title.strip()
                if not norm or norm in seen_titles:
                    continue
                asset_key, polarity = _classify_headline(norm)
                if not asset_key:
                    continue
                seen_titles.add(norm)
                asset_hits[asset_key] = asset_hits.get(asset_key, 0) + 1
                rank_weight = 1.6 if rank <= 10 else (1.15 if rank <= 25 else 0.85)
                if polarity == "euphoria":
                    buzz_points += 14.0 * rank_weight
                elif polarity == "panic":
                    buzz_points -= 4.0 * rank_weight
                else:
                    buzz_points += 8.5 * rank_weight

                cn_topics.append(
                    XhsHotTopic(
                        platform=platform_name,
                        title=norm[:64],
                        matchedAsset=ASSET_LABELS.get(asset_key, "全市场情绪"),
                        rank=rank,
                        polarity=polarity,
                        region="CN",
                    )
                )

        # Direct App Store CN fallback entries
        cn_app_kept = 0
        for title, rank in cn_app_list:
            norm = title.strip()
            if not norm or norm in seen_titles or cn_app_kept >= 2:
                continue
            seen_titles.add(norm)
            cn_app_kept += 1
            asset_hits["CN"] = asset_hits.get("CN", 0) + 1
            buzz_points += 22.0 if rank <= 10 else (15.0 if rank <= 20 else 9.0)
            cn_topics.append(
                XhsHotTopic(
                    platform="App Store CN",
                    title=norm[:64],
                    matchedAsset=ASSET_LABELS["CN"],
                    rank=rank,
                    polarity="euphoria" if rank <= 20 else "neutral",
                    region="CN",
                )
            )

        platform_kept: Dict[str, int] = {}
        platform_caps: Dict[str, int] = {
            "CoinGecko": 2,
            "ApeWisdom": 3,
            "Wikipedia": 2,
            "App Store US": 2,
            "App Store CN": 2,
        }
        for platform_name, title, rank, asset_hint in overseas_rows:
            norm = title.strip()
            if not norm or norm in seen_titles:
                continue
            cap = platform_caps.get(platform_name)
            if cap is not None and platform_kept.get(platform_name, 0) >= cap:
                continue

            if platform_name == "App Store CN":
                asset_key = asset_hint or "CN"
                seen_titles.add(norm)
                platform_kept[platform_name] = platform_kept.get(platform_name, 0) + 1
                asset_hits[asset_key] = asset_hits.get(asset_key, 0) + 1
                buzz_points += 22.0 if rank <= 10 else (15.0 if rank <= 20 else 9.0)
                cn_topics.append(
                    XhsHotTopic(
                        platform="App Store CN",
                        title=norm[:64],
                        matchedAsset=ASSET_LABELS.get(asset_key, "A股科技"),
                        rank=rank,
                        polarity="euphoria" if rank <= 20 else "neutral",
                        region="CN",
                    )
                )
                continue

            if platform_name == "CoinGecko":
                asset_key, polarity = _classify_headline(norm, default_asset=asset_hint or "CRYPTO")
            elif platform_name == "App Store US":
                asset_key = asset_hint or "CRYPTO"
                polarity = "euphoria" if rank <= 20 else "neutral"
            elif platform_name == "ApeWisdom":
                asset_key, polarity = _classify_headline(norm, default_asset=asset_hint or "US")
                if "+" in norm and any(tok in norm for tok in ("+5", "+6", "+7", "+8", "+9", "+10", "+20")):
                    polarity = "euphoria"
            elif platform_name == "Wikipedia":
                asset_key = asset_hint or "US"
                spike_match = re.search(r"(\d+(?:\.\d+)?)x", norm)
                ratio = float(spike_match.group(1)) if spike_match else 1.0
                polarity = "euphoria" if ratio >= 1.8 else "neutral"
            else:
                asset_key, polarity = _classify_headline(norm, default_asset=asset_hint)

            if not asset_key:
                continue
            seen_titles.add(norm)
            platform_kept[platform_name] = platform_kept.get(platform_name, 0) + 1
            asset_hits[asset_key] = asset_hits.get(asset_key, 0) + 1

            if platform_name == "App Store US":
                buzz_points += 24.0 if rank <= 10 else (16.0 if rank <= 20 else 9.0)
            elif platform_name == "Wikipedia":
                spike_match = re.search(r"(\d+(?:\.\d+)?)x", norm)
                ratio = float(spike_match.group(1)) if spike_match else 1.0
                buzz_points += 18.0 if ratio >= 2.0 else (11.0 if ratio >= 1.4 else 5.0)
            elif platform_name == "ApeWisdom":
                buzz_points += 8.0 if polarity == "euphoria" else 5.0
            else:
                rank_weight = 1.3 if rank <= 8 else 0.85
                if polarity == "euphoria":
                    buzz_points += 10.0 * rank_weight
                elif polarity == "panic":
                    buzz_points -= 3.0 * rank_weight
                else:
                    buzz_points += 6.0 * rank_weight

            global_topics.append(
                XhsHotTopic(
                    platform=platform_name,  # type: ignore[arg-type]
                    title=norm[:72],
                    matchedAsset=ASSET_LABELS.get(asset_key, "全市场情绪"),
                    rank=rank,
                    polarity=polarity,
                    region="GLOBAL",
                )
            )

        cn_topics.sort(key=lambda t: (0 if t.polarity == "euphoria" else 1, t.rank))
        global_topics.sort(key=lambda t: (0 if t.polarity == "euphoria" else 1, t.rank))
        merged_topics = cn_topics[:6] + global_topics[:8]
        merged_topics.sort(key=lambda t: (0 if t.polarity == "euphoria" else 1, t.rank))

        social_score = round(_clamp(28.0 + buzz_points, 12.0, 98.0), 1)
        return merged_topics, asset_hits, social_score, sources_ok

    async def _fetch_global_sentiment(
        self, client: httpx.AsyncClient
    ) -> Tuple[Optional[float], Optional[float], Dict[str, float], Dict[str, float]]:
        """拉取 CNN 贪婪指数与 Alternative.me 加密恐慌贪婪指数及其近 60 日真实历史。"""
        cnn_latest: Optional[float] = None
        crypto_latest: Optional[float] = None
        cnn_hist: Dict[str, float] = {}
        crypto_hist: Dict[str, float] = {}

        async def _load_cnn() -> None:
            nonlocal cnn_latest
            try:
                data = await market_data_service._fetch_cnn_fng_data(client)
                fg = data.get("fear_and_greed") or {}
                if fg.get("score") is not None:
                    cnn_latest = round(float(fg["score"]), 1)
                hist_rows = ((data.get("fear_and_greed_historical") or {}).get("data")) or []
                for row in hist_rows[-75:]:
                    ts = row.get("x")
                    val = row.get("y")
                    if ts is None or val is None:
                        continue
                    dt_str = datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                    cnn_hist[dt_str] = round(float(val), 1)
            except Exception as exc:
                logger.warning("CNN F&G fetch failed for XHS index: %s", exc)

        async def _load_crypto() -> None:
            nonlocal crypto_latest
            try:
                r = await client.get(
                    "https://api.alternative.me/fng/",
                    params={"limit": 65},
                    headers=DEFAULT_HEADERS,
                    timeout=6.0,
                )
                r.raise_for_status()
                rows = (r.json() or {}).get("data") or []
                for idx, row in enumerate(rows):
                    val_raw = row.get("value")
                    ts_raw = row.get("timestamp")
                    if val_raw is None:
                        continue
                    val = round(float(val_raw), 1)
                    if idx == 0:
                        crypto_latest = val
                    if ts_raw is not None:
                        try:
                            dt_str = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc).strftime("%Y-%m-%d")
                            crypto_hist[dt_str] = val
                        except Exception:
                            pass
            except Exception as exc:
                logger.warning("Crypto F&G fetch failed for XHS index: %s", exc)

        await asyncio.gather(_load_cnn(), _load_crypto())
        return cnn_latest, crypto_latest, cnn_hist, crypto_hist

    def _compute_asset_stretches_sync(
        self,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[float]]]:
        """复用已缓存的真实日线，计算 5 大资产 MA20 偏离度、RSI14 以及近 60 日技术超买温度。"""
        end_str = datetime.now().strftime("%Y-%m-%d")
        start_str = (datetime.now() - timedelta(days=115)).strftime("%Y-%m-%d")
        latest_by_asset: Dict[str, Dict[str, Any]] = {}
        daily_stretch_map: Dict[str, List[float]] = {}

        for cfg in TRACKED_ASSETS:
            key = str(cfg["key"])
            symbol = str(cfg["symbol"])
            try:
                df, source = market_data_service.get_historical_bars(
                    symbol=symbol,
                    timeframe="1D",
                    start_date=start_str,
                    end_date=end_str,
                )
                if df is None or len(df) < 15:
                    continue
                sub = df.copy()
                closes = sub["close"].astype(float)
                ma20 = closes.rolling(window=20, min_periods=5).mean()
                dist_pct = (closes - ma20) / ma20.replace(0, np.nan) * 100.0
                rsi14 = _compute_rsi14(closes)

                sub["dist_pct"] = dist_pct.fillna(0.0)
                sub["rsi14"] = rsi14
                last = sub.iloc[-1]
                last_dist = round(float(last["dist_pct"]), 2)
                last_rsi = round(float(last["rsi14"]), 1)
                latest_by_asset[key] = {
                    "distPct": last_dist,
                    "rsi14": last_rsi,
                    "score": _score_stretch(last_dist, last_rsi),
                    "source": source,
                }
                for _, row in sub.tail(65).iterrows():
                    d_str = str(row["date"])[:10]
                    sc = _score_stretch(float(row["dist_pct"]), float(row["rsi14"]))
                    daily_stretch_map.setdefault(d_str, []).append(sc)
            except Exception as exc:
                logger.warning("Stretch fetch failed [%s/%s]: %s", key, symbol, exc)

        return latest_by_asset, daily_stretch_map

    async def get_overview(self, force: bool = False) -> XhsOverviewResponse:
        cache_key = "overview"
        if not force and cache_key in self._overview_cache:
            return self._overview_cache[cache_key]

        lock = self._get_lock()
        async with lock:
            if not force and cache_key in self._overview_cache:
                return self._overview_cache[cache_key]

            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                etf_task = self._fetch_etf_premiums(client)
                hot_task = self._fetch_hot_searches(client)
                global_task = self._fetch_global_sentiment(client)
                stretch_task = asyncio.to_thread(self._compute_asset_stretches_sync)

                etf_map, hot_res, global_res, stretch_res = await asyncio.gather(
                    etf_task, hot_task, global_task, stretch_task
                )

            hot_topics, asset_hits, social_score, hot_sources = hot_res
            cnn_latest, crypto_latest, cnn_hist, crypto_hist = global_res
            asset_stretches, daily_stretch_map = stretch_res

            premium_values = [v["premiumPct"] for v in etf_map.values()]
            if premium_values:
                avg_premium = round(sum(premium_values) / len(premium_values), 2)
                max_etf = max(etf_map.values(), key=lambda x: x["premiumPct"])
                etf_dim_score = round(
                    _score_etf_premium(avg_premium) * 0.55 + max_etf["score"] * 0.45, 1
                )
                etf_detail = (
                    f"5只热门ETF均溢价 {avg_premium:+.2f}%，峰值 {max_etf['name']}({max_etf['code']}) {max_etf['premiumPct']:+.2f}%"
                )
            else:
                avg_premium = None
                etf_dim_score = 45.0
                etf_detail = "ETF 净值接口暂不可用，已降级为中性权重"

            total_hits = len(hot_topics)
            cn_hits = sum(1 for t in hot_topics if t.region == "CN")
            global_hits = sum(1 for t in hot_topics if t.region == "GLOBAL")
            euphoria_hits = sum(1 for t in hot_topics if t.polarity == "euphoria")
            if total_hits > 0:
                social_detail = (
                    f"实时命中 {total_hits} 条金融话题（国内 {cn_hits} / 海外 {global_hits}，狂热类 {euphoria_hits} 条）"
                )
            else:
                social_detail = "海内外主流热搜暂未出现金融资产刷屏，大众关注度处于冷静期"

            stretch_scores = [v["score"] for v in asset_stretches.values()]
            if stretch_scores:
                market_stretch_score = round(sum(stretch_scores) / len(stretch_scores), 1)
                hottest_stretch_key = max(asset_stretches.keys(), key=lambda k: asset_stretches[k]["score"])
                hs = asset_stretches[hottest_stretch_key]
                stretch_detail = (
                    f"{ASSET_LABELS[hottest_stretch_key]} 偏离MA20 {hs['distPct']:+.2f}% · RSI14={hs['rsi14']:.0f}"
                )
            else:
                market_stretch_score = 50.0
                stretch_detail = "日线偏离数据暂不可用"

            global_parts: List[float] = []
            global_bits: List[str] = []
            if cnn_latest is not None:
                global_parts.append(cnn_latest)
                global_bits.append(f"CNN F&G {cnn_latest:.0f}")
            if crypto_latest is not None:
                global_parts.append(crypto_latest)
                global_bits.append(f"Crypto F&G {crypto_latest:.0f}")
            global_score = round(sum(global_parts) / len(global_parts), 1) if global_parts else 50.0
            global_detail = " · ".join(global_bits) if global_bits else "全球情绪接口暂不可用"

            dimensions = [
                XhsDimensionBreakdown(
                    key="etf_premium",
                    label="QDII / 热门 ETF 抢筹溢价",
                    score=etf_dim_score,
                    weight=0.35,
                    detail=etf_detail,
                    source="Tencent + Eastmoney NAV",
                ),
                XhsDimensionBreakdown(
                    key="market_stretch",
                    label="主流资产趋势超买偏离",
                    score=market_stretch_score,
                    weight=0.25,
                    detail=stretch_detail,
                    source="MA20 + RSI(14)",
                ),
                XhsDimensionBreakdown(
                    key="social_buzz",
                    label="全网大众热搜破圈度",
                    score=social_score,
                    weight=0.20,
                    detail=social_detail,
                    source=" · ".join(hot_sources) if hot_sources else "公开热搜",
                ),
                XhsDimensionBreakdown(
                    key="global_sentiment",
                    label="全球贪婪情绪共振",
                    score=global_score,
                    weight=0.20,
                    detail=global_detail,
                    source="CNN + Alternative.me",
                ),
            ]

            objective_score = round(sum(d.score * d.weight for d in dimensions), 1)

            assets: List[XhsAssetHeat] = []
            for cfg in TRACKED_ASSETS:
                a_key: XhsTrackedAssetKey = cfg["key"]  # type: ignore[assignment]
                a_name = str(cfg["name"])
                a_sym = str(cfg["symbol"])
                etf_code = cfg["etfCode"]
                etf_name = cfg["etfName"]

                etf_info = etf_map.get(etf_code) if etf_code else None
                if a_key == "US" and "513100" in etf_map and "513500" in etf_map:
                    e1, e2 = etf_map["513100"], etf_map["513500"]
                    etf_info = e1 if e1["premiumPct"] >= e2["premiumPct"] else e2
                    etf_code = etf_info["code"]
                    etf_name = etf_info["name"]

                st_info = asset_stretches.get(a_key)
                hits = asset_hits.get(a_key, 0)

                weighted_components: List[Tuple[float, float]] = []
                drivers: List[str] = []

                if etf_info:
                    weighted_components.append((etf_info["score"], 0.45))
                    drivers.append(f"{etf_info['name']}溢价 {etf_info['premiumPct']:+.2f}%")
                if st_info:
                    weighted_components.append((st_info["score"], 0.35 if etf_info else 0.50))
                    drivers.append(f"距MA20 {st_info['distPct']:+.1f}% · RSI {st_info['rsi14']:.0f}")

                if a_key == "CRYPTO" and crypto_latest is not None:
                    weighted_components.append((crypto_latest, 0.35))
                    drivers.append(f"加密F&G {crypto_latest:.0f}")
                elif a_key == "US" and cnn_latest is not None:
                    weighted_components.append((cnn_latest, 0.15))

                if hits > 0:
                    hit_score = _clamp(42.0 + hits * 18.0, 42.0, 96.0)
                    weighted_components.append((hit_score, 0.15))
                    drivers.append(f"热搜命中 {hits} 条")
                else:
                    drivers.append("热搜冷静")

                if weighted_components:
                    w_sum = sum(w for _, w in weighted_components)
                    a_score = round(sum(s * w for s, w in weighted_components) / w_sum, 1)
                    avail = True
                else:
                    a_score = 50.0
                    avail = False

                assets.append(
                    XhsAssetHeat(
                        assetKey=a_key,
                        name=a_name,
                        symbol=a_sym,
                        score=a_score,
                        zone=_zone_from_score(a_score),
                        etfCode=etf_code,
                        etfName=etf_name,
                        etfPremiumPct=etf_info["premiumPct"] if etf_info else None,
                        momentumStretchPct=st_info["distPct"] if st_info else None,
                        hotSearchHits=hits,
                        drivers=drivers[:3],
                        available=avail,
                    )
                )

            assets.sort(key=lambda a: a.score, reverse=True)

            today_key = datetime.now().strftime("%Y-%m-%d")
            self._save_daily_snapshot(
                date_key=today_key,
                objective_score=objective_score,
                etf_premium_avg=avg_premium,
                social_buzz_score=social_score,
                market_stretch_score=market_stretch_score,
                global_sentiment_score=global_score,
                hot_hits=total_hits,
            )

            checkins = self.list_checkins(limit=20)
            subj_score, subj_weight = self._compute_subjective_anchor(checkins)
            if subj_score is not None and subj_weight > 0:
                composite_score = round(
                    objective_score * (1.0 - subj_weight) + subj_score * subj_weight, 1
                )
            else:
                composite_score = objective_score

            zone = _zone_from_score(composite_score)

            saved_snaps = self._load_daily_snapshots()
            checkins_by_date: Dict[str, List[XhsCheckinItem]] = {}
            for ck in checkins:
                checkins_by_date.setdefault(ck.dateKey, []).append(ck)

            all_dates = sorted(
                set(daily_stretch_map.keys())
                | set(cnn_hist.keys())
                | set(crypto_hist.keys())
                | set(saved_snaps.keys())
                | {today_key}
            )[-45:]

            history: List[XhsHistoryPoint] = []
            last_cnn: Optional[float] = None
            last_crypto: Optional[float] = None
            last_stretch: Optional[float] = None

            for d_str in all_dates:
                if d_str in cnn_hist:
                    last_cnn = cnn_hist[d_str]
                if d_str in crypto_hist:
                    last_crypto = crypto_hist[d_str]
                if d_str in daily_stretch_map and daily_stretch_map[d_str]:
                    last_stretch = round(sum(daily_stretch_map[d_str]) / len(daily_stretch_map[d_str]), 1)

                if d_str == today_key:
                    obj_val = objective_score
                    prem_avg = avg_premium
                elif d_str in saved_snaps:
                    obj_val = round(saved_snaps[d_str]["objectiveScore"], 1)
                    prem_avg = saved_snaps[d_str].get("etfPremiumAvg")
                else:
                    parts: List[Tuple[float, float]] = []
                    if last_stretch is not None:
                        parts.append((last_stretch, 0.50))
                    if last_cnn is not None:
                        parts.append((last_cnn, 0.30))
                    if last_crypto is not None:
                        parts.append((last_crypto, 0.20))
                    if not parts:
                        continue
                    w_tot = sum(w for _, w in parts)
                    obj_val = round(sum(v * w for v, w in parts) / w_tot, 1)
                    prem_avg = None

                day_checkins = checkins_by_date.get(d_str)
                ck_score: Optional[float] = None
                ck_note: Optional[str] = None
                if day_checkins:
                    ck_score = round(sum(c.score for c in day_checkins) / len(day_checkins), 1)
                    ck_note = day_checkins[0].observation
                    comp_val = round(obj_val * 0.85 + ck_score * 0.15, 1)
                elif d_str == today_key:
                    comp_val = composite_score
                else:
                    comp_val = obj_val

                history.append(
                    XhsHistoryPoint(
                        date=d_str,
                        objectiveScore=obj_val,
                        compositeScore=comp_val,
                        etfPremiumAvg=prem_avg,
                        cryptoFng=last_crypto,
                        cnnFng=last_cnn,
                        checkinScore=ck_score,
                        checkinNote=ck_note,
                    )
                )

            hottest = assets[0] if assets else None
            coldest = assets[-1] if assets else None
            contrarian_action, swcs_hint = self._build_guidance(
                composite_score=composite_score,
                zone=zone,
                hottest=hottest,
                coldest=coldest,
            )

            sources = ["Tencent ETF", "Eastmoney NAV", "CNN F&G", "Alternative.me"] + hot_sources
            response = XhsOverviewResponse(
                compositeScore=composite_score,
                objectiveScore=objective_score,
                subjectiveScore=subj_score,
                subjectiveWeight=subj_weight,
                zone=zone,
                contrarianAction=contrarian_action,
                swcsHint=swcs_hint,
                dimensions=dimensions,
                assets=assets,
                hotTopics=hot_topics,
                history=history,
                checkins=checkins,
                updatedAt=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                sources=sources,
            )
            self._overview_cache[cache_key] = response
            return response

    @staticmethod
    def _build_guidance(
        composite_score: float,
        zone: XhsZone,
        hottest: Optional[XhsAssetHeat],
        coldest: Optional[XhsAssetHeat],
    ) -> Tuple[str, str]:
        hot_str = (
            f"{hottest.name}（{hottest.score:.0f}分"
            + (f"，溢价 {hottest.etfPremiumPct:+.1f}%" if hottest.etfPremiumPct is not None else "")
            + "）"
            if hottest
            else "热门资产"
        )
        cold_str = f"{coldest.name}（{coldest.score:.0f}分）" if coldest else "冷门核心资产"

        if zone == "擦鞋童警报":
            return (
                f"情绪已进入「擦鞋童警报区」（{composite_score:.1f}），{hot_str}拥挤度极高。严禁追高高溢价品种，建议分批止盈并将超额仓位切回防御端。",
                "SWCS 建议：下调高热权益/黄金追高权重，增厚短债与现金缓冲垫，等待情绪回落至 55 以下再补仓。",
            )
        if zone == "破圈升温":
            return (
                f"局部资产出现破圈抢筹迹象（{composite_score:.1f}），重点警惕 {hot_str} 的高溢价回撤风险；对低热度的 {cold_str} 仍可按纪律持有。",
                f"SWCS 建议：维持核心底仓不动，对 {hottest.name if hottest else '过热仓位'} 暂停一次性加仓，改为严控溢价率的定投节奏。",
            )
        if zone == "理性温和":
            return (
                f"全市场大众情绪处于「理性温和区」（{composite_score:.1f}），暂无系统性擦鞋童风险；局部需留意 {hot_str} 的溢价波动，{cold_str} 筹码相对干净。",
                "SWCS 建议：按既定 ERP 与四桶安睡比例执行再平衡即可，无需因短期社交噪音打乱节奏。",
            )
        return (
            f"市场进入「冰点冷清区」（{composite_score:.1f}），社交平台鲜有晒收益声音，{cold_str} 具备较高的逆向赔率，适合分批左侧布局。",
            "SWCS 建议：可适度提高定投倍速，分批将闲置现金向低估核心资产倾斜，静待情绪均值回归。",
        )


xhs_sentiment_service = XhsSentimentService()
