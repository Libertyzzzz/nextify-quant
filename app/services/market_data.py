import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
from cachetools import TTLCache

from app.schemas.quant import (
    IndexCardSnapshot,
    IndexCatalogItem,
    IndexSparkPoint,
    MarketCode,
    MarketOverviewResponse,
    OverviewRange,
)

logger = logging.getLogger(__name__)

NY_TZ = ZoneInfo("America/New_York")
VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
}
YAHOO_HEADERS = {
    "User-Agent": "Mozilla/5.0",
}
YAHOO_TIMEOUT = httpx.Timeout(connect=2.5, read=6.0, write=5.0, pool=5.0)
SINA_HEADERS = {
    **YAHOO_HEADERS,
    "Referer": "https://finance.sina.com.cn",
}
EASTMONEY_HEADERS = {
    **DEFAULT_HEADERS,
    "Referer": "https://quote.eastmoney.com/",
    "Connection": "close",
}
CNN_HEADERS = {
    **DEFAULT_HEADERS,
    "Referer": "https://edition.cnn.com/",
}


class MarketDataUnavailableError(Exception):
    """当所有公开数据源均无法获取指定标的/指数行情时抛出"""

    def __init__(self, symbol: str, reason: str):
        self.symbol = symbol
        self.reason = reason
        super().__init__(f"{symbol}: {reason}")


@dataclass(frozen=True)
class IndexConfig:
    symbol: str
    name: str
    market: MarketCode
    featured: bool
    currency: str
    session_labels: Tuple[str, ...]
    unit: Optional[str] = None
    tx_code: Optional[str] = None
    em_secid: Optional[str] = None
    sina_hk: Optional[str] = None
    sina_us: Optional[str] = None
    yf_symbol: Optional[str] = None


INDEX_CATALOG: List[IndexConfig] = [
    IndexConfig(
        symbol="SH000001",
        name="上证指数",
        market="CN",
        featured=True,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sh000001",
        em_secid="1.000001",
        yf_symbol="000001.SS",
    ),
    IndexConfig(
        symbol="SZ399006",
        name="创业板指",
        market="CN",
        featured=True,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sz399006",
        em_secid="0.399006",
        yf_symbol="399006.SZ",
    ),
    IndexConfig(
        symbol="SH000300",
        name="沪深300",
        market="CN",
        featured=True,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sh000300",
        em_secid="1.000300",
        yf_symbol="000300.SS",
    ),
    IndexConfig(
        symbol="SH000688",
        name="科创50",
        market="CN",
        featured=True,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sh000688",
        em_secid="1.000688",
    ),
    IndexConfig(
        symbol="CSI930955",
        name="红利低波100",
        market="CN",
        featured=True,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        em_secid="2.930955",
    ),
    IndexConfig(
        symbol="HSTECH",
        name="恒生科技",
        market="HK",
        featured=True,
        currency="HKD",
        session_labels=("09:30", "12:00/13:00", "16:00"),
        tx_code="hkHSTECH",
        em_secid="124.HSTECH",
        sina_hk="HSTECH",
    ),
    IndexConfig(
        symbol="IXIC",
        name="纳斯达克综合",
        market="US",
        featured=True,
        currency="USD",
        session_labels=("09:30", "12:45", "16:00 ET"),
        tx_code="us.IXIC",
        em_secid="100.NDX",
        sina_us=".IXIC",
        yf_symbol="^IXIC",
    ),
    IndexConfig(
        symbol="NDX",
        name="纳斯达克100",
        market="US",
        featured=True,
        currency="USD",
        session_labels=("09:30", "12:45", "16:00 ET"),
        tx_code="us.NDX",
        sina_us=".NDX",
        yf_symbol="^NDX",
    ),
    IndexConfig(
        symbol="SPX",
        name="标普500",
        market="US",
        featured=True,
        currency="USD",
        session_labels=("09:30", "12:45", "16:00 ET"),
        tx_code="us.INX",
        em_secid="100.SPX",
        sina_us=".INX",
        yf_symbol="^GSPC",
    ),
    IndexConfig(
        symbol="VNINDEX",
        name="越南胡志明",
        market="VN",
        featured=True,
        currency="VND",
        session_labels=("10:00", "12:30/14:00", "15:45"),
        em_secid="100.VNINDEX",
    ),
    IndexConfig(
        symbol="US10Y",
        name="十年期美债收益率",
        market="MACRO",
        featured=True,
        currency="USD",
        unit="%",
        session_labels=("08:20", "12:00", "15:00 ET"),
        yf_symbol="^TNX",
    ),
    IndexConfig(
        symbol="SHGOLD",
        name="上海黄金 Au99.99",
        market="GOLD",
        featured=True,
        currency="CNY",
        unit="元/克",
        session_labels=("20:00", "09:00", "15:30"),
    ),
    IndexConfig(
        symbol="XAUUSD",
        name="伦敦金现货",
        market="GOLD",
        featured=True,
        currency="USD",
        unit="美元/盎司",
        session_labels=("00:00", "12:00", "24:00"),
        em_secid="122.XAU",
        yf_symbol="GC=F",
    ),
    IndexConfig(
        symbol="BTCUSD",
        name="比特币 CME",
        market="CRYPTO",
        featured=True,
        currency="USD",
        unit="美元",
        session_labels=("06:00", "14:00", "24:00"),
        yf_symbol="BTC-USD",
    ),
    IndexConfig(
        symbol="FNG",
        name="贪婪指数 F&G",
        market="MACRO",
        featured=True,
        currency="IDX",
        unit="/100",
        session_labels=("近30日", "中性 50", "最新"),
    ),
    IndexConfig(
        symbol="VIX",
        name="恐慌指数 VIX",
        market="MACRO",
        featured=True,
        currency="IDX",
        session_labels=("09:30", "12:45", "16:00 ET"),
        yf_symbol="^VIX",
    ),
    IndexConfig(
        symbol="SH000905",
        name="中证500",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sh000905",
        em_secid="1.000905",
    ),
    IndexConfig(
        symbol="CSISEMI",
        name="中证半导体",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        em_secid="2.931865",
    ),
    IndexConfig(
        symbol="CSIMED",
        name="中证医疗",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sz399989",
        em_secid="0.399989",
    ),
    IndexConfig(
        symbol="CSICONS",
        name="中证消费",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sh000932",
        em_secid="1.000932",
    ),
    IndexConfig(
        symbol="CSINEW",
        name="中证新能源",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sz399808",
        em_secid="0.399808",
    ),
    IndexConfig(
        symbol="CSISECUR",
        name="中证证券",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sz399975",
        em_secid="0.399975",
    ),
    IndexConfig(
        symbol="CSIDEF",
        name="中证军工",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sz399967",
        em_secid="0.399967",
    ),
    IndexConfig(
        symbol="CSIAI",
        name="中证人工智能",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        em_secid="2.930713",
    ),
    IndexConfig(
        symbol="CSIMETAL",
        name="有色金属",
        market="CN",
        featured=False,
        currency="CNY",
        session_labels=("09:30", "11:30/13:00", "15:00"),
        tx_code="sh000819",
        em_secid="1.000819",
    ),
    IndexConfig(
        symbol="N225",
        name="日经225",
        market="GLOBAL",
        featured=False,
        currency="JPY",
        session_labels=("08:00", "11:30/12:30", "14:00"),
        em_secid="100.N225",
        yf_symbol="^N225",
    ),
    IndexConfig(
        symbol="GDAXI",
        name="德国DAX30",
        market="GLOBAL",
        featured=False,
        currency="EUR",
        session_labels=("16:00", "20:00", "00:30"),
        em_secid="100.GDAXI",
        yf_symbol="^GDAXI",
    ),
]

INDEX_MAP: Dict[str, IndexConfig] = {cfg.symbol: cfg for cfg in INDEX_CATALOG}

SYMBOL_ALIASES: Dict[str, str] = {
    "000001": "SH000001",
    "000001.SS": "SH000001",
    "399006": "SZ399006",
    "399006.SZ": "SZ399006",
    "000300": "SH000300",
    "000300.SS": "SH000300",
    "000688": "SH000688",
    "930955": "CSI930955",
    "H20955": "CSI930955",
    "000905": "SH000905",
    "VN30": "VNINDEX",
    "^VNINDEX": "VNINDEX",
    "008763": "VNINDEX",
    "^HSTECH": "HSTECH",
    ".IXIC": "IXIC",
    "^IXIC": "IXIC",
    ".INX": "SPX",
    "^GSPC": "SPX",
    "SP500": "SPX",
    ".NDX": "NDX",
    "^NDX": "NDX",
    "^TNX": "US10Y",
    "TNX": "US10Y",
    "AU99.99": "SHGOLD",
    "AU9999": "SHGOLD",
    "XAU": "XAUUSD",
    "GC=F": "XAUUSD",
    "BTC": "BTCUSD",
    "BTC-USD": "BTCUSD",
    "BTCUSDT": "BTCUSD",
    "BITCOIN": "BTCUSD",
    "^VIX": "VIX",
    "FEAR_GREED": "FNG",
    "GREED": "FNG",
}

FNG_RATING_MAP: Dict[str, str] = {
    "extreme fear": "极度恐惧",
    "fear": "恐惧",
    "neutral": "中性",
    "greed": "贪婪",
    "extreme greed": "极度贪婪",
}


def _fng_rating_cn(rating: Optional[str], score: float) -> str:
    if rating and rating.lower().strip() in FNG_RATING_MAP:
        return FNG_RATING_MAP[rating.lower().strip()]
    if score < 25:
        return "极度恐惧"
    if score < 45:
        return "恐惧"
    if score <= 55:
        return "中性"
    if score <= 75:
        return "贪婪"
    return "极度贪婪"


def _vix_status_cn(val: float) -> str:
    if val < 15:
        return "低波动"
    if val < 20:
        return "正常"
    if val < 30:
        return "偏恐慌"
    return "高度恐慌"


def _downsample_points(points: List[IndexSparkPoint], max_points: int = 80) -> List[IndexSparkPoint]:
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
    deduped = []
    seen = set()
    for idx in indices:
        i = int(idx)
        if i not in seen:
            seen.add(i)
            deduped.append(points[i])
    return deduped


def _running_mean(values: List[float]) -> List[float]:
    avgs: List[float] = []
    acc = 0.0
    for idx, val in enumerate(values, start=1):
        acc += val
        avgs.append(round(acc / idx, 2))
    return avgs


class MarketDataService:
    """A股 / 恒生科技 / 美股 / 黄金 / 美债10Y / 恐慌与贪婪指数统一公开数据服务"""

    _intraday_overview_cache: TTLCache = TTLCache(maxsize=10, ttl=60)
    _period_overview_cache: TTLCache = TTLCache(maxsize=10, ttl=900)
    _daily_cache: TTLCache = TTLCache(maxsize=200, ttl=4 * 3600)
    _cnn_cache: TTLCache = TTLCache(maxsize=4, ttl=900)
    _overview_locks: Dict[Tuple[int, str], asyncio.Lock] = {}
    _card_locks: Dict[Tuple[int, str, str], asyncio.Lock] = {}
    _yf_semaphores: Dict[int, asyncio.Semaphore] = {}

    @classmethod
    def _get_overview_lock(cls, range_type: str) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        key = (loop_id, range_type)
        if key not in cls._overview_locks:
            cls._overview_locks[key] = asyncio.Lock()
        return cls._overview_locks[key]

    @classmethod
    def _get_card_lock(cls, symbol: str, range_type: str) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        key = (loop_id, symbol, range_type)
        if key not in cls._card_locks:
            cls._card_locks[key] = asyncio.Lock()
        return cls._card_locks[key]

    @classmethod
    def _get_yf_semaphore(cls) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        if loop_id not in cls._yf_semaphores:
            cls._yf_semaphores[loop_id] = asyncio.Semaphore(2)
        return cls._yf_semaphores[loop_id]

    @classmethod
    def resolve_config(cls, symbol: str) -> IndexConfig:
        raw = (symbol or "").strip().upper()
        canonical = SYMBOL_ALIASES.get(raw, raw)
        cfg = INDEX_MAP.get(canonical)
        if not cfg:
            raise MarketDataUnavailableError(symbol, f"未收录或暂不支持标的代码: {symbol}")
        return cfg

    @classmethod
    def get_catalog(cls) -> List[IndexCatalogItem]:
        return [
            IndexCatalogItem(
                symbol=cfg.symbol,
                name=cfg.name,
                market=cfg.market,
                featured=cfg.featured,
                currency=cfg.currency,
                unit=cfg.unit,
                sessionLabels=list(cfg.session_labels),
            )
            for cfg in INDEX_CATALOG
        ]

    # ════════════════════════════════════════════════════════════════
    # 1. 看板批量接口 (13 卡片矩阵，单飞保护 + 分级 TTL 缓存)
    # ════════════════════════════════════════════════════════════════

    async def get_markets_overview(
        self, range_type: OverviewRange = "1d", force: bool = False
    ) -> MarketOverviewResponse:
        cache = self._intraday_overview_cache if range_type == "1d" else self._period_overview_cache
        if not force and range_type in cache:
            return cache[range_type]

        lock = self._get_overview_lock(range_type)
        async with lock:
            if not force and range_type in cache:
                return cache[range_type]

            featured = [cfg for cfg in INDEX_CATALOG if cfg.featured]
            if range_type == "1d":
                async with httpx.AsyncClient(timeout=9.0, follow_redirects=True) as client:
                    cards = await asyncio.gather(
                        *(self._fetch_intraday_card(client, cfg) for cfg in featured)
                    )
            else:
                cards = await asyncio.gather(
                    *(asyncio.to_thread(self._fetch_period_card, cfg, range_type) for cfg in featured)
                )

            unavailable = [c.symbol for c in cards if not c.available]
            response = MarketOverviewResponse(
                range=range_type,
                updatedAt=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                indices=list(cards),
                unavailableSymbols=unavailable,
            )
            cache[range_type] = response
            return response

    def _evict_symbol_caches(self, cfg: IndexConfig) -> None:
        """单标强制刷新时，仅失效该标的关联的日线/CNN 缓存，不影响其他标的。"""
        daily_prefix = f"daily_{cfg.symbol}_"
        for key in [k for k in list(self._daily_cache.keys()) if str(k).startswith(daily_prefix)]:
            self._daily_cache.pop(key, None)

        symbol_full_keys: Dict[str, Tuple[str, ...]] = {
            "SHGOLD": ("full_sge_au9999", "full_shfe_au0"),
            "XAUUSD": ("full_foreign_xau",),
            "BTCUSD": ("full_foreign_btc",),
            "US10Y": ("full_bond_us10y",),
        }
        for full_key in symbol_full_keys.get(cfg.symbol, ()):
            self._daily_cache.pop(full_key, None)

        if cfg.sina_hk:
            self._daily_cache.pop(f"full_hk_sina_{cfg.sina_hk}", None)
        if cfg.sina_us:
            self._daily_cache.pop(f"full_us_sina_{cfg.sina_us}", None)
        if cfg.symbol in ("FNG", "VIX"):
            self._cnn_cache.pop("cnn_fng", None)

    async def get_market_card(
        self,
        symbol: str,
        range_type: OverviewRange = "1d",
        force: bool = False,
    ) -> Tuple[IndexCardSnapshot, str]:
        """单标的卡片刷新：仅抓取指定标的并在概览缓存中原地更新。"""
        cfg = self.resolve_config(symbol)
        cache = self._intraday_overview_cache if range_type == "1d" else self._period_overview_cache

        if not force and range_type in cache:
            cached_overview = cache[range_type]
            for item in cached_overview.indices:
                if item.symbol == cfg.symbol:
                    return item, cached_overview.updatedAt

        lock = self._get_card_lock(cfg.symbol, range_type)
        async with lock:
            if not force and range_type in cache:
                cached_overview = cache[range_type]
                for item in cached_overview.indices:
                    if item.symbol == cfg.symbol:
                        return item, cached_overview.updatedAt

            if force:
                self._evict_symbol_caches(cfg)

            if range_type == "1d":
                async with httpx.AsyncClient(timeout=9.0, follow_redirects=True) as client:
                    card = await self._fetch_intraday_card(client, cfg)
            else:
                card = await asyncio.to_thread(self._fetch_period_card, cfg, range_type)

            updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if range_type in cache:
                existing = cache[range_type]
                replaced = False
                new_indices: List[IndexCardSnapshot] = []
                for item in existing.indices:
                    if item.symbol == cfg.symbol:
                        new_indices.append(card)
                        replaced = True
                    else:
                        new_indices.append(item)
                if not replaced:
                    new_indices.append(card)
                cache[range_type] = MarketOverviewResponse(
                    range=existing.range,
                    updatedAt=updated_at,
                    indices=new_indices,
                    unavailableSymbols=[c.symbol for c in new_indices if not c.available],
                )

            return card, updated_at

    async def _fetch_intraday_card(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> IndexCardSnapshot:
        errors: List[str] = []

        if cfg.symbol == "SHGOLD":
            providers = [
                ("SGE 上金所", lambda c, k: asyncio.to_thread(self._fetch_sge_intraday, k)),
                ("Sina 沪金", lambda c, k: asyncio.to_thread(self._fetch_shfe_au0_intraday, k)),
                ("Sina AU0 直连", self._fetch_sina_au_direct_intraday),
            ]
        elif cfg.symbol == "XAUUSD":
            providers = [
                ("Sina 伦敦金", self._fetch_sina_xau_intraday),
                ("Eastmoney 伦敦金", self._fetch_em_trends),
                ("Yahoo Gold", self._fetch_yf_intraday),
            ]
        elif cfg.symbol == "BTCUSD":
            providers = [
                ("Sina CME 比特币", self._fetch_sina_btc_intraday),
                ("Sina CME 日线", lambda c, k: asyncio.to_thread(self._fetch_period_card, k, "1m")),
                ("Yahoo BTC", self._fetch_yf_intraday),
            ]
        elif cfg.symbol == "FNG":
            providers = [
                ("CNN Fear & Greed", self._fetch_cnn_fng_card),
            ]
        elif cfg.symbol == "US10Y":
            providers = [
                ("AkShare 十年期美债", lambda c, k: asyncio.to_thread(self._fetch_us10y_recent_card, k)),
                ("Yahoo Finance", self._fetch_yf_intraday),
            ]
        elif cfg.symbol == "VIX":
            providers = [
                ("CNN VIX", self._fetch_cnn_vix_card),
                ("Yahoo Finance", self._fetch_yf_intraday),
            ]
        elif cfg.symbol == "CSI930955":
            providers = [
                ("Eastmoney", self._fetch_em_trends),
                ("Eastmoney 日线", lambda c, k: asyncio.to_thread(self._fetch_period_card, k, "1m")),
            ]
        elif cfg.market == "VN":
            providers = [
                ("VNDirect", self._fetch_vndirect_intraday),
                ("Eastmoney", self._fetch_em_trends),
                ("VNDirect 日线", lambda c, k: asyncio.to_thread(self._fetch_period_card, k, "1m")),
            ]
        elif cfg.market in ("CN", "HK"):
            providers = [
                ("Tencent", self._fetch_tx_minute),
                ("Eastmoney", self._fetch_em_trends),
            ]
        else:
            providers = [
                ("Sina US", self._fetch_sina_us_intraday),
                ("Eastmoney", self._fetch_em_trends),
                ("Yahoo Finance", self._fetch_yf_intraday),
            ]

        for provider_name, fetcher in providers:
            try:
                card = await fetcher(client, cfg)
                if card and card.points:
                    return card
                if card and card.error:
                    errors.append(f"{provider_name}: {card.error[:80]}")
            except Exception as exc:
                msg = f"{provider_name}: {type(exc).__name__} - {str(exc)[:80]}"
                logger.warning("Intraday fetch failed [%s/%s]: %s", cfg.symbol, provider_name, msg)
                errors.append(msg)

        return IndexCardSnapshot(
            symbol=cfg.symbol,
            name=cfg.name,
            market=cfg.market,
            available=False,
            unit=cfg.unit,
            error="公开接口暂不可用 (" + "; ".join(errors) + ")" if errors else "暂无可用数据",
            sessionLabels=list(cfg.session_labels),
        )

    async def _fetch_tx_minute(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        if not cfg.tx_code:
            return None
        resp = await client.get(
            "https://web.ifzq.gtimg.cn/appstock/app/minute/query",
            params={"code": cfg.tx_code},
            headers=DEFAULT_HEADERS,
        )
        resp.raise_for_status()
        payload = resp.json()
        node = (payload.get("data") or {}).get(cfg.tx_code) or {}
        minute_block = node.get("data") or {}
        raw_lines = minute_block.get("data") or []
        if len(raw_lines) < 2:
            raise ValueError("腾讯分时返回点数不足")

        times: List[str] = []
        prices: List[float] = []
        for line in raw_lines:
            parts = str(line).split()
            if len(parts) < 2:
                continue
            hhmm = parts[0]
            try:
                price_val = float(parts[1])
            except ValueError:
                continue
            label = f"{hhmm[:2]}:{hhmm[2:4]}" if len(hhmm) >= 4 else hhmm
            times.append(label)
            prices.append(price_val)

        if len(prices) < 2:
            raise ValueError("腾讯分时解析有效点位不足")

        qt = (node.get("qt") or {}).get(cfg.tx_code) or []
        prev_close = float(qt[4]) if len(qt) > 4 and qt[4] else prices[0]
        latest_price = float(qt[3]) if len(qt) > 3 and qt[3] else prices[-1]

        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=t, price=round(p, 2), avg=a) for t, p, a in zip(times, prices, avgs)]
        )

        raw_date = str(minute_block.get("date") or "")
        trade_date = (
            f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
            if len(raw_date) == 8
            else datetime.now().strftime("%Y-%m-%d")
        )
        return self._build_card_snapshot(
            cfg=cfg,
            source="Tencent",
            trade_date=trade_date,
            price=latest_price,
            prev_close=prev_close,
            high=max(prices),
            low=min(prices),
            points=points,
        )

    async def _fetch_em_trends(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        if not cfg.em_secid:
            return None
        resp = await client.get(
            "https://push2his.eastmoney.com/api/qt/stock/trends2/get",
            params={
                "secid": cfg.em_secid,
                "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "ndays": 1,
            },
            headers=EASTMONEY_HEADERS,
        )
        resp.raise_for_status()
        data = (resp.json() or {}).get("data") or {}
        trends = data.get("trends") or []
        if len(trends) < 2:
            raise ValueError("东方财富分时数据为空")

        points_all: List[IndexSparkPoint] = []
        prices: List[float] = []
        trade_date = ""
        for item in trends:
            cols = str(item).split(",")
            if len(cols) < 3:
                continue
            dt_str = cols[0]
            try:
                p_val = float(cols[2])
                avg_val = float(cols[7]) if len(cols) > 7 and cols[7] else p_val
            except ValueError:
                continue
            if " " in dt_str:
                trade_date, time_str = dt_str.split(" ", 1)
            else:
                time_str = dt_str
            prices.append(p_val)
            points_all.append(IndexSparkPoint(time=time_str[:5], price=round(p_val, 2), avg=round(avg_val, 2)))

        if len(prices) < 2:
            raise ValueError("东方财富分时解析点数不足")

        prev_close = float(data.get("preClose") or prices[0])
        return self._build_card_snapshot(
            cfg=cfg,
            source="Eastmoney",
            trade_date=trade_date or datetime.now().strftime("%Y-%m-%d"),
            price=prices[-1],
            prev_close=prev_close,
            high=max(prices),
            low=min(prices),
            points=_downsample_points(points_all),
        )

    async def _fetch_yf_intraday(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        if not cfg.yf_symbol:
            return None
        sem = self._get_yf_semaphore()
        resp = None
        last_exc: Optional[Exception] = None
        async with sem:
            for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
                try:
                    r = await client.get(
                        f"https://{host}/v8/finance/chart/{cfg.yf_symbol}",
                        params={"range": "1d", "interval": "5m"},
                        headers=YAHOO_HEADERS,
                        timeout=YAHOO_TIMEOUT,
                    )
                    r.raise_for_status()
                    resp = r
                    break
                except Exception as exc:
                    last_exc = exc
                    if isinstance(exc, (httpx.ConnectTimeout, httpx.ConnectError)):
                        break
                    await asyncio.sleep(0.15)
            await asyncio.sleep(0.12)

        if resp is None:
            raise last_exc or ValueError("Yahoo Finance 请求失败")

        chart = (resp.json() or {}).get("chart") or {}
        results = chart.get("result") or []
        if not results:
            raise ValueError("Yahoo Finance 返回为空")

        node = results[0]
        meta = node.get("meta") or {}
        timestamps = node.get("timestamp") or []
        quote = (node.get("indicators") or {}).get("quote", [{}])[0]
        closes = quote.get("close") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []

        times: List[str] = []
        prices: List[float] = []
        valid_highs: List[float] = []
        valid_lows: List[float] = []
        trade_date = ""

        for idx, (ts, close_val) in enumerate(zip(timestamps, closes)):
            if close_val is None:
                continue
            dt_ny = datetime.fromtimestamp(int(ts), tz=NY_TZ)
            trade_date = dt_ny.strftime("%Y-%m-%d")
            times.append(dt_ny.strftime("%H:%M"))
            c_float = float(close_val)
            prices.append(c_float)
            h_val = highs[idx] if idx < len(highs) and highs[idx] is not None else c_float
            l_val = lows[idx] if idx < len(lows) and lows[idx] is not None else c_float
            valid_highs.append(float(h_val))
            valid_lows.append(float(l_val))

        if len(prices) < 2:
            raise ValueError("Yahoo Finance 分时有效点位不足")

        prev_close = float(meta.get("chartPreviousClose") or meta.get("previousClose") or prices[0])
        latest_price = float(meta.get("regularMarketPrice") or prices[-1])
        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=t, price=round(p, 2), avg=a) for t, p, a in zip(times, prices, avgs)]
        )

        status_label = _vix_status_cn(latest_price) if cfg.symbol == "VIX" else None
        return self._build_card_snapshot(
            cfg=cfg,
            source="Yahoo Finance",
            trade_date=trade_date or datetime.now().strftime("%Y-%m-%d"),
            price=latest_price,
            prev_close=prev_close,
            high=max(valid_highs) if valid_highs else max(prices),
            low=min(valid_lows) if valid_lows else min(prices),
            points=points,
            status_label=status_label,
        )

    async def _fetch_sina_us_intraday(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        if not cfg.sina_us:
            return None

        sym = cfg.sina_us.lower()
        min_resp = await client.get(
            "https://stock.finance.sina.com.cn/usstock/api/jsonp_v2.php/var_t=/US_MinKService.getMinK",
            params={"symbol": sym, "type": 5},
            headers=YAHOO_HEADERS,
        )
        min_resp.raise_for_status()
        text = min_resp.text
        start_idx = text.find("[")
        end_idx = text.rfind("]")
        if start_idx == -1 or end_idx == -1:
            raise ValueError("Sina US 分时解析失败")
        bars = json.loads(text[start_idx : end_idx + 1])
        if not bars:
            raise ValueError("Sina US 分时数据为空")

        latest_day = str(bars[-1]["d"])[:10]
        day_bars = [b for b in bars if str(b.get("d", "")).startswith(latest_day)]
        prev_day_bars = [b for b in bars if str(b.get("d", ""))[:10] < latest_day]
        if len(day_bars) < 2:
            raise ValueError("Sina US 当日分时点数不足")

        prices = [float(b["c"]) for b in day_bars]
        highs = [float(b["h"]) for b in day_bars]
        lows = [float(b["l"]) for b in day_bars]
        times = [str(b["d"])[11:16] for b in day_bars]

        prev_close = float(prev_day_bars[-1]["c"]) if prev_day_bars else float(day_bars[0]["o"])
        try:
            hq_resp = await client.get(
                f"https://hq.sinajs.cn/list=gb_{sym.lstrip('.')}",
                headers=SINA_HEADERS,
                timeout=3.0,
            )
            if hq_resp.status_code == 200 and '"' in hq_resp.text:
                hq_parts = hq_resp.text.split('"')[1].split(",")
                if len(hq_parts) > 26 and hq_parts[26]:
                    prev_close = float(hq_parts[26])
        except Exception:
            pass

        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=t, price=round(p, 2), avg=a) for t, p, a in zip(times, prices, avgs)]
        )
        return self._build_card_snapshot(
            cfg=cfg,
            source="Sina US",
            trade_date=latest_day,
            price=prices[-1],
            prev_close=prev_close,
            high=max(highs),
            low=min(lows),
            points=points,
        )

    def _fetch_sge_intraday(self, cfg: IndexConfig) -> Optional[IndexCardSnapshot]:
        import akshare as ak

        # AkShare >= 1.20.44 将 spot_quotations_sge 更名为 spot_realtime_sge
        fn = getattr(ak, "spot_realtime_sge", None) or getattr(ak, "spot_quotations_sge", None)
        if fn is None:
            raise AttributeError("AkShare 缺少 spot_realtime_sge / spot_quotations_sge")

        live_df = fn(symbol="Au99.99")
        if live_df is None or live_df.empty:
            raise ValueError("SGE 实时报价为空")

        price_col = next((c for c in ("现价", "最新价", "price") if c in live_df.columns), None)
        time_col = next((c for c in ("时间", "time") if c in live_df.columns), None)
        if not price_col or not time_col:
            raise ValueError(f"SGE 实时报价字段不匹配: {list(live_df.columns)}")

        live_df = live_df.dropna(subset=[price_col]).copy()
        prices = pd.to_numeric(live_df[price_col], errors="coerce").dropna().tolist()
        if len(prices) < 2:
            raise ValueError("SGE 实时报价有效点位不足")

        times = [str(t)[:5] for t in live_df[time_col].tolist()[: len(prices)]]
        raw_update = str(live_df["更新时间"].iloc[-1]) if "更新时间" in live_df.columns else ""
        m = re.search(r"(\d{4})年(\d{2})月(\d{2})日", raw_update)
        trade_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else datetime.now().strftime("%Y-%m-%d")

        prev_close = prices[0]
        try:
            hist_df = self._get_sge_hist_df()
            if hist_df is not None and not hist_df.empty:
                dates = pd.to_datetime(hist_df["date"]).dt.strftime("%Y-%m-%d")
                prior = hist_df[dates < trade_date]
                if not prior.empty:
                    prev_close = float(prior.iloc[-1]["close"])
                elif len(hist_df) >= 2:
                    prev_close = float(hist_df.iloc[-2]["close"])
        except Exception:
            pass

        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=t, price=round(p, 2), avg=a) for t, p, a in zip(times, prices, avgs)]
        )
        return self._build_card_snapshot(
            cfg=cfg,
            source="SGE 上金所",
            trade_date=trade_date,
            price=prices[-1],
            prev_close=prev_close,
            high=max(prices),
            low=min(prices),
            points=points,
        )

    def _fetch_shfe_au0_intraday(self, cfg: IndexConfig) -> Optional[IndexCardSnapshot]:
        import akshare as ak

        # AkShare >= 1.20.45 将 futures_zh_minute_sina 更名为 futures_zh_min_sina
        fn = getattr(ak, "futures_zh_min_sina", None) or getattr(ak, "futures_zh_minute_sina", None)
        if fn is None:
            raise AttributeError("AkShare 缺少 futures_zh_min_sina / futures_zh_minute_sina")

        df = fn(symbol="AU0", period="5")
        if df is None or df.empty:
            raise ValueError("Sina 沪金分钟线为空")
        df = df.copy()
        df["day"] = df["datetime"].astype(str).str[:10]
        latest_day = df["day"].max()
        day_df = df[df["day"] == latest_day]
        prev_df = df[df["day"] < latest_day]
        if len(day_df) < 2:
            raise ValueError("Sina 沪金当日点位不足")

        prices = pd.to_numeric(day_df["close"], errors="coerce").dropna().tolist()
        highs = pd.to_numeric(day_df["high"], errors="coerce").dropna().tolist()
        lows = pd.to_numeric(day_df["low"], errors="coerce").dropna().tolist()
        times = day_df["datetime"].astype(str).str[11:16].tolist()
        prev_close = float(prev_df.iloc[-1]["close"]) if not prev_df.empty else float(day_df.iloc[0]["open"])
        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=t, price=round(p, 2), avg=a) for t, p, a in zip(times, prices, avgs)]
        )
        return self._build_card_snapshot(
            cfg=cfg,
            source="Sina 沪金",
            trade_date=latest_day,
            price=prices[-1],
            prev_close=prev_close,
            high=max(highs) if highs else max(prices),
            low=min(lows) if lows else min(prices),
            points=points,
        )

    async def _fetch_sina_au_direct_intraday(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        min_resp = await client.get(
            "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var_t=/InnerFuturesNewService.getFewMinLine",
            params={"symbol": "AU0", "type": 5},
            headers=SINA_HEADERS,
        )
        min_resp.raise_for_status()
        text = min_resp.text
        start_idx, end_idx = text.find("["), text.rfind("]")
        if start_idx == -1 or end_idx == -1:
            raise ValueError("Sina AU0 5m 解析失败")
        bars = json.loads(text[start_idx : end_idx + 1])
        if not bars:
            raise ValueError("Sina AU0 5m 数据为空")

        latest_day = str(bars[-1]["d"])[:10]
        day_bars = [b for b in bars if str(b.get("d", "")).startswith(latest_day)]
        prev_bars = [b for b in bars if str(b.get("d", ""))[:10] < latest_day]
        if len(day_bars) < 2:
            raise ValueError("Sina AU0 当日点数不足")

        prices = [float(b["c"]) for b in day_bars]
        highs = [float(b["h"]) for b in day_bars]
        lows = [float(b["l"]) for b in day_bars]
        times = [str(b["d"])[11:16] for b in day_bars]
        prev_close = float(prev_bars[-1]["c"]) if prev_bars else float(day_bars[0]["o"])
        latest_price = prices[-1]
        high_val, low_val, trade_date = max(highs), min(lows), latest_day

        try:
            hq_resp = await client.get(
                "https://hq.sinajs.cn/list=gds_AU9999",
                headers=SINA_HEADERS,
                timeout=3.0,
            )
            if hq_resp.status_code == 200 and '"' in hq_resp.text:
                hq_parts = hq_resp.text.split('"')[1].split(",")
                if len(hq_parts) >= 13 and hq_parts[0] and hq_parts[7]:
                    latest_price = float(hq_parts[0])
                    prev_close = float(hq_parts[7])
                    high_val = float(hq_parts[4]) if hq_parts[4] else high_val
                    low_val = float(hq_parts[5]) if hq_parts[5] else low_val
                    trade_date = hq_parts[12] or trade_date
        except Exception:
            pass

        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=t, price=round(p, 2), avg=a) for t, p, a in zip(times, prices, avgs)]
        )
        return self._build_card_snapshot(
            cfg=cfg,
            source="Sina 沪金",
            trade_date=trade_date,
            price=latest_price,
            prev_close=prev_close,
            high=high_val,
            low=low_val,
            points=points,
        )

    async def _fetch_sina_xau_intraday(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        async def _get_live_xau_quote() -> Optional[Tuple[float, float, float, float, str, str]]:
            # 优先走腾讯 qt.gtimg.cn（国内云 IP 稳定，避免 hq.sinajs.cn 403）
            for source_name, url, hdrs in (
                ("Tencent 伦敦金", "https://qt.gtimg.cn/q=hf_XAU", YAHOO_HEADERS),
                ("Sina 伦敦金", "https://hq.sinajs.cn/list=hf_XAU", SINA_HEADERS),
            ):
                try:
                    resp = await client.get(url, headers=hdrs, timeout=4.0)
                    if resp.status_code == 200 and '"' in resp.text:
                        parts = resp.text.split('"')[1].split(",")
                        if len(parts) >= 13 and parts[0]:
                            p = float(parts[0])
                            hi = float(parts[4]) if parts[4] else p
                            lo = float(parts[5]) if parts[5] else p
                            prev = float(parts[7]) if parts[7] else p
                            dt_s = parts[12] or datetime.now().strftime("%Y-%m-%d")
                            return p, hi, lo, prev, dt_s, source_name
                except Exception:
                    continue
            return None

        live_quote, hist_df = await asyncio.gather(
            _get_live_xau_quote(),
            asyncio.to_thread(self._fetch_foreign_xau_daily),
        )
        if hist_df is None or hist_df.empty:
            raise ValueError("伦敦金历史序列为空")

        work = self._normalize_ohlcv_df(hist_df, "2020-01-01", "2099-12-31").tail(30).reset_index(drop=True)
        if len(work) < 2:
            raise ValueError("伦敦金有效点数不足")

        dates = work["date"].tolist()
        closes = work["close"].astype(float).tolist()

        if live_quote is not None:
            live_price, live_high, live_low, prev_close, trade_date, source_name = live_quote
            if dates[-1] == trade_date:
                closes[-1] = live_price
            else:
                dates.append(trade_date)
                closes.append(live_price)
        else:
            live_price = closes[-1]
            prev_close = closes[-2]
            live_high = float(work.iloc[-1]["high"])
            live_low = float(work.iloc[-1]["low"])
            trade_date = dates[-1]
            source_name = "Sina 伦敦金"

        ma5 = pd.Series(closes).rolling(window=5, min_periods=1).mean().round(2).tolist()
        points = _downsample_points(
            [IndexSparkPoint(time=d, price=round(p, 2), avg=a) for d, p, a in zip(dates, closes, ma5)]
        )
        snap = self._build_card_snapshot(
            cfg=cfg,
            source=source_name,
            trade_date=trade_date,
            price=live_price,
            prev_close=prev_close,
            high=live_high,
            low=live_low,
            points=points,
        )
        snap.sessionLabels = [dates[0][5:], dates[len(dates) // 2][5:], "实时" if live_quote else dates[-1][5:]]
        return snap

    async def _fetch_sina_btc_intraday(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        """获取 Sina CME 比特币期货实时分时行情（国内直连可用）"""
        resp = await client.get(
            "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var_t=/GlobalFuturesService.getGlobalFuturesMinLine",
            params={"symbol": "BTC"},
            headers=SINA_HEADERS,
            timeout=6.0,
        )
        resp.raise_for_status()
        text = resp.text
        start_idx, end_idx = text.find("{"), text.rfind("}")
        if start_idx == -1 or end_idx == -1:
            raise ValueError("Sina CME 比特币分时响应格式异常")
        obj = json.loads(text[start_idx : end_idx + 1])
        rows = obj.get("minLine_1d") or []
        if len(rows) < 2:
            raise ValueError("Sina CME 比特币当日分时为空")

        trade_date = datetime.now().strftime("%Y-%m-%d")
        prev_close: Optional[float] = None
        points_all: List[IndexSparkPoint] = []
        prices: List[float] = []

        for row in rows:
            if not isinstance(row, list):
                continue
            try:
                if len(row) >= 9:
                    trade_date = str(row[0])[:10] or trade_date
                    prev_close = float(row[1])
                    t_str = str(row[4])[:5]
                    p_val = float(row[5])
                    avg_val = float(row[8]) if row[8] else p_val
                elif len(row) >= 5:
                    t_str = str(row[0])[:5]
                    p_val = float(row[1])
                    avg_val = float(row[4]) if row[4] else p_val
                else:
                    continue
            except (TypeError, ValueError):
                continue

            if p_val <= 0:
                continue
            prices.append(p_val)
            points_all.append(IndexSparkPoint(time=t_str, price=round(p_val, 2), avg=round(avg_val, 2)))

        if len(prices) < 2:
            raise ValueError("Sina CME 比特币有效分时点位不足")

        return self._build_card_snapshot(
            cfg=cfg,
            source="Sina CME",
            trade_date=trade_date,
            price=prices[-1],
            prev_close=prev_close if prev_close and prev_close > 0 else prices[0],
            high=max(prices),
            low=min(prices),
            points=_downsample_points(points_all),
        )

    def _fetch_us10y_recent_card(self, cfg: IndexConfig) -> Optional[IndexCardSnapshot]:
        df = self._fetch_us10y_ak_daily(cfg)
        if df is None or df.empty:
            return None
        df = df.tail(30).reset_index(drop=True)
        prices = df["close"].astype(float).tolist()
        avgs = df["close"].rolling(window=5, min_periods=1).mean().round(2).tolist()
        points = _downsample_points(
            [IndexSparkPoint(time=str(d), price=round(p, 2), avg=a) for d, p, a in zip(df["date"], prices, avgs)]
        )
        prev_close = float(prices[-2]) if len(prices) >= 2 else prices[0]
        snap = self._build_card_snapshot(
            cfg=cfg,
            source="AkShare 十年期美债",
            trade_date=str(df.iloc[-1]["date"]),
            price=prices[-1],
            prev_close=prev_close,
            high=max(prices),
            low=min(prices),
            points=points,
        )
        snap.sessionLabels = [str(df.iloc[0]["date"])[5:], str(df.iloc[len(df) // 2]["date"])[5:], str(df.iloc[-1]["date"])[5:]]
        return snap

    async def _fetch_cnn_fng_data(self, client: Optional[httpx.AsyncClient] = None) -> dict:
        if "cnn_fng" in self._cnn_cache:
            return self._cnn_cache["cnn_fng"]
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        if client is not None:
            resp = await client.get(url, headers=CNN_HEADERS)
        else:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as tmp:
                resp = await tmp.get(url, headers=CNN_HEADERS)
        resp.raise_for_status()
        data = resp.json()
        if not data or "fear_and_greed" not in data:
            raise ValueError("CNN Fear & Greed 返回结构异常")
        self._cnn_cache["cnn_fng"] = data
        return data

    def _fetch_cnn_fng_sync(self) -> dict:
        if "cnn_fng" in self._cnn_cache:
            return self._cnn_cache["cnn_fng"]
        resp = httpx.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            headers=CNN_HEADERS,
            timeout=8.0,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data or "fear_and_greed" not in data:
            raise ValueError("CNN Fear & Greed 返回结构异常")
        self._cnn_cache["cnn_fng"] = data
        return data

    async def _fetch_cnn_fng_card(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        data = await self._fetch_cnn_fng_data(client)
        fg = data.get("fear_and_greed") or {}
        hist = (data.get("fear_and_greed_historical") or {}).get("data") or []
        if not hist:
            raise ValueError("CNN Fear & Greed 历史序列为空")

        recent = hist[-30:]
        dates = [datetime.fromtimestamp(float(pt["x"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d") for pt in recent]
        scores = [round(float(pt["y"]), 2) for pt in recent]
        ma5 = pd.Series(scores).rolling(window=5, min_periods=1).mean().round(2).tolist()
        points = _downsample_points(
            [IndexSparkPoint(time=d, price=s, avg=a) for d, s, a in zip(dates, scores, ma5)]
        )

        latest_score = round(float(fg.get("score") or scores[-1]), 2)
        prev_score = round(float(fg.get("previous_close") or (scores[-2] if len(scores) >= 2 else scores[0])), 2)
        trade_date = str(fg.get("timestamp") or "")[:10] or dates[-1]
        status_label = _fng_rating_cn(fg.get("rating"), latest_score)

        snap = self._build_card_snapshot(
            cfg=cfg,
            source="CNN Fear & Greed",
            trade_date=trade_date,
            price=latest_score,
            prev_close=prev_score,
            high=max(scores),
            low=min(scores),
            points=points,
            status_label=status_label,
            fixed_range=[0.0, 100.0],
        )
        snap.sessionLabels = [dates[0][5:], "中性 50", dates[-1][5:]]
        return snap

    async def _fetch_cnn_vix_card(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        data = await self._fetch_cnn_fng_data(client)
        hist = (data.get("market_volatility_vix") or {}).get("data") or []
        if not hist:
            raise ValueError("CNN VIX 历史序列为空")

        by_date: Dict[str, float] = {}
        for pt in hist:
            dt_str = datetime.fromtimestamp(float(pt["x"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            by_date[dt_str] = round(float(pt["y"]), 2)

        sorted_items = sorted(by_date.items())[-30:]
        if len(sorted_items) < 2:
            raise ValueError("CNN VIX 有效点数不足")

        dates = [d for d, _ in sorted_items]
        vals = [v for _, v in sorted_items]
        ma5 = pd.Series(vals).rolling(window=5, min_periods=1).mean().round(2).tolist()
        points = _downsample_points(
            [IndexSparkPoint(time=d, price=v, avg=a) for d, v, a in zip(dates, vals, ma5)]
        )
        latest_val = vals[-1]
        prev_val = vals[-2] if len(vals) >= 2 else vals[0]
        snap = self._build_card_snapshot(
            cfg=cfg,
            source="CNN VIX",
            trade_date=dates[-1],
            price=latest_val,
            prev_close=prev_val,
            high=max(vals),
            low=min(vals),
            points=points,
            status_label=_vix_status_cn(latest_val),
        )
        snap.sessionLabels = [dates[0][5:], dates[len(dates) // 2][5:], dates[-1][5:]]
        return snap

    def _fetch_period_card(
        self, cfg: IndexConfig, range_type: OverviewRange
    ) -> IndexCardSnapshot:
        end_dt = datetime.now()
        lookback_days = 45 if range_type == "1m" else 380
        start_dt = end_dt - timedelta(days=lookback_days)
        try:
            df, source = self.get_historical_bars(
                symbol=cfg.symbol,
                timeframe="1D",
                start_date=start_dt.strftime("%Y-%m-%d"),
                end_date=end_dt.strftime("%Y-%m-%d"),
            )
        except MarketDataUnavailableError as exc:
            return IndexCardSnapshot(
                symbol=cfg.symbol,
                name=cfg.name,
                market=cfg.market,
                available=False,
                unit=cfg.unit,
                error=exc.reason,
                sessionLabels=["—", "—", "—"],
            )

        if range_type == "1m" and len(df) > 22:
            df = df.tail(22).reset_index(drop=True)

        ma_window = 5 if range_type == "1m" else 20
        df = df.copy()
        df["ma"] = df["close"].rolling(window=ma_window, min_periods=1).mean()

        points_all = [
            IndexSparkPoint(
                time=str(row["date"]),
                price=round(float(row["close"]), 2),
                avg=round(float(row["ma"]), 2),
            )
            for _, row in df.iterrows()
        ]
        prev_close = float(df.iloc[0]["open"])
        latest_price = float(df.iloc[-1]["close"])
        high_val = float(df["high"].max())
        low_val = float(df["low"].min())
        first_date = str(df.iloc[0]["date"])[5:]
        mid_date = str(df.iloc[len(df) // 2]["date"])[5:]
        last_date = str(df.iloc[-1]["date"])[5:]

        status_label: Optional[str] = None
        fixed_range: Optional[List[float]] = None
        if cfg.symbol == "FNG":
            status_label = _fng_rating_cn(None, latest_price)
            fixed_range = [0.0, 100.0]
        elif cfg.symbol == "VIX":
            status_label = _vix_status_cn(latest_price)

        snap = self._build_card_snapshot(
            cfg=cfg,
            source=source,
            trade_date=str(df.iloc[-1]["date"]),
            price=latest_price,
            prev_close=prev_close,
            high=high_val,
            low=low_val,
            points=_downsample_points(points_all),
            status_label=status_label,
            fixed_range=fixed_range,
        )
        snap.sessionLabels = [first_date, "中性 50" if cfg.symbol == "FNG" else mid_date, last_date]
        return snap

    @staticmethod
    def _build_card_snapshot(
        cfg: IndexConfig,
        source: str,
        trade_date: str,
        price: float,
        prev_close: float,
        high: float,
        low: float,
        points: List[IndexSparkPoint],
        status_label: Optional[str] = None,
        fixed_range: Optional[List[float]] = None,
    ) -> IndexCardSnapshot:
        change = price - prev_close
        change_pct = (change / prev_close * 100.0) if prev_close else 0.0
        amplitude = ((high - low) / prev_close * 100.0) if prev_close else 0.0
        return IndexCardSnapshot(
            symbol=cfg.symbol,
            name=cfg.name,
            market=cfg.market,
            available=True,
            source=source,
            tradeDate=trade_date,
            price=round(price, 2),
            prevClose=round(prev_close, 2),
            change=round(change, 2),
            changePct=round(change_pct, 2),
            high=round(high, 2),
            low=round(low, 2),
            amplitude=round(amplitude, 2),
            unit=cfg.unit,
            statusLabel=status_label,
            fixedRange=fixed_range,
            sessionLabels=list(cfg.session_labels),
            points=points,
        )

    # ════════════════════════════════════════════════════════════════
    # 2. 历史 K 线与回测数据源 (日线 / 周线 / 月线，严格无模拟降级)
    # ════════════════════════════════════════════════════════════════

    def get_historical_bars(
        self,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str,
    ) -> Tuple[pd.DataFrame, str]:
        cfg = self.resolve_config(symbol)
        start_str, end_str = self._normalize_date_range(start_date, end_date)

        df, source = self._get_daily_bars(cfg, start_str, end_str)
        if df.empty:
            raise MarketDataUnavailableError(
                cfg.symbol, f"{cfg.name} 在 {start_str} ~ {end_str} 区间内暂无可用历史行情"
            )

        tf = (timeframe or "1D").upper()
        if tf in ("1W", "1M"):
            df = self._resample_bars(df, tf)
            if df.empty:
                raise MarketDataUnavailableError(cfg.symbol, f"{cfg.name} 在周期 {tf} 下无有效聚合数据")

        return df, source

    def _get_daily_bars(
        self, cfg: IndexConfig, start_str: str, end_str: str
    ) -> Tuple[pd.DataFrame, str]:
        cache_key = f"daily_{cfg.symbol}_{start_str}_{end_str}"
        if cache_key in self._daily_cache:
            return self._daily_cache[cache_key]

        errors: List[str] = []
        if cfg.symbol == "SHGOLD":
            fetchers = [
                ("SGE 上金所", lambda: self._get_sge_hist_df()),
                ("Sina 沪金", lambda: self._fetch_shfe_au0_daily()),
            ]
        elif cfg.symbol == "XAUUSD":
            fetchers = [
                ("Sina 伦敦金", lambda: self._fetch_foreign_xau_daily()),
                ("Yahoo Gold", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]
        elif cfg.symbol == "BTCUSD":
            fetchers = [
                ("Sina CME 比特币", lambda: self._fetch_foreign_btc_daily()),
                ("Yahoo Finance", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]
        elif cfg.symbol == "US10Y":
            fetchers = [
                ("AkShare 十年期美债", lambda: self._fetch_us10y_ak_daily(cfg)),
                ("Yahoo Finance", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]
        elif cfg.symbol == "VIX":
            fetchers = [
                ("CNN VIX", lambda: self._fetch_cnn_vix_daily()),
                ("Yahoo Finance", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]
        elif cfg.symbol == "FNG":
            fetchers = [
                ("CNN Fear & Greed", lambda: self._fetch_cnn_fng_daily()),
            ]
        elif cfg.symbol in ("CSI930955", "CSISEMI", "CSIAI"):
            csindex_code = "930955" if cfg.symbol == "CSI930955" else ("931865" if cfg.symbol == "CSISEMI" else "930713")
            fetchers = [
                ("Eastmoney 直连", lambda: self._fetch_em_kline_direct(cfg, start_str, end_str)),
                ("中证指数官网", lambda code=csindex_code: self._fetch_csindex_daily(code, start_str, end_str)),
            ]
        elif cfg.market == "VN":
            fetchers = [
                ("VNDirect", lambda: self._fetch_vndirect_daily("VNINDEX", start_str, end_str)),
                ("Eastmoney 直连", lambda: self._fetch_em_kline_direct(cfg, start_str, end_str)),
            ]
        elif cfg.market == "GLOBAL":
            fetchers = [
                ("Eastmoney 直连", lambda: self._fetch_em_kline_direct(cfg, start_str, end_str)),
                ("Yahoo Finance", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]
        elif cfg.market == "CN":
            fetchers = [
                ("Tencent 直连", lambda: self._fetch_tx_daily_direct(cfg, start_str, end_str)),
                ("Tencent", lambda: self._fetch_cn_tx_daily(cfg, start_str, end_str)),
                ("Eastmoney 直连", lambda: self._fetch_em_kline_direct(cfg, start_str, end_str)),
                ("Eastmoney", lambda: self._fetch_cn_em_daily(cfg, start_str, end_str)),
                ("Yahoo Finance", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]
        elif cfg.market == "HK":
            fetchers = [
                ("Tencent 直连", lambda: self._fetch_tx_daily_direct(cfg, start_str, end_str)),
                ("Sina HK", lambda: self._fetch_hk_sina_daily(cfg, start_str, end_str)),
                ("Eastmoney", lambda: self._fetch_hk_em_daily(cfg, start_str, end_str)),
            ]
        else:
            fetchers = [
                ("Tencent 直连", lambda: self._fetch_tx_daily_direct(cfg, start_str, end_str)),
                ("Sina US", lambda: self._fetch_us_sina_daily(cfg, start_str, end_str)),
                ("Yahoo Finance", lambda: self._fetch_yf_daily(cfg, start_str, end_str)),
            ]

        for source_name, fn in fetchers:
            try:
                raw_df = fn()
                if raw_df is not None and not raw_df.empty:
                    clean_df = self._normalize_ohlcv_df(raw_df, start_str, end_str)
                    if not clean_df.empty:
                        result = (clean_df, source_name)
                        self._daily_cache[cache_key] = result
                        return result
            except Exception as exc:
                msg = f"{source_name}: {type(exc).__name__} - {str(exc)[:80]}"
                logger.warning("Daily fetch failed [%s/%s]: %s", cfg.symbol, source_name, msg)
                errors.append(msg)

        raise MarketDataUnavailableError(
            cfg.symbol,
            f"未能从公开接口获取 {cfg.name}({cfg.symbol}) 的行情数据"
            + (f" ({'; '.join(errors)})" if errors else ""),
        )

    def _get_sge_hist_df(self) -> Optional[pd.DataFrame]:
        full_key = "full_sge_au9999"
        if full_key in self._daily_cache:
            return self._daily_cache[full_key]
        import akshare as ak

        df = ak.spot_hist_sge(symbol="Au99.99")
        if df is not None and not df.empty:
            self._daily_cache[full_key] = df
        return df

    def _fetch_shfe_au0_daily(self) -> Optional[pd.DataFrame]:
        full_key = "full_shfe_au0"
        if full_key in self._daily_cache:
            return self._daily_cache[full_key]
        try:
            resp = httpx.get(
                "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var_t=/InnerFuturesNewService.getDailyKLine",
                params={"symbol": "AU0"},
                headers=SINA_HEADERS,
                timeout=8.0,
            )
            resp.raise_for_status()
            text = resp.text
            start_idx, end_idx = text.find("["), text.rfind("]")
            if start_idx != -1 and end_idx != -1:
                bars = json.loads(text[start_idx : end_idx + 1])
                df = pd.DataFrame(bars).rename(
                    columns={"d": "date", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
                )
                if not df.empty:
                    self._daily_cache[full_key] = df
                    return df
        except Exception as exc:
            logger.warning("Direct Sina AU0 daily failed: %s", exc)

        import akshare as ak

        fn = getattr(ak, "futures_zh_daily_sina", None)
        if fn is None:
            return None
        df = fn(symbol="AU0")
        if df is not None and not df.empty:
            self._daily_cache[full_key] = df
        return df

    def _fetch_sina_global_futures_daily(self, futures_symbol: str, full_key: str) -> Optional[pd.DataFrame]:
        """读取 Sina 外盘期货日线行情并缓存（支持 XAU / BTC 等）"""
        if full_key in self._daily_cache:
            return self._daily_cache[full_key]
        try:
            resp = httpx.get(
                "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var_t=/GlobalFuturesService.getGlobalFuturesDailyKLine",
                params={"symbol": futures_symbol},
                headers=SINA_HEADERS,
                timeout=8.0,
            )
            resp.raise_for_status()
            text = resp.text
            start_idx, end_idx = text.find("["), text.rfind("]")
            if start_idx != -1 and end_idx != -1:
                bars = json.loads(text[start_idx : end_idx + 1])
                df = pd.DataFrame(bars).rename(
                    columns={"date": "date", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}
                )
                if not df.empty:
                    self._daily_cache[full_key] = df
                    return df
        except Exception as exc:
            logger.warning("Direct Sina %s daily failed: %s", futures_symbol, exc)

        import akshare as ak

        df = ak.futures_foreign_hist(symbol=futures_symbol)
        if df is not None and not df.empty:
            self._daily_cache[full_key] = df
        return df

    def _fetch_foreign_xau_daily(self) -> Optional[pd.DataFrame]:
        return self._fetch_sina_global_futures_daily("XAU", "full_foreign_xau")

    def _fetch_foreign_btc_daily(self) -> Optional[pd.DataFrame]:
        return self._fetch_sina_global_futures_daily("BTC", "full_foreign_btc")

    def _fetch_us10y_ak_daily(self, cfg: IndexConfig) -> Optional[pd.DataFrame]:
        """提取「美国国债收益率10年」（优先直连东财数据中心中美国债表，AkShare 兜底，非中国国债）"""
        full_key = "full_bond_us10y"
        if full_key in self._daily_cache:
            return self._daily_cache[full_key]

        # 1. 直连东财数据中心 RPTA_WEB_TREASURYYIELD，仅取日期 + EMG00001310 (美国10Y)
        try:
            all_rows = []
            for page in (1, 2, 3):
                resp = httpx.get(
                    "https://datacenter-web.eastmoney.com/api/data/v1/get",
                    params={
                        "reportName": "RPTA_WEB_TREASURYYIELD",
                        "columns": "SOLAR_DATE,EMG00001310",
                        "sortColumns": "SOLAR_DATE",
                        "sortTypes": "-1",
                        "pageNumber": page,
                        "pageSize": 500,
                    },
                    headers=YAHOO_HEADERS,
                    timeout=8.0,
                )
                resp.raise_for_status()
                rows = ((resp.json().get("result") or {}).get("data") or [])
                if not rows:
                    break
                all_rows.extend(rows)
                if len(rows) < 500:
                    break
            if all_rows:
                sub = pd.DataFrame(all_rows).rename(columns={"SOLAR_DATE": "date", "EMG00001310": "close"})
                sub = sub.dropna(subset=["date", "close"]).copy()
                sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
                sub = sub.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
                sub["open"] = sub["close"]
                sub["high"] = sub["close"]
                sub["low"] = sub["close"]
                sub["volume"] = 0.0
                if not sub.empty:
                    self._daily_cache[full_key] = sub
                    return sub
        except Exception as exc:
            logger.warning("Direct Eastmoney US10Y failed: %s", exc)

        # 2. AkShare 兜底 (兼容 >= 1.20.41 bond_zh_us_yield_em)
        import akshare as ak

        fn = getattr(ak, "bond_zh_us_yield_em", None) or getattr(ak, "bond_zh_us_rate", None)
        if fn is None:
            raise AttributeError("AkShare 缺少 bond_zh_us_yield_em / bond_zh_us_rate")
        try:
            df = fn(start_date="20180101")
        except TypeError:
            df = fn()
        if df is None or df.empty:
            return None
        col = next((c for c in df.columns if "美国" in c and "10" in c), None)
        if not col:
            return None
        sub = df[["日期", col]].dropna().copy()
        sub = sub.rename(columns={"日期": "date", col: "close"})
        sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
        sub = sub.sort_values("date").reset_index(drop=True)
        sub["open"] = sub["close"]
        sub["high"] = sub["close"]
        sub["low"] = sub["close"]
        sub["volume"] = 0.0
        self._daily_cache[full_key] = sub
        return sub

    def _fetch_cnn_fng_daily(self) -> Optional[pd.DataFrame]:
        data = self._fetch_cnn_fng_sync()
        hist = (data.get("fear_and_greed_historical") or {}).get("data") or []
        if not hist:
            return None
        rows = []
        for pt in hist:
            val = round(float(pt["y"]), 2)
            dt_str = datetime.fromtimestamp(float(pt["x"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            rows.append({"date": dt_str, "open": val, "high": val, "low": val, "close": val, "volume": 0.0})
        return pd.DataFrame(rows)

    def _fetch_cnn_vix_daily(self) -> Optional[pd.DataFrame]:
        data = self._fetch_cnn_fng_sync()
        hist = (data.get("market_volatility_vix") or {}).get("data") or []
        if not hist:
            return None
        by_date: Dict[str, float] = {}
        for pt in hist:
            dt_str = datetime.fromtimestamp(float(pt["x"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            by_date[dt_str] = round(float(pt["y"]), 2)
        rows = [
            {"date": dt, "open": val, "high": val, "low": val, "close": val, "volume": 0.0}
            for dt, val in sorted(by_date.items())
        ]
        return pd.DataFrame(rows)

    async def _fetch_vndirect_intraday(
        self, client: httpx.AsyncClient, cfg: IndexConfig
    ) -> Optional[IndexCardSnapshot]:
        """拉取越南 VNDirect 5 分钟分时作为 VNINDEX 主源，绕开东财海外线路断连。"""
        now_ts = int(datetime.now(timezone.utc).timestamp())
        resp = await client.get(
            "https://dchart-api.vndirect.com.vn/dchart/history",
            params={
                "resolution": "5",
                "symbol": "VNINDEX",
                "from": now_ts - 5 * 86400,
                "to": now_ts,
            },
            headers=YAHOO_HEADERS,
            timeout=6.0,
        )
        resp.raise_for_status()
        payload = resp.json() or {}
        if payload.get("s") != "ok":
            raise ValueError(f"VNDirect 返回异常状态: {payload.get('s')}")
        ts_list = payload.get("t") or []
        closes = payload.get("c") or []
        opens = payload.get("o") or []
        highs = payload.get("h") or []
        lows = payload.get("l") or []
        if len(ts_list) < 2 or len(closes) < 2:
            raise ValueError("VNDirect 5分钟数据为空")

        day_bars: List[Tuple[str, str, float, float, float, float]] = []
        for idx, ts in enumerate(ts_list):
            if idx >= len(closes) or closes[idx] is None:
                continue
            dt_vn = datetime.fromtimestamp(int(ts), tz=VN_TZ)
            c_val = float(closes[idx])
            o_val = float(opens[idx]) if idx < len(opens) and opens[idx] is not None else c_val
            h_val = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else c_val
            l_val = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else c_val
            day_bars.append((dt_vn.strftime("%Y-%m-%d"), dt_vn.strftime("%H:%M"), o_val, h_val, l_val, c_val))

        if len(day_bars) < 2:
            raise ValueError("VNDirect 有效分时点数不足")

        latest_day = day_bars[-1][0]
        cur_bars = [b for b in day_bars if b[0] == latest_day]
        prev_bars = [b for b in day_bars if b[0] < latest_day]
        if len(cur_bars) < 2:
            raise ValueError("VNDirect 最新交易日分时点数不足")

        prices = [b[5] for b in cur_bars]
        avgs = _running_mean(prices)
        points = _downsample_points(
            [IndexSparkPoint(time=b[1], price=round(b[5], 2), avg=a) for b, a in zip(cur_bars, avgs)]
        )
        prev_close = prev_bars[-1][5] if prev_bars else cur_bars[0][2]
        return self._build_card_snapshot(
            cfg=cfg,
            source="VNDirect",
            trade_date=latest_day,
            price=prices[-1],
            prev_close=prev_close,
            high=max(b[3] for b in cur_bars),
            low=min(b[4] for b in cur_bars),
            points=points,
        )

    def _fetch_vndirect_daily(self, symbol: str, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        """拉取 VNDirect 日线 K 线数据（TradingView UDF 格式）。"""
        start_ts = int(datetime.strptime(start_str, "%Y-%m-%d").replace(tzinfo=VN_TZ).timestamp())
        end_ts = int((datetime.strptime(end_str, "%Y-%m-%d") + timedelta(days=1)).replace(tzinfo=VN_TZ).timestamp())
        resp = httpx.get(
            "https://dchart-api.vndirect.com.vn/dchart/history",
            params={
                "resolution": "D",
                "symbol": symbol,
                "from": start_ts,
                "to": end_ts,
            },
            headers=YAHOO_HEADERS,
            timeout=8.0,
        )
        resp.raise_for_status()
        payload = resp.json() or {}
        if payload.get("s") != "ok":
            return None
        ts_list = payload.get("t") or []
        opens = payload.get("o") or []
        highs = payload.get("h") or []
        lows = payload.get("l") or []
        closes = payload.get("c") or []
        vols = payload.get("v") or []
        rows = []
        for idx, ts in enumerate(ts_list):
            if idx >= len(closes) or closes[idx] is None:
                continue
            c_val = float(closes[idx])
            o_val = float(opens[idx]) if idx < len(opens) and opens[idx] is not None else c_val
            h_val = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else c_val
            l_val = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else c_val
            v_val = float(vols[idx]) if idx < len(vols) and vols[idx] is not None else 0.0
            rows.append(
                {
                    "date": datetime.fromtimestamp(int(ts), tz=VN_TZ).strftime("%Y-%m-%d"),
                    "open": o_val,
                    "high": h_val,
                    "low": l_val,
                    "close": c_val,
                    "volume": v_val,
                }
            )
        return pd.DataFrame(rows) if rows else None

    def _fetch_em_kline_direct(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        """直连东方财富 push2his 日线 K 线接口（支持中证930955与海外VNINDEX等）。"""
        if not cfg.em_secid:
            return None
        resp = httpx.get(
            "https://push2his.eastmoney.com/api/qt/stock/kline/get",
            params={
                "secid": cfg.em_secid,
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57",
                "klt": "101",
                "fqt": "1",
                "beg": start_str.replace("-", ""),
                "end": end_str.replace("-", ""),
                "ut": "fa5fd1943c7b386f172d6893dbfba10b",
            },
            headers=EASTMONEY_HEADERS,
            timeout=8.0,
        )
        resp.raise_for_status()
        klines = ((resp.json() or {}).get("data") or {}).get("klines") or []
        if not klines:
            return None
        rows = []
        for line in klines:
            parts = str(line).split(",")
            if len(parts) < 5:
                continue
            rows.append(
                {
                    "date": str(parts[0])[:10],
                    "open": float(parts[1]),
                    "close": float(parts[2]),
                    "high": float(parts[3]),
                    "low": float(parts[4]),
                    "volume": float(parts[5]) if len(parts) > 5 and parts[5] else 0.0,
                }
            )
        return pd.DataFrame(rows) if rows else None

    def _fetch_csindex_daily(self, index_code: str, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        """中证指数官网官方表现接口兜底（如红利低波100 930955）。"""
        resp = httpx.get(
            "https://www.csindex.com.cn/csindex-home/perf/index-perf",
            params={
                "indexCode": index_code,
                "startDate": start_str.replace("-", ""),
                "endDate": end_str.replace("-", ""),
            },
            headers=YAHOO_HEADERS,
            timeout=8.0,
        )
        resp.raise_for_status()
        items = (resp.json() or {}).get("data") or []
        if not items:
            return None
        rows = []
        for item in items:
            close_val = item.get("close")
            if close_val is None:
                continue
            c = float(close_val)
            o = float(item.get("open")) if item.get("open") is not None else c
            h = float(item.get("high")) if item.get("high") is not None else c
            l = float(item.get("low")) if item.get("low") is not None else c
            v = float(item.get("tradingVol") or 0.0)
            rows.append(
                {
                    "date": str(item.get("tradeDate") or "")[:10],
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": v,
                }
            )
        return pd.DataFrame(rows) if rows else None

    def _fetch_tx_daily_direct(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        """直连腾讯 fqkline 日线接口，统一覆盖 A股 / 恒生科技 / 美股指数（不依赖 AkShare 函数名）"""
        if not cfg.tx_code:
            return None
        start_dt = datetime.strptime(start_str, "%Y-%m-%d")
        end_dt = datetime.strptime(end_str, "%Y-%m-%d")
        rows = []
        cursor = start_dt
        while cursor <= end_dt:
            chunk_end = min(cursor + timedelta(days=700), end_dt)
            param = f"{cfg.tx_code},day,{cursor.strftime('%Y-%m-%d')},{chunk_end.strftime('%Y-%m-%d')},640,qfq"
            resp = httpx.get(
                "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
                params={"param": param},
                headers=YAHOO_HEADERS,
                timeout=8.0,
            )
            resp.raise_for_status()
            node = ((resp.json().get("data") or {}).get(cfg.tx_code) or {})
            bars = node.get("qfqday") or node.get("day") or []
            for bar in bars:
                if len(bar) < 5:
                    continue
                rows.append(
                    {
                        "date": str(bar[0])[:10],
                        "open": float(bar[1]),
                        "close": float(bar[2]),
                        "high": float(bar[3]),
                        "low": float(bar[4]),
                        "volume": float(bar[5]) if len(bar) > 5 and bar[5] else 0.0,
                    }
                )
            cursor = chunk_end + timedelta(days=1)

        if not rows:
            return None
        return pd.DataFrame(rows)

    def _fetch_cn_tx_daily(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        if not cfg.tx_code:
            return None
        import akshare as ak

        fn = getattr(ak, "index_zh_daily_tx", None) or getattr(ak, "stock_zh_index_daily_tx", None)
        if fn is None:
            return None
        df = fn(
            symbol=cfg.tx_code,
            start_date=start_str.replace("-", ""),
            end_date=end_str.replace("-", ""),
        )
        if df is not None and not df.empty and "volume" not in df.columns:
            df = df.rename(columns={"amount": "volume"})
        return df

    def _fetch_cn_em_daily(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        if not cfg.tx_code:
            return None
        import akshare as ak

        fn = getattr(ak, "index_zh_daily_em", None) or getattr(ak, "stock_zh_index_daily_em", None)
        if fn is None:
            return None
        return fn(
            symbol=cfg.tx_code,
            start_date=start_str.replace("-", ""),
            end_date=end_str.replace("-", ""),
        )

    def _fetch_hk_sina_daily(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        if not cfg.sina_hk:
            return None
        full_key = f"full_hk_sina_{cfg.sina_hk}"
        if full_key in self._daily_cache:
            return self._daily_cache[full_key]
        import akshare as ak

        fn = getattr(ak, "index_hk_daily_sina", None) or getattr(ak, "stock_hk_index_daily_sina", None)
        if fn is None:
            return None
        df = fn(symbol=cfg.sina_hk)
        if df is not None and not df.empty:
            self._daily_cache[full_key] = df
        return df

    def _fetch_hk_em_daily(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        if not cfg.sina_hk:
            return None
        import akshare as ak

        fn = getattr(ak, "index_hk_daily_em", None) or getattr(ak, "stock_hk_index_daily_em", None)
        if fn is None:
            return None
        return fn(symbol=cfg.sina_hk)

    def _fetch_us_sina_daily(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        if not cfg.sina_us:
            return None
        full_key = f"full_us_sina_{cfg.sina_us}"
        if full_key in self._daily_cache:
            return self._daily_cache[full_key]
        import akshare as ak

        fn = getattr(ak, "index_us_daily_sina", None) or getattr(ak, "index_us_stock_sina", None)
        if fn is None:
            return None
        df = fn(symbol=cfg.sina_us)
        if df is not None and not df.empty:
            self._daily_cache[full_key] = df
        return df

    def _fetch_yf_daily(self, cfg: IndexConfig, start_str: str, end_str: str) -> Optional[pd.DataFrame]:
        if not cfg.yf_symbol:
            return None
        start_ts = int(datetime.strptime(start_str, "%Y-%m-%d").timestamp())
        end_ts = int((datetime.strptime(end_str, "%Y-%m-%d") + timedelta(days=1)).timestamp())
        resp = None
        last_exc: Optional[Exception] = None
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            try:
                r = httpx.get(
                    f"https://{host}/v8/finance/chart/{cfg.yf_symbol}",
                    params={"period1": start_ts, "period2": end_ts, "interval": "1d"},
                    headers=YAHOO_HEADERS,
                    timeout=YAHOO_TIMEOUT,
                )
                r.raise_for_status()
                resp = r
                break
            except Exception as exc:
                last_exc = exc
                if isinstance(exc, (httpx.ConnectTimeout, httpx.ConnectError)):
                    break
        if resp is None:
            raise last_exc or ValueError("Yahoo Finance 日线请求失败")

        results = ((resp.json() or {}).get("chart") or {}).get("result") or []
        if not results:
            return None
        node = results[0]
        timestamps = node.get("timestamp") or []
        quote = (node.get("indicators") or {}).get("quote", [{}])[0]
        rows = []
        for idx, ts in enumerate(timestamps):
            o = quote.get("open", [None])[idx] if idx < len(quote.get("open", [])) else None
            h = quote.get("high", [None])[idx] if idx < len(quote.get("high", [])) else None
            l = quote.get("low", [None])[idx] if idx < len(quote.get("low", [])) else None
            c = quote.get("close", [None])[idx] if idx < len(quote.get("close", [])) else None
            v = quote.get("volume", [0])[idx] if idx < len(quote.get("volume", [])) else 0
            if None in (o, h, l, c):
                continue
            rows.append(
                {
                    "date": datetime.fromtimestamp(int(ts), tz=NY_TZ).strftime("%Y-%m-%d"),
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": float(v or 0),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _normalize_date_range(start_date: str, end_date: str) -> Tuple[str, str]:
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        except Exception:
            end_dt = datetime.now()
        try:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        except Exception:
            start_dt = end_dt - timedelta(days=730)

        if start_dt >= end_dt:
            start_dt = end_dt - timedelta(days=365)
        return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")

    @staticmethod
    def _normalize_ohlcv_df(df: pd.DataFrame, start_str: str, end_str: str) -> pd.DataFrame:
        work = df.copy()
        col_alias = {
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "最新价": "close",
            "今开": "open",
            "成交量": "volume",
            "amount": "volume",
        }
        for src, dst in col_alias.items():
            if src in work.columns and dst not in work.columns:
                work = work.rename(columns={src: dst})

        if "volume" not in work.columns:
            work["volume"] = 0.0

        required = ["date", "open", "high", "low", "close", "volume"]
        missing = [c for c in required if c not in work.columns]
        if missing:
            raise ValueError(f"行情字段缺失: {missing}")

        work = work[required].copy()
        work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
        for num_col in ("open", "high", "low", "close", "volume"):
            work[num_col] = pd.to_numeric(work[num_col], errors="coerce")

        work = work.dropna(subset=["date", "open", "high", "low", "close"])
        work["volume"] = work["volume"].fillna(0.0)
        work = work[(work["date"] >= start_str) & (work["date"] <= end_str)]
        work = work.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        work["timestamp"] = pd.to_datetime(work["date"]).astype("int64") // 10**6
        return work[["timestamp", "date", "open", "high", "low", "close", "volume"]]

    @staticmethod
    def _resample_bars(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        work = df.copy()
        work["dt"] = pd.to_datetime(work["date"])
        work = work.set_index("dt")
        rule = "W-FRI" if timeframe == "1W" else "ME"
        agg = (
            work.resample(rule)
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna(subset=["open", "high", "low", "close"])
        )
        agg = agg.reset_index()
        agg["date"] = agg["dt"].dt.strftime("%Y-%m-%d")
        agg["timestamp"] = agg["dt"].astype("int64") // 10**6
        return agg[["timestamp", "date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


market_data_service = MarketDataService()
