"""
AkShare 数据服务层 — A/H 股行情、财务与宏观数据统一接口
免注册、无需 API Key，数据来源于东方财富/同花顺/新浪财经等公开接口聚合
"""
import time
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from cachetools import TTLCache

logger = logging.getLogger(__name__)


class AkShareService:
    """A/H 股行情与基本面数据统一服务（含 TTL 缓存与降级保护）"""

    # ── 分级缓存 ──
    _price_cache = TTLCache(maxsize=200, ttl=4 * 3600)       # 行情: 4h
    _financial_cache = TTLCache(maxsize=100, ttl=24 * 3600)   # 财务: 24h
    _macro_cache = TTLCache(maxsize=20, ttl=12 * 3600)        # 宏观: 12h

    # ── AkShare 调用间隔 (秒) ──
    _MIN_INTERVAL = 0.6
    _last_call_time = 0.0

    # ── 预设候选池 ──
    CANDIDATE_POOL = {
        "coreStocks": [
            {"symbol": "600900", "name": "长江电力", "market": "SH"},
            {"symbol": "601088", "name": "中国神华", "market": "SH"},
            {"symbol": "600519", "name": "贵州茅台", "market": "SH"},
            {"symbol": "600941", "name": "中国移动", "market": "SH"},
        ],
        "etfPool": [
            {"symbol": "512890", "name": "红利低波ETF", "market": "SH"},
            {"symbol": "510030", "name": "沪深300价值ETF", "market": "SH"},
            {"symbol": "511010", "name": "国债ETF", "market": "SH"},
            {"symbol": "513180", "name": "恒生科技ETF", "market": "SH"},
            {"symbol": "588000", "name": "科创50ETF", "market": "SH"},
            {"symbol": "512480", "name": "半导体ETF", "market": "SH"},
        ],
        "hkStocks": [
            {"symbol": "00700", "name": "腾讯控股", "market": "HK"},
        ],
    }

    # ── 行业映射 ──
    SECTOR_MAP = {
        "600900": "公用事业", "601088": "能源",
        "600519": "消费", "600941": "通信",
        "00700": "科技",
        "512890": "ETF-红利", "513910": "ETF-红利",
        "510030": "ETF-价值", "511010": "ETF-债券",
    }

    # ── 股票名称映射 ──
    NAME_MAP = {
        "600900": "长江电力", "601088": "中国神华",
        "600519": "贵州茅台", "600941": "中国移动",
        "00700": "腾讯控股",
        "512890": "红利低波ETF", "513910": "港股央企红利ETF",
        "510030": "沪深300价值ETF", "511010": "国债ETF",
    }

    def _rate_limit(self):
        """AkShare 频率限制保护"""
        elapsed = time.time() - self._last_call_time
        if elapsed < self._MIN_INTERVAL:
            time.sleep(self._MIN_INTERVAL - elapsed)
        self._last_call_time = time.time()

    # ════════════════════════════════════════════
    # 行情数据
    # ════════════════════════════════════════════

    def get_stock_daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """
        获取 A 股个股日线行情
        返回 DataFrame: [date, open, high, low, close, volume]
        """
        cache_key = f"stock_daily_{symbol}_{start}_{end}"
        if cache_key in self._price_cache:
            return self._price_cache[cache_key]

        try:
            import akshare as ak
            self._rate_limit()
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust="qfq",  # 前复权
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "日期": "date", "开盘": "open", "最高": "high",
                    "最低": "low", "收盘": "close", "成交量": "volume",
                })
                df = df[["date", "open", "high", "low", "close", "volume"]].copy()
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                self._price_cache[cache_key] = df
                return df
        except Exception as e:
            logger.warning(f"AkShare A股行情获取失败 [{symbol}]: {e}")

        return self._generate_fallback_prices(symbol, start, end)

    def get_etf_daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """获取 ETF 日线行情"""
        cache_key = f"etf_daily_{symbol}_{start}_{end}"
        if cache_key in self._price_cache:
            return self._price_cache[cache_key]

        try:
            import akshare as ak
            self._rate_limit()
            df = ak.fund_etf_hist_em(
                symbol=symbol,
                period="daily",
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust="qfq",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "日期": "date", "开盘": "open", "最高": "high",
                    "最低": "low", "收盘": "close", "成交量": "volume",
                })
                df = df[["date", "open", "high", "low", "close", "volume"]].copy()
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                self._price_cache[cache_key] = df
                return df
        except Exception as e:
            logger.warning(f"AkShare ETF行情获取失败 [{symbol}]: {e}")

        return self._generate_fallback_prices(symbol, start, end, base_price=1.0)

    def get_hk_stock_daily(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """获取港股日线行情"""
        cache_key = f"hk_daily_{symbol}_{start}_{end}"
        if cache_key in self._price_cache:
            return self._price_cache[cache_key]

        try:
            import akshare as ak
            self._rate_limit()
            df = ak.stock_hk_hist(
                symbol=symbol,
                period="daily",
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                adjust="qfq",
            )
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "日期": "date", "开盘": "open", "最高": "high",
                    "最低": "low", "收盘": "close", "成交量": "volume",
                })
                df = df[["date", "open", "high", "low", "close", "volume"]].copy()
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                self._price_cache[cache_key] = df
                return df
        except Exception as e:
            logger.warning(f"AkShare 港股行情获取失败 [{symbol}]: {e}")

        return self._generate_fallback_prices(symbol, start, end, base_price=350.0)

    def get_price_by_symbol(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """根据代码自动判断类型并获取行情"""
        if symbol.startswith("0") and len(symbol) == 5:
            return self.get_hk_stock_daily(symbol, start, end)
        elif symbol.startswith("5"):
            return self.get_etf_daily(symbol, start, end)
        else:
            return self.get_stock_daily(symbol, start, end)

    # ════════════════════════════════════════════
    # 估值数据
    # ════════════════════════════════════════════

    def get_stock_valuation(self, symbol: str) -> dict:
        """
        获取个股估值指标 (PE/PB/股息率及历史分位)
        返回: {pe, pb, pe_percentile, pb_percentile, dividend_yield}
        """
        cache_key = f"valuation_{symbol}"
        if cache_key in self._financial_cache:
            return self._financial_cache[cache_key]

        result = {
            "pe": None, "pb": None,
            "pe_percentile": 50.0, "pb_percentile": 50.0,
            "dividend_yield": 0.0,
        }

        try:
            import akshare as ak
            self._rate_limit()
            df = ak.stock_a_lg_indicator(symbol=symbol)
            if df is not None and not df.empty:
                latest = df.iloc[-1]
                pe_col = "pe" if "pe" in df.columns else "pe_ttm"
                pb_col = "pb" if "pb" in df.columns else "pb"

                if pe_col in df.columns:
                    result["pe"] = float(latest.get(pe_col, 0))
                    pe_series = df[pe_col].dropna()
                    if len(pe_series) > 10:
                        result["pe_percentile"] = round(
                            (pe_series < result["pe"]).sum() / len(pe_series) * 100, 1
                        )

                if pb_col in df.columns:
                    result["pb"] = float(latest.get(pb_col, 0))
                    pb_series = df[pb_col].dropna()
                    if len(pb_series) > 10:
                        result["pb_percentile"] = round(
                            (pb_series < result["pb"]).sum() / len(pb_series) * 100, 1
                        )

                if "dv_ratio" in df.columns:
                    result["dividend_yield"] = float(latest.get("dv_ratio", 0) or 0)

                self._financial_cache[cache_key] = result
        except Exception as e:
            logger.warning(f"AkShare 估值数据获取失败 [{symbol}]: {e}")
            result = self._fallback_valuation(symbol)
            self._financial_cache[cache_key] = result

        return result

    # ════════════════════════════════════════════
    # 财务数据
    # ════════════════════════════════════════════

    def get_roe_history(self, symbol: str, periods: int = 20) -> list[float]:
        """获取近 N 期 ROE (%) 历史序列"""
        cache_key = f"roe_{symbol}_{periods}"
        if cache_key in self._financial_cache:
            return self._financial_cache[cache_key]

        try:
            import akshare as ak
            self._rate_limit()
            df = ak.stock_financial_analysis_indicator(symbol=symbol)
            if df is not None and not df.empty:
                roe_col = None
                for col in df.columns:
                    if "净资产收益率" in col or "roe" in col.lower():
                        roe_col = col
                        break
                if roe_col:
                    roe_list = df[roe_col].dropna().astype(float).tolist()[-periods:]
                    self._financial_cache[cache_key] = roe_list
                    return roe_list
        except Exception as e:
            logger.warning(f"AkShare ROE 数据获取失败 [{symbol}]: {e}")

        fallback = self._fallback_roe(symbol)
        self._financial_cache[cache_key] = fallback
        return fallback

    def get_fcf_ratio_history(self, symbol: str, periods: int = 12) -> list[float]:
        """
        获取自由现金流/净利润比值历史序列
        由于 AkShare 直接获取 FCF 较困难，此处通过经营现金流/净利润近似
        """
        cache_key = f"fcf_ratio_{symbol}_{periods}"
        if cache_key in self._financial_cache:
            return self._financial_cache[cache_key]

        try:
            import akshare as ak
            self._rate_limit()
            df = ak.stock_financial_analysis_indicator(symbol=symbol)
            if df is not None and not df.empty:
                # 尝试找经营现金流/净利润相关列
                ocf_col, profit_col = None, None
                for col in df.columns:
                    if "每股经营" in col or "经营现金流" in col:
                        ocf_col = col
                    if "每股收益" in col or "净利润" in col:
                        profit_col = col

                if ocf_col and profit_col:
                    ocf = df[ocf_col].dropna().astype(float)
                    profit = df[profit_col].dropna().astype(float)
                    min_len = min(len(ocf), len(profit), periods)
                    ratios = []
                    for i in range(min_len):
                        if abs(profit.iloc[-(min_len - i)]) > 0.01:
                            ratios.append(
                                round(ocf.iloc[-(min_len - i)] / profit.iloc[-(min_len - i)] * 100, 1)
                            )
                    if ratios:
                        self._financial_cache[cache_key] = ratios
                        return ratios
        except Exception as e:
            logger.warning(f"AkShare FCF 数据获取失败 [{symbol}]: {e}")

        fallback = self._fallback_fcf(symbol)
        self._financial_cache[cache_key] = fallback
        return fallback

    # ════════════════════════════════════════════
    # 宏观数据
    # ════════════════════════════════════════════

    def get_10y_treasury_yield(self) -> float:
        """获取中国 10 年期国债收益率 (%)"""
        cache_key = "treasury_10y"
        if cache_key in self._macro_cache:
            return self._macro_cache[cache_key]

        try:
            import akshare as ak
            self._rate_limit()
            fn = getattr(ak, "bond_zh_us_yield_em", None) or getattr(ak, "bond_zh_us_rate", None)
            if fn is not None:
                try:
                    df = fn(start_date="20240101")
                except TypeError:
                    df = fn()
            else:
                df = None
            if df is not None and not df.empty:
                cn_col = None
                for col in df.columns:
                    if "中国" in col and "10" in col:
                        cn_col = col
                        break
                if cn_col:
                    val = float(df[cn_col].dropna().iloc[-1])
                    self._macro_cache[cache_key] = val
                    return val
        except Exception as e:
            logger.warning(f"AkShare 国债收益率获取失败: {e}")

        # 降级默认值 (近期中国10Y约 2.1-2.5%)
        self._macro_cache[cache_key] = 2.3
        return 2.3

    def get_csi300_valuation(self) -> dict:
        """
        获取沪深300当前 PE/PB 及历史分位
        返回: {pe, pb, pe_percentile, pb_percentile}
        """
        cache_key = "csi300_val"
        if cache_key in self._macro_cache:
            return self._macro_cache[cache_key]

        result = {"pe": 12.5, "pb": 1.3, "pe_percentile": 40.0, "pb_percentile": 25.0}

        try:
            import akshare as ak
            self._rate_limit()
            # 尝试获取沪深300指数估值
            df = ak.stock_a_lg_indicator(symbol="000300")
            if df is not None and not df.empty:
                latest = df.iloc[-1]
                if "pe" in df.columns or "pe_ttm" in df.columns:
                    pe_col = "pe" if "pe" in df.columns else "pe_ttm"
                    result["pe"] = float(latest.get(pe_col, 12.5))
                    pe_series = df[pe_col].dropna()
                    if len(pe_series) > 50:
                        result["pe_percentile"] = round(
                            (pe_series < result["pe"]).sum() / len(pe_series) * 100, 1
                        )
                if "pb" in df.columns:
                    result["pb"] = float(latest.get("pb", 1.3))
                    pb_series = df["pb"].dropna()
                    if len(pb_series) > 50:
                        result["pb_percentile"] = round(
                            (pb_series < result["pb"]).sum() / len(pb_series) * 100, 1
                        )
            self._macro_cache[cache_key] = result
        except Exception as e:
            logger.warning(f"AkShare 沪深300估值获取失败: {e}")
            self._macro_cache[cache_key] = result

        return result

    # ════════════════════════════════════════════
    # 候选池
    # ════════════════════════════════════════════

    def get_candidate_pool(self) -> dict:
        """返回预设的 SWCS 候选标的池"""
        return self.CANDIDATE_POOL

    def get_name(self, symbol: str) -> str:
        """获取标的名称"""
        return self.NAME_MAP.get(symbol, symbol)

    def get_sector(self, symbol: str) -> str:
        """获取标的所属行业"""
        return self.SECTOR_MAP.get(symbol, "其他")

    # ════════════════════════════════════════════
    # 降级数据 (AkShare 不可用时的兜底)
    # ════════════════════════════════════════════

    def _generate_fallback_prices(
        self, symbol: str, start: str, end: str, base_price: Optional[float] = None
    ) -> pd.DataFrame:
        """生成高保真 GBM 模拟行情作为降级数据"""
        logger.info(f"使用模拟行情降级 [{symbol}]")

        # 预设基准价
        price_map = {
            "600900": 28.0, "601088": 35.0, "600519": 1650.0,
            "600941": 105.0, "00700": 380.0,
            "512890": 1.1, "513910": 1.05, "510030": 1.5, "511010": 120.0,
        }
        if base_price is None:
            base_price = price_map.get(symbol, 50.0)

        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
        except Exception:
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=365)

        # 生成交易日序列 (排除周末)
        all_days = pd.bdate_range(start=start_dt, end=end_dt, freq="B")
        if len(all_days) == 0:
            all_days = pd.bdate_range(start=start_dt, periods=252, freq="B")

        # 确定性种子
        seed = int(abs(hash(f"{symbol}_{start}_{end}")) % (2**31 - 1))
        rng = np.random.default_rng(seed)

        # 不同标的赋予不同波动特征
        if symbol == "511010":  # 国债ETF: 低波动
            mu, sigma = 0.00008, 0.001
        elif symbol in ("512890", "513910", "510030"):  # ETF: 中波动
            mu, sigma = 0.00015, 0.008
        else:  # 个股: 正常波动
            mu, sigma = 0.0002, 0.015

        returns = rng.normal(mu, sigma, size=len(all_days))
        prices = base_price * np.exp(np.cumsum(returns))
        noise_h = np.abs(rng.normal(0.006, 0.003, size=len(all_days)))
        noise_l = np.abs(rng.normal(0.006, 0.003, size=len(all_days)))

        close = prices
        open_p = np.roll(close, 1)
        open_p[0] = base_price
        high = np.maximum(open_p, close) * (1 + noise_h)
        low = np.minimum(open_p, close) * (1 - noise_l)
        volume = rng.uniform(1000, 50000, size=len(all_days))

        df = pd.DataFrame({
            "date": all_days.strftime("%Y-%m-%d"),
            "open": np.round(open_p, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
            "volume": np.round(volume, 0),
        })
        return df

    def _fallback_valuation(self, symbol: str) -> dict:
        """估值数据降级"""
        defaults = {
            "600900": {"pe": 20, "pb": 3.5, "pe_percentile": 45, "pb_percentile": 55, "dividend_yield": 3.8},
            "601088": {"pe": 10, "pb": 1.5, "pe_percentile": 30, "pb_percentile": 35, "dividend_yield": 6.5},
            "600519": {"pe": 25, "pb": 8.0, "pe_percentile": 20, "pb_percentile": 25, "dividend_yield": 2.8},
            "600941": {"pe": 12, "pb": 1.8, "pe_percentile": 35, "pb_percentile": 40, "dividend_yield": 5.5},
            "00700": {"pe": 18, "pb": 4.0, "pe_percentile": 25, "pb_percentile": 30, "dividend_yield": 0.8},
        }
        return defaults.get(symbol, {
            "pe": 15, "pb": 2.0, "pe_percentile": 50, "pb_percentile": 50, "dividend_yield": 2.0
        })

    def _fallback_roe(self, symbol: str) -> list[float]:
        """ROE 降级数据 (近5年季度)"""
        defaults = {
            "600900": [15.2, 15.8, 16.1, 15.5, 16.3, 15.9, 16.5, 16.0, 15.7, 16.2,
                       15.4, 16.1, 15.8, 16.3, 15.6, 16.0, 15.9, 16.4, 15.7, 16.1],
            "601088": [18.5, 19.2, 20.1, 18.8, 19.5, 20.3, 19.1, 18.7, 19.8, 20.5,
                       19.3, 18.9, 20.1, 19.6, 18.5, 19.2, 20.0, 19.4, 18.8, 19.7],
            "600519": [30.1, 31.2, 29.8, 30.5, 31.8, 30.2, 29.5, 31.0, 30.8, 29.9,
                       31.5, 30.3, 29.7, 31.1, 30.6, 29.8, 31.3, 30.0, 29.6, 30.9],
            "600941": [12.5, 13.1, 12.8, 13.5, 12.9, 13.2, 12.6, 13.4, 12.7, 13.0,
                       12.8, 13.3, 12.5, 13.1, 12.9, 13.6, 12.7, 13.2, 12.8, 13.1],
            "00700": [22.0, 23.5, 21.8, 22.5, 24.0, 22.2, 21.5, 23.0, 22.8, 21.9,
                      23.5, 22.3, 21.7, 23.1, 22.6, 21.8, 23.4, 22.0, 21.6, 22.9],
        }
        return defaults.get(symbol, [14.0 + np.random.uniform(-1, 1) for _ in range(20)])

    def _fallback_fcf(self, symbol: str) -> list[float]:
        """自由现金流/净利润比值降级数据"""
        defaults = {
            "600900": [85, 90, 88, 92, 87, 91, 89, 93, 86, 90, 88, 91],
            "601088": [75, 80, 78, 82, 76, 81, 79, 83, 77, 80, 78, 82],
            "600519": [95, 92, 98, 94, 97, 93, 96, 91, 95, 93, 97, 94],
            "600941": [80, 85, 82, 88, 81, 86, 83, 87, 80, 84, 82, 86],
            "00700": [70, 75, 72, 78, 71, 76, 73, 77, 70, 74, 72, 76],
        }
        return defaults.get(symbol, [65 + np.random.uniform(-5, 5) for _ in range(12)])


# 单例
akshare_service = AkShareService()
