import asyncio
import logging
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.schemas.fund_timing import (
    FundSignalLevel,
    FundTimingItem,
    FundTimingRequest,
    FundTimingResponse,
    FundTimingSummary,
    FundUserOverride,
    PeakWindowMode,
    VolatilityTier,
)
from app.services.market_data import market_data_service
from app.services.xhs_sentiment import xhs_sentiment_service

logger = logging.getLogger(__name__)

FUND_UNIVERSE: List[Dict[str, Any]] = [
    {
        "fundKey": "CN_STAR50",
        "name": "科创50",
        "category": "A股",
        "benchmarkSymbol": "SH000688",
        "benchmarkName": "科创50",
        "referenceFundCode": None,
        "benchmarkNote": None,
        "volatilityTier": "high",
        "adaptiveBuyDrawdownPct": 28.0,
        "adaptiveProfitMinPct": 30.0,
        "adaptiveProfitMaxPct": 50.0,
        "xhsAssetKey": "CN",
    },
    {
        "fundKey": "CN_DIV_LOWVOL",
        "name": "红利低波100",
        "category": "A股",
        "benchmarkSymbol": "CSI930955",
        "benchmarkName": "红利低波100",
        "referenceFundCode": None,
        "benchmarkNote": "中证930955（价格指数，未含约4-5%年股息）",
        "volatilityTier": "low",
        "adaptiveBuyDrawdownPct": 10.0,
        "adaptiveProfitMinPct": 20.0,
        "adaptiveProfitMaxPct": 35.0,
        "xhsAssetKey": None,
    },
    {
        "fundKey": "HK_TECH",
        "name": "恒生科技",
        "category": "港股",
        "benchmarkSymbol": "HSTECH",
        "benchmarkName": "恒生科技",
        "referenceFundCode": None,
        "benchmarkNote": None,
        "volatilityTier": "high",
        "adaptiveBuyDrawdownPct": 28.0,
        "adaptiveProfitMinPct": 30.0,
        "adaptiveProfitMaxPct": 50.0,
        "xhsAssetKey": "HK",
    },
    {
        "fundKey": "US_NDX",
        "name": "纳斯达克100",
        "category": "美股",
        "benchmarkSymbol": "NDX",
        "benchmarkName": "纳斯达克100",
        "referenceFundCode": None,
        "benchmarkNote": None,
        "volatilityTier": "medium",
        "adaptiveBuyDrawdownPct": 18.0,
        "adaptiveProfitMinPct": 30.0,
        "adaptiveProfitMaxPct": 50.0,
        "xhsAssetKey": "US",
    },
    {
        "fundKey": "US_SPX",
        "name": "标普500",
        "category": "美股",
        "benchmarkSymbol": "SPX",
        "benchmarkName": "标普500",
        "referenceFundCode": None,
        "benchmarkNote": None,
        "volatilityTier": "medium",
        "adaptiveBuyDrawdownPct": 14.0,
        "adaptiveProfitMinPct": 25.0,
        "adaptiveProfitMaxPct": 40.0,
        "xhsAssetKey": "US",
    },
    {
        "fundKey": "VN_MARKET",
        "name": "越南市场",
        "category": "越南",
        "benchmarkSymbol": "VNINDEX",
        "benchmarkName": "越南胡志明",
        "referenceFundCode": "008763",
        "benchmarkNote": "008763 跟踪VN30，看板映射胡志明VNINDEX",
        "volatilityTier": "high",
        "adaptiveBuyDrawdownPct": 24.0,
        "adaptiveProfitMinPct": 30.0,
        "adaptiveProfitMaxPct": 50.0,
        "xhsAssetKey": None,
    },
    {
        "fundKey": "GOLD_CN",
        "name": "黄金资产",
        "category": "黄金",
        "benchmarkSymbol": "SHGOLD",
        "benchmarkName": "上海黄金 Au99.99",
        "referenceFundCode": None,
        "benchmarkNote": "上海黄金 Au99.99（元/克）",
        "volatilityTier": "medium",
        "adaptiveBuyDrawdownPct": 12.0,
        "adaptiveProfitMinPct": 25.0,
        "adaptiveProfitMaxPct": 40.0,
        "xhsAssetKey": "GOLD",
    },
    {
        "fundKey": "CRYPTO_BTC",
        "name": "比特币",
        "category": "加密",
        "benchmarkSymbol": "BTCUSD",
        "benchmarkName": "比特币 CME",
        "referenceFundCode": None,
        "benchmarkNote": "CME 比特币（美元 · 极高波动）",
        "volatilityTier": "high",
        "adaptiveBuyDrawdownPct": 30.0,
        "adaptiveProfitMinPct": 35.0,
        "adaptiveProfitMaxPct": 60.0,
        "xhsAssetKey": "CRYPTO",
    },
]

SIGNAL_LABELS: Dict[FundSignalLevel, str] = {
    "strong_buy": "高赔率买入",
    "accumulate": "左侧分批潜伏",
    "hold": "中性观望",
    "take_profit": "分批止盈区",
    "exit_warn": "高位预警退出",
}


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def _compute_rsi14(closes: pd.Series) -> float:
    if len(closes) < 6:
        return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0).rolling(window=14, min_periods=5).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=14, min_periods=5).mean()
    last_gain = float(gain.iloc[-1]) if not pd.isna(gain.iloc[-1]) else 0.0
    last_loss = float(loss.iloc[-1]) if not pd.isna(loss.iloc[-1]) else 0.0
    if last_loss == 0.0:
        return 100.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 1)


def _select_peak(
    win_6m: pd.DataFrame,
    win_12m: pd.DataFrame,
    last_close: float,
    peak_window: PeakWindowMode,
    buy_thresh: float,
) -> Tuple[float, str, float, float, float, str]:
    """根据 6-12 个月窗口与急跌优先原则选择有效阶段高点。"""
    idx_6m = win_6m["close"].idxmax()
    peak_6m = float(win_6m.loc[idx_6m, "close"])
    peak_6m_date = str(win_6m.loc[idx_6m, "date"])[:10]
    dd_6m = ((last_close - peak_6m) / peak_6m * 100.0) if peak_6m > 0 else 0.0

    idx_12m = win_12m["close"].idxmax()
    peak_12m = float(win_12m.loc[idx_12m, "close"])
    peak_12m_date = str(win_12m.loc[idx_12m, "date"])[:10]
    dd_12m = ((last_close - peak_12m) / peak_12m * 100.0) if peak_12m > 0 else 0.0

    if peak_window == "6m":
        return peak_6m, peak_6m_date, dd_6m, dd_6m, dd_12m, "近6月高点"
    if peak_window == "12m":
        return peak_12m, peak_12m_date, dd_12m, dd_6m, dd_12m, "近12月高点"

    # smart_6_12m：若近 6 个月内部出现独立急跌（如科创50数月暴跌），优先取近 6 月高点
    if abs(dd_6m) >= max(15.0, buy_thresh * 0.65) and peak_6m_date > peak_12m_date:
        return peak_6m, peak_6m_date, dd_6m, dd_6m, dd_12m, "近6月急跌高点"
    if abs(dd_6m - dd_12m) <= 2.5:
        return peak_6m, peak_6m_date, dd_6m, dd_6m, dd_12m, "近6月高点"
    return peak_12m, peak_12m_date, dd_12m, dd_6m, dd_12m, "近12月高点"


def _build_personal_advice(
    holding_ret: Optional[float],
    p_min: float,
    p_max: float,
    max_tol_dd: float,
    signal: FundSignalLevel,
    dd_abs: float,
    buy_thresh: float,
) -> Optional[str]:
    if holding_ret is None:
        return None
    if holding_ret >= p_max:
        return f"持仓浮盈 {holding_ret:+.1f}%（已达 +{p_max:.0f}% 止盈上限），建议分批落袋 50%-70%"
    if holding_ret >= p_min:
        return f"持仓浮盈 {holding_ret:+.1f}%（进入 {p_min:.0f}%-{p_max:.0f}% 止盈目标区），可先兑现 1/3-1/2 锁利"
    if holding_ret <= -max_tol_dd:
        return f"持仓浮亏 {holding_ret:+.1f}%（触及 -{max_tol_dd:.0f}% 回撤容忍底线），建议停止加仓并评估降仓控险"
    if holding_ret < 0 and dd_abs >= buy_thresh * 0.85:
        return f"持仓浮亏 {holding_ret:+.1f}%，但指数已接近买点（回撤 {dd_abs:.1f}%），若持有满 7 天可待企稳分批摊平"
    if signal in ("take_profit", "exit_warn"):
        return f"当前收益 {holding_ret:+.1f}% 尚未达标，但指数处于高位兑现区，注意防守回撤"
    return f"持仓收益 {holding_ret:+.1f}%，距离 +{p_min:.0f}% 止盈与 -{max_tol_dd:.0f}% 风控线仍有空间，按原计划持有"


class FundTimingEngine:
    """8 大持仓场外基金赔率择时与买卖雷达引擎"""

    def _get_cached_sentiment_map(self) -> Dict[str, Dict[str, Any]]:
        """非阻塞读取小红书破圈指数缓存，补充 ETF 溢价与过热提示（不强依赖请求）。"""
        cached = xhs_sentiment_service._overview_cache.get("overview")
        if not cached:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for asset in getattr(cached, "assets", []) or []:
            out[str(asset.assetKey)] = {
                "score": float(asset.score),
                "etfPremiumPct": asset.etfPremiumPct,
                "etfName": asset.etfName,
            }
        return out

    def _evaluate_fund(
        self,
        cfg_item: Dict[str, Any],
        req: FundTimingRequest,
        override: Optional[FundUserOverride],
        sentiment_map: Dict[str, Dict[str, Any]],
        start_str: str,
        end_str: str,
    ) -> FundTimingItem:
        symbol = str(cfg_item["benchmarkSymbol"])
        fund_key = str(cfg_item["fundKey"])
        vol_tier: VolatilityTier = cfg_item["volatilityTier"]

        if req.mode == "adaptive":
            default_buy_dd = float(cfg_item["adaptiveBuyDrawdownPct"])
            default_p_min = float(cfg_item["adaptiveProfitMinPct"])
            default_p_max = float(cfg_item["adaptiveProfitMaxPct"])
        else:
            default_buy_dd = float(req.strictBuyDrawdownPct)
            default_p_min = float(req.targetProfitMinPct)
            default_p_max = float(req.targetProfitMaxPct)

        buy_thresh = float(override.buyDrawdownPct) if override and override.buyDrawdownPct is not None else default_buy_dd
        p_min = float(override.targetProfitMinPct) if override and override.targetProfitMinPct is not None else default_p_min
        p_max = float(override.targetProfitMaxPct) if override and override.targetProfitMaxPct is not None else default_p_max
        if p_max < p_min:
            p_max = p_min + 10.0
        max_tol_dd = (
            float(override.maxToleratedDrawdownPct)
            if override and override.maxToleratedDrawdownPct is not None
            else float(req.maxToleratedDrawdownPct)
        )
        holding_ret = override.holdingReturnPct if override else None

        try:
            if req.force:
                try:
                    resolved = market_data_service.resolve_config(symbol)
                    market_data_service._evict_symbol_caches(resolved)
                except Exception:
                    pass
            df, data_source = market_data_service.get_historical_bars(
                symbol=symbol,
                timeframe="1D",
                start_date=start_str,
                end_date=end_str,
            )
        except Exception as exc:
            logger.warning("Fund timing fetch failed [%s/%s]: %s", fund_key, symbol, exc)
            return FundTimingItem(
                fundKey=fund_key,
                name=str(cfg_item["name"]),
                category=str(cfg_item["category"]),
                benchmarkSymbol=symbol,
                benchmarkName=str(cfg_item["benchmarkName"]),
                referenceFundCode=cfg_item.get("referenceFundCode"),
                benchmarkNote=cfg_item.get("benchmarkNote"),
                volatilityTier=vol_tier,
                available=False,
                error=f"行情暂不可用: {str(exc)[:80]}",
                buyDrawdownThresholdPct=round(buy_thresh, 1),
                targetProfitMinPct=round(p_min, 1),
                targetProfitMaxPct=round(p_max, 1),
                maxToleratedDrawdownPct=round(max_tol_dd, 1),
                holdingReturnPct=holding_ret,
            )

        if df is None or len(df) < 20:
            return FundTimingItem(
                fundKey=fund_key,
                name=str(cfg_item["name"]),
                category=str(cfg_item["category"]),
                benchmarkSymbol=symbol,
                benchmarkName=str(cfg_item["benchmarkName"]),
                referenceFundCode=cfg_item.get("referenceFundCode"),
                benchmarkNote=cfg_item.get("benchmarkNote"),
                volatilityTier=vol_tier,
                available=False,
                error="历史日线样本不足 20 根，暂无法评估周期高点回撤",
                buyDrawdownThresholdPct=round(buy_thresh, 1),
                targetProfitMinPct=round(p_min, 1),
                targetProfitMaxPct=round(p_max, 1),
                maxToleratedDrawdownPct=round(max_tol_dd, 1),
                holdingReturnPct=holding_ret,
            )

        work = df.copy().reset_index(drop=True)
        work["close"] = work["close"].astype(float)
        closes = work["close"]
        last_close = float(closes.iloc[-1])
        trade_date = str(work["date"].iloc[-1])[:10]

        win_6m = work.tail(min(len(work), 126))
        win_12m = work.tail(min(len(work), 252))

        (
            eff_peak,
            eff_peak_date,
            eff_dd,
            dd_6m,
            dd_12m,
            peak_source_label,
        ) = _select_peak(win_6m, win_12m, last_close, req.peakWindow, buy_thresh)

        try:
            d_last = datetime.strptime(trade_date, "%Y-%m-%d")
            d_peak = datetime.strptime(eff_peak_date, "%Y-%m-%d")
            days_since_peak = max(0, (d_last - d_peak).days)
        except ValueError:
            days_since_peak = None

        dd_abs = max(0.0, -eff_dd)
        upside_to_peak = ((eff_peak - last_close) / last_close * 100.0) if last_close > 0 else 0.0

        trough_win = win_6m if req.peakWindow == "6m" else win_12m
        idx_trough = trough_win["close"].idxmin()
        trough_price = float(trough_win.loc[idx_trough, "close"])
        trough_date = str(trough_win.loc[idx_trough, "date"])[:10]
        rebound = ((last_close - trough_price) / trough_price * 100.0) if trough_price > 0 else 0.0

        min_12m = float(win_12m["close"].min())
        max_12m = float(win_12m["close"].max())
        span_12m = max_12m - min_12m
        range_pos = ((last_close - min_12m) / span_12m * 100.0) if span_12m > 0 else 50.0
        percentile_1y = float((win_12m["close"] <= last_close).mean() * 100.0)

        ma20 = float(closes.rolling(window=min(20, len(closes))).mean().iloc[-1])
        ma60 = float(closes.rolling(window=min(60, len(closes))).mean().iloc[-1])
        ma20_dist = ((last_close - ma20) / ma20 * 100.0) if ma20 > 0 else 0.0
        ma60_dist = ((last_close - ma60) / ma60 * 100.0) if ma60 > 0 else 0.0
        rsi14 = _compute_rsi14(closes)

        rets = closes.pct_change().dropna()
        ann_vol = float(rets.tail(126).std() * math.sqrt(252) * 100.0) if len(rets) >= 5 else 0.0
        if len(closes) >= 6 and float(closes.iloc[-6]) > 0:
            recent_5d = (last_close / float(closes.iloc[-6]) - 1.0) * 100.0
        else:
            recent_5d = 0.0

        xhs_info = sentiment_map.get(str(cfg_item.get("xhsAssetKey") or ""))
        etf_premium = xhs_info.get("etfPremiumPct") if xhs_info else None
        sentiment_note: Optional[str] = None
        if xhs_info:
            if etf_premium is not None and etf_premium >= 5.0:
                sentiment_note = f"{xhs_info.get('etfName') or '场内ETF'} 溢价 +{etf_premium:.1f}%，注意情绪偏热"
            elif xhs_info["score"] >= 75.0:
                sentiment_note = f"破圈热度 {xhs_info['score']:.0f}（情绪升温）"

        # 企稳 vs 飞刀 vs 短期偏热判断
        is_falling_knife = (recent_5d <= -4.5) or (ma20_dist <= -6.0 and rsi14 < 30.0)
        is_short_term_hot = (ma20_dist >= 8.0) or (rsi14 >= 65.0)
        is_weakening_high = (rebound >= p_min) and (
            ma20_dist < -1.5
            or dd_abs >= 7.0
            or rsi14 >= 72.0
            or (etf_premium is not None and etf_premium >= 8.0)
        )

        if dd_abs >= buy_thresh and not is_falling_knife:
            signal: FundSignalLevel = "strong_buy"
            stabilizing_status = "短期偏热 · 等回踩" if is_short_term_hot else "跌幅到位 · 趋势企稳"
        elif dd_abs >= buy_thresh and is_falling_knife:
            signal = "accumulate"
            stabilizing_status = "仍在急跌 · 防接飞刀"
        elif dd_abs >= buy_thresh * 0.75:
            signal = "accumulate"
            stabilizing_status = "接近买点 · 分批观察" if not is_falling_knife else "惯性下探 · 慢速定投"
        elif (rebound >= p_max and is_weakening_high) or (
            rebound >= p_min and range_pos >= 85.0 and rsi14 >= 72.0
        ):
            signal = "exit_warn"
            stabilizing_status = "涨幅兑现 · 高位走弱"
        elif rebound >= p_min and dd_abs < buy_thresh * 0.45:
            signal = "take_profit"
            stabilizing_status = "进入目标止盈带"
        else:
            signal = "hold"
            if ma20_dist >= 0:
                stabilizing_status = "站上20日线 · 中性运行"
            else:
                stabilizing_status = "低于20日线 · 温和震荡"

        dd_progress = _clamp((dd_abs / buy_thresh * 100.0) if buy_thresh > 0 else 0.0, 0.0, 140.0)
        dd_component = _clamp(dd_progress, 0.0, 100.0)
        pct_component = 100.0 - _clamp(percentile_1y, 0.0, 100.0)
        rsi_component = _clamp((75.0 - rsi14) / 45.0 * 100.0, 0.0, 100.0)
        odds_score = round(dd_component * 0.55 + pct_component * 0.25 + rsi_component * 0.20, 1)

        if signal == "strong_buy":
            rationale = (
                f"距{peak_source_label}已回撤 -{dd_abs:.1f}%（达 -{buy_thresh:.0f}% 买点），"
                f"回前高空间 +{upside_to_peak:.1f}%。"
            )
            if is_short_term_hot:
                action_hint = f"长期赔率到位，但短期偏热（MA20 {ma20_dist:+.1f}% · RSI {rsi14:.0f}），建议等回踩分批买"
            else:
                action_hint = "高赔率且企稳：建议按 4:3:3 分批布局"
        elif signal == "accumulate":
            if dd_abs >= buy_thresh:
                rationale = (
                    f"已跌破 -{buy_thresh:.0f}% 买点线（回撤 -{dd_abs:.1f}%），"
                    f"回前高空间 +{upside_to_peak:.1f}%。"
                )
                action_hint = "赔率已到位但仍在急跌，建议周频小额分批，勿接飞刀"
            else:
                rationale = (
                    f"当前回撤 -{dd_abs:.1f}%（买点 -{buy_thresh:.0f}%），"
                    f"回前高空间 +{upside_to_peak:.1f}%。"
                )
                action_hint = "接近目标买点，可先建 20%-30% 底仓观察"
        elif signal == "exit_warn":
            rationale = (
                f"较阶段低点已涨 +{rebound:.1f}%（分位 {percentile_1y:.0f}% · RSI {rsi14:.0f}）。"
            )
            action_hint = "阶段涨幅兑现且高位走弱，建议分批止盈 50% 锁利"
        elif signal == "take_profit":
            rationale = (
                f"较{trough_date}低点已涨 +{rebound:.1f}%，进入 +{p_min:.0f}%~+{p_max:.0f}% 获利区。"
            )
            action_hint = "已进入止盈目标带，盈利仓位可阶梯减仓、勿追高"
        else:
            rationale = (
                f"距{peak_source_label}回撤 -{dd_abs:.1f}%，较底部已涨 +{rebound:.1f}%。"
            )
            action_hint = "处于区间中段，已有仓位持有观望、空仓耐心等待"

        personal_advice = _build_personal_advice(
            holding_ret=holding_ret,
            p_min=p_min,
            p_max=p_max,
            max_tol_dd=max_tol_dd,
            signal=signal,
            dd_abs=dd_abs,
            buy_thresh=buy_thresh,
        )

        sparkline = [round(float(v), 2) for v in closes.tail(45).tolist()]

        return FundTimingItem(
            fundKey=fund_key,
            name=str(cfg_item["name"]),
            category=str(cfg_item["category"]),
            benchmarkSymbol=symbol,
            benchmarkName=str(cfg_item["benchmarkName"]),
            referenceFundCode=cfg_item.get("referenceFundCode"),
            benchmarkNote=cfg_item.get("benchmarkNote"),
            volatilityTier=vol_tier,
            available=True,
            dataSource=data_source,
            tradeDate=trade_date,
            currentPrice=round(last_close, 2),
            effectivePeakPrice=round(eff_peak, 2),
            effectivePeakDate=eff_peak_date,
            daysSincePeak=days_since_peak,
            peakSourceWindow=peak_source_label,
            drawdownFromPeakPct=round(eff_dd, 2),
            drawdown6mPct=round(dd_6m, 2),
            drawdown12mPct=round(dd_12m, 2),
            upsideToPeakPct=round(upside_to_peak, 2),
            troughPrice=round(trough_price, 2),
            troughDate=trough_date,
            reboundFromTroughPct=round(rebound, 2),
            rangePositionPct=round(_clamp(range_pos, 0.0, 100.0), 1),
            percentile1y=round(_clamp(percentile_1y, 0.0, 100.0), 1),
            ma20DistPct=round(ma20_dist, 2),
            ma60DistPct=round(ma60_dist, 2),
            rsi14=rsi14,
            annualVolatilityPct=round(ann_vol, 1),
            recent5dReturnPct=round(recent_5d, 2),
            etfPremiumPct=round(float(etf_premium), 2) if etf_premium is not None else None,
            sentimentNote=sentiment_note,
            buyDrawdownThresholdPct=round(buy_thresh, 1),
            targetProfitMinPct=round(p_min, 1),
            targetProfitMaxPct=round(p_max, 1),
            maxToleratedDrawdownPct=round(max_tol_dd, 1),
            drawdownProgressPct=round(dd_progress, 1),
            oddsScore=odds_score,
            signal=signal,
            signalLabel=SIGNAL_LABELS[signal],
            stabilizingStatus=stabilizing_status,
            actionHint=action_hint,
            rationale=rationale,
            holdingReturnPct=round(holding_ret, 2) if holding_ret is not None else None,
            personalAdvice=personal_advice,
            sparkline=sparkline,
        )

    async def analyze(self, req: FundTimingRequest) -> FundTimingResponse:
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=400)
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = end_dt.strftime("%Y-%m-%d")

        override_map: Dict[str, FundUserOverride] = {
            item.fundKey: item for item in (req.overrides or [])
        }
        sentiment_map = self._get_cached_sentiment_map()

        tasks = [
            asyncio.to_thread(
                self._evaluate_fund,
                cfg_item,
                req,
                override_map.get(str(cfg_item["fundKey"])),
                sentiment_map,
                start_str,
                end_str,
            )
            for cfg_item in FUND_UNIVERSE
        ]
        funds: List[FundTimingItem] = list(await asyncio.gather(*tasks))

        avail = [f for f in funds if f.available]
        strong_buy_cnt = sum(1 for f in avail if f.signal == "strong_buy")
        accumulate_cnt = sum(1 for f in avail if f.signal == "accumulate")
        hold_cnt = sum(1 for f in avail if f.signal == "hold")
        take_profit_cnt = sum(1 for f in avail if f.signal == "take_profit")
        exit_warn_cnt = sum(1 for f in avail if f.signal == "exit_warn")
        buy_cnt = strong_buy_cnt + accumulate_cnt

        hottest_name: Optional[str] = None
        if avail:
            best = max(avail, key=lambda item: item.oddsScore)
            hottest_name = f"{best.name}（赔率分 {best.oddsScore:.0f} · 回撤 {best.drawdownFromPeakPct:.1f}%）"

        if strong_buy_cnt > 0:
            headline = f"{strong_buy_cnt} 只基金触发高赔率买点，可按分批节奏布局"
        elif accumulate_cnt > 0:
            headline = f"{accumulate_cnt} 只基金进入左侧潜伏区，可小额分批逢跌吸筹"
        elif exit_warn_cnt > 0 or take_profit_cnt > 0:
            headline = f"{exit_warn_cnt + take_profit_cnt} 只基金进入止盈/退出观察区，建议锁利防回吐"
        else:
            headline = f"{len(funds)} 只持仓均在温和中性区，按既定仓位持有观望"

        summary = FundTimingSummary(
            totalFunds=len(funds),
            availableCount=len(avail),
            buyCount=buy_cnt,
            strongBuyCount=strong_buy_cnt,
            accumulateCount=accumulate_cnt,
            holdCount=hold_cnt,
            takeProfitCount=take_profit_cnt,
            exitWarnCount=exit_warn_cnt,
            hottestOpportunity=hottest_name,
            headline=headline,
        )

        return FundTimingResponse(
            mode=req.mode,
            peakWindow=req.peakWindow,
            updatedAt=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            summary=summary,
            funds=funds,
        )


fund_timing_engine = FundTimingEngine()
