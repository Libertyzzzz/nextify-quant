from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query

from app.schemas.quant import (
    BacktestRequest,
    IndexKLineResponse,
    OverviewRange,
    PortfolioBacktestRequest,
    QuantStrategy,
    StrategySaveRequest,
    StandardResponse,
)
from app.schemas.fund_timing import (
    FundTimingRequest,
    PeakWindowMode,
    TimingThresholdMode,
)
from app.engine.backtest_engine import backtest_engine
from app.engine.fund_timing import fund_timing_engine
from app.engine.portfolio_engine import portfolio_engine
from app.services.market_data import MarketDataUnavailableError, market_data_service

router = APIRouter(prefix="", tags=["量化回测与策略"])

DEFAULT_STRATEGIES: List[QuantStrategy] = [
    QuantStrategy(
        id=1,
        name="均线交叉",
        type="ma-cross",
        description="使用短周期均线 (MA10) 上穿/下穿长周期均线 (MA30) 捕捉指数趋势切换。",
    ),
    QuantStrategy(
        id=2,
        name="动量突破",
        type="momentum",
        description="当指数突破前 20 期高点时建仓顺势跟踪，跌破前 20 期低点时止损离场。",
    ),
    QuantStrategy(
        id=3,
        name="RSI 反转",
        type="rsi",
        description="基于 RSI(14) 上穿 32 右侧企稳确认买入，下穿 68 止盈离场。",
    ),
    QuantStrategy(
        id=4,
        name="自定义模型",
        type="custom",
        description="结合 MA12 趋势过滤与 RSI 动量阈值的多因子自适应组合策略。",
    ),
    QuantStrategy(
        id=5,
        name="情绪逆向定投",
        type="sentiment-dca",
        description="结合 CNN 贪婪指数(F&G)与 VIX 恐慌指数动态定投：极度恐惧 2× 加码，极度贪婪分批止盈。",
    ),
]


@router.get("/strategies", response_model=StandardResponse)
async def get_strategies():
    """获取系统支持的量化策略列表"""
    return StandardResponse(code=200, message="success", data=DEFAULT_STRATEGIES)


@router.get("/markets/overview", response_model=StandardResponse)
async def get_markets_overview(
    range: OverviewRange = Query(default="1d", description="视图周期: 1d=分时, 1m=近1月, 1y=近1年"),
    force: bool = Query(default=False, description="是否强制刷新缓存"),
):
    """批量获取核心指数分时/阶段走势看板（A股 + 恒生科技 + 纳指/标普500）"""
    try:
        result = await market_data_service.get_markets_overview(range_type=range, force=force)
        return StandardResponse(code=200, message="success", data=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"市场看板获取异常: {str(e)}")


@router.get("/markets/card/{symbol}", response_model=StandardResponse)
async def get_market_card(
    symbol: str,
    range: OverviewRange = Query(default="1d", description="视图周期: 1d=分时, 1m=近1月, 1y=近1年"),
    force: bool = Query(default=True, description="是否强制刷新该标的缓存"),
):
    """单标的刷新：仅抓取指定资产卡片并原地回填看板缓存"""
    try:
        card, updated_at = await market_data_service.get_market_card(
            symbol=symbol,
            range_type=range,
            force=force,
        )
        return StandardResponse(
            code=200,
            message="success",
            data={"card": card.model_dump(), "updatedAt": updated_at},
        )
    except MarketDataUnavailableError as e:
        return StandardResponse(code=404, message=str(e), data=None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"单标的行情刷新异常: {str(e)}")


@router.get("/kline/{symbol}", response_model=StandardResponse)
async def get_index_kline(
    symbol: str,
    start_date: Optional[str] = Query(default=None, description="起始日期 YYYY-MM-DD"),
    end_date: Optional[str] = Query(default=None, description="结束日期 YYYY-MM-DD"),
    timeframe: str = Query(default="1D", description="周期: 1D, 1W, 1M"),
):
    """获取指定指数的真实历史 K 线与均线数据"""
    end_str = end_date or datetime.now().strftime("%Y-%m-%d")
    start_str = start_date or (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

    try:
        cfg = market_data_service.resolve_config(symbol)
    except MarketDataUnavailableError as e:
        return StandardResponse(
            code=200,
            message=str(e),
            data=IndexKLineResponse(
                symbol=symbol,
                name=symbol,
                market="UNKNOWN",
                available=False,
                error=e.reason,
            ).model_dump(),
        )

    try:
        df, source = market_data_service.get_historical_bars(
            symbol=cfg.symbol,
            timeframe=timeframe,
            start_date=start_str,
            end_date=end_str,
        )
        df = df.copy()
        df["ma5"] = df["close"].rolling(window=5, min_periods=1).mean()
        df["ma20"] = df["close"].rolling(window=20, min_periods=1).mean()

        closes = df["close"].astype(float).tolist()
        running_max = closes[0] if closes else 1.0
        drawdowns: List[float] = []
        for c in closes:
            if c > running_max:
                running_max = c
            drawdowns.append(round((c - running_max) / running_max * 100.0, 2) if running_max > 0 else 0.0)

        payload = IndexKLineResponse(
            symbol=cfg.symbol,
            name=cfg.name,
            market=cfg.market,
            available=True,
            source=source,
            dates=df["date"].tolist(),
            kline=[
                [round(float(r["open"]), 2), round(float(r["close"]), 2), round(float(r["low"]), 2), round(float(r["high"]), 2)]
                for _, r in df.iterrows()
            ],
            volumes=[round(float(v), 2) for v in df["volume"].tolist()],
            ma5=[round(float(v), 2) for v in df["ma5"].tolist()],
            ma20=[round(float(v), 2) for v in df["ma20"].tolist()],
            drawdowns=drawdowns,
        )
        return StandardResponse(code=200, message="success", data=payload.model_dump())
    except MarketDataUnavailableError as e:
        return StandardResponse(
            code=200,
            message=str(e),
            data=IndexKLineResponse(
                symbol=cfg.symbol,
                name=cfg.name,
                market=cfg.market,
                available=False,
                error=e.reason,
            ).model_dump(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"K线数据获取异常: {str(e)}")


@router.post("/backtest/run", response_model=StandardResponse)
async def run_backtest(req: BacktestRequest):
    """执行量化策略回测，返回净值曲线、买入持有基准、回撤曲线、成交明细及绩效摘要"""
    try:
        result = backtest_engine.run(req)
        return StandardResponse(code=200, message="回测执行成功", data=result)
    except MarketDataUnavailableError as e:
        return StandardResponse(code=503, message=e.reason, data=None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"回测计算异常: {str(e)}")


@router.post("/portfolio/backtest", response_model=StandardResponse)
async def run_portfolio_backtest(req: PortfolioBacktestRequest):
    """执行跨市场多资产组合策略回测（动量轮动 / 全天候均衡 / 自定义股债金现）"""
    try:
        result = portfolio_engine.run(req)
        return StandardResponse(code=200, message="组合回测执行成功", data=result.model_dump())
    except MarketDataUnavailableError as e:
        return StandardResponse(code=503, message=e.reason, data=None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"组合回测计算异常: {str(e)}")


@router.post("/strategy", response_model=StandardResponse)
async def save_strategy(req: StrategySaveRequest):
    """保存/收藏当前策略配置"""
    saved_data = req.model_dump()
    saved_data["id"] = req.id or 1001
    return StandardResponse(code=200, message="策略已保存", data=saved_data)


@router.get("/symbols", response_model=StandardResponse)
async def get_symbols():
    """获取可用指数标的清单与周期配置"""
    catalog = market_data_service.get_catalog()
    return StandardResponse(
        code=200,
        message="success",
        data={
            "catalog": [item.model_dump() for item in catalog],
            "symbols": [item.symbol for item in catalog],
            "timeframes": ["1D", "1W", "1M"],
        },
    )


@router.get("/fund-timing/overview", response_model=StandardResponse)
async def get_fund_timing_overview(
    mode: TimingThresholdMode = Query(default="adaptive", description="阈值模式: adaptive=波动率分档, strict=统一严格回撤"),
    peak_window: PeakWindowMode = Query(default="smart_6_12m", description="高点窗口: smart_6_12m / 6m / 12m"),
    strict_dd: float = Query(default=30.0, ge=5.0, le=70.0, description="strict 模式下的统一买入回撤百分比"),
    force: bool = Query(default=False, description="是否强制刷新缓存"),
):
    """获取 8 大场外持仓基金赔率择时与买卖雷达分析"""
    try:
        req = FundTimingRequest(
            mode=mode,
            peakWindow=peak_window,
            strictBuyDrawdownPct=strict_dd,
            force=force,
        )
        result = await fund_timing_engine.analyze(req)
        return StandardResponse(code=200, message="success", data=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"场外基金择时分析异常: {str(e)}")


@router.post("/fund-timing/analyze", response_model=StandardResponse)
async def analyze_fund_timing(req: FundTimingRequest):
    """结合自定义阈值与持仓盈亏分析 8 大场外基金买卖赔率"""
    try:
        result = await fund_timing_engine.analyze(req)
        return StandardResponse(code=200, message="success", data=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"场外基金择时分析异常: {str(e)}")
