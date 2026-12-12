from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


StrategyType = Literal['ma-cross', 'momentum', 'rsi', 'sentiment-dca', 'custom']
ExecutionMode = Literal['next_open', 'close']
PortfolioStrategyType = Literal['momentum-rotation', 'all-weather', 'custom-allocation']
TradeSide = Literal['BUY', 'SELL']
MarketCode = Literal['CN', 'HK', 'US', 'VN', 'GLOBAL', 'GOLD', 'CRYPTO', 'MACRO']
OverviewRange = Literal['1d', '1m', '1y']
AuditStatus = Literal['significant', 'moderate', 'weak']


def _default_start_date() -> str:
    return (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")


def _default_end_date() -> str:
    return datetime.now().strftime("%Y-%m-%d")


class QuantStrategy(BaseModel):
    id: int
    name: str
    type: StrategyType
    description: str


class IndexCatalogItem(BaseModel):
    symbol: str
    name: str
    market: MarketCode
    featured: bool = False
    currency: str = "CNY"
    unit: Optional[str] = None
    sessionLabels: List[str] = Field(default_factory=list)


class IndexSparkPoint(BaseModel):
    time: str
    price: float
    avg: Optional[float] = None


class IndexCardSnapshot(BaseModel):
    symbol: str
    name: str
    market: MarketCode
    available: bool
    error: Optional[str] = None
    source: Optional[str] = None
    tradeDate: Optional[str] = None
    price: Optional[float] = None
    prevClose: Optional[float] = None
    change: Optional[float] = None
    changePct: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    amplitude: Optional[float] = None
    unit: Optional[str] = None
    statusLabel: Optional[str] = None
    fixedRange: Optional[List[float]] = None
    sessionLabels: List[str] = Field(default_factory=list)
    points: List[IndexSparkPoint] = Field(default_factory=list)


class MarketOverviewResponse(BaseModel):
    range: OverviewRange
    updatedAt: str
    indices: List[IndexCardSnapshot]
    unavailableSymbols: List[str] = Field(default_factory=list)


class IndexKLineResponse(BaseModel):
    symbol: str
    name: str
    market: str
    available: bool
    error: Optional[str] = None
    source: Optional[str] = None
    dates: List[str] = Field(default_factory=list)
    kline: List[List[float]] = Field(default_factory=list)
    volumes: List[float] = Field(default_factory=list)
    ma5: List[Optional[float]] = Field(default_factory=list)
    ma20: List[Optional[float]] = Field(default_factory=list)
    drawdowns: List[float] = Field(default_factory=list)


class BacktestRequest(BaseModel):
    symbol: str = Field(default="SH000300", description="标的代码，如 SH000300, HSTECH, IXIC, SPX")
    timeframe: str = Field(default="1D", description="K线周期，如 1D, 1W, 1M")
    strategyType: StrategyType = Field(default="ma-cross", description="策略类型")
    initialCapital: float = Field(default=100000.0, ge=1000, description="初始本金")
    positionRatio: float = Field(default=95.0, ge=1, le=100, description="单次开仓比例%")
    takeProfit: float = Field(default=0.0, ge=0, description="止盈百分比%，0 表示不封顶")
    stopLoss: float = Field(default=8.0, ge=0, description="止损百分比%，0 表示关闭")
    trailingStop: float = Field(default=10.0, ge=0, le=90, description="移动止损百分比%，0 表示关闭")
    feeRate: float = Field(default=0.05, ge=0, le=2.0, description="单边手续费与滑点合计%")
    executionMode: ExecutionMode = Field(default="next_open", description="成交方式: next_open=次日开盘, close=当日收盘")
    dcaIntervalDays: int = Field(default=10, ge=1, le=90, description="情绪逆向定投间隔(交易日)")
    startDate: str = Field(default_factory=_default_start_date, description="回测起始日期 YYYY-MM-DD")
    endDate: str = Field(default_factory=_default_end_date, description="回测结束日期 YYYY-MM-DD")


class BacktestSummary(BaseModel):
    totalReturn: float = Field(description="总收益率%")
    annualReturn: float = Field(description="年化收益率%")
    maxDrawdown: float = Field(description="最大回撤%")
    sharpe: float = Field(description="夏普比率")
    calmar: float = Field(default=0.0, description="卡玛比率")
    winRate: float = Field(description="胜率%")
    trades: int = Field(description="总交易笔数")
    profitFactor: float = Field(description="盈亏比")
    totalFees: float = Field(default=0.0, description="累计手续费与滑点")
    lastRunAt: str = Field(description="最后回测时间")
    benchmarkReturn: float = Field(default=0.0, description="基准买持收益率%")
    excessReturn: float = Field(default=0.0, description="超额收益率%")
    symbolName: str = Field(default="", description="标的名称")
    market: str = Field(default="", description="所属市场")
    dataSource: str = Field(default="", description="行情数据源")
    actualStartDate: str = Field(default="", description="实际数据起始日期")
    actualEndDate: str = Field(default="", description="实际数据结束日期")
    strategyNote: str = Field(default="", description="策略执行说明")
    sharpeTStat: float = Field(default=0.0, description="夏普 t 检验值")
    probabilisticSharpePct: float = Field(default=50.0, description="概率夏普比率 PSR%")
    cvar95Pct: float = Field(default=0.0, description="95% 历史日均尾部亏损 CVaR%")
    auditStatus: AuditStatus = Field(default="moderate", description="统计显著性评级")
    auditLabel: str = Field(default="中等可信", description="统计显著性标签")


class CurvePoint(BaseModel):
    date: str
    value: float


class TradeRecord(BaseModel):
    id: int
    time: str
    side: TradeSide
    symbol: str
    price: float
    quantity: float
    pnl: float
    note: str


class BacktestResponse(BaseModel):
    summary: BacktestSummary
    equityCurve: List[CurvePoint]
    drawdownCurve: List[CurvePoint]
    benchmarkCurve: List[CurvePoint] = Field(default_factory=list)
    trades: List[TradeRecord]


class StrategySaveRequest(BaseModel):
    id: Optional[int] = None
    name: Optional[str] = None
    symbol: str
    timeframe: str
    strategyType: StrategyType
    initialCapital: float
    positionRatio: float
    takeProfit: float
    stopLoss: float
    trailingStop: float = 0.0
    feeRate: float = 0.05
    executionMode: ExecutionMode = "next_open"
    dcaIntervalDays: int = 10
    startDate: str
    endDate: str


class PortfolioBacktestRequest(BaseModel):
    strategyType: PortfolioStrategyType = Field(default="momentum-rotation", description="组合策略类型")
    symbols: List[str] = Field(
        default_factory=lambda: ["SH000300", "SH000688", "HSTECH", "NDX", "SPX", "XAUUSD"],
        description="组合标的池代码列表",
    )
    initialCapital: float = Field(default=100000.0, ge=1000, description="初始资金")
    startDate: str = Field(default=_default_start_date, description="回测起始日期 YYYY-MM-DD")
    endDate: str = Field(default=_default_end_date, description="回测结束日期 YYYY-MM-DD")
    rebalanceDays: int = Field(default=20, ge=0, le=250, description="调仓周期(交易日)，0 表示建仓后不再平衡")
    lookbackDays: int = Field(default=40, ge=10, le=180, description="动量/波动率回看窗口(交易日)")
    topN: int = Field(default=2, ge=1, le=6, description="动量轮动最大持仓资产数量")
    trendFilterMa: int = Field(default=60, ge=0, le=200, description="趋势过滤均线周期，0 表示关闭")
    cashYieldPct: float = Field(default=2.0, ge=0, le=10.0, description="现金/货币底仓年化收益率%")
    defensiveRatio: float = Field(default=25.0, ge=0, le=70.0, description="全天候防御债/现金比例%")
    stockRatio: float = Field(default=45.0, ge=0, le=100.0, description="自定义配置-股票比例%")
    bondRatio: float = Field(default=25.0, ge=0, le=100.0, description="自定义配置-债券比例%")
    goldRatio: float = Field(default=15.0, ge=0, le=100.0, description="自定义配置-黄金比例%")
    cashRatio: float = Field(default=15.0, ge=0, le=100.0, description="自定义配置-现金比例%")
    bondYieldPct: float = Field(default=3.5, ge=0, le=12.0, description="债券端参考年化收益率%(US10Y缺失时兜底)")
    feeRate: float = Field(default=0.05, ge=0, le=2.0, description="单边手续费与滑点%")
    benchmarkSymbol: str = Field(default="SH000300", description="对比基准标的")


class PortfolioSummary(BaseModel):
    strategyType: PortfolioStrategyType
    strategyName: str
    totalReturn: float
    annualReturn: float
    benchmarkReturn: float
    benchmarkName: str
    excessReturn: float
    maxDrawdown: float
    sharpe: float
    calmar: float
    annualVolatility: float
    totalRebalances: int
    totalFees: float
    avgCashRatio: float
    actualStartDate: str
    actualEndDate: str
    lastRunAt: str
    strategyNote: str = ""
    sharpeTStat: float = 0.0
    probabilisticSharpePct: float = 50.0
    cvar95Pct: float = 0.0
    auditStatus: AuditStatus = "moderate"
    auditLabel: str = "中等可信"


class PortfolioHoldingItem(BaseModel):
    symbol: str
    name: str
    market: str
    weight: float
    momentumPct: Optional[float] = None
    volatilityPct: Optional[float] = None
    aboveTrend: Optional[bool] = None
    price: Optional[float] = None
    signal: str = ""


class PortfolioWeightSnapshot(BaseModel):
    date: str
    weights: Dict[str, float]


class PortfolioTradeRecord(BaseModel):
    id: int
    date: str
    side: TradeSide
    symbol: str
    name: str
    price: float
    amount: float
    targetWeight: float
    note: str


class PortfolioBacktestResponse(BaseModel):
    summary: PortfolioSummary
    equityCurve: List[CurvePoint]
    benchmarkCurve: List[CurvePoint]
    drawdownCurve: List[CurvePoint]
    weightsHistory: List[PortfolioWeightSnapshot]
    currentHoldings: List[PortfolioHoldingItem]
    assetNames: Dict[str, str]
    trades: List[PortfolioTradeRecord]


class StandardResponse(BaseModel):
    code: int = 200
    message: str = "success"
    data: Optional[Any] = None
