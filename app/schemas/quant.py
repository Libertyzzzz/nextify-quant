from datetime import datetime, timedelta
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field


StrategyType = Literal['ma-cross', 'momentum', 'rsi', 'custom']
TradeSide = Literal['BUY', 'SELL']
MarketCode = Literal['CN', 'HK', 'US', 'GOLD', 'MACRO']
OverviewRange = Literal['1d', '1m', '1y']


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
    positionRatio: float = Field(default=50.0, ge=1, le=100, description="单次开仓比例%")
    takeProfit: float = Field(default=15.0, ge=0, description="止盈百分比%")
    stopLoss: float = Field(default=8.0, ge=0, description="止损百分比%")
    startDate: str = Field(default_factory=_default_start_date, description="回测起始日期 YYYY-MM-DD")
    endDate: str = Field(default_factory=_default_end_date, description="回测结束日期 YYYY-MM-DD")


class BacktestSummary(BaseModel):
    totalReturn: float = Field(description="总收益率%")
    annualReturn: float = Field(description="年化收益率%")
    maxDrawdown: float = Field(description="最大回撤%")
    sharpe: float = Field(description="夏普比率")
    winRate: float = Field(description="胜率%")
    trades: int = Field(description="总交易笔数")
    profitFactor: float = Field(description="盈亏比")
    lastRunAt: str = Field(description="最后回测时间")
    benchmarkReturn: float = Field(default=0.0, description="基准买持收益率%")
    excessReturn: float = Field(default=0.0, description="超额收益率%")
    symbolName: str = Field(default="", description="标的名称")
    market: str = Field(default="", description="所属市场")
    dataSource: str = Field(default="", description="行情数据源")
    actualStartDate: str = Field(default="", description="实际数据起始日期")
    actualEndDate: str = Field(default="", description="实际数据结束日期")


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
    startDate: str
    endDate: str


class StandardResponse(BaseModel):
    code: int = 200
    message: str = "success"
    data: Optional[Any] = None
