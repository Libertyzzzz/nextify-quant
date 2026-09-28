from typing import List, Literal, Optional
from pydantic import BaseModel, Field


StrategyType = Literal['ma-cross', 'momentum', 'rsi', 'custom']
TradeSide = Literal['BUY', 'SELL']


class QuantStrategy(BaseModel):
    id: int
    name: str
    type: StrategyType
    description: str


class BacktestRequest(BaseModel):
    symbol: str = Field(default="BTC-USDT", description="标的代码，如 BTC-USDT, ETH-USDT")
    timeframe: str = Field(default="1D", description="K线周期，如 15m, 1H, 4H, 1D")
    strategyType: StrategyType = Field(default="ma-cross", description="策略类型")
    initialCapital: float = Field(default=100000.0, ge=1000, description="初始本金")
    positionRatio: float = Field(default=35.0, ge=1, le=100, description="单次开仓比例%")
    takeProfit: float = Field(default=12.0, ge=0, description="止盈百分比%")
    stopLoss: float = Field(default=6.0, ge=0, description="止损百分比%")
    startDate: str = Field(default="2025-01-01", description="回测起始日期 YYYY-MM-DD")
    endDate: str = Field(default="2026-06-05", description="回测结束日期 YYYY-MM-DD")


class BacktestSummary(BaseModel):
    totalReturn: float = Field(description="总收益率%")
    annualReturn: float = Field(description="年化收益率%")
    maxDrawdown: float = Field(description="最大回撤%")
    sharpe: float = Field(description="夏普比率")
    winRate: float = Field(description="胜率%")
    trades: int = Field(description="总交易笔数")
    profitFactor: float = Field(description="盈亏比")
    lastRunAt: str = Field(description="最后回测时间")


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
    data: Optional[dict | list | BacktestResponse | QuantStrategy | bool] = None
