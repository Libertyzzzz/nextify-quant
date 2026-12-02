"""
SWCS 安睡复利系统 — Pydantic 数据模型层
"""
from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.quant import CurvePoint


# ════════════════════════════════════════════════
# 基础枚举与常量
# ════════════════════════════════════════════════

RebalanceFreq = Literal["monthly", "quarterly"]
DrawdownLevel = Literal["NORMAL", "PAUSE", "REDUCE", "DEFENSE"]
GuardrailType = Literal["position_limit", "sector_limit", "cooldown", "drawdown_sop"]
GuardrailSeverity = Literal["info", "warning", "critical"]
Recommendation = Literal["强烈推荐", "推荐", "观望", "回避"]


# ════════════════════════════════════════════════
# 候选池
# ════════════════════════════════════════════════

class PoolItem(BaseModel):
    symbol: str
    name: str
    market: Literal["SH", "SZ", "HK"]


class CandidatePool(BaseModel):
    coreStocks: List[PoolItem]
    etfPool: List[PoolItem]


# ════════════════════════════════════════════════
# ERP 与资产配置
# ════════════════════════════════════════════════

class ERPResult(BaseModel):
    erp: float = Field(description="股权风险溢价 %")
    earningsYield: float = Field(description="沪深300盈利收益率 (1/PE) %")
    treasuryYield: float = Field(description="10年期国债收益率 %")
    csi300PE: float = Field(description="沪深300市盈率")
    csi300PEPercentile: float = Field(description="沪深300 PE 历史分位 %")
    targetAllocation: dict = Field(description="建议配置: {stock, bond, cash}")
    signal: str = Field(description="配置信号: 积极增配/标准配置/谨慎配置/防御配置/极度防御")


class AllocationSnapshot(BaseModel):
    date: str
    erp: float
    stockRatio: float
    bondRatio: float
    cashRatio: float
    action: str = Field(description="维持/增配股票/减配股票/转向防御 等")


# ════════════════════════════════════════════════
# 多因子选股
# ════════════════════════════════════════════════

class FactorDetail(BaseModel):
    """单因子的原始值与描述"""
    rawValue: Optional[float] = None
    description: str = ""


class FactorScoreResult(BaseModel):
    symbol: str
    name: str
    market: str = "SH"
    totalScore: float = Field(ge=0, le=100, description="综合评分 0-100")
    roeScore: float = Field(ge=0, le=100, description="ROE 稳定性得分")
    fcfScore: float = Field(ge=0, le=100, description="自由现金流质量得分")
    valuationScore: float = Field(ge=0, le=100, description="估值分位得分")
    dividendScore: float = Field(ge=0, le=100, description="股息率得分")
    pegScore: float = Field(ge=0, le=100, description="PEG 得分")
    recommendation: Recommendation = "观望"
    details: dict = Field(default_factory=dict, description="各因子原始值详情")


class ScreenRequest(BaseModel):
    symbols: List[str] = Field(description="待筛选股票代码列表")


# ════════════════════════════════════════════════
# 行为护栏
# ════════════════════════════════════════════════

class GuardrailEvent(BaseModel):
    date: str
    type: GuardrailType
    level: GuardrailSeverity
    message: str
    action: str = Field(description="系统采取的操作")


class GuardrailStatus(BaseModel):
    positionOk: bool = True
    sectorOk: bool = True
    cooldownCount: int = 0
    drawdownLevel: DrawdownLevel = "NORMAL"
    currentDrawdown: float = 0.0
    events: List[GuardrailEvent] = Field(default_factory=list)


class DrawdownAction(BaseModel):
    level: DrawdownLevel
    stockTarget: float = Field(description="股票目标仓位 %")
    bondTarget: float = Field(description="债券目标仓位 %")
    cashTarget: float = Field(description="现金目标仓位 %")
    message: str


# ════════════════════════════════════════════════
# SWCS 回测请求 & 响应
# ════════════════════════════════════════════════

class SWCSBacktestRequest(BaseModel):
    initialCapital: float = Field(default=1_000_000, ge=10_000, description="初始资金")
    startDate: str = Field(default="2020-01-01", description="回测起始 YYYY-MM-DD")
    endDate: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"), description="回测结束 YYYY-MM-DD")
    rebalanceFreq: RebalanceFreq = Field(default="monthly", description="再平衡频率")
    stockPool: List[str] = Field(
        default=["600900", "601088", "600519", "600941"],
        description="股票候选池代码"
    )
    etfPool: List[str] = Field(
        default=["512890", "513910", "510030", "511010"],
        description="ETF 候选池代码"
    )
    hkPool: List[str] = Field(
        default=["00700"],
        description="港股候选池代码"
    )
    maxSinglePosition: float = Field(default=8.0, ge=1, le=30, description="单票仓位上限 %")
    maxSectorPosition: float = Field(default=15.0, ge=5, le=50, description="单行业仓位上限 %")
    cooldownDays: int = Field(default=30, ge=0, le=180, description="冷静期天数")


class SWCSTradeRecord(BaseModel):
    id: int
    date: str
    action: str = Field(description="买入/卖出/再平衡/防御减仓")
    symbol: str
    name: str
    price: float
    amount: float = Field(description="交易金额")
    shares: float = Field(description="交易股数")
    reason: str = Field(description="触发原因")


class SWCSSummary(BaseModel):
    totalReturn: float = Field(description="总收益率 %")
    annualReturn: float = Field(description="年化收益率 (CAGR) %")
    maxDrawdown: float = Field(description="最大回撤 %")
    sharpe: float = Field(description="夏普比率")
    calmar: float = Field(description="Calmar 比率")
    winRate: float = Field(description="月度胜率 %")
    currentERP: float = Field(description="最新 ERP 值 %")
    currentAllocation: dict = Field(description="最新配置比例")
    vsCsi300: float = Field(description="相对沪深300超额收益 %")
    totalRebalances: int = Field(description="总再平衡次数")
    guardrailTriggers: int = Field(description="护栏触发次数")
    lastRunAt: str


class SWCSBacktestResponse(BaseModel):
    summary: SWCSSummary
    equityCurve: List[CurvePoint]
    drawdownCurve: List[CurvePoint]
    benchmarkCurve: List[CurvePoint] = Field(description="沪深300基准曲线")
    allocationHistory: List[AllocationSnapshot]
    factorScores: List[FactorScoreResult]
    trades: List[SWCSTradeRecord]
    guardrailEvents: List[GuardrailEvent]


# ════════════════════════════════════════════════
# 市场概览 (温度计)
# ════════════════════════════════════════════════

class MarketOverview(BaseModel):
    csi300PE: float
    csi300PEPercentile: float
    csi300PB: float
    csi300PBPercentile: float
    treasuryYield10Y: float
    erp: float
    erpSignal: str
    marketTemp: str = Field(description="市场温度: 冰点/偏冷/适中/偏热/过热")
    updatedAt: str
