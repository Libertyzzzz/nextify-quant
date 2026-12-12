from typing import List, Literal, Optional
from pydantic import BaseModel, Field

TimingThresholdMode = Literal["adaptive", "strict"]
PeakWindowMode = Literal["smart_6_12m", "6m", "12m"]
FundSignalLevel = Literal["strong_buy", "accumulate", "hold", "take_profit", "exit_warn"]
VolatilityTier = Literal["high", "medium", "low"]


class FundUserOverride(BaseModel):
    fundKey: str
    buyDrawdownPct: Optional[float] = Field(default=None, ge=3.0, le=70.0)
    targetProfitMinPct: Optional[float] = Field(default=None, ge=5.0, le=200.0)
    targetProfitMaxPct: Optional[float] = Field(default=None, ge=10.0, le=300.0)
    maxToleratedDrawdownPct: Optional[float] = Field(default=None, ge=5.0, le=80.0)
    holdingReturnPct: Optional[float] = Field(default=None, ge=-95.0, le=500.0)


class FundTimingRequest(BaseModel):
    mode: TimingThresholdMode = "adaptive"
    peakWindow: PeakWindowMode = "smart_6_12m"
    strictBuyDrawdownPct: float = Field(default=30.0, ge=5.0, le=70.0)
    targetProfitMinPct: float = Field(default=30.0, ge=5.0, le=200.0)
    targetProfitMaxPct: float = Field(default=50.0, ge=10.0, le=300.0)
    maxToleratedDrawdownPct: float = Field(default=30.0, ge=5.0, le=80.0)
    overrides: List[FundUserOverride] = Field(default_factory=list)
    force: bool = False


class FundTimingItem(BaseModel):
    fundKey: str
    name: str
    category: str
    benchmarkSymbol: str
    benchmarkName: str
    referenceFundCode: Optional[str] = None
    benchmarkNote: Optional[str] = None
    volatilityTier: VolatilityTier
    available: bool = True
    error: Optional[str] = None
    dataSource: Optional[str] = None
    tradeDate: Optional[str] = None

    currentPrice: Optional[float] = None
    effectivePeakPrice: Optional[float] = None
    effectivePeakDate: Optional[str] = None
    daysSincePeak: Optional[int] = None
    peakSourceWindow: str = "近12月高点"
    drawdownFromPeakPct: float = 0.0
    drawdown6mPct: float = 0.0
    drawdown12mPct: float = 0.0
    upsideToPeakPct: float = 0.0
    troughPrice: Optional[float] = None
    troughDate: Optional[str] = None
    reboundFromTroughPct: float = 0.0
    rangePositionPct: float = 50.0
    percentile1y: float = 50.0
    ma20DistPct: float = 0.0
    ma60DistPct: float = 0.0
    rsi14: float = 50.0
    annualVolatilityPct: float = 0.0
    recent5dReturnPct: float = 0.0
    etfPremiumPct: Optional[float] = None
    sentimentNote: Optional[str] = None

    buyDrawdownThresholdPct: float = 30.0
    targetProfitMinPct: float = 30.0
    targetProfitMaxPct: float = 50.0
    maxToleratedDrawdownPct: float = 30.0
    drawdownProgressPct: float = 0.0
    oddsScore: float = 50.0
    signal: FundSignalLevel = "hold"
    signalLabel: str = "中性观望"
    stabilizingStatus: str = "趋势平稳"
    actionHint: str = ""
    rationale: str = ""
    holdingReturnPct: Optional[float] = None
    personalAdvice: Optional[str] = None
    suggestedMaxPositionPct: float = 10.0
    monthlyCvar95Pct: float = 0.0
    sparkline: List[float] = Field(default_factory=list)


class PolicyHeadline(BaseModel):
    title: str
    source: str
    time: str = ""


class OpportunityItem(BaseModel):
    fundKey: str
    name: str
    category: str
    benchmarkSymbol: str
    benchmarkName: str
    referenceHint: str = ""
    volatilityTier: VolatilityTier
    available: bool = True
    currentPrice: Optional[float] = None
    drawdownFromPeakPct: float = 0.0
    upsideToPeakPct: float = 0.0
    reboundFromTroughPct: float = 0.0
    buyDrawdownThresholdPct: float = 30.0
    peakSourceWindow: str = "近12月高点"
    ma20DistPct: float = 0.0
    rsi14: float = 50.0
    percentile1y: float = 50.0
    oddsScore: float = 50.0
    opportunityScore: float = 50.0
    suggestedMaxPositionPct: float = 10.0
    monthlyCvar95Pct: float = 0.0
    signal: FundSignalLevel = "hold"
    signalLabel: str = "中性观望"
    stabilizingStatus: str = "趋势平稳"
    actionHint: str = ""
    policyTone: Literal["bullish", "neutral", "cautious"] = "neutral"
    policyTag: str = "暂无强政策催化"
    policyHeadlines: List[PolicyHeadline] = Field(default_factory=list)
    aiReason: Optional[str] = None
    sparkline: List[float] = Field(default_factory=list)


class OpportunityRadarPayload(BaseModel):
    topPicks: List[OpportunityItem] = Field(default_factory=list)
    allCandidates: List[OpportunityItem] = Field(default_factory=list)
    qualifiedCount: int = 0
    newsCount: int = 0
    newsSources: List[str] = Field(default_factory=list)
    aiEnhanced: bool = False
    emptyHint: Optional[str] = None
    updatedAt: str = ""


class FundTimingSummary(BaseModel):
    totalFunds: int
    availableCount: int
    buyCount: int
    strongBuyCount: int
    accumulateCount: int
    holdCount: int
    takeProfitCount: int
    exitWarnCount: int
    hottestOpportunity: Optional[str] = None
    headline: str


class FundTimingResponse(BaseModel):
    mode: TimingThresholdMode
    peakWindow: PeakWindowMode
    updatedAt: str
    summary: FundTimingSummary
    funds: List[FundTimingItem]
    opportunityRadar: Optional[OpportunityRadarPayload] = None
