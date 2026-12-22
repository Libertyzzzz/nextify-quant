from typing import List, Literal, Optional
from pydantic import BaseModel, Field

XhsAssetKey = Literal["ALL", "US", "GOLD", "CRYPTO", "CN", "HK"]
XhsTrackedAssetKey = Literal["US", "GOLD", "CRYPTO", "CN", "HK"]
XhsZone = Literal["冰点冷清", "理性温和", "破圈升温", "擦鞋童警报"]
XhsPolarity = Literal["euphoria", "neutral", "panic"]


class XhsAssetHeat(BaseModel):
    assetKey: XhsTrackedAssetKey
    name: str
    symbol: str
    score: float
    zone: XhsZone
    etfCode: Optional[str] = None
    etfName: Optional[str] = None
    etfPremiumPct: Optional[float] = None
    momentumStretchPct: Optional[float] = None
    hotSearchHits: int = 0
    drivers: List[str] = Field(default_factory=list)
    available: bool = True


class XhsDimensionBreakdown(BaseModel):
    key: Literal["etf_premium", "social_buzz", "market_stretch", "global_sentiment"]
    label: str
    score: float
    weight: float
    detail: str
    source: str


class XhsHotTopic(BaseModel):
    platform: Literal[
        "微博热搜",
        "百度热搜",
        "头条热榜",
        "Google US",
        "Google 财经",
        "Hacker News",
        "CoinGecko",
        "App Store US",
        "App Store CN",
        "ApeWisdom",
        "Wikipedia",
    ]
    title: str
    matchedAsset: str
    rank: int
    polarity: XhsPolarity = "neutral"
    region: Literal["CN", "GLOBAL"] = "CN"


class XhsCheckinItem(BaseModel):
    id: int
    createdAt: str
    dateKey: str
    assetKey: XhsAssetKey
    assetLabel: str
    heatLevel: int
    score: float
    observation: str
    tags: List[str] = Field(default_factory=list)
    objectiveScoreAtTime: Optional[float] = None


class XhsCheckinCreateRequest(BaseModel):
    assetKey: XhsAssetKey = "ALL"
    heatLevel: int = Field(..., ge=1, le=5, description="主观破圈体感热度: 1=冰点割肉 ~ 5=跨界刷屏")
    observation: str = Field(..., min_length=2, max_length=280, description="一句话观察笔记")
    tags: List[str] = Field(default_factory=list, max_length=5)


class XhsHistoryPoint(BaseModel):
    date: str
    objectiveScore: float
    compositeScore: float
    etfPremiumAvg: Optional[float] = None
    cryptoFng: Optional[float] = None
    cnnFng: Optional[float] = None
    checkinScore: Optional[float] = None
    checkinNote: Optional[str] = None


class XhsOverviewResponse(BaseModel):
    compositeScore: float
    objectiveScore: float
    subjectiveScore: Optional[float] = None
    subjectiveWeight: float = 0.0
    zone: XhsZone
    contrarianAction: str
    swcsHint: str
    dimensions: List[XhsDimensionBreakdown] = Field(default_factory=list)
    assets: List[XhsAssetHeat] = Field(default_factory=list)
    hotTopics: List[XhsHotTopic] = Field(default_factory=list)
    history: List[XhsHistoryPoint] = Field(default_factory=list)
    checkins: List[XhsCheckinItem] = Field(default_factory=list)
    updatedAt: str
    sources: List[str] = Field(default_factory=list)
