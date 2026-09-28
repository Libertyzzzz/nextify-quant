from typing import List
from fastapi import APIRouter, HTTPException

from app.schemas.quant import (
    BacktestRequest,
    BacktestResponse,
    QuantStrategy,
    StrategySaveRequest,
    StandardResponse,
)
from app.engine.backtest_engine import backtest_engine

router = APIRouter(prefix="", tags=["量化回测与策略"])

# 内置策略模板
DEFAULT_STRATEGIES: List[QuantStrategy] = [
    QuantStrategy(
        id=1,
        name="均线交叉",
        type="ma-cross",
        description="用短周期均线 (MA10) 突破长周期均线 (MA30) 识别中期趋势切换。",
    ),
    QuantStrategy(
        id=2,
        name="动量突破",
        type="momentum",
        description="捕捉价格突破近期高点 (Donchian通道) 后的延续行情。",
    ),
    QuantStrategy(
        id=3,
        name="RSI 反转",
        type="rsi",
        description="观察相对强弱指数超买超卖区间，寻找均值回归与反转机会。",
    ),
    QuantStrategy(
        id=4,
        name="自定义模型",
        type="custom",
        description="结合均线趋势过滤与动量震荡的多因子自适应量化组合策略。",
    ),
]


@router.get("/strategies", response_model=StandardResponse)
async def get_strategies():
    """获取系统支持的量化策略列表"""
    return StandardResponse(code=200, message="success", data=DEFAULT_STRATEGIES)


@router.post("/backtest/run", response_model=StandardResponse)
async def run_backtest(req: BacktestRequest):
    """
    执行量化策略回测
    计算资产净值曲线、回撤曲线、成交明细流水及绩效摘要
    """
    try:
        result = backtest_engine.run(req)
        return StandardResponse(code=200, message="回测执行成功", data=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"回测计算异常: {str(e)}")


@router.post("/strategy", response_model=StandardResponse)
async def save_strategy(req: StrategySaveRequest):
    """保存/收藏当前策略配置"""
    saved_data = req.model_dump()
    saved_data["id"] = req.id or 1001
    return StandardResponse(code=200, message="策略已保存", data=saved_data)


@router.get("/symbols", response_model=StandardResponse)
async def get_symbols():
    """获取可用标的与周期配置"""
    return StandardResponse(
        code=200,
        message="success",
        data={
            "symbols": ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT"],
            "timeframes": ["15m", "1H", "4H", "1D"],
        },
    )
