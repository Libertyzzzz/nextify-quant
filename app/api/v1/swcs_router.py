from typing import List
from fastapi import APIRouter, HTTPException

from app.schemas.quant import StandardResponse
from app.schemas.swcs import (
    SWCSAllocationPlanRequest,
    SWCSBacktestRequest,
    ScreenRequest,
    MarketOverview,
)
from app.services.akshare_service import akshare_service
from app.engine.erp_allocator import erp_allocator
from app.engine.factor_screener import factor_screener
from app.engine.swcs_engine import swcs_engine
from app.engine.swcs_planner import swcs_planner
import datetime

router = APIRouter(tags=["SWCS 安睡复利系统"])


@router.get("/pool", response_model=StandardResponse)
async def get_candidate_pool():
    """获取预设的 SWCS 候选标的池"""
    return StandardResponse(data=akshare_service.get_candidate_pool())


@router.get("/erp", response_model=StandardResponse)
async def get_current_erp():
    """获取当前 ERP 值及资产配置建议"""
    try:
        csi300 = akshare_service.get_csi300_valuation()
        treasury_yield = akshare_service.get_10y_treasury_yield()
        
        result = erp_allocator.get_full_erp_result(
            csi300_pe=csi300.get("pe", 12.5),
            csi300_pe_percentile=csi300.get("pe_percentile", 40.0),
            treasury_yield=treasury_yield
        )
        return StandardResponse(data=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ERP 计算异常: {str(e)}")


@router.get("/factor/{symbol}", response_model=StandardResponse)
async def get_factor_score(symbol: str):
    """获取单只标的的五因子评分结果"""
    try:
        result = factor_screener.score_stock(symbol)
        return StandardResponse(data=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"因子评分异常: {str(e)}")


@router.post("/screen", response_model=StandardResponse)
async def screen_candidates(req: ScreenRequest):
    """批量筛选标的池，返回按综合评分降序排列的结果"""
    try:
        results = factor_screener.screen_candidates(req.symbols)
        return StandardResponse(data=[r.model_dump() for r in results])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量筛选异常: {str(e)}")


@router.post("/backtest", response_model=StandardResponse)
async def run_swcs_backtest(req: SWCSBacktestRequest):
    """执行 SWCS 完整回测"""
    try:
        result = swcs_engine.run(req)
        return StandardResponse(data=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SWCS 回测异常: {str(e)}")


@router.post("/allocation-plan", response_model=StandardResponse)
async def generate_swcs_allocation_plan(req: SWCSAllocationPlanRequest):
    """根据用户当前股/债/黄金/现金配置与实时宏观信号生成 SWCS 安睡方案"""
    try:
        result = swcs_planner.generate_plan(req)
        return StandardResponse(code=200, message="SWCS 安睡配置方案生成成功", data=result.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SWCS 方案生成异常: {str(e)}")


@router.get("/market-overview", response_model=StandardResponse)
async def get_market_overview():
    """获取全市场估值温度计概览"""
    try:
        csi300 = akshare_service.get_csi300_valuation()
        treasury_yield = akshare_service.get_10y_treasury_yield()
        
        erp = erp_allocator.calculate_erp(
            csi300_pe=csi300.get("pe", 12.5),
            treasury_yield=treasury_yield
        )
        alloc = erp_allocator.get_target_allocation(erp)
        
        pe_pct = csi300.get("pe_percentile", 50.0)
        if pe_pct < 20: temp = "冰点"
        elif pe_pct < 40: temp = "偏冷"
        elif pe_pct < 60: temp = "适中"
        elif pe_pct < 80: temp = "偏热"
        else: temp = "过热"
        
        overview = MarketOverview(
            csi300PE=csi300.get("pe", 12.5),
            csi300PEPercentile=pe_pct,
            csi300PB=csi300.get("pb", 1.3),
            csi300PBPercentile=csi300.get("pb_percentile", 50.0),
            treasuryYield10Y=treasury_yield,
            erp=erp,
            erpSignal=alloc["signal"],
            marketTemp=temp,
            updatedAt=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        return StandardResponse(data=overview.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"市场概览获取异常: {str(e)}")


@router.get("/kline/{symbol}", response_model=StandardResponse)
async def get_asset_kline(symbol: str, start_date: str, end_date: str):
    """获取标的K线、回撤及基准走势（用于抽屉图表）"""
    try:
        df = akshare_service.get_price_by_symbol(symbol, start_date, end_date)
        if df is None or df.empty:
            return StandardResponse(data={})
            
        bench_df = akshare_service.get_price_by_symbol("510300", start_date, end_date)
        
        df = df.sort_values("date").reset_index(drop=True)
        dates = df["date"].tolist()
        
        kline = []
        volumes = []
        drawdowns = []
        
        running_max = float(df.iloc[0]["close"])
        
        for _, row in df.iterrows():
            c = float(row["close"])
            # ECharts: [open, close, lowest, highest]
            kline.append([float(row["open"]), c, float(row["low"]), float(row["high"])])
            volumes.append(float(row["volume"]))
            
            if c > running_max:
                running_max = c
            dd = (c - running_max) / running_max * 100 if running_max > 0 else 0
            drawdowns.append(dd)
            
        bench_pct = []
        if bench_df is not None and not bench_df.empty:
            bench_df = bench_df.set_index("date")
            first_bench_close = None
            for d in dates:
                if d in bench_df.index:
                    first_bench_close = float(bench_df.loc[d]["close"])
                    break
            
            for d in dates:
                if d in bench_df.index and first_bench_close:
                    bc = float(bench_df.loc[d]["close"])
                    bench_pct.append((bc - first_bench_close) / first_bench_close * 100)
                else:
                    bench_pct.append(bench_pct[-1] if bench_pct else 0)
        else:
            bench_pct = [0] * len(dates)
            
        return StandardResponse(data={
            "dates": dates,
            "kline": kline,
            "volumes": volumes,
            "benchPct": bench_pct,
            "drawdowns": drawdowns
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"K线数据获取异常: {str(e)}")
