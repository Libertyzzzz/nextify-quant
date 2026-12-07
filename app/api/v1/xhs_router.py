from fastapi import APIRouter, HTTPException, Query

from app.schemas.quant import StandardResponse
from app.schemas.xhs_index import XhsCheckinCreateRequest
from app.services.xhs_sentiment import xhs_sentiment_service

router = APIRouter(tags=["小红书指数 · 散户破圈情绪雷达"])


@router.get("/overview", response_model=StandardResponse)
async def get_xhs_overview(
    force: bool = Query(default=False, description="是否强制刷新实时因子缓存"),
):
    """获取付鹏「小红书指数 · 散户破圈情绪雷达」综合看板与近 45 日轨迹"""
    try:
        data = await xhs_sentiment_service.get_overview(force=force)
        return StandardResponse(code=200, message="success", data=data.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"小红书破圈指数计算异常: {str(e)}")


@router.get("/checkins", response_model=StandardResponse)
async def list_xhs_checkins(
    limit: int = Query(default=20, ge=1, le=100, description="返回打卡记录条数"),
):
    """获取主观「小红书风向标」打卡记录"""
    try:
        items = xhs_sentiment_service.list_checkins(limit=limit)
        return StandardResponse(code=200, message="success", data=[i.model_dump() for i in items])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"打卡记录读取异常: {str(e)}")


@router.post("/checkins", response_model=StandardResponse)
async def create_xhs_checkin(req: XhsCheckinCreateRequest):
    """新增一条主观「小红书风向标」观察打卡，自动绑定当下客观分并刷新综合指数"""
    try:
        cached = xhs_sentiment_service._overview_cache.get("overview")
        current_obj = cached.objectiveScore if cached is not None else None
        if current_obj is None:
            try:
                ov = await xhs_sentiment_service.get_overview(force=False)
                current_obj = ov.objectiveScore
            except Exception:
                current_obj = None
        item = xhs_sentiment_service.create_checkin(req, objective_score=current_obj)
        return StandardResponse(code=200, message="风向标打卡已记录", data=item.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"打卡保存异常: {str(e)}")


@router.delete("/checkins/{checkin_id}", response_model=StandardResponse)
async def delete_xhs_checkin(checkin_id: int):
    """删除指定主观风向标打卡"""
    try:
        deleted = xhs_sentiment_service.delete_checkin(checkin_id)
        if not deleted:
            return StandardResponse(code=404, message="打卡记录不存在", data=False)
        return StandardResponse(code=200, message="已删除打卡记录", data=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"打卡删除异常: {str(e)}")
