import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app.core.config import settings
from app.api.v1.router import router as quant_router
from app.api.v1.swcs_router import router as swcs_router
from app.api.v1.xhs_router import router as xhs_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="回测计算与指标观察",
    docs_url="/docs",
    redoc_url="/redoc",
)

# 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册量化 API 路由（同时支持 /api/quant 和 /quant 前缀，完美适配直连与 Nginx 反代）
app.include_router(quant_router, prefix="/api/quant")
app.include_router(quant_router, prefix="/quant")

# 注册 SWCS 路由
app.include_router(swcs_router, prefix="/api/quant/swcs")
app.include_router(swcs_router, prefix="/quant/swcs")

# 注册小红书破圈情绪指数路由
app.include_router(xhs_router, prefix="/api/quant/xhs-index")
app.include_router(xhs_router, prefix="/quant/xhs-index")


@app.get("/")
async def root():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
    }


@app.get("/health")
async def health_check():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=os.getenv("UVICORN_RELOAD", "false").lower() == "true")
