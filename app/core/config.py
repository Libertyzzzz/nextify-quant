from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PROJECT_NAME: str = "Nextify Quant Service"
    VERSION: str = "2.0.0"
    API_V1_STR: str = "/api/quant"
    
    # 允许的跨域来源
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8080",
        "https://nextifyos.com",
        "https://www.nextifyos.com",
        "http://nextifyos.com",
        "https://nextify.cn",
        "http://nextify.cn",
    ]
    
    # 服务监听配置
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # 行情数据配置
    DEFAULT_SYMBOL: str = "SH000300"
    DEFAULT_TIMEFRAME: str = "1D"

    # Cloudflare 海外趋势中转 Worker (pulse.nextify.cn)
    GLOBAL_PULSE_URL: str = "https://pulse.nextify.cn"
    GLOBAL_PULSE_TOKEN: str = ""

    # 可选 Gemini 政策一句话提炼（通过用户反代 Worker，无 Key 时自动降级规则标签）
    GEMINI_API_URL: str = "https://gemini.nextify.cn"
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    class Config:
        case_sensitive = True


settings = Settings()
