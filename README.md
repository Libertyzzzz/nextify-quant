# Nextify Quant Service (量化实验室 Python 后端)

Nextify 量化实验室专用的高性能微服务后端，基于 **FastAPI + Pandas + NumPy + CCXT** 构建。

专为配合前端 `QuantLabPage.vue` 界面设计，提供策略模板拉取、技术指标计算、动态资产净值与回撤模拟、逐笔成交回测及绩效评估。

---

## 一、目录结构

```text
nextify-quant/
├── app/
│   ├── api/
│   │   └── v1/
│   │       └── router.py           # 量化 API 路由定义 (/api/quant/...)
│   ├── core/
│   │   └── config.py           # 环境变量与服务配置 (CORS, 端口等)
│   ├── engine/
│   │   ├── backtest_engine.py  # 策略回测撮合与风控模拟引擎
│   │   └── indicators.py       # 技术指标计算库 (SMA, EMA, RSI, 回撤)
│   ├── schemas/
│   │   └── quant.py            # Pydantic 数据模型 (100% 对齐前端接口)
│   └── services/
│       └── market_data.py      # 行情数据服务 (支持真实 Binance 行情与高仿真K线)
├── main.py                     # FastAPI 应用启动入口
├── requirements.txt            # Python 依赖清单
├── .gitignore                  # Git 忽略文件
└── README.md
```

---

## 二、本地开发环境配置

### 1. 激活已创建的 Conda 虚拟环境
已在本地创建专用环境 `nextify-quant`（Python 3.11）：
```bash
conda activate nextify-quant
```

### 2. 安装项目依赖
```bash
cd /Users/cassian/Developer/Work/workspace_python/nextify-quant
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 在 PyCharm 中打开并配置
1. 打开 PyCharm -> 点击 `Open` -> 选择 `/Users/cassian/Developer/Work/workspace_python/nextify-quant`。
2. 进入 `Settings` (Preferences) -> `Project: nextify-quant` -> `Python Interpreter`。
3. 点击右上角齿轮 -> `Add Interpreter` -> `Add Local Interpreter...`。
4. 选择左侧 `Conda Environment` -> `Use existing environment`。
5. 下拉选择 `/Users/cassian/miniconda3/envs/nextify-quant/bin/python` -> 点击 `OK` 保存。

---

## 三、启动与调试

### 1. 本地启动服务
```bash
# 方式一：直接运行 main.py (支持热重载)
python main.py

# 方式二：使用 uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

启动后访问：
- **服务根地址**：`http://localhost:8000`
- **交互式 Swagger API 文档**：`http://localhost:8000/docs`
- **ReDoc 文档**：`http://localhost:8000/redoc`

---

## 四、核心 API 接口说明

所有接口数据结构与前端 `QuantLabPage.vue` 完美契合：

| 接口方法 | 请求路径 | 功能说明 |
| :--- | :--- | :--- |
| `GET` | `/api/quant/strategies` | 获取系统内置策略模板列表（双均线交叉、动量突破、RSI 反转、自定义模型） |
| `POST` | `/api/quant/backtest/run` | 运行回测，返回总收益、夏普比率、最大回撤、净值曲线、回撤曲线及成交明细 |
| `POST` | `/api/quant/strategy` | 保存/收藏当前的策略参数配方 |
| `GET` | `/api/quant/symbols` | 获取支持的交易标的与 K 线周期 |
| `GET` | `/health` | 服务健康检查探针 |

---

## 五、单机云服务器生产部署

单台云服务器通过 Nginx 实现统一域名分流：

```nginx
# 在 Nginx 配置文件中加入：
location /api/quant/ {
    proxy_pass http://127.0.0.1:8000/quant/;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_read_timeout 60s;
}
```
这样前端直接访问 `/api/quant/backtest/run`，无需跨域，且与原有的 Java 服务共生于同一台服务器。
