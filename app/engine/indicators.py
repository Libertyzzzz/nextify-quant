import math
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def calculate_sma(series: pd.Series, window: int) -> pd.Series:
    """计算简单移动平均线 (SMA)"""
    return series.rolling(window=window, min_periods=1).mean()


def calculate_ema(series: pd.Series, span: int) -> pd.Series:
    """计算指数移动平均线 (EMA)"""
    return series.ewm(span=span, adjust=False).mean()


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """计算相对强弱指标 (RSI)"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    
    # 指数加权平滑
    for i in range(period, len(series)):
        avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * (period - 1) + loss.iloc[i]) / period
    
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def calculate_drawdown(equity_series: pd.Series) -> pd.Series:
    """计算动态回撤百分比序列 (峰值到当前的最大回撤百分比)"""
    running_max = equity_series.cummax()
    drawdown = (equity_series - running_max) / (running_max + 1e-9) * 100
    return drawdown.fillna(0.0)


def calculate_return_audit(period_returns: np.ndarray, periods_per_year: int = 252) -> Dict[str, Any]:
    """计算策略回测统计显著性与尾部风险：Sharpe t-stat、PSR（概率夏普比率）与 95% 历史日 CVaR。"""
    arr = np.asarray(period_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n < 15 or std <= 1e-9:
        return {
            "sharpeTStat": 0.0,
            "probabilisticSharpePct": 50.0,
            "cvar95Pct": 0.0,
            "auditStatus": "weak",
            "auditLabel": "样本偏短",
        }

    mean_ret = float(np.mean(arr))
    rf_period = 0.02 / max(1, periods_per_year)
    sr = (mean_ret - rf_period) / std
    sharpe_t_stat = sr * math.sqrt(n)

    standardized = (arr - mean_ret) / std
    skew = float(np.mean(standardized ** 3))
    excess_kurt = float(np.mean(standardized ** 4) - 3.0)
    skew = max(-4.0, min(4.0, skew))
    excess_kurt = max(-2.0, min(20.0, excess_kurt))

    denom_var = max(
        1e-6,
        (1.0 - skew * sr + ((excess_kurt + 2.0) / 4.0) * sr * sr) / max(1, n - 1),
    )
    z = sr / math.sqrt(denom_var)
    psr_pct = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0

    q05 = float(np.percentile(arr, 5))
    tail = arr[arr <= q05]
    cvar95_pct = float(np.mean(tail) * 100.0) if len(tail) > 0 else q05 * 100.0

    if psr_pct >= 90.0 and sharpe_t_stat >= 1.8 and n >= 60:
        audit_status = "significant"
        audit_label = "统计显著"
    elif psr_pct >= 70.0 and sharpe_t_stat >= 0.8 and n >= 30:
        audit_status = "moderate"
        audit_label = "中等可信"
    else:
        audit_status = "weak"
        audit_label = "样本偏短/疑过拟合"

    return {
        "sharpeTStat": round(sharpe_t_stat, 2),
        "probabilisticSharpePct": round(max(0.0, min(100.0, psr_pct)), 1),
        "cvar95Pct": round(cvar95_pct, 2),
        "auditStatus": audit_status,
        "auditLabel": audit_label,
    }


def calculate_fund_risk_sizing(
    upside_pct: float, max_tol_dd_pct: float, daily_returns: pd.Series
) -> Tuple[float, float]:
    """计算单只基金的四分之一凯利建议仓位上限(%)与月度 95% 历史 CVaR(%)。"""
    rets = daily_returns.dropna().astype(float)
    ann_vol = float(rets.tail(126).std() * math.sqrt(252) * 100.0) if len(rets) >= 5 else 20.0

    if len(rets) >= 50:
        rolling_21 = (1.0 + rets).rolling(window=21).apply(np.prod, raw=True) - 1.0
        rolling_21 = rolling_21.dropna()
        if len(rolling_21) >= 30:
            q05 = float(np.percentile(rolling_21.to_numpy(), 5))
            tail = rolling_21[rolling_21 <= q05]
            monthly_cvar95_pct = float(tail.mean() * 100.0) if len(tail) > 0 else q05 * 100.0
        else:
            monthly_cvar95_pct = -(ann_vol / math.sqrt(12.0)) * 2.06
    else:
        monthly_cvar95_pct = -(ann_vol / math.sqrt(12.0)) * 2.06

    b = max(0.35, min(3.0, float(upside_pct) / max(10.0, float(max_tol_dd_pct))))
    if ann_vol >= 45.0:
        p = 0.45
    elif upside_pct >= 30.0:
        p = 0.55
    else:
        p = 0.50

    raw_kelly = max(0.0, p - (1.0 - p) / b)
    qk = raw_kelly * 0.25 * 100.0
    vol_cap = min(25.0, max(5.0, 320.0 / max(12.0, ann_vol)))

    if qk > 0.0:
        suggested_max_pos_pct = round(max(4.0, min(vol_cap, max(qk, vol_cap * 0.55))), 1)
    else:
        suggested_max_pos_pct = round(max(4.0, min(10.0, vol_cap * 0.5)), 1)

    return suggested_max_pos_pct, round(min(0.0, monthly_cvar95_pct), 1)
