"""
SWCS 多因子价值选股引擎
五大核心因子: ROE稳定性 / 自由现金流 / 估值分位 / 股息率 / PEG
"""
import logging
from typing import Optional

import numpy as np

from app.schemas.swcs import FactorScoreResult
from app.services.akshare_service import akshare_service

logger = logging.getLogger(__name__)


class FactorScreener:
    """
    SWCS 多因子价值选股筛选器

    五大核心因子及评分权重:
    ┌───┬──────────────────┬──────┬────────────────────────────┐
    │ # │ 因子名称          │ 权重  │ 通过标准                    │
    ├───┼──────────────────┼──────┼────────────────────────────┤
    │ 1 │ ROE 稳定性        │ 25%  │ 近5年 ROE ≥ 12% 且标准差 < 5% │
    │ 2 │ 自由现金流/净利润  │ 20%  │ 近3年 FCF/净利 ≥ 60%        │
    │ 3 │ PB/PE 历史分位     │ 25%  │ PB < 60%分位 或 PE < 50%分位 │
    │ 4 │ 股息率            │ 15%  │ 股息率 ≥ 3% (或行业前20%)   │
    │ 5 │ PEG              │ 15%  │ PEG < 1.5 (成长溢价合理)    │
    └───┴──────────────────┴──────┴────────────────────────────┘
    """

    WEIGHTS = {
        "roe": 0.25,
        "fcf": 0.20,
        "valuation": 0.25,
        "dividend": 0.15,
        "peg": 0.15,
    }

    def score_stock(self, symbol: str) -> FactorScoreResult:
        """
        对单只股票进行五因子打分
        
        Returns:
            FactorScoreResult: 综合评分与各因子明细
        """
        name = akshare_service.get_name(symbol)
        market = "HK" if symbol.startswith("0") and len(symbol) == 5 else "SH"

        # 1. ROE 稳定性
        roe_series = akshare_service.get_roe_history(symbol, periods=20)
        roe_score, roe_detail = self._calc_roe_score(roe_series)

        # 2. 自由现金流质量
        fcf_ratios = akshare_service.get_fcf_ratio_history(symbol, periods=12)
        fcf_score, fcf_detail = self._calc_fcf_score(fcf_ratios)

        # 3. 估值分位
        valuation = akshare_service.get_stock_valuation(symbol)
        val_score, val_detail = self._calc_valuation_score(
            valuation.get("pe_percentile", 50),
            valuation.get("pb_percentile", 50),
        )

        # 4. 股息率
        div_yield = valuation.get("dividend_yield", 0)
        div_score, div_detail = self._calc_dividend_score(div_yield)

        # 5. PEG
        pe = valuation.get("pe", 15)
        avg_roe = np.mean(roe_series[-8:]) if roe_series else 14.0
        peg = self._estimate_peg(pe, avg_roe)
        peg_score, peg_detail = self._calc_peg_score(peg)

        # 加权综合评分
        total_score = (
            roe_score * self.WEIGHTS["roe"]
            + fcf_score * self.WEIGHTS["fcf"]
            + val_score * self.WEIGHTS["valuation"]
            + div_score * self.WEIGHTS["dividend"]
            + peg_score * self.WEIGHTS["peg"]
        )
        total_score = round(total_score, 1)

        # 推荐等级
        if total_score >= 80:
            recommendation = "强烈推荐"
        elif total_score >= 65:
            recommendation = "推荐"
        elif total_score >= 45:
            recommendation = "观望"
        else:
            recommendation = "回避"

        return FactorScoreResult(
            symbol=symbol,
            name=name,
            market=market,
            totalScore=total_score,
            roeScore=round(roe_score, 1),
            fcfScore=round(fcf_score, 1),
            valuationScore=round(val_score, 1),
            dividendScore=round(div_score, 1),
            pegScore=round(peg_score, 1),
            recommendation=recommendation,
            details={
                "roe": roe_detail,
                "fcf": fcf_detail,
                "valuation": val_detail,
                "dividend": div_detail,
                "peg": peg_detail,
            },
        )

    def screen_candidates(self, symbols: list[str]) -> list[FactorScoreResult]:
        """
        批量筛选候选池，返回按综合评分降序排列的结果
        """
        results = []
        for symbol in symbols:
            try:
                result = self.score_stock(symbol)
                results.append(result)
            except Exception as e:
                logger.warning(f"因子评分失败 [{symbol}]: {e}")
                continue

        # 按综合评分降序
        results.sort(key=lambda x: x.totalScore, reverse=True)
        return results

    # ════════════════════════════════════════════
    # 单因子评分函数
    # ════════════════════════════════════════════

    def _calc_roe_score(self, roe_series: list[float]) -> tuple[float, dict]:
        """
        ROE 稳定性评分
        满分条件: 均值 ≥ 15% 且标准差 < 3%
        """
        if not roe_series or len(roe_series) < 3:
            return 50.0, {"avg_roe": 0, "std_roe": 0, "note": "数据不足"}

        arr = np.array(roe_series)
        avg_roe = float(np.mean(arr))
        std_roe = float(np.std(arr))

        # 均值评分 (0-60分): ROE ≥ 20% 满分，< 8% 零分
        if avg_roe >= 20:
            mean_score = 60
        elif avg_roe >= 12:
            mean_score = 30 + (avg_roe - 12) / 8 * 30
        elif avg_roe >= 8:
            mean_score = (avg_roe - 8) / 4 * 30
        else:
            mean_score = 0

        # 稳定性评分 (0-40分): std < 2% 满分，> 8% 零分
        if std_roe < 2:
            std_score = 40
        elif std_roe < 5:
            std_score = 40 - (std_roe - 2) / 3 * 25
        elif std_roe < 8:
            std_score = 15 - (std_roe - 5) / 3 * 15
        else:
            std_score = 0

        score = min(100, mean_score + std_score)
        detail = {
            "avg_roe": round(avg_roe, 2),
            "std_roe": round(std_roe, 2),
            "periods": len(roe_series),
            "note": f"均值{avg_roe:.1f}%, 波动{std_roe:.1f}%",
        }
        return score, detail

    def _calc_fcf_score(self, fcf_ratios: list[float]) -> tuple[float, dict]:
        """
        自由现金流质量评分
        满分条件: 近3年平均 FCF/净利润 ≥ 80%
        """
        if not fcf_ratios or len(fcf_ratios) < 2:
            return 50.0, {"avg_ratio": 0, "note": "数据不足"}

        arr = np.array(fcf_ratios[-12:])  # 取最近12期
        avg_ratio = float(np.mean(arr))
        min_ratio = float(np.min(arr))

        # 均值评分 (0-70分)
        if avg_ratio >= 90:
            avg_score = 70
        elif avg_ratio >= 60:
            avg_score = 30 + (avg_ratio - 60) / 30 * 40
        elif avg_ratio >= 30:
            avg_score = (avg_ratio - 30) / 30 * 30
        else:
            avg_score = 0

        # 最低值保底评分 (0-30分): 最差期 ≥ 50% 满分
        if min_ratio >= 50:
            min_score = 30
        elif min_ratio >= 20:
            min_score = (min_ratio - 20) / 30 * 30
        else:
            min_score = 0

        score = min(100, avg_score + min_score)
        detail = {
            "avg_ratio": round(avg_ratio, 1),
            "min_ratio": round(min_ratio, 1),
            "periods": len(fcf_ratios),
            "note": f"均值{avg_ratio:.0f}%, 最低{min_ratio:.0f}%",
        }
        return score, detail

    def _calc_valuation_score(
        self, pe_percentile: float, pb_percentile: float
    ) -> tuple[float, dict]:
        """
        估值分位评分
        越便宜 (分位越低) 得分越高
        满分条件: PE < 20% 分位且 PB < 30% 分位
        """
        # PE 评分 (0-50分): 分位 < 20% 满分, > 80% 零分
        if pe_percentile < 20:
            pe_score = 50
        elif pe_percentile < 50:
            pe_score = 50 - (pe_percentile - 20) / 30 * 30
        elif pe_percentile < 80:
            pe_score = 20 - (pe_percentile - 50) / 30 * 20
        else:
            pe_score = 0

        # PB 评分 (0-50分)
        if pb_percentile < 20:
            pb_score = 50
        elif pb_percentile < 50:
            pb_score = 50 - (pb_percentile - 20) / 30 * 30
        elif pb_percentile < 80:
            pb_score = 20 - (pb_percentile - 50) / 30 * 20
        else:
            pb_score = 0

        score = min(100, pe_score + pb_score)
        detail = {
            "pe_percentile": round(pe_percentile, 1),
            "pb_percentile": round(pb_percentile, 1),
            "note": f"PE {pe_percentile:.0f}%分位, PB {pb_percentile:.0f}%分位",
        }
        return score, detail

    def _calc_dividend_score(self, div_yield: float) -> tuple[float, dict]:
        """
        股息率评分
        满分条件: 股息率 ≥ 5%
        """
        if div_yield >= 6:
            score = 100
        elif div_yield >= 4:
            score = 70 + (div_yield - 4) / 2 * 30
        elif div_yield >= 3:
            score = 50 + (div_yield - 3) / 1 * 20
        elif div_yield >= 1.5:
            score = 20 + (div_yield - 1.5) / 1.5 * 30
        elif div_yield >= 0.5:
            score = (div_yield - 0.5) / 1.0 * 20
        else:
            score = 0

        detail = {
            "dividend_yield": round(div_yield, 2),
            "note": f"股息率 {div_yield:.2f}%",
        }
        return min(100, score), detail

    def _calc_peg_score(self, peg: float) -> tuple[float, dict]:
        """
        PEG 评分
        满分条件: PEG < 0.8 (极具性价比)
        """
        if peg <= 0:
            score = 30  # 负 PEG 说明盈利下滑
        elif peg < 0.5:
            score = 100
        elif peg < 0.8:
            score = 85 + (0.8 - peg) / 0.3 * 15
        elif peg < 1.0:
            score = 65 + (1.0 - peg) / 0.2 * 20
        elif peg < 1.5:
            score = 40 + (1.5 - peg) / 0.5 * 25
        elif peg < 2.0:
            score = 15 + (2.0 - peg) / 0.5 * 25
        elif peg < 3.0:
            score = (3.0 - peg) / 1.0 * 15
        else:
            score = 0

        detail = {
            "peg": round(peg, 2),
            "note": f"PEG = {peg:.2f}",
        }
        return min(100, score), detail

    def _estimate_peg(self, pe: Optional[float], avg_roe: float) -> float:
        """
        估算 PEG
        由于 A 股缺乏一致预期增长率，用近期 ROE 增速近似
        PEG = PE / (预期增长率 × 100)
        简化: 用 ROE 均值作为可持续增长率的近似
        """
        if pe is None or pe <= 0 or avg_roe <= 0:
            return 2.0  # 无法计算，给保守值

        # 可持续增长率 ≈ ROE × 留存比例 (假设分红率30%，留存70%)
        growth_rate = avg_roe * 0.7
        if growth_rate < 1:
            return 3.0

        peg = pe / growth_rate
        return round(peg, 2)


# 单例
factor_screener = FactorScreener()
