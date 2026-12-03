from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from app.engine.erp_allocator import erp_allocator
from app.schemas.swcs import (
    SWCSAllocationPlanRequest,
    SWCSAllocationPlanResponse,
    SWCSBucketPlan,
    SWCSLiveSignals,
)
from app.services.akshare_service import akshare_service
from app.services.market_data import MarketDataUnavailableError, market_data_service


def _fng_cn_label(score: float) -> str:
    if score < 25:
        return "极度恐惧"
    if score < 45:
        return "恐惧"
    if score <= 55:
        return "中性"
    if score <= 75:
        return "贪婪"
    return "极度贪婪"


class SWCSAllocationPlanner:
    """SWCS 安睡系统个人资产配置诊断与目标方案引擎"""

    # ERP 阈值 → 四类基础配置 (erp_min, stock%, bond%, gold%, cash%)
    BASE_ALLOCATION_TABLE: List[Tuple[float, float, float, float, float]] = [
        (6.0, 60.0, 20.0, 12.0, 8.0),
        (4.0, 50.0, 25.0, 15.0, 10.0),
        (2.0, 38.0, 35.0, 15.0, 12.0),
        (0.0, 25.0, 40.0, 15.0, 20.0),
        (-999.0, 12.0, 43.0, 15.0, 30.0),
    ]

    def generate_plan(self, req: SWCSAllocationPlanRequest) -> SWCSAllocationPlanResponse:
        raw_sum = req.currentStock + req.currentBond + req.currentGold + req.currentCash
        if raw_sum <= 0:
            raise ValueError("当前股、债、黄金、现金比例之和必须大于 0")

        cur: Dict[str, float] = {
            "stock": round(req.currentStock / raw_sum * 100.0, 1),
            "bond": round(req.currentBond / raw_sum * 100.0, 1),
            "gold": round(req.currentGold / raw_sum * 100.0, 1),
            "cash": round(req.currentCash / raw_sum * 100.0, 1),
        }
        # 消除舍入尾差，保证合计 100.0
        cur_diff = round(100.0 - sum(cur.values()), 1)
        if cur_diff != 0:
            cur["cash"] = round(max(0.0, cur["cash"] + cur_diff), 1)

        # 1. 获取国内估值与利率实时基准
        csi300 = akshare_service.get_csi300_valuation()
        csi300_pe = float(csi300.get("pe", 12.5))
        cn10y = float(akshare_service.get_10y_treasury_yield())
        erp = erp_allocator.calculate_erp(csi300_pe=csi300_pe, treasury_yield=cn10y)
        erp_signal = erp_allocator.get_target_allocation(erp)["signal"]

        # 2. 获取全球宏观辅助信号 (US10Y / F&G / VIX / 黄金趋势，单项缺失优雅降级)
        end_str = datetime.now().strftime("%Y-%m-%d")
        start_str = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")

        us10y_val = self._fetch_latest_value("US10Y", start_str, end_str)
        fng_val = self._fetch_latest_value("FNG", start_str, end_str)
        vix_val = self._fetch_latest_value("VIX", start_str, end_str)
        gold_trend = self._detect_gold_trend(start_str, end_str)

        fng_label = _fng_cn_label(fng_val) if fng_val is not None else None

        # 3. 基于 ERP + 风险偏好 + 市场情绪计算四资产目标权重
        stock_t, bond_t, gold_t, cash_t = 38.0, 35.0, 15.0, 12.0
        for erp_min, s_w, b_w, g_w, c_w in self.BASE_ALLOCATION_TABLE:
            if erp >= erp_min:
                stock_t, bond_t, gold_t, cash_t = s_w, b_w, g_w, c_w
                break

        if req.riskProfile == "conservative":
            stock_t -= 10.0
            bond_t += 6.0
            cash_t += 4.0
        elif req.riskProfile == "aggressive":
            stock_t += 10.0
            bond_t -= 6.0
            cash_t -= 4.0

        sentiment_note = "中性"
        if (fng_val is not None and fng_val < 25) or (vix_val is not None and vix_val > 25):
            stock_t += 5.0
            cash_t -= 5.0
            sentiment_note = "恐慌逆向加股票"
        elif fng_val is not None and fng_val > 75:
            stock_t -= 5.0
            cash_t += 5.0
            sentiment_note = "过热减股票扩现金"

        if gold_trend == "多头趋势":
            gold_t += 2.0
            bond_t -= 2.0

        stock_t = max(5.0, min(75.0, round(stock_t)))
        gold_t = max(10.0, min(20.0, round(gold_t)))
        cash_t = max(5.0, min(45.0, round(cash_t)))
        bond_t = round(100.0 - stock_t - gold_t - cash_t)
        if bond_t < 5.0:
            shortfall = 5.0 - bond_t
            bond_t = 5.0
            if stock_t - shortfall >= 5.0:
                stock_t -= shortfall
            else:
                cash_t = max(5.0, cash_t - shortfall)
                stock_t = round(100.0 - bond_t - gold_t - cash_t)

        target: Dict[str, float] = {
            "stock": float(stock_t),
            "bond": float(bond_t),
            "gold": float(gold_t),
            "cash": float(cash_t),
        }

        # 4. 逐资产生成调仓偏离与建议标的
        stock_instruments = ["红利低波 512890", "沪深300 510300", "标普500 SPX"]
        if erp >= 4.0:
            stock_instruments.append("恒生科技 HSTECH")

        us10y_txt = f"，10Y美债 {us10y_val:.2f}%" if us10y_val is not None else ""
        sent_txt = (
            f"，F&G={fng_val:.0f}({fng_label})" if fng_val is not None else ""
        )

        meta = {
            "stock": (
                "股票 / 权益资产",
                stock_instruments,
                f"当前 ERP={erp:.2f}%({erp_signal}){sent_txt}，建议权益中枢 {stock_t:.0f}%",
            ),
            "bond": (
                "债券 / 利率债",
                ["十年国债 511010", "政金债 / 短融"],
                f"CN10Y={cn10y:.2f}%{us10y_txt}，承担组合压舱石与票息底座",
            ),
            "gold": (
                "黄金 / 抗通胀",
                ["上海黄金 Au99.99", "伦敦金 XAUUSD"],
                f"金价处于{gold_trend}，保持 {gold_t:.0f}% 对冲信用与尾部风险",
            ),
            "cash": (
                "现金 / 货币底仓",
                ["货币基金", "国债逆回购"],
                f"保留 {cash_t:.0f}% 流动性弹药（{sentiment_note}），下跌时分批抄底",
            ),
        }

        buckets: List[SWCSBucketPlan] = []
        rebalance_needed = False
        for key in ("stock", "bond", "gold", "cash"):
            label, instruments, rationale = meta[key]
            c_pct = cur[key]
            t_pct = target[key]
            d_pct = round(t_pct - c_pct, 1)
            c_amt = round(req.totalAssets * (c_pct / 100.0), 0)
            t_amt = round(req.totalAssets * (t_pct / 100.0), 0)
            d_amt = round(t_amt - c_amt, 0)

            if d_pct >= 3.0:
                action = "加仓"
                rebalance_needed = True
            elif d_pct <= -3.0:
                action = "减仓"
                rebalance_needed = True
            else:
                action = "维持"

            buckets.append(
                SWCSBucketPlan(
                    key=key,
                    label=label,
                    currentPct=c_pct,
                    targetPct=t_pct,
                    deltaPct=d_pct,
                    currentAmount=c_amt,
                    targetAmount=t_amt,
                    deltaAmount=d_amt,
                    action=action,
                    instruments=instruments,
                    rationale=rationale,
                )
            )

        # 5. 计算 SWCS 安睡评分 (0-100) 与状态诊断
        l1_dev = sum(abs(b.deltaPct) for b in buckets) / 2.0
        score = 100.0 - min(45.0, l1_dev * 0.75)
        if cur["stock"] > target["stock"] + 15.0:
            score -= 12.0
        if cur["cash"] < 5.0:
            score -= 10.0
        if cur["gold"] < 3.0:
            score -= 8.0
        sleep_score = int(max(25, min(98, round(score))))

        if sleep_score >= 85 and not rebalance_needed:
            risk_status = "安睡均衡"
            headline = "当前股债金现结构高度贴合 SWCS 模型中枢，继续保持定期再平衡即可。"
        elif cur["stock"] > target["stock"] + 15.0:
            risk_status = "权益超配预警"
            headline = f"当前股票敞口 ({cur['stock']:g}%) 高于 SWCS 建议上限 ({target['stock']:g}%)，建议逢高分批兑现至债券与黄金。"
        elif cur["cash"] > target["cash"] + 18.0:
            risk_status = "现金偏高踏空"
            headline = f"当前现金比例 ({cur['cash']:g}%) 偏高，在 ERP={erp:.2f}% 环境下建议分批配置权益与利率债提升复利。"
        else:
            risk_status = "偏离需微调"
            headline = f"结合当前 {erp_signal} 环境，微调偏离资产至目标比例（股 {stock_t:.0f}% / 债 {bond_t:.0f}% / 金 {gold_t:.0f}% / 现 {cash_t:.0f}%）可显著改善风险收益比。"

        steps = self._build_execution_steps(buckets, req.totalAssets, rebalance_needed)

        return SWCSAllocationPlanResponse(
            sleepWellScore=sleep_score,
            riskStatus=risk_status,
            headline=headline,
            rebalanceNeeded=rebalance_needed,
            totalAssets=req.totalAssets,
            riskProfile=req.riskProfile,
            signals=SWCSLiveSignals(
                erp=erp,
                csi300PE=round(csi300_pe, 2),
                cn10yYield=round(cn10y, 2),
                erpSignal=erp_signal,
                us10yYield=round(us10y_val, 2) if us10y_val is not None else None,
                fngScore=round(fng_val, 1) if fng_val is not None else None,
                fngLabel=fng_label,
                vixValue=round(vix_val, 2) if vix_val is not None else None,
                goldTrend=gold_trend,
            ),
            buckets=buckets,
            executionSteps=steps,
            updatedAt=datetime.now().strftime("%Y-%m-%d %H:%M"),
        )

    @staticmethod
    def _fetch_latest_value(symbol: str, start_str: str, end_str: str) -> Optional[float]:
        try:
            df, _ = market_data_service.get_historical_bars(
                symbol=symbol, timeframe="1D", start_date=start_str, end_date=end_str
            )
            if df is not None and not df.empty:
                return float(df.iloc[-1]["close"])
        except MarketDataUnavailableError:
            return None
        except Exception:
            return None
        return None

    @staticmethod
    def _detect_gold_trend(start_str: str, end_str: str) -> str:
        for sym in ("XAUUSD", "SHGOLD"):
            try:
                df, _ = market_data_service.get_historical_bars(
                    symbol=sym, timeframe="1D", start_date=start_str, end_date=end_str
                )
                if df is not None and len(df) >= 20:
                    latest = float(df.iloc[-1]["close"])
                    ma = float(df["close"].tail(min(60, len(df))).mean())
                    if latest > ma * 1.01:
                        return "多头趋势"
                    if latest < ma * 0.99:
                        return "震荡回落"
                    return "稳健震荡"
            except Exception:
                continue
        return "中性"

    @staticmethod
    def _build_execution_steps(
        buckets: List[SWCSBucketPlan], total_assets: float, rebalance_needed: bool
    ) -> List[str]:
        steps: List[str] = []
        sells = [b for b in buckets if b.action == "减仓"]
        buys = [b for b in buckets if b.action == "加仓"]

        if rebalance_needed and (sells or buys):
            sell_str = "、".join(f"{b.label.split(' ')[0]}减 ¥{abs(int(b.deltaAmount)):,}" for b in sells)
            buy_str = "、".join(f"{b.label.split(' ')[0]}加 ¥{abs(int(b.deltaAmount)):,}" for b in buys)
            if sell_str and buy_str:
                steps.append(f"分 2~3 批调仓：先落实「{sell_str}」，回笼资金后再执行「{buy_str}」。")
            elif sell_str:
                steps.append(f"优先兑现超配头寸：「{sell_str}」，补充组合流动性防御垫。")
            elif buy_str:
                steps.append(f"分批增配低配资产：「{buy_str}」，避免单日追高。")
        else:
            steps.append("当前各类别偏离均在 ±3% 容忍带内，本期无需交易，减少摩擦成本。")

        single_cap = int(total_assets * 0.08)
        steps.append(f"SWCS 集中度护栏：单只个股或行业主题严格不超过总资产 8%（约 ¥{single_cap:,}）。")
        steps.append("SWCS 回撤 SOP：组合回撤 -10% 暂停加仓，触及 -15% 强制减半权益风险敞口。")
        steps.append("再平衡纪律：每季度例行检视一次，或任一资产偏离目标 ≥ 5% 时触发再平衡。")
        return steps


swcs_planner = SWCSAllocationPlanner()
