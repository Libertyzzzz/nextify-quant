"""
SWCS 安睡复利系统 — 完整回测引擎
整合 ERP 资产配置 + 多因子选股 + 行为护栏的回测闭环
"""
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from app.schemas.quant import CurvePoint
from app.schemas.swcs import (
    SWCSBacktestRequest,
    SWCSBacktestResponse,
    SWCSSummary,
    SWCSTradeRecord,
    AllocationSnapshot,
    GuardrailEvent,
    FactorScoreResult,
)
from app.engine.erp_allocator import ERPAllocator
from app.engine.factor_screener import FactorScreener
from app.guardrails.behavior_guard import BehaviorGuard
from app.services.akshare_service import AkShareService

logger = logging.getLogger(__name__)


class SWCSEngine:
    """
    SWCS 安睡复利系统回测引擎

    回测流程:
    1. 初始化参数 → 加载所有标的行情
    2. 对候选股票池进行五因子评分 → 确定初始持仓
    3. 按月度/季度遍历时间轴:
       a. 计算当期 ERP → 确定股/债/现金目标配置
       b. 行为护栏审核 → 过滤违规交易
       c. 执行调仓 → 记录交易明细
       d. 计算组合净值、回撤
    4. 输出完整回测结果
    """

    def __init__(self):
        self.allocator = ERPAllocator()
        self.screener = FactorScreener()
        self.data_service = AkShareService()

    def run(self, req: SWCSBacktestRequest) -> SWCSBacktestResponse:
        """执行 SWCS 完整回测"""
        logger.info(f"SWCS 回测启动: {req.startDate} → {req.endDate}, 资金={req.initialCapital:,.0f}")

        # 初始化行为护栏 (使用用户自定义参数)
        guard = BehaviorGuard(
            max_single_position=req.maxSinglePosition,
            max_sector_position=req.maxSectorPosition,
            cooldown_days=req.cooldownDays,
        )

        # 1. 加载所有标的行情
        all_symbols = req.stockPool + req.hkPool + req.etfPool
        price_data: dict[str, pd.DataFrame] = {}
        for symbol in all_symbols:
            df = self.data_service.get_price_by_symbol(symbol, req.startDate, req.endDate)
            if df is not None and not df.empty:
                price_data[symbol] = df
                logger.info(f"  加载行情 {symbol}: {len(df)} 条")

        if not price_data:
            return self._empty_response(req)

        # 2. 五因子评分 (仅股票，ETF 不评分)
        stock_symbols = [s for s in (req.stockPool + req.hkPool) if s in price_data]
        factor_scores = self.screener.screen_candidates(stock_symbols)

        # 3. 构建回测时间轴 (月度或季度)
        rebalance_dates = self._build_rebalance_dates(
            req.startDate, req.endDate, req.rebalanceFreq
        )
        if not rebalance_dates:
            return self._empty_response(req)

        # 4. 执行回测主循环
        cash = req.initialCapital
        holdings: dict[str, dict] = {}  # {symbol: {shares, avg_price, value, sector}}
        trade_history: dict[str, str] = {}  # {symbol: last_trade_date}
        trade_records: list[SWCSTradeRecord] = []
        allocation_history: list[AllocationSnapshot] = []
        guardrail_events: list[GuardrailEvent] = []
        equity_records: list[tuple[str, float]] = []  # (date, total_equity)
        benchmark_records: list[tuple[str, float]] = []  # 沪深300基准
        trade_id = 1
        prev_allocation: Optional[dict] = None

        # 加载沪深300基准 (用 510030 沪深300价值ETF 近似)
        benchmark_df = self._get_benchmark(req.startDate, req.endDate)

        for date in rebalance_dates:
            # ── 4a. 更新所有持仓市值 ──
            total_holding_value = 0.0
            for symbol, holding in holdings.items():
                price = self._get_price_on_date(price_data, symbol, date)
                if price:
                    holding["value"] = holding["shares"] * price
                    total_holding_value += holding["value"]

            total_equity = cash + total_holding_value

            # 记录每日净值
            equity_records.append((date, total_equity))

            # 记录基准
            bench_price = self._get_benchmark_price(benchmark_df, date)
            if bench_price and benchmark_records:
                bench_value = req.initialCapital * (bench_price / self._get_benchmark_price(
                    benchmark_df, rebalance_dates[0]
                )) if self._get_benchmark_price(benchmark_df, rebalance_dates[0]) else req.initialCapital
                benchmark_records.append((date, bench_value))
            else:
                benchmark_records.append((date, req.initialCapital))

            # ── 4b. 计算当前回撤 ──
            peak_equity = max(e[1] for e in equity_records)
            current_drawdown = (total_equity - peak_equity) / peak_equity * 100 if peak_equity > 0 else 0

            # ── 4c. 计算 ERP → 目标配置 ──
            csi300_val = self.data_service.get_csi300_valuation()
            treasury_yield = self.data_service.get_10y_treasury_yield()
            erp = self.allocator.calculate_erp(csi300_val["pe"], treasury_yield)
            target_alloc = self.allocator.get_target_allocation(erp)

            # 回撤 SOP 覆盖
            adjusted_alloc, dd_msg = self.allocator.apply_drawdown_override(
                current_drawdown, target_alloc
            )
            if dd_msg:
                guardrail_events.append(GuardrailEvent(
                    date=date, type="drawdown_sop", level="warning",
                    message=dd_msg, action="配置已调整",
                ))

            # 记录配置快照
            snapshot = self.allocator.generate_allocation_snapshot(
                date, erp, adjusted_alloc, prev_allocation
            )
            allocation_history.append(snapshot)
            prev_allocation = adjusted_alloc

            # ── 4d. 判断是否需要再平衡 ──
            current_alloc = self._calc_current_allocation(cash, holdings, total_equity)
            need_rebalance = self.allocator.check_rebalance_trigger(
                current_alloc, adjusted_alloc, threshold=5.0
            )

            if not need_rebalance and date != rebalance_dates[0]:
                continue  # 不需要调仓，跳过

            # ── 4e. 执行再平衡调仓 ──
            target_stock_value = total_equity * adjusted_alloc["stock"] / 100
            target_bond_value = total_equity * adjusted_alloc["bond"] / 100
            target_cash = total_equity * adjusted_alloc["cash"] / 100

            # 选出评分最高的股票来分配股票仓位
            scored_stocks = [s for s in factor_scores if s.symbol in price_data]
            if not scored_stocks:
                scored_stocks_for_alloc = stock_symbols[:4]
            else:
                scored_stocks_for_alloc = [s.symbol for s in scored_stocks if s.totalScore >= 50]
                if not scored_stocks_for_alloc:
                    scored_stocks_for_alloc = [s.symbol for s in scored_stocks[:3]]

            # ETF 用于债券仓位
            bond_etfs = [s for s in req.etfPool if s in price_data and s in ("511010",)]
            equity_etfs = [s for s in req.etfPool if s in price_data and s not in ("511010",)]

            # 分配个股仓位 (等权重，受单票上限约束)
            n_stocks = max(len(scored_stocks_for_alloc), 1)
            per_stock_target = min(
                target_stock_value / n_stocks,
                total_equity * req.maxSinglePosition / 100,
            )

            # 卖出超配的持仓
            for symbol in list(holdings.keys()):
                holding = holdings[symbol]
                price = self._get_price_on_date(price_data, symbol, date)
                if not price:
                    continue

                is_stock = symbol in (req.stockPool + req.hkPool)
                is_bond_etf = symbol in bond_etfs

                if is_stock:
                    if symbol not in scored_stocks_for_alloc or holding["value"] > per_stock_target * 1.1:
                        # 需要减仓或清仓
                        sell_shares = holding["shares"]
                        sell_value = sell_shares * price
                        pnl = sell_value - holding["shares"] * holding["avg_price"]
                        cash += sell_value

                        trade_records.append(SWCSTradeRecord(
                            id=trade_id, date=date, action="再平衡卖出",
                            symbol=symbol,
                            name=self.data_service.get_name(symbol),
                            price=round(price, 2),
                            amount=round(sell_value, 2),
                            shares=round(sell_shares, 2),
                            reason=f"再平衡调仓 (ERP={erp:.1f}%)",
                        ))
                        trade_id += 1
                        trade_history[symbol] = date
                        del holdings[symbol]

            # 买入目标持仓
            for symbol in scored_stocks_for_alloc:
                price = self._get_price_on_date(price_data, symbol, date)
                if not price or price <= 0:
                    continue

                current_value = holdings.get(symbol, {}).get("value", 0)
                target_value = per_stock_target
                diff = target_value - current_value

                if diff < total_equity * 0.01:
                    continue  # 差异太小不调

                # 行为护栏审批
                portfolio_state = {
                    "holdings": holdings,
                    "total_equity": total_equity,
                }
                approved, events = guard.approve_trade(
                    symbol=symbol,
                    trade_amount=diff,
                    current_date=date,
                    portfolio=portfolio_state,
                    sector_map=self.data_service.SECTOR_MAP,
                    trade_history=trade_history,
                    current_drawdown=current_drawdown,
                )
                guardrail_events.extend(events)

                if not approved:
                    continue

                # 执行买入
                if diff > 0 and cash >= diff:
                    buy_shares = diff / price
                    cash -= diff

                    if symbol in holdings:
                        old_shares = holdings[symbol]["shares"]
                        old_cost = old_shares * holdings[symbol]["avg_price"]
                        holdings[symbol]["shares"] += buy_shares
                        holdings[symbol]["avg_price"] = (old_cost + diff) / holdings[symbol]["shares"]
                        holdings[symbol]["value"] = holdings[symbol]["shares"] * price
                    else:
                        holdings[symbol] = {
                            "shares": buy_shares,
                            "avg_price": price,
                            "value": diff,
                            "sector": self.data_service.get_sector(symbol),
                        }

                    trade_records.append(SWCSTradeRecord(
                        id=trade_id, date=date, action="买入",
                        symbol=symbol,
                        name=self.data_service.get_name(symbol),
                        price=round(price, 2),
                        amount=round(diff, 2),
                        shares=round(buy_shares, 2),
                        reason=f"因子评分通过, ERP={erp:.1f}%",
                    ))
                    trade_id += 1
                    trade_history[symbol] = date

            # 分配 ETF 仓位 (债券+红利)
            for etf_list, target_value in [
                (bond_etfs, target_bond_value),
                (equity_etfs, target_stock_value * 0.3),
            ]:
                if not etf_list:
                    continue
                per_etf = target_value / len(etf_list)
                for symbol in etf_list:
                    price = self._get_price_on_date(price_data, symbol, date)
                    if not price:
                        continue

                    current_value = holdings.get(symbol, {}).get("value", 0)
                    diff = per_etf - current_value

                    if abs(diff) < total_equity * 0.01:
                        continue

                    if diff > 0 and cash >= diff:
                        buy_shares = diff / price
                        cash -= diff
                        if symbol in holdings:
                            old_shares = holdings[symbol]["shares"]
                            old_cost = old_shares * holdings[symbol]["avg_price"]
                            holdings[symbol]["shares"] += buy_shares
                            holdings[symbol]["avg_price"] = (old_cost + diff) / holdings[symbol]["shares"]
                            holdings[symbol]["value"] = holdings[symbol]["shares"] * price
                        else:
                            holdings[symbol] = {
                                "shares": buy_shares,
                                "avg_price": price,
                                "value": diff,
                                "sector": self.data_service.get_sector(symbol),
                            }
                        trade_records.append(SWCSTradeRecord(
                            id=trade_id, date=date, action="买入",
                            symbol=symbol,
                            name=self.data_service.get_name(symbol),
                            price=round(price, 2),
                            amount=round(diff, 2),
                            shares=round(buy_shares, 2),
                            reason=f"ETF 配置调仓",
                        ))
                        trade_id += 1

        # 5. 补充末日净值
        final_date = rebalance_dates[-1] if rebalance_dates else req.endDate
        final_equity = cash + sum(h["value"] for h in holdings.values())
        if equity_records and equity_records[-1][0] != final_date:
            equity_records.append((final_date, final_equity))

        # 6. 计算绩效指标
        summary = self._calculate_summary(
            equity_records, benchmark_records, req, erp_latest=erp,
            allocation_latest=adjusted_alloc if prev_allocation else {"stock": 0, "bond": 0, "cash": 100},
            guardrail_count=len(guardrail_events),
            rebalance_count=len(allocation_history),
        )

        # 7. 构造曲线 (降采样)
        equity_curve, drawdown_curve, bench_curve = self._build_curves(
            equity_records, benchmark_records
        )

        return SWCSBacktestResponse(
            summary=summary,
            equityCurve=equity_curve,
            drawdownCurve=drawdown_curve,
            benchmarkCurve=bench_curve,
            allocationHistory=allocation_history,
            factorScores=factor_scores,
            trades=trade_records[-100:],
            guardrailEvents=guardrail_events[-50:],
        )

    # ════════════════════════════════════════════
    # 辅助方法
    # ════════════════════════════════════════════

    def _build_rebalance_dates(
        self, start: str, end: str, freq: str
    ) -> list[str]:
        """构建再平衡日期序列"""
        try:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
        except Exception:
            return []

        dates = []
        current = start_dt
        delta = timedelta(days=30) if freq == "monthly" else timedelta(days=91)

        while current <= end_dt:
            # 调整到工作日
            while current.weekday() >= 5:
                current += timedelta(days=1)
            dates.append(current.strftime("%Y-%m-%d"))
            current += delta

        return dates

    def _get_price_on_date(
        self, price_data: dict[str, pd.DataFrame], symbol: str, date: str
    ) -> Optional[float]:
        """获取指定日期的收盘价 (取最近的交易日)"""
        if symbol not in price_data:
            return None

        df = price_data[symbol]
        # 精确匹配
        match = df[df["date"] == date]
        if not match.empty:
            return float(match.iloc[0]["close"])

        # 取最近的之前日期
        before = df[df["date"] <= date]
        if not before.empty:
            return float(before.iloc[-1]["close"])

        # 取最早的日期
        if not df.empty:
            return float(df.iloc[0]["close"])

        return None

    def _get_benchmark(self, start: str, end: str) -> pd.DataFrame:
        """加载沪深300基准数据"""
        try:
            return self.data_service.get_etf_daily("510300", start, end)
        except Exception:
            return self.data_service.get_etf_daily("510030", start, end)

    def _get_benchmark_price(self, df: pd.DataFrame, date: str) -> Optional[float]:
        """获取基准价格"""
        if df is None or df.empty:
            return None
        match = df[df["date"] == date]
        if not match.empty:
            return float(match.iloc[0]["close"])
        before = df[df["date"] <= date]
        if not before.empty:
            return float(before.iloc[-1]["close"])
        return None

    def _calc_current_allocation(
        self, cash: float, holdings: dict, total_equity: float
    ) -> dict:
        """计算当前资产配置比例"""
        if total_equity <= 0:
            return {"stock": 0, "bond": 0, "cash": 100}

        stock_value = sum(
            h["value"] for s, h in holdings.items()
            if not s.startswith("511")  # 非债券ETF
        )
        bond_value = sum(
            h["value"] for s, h in holdings.items()
            if s.startswith("511")  # 债券ETF
        )

        return {
            "stock": round(stock_value / total_equity * 100, 1),
            "bond": round(bond_value / total_equity * 100, 1),
            "cash": round(cash / total_equity * 100, 1),
        }

    def _calculate_summary(
        self,
        equity_records: list,
        benchmark_records: list,
        req: SWCSBacktestRequest,
        erp_latest: float,
        allocation_latest: dict,
        guardrail_count: int,
        rebalance_count: int,
    ) -> SWCSSummary:
        """计算回测绩效摘要"""
        init_cap = req.initialCapital
        if not equity_records:
            return self._empty_summary(req)

        equities = [e[1] for e in equity_records]
        final_equity = equities[-1]

        # 总收益率
        total_return = (final_equity - init_cap) / init_cap * 100

        # 年化收益率 (CAGR)
        try:
            d1 = datetime.strptime(req.startDate, "%Y-%m-%d")
            d2 = datetime.strptime(req.endDate, "%Y-%m-%d")
            years = max((d2 - d1).days / 365.25, 0.5)
        except Exception:
            years = 3.0
        cagr = ((final_equity / init_cap) ** (1.0 / years) - 1.0) * 100 if total_return > -99 else -99

        # 最大回撤
        eq_arr = np.array(equities)
        running_max = np.maximum.accumulate(eq_arr)
        drawdowns = (eq_arr - running_max) / (running_max + 1e-9) * 100
        max_drawdown = float(np.min(drawdowns))

        # 夏普比率 (无风险利率 2.5%)
        if len(equities) > 1:
            returns = np.diff(eq_arr) / eq_arr[:-1]
            std = np.std(returns)
            if std > 1e-8:
                # 假设月度数据
                periods_per_year = 12 if len(returns) < 200 else 252
                mean_ret = np.mean(returns)
                sharpe = (mean_ret * periods_per_year - 0.025) / (std * np.sqrt(periods_per_year))
            else:
                sharpe = 1.5
        else:
            sharpe = 0.0

        # Calmar 比率
        calmar = abs(cagr / max_drawdown) if max_drawdown < -0.1 else cagr / 5.0

        # 月度胜率
        monthly_returns = np.diff(eq_arr) / eq_arr[:-1]
        win_months = np.sum(monthly_returns > 0)
        win_rate = (win_months / len(monthly_returns) * 100) if len(monthly_returns) > 0 else 50

        # vs 沪深300
        if benchmark_records and len(benchmark_records) > 1:
            bench_return = (benchmark_records[-1][1] - benchmark_records[0][1]) / benchmark_records[0][1] * 100
            vs_csi300 = total_return - bench_return
        else:
            vs_csi300 = 0.0

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        return SWCSSummary(
            totalReturn=round(total_return, 1),
            annualReturn=round(cagr, 1),
            maxDrawdown=round(max_drawdown, 1),
            sharpe=round(float(sharpe), 2),
            calmar=round(calmar, 2),
            winRate=round(float(win_rate), 1),
            currentERP=round(erp_latest, 2),
            currentAllocation=allocation_latest,
            vsCsi300=round(vs_csi300, 1),
            totalRebalances=rebalance_count,
            guardrailTriggers=guardrail_count,
            lastRunAt=now_str,
        )

    def _build_curves(
        self,
        equity_records: list[tuple[str, float]],
        benchmark_records: list[tuple[str, float]],
    ) -> tuple[list[CurvePoint], list[CurvePoint], list[CurvePoint]]:
        """构建净值/回撤/基准曲线 (含降采样)"""
        if not equity_records:
            return [], [], []

        eq_df = pd.DataFrame(equity_records, columns=["date", "equity"])
        eq_arr = eq_df["equity"].values
        running_max = np.maximum.accumulate(eq_arr)
        eq_df["drawdown"] = (eq_arr - running_max) / (running_max + 1e-9) * 100

        # 降采样到 120 个点
        step = max(1, len(eq_df) // 120)
        sampled = eq_df.iloc[::step].copy()
        if sampled.iloc[-1]["date"] != eq_df.iloc[-1]["date"]:
            sampled = pd.concat([sampled, eq_df.iloc[[-1]]])

        equity_curve = [
            CurvePoint(date=row["date"][:10], value=round(float(row["equity"]), 2))
            for _, row in sampled.iterrows()
        ]
        drawdown_curve = [
            CurvePoint(date=row["date"][:10], value=round(float(row["drawdown"]), 2))
            for _, row in sampled.iterrows()
        ]

        # 基准曲线
        bench_curve = []
        if benchmark_records:
            bench_df = pd.DataFrame(benchmark_records, columns=["date", "value"])
            step_b = max(1, len(bench_df) // 120)
            sampled_b = bench_df.iloc[::step_b].copy()
            bench_curve = [
                CurvePoint(date=row["date"][:10], value=round(float(row["value"]), 2))
                for _, row in sampled_b.iterrows()
            ]

        return equity_curve, drawdown_curve, bench_curve

    def _empty_response(self, req: SWCSBacktestRequest) -> SWCSBacktestResponse:
        """数据不足时的兜底返回"""
        return SWCSBacktestResponse(
            summary=self._empty_summary(req),
            equityCurve=[],
            drawdownCurve=[],
            benchmarkCurve=[],
            allocationHistory=[],
            factorScores=[],
            trades=[],
            guardrailEvents=[],
        )

    def _empty_summary(self, req: SWCSBacktestRequest) -> SWCSSummary:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        return SWCSSummary(
            totalReturn=0, annualReturn=0, maxDrawdown=0,
            sharpe=0, calmar=0, winRate=0,
            currentERP=0, currentAllocation={"stock": 0, "bond": 0, "cash": 100},
            vsCsi300=0, totalRebalances=0, guardrailTriggers=0,
            lastRunAt=now_str,
        )


# 单例
swcs_engine = SWCSEngine()
