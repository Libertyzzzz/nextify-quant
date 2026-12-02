from datetime import datetime
import numpy as np
import pandas as pd
from typing import List, Tuple

from app.schemas.quant import (
    BacktestRequest,
    BacktestResponse,
    BacktestSummary,
    CurvePoint,
    TradeRecord,
)
from app.engine.indicators import calculate_sma, calculate_rsi, calculate_drawdown
from app.services.market_data import MarketDataUnavailableError, market_data_service


class BacktestEngine:
    """量化回测执行引擎（基于真实公开指数行情，支持基准对比）"""

    def run(self, req: BacktestRequest) -> BacktestResponse:
        cfg = market_data_service.resolve_config(req.symbol)

        # 1. 获取标的历史行情 K 线 (无数据时抛出 MarketDataUnavailableError，绝不伪造)
        df, source = market_data_service.get_historical_bars(
            symbol=cfg.symbol,
            timeframe=req.timeframe,
            start_date=req.startDate,
            end_date=req.endDate,
        )

        min_bars = 35 if (req.timeframe or "1D").upper() == "1D" else 15
        if df.empty or len(df) < min_bars:
            raise MarketDataUnavailableError(
                cfg.symbol,
                f"{cfg.name} 在所选区间内有效 K 线不足 ({len(df)} 条，至少需要 {min_bars} 条，建议拉长起止时间)",
            )

        # 2. 生成买卖信号
        df = self._generate_signals(df, req.strategyType)

        # 3. 撮合回测逻辑
        trades, equity_curve_points, drawdown_curve_points, benchmark_curve_points = (
            self._simulate_trading(df, req, cfg.symbol)
        )

        # 4. 计算绩效汇总指标
        summary = self._calculate_metrics(
            trades=trades,
            equity_points=equity_curve_points,
            benchmark_points=benchmark_curve_points,
            req=req,
            symbol_name=cfg.name,
            market=cfg.market,
            data_source=source,
            actual_start=str(df.iloc[0]["date"]),
            actual_end=str(df.iloc[-1]["date"]),
        )

        return BacktestResponse(
            summary=summary,
            equityCurve=equity_curve_points,
            drawdownCurve=drawdown_curve_points,
            benchmarkCurve=benchmark_curve_points,
            trades=trades,
        )

    def _generate_signals(self, df: pd.DataFrame, strategy_type: str) -> pd.DataFrame:
        """根据策略类型计算信号：1为做多，-1为平多，0为持仓不变"""
        df = df.copy()
        df["signal"] = 0
        df["signal_note"] = ""

        if strategy_type == "ma-cross":
            df["ma_fast"] = calculate_sma(df["close"], 10)
            df["ma_slow"] = calculate_sma(df["close"], 30)
            crossover = (df["ma_fast"] > df["ma_slow"]) & (df["ma_fast"].shift(1) <= df["ma_slow"].shift(1))
            crossunder = (df["ma_fast"] < df["ma_slow"]) & (df["ma_fast"].shift(1) >= df["ma_slow"].shift(1))
            df.loc[crossover, "signal"] = 1
            df.loc[crossover, "signal_note"] = "MA10金叉上穿MA30"
            df.loc[crossunder, "signal"] = -1
            df.loc[crossunder, "signal_note"] = "MA10死叉下穿MA30"

        elif strategy_type == "momentum":
            df["high_20"] = df["high"].shift(1).rolling(20).max()
            df["low_20"] = df["low"].shift(1).rolling(20).min()
            breakout_up = df["close"] > df["high_20"]
            breakout_down = df["close"] < df["low_20"]
            df.loc[breakout_up, "signal"] = 1
            df.loc[breakout_up, "signal_note"] = "突破前20期高点"
            df.loc[breakout_down, "signal"] = -1
            df.loc[breakout_down, "signal_note"] = "跌破前20期低点止损"

        elif strategy_type == "rsi":
            df["rsi"] = calculate_rsi(df["close"], 14)
            rsi_buy = (df["rsi"] < 32) & (df["rsi"].shift(1) >= 32)
            rsi_sell = (df["rsi"] > 68) & (df["rsi"].shift(1) <= 68)
            df.loc[rsi_buy, "signal"] = 1
            df.loc[rsi_buy, "signal_note"] = "RSI超卖拐头反弹"
            df.loc[rsi_sell, "signal"] = -1
            df.loc[rsi_sell, "signal_note"] = "RSI超买高位钝化"

        else:
            df["ma_fast"] = calculate_sma(df["close"], 12)
            df["rsi"] = calculate_rsi(df["close"], 14)
            custom_buy = (df["close"] > df["ma_fast"]) & (df["rsi"] > 45) & (df["rsi"] < 65)
            custom_sell = (df["close"] < df["ma_fast"]) | (df["rsi"] > 75)
            df.loc[custom_buy, "signal"] = 1
            df.loc[custom_buy, "signal_note"] = "多因子共振建仓"
            df.loc[custom_sell, "signal"] = -1
            df.loc[custom_sell, "signal_note"] = "趋势反转或因子背离"

        return df

    def _simulate_trading(
        self, df: pd.DataFrame, req: BacktestRequest, canonical_symbol: str
    ) -> Tuple[List[TradeRecord], List[CurvePoint], List[CurvePoint], List[CurvePoint]]:
        """模拟交易执行与持仓管理，并同步生成买入持有基准曲线"""
        cash = req.initialCapital
        holding_qty = 0.0
        entry_price = 0.0
        trades: List[TradeRecord] = []
        equity_records = []
        trade_id = 1

        position_ratio = req.positionRatio / 100.0
        take_profit = req.takeProfit / 100.0
        stop_loss = req.stopLoss / 100.0
        first_close = float(df.iloc[0]["close"]) or 1.0

        for _, row in df.iterrows():
            current_price = float(row["close"])
            current_date = str(row["date"])
            signal = int(row["signal"])
            note = str(row["signal_note"])

            if holding_qty > 0:
                pnl_pct = (current_price - entry_price) / entry_price
                if take_profit > 0 and pnl_pct >= take_profit:
                    pnl = (current_price - entry_price) * holding_qty
                    cash += holding_qty * current_price
                    trades.append(
                        TradeRecord(
                            id=trade_id,
                            time=current_date,
                            side="SELL",
                            symbol=canonical_symbol,
                            price=round(current_price, 2),
                            quantity=round(holding_qty, 4),
                            pnl=round(pnl, 2),
                            note=f"达到止盈线 (+{req.takeProfit}%)",
                        )
                    )
                    trade_id += 1
                    holding_qty = 0.0
                    entry_price = 0.0
                elif stop_loss > 0 and pnl_pct <= -stop_loss:
                    pnl = (current_price - entry_price) * holding_qty
                    cash += holding_qty * current_price
                    trades.append(
                        TradeRecord(
                            id=trade_id,
                            time=current_date,
                            side="SELL",
                            symbol=canonical_symbol,
                            price=round(current_price, 2),
                            quantity=round(holding_qty, 4),
                            pnl=round(pnl, 2),
                            note=f"触发止损线 (-{req.stopLoss}%)",
                        )
                    )
                    trade_id += 1
                    holding_qty = 0.0
                    entry_price = 0.0

            if signal == 1 and holding_qty == 0:
                alloc_cash = cash * position_ratio
                if alloc_cash > 100:
                    holding_qty = alloc_cash / current_price
                    cash -= alloc_cash
                    entry_price = current_price
                    trades.append(
                        TradeRecord(
                            id=trade_id,
                            time=current_date,
                            side="BUY",
                            symbol=canonical_symbol,
                            price=round(current_price, 2),
                            quantity=round(holding_qty, 4),
                            pnl=0.0,
                            note=note or "多头信号进场",
                        )
                    )
                    trade_id += 1
            elif signal == -1 and holding_qty > 0:
                pnl = (current_price - entry_price) * holding_qty
                cash += holding_qty * current_price
                trades.append(
                    TradeRecord(
                        id=trade_id,
                        time=current_date,
                        side="SELL",
                        symbol=canonical_symbol,
                        price=round(current_price, 2),
                        quantity=round(holding_qty, 4),
                        pnl=round(pnl, 2),
                        note=note or "离场信号触发",
                    )
                )
                trade_id += 1
                holding_qty = 0.0
                entry_price = 0.0

            total_equity = cash + (holding_qty * current_price)
            bench_equity = req.initialCapital * (current_price / first_close)
            equity_records.append((current_date, total_equity, bench_equity))

        equity_df = pd.DataFrame(equity_records, columns=["date", "equity", "benchmark"])
        equity_df["drawdown"] = calculate_drawdown(equity_df["equity"])

        step = max(1, len(equity_df) // 90)
        sampled_df = equity_df.iloc[::step].copy()
        if sampled_df.iloc[-1]["date"] != equity_df.iloc[-1]["date"]:
            sampled_df = pd.concat([sampled_df, equity_df.iloc[[-1]]])

        equity_curve = [
            CurvePoint(date=row["date"][:10], value=round(float(row["equity"]), 2))
            for _, row in sampled_df.iterrows()
        ]
        drawdown_curve = [
            CurvePoint(date=row["date"][:10], value=round(float(row["drawdown"]), 2))
            for _, row in sampled_df.iterrows()
        ]
        benchmark_curve = [
            CurvePoint(date=row["date"][:10], value=round(float(row["benchmark"]), 2))
            for _, row in sampled_df.iterrows()
        ]

        return trades[-50:], equity_curve, drawdown_curve, benchmark_curve

    def _calculate_metrics(
        self,
        trades: List[TradeRecord],
        equity_points: List[CurvePoint],
        benchmark_points: List[CurvePoint],
        req: BacktestRequest,
        symbol_name: str,
        market: str,
        data_source: str,
        actual_start: str,
        actual_end: str,
    ) -> BacktestSummary:
        init_cap = req.initialCapital
        final_equity = equity_points[-1].value if equity_points else init_cap
        final_bench = benchmark_points[-1].value if benchmark_points else init_cap

        total_return = (final_equity - init_cap) / init_cap * 100.0
        benchmark_return = (final_bench - init_cap) / init_cap * 100.0
        excess_return = total_return - benchmark_return

        try:
            d1 = datetime.strptime(actual_start, "%Y-%m-%d")
            d2 = datetime.strptime(actual_end, "%Y-%m-%d")
            days = max((d2 - d1).days, 30)
        except Exception:
            days = 365
        annual_return = (
            ((1 + total_return / 100.0) ** (365.0 / days) - 1.0) * 100.0
            if total_return > -99
            else -99.0
        )

        equities = np.array([p.value for p in equity_points])
        running_max = np.maximum.accumulate(equities)
        dds = (equities - running_max) / (running_max + 1e-9) * 100.0
        max_drawdown = float(np.min(dds)) if len(dds) > 0 else 0.0

        tf = (req.timeframe or "1D").upper()
        periods_per_year = 52 if tf == "1W" else 12 if tf == "1M" else 252
        period_returns = np.diff(equities) / equities[:-1] if len(equities) > 1 else np.array([0.0])
        std = np.std(period_returns)
        if std > 1e-6:
            mean_ret = np.mean(period_returns)
            sharpe = (mean_ret * periods_per_year - 0.02) / (std * np.sqrt(periods_per_year))
        else:
            sharpe = 0.0

        closed_trades = [t for t in trades if t.side == "SELL"]
        win_trades = [t for t in closed_trades if t.pnl > 0]
        loss_trades = [t for t in closed_trades if t.pnl < 0]

        win_rate = (len(win_trades) / len(closed_trades) * 100.0) if closed_trades else 0.0
        total_win = sum(t.pnl for t in win_trades)
        total_loss = abs(sum(t.pnl for t in loss_trades))
        profit_factor = (total_win / total_loss) if total_loss > 0 else (2.0 if total_win > 0 else 0.0)

        return BacktestSummary(
            totalReturn=round(total_return, 1),
            annualReturn=round(annual_return, 1),
            maxDrawdown=round(max_drawdown, 1),
            sharpe=round(float(sharpe), 2),
            winRate=round(win_rate, 1),
            trades=len(closed_trades),
            profitFactor=round(profit_factor, 2),
            lastRunAt=datetime.now().strftime("%Y-%m-%d %H:%M"),
            benchmarkReturn=round(benchmark_return, 1),
            excessReturn=round(excess_return, 1),
            symbolName=symbol_name,
            market=market,
            dataSource=data_source,
            actualStartDate=actual_start,
            actualEndDate=actual_end,
        )


backtest_engine = BacktestEngine()
