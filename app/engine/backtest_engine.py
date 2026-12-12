from datetime import datetime
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from app.schemas.quant import (
    BacktestRequest,
    BacktestResponse,
    BacktestSummary,
    CurvePoint,
    TradeRecord,
)
from app.engine.indicators import calculate_sma, calculate_rsi, calculate_drawdown, calculate_return_audit
from app.services.market_data import MarketDataUnavailableError, market_data_service


class BacktestEngine:
    """量化回测执行引擎（基于真实公开指数行情，支持 T+1 开盘成交、手续费与移动止损）"""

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

        # 2. 按策略类型执行撮合模拟，保留全量交易与全量每日净值用于准确绩效计算
        strategy_note = ""
        if req.strategyType == "sentiment-dca":
            all_trades, equity_df, total_fees, strategy_note = self._simulate_sentiment_dca(
                df, req, cfg.symbol
            )
        else:
            df = self._generate_signals(df, req.strategyType)
            all_trades, equity_df, total_fees = self._simulate_trading(df, req, cfg.symbol)
            exec_label = "T+1 开盘成交" if req.executionMode == "next_open" else "当日收盘成交"
            trail_label = f" · 移动止损 {req.trailingStop:g}%" if req.trailingStop > 0 else ""
            strategy_note = f"{exec_label} · 单边费率 {req.feeRate:g}%{trail_label}"

        # 3. 基于全量未抽样序列计算绩效指标
        summary = self._calculate_metrics(
            all_trades=all_trades,
            equity_df=equity_df,
            total_fees=total_fees,
            req=req,
            symbol_name=cfg.name,
            market=cfg.market,
            data_source=source,
            actual_start=str(df.iloc[0]["date"]),
            actual_end=str(df.iloc[-1]["date"]),
            strategy_note=strategy_note,
        )

        # 4. 仅对返回前端绘图的曲线抽样（约 120 个点，强制保留终点）
        equity_curve, drawdown_curve, benchmark_curve = self._downsample_curves(equity_df, max_points=120)

        return BacktestResponse(
            summary=summary,
            equityCurve=equity_curve,
            drawdownCurve=drawdown_curve,
            benchmarkCurve=benchmark_curve,
            trades=all_trades[-100:],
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
            # 右侧企稳确认：从 <= 32 向上突破 32 买入；从 >= 68 向下跌破 68 止盈
            rsi_buy = (df["rsi"] > 32) & (df["rsi"].shift(1) <= 32)
            rsi_sell = (df["rsi"] < 68) & (df["rsi"].shift(1) >= 68)
            df.loc[rsi_buy, "signal"] = 1
            df.loc[rsi_buy, "signal_note"] = "RSI超卖回升确认(上穿32)"
            df.loc[rsi_sell, "signal"] = -1
            df.loc[rsi_sell, "signal_note"] = "RSI超买回落止盈(下穿68)"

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
    ) -> Tuple[List[TradeRecord], pd.DataFrame, float]:
        """模拟单资产信号交易（支持 T+1 开盘成交、手续费与移动止损）"""
        cash = float(req.initialCapital)
        holding_qty = 0.0
        entry_price = 0.0
        cost_basis = 0.0
        peak_price = 0.0
        total_fees = 0.0
        trades: List[TradeRecord] = []
        equity_records = []
        trade_id = 1

        position_ratio = req.positionRatio / 100.0
        take_profit = req.takeProfit / 100.0
        stop_loss = req.stopLoss / 100.0
        trailing_stop = req.trailingStop / 100.0
        fee_rate = req.feeRate / 100.0
        next_open_mode = (req.executionMode or "next_open") == "next_open"
        first_close = float(df.iloc[0]["close"]) or 1.0

        pending_signal = 0
        pending_note = ""

        def execute_buy(exec_price: float, exec_date: str, note: str) -> None:
            nonlocal cash, holding_qty, entry_price, cost_basis, peak_price, total_fees, trade_id
            if holding_qty > 0 or exec_price <= 0:
                return
            alloc_cash = cash * position_ratio
            if alloc_cash <= 100.0:
                return
            fee = alloc_cash * fee_rate
            net_alloc = alloc_cash - fee
            if net_alloc <= 0:
                return
            holding_qty = net_alloc / exec_price
            cash -= alloc_cash
            entry_price = exec_price
            cost_basis = alloc_cash
            peak_price = exec_price
            total_fees += fee
            trades.append(
                TradeRecord(
                    id=trade_id,
                    time=exec_date,
                    side="BUY",
                    symbol=canonical_symbol,
                    price=round(exec_price, 2),
                    quantity=round(holding_qty, 4),
                    pnl=0.0,
                    note=note or "多头信号进场",
                )
            )
            trade_id += 1

        def execute_sell(exec_price: float, exec_date: str, note: str) -> None:
            nonlocal cash, holding_qty, entry_price, cost_basis, peak_price, total_fees, trade_id
            if holding_qty <= 0 or exec_price <= 0:
                return
            gross = holding_qty * exec_price
            fee = gross * fee_rate
            net_proceeds = gross - fee
            pnl = net_proceeds - cost_basis
            cash += net_proceeds
            total_fees += fee
            trades.append(
                TradeRecord(
                    id=trade_id,
                    time=exec_date,
                    side="SELL",
                    symbol=canonical_symbol,
                    price=round(exec_price, 2),
                    quantity=round(holding_qty, 4),
                    pnl=round(pnl, 2),
                    note=note or "离场信号触发",
                )
            )
            trade_id += 1
            holding_qty = 0.0
            entry_price = 0.0
            cost_basis = 0.0
            peak_price = 0.0

        for _, row in df.iterrows():
            current_date = str(row["date"])
            open_price = float(row["open"]) if pd.notna(row["open"]) and float(row["open"]) > 0 else float(row["close"])
            current_price = float(row["close"])
            signal = int(row["signal"])
            note = str(row["signal_note"])

            # 1. T+1 开盘执行上一交易日收盘产生的信号
            if next_open_mode and pending_signal != 0:
                if pending_signal == -1 and holding_qty > 0:
                    execute_sell(open_price, current_date, pending_note)
                elif pending_signal == 1 and holding_qty == 0:
                    execute_buy(open_price, current_date, pending_note)
                pending_signal = 0
                pending_note = ""

            # 2. 基于当日收盘价评估风控止盈/止损/移动止损与策略信号
            intent_signal = 0
            intent_note = ""

            if holding_qty > 0 and entry_price > 0:
                peak_price = max(peak_price, current_price)
                pnl_pct = (current_price - entry_price) / entry_price
                drawdown_from_peak = (peak_price - current_price) / peak_price if peak_price > 0 else 0.0

                if take_profit > 0 and pnl_pct >= take_profit:
                    intent_signal = -1
                    intent_note = f"达到止盈线 (+{req.takeProfit:g}%)"
                elif stop_loss > 0 and pnl_pct <= -stop_loss:
                    intent_signal = -1
                    intent_note = f"触发固定止损 (-{req.stopLoss:g}%)"
                elif trailing_stop > 0 and drawdown_from_peak >= trailing_stop:
                    intent_signal = -1
                    intent_note = f"触发移动止损 (自高点回撤 {drawdown_from_peak * 100:.1f}%)"
                elif signal == -1:
                    intent_signal = -1
                    intent_note = note or "离场信号触发"
            elif holding_qty == 0 and signal == 1:
                intent_signal = 1
                intent_note = note or "多头信号进场"

            # 3. 根据成交模式决定当日收盘立刻执行还是挂单次日开盘执行
            if intent_signal != 0:
                if next_open_mode:
                    pending_signal = intent_signal
                    pending_note = intent_note
                else:
                    if intent_signal == -1:
                        execute_sell(current_price, current_date, intent_note)
                    elif intent_signal == 1:
                        execute_buy(current_price, current_date, intent_note)

            total_equity = cash + (holding_qty * current_price)
            bench_equity = req.initialCapital * (current_price / first_close)
            equity_records.append((current_date, total_equity, bench_equity))

        equity_df = pd.DataFrame(equity_records, columns=["date", "equity", "benchmark"])
        equity_df["drawdown"] = calculate_drawdown(equity_df["equity"])
        return trades, equity_df, total_fees

    def _simulate_sentiment_dca(
        self, df: pd.DataFrame, req: BacktestRequest, canonical_symbol: str
    ) -> Tuple[List[TradeRecord], pd.DataFrame, float, str]:
        """情绪逆向定投：结合 CNN 贪婪指数(FNG)与 VIX 恐慌指数动态调节定投倍率与高估止盈"""
        fng_df: Optional[pd.DataFrame] = None
        vix_df: Optional[pd.DataFrame] = None

        try:
            fng_df, _ = market_data_service.get_historical_bars(
                symbol="FNG", timeframe="1D", start_date=req.startDate, end_date=req.endDate
            )
        except MarketDataUnavailableError:
            fng_df = None

        try:
            vix_df, _ = market_data_service.get_historical_bars(
                symbol="VIX", timeframe="1D", start_date=req.startDate, end_date=req.endDate
            )
        except MarketDataUnavailableError:
            vix_df = None

        if (fng_df is None or fng_df.empty) and (vix_df is None or vix_df.empty):
            raise MarketDataUnavailableError(
                "FNG/VIX",
                "情绪逆向定投所需的 FNG 贪婪指数与 VIX 恐慌指数公开行情当前均不可用",
            )

        work = df.copy()
        work["dt"] = pd.to_datetime(work["date"])
        work = work.sort_values("dt").reset_index(drop=True)

        if fng_df is not None and not fng_df.empty:
            fng_clean = fng_df[["date", "close"]].rename(columns={"close": "fng"}).copy()
            fng_clean["dt"] = pd.to_datetime(fng_clean["date"])
            fng_clean = fng_clean.sort_values("dt")[["dt", "fng"]]
            work = pd.merge_asof(
                work, fng_clean, on="dt", direction="backward", tolerance=pd.Timedelta("7D")
            )
        else:
            work["fng"] = np.nan

        if vix_df is not None and not vix_df.empty:
            vix_clean = vix_df[["date", "close"]].rename(columns={"close": "vix"}).copy()
            vix_clean["dt"] = pd.to_datetime(vix_clean["date"])
            vix_clean = vix_clean.sort_values("dt")[["dt", "vix"]]
            work = pd.merge_asof(
                work, vix_clean, on="dt", direction="backward", tolerance=pd.Timedelta("7D")
            )
        else:
            work["vix"] = np.nan

        tf = (req.timeframe or "1D").upper()
        interval = req.dcaIntervalDays if tf == "1D" else max(1, round(req.dcaIntervalDays / 5)) if tf == "1W" else 1
        expected_slots = max(4, len(work) // max(1, interval))
        base_tranche = float(req.initialCapital) * (req.positionRatio / 100.0) / expected_slots

        cash = float(req.initialCapital)
        holding_qty = 0.0
        cost_basis = 0.0
        total_fees = 0.0
        trades: List[TradeRecord] = []
        equity_records = []
        trade_id = 1

        fee_rate = req.feeRate / 100.0
        next_open_mode = (req.executionMode or "next_open") == "next_open"
        first_close = float(work.iloc[0]["close"]) or 1.0

        covered_dates: List[str] = []
        total_dca_slots = 0
        pending_action: Optional[Tuple[str, float, str]] = None  # ("BUY", alloc_target, note) or ("TRIM", trim_ratio, note)

        def execute_dca_buy(exec_price: float, exec_date: str, target_cash: float, note: str) -> None:
            nonlocal cash, holding_qty, cost_basis, total_fees, trade_id
            alloc = min(cash, target_cash)
            if alloc <= 100.0 or exec_price <= 0:
                return
            fee = alloc * fee_rate
            net_alloc = alloc - fee
            if net_alloc <= 0:
                return
            qty = net_alloc / exec_price
            cash -= alloc
            holding_qty += qty
            cost_basis += alloc
            total_fees += fee
            trades.append(
                TradeRecord(
                    id=trade_id,
                    time=exec_date,
                    side="BUY",
                    symbol=canonical_symbol,
                    price=round(exec_price, 2),
                    quantity=round(qty, 4),
                    pnl=0.0,
                    note=note,
                )
            )
            trade_id += 1

        def execute_dca_trim(exec_price: float, exec_date: str, trim_ratio: float, note: str) -> None:
            nonlocal cash, holding_qty, cost_basis, total_fees, trade_id
            if holding_qty <= 0 or exec_price <= 0:
                return
            sell_qty = holding_qty * trim_ratio
            sold_cost = cost_basis * trim_ratio
            gross = sell_qty * exec_price
            fee = gross * fee_rate
            net_proceeds = gross - fee
            pnl = net_proceeds - sold_cost
            cash += net_proceeds
            holding_qty -= sell_qty
            cost_basis = max(0.0, cost_basis - sold_cost)
            total_fees += fee
            if holding_qty < 1e-8:
                holding_qty = 0.0
                cost_basis = 0.0
            trades.append(
                TradeRecord(
                    id=trade_id,
                    time=exec_date,
                    side="SELL",
                    symbol=canonical_symbol,
                    price=round(exec_price, 2),
                    quantity=round(sell_qty, 4),
                    pnl=round(pnl, 2),
                    note=note,
                )
            )
            trade_id += 1

        for idx, row in work.iterrows():
            current_date = str(row["date"])
            open_price = float(row["open"]) if pd.notna(row["open"]) and float(row["open"]) > 0 else float(row["close"])
            current_price = float(row["close"])

            if next_open_mode and pending_action is not None:
                act_type, act_val, act_note = pending_action
                if act_type == "BUY":
                    execute_dca_buy(open_price, current_date, act_val, act_note)
                elif act_type == "TRIM":
                    execute_dca_trim(open_price, current_date, act_val, act_note)
                pending_action = None

            if idx % interval == 0:
                total_dca_slots += 1
                fng_val: Optional[float] = float(row["fng"]) if pd.notna(row["fng"]) else None
                vix_val: Optional[float] = float(row["vix"]) if pd.notna(row["vix"]) else None

                tags: List[str] = []
                if fng_val is not None:
                    tags.append(f"FNG={fng_val:.1f}")
                if vix_val is not None:
                    tags.append(f"VIX={vix_val:.1f}")
                tag_str = ", ".join(tags)

                if fng_val is not None or vix_val is not None:
                    covered_dates.append(current_date)
                    if (fng_val is not None and fng_val < 25) or (vix_val is not None and vix_val > 25):
                        action: Optional[Tuple[str, float, str]] = (
                            "BUY",
                            base_tranche * 2.0,
                            f"极度恐惧加倍定投 2.0x ({tag_str})",
                        )
                    elif (fng_val is not None and fng_val < 40) or (vix_val is not None and vix_val > 20):
                        action = (
                            "BUY",
                            base_tranche * 1.5,
                            f"恐惧区间加码定投 1.5x ({tag_str})",
                        )
                    elif fng_val is not None and fng_val > 75:
                        action = (
                            ("TRIM", 0.25, f"极度贪婪分批止盈 25% ({tag_str})")
                            if holding_qty > 0
                            else None
                        )
                    elif fng_val is not None and fng_val > 65:
                        action = (
                            "BUY",
                            base_tranche * 0.5,
                            f"贪婪区间减速定投 0.5x ({tag_str})",
                        )
                    else:
                        action = (
                            "BUY",
                            base_tranche * 1.0,
                            f"中性区间常规定投 1.0x ({tag_str})",
                        )
                else:
                    action = (
                        "BUY",
                        base_tranche * 1.0,
                        "常规周期定投 1.0x (历史情绪数据未覆盖)",
                    )

                if action is not None:
                    if next_open_mode:
                        pending_action = action
                    else:
                        act_type, act_val, act_note = action
                        if act_type == "BUY":
                            execute_dca_buy(current_price, current_date, act_val, act_note)
                        elif act_type == "TRIM":
                            execute_dca_trim(current_price, current_date, act_val, act_note)

            total_equity = cash + (holding_qty * current_price)
            bench_equity = req.initialCapital * (current_price / first_close)
            equity_records.append((current_date, total_equity, bench_equity))

        equity_df = pd.DataFrame(equity_records, columns=["date", "equity", "benchmark"])
        equity_df["drawdown"] = calculate_drawdown(equity_df["equity"])

        exec_label = "T+1 开盘成交" if next_open_mode else "当日收盘成交"
        if covered_dates:
            cov_text = (
                f"情绪信号全区间覆盖 {covered_dates[0]} ~ {covered_dates[-1]} ({len(covered_dates)}/{total_dca_slots} 期)"
                if len(covered_dates) >= total_dca_slots
                else f"情绪信号覆盖 {covered_dates[0]} ~ {covered_dates[-1]} ({len(covered_dates)}/{total_dca_slots} 期)，其余区间按 1.0x 常规周期定投"
            )
        else:
            cov_text = f"所选时间段超出公开情绪数据范围（CNN FNG/VIX 约覆盖近 1 年），已按 1.0x 常规周期定投 ({total_dca_slots} 期)"
        strategy_note = f"{cov_text} · {exec_label} · 单边费率 {req.feeRate:g}%"
        return trades, equity_df, total_fees, strategy_note

    def _downsample_curves(
        self, equity_df: pd.DataFrame, max_points: int = 120
    ) -> Tuple[List[CurvePoint], List[CurvePoint], List[CurvePoint]]:
        step = max(1, len(equity_df) // max_points)
        sampled_df = equity_df.iloc[::step].copy()
        if sampled_df.iloc[-1]["date"] != equity_df.iloc[-1]["date"]:
            sampled_df = pd.concat([sampled_df, equity_df.iloc[[-1]]])

        equity_curve = [
            CurvePoint(date=str(row["date"])[:10], value=round(float(row["equity"]), 2))
            for _, row in sampled_df.iterrows()
        ]
        drawdown_curve = [
            CurvePoint(date=str(row["date"])[:10], value=round(float(row["drawdown"]), 2))
            for _, row in sampled_df.iterrows()
        ]
        benchmark_curve = [
            CurvePoint(date=str(row["date"])[:10], value=round(float(row["benchmark"]), 2))
            for _, row in sampled_df.iterrows()
        ]
        return equity_curve, drawdown_curve, benchmark_curve

    def _calculate_metrics(
        self,
        all_trades: List[TradeRecord],
        equity_df: pd.DataFrame,
        total_fees: float,
        req: BacktestRequest,
        symbol_name: str,
        market: str,
        data_source: str,
        actual_start: str,
        actual_end: str,
        strategy_note: str,
    ) -> BacktestSummary:
        init_cap = float(req.initialCapital)
        final_equity = float(equity_df.iloc[-1]["equity"]) if not equity_df.empty else init_cap
        final_bench = float(equity_df.iloc[-1]["benchmark"]) if not equity_df.empty else init_cap

        total_return = (final_equity - init_cap) / init_cap * 100.0
        benchmark_return = (final_bench - init_cap) / init_cap * 100.0
        excess_return = total_return - benchmark_return

        try:
            d1 = datetime.strptime(actual_start[:10], "%Y-%m-%d")
            d2 = datetime.strptime(actual_end[:10], "%Y-%m-%d")
            days = max((d2 - d1).days, 30)
        except Exception:
            days = 365
        annual_return = (
            ((1.0 + total_return / 100.0) ** (365.0 / days) - 1.0) * 100.0
            if total_return > -99.0
            else -99.0
        )

        # 全量日序列精确计算最大回撤、夏普比率与卡玛比率
        equities = equity_df["equity"].astype(float).to_numpy()
        max_drawdown = float(equity_df["drawdown"].min()) if not equity_df.empty else 0.0

        tf = (req.timeframe or "1D").upper()
        periods_per_year = 52 if tf == "1W" else 12 if tf == "1M" else 252
        period_returns = np.diff(equities) / equities[:-1] if len(equities) > 1 else np.array([0.0])
        std = float(np.std(period_returns, ddof=1)) if len(period_returns) > 1 else 0.0
        if std > 1e-8:
            mean_ret = float(np.mean(period_returns))
            sharpe = (mean_ret * periods_per_year - 0.02) / (std * np.sqrt(periods_per_year))
        else:
            sharpe = 0.0

        calmar = (annual_return / abs(max_drawdown)) if max_drawdown < -0.1 else 0.0

        closed_trades = [t for t in all_trades if t.side == "SELL"]
        win_trades = [t for t in closed_trades if t.pnl > 0]
        loss_trades = [t for t in closed_trades if t.pnl < 0]

        win_rate = (len(win_trades) / len(closed_trades) * 100.0) if closed_trades else 0.0
        total_win = sum(t.pnl for t in win_trades)
        total_loss = abs(sum(t.pnl for t in loss_trades))
        profit_factor = (total_win / total_loss) if total_loss > 0 else (2.0 if total_win > 0 else 0.0)

        trade_count = len(all_trades) if req.strategyType == "sentiment-dca" else len(closed_trades)
        audit = calculate_return_audit(period_returns, periods_per_year=periods_per_year)

        return BacktestSummary(
            totalReturn=round(total_return, 1),
            annualReturn=round(annual_return, 1),
            maxDrawdown=round(max_drawdown, 1),
            sharpe=round(float(sharpe), 2),
            calmar=round(float(calmar), 2),
            winRate=round(win_rate, 1),
            trades=trade_count,
            profitFactor=round(profit_factor, 2),
            totalFees=round(total_fees, 2),
            lastRunAt=datetime.now().strftime("%Y-%m-%d %H:%M"),
            benchmarkReturn=round(benchmark_return, 1),
            excessReturn=round(excess_return, 1),
            symbolName=symbol_name,
            market=market,
            dataSource=data_source,
            actualStartDate=actual_start,
            actualEndDate=actual_end,
            strategyNote=strategy_note,
            sharpeTStat=audit["sharpeTStat"],
            probabilisticSharpePct=audit["probabilisticSharpePct"],
            cvar95Pct=audit["cvar95Pct"],
            auditStatus=audit["auditStatus"],
            auditLabel=audit["auditLabel"],
        )


backtest_engine = BacktestEngine()
