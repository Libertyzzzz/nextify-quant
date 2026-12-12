from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from app.engine.indicators import calculate_drawdown, calculate_return_audit
from app.schemas.quant import (
    CurvePoint,
    PortfolioBacktestRequest,
    PortfolioBacktestResponse,
    PortfolioHoldingItem,
    PortfolioSummary,
    PortfolioTradeRecord,
    PortfolioWeightSnapshot,
)
from app.services.market_data import IndexConfig, MarketDataUnavailableError, market_data_service


class PortfolioEngine:
    """跨市场多资产组合策略引擎（全球大类动量轮动、股金债全天候均衡、自定义股债金现配置）"""

    def run(self, req: PortfolioBacktestRequest) -> PortfolioBacktestResponse:
        is_custom = req.strategyType == "custom-allocation"

        # 1. 解析并校验组合标的池（排除非可交易宏观指标）
        cfgs: List[IndexConfig] = []
        seen = set()
        invalid_syms: List[str] = []
        for raw_sym in req.symbols:
            try:
                cfg = market_data_service.resolve_config(raw_sym)
            except MarketDataUnavailableError as e:
                invalid_syms.append(f"{raw_sym}: {e.reason}")
                continue
            if cfg.market == "MACRO" or cfg.symbol in seen:
                continue
            seen.add(cfg.symbol)
            cfgs.append(cfg)

        if invalid_syms:
            raise MarketDataUnavailableError("PORTFOLIO", "; ".join(invalid_syms))

        custom_ratios = (0.0, 0.0, 0.0, 0.0)
        if is_custom:
            total_r = req.stockRatio + req.bondRatio + req.goldRatio + req.cashRatio
            if total_r <= 0:
                raise MarketDataUnavailableError("PORTFOLIO", "股/债/黄金/现金比例之和必须大于 0")
            custom_ratios = (
                req.stockRatio / total_r,
                req.bondRatio / total_r,
                req.goldRatio / total_r,
                req.cashRatio / total_r,
            )
            w_stock, _, w_gold, _ = custom_ratios
            if w_stock > 0 and not any(c.market in ("CN", "HK", "US") for c in cfgs):
                default_eq = market_data_service.resolve_config("SH000300")
                if default_eq.symbol not in seen:
                    seen.add(default_eq.symbol)
                    cfgs.append(default_eq)
            if w_gold > 0 and not any(c.market == "GOLD" for c in cfgs):
                default_gold = market_data_service.resolve_config("XAUUSD")
                if default_gold.symbol not in seen:
                    seen.add(default_gold.symbol)
                    cfgs.append(default_gold)
            if not cfgs:
                bench_anchor = market_data_service.resolve_config(req.benchmarkSymbol)
                if bench_anchor.market != "MACRO":
                    cfgs.append(bench_anchor)
                else:
                    cfgs.append(market_data_service.resolve_config("SH000300"))
        elif len(cfgs) < 2:
            raise MarketDataUnavailableError(
                "PORTFOLIO",
                "跨市场组合至少需要选择 2 个可交易资产标的（如沪深300、恒生科技、纳指100、伦敦金）",
            )

        symbols = [c.symbol for c in cfgs]
        cfg_map: Dict[str, IndexConfig] = {c.symbol: c for c in cfgs}
        asset_names: Dict[str, str] = {c.symbol: c.name for c in cfgs}
        if is_custom:
            asset_names["BOND"] = "债券 / 利率债"
            asset_names["CASH"] = "现金 / 货币底仓"
        else:
            asset_names["CASH"] = "货币 / 现金底仓" if req.strategyType == "momentum-rotation" else "防御美债/现金"

        # 2. 计算预热期，拉取全市场日线行情与基准指数
        try:
            start_dt = datetime.strptime(req.startDate, "%Y-%m-%d")
        except Exception:
            start_dt = datetime.now() - timedelta(days=730)

        warmup_calendar_days = max(req.lookbackDays, req.trendFilterMa, 60) * 2 + 45
        warmup_start = (start_dt - timedelta(days=warmup_calendar_days)).strftime("%Y-%m-%d")

        bench_cfg = market_data_service.resolve_config(req.benchmarkSymbol)

        close_series: Dict[str, pd.Series] = {}
        open_series: Dict[str, pd.Series] = {}
        failed_msgs: List[str] = []

        for cfg in cfgs:
            try:
                df, _ = market_data_service.get_historical_bars(
                    symbol=cfg.symbol,
                    timeframe="1D",
                    start_date=warmup_start,
                    end_date=req.endDate,
                )
                if df.empty or len(df) < 30:
                    failed_msgs.append(f"{cfg.name}({cfg.symbol}) K线不足")
                    continue
                s_close = df.set_index("date")["close"].astype(float)
                s_open = df.set_index("date")["open"].astype(float)
                close_series[cfg.symbol] = s_close
                open_series[cfg.symbol] = s_open
            except MarketDataUnavailableError as e:
                failed_msgs.append(f"{cfg.name}({cfg.symbol}): {e.reason}")

        if failed_msgs:
            failed_syms = ",".join(s for s in symbols if s not in close_series) or "PORTFOLIO"
            raise MarketDataUnavailableError(
                failed_syms,
                f"以下组合标的公开数据暂不可用: {'; '.join(failed_msgs)}",
            )

        # 基准拉取（若基准不在组合池中则单独拉取，失败则降级用组合首个资产）
        bench_series: Optional[pd.Series] = None
        if bench_cfg.symbol in close_series:
            bench_series = close_series[bench_cfg.symbol]
        else:
            try:
                bdf, _ = market_data_service.get_historical_bars(
                    symbol=bench_cfg.symbol,
                    timeframe="1D",
                    start_date=warmup_start,
                    end_date=req.endDate,
                )
                if not bdf.empty:
                    bench_series = bdf.set_index("date")["close"].astype(float)
            except MarketDataUnavailableError:
                bench_series = close_series[symbols[0]]
                bench_cfg = cfg_map[symbols[0]]

        # 3. 跨市场日历对齐：绝不前向捏造未上市价格，取所有资产均已开始的共同起点
        close_raw = pd.DataFrame(close_series).sort_index()
        open_raw = pd.DataFrame(open_series).sort_index()

        first_valids = [close_raw[s].first_valid_index() for s in symbols]
        valid_starts = [idx for idx in first_valids if idx is not None]
        if not valid_starts:
            raise MarketDataUnavailableError("PORTFOLIO", "所选组合标的缺少有效历史行情")
        common_start = max(valid_starts)

        close_df = close_raw.loc[common_start:].ffill().dropna()
        open_df = open_raw.loc[close_df.index].ffill().bfill()

        active_mask = close_df.index >= req.startDate
        active_indices = np.where(active_mask)[0]
        if len(active_indices) < 25:
            raise MarketDataUnavailableError(
                "PORTFOLIO",
                f"多资产对齐后有效交易日仅 {len(active_indices)} 天（至少需要 25 天），建议拉长回测起止时间",
            )

        if bench_series is not None:
            bench_aligned = bench_series.reindex(close_df.index).ffill().bfill()
        else:
            bench_aligned = close_df[symbols[0]]

        # 债券/防御端可选拉取真实十年期美债收益率 (US10Y)
        us10y_series: Optional[pd.Series] = None
        us10y_used = False
        need_us10y = (req.strategyType == "all-weather") or (is_custom and custom_ratios[1] > 0)
        if need_us10y:
            try:
                ydf, _ = market_data_service.get_historical_bars(
                    symbol="US10Y",
                    timeframe="1D",
                    start_date=warmup_start,
                    end_date=req.endDate,
                )
                if not ydf.empty:
                    ys = ydf.set_index("date")["close"].astype(float)
                    us10y_series = ys.reindex(close_df.index).ffill().bfill()
                    us10y_used = True
            except MarketDataUnavailableError:
                us10y_series = None

        # 4. 组合撮合回测（信号产生于 t 日收盘，T+1 开盘调仓并扣除双边费率）
        active_start_idx = int(active_indices[0])
        cash = float(req.initialCapital)
        bond_value = 0.0
        shares: Dict[str, float] = {s: 0.0 for s in symbols}
        fee_rate = req.feeRate / 100.0
        default_daily_cash_rate = (req.cashYieldPct / 100.0) / 252.0
        default_daily_bond_rate = (req.bondYieldPct / 100.0) / 252.0

        trades: List[PortfolioTradeRecord] = []
        weights_history: List[PortfolioWeightSnapshot] = []
        equity_records: List[Tuple[str, float, float, float]] = []
        trade_id = 1
        total_fees = 0.0
        total_rebalances = 0

        first_bench = float(bench_aligned.iloc[active_start_idx]) or 1.0
        init_signal_idx = max(0, active_start_idx - 1)
        init_weights, _ = self._compute_target_weights(
            close_df, init_signal_idx, symbols, cfg_map, req, custom_ratios
        )
        pending_weights: Optional[Tuple[Dict[str, float], str]] = (init_weights, "组合初始建仓")

        dates = list(close_df.index)
        n_total = len(dates)

        for step, idx in enumerate(range(active_start_idx, n_total)):
            cur_date = dates[idx]

            # 4.1 每日先计提债券资产与货币底仓收益
            if step > 0:
                if bond_value > 0:
                    if us10y_series is not None and idx > 0 and pd.notna(us10y_series.iloc[idx]) and pd.notna(us10y_series.iloc[idx - 1]):
                        y_prev = float(us10y_series.iloc[idx - 1]) / 100.0
                        y_cur = float(us10y_series.iloc[idx]) / 100.0
                        # ~4年久期中长债近似总回报（票息 + 利率变动资本利得）
                        bond_ret = max(-0.03, min(0.03, (y_prev / 252.0) - 4.0 * (y_cur - y_prev)))
                    else:
                        bond_ret = default_daily_bond_rate
                    bond_value *= 1.0 + bond_ret

                if cash > 0:
                    if not is_custom and us10y_series is not None and pd.notna(us10y_series.iloc[idx]):
                        ann_y = max(0.0, min(0.12, float(us10y_series.iloc[idx]) / 100.0))
                        daily_yield = ann_y / 252.0
                    else:
                        daily_yield = default_daily_cash_rate
                    cash *= 1.0 + daily_yield

            # 4.2 T+1 开盘执行调仓指令（先卖后买）
            if pending_weights is not None:
                target_w, rebal_note = pending_weights
                exec_prices = {
                    s: (float(open_df[s].iloc[idx]) if float(open_df[s].iloc[idx]) > 0 else float(close_df[s].iloc[idx]))
                    for s in symbols
                }
                port_val = cash + bond_value + sum(shares[s] * exec_prices[s] for s in symbols)

                # 先卖出超配债券与权益/黄金资产
                if is_custom:
                    tgt_bond = port_val * target_w.get("BOND", 0.0)
                    bond_sell_delta = bond_value - tgt_bond
                    if bond_sell_delta > 50.0 and bond_value > 0:
                        sell_amt = min(bond_value, bond_sell_delta)
                        fee = sell_amt * fee_rate
                        cash += sell_amt - fee
                        bond_value = max(0.0, bond_value - sell_amt)
                        if target_w.get("BOND", 0.0) <= 0.001:
                            bond_value = 0.0
                        total_fees += fee
                        trades.append(
                            PortfolioTradeRecord(
                                id=trade_id,
                                date=cur_date,
                                side="SELL",
                                symbol="BOND",
                                name=asset_names["BOND"],
                                price=1.0,
                                amount=round(sell_amt, 2),
                                targetWeight=round(target_w.get("BOND", 0.0) * 100.0, 1),
                                note=rebal_note,
                            )
                        )
                        trade_id += 1

                for s in symbols:
                    cur_val = shares[s] * exec_prices[s]
                    tgt_val = port_val * target_w.get(s, 0.0)
                    delta = cur_val - tgt_val
                    if delta > 50.0 and shares[s] > 0:
                        sell_val = min(cur_val, delta)
                        sell_shares = sell_val / exec_prices[s]
                        fee = sell_val * fee_rate
                        cash += sell_val - fee
                        shares[s] = max(0.0, shares[s] - sell_shares)
                        if target_w.get(s, 0.0) <= 0.001:
                            shares[s] = 0.0
                        total_fees += fee
                        trades.append(
                            PortfolioTradeRecord(
                                id=trade_id,
                                date=cur_date,
                                side="SELL",
                                symbol=s,
                                name=asset_names[s],
                                price=round(exec_prices[s], 2),
                                amount=round(sell_val, 2),
                                targetWeight=round(target_w.get(s, 0.0) * 100.0, 1),
                                note=rebal_note,
                            )
                        )
                        trade_id += 1

                # 再买入低配债券与权益/黄金资产
                if is_custom:
                    tgt_bond = port_val * target_w.get("BOND", 0.0)
                    bond_buy_delta = tgt_bond - bond_value
                    if bond_buy_delta > 50.0 and cash > 50.0:
                        gross_spend = min(cash, bond_buy_delta)
                        fee = gross_spend * fee_rate
                        net_buy = gross_spend - fee
                        if net_buy > 0:
                            bond_value += net_buy
                            cash -= gross_spend
                            total_fees += fee
                            trades.append(
                                PortfolioTradeRecord(
                                    id=trade_id,
                                    date=cur_date,
                                    side="BUY",
                                    symbol="BOND",
                                    name=asset_names["BOND"],
                                    price=1.0,
                                    amount=round(gross_spend, 2),
                                    targetWeight=round(target_w.get("BOND", 0.0) * 100.0, 1),
                                    note=rebal_note,
                                )
                            )
                            trade_id += 1

                for s in symbols:
                    cur_val = shares[s] * exec_prices[s]
                    tgt_val = port_val * target_w.get(s, 0.0)
                    delta = tgt_val - cur_val
                    if delta > 50.0 and cash > 50.0:
                        gross_spend = min(cash, delta)
                        fee = gross_spend * fee_rate
                        net_buy = gross_spend - fee
                        if net_buy > 0 and exec_prices[s] > 0:
                            shares[s] += net_buy / exec_prices[s]
                            cash -= gross_spend
                            total_fees += fee
                            trades.append(
                                PortfolioTradeRecord(
                                    id=trade_id,
                                    date=cur_date,
                                    side="BUY",
                                    symbol=s,
                                    name=asset_names[s],
                                    price=round(exec_prices[s], 2),
                                    amount=round(gross_spend, 2),
                                    targetWeight=round(target_w.get(s, 0.0) * 100.0, 1),
                                    note=rebal_note,
                                )
                            )
                            trade_id += 1

                total_rebalances += 1

                post_val = cash + bond_value + sum(shares[s] * exec_prices[s] for s in symbols)
                if post_val > 0:
                    snap_w = {
                        s: round((shares[s] * exec_prices[s]) / post_val * 100.0, 1)
                        for s in symbols
                        if target_w.get(s, 0.0) > 0 or shares[s] > 0
                    }
                    if is_custom:
                        snap_w["BOND"] = round(max(0.0, bond_value / post_val * 100.0), 1)
                    snap_w["CASH"] = round(max(0.0, cash / post_val * 100.0), 1)
                    weights_history.append(PortfolioWeightSnapshot(date=cur_date, weights=snap_w))

                pending_weights = None

            # 4.3 按收盘价盯市净值
            close_equity = cash + bond_value + sum(shares[s] * float(close_df[s].iloc[idx]) for s in symbols)
            bench_equity = float(req.initialCapital) * (float(bench_aligned.iloc[idx]) / first_bench)
            cash_ratio = ((cash + bond_value) / close_equity * 100.0) if (not is_custom and close_equity > 0) else (cash / close_equity * 100.0 if close_equity > 0 else 100.0)
            equity_records.append((cur_date, close_equity, bench_equity, cash_ratio))

            # 4.4 定期调仓日触发计算下一日开盘调仓权重
            if step > 0 and req.rebalanceDays > 0 and step % req.rebalanceDays == 0 and idx < n_total - 1:
                next_w, _ = self._compute_target_weights(close_df, idx, symbols, cfg_map, req, custom_ratios)
                note = (
                    "动量轮动再平衡"
                    if req.strategyType == "momentum-rotation"
                    else "全天候风险平价再平衡"
                    if req.strategyType == "all-weather"
                    else "固定股债金现再平衡"
                )
                pending_weights = (next_w, note)

        # 5. 计算全量日频净值与绩效指标
        equity_df = pd.DataFrame(equity_records, columns=["date", "equity", "benchmark", "cash_ratio"])
        equity_df["drawdown"] = calculate_drawdown(equity_df["equity"])

        last_idx = n_total - 1
        latest_w, diag = self._compute_target_weights(
            close_df, last_idx, symbols, cfg_map, req, custom_ratios
        )
        current_holdings = self._build_current_holdings(
            symbols, cfg_map, latest_w, diag, asset_names, is_custom
        )

        if req.strategyType == "momentum-rotation":
            strategy_name = "全球大类动量轮动"
            ma_desc = f"MA{req.trendFilterMa} 过滤" if req.trendFilterMa > 0 else "无均线过滤"
            strategy_note = (
                f"每 {req.rebalanceDays} 交易日轮动 · 回看 {req.lookbackDays} 日风险调整动量 · "
                f"精选 Top-{req.topN} ({ma_desc}) · T+1 开盘调仓"
            )
        elif req.strategyType == "all-weather":
            strategy_name = "股金债全天候均衡"
            yield_src = "实时 US10Y 美债利率计息" if us10y_used else f"按年化 {req.cashYieldPct:g}% 计息"
            strategy_note = (
                f"每 {req.rebalanceDays} 交易日再平衡 · {req.lookbackDays} 日逆波动率加权 · "
                f"防御底仓 {req.defensiveRatio:g}% ({yield_src}) · T+1 开盘调仓"
            )
        else:
            strategy_name = "自定义股债金现配置"
            w_s, w_b, w_g, w_c = [round(v * 100.0, 1) for v in custom_ratios]
            rebal_txt = f"每 {req.rebalanceDays} 交易日再平衡" if req.rebalanceDays > 0 else "建仓后漂移持有不再平衡"
            bond_txt = "US10Y 久期利率跟踪" if us10y_used else f"固定票息 {req.bondYieldPct:g}%"
            strategy_note = (
                f"股 {w_s:g}% / 债 {w_b:g}% / 金 {w_g:g}% / 现 {w_c:g}% · {rebal_txt} · 债券端({bond_txt})"
            )

        summary = self._calculate_summary(
            req=req,
            strategy_name=strategy_name,
            benchmark_name=bench_cfg.name,
            equity_df=equity_df,
            total_rebalances=total_rebalances,
            total_fees=total_fees,
            strategy_note=strategy_note,
        )

        # 6. 抽样曲线用于图表展示
        step_n = max(1, len(equity_df) // 120)
        sampled_df = equity_df.iloc[::step_n].copy()
        if sampled_df.iloc[-1]["date"] != equity_df.iloc[-1]["date"]:
            sampled_df = pd.concat([sampled_df, equity_df.iloc[[-1]]])

        equity_curve = [
            CurvePoint(date=str(r["date"])[:10], value=round(float(r["equity"]), 2))
            for _, r in sampled_df.iterrows()
        ]
        benchmark_curve = [
            CurvePoint(date=str(r["date"])[:10], value=round(float(r["benchmark"]), 2))
            for _, r in sampled_df.iterrows()
        ]
        drawdown_curve = [
            CurvePoint(date=str(r["date"])[:10], value=round(float(r["drawdown"]), 2))
            for _, r in sampled_df.iterrows()
        ]

        if len(weights_history) > 60:
            w_step = max(1, len(weights_history) // 60)
            sampled_wh = weights_history[::w_step]
            if sampled_wh[-1].date != weights_history[-1].date:
                sampled_wh.append(weights_history[-1])
            weights_history = sampled_wh

        return PortfolioBacktestResponse(
            summary=summary,
            equityCurve=equity_curve,
            benchmarkCurve=benchmark_curve,
            drawdownCurve=drawdown_curve,
            weightsHistory=weights_history,
            currentHoldings=current_holdings,
            assetNames=asset_names,
            trades=trades[-100:],
        )

    def _compute_target_weights(
        self,
        close_df: pd.DataFrame,
        idx: int,
        symbols: List[str],
        cfg_map: Dict[str, IndexConfig],
        req: PortfolioBacktestRequest,
        custom_ratios: Tuple[float, float, float, float],
    ) -> Tuple[Dict[str, float], Dict[str, dict]]:
        eff_lookback = max(5, min(req.lookbackDays, idx))
        diagnostics: Dict[str, dict] = {}

        for s in symbols:
            series = close_df[s]
            cur_price = float(series.iloc[idx])
            prev_price = float(series.iloc[max(0, idx - eff_lookback)])
            mom = (cur_price / prev_price - 1.0) if prev_price > 0 else 0.0

            ret_win = series.iloc[max(0, idx - eff_lookback) : idx + 1].pct_change().dropna()
            ann_vol = float(ret_win.std(ddof=1) * np.sqrt(252)) if len(ret_win) > 5 else 0.20
            ann_vol = max(ann_vol, 0.05)

            if req.trendFilterMa > 0:
                ma_win = max(1, min(req.trendFilterMa, idx + 1))
                ma_val = float(series.iloc[idx - ma_win + 1 : idx + 1].mean())
                above_trend = cur_price >= ma_val
            else:
                above_trend = True

            diagnostics[s] = {
                "price": cur_price,
                "momentum": mom,
                "volatility": ann_vol,
                "score": mom / max(ann_vol, 0.08),
                "above_trend": above_trend,
            }

        weights: Dict[str, float] = {s: 0.0 for s in symbols}

        if req.strategyType == "custom-allocation":
            w_stock, w_bond, w_gold, w_cash = custom_ratios
            eq_syms = [s for s in symbols if cfg_map[s].market in ("CN", "HK", "US")]
            gold_syms = [s for s in symbols if cfg_map[s].market == "GOLD"]

            if eq_syms and w_stock > 0:
                each_eq = w_stock / len(eq_syms)
                for s in eq_syms:
                    weights[s] = each_eq
                    diagnostics[s]["signal"] = "目标股票仓位"
            if gold_syms and w_gold > 0:
                each_gold = w_gold / len(gold_syms)
                for s in gold_syms:
                    weights[s] = each_gold
                    diagnostics[s]["signal"] = "目标黄金仓位"
            for s in symbols:
                if weights[s] == 0.0:
                    diagnostics[s]["signal"] = "未分配权重"

            weights["BOND"] = w_bond
            weights["CASH"] = w_cash
            return weights, diagnostics

        if req.strategyType == "momentum-rotation":
            eligible = [
                s for s in symbols if diagnostics[s]["momentum"] > 0 and diagnostics[s]["above_trend"]
            ]
            eligible.sort(key=lambda s: diagnostics[s]["score"], reverse=True)
            chosen = eligible[: min(req.topN, len(symbols))]
            slot_weight = 1.0 / max(1, min(req.topN, len(symbols)))
            for s in chosen:
                weights[s] = slot_weight
            cash_w = max(0.0, 1.0 - sum(weights.values()))
            weights["CASH"] = cash_w

            for s in symbols:
                if weights[s] > 0:
                    diagnostics[s]["signal"] = "动量入选"
                elif not diagnostics[s]["above_trend"]:
                    diagnostics[s]["signal"] = "均线下方空仓"
                else:
                    diagnostics[s]["signal"] = "动量偏弱观望"
        else:
            defensive_w = req.defensiveRatio / 100.0
            risky_budget = max(0.0, 1.0 - defensive_w)
            inv_vols = {s: 1.0 / diagnostics[s]["volatility"] for s in symbols}
            total_inv = sum(inv_vols.values()) or 1.0
            raw_w = {s: risky_budget * (inv_vols[s] / total_inv) for s in symbols}

            if len(symbols) >= 3:
                cap = min(0.45, risky_budget)
                capped: Dict[str, float] = {}
                for _ in range(2):
                    overflow = 0.0
                    uncapped_sum = 0.0
                    for s in symbols:
                        if raw_w[s] > cap:
                            overflow += raw_w[s] - cap
                            capped[s] = cap
                        else:
                            capped[s] = raw_w[s]
                            uncapped_sum += raw_w[s]
                    if overflow <= 1e-6 or uncapped_sum <= 1e-6:
                        raw_w = capped
                        break
                    for s in symbols:
                        if capped[s] < cap:
                            capped[s] += overflow * (capped[s] / uncapped_sum)
                    raw_w = capped

            for s in symbols:
                weights[s] = raw_w[s]
                diagnostics[s]["signal"] = "逆波动配置"
            weights["CASH"] = defensive_w

        return weights, diagnostics

    def _build_current_holdings(
        self,
        symbols: List[str],
        cfg_map: Dict[str, IndexConfig],
        latest_w: Dict[str, float],
        diag: Dict[str, dict],
        asset_names: Dict[str, str],
        is_custom: bool,
    ) -> List[PortfolioHoldingItem]:
        items: List[PortfolioHoldingItem] = []
        for s in symbols:
            d = diag[s]
            w_pct = round(latest_w.get(s, 0.0) * 100.0, 1)
            if is_custom and w_pct <= 0.0:
                continue
            items.append(
                PortfolioHoldingItem(
                    symbol=s,
                    name=asset_names[s],
                    market=cfg_map[s].market,
                    weight=w_pct,
                    momentumPct=round(d["momentum"] * 100.0, 1),
                    volatilityPct=round(d["volatility"] * 100.0, 1),
                    aboveTrend=bool(d["above_trend"]),
                    price=round(d["price"], 2),
                    signal=str(d.get("signal", "")),
                )
            )
        items.sort(key=lambda x: (x.weight, x.momentumPct or -999.0), reverse=True)
        if is_custom:
            items.append(
                PortfolioHoldingItem(
                    symbol="BOND",
                    name=asset_names["BOND"],
                    market="MACRO",
                    weight=round(latest_w.get("BOND", 0.0) * 100.0, 1),
                    signal="稳健债券底仓",
                )
            )
        items.append(
            PortfolioHoldingItem(
                symbol="CASH",
                name=asset_names["CASH"],
                market="MACRO",
                weight=round(latest_w.get("CASH", 0.0) * 100.0, 1),
                signal="避险底仓" if latest_w.get("CASH", 0.0) > 0.05 else "满仓进攻",
            )
        )
        return items

    def _calculate_summary(
        self,
        req: PortfolioBacktestRequest,
        strategy_name: str,
        benchmark_name: str,
        equity_df: pd.DataFrame,
        total_rebalances: int,
        total_fees: float,
        strategy_note: str,
    ) -> PortfolioSummary:
        init_cap = float(req.initialCapital)
        final_eq = float(equity_df.iloc[-1]["equity"]) if not equity_df.empty else init_cap
        final_bench = float(equity_df.iloc[-1]["benchmark"]) if not equity_df.empty else init_cap
        actual_start = str(equity_df.iloc[0]["date"])[:10]
        actual_end = str(equity_df.iloc[-1]["date"])[:10]

        total_ret = (final_eq - init_cap) / init_cap * 100.0
        bench_ret = (final_bench - init_cap) / init_cap * 100.0
        excess_ret = total_ret - bench_ret

        try:
            days = max(
                (datetime.strptime(actual_end, "%Y-%m-%d") - datetime.strptime(actual_start, "%Y-%m-%d")).days,
                30,
            )
        except Exception:
            days = 365
        annual_ret = ((1.0 + total_ret / 100.0) ** (365.0 / days) - 1.0) * 100.0 if total_ret > -99.0 else -99.0

        equities = equity_df["equity"].astype(float).to_numpy()
        max_dd = float(equity_df["drawdown"].min()) if not equity_df.empty else 0.0
        rets = np.diff(equities) / equities[:-1] if len(equities) > 1 else np.array([0.0])
        std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        ann_vol = std * np.sqrt(252) * 100.0
        if std > 1e-8:
            mean_ret = float(np.mean(rets))
            sharpe = (mean_ret * 252 - 0.02) / (std * np.sqrt(252))
        else:
            sharpe = 0.0

        calmar = (annual_ret / abs(max_dd)) if max_dd < -0.1 else 0.0
        avg_cash = float(equity_df["cash_ratio"].mean()) if not equity_df.empty else 0.0
        audit = calculate_return_audit(rets, periods_per_year=252)

        return PortfolioSummary(
            strategyType=req.strategyType,
            strategyName=strategy_name,
            totalReturn=round(total_ret, 1),
            annualReturn=round(annual_ret, 1),
            benchmarkReturn=round(bench_ret, 1),
            benchmarkName=benchmark_name,
            excessReturn=round(excess_ret, 1),
            maxDrawdown=round(max_dd, 1),
            sharpe=round(float(sharpe), 2),
            calmar=round(float(calmar), 2),
            annualVolatility=round(float(ann_vol), 1),
            totalRebalances=total_rebalances,
            totalFees=round(total_fees, 2),
            avgCashRatio=round(avg_cash, 1),
            actualStartDate=actual_start,
            actualEndDate=actual_end,
            lastRunAt=datetime.now().strftime("%Y-%m-%d %H:%M"),
            strategyNote=strategy_note,
            sharpeTStat=audit["sharpeTStat"],
            probabilisticSharpePct=audit["probabilisticSharpePct"],
            cvar95Pct=audit["cvar95Pct"],
            auditStatus=audit["auditStatus"],
            auditLabel=audit["auditLabel"],
        )


portfolio_engine = PortfolioEngine()
