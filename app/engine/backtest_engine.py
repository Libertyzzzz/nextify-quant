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
from app.services.market_data import market_data_service


class BacktestEngine:
    """量化回测执行引擎"""

    def run(self, req: BacktestRequest) -> BacktestResponse:
        # 1. 获取标的历史行情 K 线
        df = market_data_service.get_historical_bars(
            symbol=req.symbol,
            timeframe=req.timeframe,
            start_date=req.startDate,
            end_date=req.endDate,
        )

        if df.empty or len(df) < 35:
            return self._empty_response(req)

        # 2. 生成买卖信号
        df = self._generate_signals(df, req.strategyType)

        # 3. 撮合回测逻辑
        trades, equity_curve_points, drawdown_curve_points = self._simulate_trading(df, req)

        # 4. 计算绩效汇总指标
        summary = self._calculate_metrics(trades, equity_curve_points, req)

        return BacktestResponse(
            summary=summary,
            equityCurve=equity_curve_points,
            drawdownCurve=drawdown_curve_points,
            trades=trades,
        )

    def _generate_signals(self, df: pd.DataFrame, strategy_type: str) -> pd.DataFrame:
        """根据策略类型计算信号：1为做多，-1为平多/做空，0为持仓不变"""
        df = df.copy()
        df['signal'] = 0
        df['signal_note'] = ''

        if strategy_type == 'ma-cross':
            # 短均线 (10) 上穿长均线 (30)
            df['ma_fast'] = calculate_sma(df['close'], 10)
            df['ma_slow'] = calculate_sma(df['close'], 30)
            crossover = (df['ma_fast'] > df['ma_slow']) & (df['ma_fast'].shift(1) <= df['ma_slow'].shift(1))
            crossunder = (df['ma_fast'] < df['ma_slow']) & (df['ma_fast'].shift(1) >= df['ma_slow'].shift(1))
            df.loc[crossover, 'signal'] = 1
            df.loc[crossover, 'signal_note'] = 'MA10金叉上穿MA30'
            df.loc[crossunder, 'signal'] = -1
            df.loc[crossunder, 'signal_note'] = 'MA10死叉下穿MA30'

        elif strategy_type == 'momentum':
            # 突破前 20 根 K 线的最高点做多，跌破 20 根最低点平仓
            df['high_20'] = df['high'].shift(1).rolling(20).max()
            df['low_20'] = df['low'].shift(1).rolling(20).min()
            breakout_up = df['close'] > df['high_20']
            breakout_down = df['close'] < df['low_20']
            df.loc[breakout_up, 'signal'] = 1
            df.loc[breakout_up, 'signal_note'] = '突破前20日高点'
            df.loc[breakout_down, 'signal'] = -1
            df.loc[breakout_down, 'signal_note'] = '跌破前20日低点止损'

        elif strategy_type == 'rsi':
            # RSI(14) 超卖超买反转
            df['rsi'] = calculate_rsi(df['close'], 14)
            rsi_buy = (df['rsi'] < 32) & (df['rsi'].shift(1) >= 32)
            rsi_sell = (df['rsi'] > 68) & (df['rsi'].shift(1) <= 68)
            df.loc[rsi_buy, 'signal'] = 1
            df.loc[rsi_buy, 'signal_note'] = 'RSI超卖拐头反弹'
            df.loc[rsi_sell, 'signal'] = -1
            df.loc[rsi_sell, 'signal_note'] = 'RSI超买高位钝化'

        else:
            # custom: 综合因子模型 (动量 + RSI 组合)
            df['ma_fast'] = calculate_sma(df['close'], 12)
            df['rsi'] = calculate_rsi(df['close'], 14)
            custom_buy = (df['close'] > df['ma_fast']) & (df['rsi'] > 45) & (df['rsi'] < 65)
            custom_sell = (df['close'] < df['ma_fast']) | (df['rsi'] > 75)
            df.loc[custom_buy, 'signal'] = 1
            df.loc[custom_buy, 'signal_note'] = '多因子共振建仓'
            df.loc[custom_sell, 'signal'] = -1
            df.loc[custom_sell, 'signal_note'] = '趋势反转或因子背离'

        return df

    def _simulate_trading(
        self, df: pd.DataFrame, req: BacktestRequest
    ) -> Tuple[List[TradeRecord], List[CurvePoint], List[CurvePoint]]:
        """模拟交易执行与持仓管理"""
        cash = req.initialCapital
        holding_qty = 0.0
        entry_price = 0.0
        trades: List[TradeRecord] = []
        equity_records = []
        trade_id = 1

        position_ratio = req.positionRatio / 100.0
        take_profit = req.takeProfit / 100.0
        stop_loss = req.stopLoss / 100.0

        for idx, row in df.iterrows():
            current_price = float(row['close'])
            current_date = str(row['date'])
            signal = int(row['signal'])
            note = str(row['signal_note'])

            # 1. 检查已持有仓位的止盈与止损
            if holding_qty > 0:
                pnl_pct = (current_price - entry_price) / entry_price
                if take_profit > 0 and pnl_pct >= take_profit:
                    # 触发固定止盈
                    pnl = (current_price - entry_price) * holding_qty
                    cash += holding_qty * current_price
                    trades.append(TradeRecord(
                        id=trade_id,
                        time=current_date,
                        side='SELL',
                        symbol=req.symbol,
                        price=round(current_price, 2),
                        quantity=round(holding_qty, 4),
                        pnl=round(pnl, 2),
                        note=f'达到止盈线 (+{req.takeProfit}%)',
                    ))
                    trade_id += 1
                    holding_qty = 0.0
                    entry_price = 0.0

                elif stop_loss > 0 and pnl_pct <= -stop_loss:
                    # 触发固定止损
                    pnl = (current_price - entry_price) * holding_qty
                    cash += holding_qty * current_price
                    trades.append(TradeRecord(
                        id=trade_id,
                        time=current_date,
                        side='SELL',
                        symbol=req.symbol,
                        price=round(current_price, 2),
                        quantity=round(holding_qty, 4),
                        pnl=round(pnl, 2),
                        note=f'触发止损线 (-{req.stopLoss}%)',
                    ))
                    trade_id += 1
                    holding_qty = 0.0
                    entry_price = 0.0

            # 2. 处理常规策略信号
            if signal == 1 and holding_qty == 0:
                # 买入开仓
                alloc_cash = cash * position_ratio
                if alloc_cash > 100:
                    holding_qty = alloc_cash / current_price
                    cash -= alloc_cash
                    entry_price = current_price
                    trades.append(TradeRecord(
                        id=trade_id,
                        time=current_date,
                        side='BUY',
                        symbol=req.symbol,
                        price=round(current_price, 2),
                        quantity=round(holding_qty, 4),
                        pnl=0.0,
                        note=note or '多头信号进场',
                    ))
                    trade_id += 1

            elif signal == -1 and holding_qty > 0:
                # 卖出平仓
                pnl = (current_price - entry_price) * holding_qty
                cash += holding_qty * current_price
                trades.append(TradeRecord(
                    id=trade_id,
                    time=current_date,
                    side='SELL',
                    symbol=req.symbol,
                    price=round(current_price, 2),
                    quantity=round(holding_qty, 4),
                    pnl=round(pnl, 2),
                    note=note or '离场信号触发',
                ))
                trade_id += 1
                holding_qty = 0.0
                entry_price = 0.0

            # 3. 统计当前点位总净资产
            total_equity = cash + (holding_qty * current_price)
            equity_records.append((current_date, total_equity))

        # 4. 抽取曲线点 (根据数据点密度抽样展示，保持图表优雅顺畅)
        equity_df = pd.DataFrame(equity_records, columns=['date', 'equity'])
        equity_df['drawdown'] = calculate_drawdown(equity_df['equity'])

        # 降采样：保留最多 120 个点以防渲染卡顿
        step = max(1, len(equity_df) // 80)
        sampled_df = equity_df.iloc[::step].copy()
        if sampled_df.iloc[-1]['date'] != equity_df.iloc[-1]['date']:
            sampled_df = pd.concat([sampled_df, equity_df.iloc[[-1]]])

        equity_curve = [
            CurvePoint(date=row['date'][:10], value=round(float(row['equity']), 2))
            for _, row in sampled_df.iterrows()
        ]
        drawdown_curve = [
            CurvePoint(date=row['date'][:10], value=round(float(row['drawdown']), 2))
            for _, row in sampled_df.iterrows()
        ]

        # 截取近期的交易记录，最多展示 50 笔
        recent_trades = trades[-50:]
        return recent_trades, equity_curve, drawdown_curve

    def _calculate_metrics(
        self, trades: List[TradeRecord], equity_points: List[CurvePoint], req: BacktestRequest
    ) -> BacktestSummary:
        """计算核心回测收益率、夏普比率、最大回撤等指标"""
        init_cap = req.initialCapital
        final_equity = equity_points[-1].value if equity_points else init_cap
        
        # 总收益率
        total_return = (final_equity - init_cap) / init_cap * 100.0

        # 年化收益率 (按起止天数折算)
        try:
            d1 = datetime.strptime(req.startDate, "%Y-%m-%d")
            d2 = datetime.strptime(req.endDate, "%Y-%m-%d")
            days = max((d2 - d1).days, 30)
        except Exception:
            days = 365
        annual_return = ((1 + total_return / 100.0) ** (365.0 / days) - 1.0) * 100.0 if total_return > -99 else -99.0

        # 最大回撤
        equities = np.array([p.value for p in equity_points])
        running_max = np.maximum.accumulate(equities)
        dds = (equities - running_max) / (running_max + 1e-9) * 100.0
        max_drawdown = float(np.min(dds)) if len(dds) > 0 else 0.0

        # 夏普比率 (年化超额收益 / 年化波动率，无风险利率假定 2.5%)
        daily_returns = np.diff(equities) / equities[:-1] if len(equities) > 1 else np.array([0.0])
        std = np.std(daily_returns)
        if std > 1e-6:
            mean_ret = np.mean(daily_returns)
            sharpe = (mean_ret * 252 - 0.025) / (std * np.sqrt(252))
        else:
            sharpe = 1.0

        # 胜率与盈亏比
        closed_trades = [t for t in trades if t.side == 'SELL']
        win_trades = [t for t in closed_trades if t.pnl > 0]
        loss_trades = [t for t in closed_trades if t.pnl < 0]
        
        win_rate = (len(win_trades) / len(closed_trades) * 100.0) if closed_trades else 50.0
        
        total_win = sum(t.pnl for t in win_trades)
        total_loss = abs(sum(t.pnl for t in loss_trades))
        profit_factor = (total_win / total_loss) if total_loss > 0 else (2.0 if total_win > 0 else 1.0)

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        return BacktestSummary(
            totalReturn=round(total_return, 1),
            annualReturn=round(annual_return, 1),
            maxDrawdown=round(max_drawdown, 1),
            sharpe=round(float(sharpe), 2),
            winRate=round(win_rate, 1),
            trades=len(closed_trades),
            profitFactor=round(profit_factor, 2),
            lastRunAt=now_str,
        )

    def _empty_response(self, req: BacktestRequest) -> BacktestResponse:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        return BacktestResponse(
            summary=BacktestSummary(
                totalReturn=0.0,
                annualReturn=0.0,
                maxDrawdown=0.0,
                sharpe=0.0,
                winRate=0.0,
                trades=0,
                profitFactor=0.0,
                lastRunAt=now_str,
            ),
            equityCurve=[],
            drawdownCurve=[],
            trades=[],
        )


backtest_engine = BacktestEngine()
