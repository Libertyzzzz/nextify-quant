"""
行为护栏管理器
SWCS 的灵魂组件 — 用系统化纪律替代主观情绪
"""
import logging
from datetime import datetime, timedelta

from app.schemas.swcs import (
    GuardrailEvent,
    GuardrailStatus,
    DrawdownAction,
    DrawdownLevel,
)

logger = logging.getLogger(__name__)


class BehaviorGuard:
    """
    行为纪律护栏系统

    三大核心规则:
    1. 仓位纪律: 单票 ≤ 8%, 单行业 ≤ 15%
    2. 冷静期:   买入后 30 天冷静期，期间不可追加/减持同一标的
    3. 回撤SOP:  组合回撤 -10% 暂停新开仓, -15% 减半股票仓位, -20% 全面转防御
    """

    def __init__(
        self,
        max_single_position: float = 8.0,
        max_sector_position: float = 15.0,
        cooldown_days: int = 30,
    ):
        self.max_single_position = max_single_position
        self.max_sector_position = max_sector_position
        self.cooldown_days = cooldown_days

    # ════════════════════════════════════════════
    # 仓位检查
    # ════════════════════════════════════════════

    def check_position_limit(
        self, symbol: str, position_value: float, total_equity: float
    ) -> tuple[bool, str]:
        """检查单票仓位是否超限 (≤ max_single_position% 总资产)"""
        if total_equity <= 0:
            return True, ""

        ratio = position_value / total_equity * 100
        if ratio > self.max_single_position:
            return False, (
                f"单票仓位超限: {symbol} 占比 {ratio:.1f}% "
                f"(上限 {self.max_single_position}%)"
            )
        return True, ""

    def check_sector_limit(
        self, sector: str, sector_value: float, total_equity: float
    ) -> tuple[bool, str]:
        """检查单行业仓位是否超限 (≤ max_sector_position% 总资产)"""
        if total_equity <= 0:
            return True, ""

        ratio = sector_value / total_equity * 100
        if ratio > self.max_sector_position:
            return False, (
                f"行业仓位超限: {sector} 占比 {ratio:.1f}% "
                f"(上限 {self.max_sector_position}%)"
            )
        return True, ""

    # ════════════════════════════════════════════
    # 冷静期
    # ════════════════════════════════════════════

    def check_cooldown(
        self, symbol: str, last_trade_date: str, current_date: str
    ) -> tuple[bool, str]:
        """检查标的是否在冷静期内"""
        if self.cooldown_days <= 0:
            return True, ""

        try:
            last_dt = datetime.strptime(last_trade_date, "%Y-%m-%d")
            curr_dt = datetime.strptime(current_date, "%Y-%m-%d")
        except (ValueError, TypeError):
            return True, ""

        days_since = (curr_dt - last_dt).days
        if days_since < self.cooldown_days:
            remaining = self.cooldown_days - days_since
            return False, (
                f"冷静期未满: {symbol} 距上次交易仅 {days_since} 天 "
                f"(需满 {self.cooldown_days} 天, 剩余 {remaining} 天)"
            )
        return True, ""

    # ════════════════════════════════════════════
    # 回撤 SOP
    # ════════════════════════════════════════════

    def evaluate_drawdown_sop(self, current_drawdown: float) -> DrawdownAction:
        """
        根据当前回撤级别返回操作指令
        - NORMAL:   回撤 < 10%, 正常运作
        - PAUSE:    回撤 10%~15%, 暂停新开仓
        - REDUCE:   回撤 15%~20%, 股票仓位减半
        - DEFENSE:  回撤 > 20%, 全面转入防御
        """
        dd = abs(current_drawdown)

        if dd < 10:
            return DrawdownAction(
                level="NORMAL",
                stockTarget=0,
                bondTarget=0,
                cashTarget=0,
                message=f"✅ 回撤正常 ({dd:.1f}%)，系统正常运作",
            )
        elif dd < 15:
            return DrawdownAction(
                level="PAUSE",
                stockTarget=0,
                bondTarget=0,
                cashTarget=0,
                message=f"⚠️ 回撤达 {dd:.1f}%，暂停所有新开仓操作",
            )
        elif dd < 20:
            return DrawdownAction(
                level="REDUCE",
                stockTarget=50,
                bondTarget=0,
                cashTarget=0,
                message=f"🔴 回撤达 {dd:.1f}%，股票仓位减半，增配债券",
            )
        else:
            return DrawdownAction(
                level="DEFENSE",
                stockTarget=10,
                bondTarget=50,
                cashTarget=40,
                message=f"🚨 回撤超 {dd:.1f}%，全面转入防御配置 (10/50/40)",
            )

    # ════════════════════════════════════════════
    # 综合审批
    # ════════════════════════════════════════════

    def approve_trade(
        self,
        symbol: str,
        trade_amount: float,
        current_date: str,
        portfolio: dict,
        sector_map: dict,
        trade_history: dict,
        current_drawdown: float = 0.0,
    ) -> tuple[bool, list[GuardrailEvent]]:
        """
        综合审批交易请求

        Returns:
            (approved, events): 是否通过审批 + 事件列表
        """
        events: list[GuardrailEvent] = []
        approved = True

        total_equity = portfolio.get("total_equity", 0)
        holdings = portfolio.get("holdings", {})

        # 1. 回撤 SOP 检查
        dd_action = self.evaluate_drawdown_sop(current_drawdown)
        if dd_action.level in ("PAUSE", "REDUCE", "DEFENSE") and trade_amount > 0:
            approved = False
            events.append(GuardrailEvent(
                date=current_date,
                type="drawdown_sop",
                level="critical" if dd_action.level == "DEFENSE" else "warning",
                message=dd_action.message,
                action=f"拦截 {symbol} 买入 ¥{trade_amount:,.0f}",
            ))

        # 2. 冷静期检查
        if symbol in trade_history:
            ok, msg = self.check_cooldown(symbol, trade_history[symbol], current_date)
            if not ok:
                approved = False
                events.append(GuardrailEvent(
                    date=current_date,
                    type="cooldown",
                    level="warning",
                    message=msg,
                    action=f"拦截 {symbol} 交易 (冷静期)",
                ))

        # 3. 单票仓位检查
        if symbol in holdings and trade_amount > 0:
            new_value = holdings[symbol].get("value", 0) + trade_amount
            ok, msg = self.check_position_limit(symbol, new_value, total_equity)
            if not ok:
                approved = False
                events.append(GuardrailEvent(
                    date=current_date,
                    type="position_limit",
                    level="warning",
                    message=msg,
                    action=f"拦截 {symbol} 加仓至 ¥{new_value:,.0f}",
                ))

        # 4. 行业仓位检查
        if trade_amount > 0:
            sector = sector_map.get(symbol, "其他")
            sector_value = sum(
                h.get("value", 0)
                for s, h in holdings.items()
                if sector_map.get(s, "其他") == sector
            )
            sector_value += trade_amount
            ok, msg = self.check_sector_limit(sector, sector_value, total_equity)
            if not ok:
                events.append(GuardrailEvent(
                    date=current_date,
                    type="sector_limit",
                    level="info",
                    message=msg,
                    action=f"警告: {sector}行业仓位偏高",
                ))

        return approved, events


# 单例 (默认参数)
behavior_guard = BehaviorGuard()
