"""
ERP 动态资产配置引擎
基于格雷厄姆 75/25 原则的量化延伸，用股权风险溢价 (ERP) 驱动股/债/现金动态再平衡
"""
import logging
from datetime import datetime

from app.schemas.swcs import ERPResult, AllocationSnapshot, DrawdownAction

logger = logging.getLogger(__name__)


class ERPAllocator:
    """
    ERP (Equity Risk Premium) 驱动的股/债/现金动态配置引擎

    核心公式: ERP = 沪深300盈利收益率 (1/PE) - 10年期国债收益率

    配置规则 (格雷厄姆 75/25 原则的量化延伸):
    ┌────────────────┬──────────┬──────────┬──────────┬──────────┐
    │ ERP 区间        │ 股票仓位  │ 债券仓位  │ 现金仓位  │ 信号      │
    ├────────────────┼──────────┼──────────┼──────────┼──────────┤
    │ ERP ≥ 6%       │ 75%      │ 20%      │ 5%       │ 积极增配  │
    │ 4% ≤ ERP < 6%  │ 60%      │ 30%      │ 10%      │ 标准偏多  │
    │ 2% ≤ ERP < 4%  │ 40%      │ 45%      │ 15%      │ 标准配置  │
    │ 0% ≤ ERP < 2%  │ 25%      │ 50%      │ 25%      │ 谨慎配置  │
    │ ERP < 0%       │ 10%      │ 50%      │ 40%      │ 极度防御  │
    └────────────────┴──────────┴──────────┴──────────┴──────────┘
    """

    # ERP 阈值 → 配置映射表 (erp_min, stock%, bond%, cash%, signal)
    ALLOCATION_TABLE = [
        (6.0,  75, 20,  5, "积极增配"),
        (4.0,  60, 30, 10, "标准偏多"),
        (2.0,  40, 45, 15, "标准配置"),
        (0.0,  25, 50, 25, "谨慎配置"),
        (-999, 10, 50, 40, "极度防御"),
    ]

    def calculate_erp(self, csi300_pe: float, treasury_yield: float) -> float:
        """
        计算当前 ERP (股权风险溢价)
        
        Args:
            csi300_pe: 沪深300当前市盈率
            treasury_yield: 10年期国债收益率 (%, 如 2.3 表示 2.3%)
            
        Returns:
            ERP 值 (百分比)
        """
        if csi300_pe <= 0:
            csi300_pe = 12.0  # 安全兜底

        earnings_yield = (1.0 / csi300_pe) * 100.0  # 盈利收益率 %
        erp = earnings_yield - treasury_yield
        return round(erp, 2)

    def get_target_allocation(self, erp: float) -> dict:
        """
        根据 ERP 值返回目标资产配置比例
        
        Returns:
            {
                "stock": float,  # 股票目标比例 %
                "bond": float,   # 债券目标比例 %
                "cash": float,   # 现金目标比例 %
                "signal": str    # 配置信号描述
            }
        """
        for erp_min, stock, bond, cash, signal in self.ALLOCATION_TABLE:
            if erp >= erp_min:
                return {
                    "stock": stock,
                    "bond": bond,
                    "cash": cash,
                    "signal": signal,
                }
        # 理论上不会到这里
        return {"stock": 25, "bond": 50, "cash": 25, "signal": "标准配置"}

    def get_full_erp_result(
        self, csi300_pe: float, csi300_pe_percentile: float, treasury_yield: float
    ) -> ERPResult:
        """
        计算完整的 ERP 分析结果
        """
        erp = self.calculate_erp(csi300_pe, treasury_yield)
        earnings_yield = round((1.0 / max(csi300_pe, 1)) * 100, 2)
        allocation = self.get_target_allocation(erp)

        return ERPResult(
            erp=erp,
            earningsYield=earnings_yield,
            treasuryYield=treasury_yield,
            csi300PE=round(csi300_pe, 2),
            csi300PEPercentile=round(csi300_pe_percentile, 1),
            targetAllocation=allocation,
            signal=allocation["signal"],
        )

    def check_rebalance_trigger(
        self,
        current_allocation: dict,
        target_allocation: dict,
        threshold: float = 5.0
    ) -> bool:
        """
        判断是否需要触发再平衡
        当任一资产类别的当前比例与目标比例偏离超过阈值时触发
        
        Args:
            current_allocation: {"stock": x, "bond": y, "cash": z}
            target_allocation: {"stock": x, "bond": y, "cash": z}
            threshold: 偏离阈值 (百分点)
        """
        for key in ("stock", "bond", "cash"):
            current = current_allocation.get(key, 0)
            target = target_allocation.get(key, 0)
            if abs(current - target) > threshold:
                return True
        return False

    def generate_allocation_snapshot(
        self, date: str, erp: float, allocation: dict, prev_allocation: dict = None
    ) -> AllocationSnapshot:
        """生成配置快照记录"""
        # 判断操作类型
        if prev_allocation is None:
            action = "初始建仓"
        else:
            stock_diff = allocation["stock"] - prev_allocation.get("stock", 0)
            if abs(stock_diff) < 3:
                action = "维持"
            elif stock_diff > 0:
                action = f"增配股票 (+{stock_diff:.0f}%)"
            else:
                action = f"减配股票 ({stock_diff:.0f}%)"

        return AllocationSnapshot(
            date=date,
            erp=erp,
            stockRatio=allocation["stock"],
            bondRatio=allocation["bond"],
            cashRatio=allocation["cash"],
            action=action,
        )

    def apply_drawdown_override(
        self, current_drawdown: float, target_allocation: dict
    ) -> tuple[dict, str]:
        """
        回撤 SOP 覆盖配置
        当组合回撤超过阈值时，强制降低股票配置
        
        Returns:
            (adjusted_allocation, action_description)
        """
        if current_drawdown >= -10:
            # 回撤 < 10%: 正常运作
            return target_allocation, ""

        if current_drawdown >= -15:
            # 回撤 10%-15%: 暂停新开仓，维持现有配置
            return target_allocation, "⚠️ 回撤达10%，暂停新开仓"

        if current_drawdown >= -20:
            # 回撤 15%-20%: 股票仓位减半
            adjusted = {
                "stock": target_allocation["stock"] * 0.5,
                "bond": target_allocation["bond"] + target_allocation["stock"] * 0.3,
                "cash": target_allocation["cash"] + target_allocation["stock"] * 0.2,
            }
            return adjusted, "🔴 回撤达15%，股票仓位减半"

        # 回撤 > 20%: 全面转入防御
        return {
            "stock": 10, "bond": 50, "cash": 40,
        }, "🚨 回撤超20%，全面转入防御配置"


# 单例
erp_allocator = ERPAllocator()
