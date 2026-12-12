import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx
from cachetools import TTLCache

from app.core.config import settings
from app.services.market_data import DEFAULT_HEADERS

logger = logging.getLogger(__name__)

# 每个扩展观察赛道对应的政策与行业关键词
SECTOR_POLICY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "DISC_SEMI": (
        "半导体", "芯片", "集成电路", "晶圆", "光刻机", "大基金", "算力芯片",
        "存储芯片", "HBM", "国产替代", "先进封装", "GPU", "EDA",
    ),
    "DISC_MED": (
        "医药", "创新药", "生物医药", "集采", "医保目录", "医疗器械", "CXO",
        "医疗", "药监局", "商业健康险", "临床试验",
    ),
    "DISC_CONS": (
        "消费", "以旧换新", "促消费", "消费券", "家电", "零售", "社零",
        "食品饮料", "白酒", "免税", "文旅", "内需", "补贴",
    ),
    "DISC_NEW": (
        "新能源", "光伏", "锂电", "储能", "风电", "新能源车", "电动车",
        "特高压", "电网", "固态电池", "反内卷", "绿电", "碳中和",
    ),
    "DISC_SECUR": (
        "券商", "证券", "资本市场", "并购重组", "IPO", "印花税", "降准",
        "降息", "平准", "互换便利", "中长期资金", "投行",
    ),
    "DISC_DEF": (
        "军工", "国防", "航天", "商业航天", "低空经济", "卫星", "导弹",
        "军费", "大飞机", "无人机", "舰船",
    ),
    "DISC_AI": (
        "人工智能", "大模型", "算力", "AI应用", "具身智能", "人形机器人",
        "数据中心", "智算中心", "Agent", "多模态", "AI",
    ),
    "DISC_CHINEXT": (
        "创业板", "民营经济", "专精特新", "新质生产力", "硬科技", "独角兽",
    ),
    "DISC_CSI500": (
        "中盘股", "专精特新", "制造强国", "设备更新", "工业母机", "稳增长",
    ),
    "DISC_N225": (
        "日本央行", "日经", "日元", "日本股市", "春斗", "东京", "日银",
    ),
    "DISC_DAX": (
        "欧洲央行", "欧元区", "德国", "财政刺激", "欧股", "DAX",
    ),
    "DISC_METAL": (
        "有色金属", "铜", "铝", "稀土", "锂", "钴", "钨", "锑", "白银",
        "资源税", "矿产", "铜价", "工业金属",
    ),
}

SECTOR_CATALYST_LABELS: Dict[str, str] = {
    "DISC_SEMI": "芯片/国产替代",
    "DISC_MED": "创新药/医保",
    "DISC_CONS": "扩内需/促消费",
    "DISC_NEW": "风光储/反内卷",
    "DISC_SECUR": "活跃资本市场",
    "DISC_DEF": "国防/低空航天",
    "DISC_AI": "AI/算力基建",
    "DISC_CHINEXT": "成长创新",
    "DISC_CSI500": "中盘制造/稳增长",
    "DISC_N225": "日本宏观/汇率",
    "DISC_DAX": "欧洲宏观/财政",
    "DISC_METAL": "资源品/工业金属",
}

POLICY_BULLISH_WORDS: Tuple[str, ...] = (
    "支持", "扶持", "补贴", "以旧换新", "利好", "鼓励", "扩大", "提振",
    "增量", "降准", "降息", "回购", "增持", "加码", "推进", "突破",
    "加快", "免税", "放宽", "试点", "刺激", "获批", "纳入医保", "反内卷",
    "优化", "新高", "增长", "反弹", "上调",
)

POLICY_BEARISH_WORDS: Tuple[str, ...] = (
    "制裁", "限制", "加征关税", "关税", "打压", "监管", "立案", "调查",
    "下调", "减持", "停产", "警示", "萎缩", "暴跌", "承压", "收紧",
    "违约", "下滑", "加息",
)

HTML_RE = re.compile(r"<[^>]+>")


def _clean_text(raw: str) -> str:
    txt = HTML_RE.sub(" ", str(raw or ""))
    return re.sub(r"\s+", " ", txt).strip()


class PolicyRadarService:
    """实时财经/政策快讯抓取 + 赛道催化映射 + 可选 Gemini 一句话提炼"""

    _news_cache: TTLCache = TTLCache(maxsize=2, ttl=900)
    _gemini_cache: TTLCache = TTLCache(maxsize=4, ttl=21600)

    async def fetch_news(self, force: bool = False) -> Tuple[List[Dict[str, str]], List[str]]:
        if not force and "feed" in self._news_cache:
            return self._news_cache["feed"]

        items: List[Dict[str, str]] = []
        sources: List[str] = []

        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
            sina_res, em_res = await asyncio.gather(
                self._fetch_sina_7x24(client),
                self._fetch_eastmoney_7x24(client),
            )

        if sina_res:
            sources.append("新浪7x24")
            items.extend(sina_res)
        if em_res:
            sources.append("东财快讯")
            items.extend(em_res)

        deduped: List[Dict[str, str]] = []
        seen_prefixes = set()
        for it in items:
            t = it["title"]
            key = t[:28]
            if len(t) < 8 or key in seen_prefixes:
                continue
            seen_prefixes.add(key)
            deduped.append(it)

        result = (deduped, sources)
        if deduped:
            self._news_cache["feed"] = result
        return result

    async def _fetch_sina_7x24(self, client: httpx.AsyncClient) -> List[Dict[str, str]]:
        try:
            r = await client.get(
                "https://zhibo.sina.com.cn/api/zhibo/feed",
                params={
                    "page": "1",
                    "page_size": "40",
                    "zhibo_id": "152",
                    "tag_id": "0",
                    "dire": "f",
                    "dpc": "1",
                },
                headers={**DEFAULT_HEADERS, "Referer": "https://finance.sina.com.cn/7x24/"},
            )
            r.raise_for_status()
            rows = (((r.json() or {}).get("result") or {}).get("data") or {}).get("feed", {}).get("list") or []
            out: List[Dict[str, str]] = []
            for row in rows:
                txt = _clean_text(row.get("rich_text") or "")
                if not txt:
                    continue
                if len(txt) > 120:
                    txt = txt[:118] + "…"
                ctime = str(row.get("create_time") or "")
                out.append({"title": txt, "source": "新浪7x24", "time": ctime[5:16] if len(ctime) >= 16 else ctime})
            return out
        except Exception as exc:
            logger.warning("Sina 7x24 policy fetch failed: %s", exc)
            return []

    async def _fetch_eastmoney_7x24(self, client: httpx.AsyncClient) -> List[Dict[str, str]]:
        try:
            r = await client.get(
                "https://np-listapi.eastmoney.com/comm/web/getFastNewsList",
                params={
                    "client": "web",
                    "biz": "web_724",
                    "fastColumn": "102",
                    "sortEnd": "",
                    "pageSize": "40",
                    "req_trace": "1",
                },
                headers={**DEFAULT_HEADERS, "Referer": "https://kuaixun.eastmoney.com/"},
            )
            r.raise_for_status()
            rows = ((r.json() or {}).get("data") or {}).get("fastNewsList") or []
            out: List[Dict[str, str]] = []
            for row in rows:
                txt = _clean_text(row.get("title") or row.get("summary") or "")
                if not txt:
                    continue
                if len(txt) > 120:
                    txt = txt[:118] + "…"
                stime = str(row.get("showTime") or "")
                out.append({"title": txt, "source": "东财快讯", "time": stime[5:16] if len(stime) >= 16 else stime})
            return out
        except Exception as exc:
            logger.warning("Eastmoney 7x24 policy fetch failed: %s", exc)
            return []

    def match_sectors(self, news_items: List[Dict[str, str]]) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        for fund_key, kws in SECTOR_POLICY_KEYWORDS.items():
            matched_news: List[Dict[str, str]] = []
            bull_score = 0
            bear_score = 0
            for item in news_items:
                title = item["title"]
                upper = title.upper()
                if any((kw.upper() in upper if kw.isascii() else kw in title) for kw in kws):
                    matched_news.append(item)
                    if any(w in title for w in POLICY_BULLISH_WORDS):
                        bull_score += 1
                    if any(w in title for w in POLICY_BEARISH_WORDS):
                        bear_score += 1

            short_topic = SECTOR_CATALYST_LABELS.get(fund_key, "赛道动向")
            if not matched_news:
                tone = "neutral"
                tag = "暂无强政策催化"
                bonus = 0.0
            elif bull_score > bear_score:
                tone = "bullish"
                tag = f"政策催化 · {short_topic}"
                bonus = 12.0 if len(matched_news) >= 2 else 7.0
            elif bear_score > bull_score:
                tone = "cautious"
                tag = f"外部承压 · {short_topic}"
                bonus = -8.0
            else:
                tone = "bullish" if len(matched_news) >= 2 else "neutral"
                tag = f"资讯聚焦 · {short_topic}"
                bonus = 4.0 if len(matched_news) >= 2 else 1.5

            results[fund_key] = {
                "policyTone": tone,
                "policyTag": tag,
                "policyHeadlines": matched_news[:2],
                "policyBonus": bonus,
            }
        return results

    async def enrich_top_picks_with_gemini(
        self, picks: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, str], bool]:
        """若配置了 GEMINI_API_KEY，基于真实抓到的政策快讯为 Top 3 提炼一句话点评；未配置则返回空。"""
        api_key = (settings.GEMINI_API_KEY or "").strip()
        api_url = (settings.GEMINI_API_URL or "").strip().rstrip("/")
        if not api_key or not api_url or not picks:
            return {}, False

        sig_key = "|".join(f"{p['fundKey']}:{p['drawdownFromPeakPct']:.1f}:{len(p['policyHeadlines'])}" for p in picks)
        if sig_key in self._gemini_cache:
            return self._gemini_cache[sig_key], True

        lines = []
        for p in picks:
            hl_txt = " / ".join(h["title"] for h in p.get("policyHeadlines", [])) or "无直接快讯命中"
            lines.append(
                f"- {p['fundKey']} ({p['name']}): 距高点回撤 {p['drawdownFromPeakPct']}%, 回前高空间 +{p['upsideToPeakPct']}%, 快讯: {hl_txt}"
            )

        prompt = (
            "你是严谨的基金投研助手。请仅根据下面提供的真实回撤指标和快讯，为每个赛道各写一句不超过28字的中文关注理由（不要编造未出现的政策或数据）。"
            "严格返回 JSON 对象，键为 fundKey，值为一句话理由：\n" + "\n".join(lines)
        )

        endpoint = f"{api_url}/v1beta/models/{settings.GEMINI_MODEL}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=4.5) as client:
                r = await client.post(
                    endpoint,
                    params={"key": api_key},
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                r.raise_for_status()
                body = r.json() or {}
            text = (
                (((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [{}])[0].get("text")
                or ""
            )
            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                return {}, False
            parsed = json.loads(m.group(0))
            cleaned = {str(k): str(v).strip()[:60] for k, v in parsed.items() if v}
            if cleaned:
                self._gemini_cache[sig_key] = cleaned
                return cleaned, True
        except Exception as exc:
            logger.warning("Gemini policy enrichment skipped: %s", exc)
        return {}, False


policy_radar_service = PolicyRadarService()
