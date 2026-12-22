const USER_AGENT =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36'

const EDGE_CACHE_TTL = 300

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, X-Pulse-Token',
}

function decodeXmlEntities(text) {
  return text
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim()
}

function extractTagValue(block, tagName) {
  const re = new RegExp(`<${tagName}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${tagName}>`, 'i')
  const match = block.match(re)
  return match ? decodeXmlEntities(match[1]) : ''
}

function extractRssItems(xmlText, limit = 25) {
  const items = []
  const itemRe = /<item\b[^>]*>([\s\S]*?)<\/item>/gi
  let match
  while ((match = itemRe.exec(xmlText)) !== null && items.length < limit) {
    const block = match[1]
    const title = extractTagValue(block, 'title')
    if (!title) continue
    const traffic = extractTagValue(block, 'ht:approx_traffic')
    items.push({
      title,
      rank: items.length + 1,
      traffic: traffic || undefined,
    })
  }
  return items
}

async function verifyToken(provided, expected) {
  if (!provided || !expected) return false
  const encoder = new TextEncoder()
  const [providedHash, expectedHash] = await Promise.all([
    crypto.subtle.digest('SHA-256', encoder.encode(provided)),
    crypto.subtle.digest('SHA-256', encoder.encode(expected)),
  ])
  return crypto.subtle.timingSafeEqual(providedHash, expectedHash)
}

async function fetchGoogleTrendsUS() {
  const resp = await fetch('https://trends.google.com/trending/rss?geo=US', {
    headers: { 'User-Agent': USER_AGENT },
    signal: AbortSignal.timeout(5500),
  })
  if (!resp.ok) throw new Error(`Google Trends RSS HTTP ${resp.status}`)
  const xml = await resp.text()
  const items = extractRssItems(xml, 25)
  return items.map((item) => ({
    platform: 'Google US',
    title: item.traffic ? `${item.title} (${item.traffic})` : item.title,
    rank: item.rank,
  }))
}

async function fetchGoogleNewsBusiness() {
  const resp = await fetch(
    'https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en',
    {
      headers: { 'User-Agent': USER_AGENT },
      signal: AbortSignal.timeout(5500),
    },
  )
  if (!resp.ok) throw new Error(`Google News Business RSS HTTP ${resp.status}`)
  const xml = await resp.text()
  const items = extractRssItems(xml, 25)
  return items.map((item) => ({
    platform: 'Google 财经',
    title: item.title,
    rank: item.rank,
  }))
}

async function fetchHackerNews() {
  const resp = await fetch(
    'https://hn.algolia.com/api/v1/search_by_date?tags=front_page&hitsPerPage=25',
    {
      headers: { 'User-Agent': USER_AGENT },
      signal: AbortSignal.timeout(5500),
    },
  )
  if (!resp.ok) throw new Error(`Hacker News HTTP ${resp.status}`)
  const data = await resp.json()
  const hits = Array.isArray(data?.hits) ? data.hits : []
  const out = []
  for (let i = 0; i < hits.length; i += 1) {
    const title = String(hits[i]?.title || '').trim()
    if (title) {
      out.push({
        platform: 'Hacker News',
        title,
        rank: i + 1,
      })
    }
  }
  return out
}

async function fetchCoinGeckoTrending() {
  const resp = await fetch('https://api.coingecko.com/api/v3/search/trending', {
    headers: { 'User-Agent': USER_AGENT },
    signal: AbortSignal.timeout(5500),
  })
  if (!resp.ok) throw new Error(`CoinGecko HTTP ${resp.status}`)
  const data = await resp.json()
  const coins = Array.isArray(data?.coins) ? data.coins : []
  return coins.slice(0, 10).map((entry, idx) => {
    const item = entry?.item || {}
    const name = String(item.name || 'Crypto').trim()
    const symbol = String(item.symbol || '').trim()
    const pct = item?.data?.price_change_percentage_24h?.usd
    const pctLabel = typeof pct === 'number' && Number.isFinite(pct)
      ? ` ${pct >= 0 ? '+' : ''}${pct.toFixed(1)}% 24h`
      : ''
    const symLabel = symbol ? ` (${symbol})` : ''
    return {
      platform: 'CoinGecko',
      title: `${name}${symLabel}${pctLabel}`,
      rank: idx + 1,
      assetHint: 'CRYPTO',
    }
  })
}

const US_FINANCE_APPS = [
  { match: 'coinbase', asset: 'CRYPTO' },
  { match: 'robinhood', asset: 'US' },
  { match: 'webull', asset: 'US' },
  { match: 'binance', asset: 'CRYPTO' },
  { match: 'crypto.com', asset: 'CRYPTO' },
  { match: 'fidelity', asset: 'US' },
  { match: 'charles schwab', asset: 'US' },
  { match: 'phantom', asset: 'CRYPTO' },
  { match: 'metamask', asset: 'CRYPTO' },
  { match: 'kalshi', asset: 'US' },
  { match: 'polymarket', asset: 'CRYPTO' },
  { match: 'moomoo', asset: 'US' },
  { match: 'sofi', asset: 'US' },
]

const CN_FINANCE_APPS = [
  '同花顺',
  '东方财富',
  '蚂蚁财富',
  '雪球',
  '大智慧',
  '通达信',
  '富途',
  '老虎',
  '天天基金',
  '涨乐财富通',
]

async function fetchAppStoreUS() {
  const resp = await fetch('https://rss.applemarketingtools.com/api/v2/us/apps/top-free/50/apps.json', {
    headers: { 'User-Agent': USER_AGENT },
    signal: AbortSignal.timeout(5500),
  })
  if (!resp.ok) throw new Error(`App Store US RSS HTTP ${resp.status}`)
  const data = await resp.json()
  const results = Array.isArray(data?.feed?.results) ? data.feed.results : []
  const out = []
  results.forEach((app, idx) => {
    const name = String(app?.name || '').trim()
    const lower = name.toLowerCase()
    if (!name) return
    const hit = US_FINANCE_APPS.find((entry) => lower.includes(entry.match))
    if (hit) {
      const rank = idx + 1
      out.push({
        platform: 'App Store US',
        title: `${name} #${rank} US Free Apps`,
        rank,
        assetHint: hit.asset,
      })
    }
  })
  return out
}

async function fetchAppStoreCN() {
  const resp = await fetch('https://rss.applemarketingtools.com/api/v2/cn/apps/top-free/50/apps.json', {
    headers: { 'User-Agent': USER_AGENT },
    signal: AbortSignal.timeout(5500),
  })
  if (!resp.ok) throw new Error(`App Store CN RSS HTTP ${resp.status}`)
  const data = await resp.json()
  const results = Array.isArray(data?.feed?.results) ? data.feed.results : []
  const out = []
  results.forEach((app, idx) => {
    const name = String(app?.name || '').trim()
    if (!name) return
    const matched = CN_FINANCE_APPS.some((kw) => name.includes(kw))
    if (matched) {
      const rank = idx + 1
      out.push({
        platform: 'App Store CN',
        title: `${name} 冲进国区免费榜 #${rank}`,
        rank,
        assetHint: 'CN',
      })
    }
  })
  return out
}

function classifyApeAsset(ticker, name, defaultAsset) {
  const upper = `${ticker} ${name}`.toUpperCase()
  if (/(GLD|GOLD|IAU|SLV|XAU|SILVER|NEM|BARRICK)/.test(upper)) return 'GOLD'
  if (/(BTC|BITCOIN|ETH|ETHEREUM|SOL|SOLANA|DOGE|XRP|CRYPTO|COIN|MSTR)/.test(upper)) return 'CRYPTO'
  return defaultAsset
}

async function fetchApeWisdom() {
  const endpoints = [
    { url: 'https://apewisdom.io/api/v1.0/filter/all-stocks/page/1', limit: 4, asset: 'US' },
    { url: 'https://apewisdom.io/api/v1.0/filter/all-crypto/page/1', limit: 3, asset: 'CRYPTO' },
  ]
  const settled = await Promise.allSettled(
    endpoints.map(async (ep) => {
      const resp = await fetch(ep.url, {
        headers: { 'User-Agent': USER_AGENT, Accept: 'application/json' },
        signal: AbortSignal.timeout(5500),
      })
      if (!resp.ok) throw new Error(`ApeWisdom HTTP ${resp.status}`)
      const data = await resp.json()
      const rows = Array.isArray(data?.results) ? data.results : []
      return rows.slice(0, ep.limit).map((row, idx) => {
        const ticker = String(row?.ticker || '').trim()
        const name = String(row?.name || ticker).trim()
        const mentions = Number(row?.mentions || 0)
        const prev = Number(row?.mentions_24h_ago || 0)
        let vel = ''
        if (prev > 0 && Number.isFinite(mentions)) {
          const pct = ((mentions - prev) / prev) * 100
          if (Math.abs(pct) >= 1) {
            vel = ` (${pct >= 0 ? '+' : ''}${Math.round(pct)}% 24h)`
          }
        }
        return {
          platform: 'ApeWisdom',
          title: `$${ticker} (${name}) · ${mentions} mentions${vel}`,
          rank: Number(row?.rank || idx + 1),
          assetHint: classifyApeAsset(ticker, name, ep.asset),
        }
      })
    }),
  )
  const out = []
  settled.forEach((res) => {
    if (res.status === 'fulfilled' && Array.isArray(res.value)) {
      out.push(...res.value)
    }
  })
  return out
}

function formatWikiDate(dateObj) {
  const y = dateObj.getUTCFullYear()
  const m = String(dateObj.getUTCMonth() + 1).padStart(2, '0')
  const d = String(dateObj.getUTCDate()).padStart(2, '0')
  return `${y}${m}${d}00`
}

async function fetchWikimediaSpikes() {
  const end = new Date(Date.now() - 86400 * 1000)
  const start = new Date(end.getTime() - 31 * 86400 * 1000)
  const startStr = formatWikiDate(start)
  const endStr = formatWikiDate(end)
  const articles = [
    { slug: 'Bitcoin', label: 'Bitcoin', asset: 'CRYPTO' },
    { slug: 'Nvidia', label: 'Nvidia', asset: 'US' },
    { slug: 'Gold_as_an_investment', label: 'Gold Investment', asset: 'GOLD' },
    { slug: 'Stock_market', label: 'Stock Market', asset: 'US' },
  ]
  const settled = await Promise.allSettled(
    articles.map(async (art) => {
      const url = `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/${art.slug}/daily/${startStr}/${endStr}`
      const resp = await fetch(url, {
        headers: { 'User-Agent': 'NEXTIFY-QuantPulse/1.0 (https://nextifyos.com)' },
        signal: AbortSignal.timeout(5500),
      })
      if (!resp.ok) throw new Error(`Wikimedia ${art.slug} HTTP ${resp.status}`)
      const data = await resp.json()
      const items = Array.isArray(data?.items) ? data.items : []
      if (items.length < 7) return null
      const latest = Number(items[items.length - 1]?.views || 0)
      const hist = items.slice(0, -1).map((x) => Number(x?.views || 0)).filter((v) => v > 0)
      if (!hist.length) return null
      const mean30 = hist.reduce((a, b) => a + b, 0) / hist.length
      if (mean30 <= 0) return null
      const ratio = latest / mean30
      return {
        label: art.label,
        asset: art.asset,
        ratio,
      }
    }),
  )
  const metrics = settled
    .filter((res) => res.status === 'fulfilled' && res.value)
    .map((res) => res.value)
    .sort((a, b) => b.ratio - a.ratio)
  if (!metrics.length) return []

  const spikes = metrics.filter((m) => m.ratio >= 1.25)
  const selected = spikes.length > 0 ? spikes : metrics.slice(0, 1)
  return selected.map((m, idx) => ({
    platform: 'Wikipedia',
    title: `${m.label} Wiki views ${m.ratio.toFixed(1)}x 30d avg`,
    rank: idx + 1,
    assetHint: m.asset,
  }))
}

export default {
  async fetch(request, env, ctx) {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS_HEADERS })
    }

    if (request.method !== 'GET') {
      return Response.json(
        { error: 'Method not allowed' },
        { status: 405, headers: CORS_HEADERS },
      )
    }

    const url = new URL(request.url)

    if (env?.PULSE_TOKEN) {
      const provided = request.headers.get('X-Pulse-Token') || url.searchParams.get('token') || ''
      const authorized = await verifyToken(provided, env.PULSE_TOKEN)
      if (!authorized) {
        return Response.json(
          { error: 'Unauthorized' },
          { status: 401, headers: CORS_HEADERS },
        )
      }
    }

    const force = url.searchParams.get('force') === '1'
    const cache = caches.default
    const cacheKey = new Request(`${url.origin}${url.pathname}`, { method: 'GET' })

    if (!force) {
      const cached = await cache.match(cacheKey)
      if (cached) {
        return cached
      }
    }

    try {
      const collectors = [
        { name: 'Google US', fn: fetchGoogleTrendsUS },
        { name: 'Google 财经', fn: fetchGoogleNewsBusiness },
        { name: 'Hacker News', fn: fetchHackerNews },
        { name: 'CoinGecko', fn: fetchCoinGeckoTrending },
        { name: 'App Store US', fn: fetchAppStoreUS },
        { name: 'App Store CN', fn: fetchAppStoreCN },
        { name: 'ApeWisdom', fn: fetchApeWisdom },
        { name: 'Wikipedia', fn: fetchWikimediaSpikes },
      ]

      const settled = await Promise.allSettled(collectors.map((c) => c.fn()))
      const sources = []
      const items = []

      settled.forEach((res, idx) => {
        const name = collectors[idx].name
        if (res.status === 'fulfilled' && Array.isArray(res.value) && res.value.length > 0) {
          sources.push(name)
          items.push(...res.value)
        } else if (res.status === 'rejected') {
          console.error(
            JSON.stringify({
              level: 'warn',
              source: name,
              error: res.reason instanceof Error ? res.reason.message : String(res.reason),
            }),
          )
        }
      })

      const payload = {
        updatedAt: new Date().toISOString(),
        sources,
        items,
      }

      const response = new Response(JSON.stringify(payload), {
        status: 200,
        headers: {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': `public, max-age=${EDGE_CACHE_TTL}`,
          ...CORS_HEADERS,
        },
      })

      ctx.waitUntil(cache.put(cacheKey, response.clone()))
      return response
    } catch (error) {
      console.error(
        JSON.stringify({
          level: 'error',
          path: url.pathname,
          error: error instanceof Error ? error.message : 'Unknown error',
        }),
      )
      return Response.json(
        { error: 'Failed to collect global pulse' },
        { status: 500, headers: CORS_HEADERS },
      )
    }
  },
}
