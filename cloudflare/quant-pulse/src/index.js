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
    }
  })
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
