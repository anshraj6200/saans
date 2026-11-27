import './style.css'
import { BANDS, band, FEATURE_LABELS, MONTHS } from './aqi'
import { calendar } from './calendar'
import { ACCENT, CLUSTER_COLORS, draw, INK, MUTED, TEAL } from './charts'
import type { CityData, Metrics, Summary } from './types'

const base = import.meta.env.BASE_URL
const $ = (id: string) => document.getElementById(id)!
const fmt = (n: number, d = 0) => n.toLocaleString('en-IN', { maximumFractionDigits: d, minimumFractionDigits: d })
const cache = new Map<string, CityData>()

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(`${base}data/${path}`)
  if (!r.ok) throw new Error(`${path}: ${r.status}`)
  return r.json()
}

function metricsTable(rows: Record<string, Metrics>, highlight = 'LightGBM') {
  const best = Math.min(...Object.values(rows).map((m) => m.MAE))
  return `<table><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Right category</th></tr></thead><tbody>${
    Object.entries(rows).map(([k, m]) => `<tr class="${m.MAE === best ? 'best' : ''} ${k.startsWith(highlight) ? 'hl' : ''}">
      <td>${k}</td><td>${fmt(m.MAE, 1)}</td><td>${fmt(m.RMSE, 1)}</td><td>${fmt(m.R2, 2)}</td><td>${fmt(m.category_accuracy * 100)}%</td></tr>`).join('')
  }</tbody></table>`
}

// ---------------- national story ----------------
function renderSummary(s: Summary) {
  const patna = s.cities.find((c) => c.name === 'Patna')
  const h2h = s.headToHead.metrics
  const best = Object.entries(h2h).sort((a, b) => a[1].MAE - b[1].MAE)[0]
  $('lede').innerHTML = `${fmt(s.rows)} daily readings from India’s Central Pollution Control Board, covering ${s.allCities} cities from ${s.dateRange[0].slice(0, 4)} to ${s.dateRange[1].slice(0, 4)}. Explored with statistics, tested with natural experiments, and forecast with machine learning and deep learning.`
  const cards = [
    { big: `+${fmt(s.diwali.medianJumpPct)}%`, text: 'jump in AQI the day after Diwali, compared with the week before (median of ' + s.diwali.n + ' city-years)' },
    { big: `${fmt(s.lockdown.medianDidPct)}%`, text: `change in AQI during the 2020 lockdown after removing the seasonal effect (difference-in-differences, ${s.lockdown.n} cities)` },
    patna ? { big: `${fmt(patna.pctPoor)}%`, text: `of days in Patna were “Poor” or worse since 2021. It ranks #${patna.rank} of ${s.cities.length} cities.` } : null,
    { big: `R² ${fmt(best[1].R2, 2)}`, text: `next-day forecast accuracy on 2023 (${best[0]}), with 80% intervals that cover ${fmt(s.intervalCoverage.h1 * 100)}% of real values` },
  ].filter(Boolean) as Array<{ big: string; text: string }>
  $('findings').innerHTML = cards.map((c) => `<div class="finding"><strong>${c.big}</strong><span>${c.text}</span></div>`).join('')

  // city picker
  $('city-list').innerHTML = s.cities.map((c) => `<option value="${c.name}"></option>`).join('')
  const quick = ['Patna', 'Delhi', 'Muzaffarpur', 'Gaya', 'Mumbai', 'Bengaluru', 'Kolkata', 'Lucknow'].filter((n) => s.cities.some((c) => c.name === n))
  $('quick').innerHTML = quick.map((n) => `<button data-city="${n}">${n}</button>`).join('')
  $('quick').addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest('button')
    if (b) selectCity(s, b.dataset.city!)
  })
  const input = $('city-search') as HTMLInputElement
  input.addEventListener('change', () => { if (s.cities.some((c) => c.name === input.value)) selectCity(s, input.value) })

  // legend
  $('legend').innerHTML = BANDS.map((b) => `<span><i style="background:${b.color}"></i>${b.name}</span>`).join('') + '<span><i style="background:var(--empty)"></i>No data</span>'

  // ranking
  const top = s.ranking.slice(0, 20)
  const bihar = new Set(s.bihar)
  draw('c-ranking', {
    type: 'bar',
    data: { labels: top.map((r) => r.city), datasets: [
      { label: 'Median AQI', data: top.map((r) => r.median), backgroundColor: top.map((r) => bihar.has(r.city) ? ACCENT : '#3b4256'), borderRadius: 4 },
    ] },
    options: { indexAxis: 'y', plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: (c) => `${top[c.dataIndex].pctPoor}% of days Poor or worse` } } },
      scales: { x: { grid: { color: '#eee' }, title: { display: true, text: 'Median AQI since 2021' } }, y: { grid: { display: false } } } },
  })

  // Diwali
  $('diwali-text').textContent = `Across ${s.diwali.n} city-years, the day after Diwali was a median ${fmt(s.diwali.medianJumpPct)}% worse than the week before. 2020, a Covid year with firecracker bans in many places, is the only exception.`
  draw('c-diwali', {
    type: 'bar',
    data: { labels: s.diwali.byYear.map((d) => String(d.year)), datasets: [{ label: '% jump', data: s.diwali.byYear.map((d) => d.medianJumpPct),
      backgroundColor: s.diwali.byYear.map((d) => d.medianJumpPct > 0 ? ACCENT : MUTED), borderRadius: 4 }] },
    options: { plugins: { legend: { display: false } }, scales: { y: { title: { display: true, text: '% change in AQI' }, grid: { color: '#eee' } }, x: { grid: { display: false } } } },
  })

  // lockdown histogram
  const bins = Array.from({ length: 14 }, (_, i) => -80 + i * 10)
  const counts = bins.map((b) => s.lockdown.cities.filter((c) => c.didPct >= b && c.didPct < b + 10).length)
  $('lockdown-text').textContent = `In the lockdown window, AQI was ${fmt(-s.lockdown.medianRawPct)}% lower than in 2018–19. Part of that is a general trend, so we subtract each city’s change in Jan–Feb 2020. That leaves a ${fmt(-s.lockdown.medianDidPct)}% drop, and ${fmt(s.lockdown.shareImproved * 100)}% of cities improved.`
  draw('c-lockdown', {
    type: 'bar',
    data: { labels: bins.map((b) => `${b}%`), datasets: [{ label: 'cities', data: counts, backgroundColor: bins.map((b) => b < 0 ? TEAL : MUTED), borderRadius: 3 }] },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { title: (c) => `${bins[c[0].dataIndex]}% to ${bins[c[0].dataIndex] + 10}%` } } },
      scales: { x: { title: { display: true, text: 'Season-adjusted change in AQI' }, grid: { display: false } }, y: { title: { display: true, text: 'Cities' }, grid: { color: '#eee' } } } },
  })

  // clusters
  const names = s.clusters.names
  $('groups-text').textContent = `K-means groups the cities by the shape and level of their yearly pollution cycle. The number of groups (${s.clusters.k}) was chosen by silhouette score. Each dot is a city, and nearby cities have similar air through the year. Hover over a dot to see the city.`
  draw('c-clusters', {
    type: 'scatter',
    data: { datasets: Object.keys(names).map((k) => ({
      label: names[k], backgroundColor: CLUSTER_COLORS[+k % CLUSTER_COLORS.length] + 'cc',
      data: s.clusters.points.filter((p) => p.cluster === +k).map((p) => ({ x: p.x, y: p.y, city: p.city, level: p.level })),
      pointRadius: (c: any) => (bihar.has(c.raw?.city) ? 7 : 4.5), pointBorderColor: (c: any) => (bihar.has(c.raw?.city) ? INK : 'transparent'),
    })) as any },
    options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c: any) => `${c.raw.city}: average AQI ${c.raw.level}` } } },
      scales: { x: { title: { display: true, text: 'Principal component 1' }, grid: { color: '#f1f1f1' } }, y: { title: { display: true, text: 'Principal component 2' }, grid: { color: '#f1f1f1' } } } },
  })

  // models
  $('t-h2h').innerHTML = metricsTable(h2h) + `<p class="note">${fmt(s.headToHead.n)} city-days in 2023.</p>`
  $('t-h7').innerHTML = metricsTable(s.models.h7) + `<p class="note">80% interval coverage: ${fmt(s.intervalCoverage.h7 * 100, 1)}%.</p>`
  const imp = s.importance.slice(0, 10)
  draw('c-importance', {
    type: 'bar',
    data: { labels: imp.map((i) => FEATURE_LABELS[i.feature] ?? i.feature), datasets: [{ data: imp.map((i) => i.value), backgroundColor: ACCENT, borderRadius: 3 }] },
    options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: 'AQI points' }, grid: { color: '#eee' } }, y: { grid: { display: false } } } },
  })
  const a = s.alert.model, p = s.alert.persistence_rule
  $('t-alert').innerHTML = `<table><thead><tr><th></th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>
    <tr class="hl"><td>LightGBM classifier</td><td>${fmt(a.precision * 100)}%</td><td>${fmt(a.recall * 100)}%</td><td>${fmt(a.F1, 2)}</td></tr>
    <tr><td>Rule: “today is Poor”</td><td>${fmt(p.precision * 100)}%</td><td>${fmt(p.recall * 100)}%</td><td>${fmt(p.F1, 2)}</td></tr></tbody></table>`
  $('honest').textContent = `Honest note: air quality is very “sticky”, so “tomorrow = today” is a strong baseline. The models beat it, modestly one day ahead and more clearly a week ahead (R² ${fmt(s.models.h7.LightGBM.R2, 2)} vs ${fmt(s.models.h7['7-day average'].R2, 2)}). Weather data (wind, temperature inversions, rain) is the biggest missing ingredient.`
  $('source').innerHTML = `Data: ${s.source}. Generated ${s.generated}.`
}

// ---------------- one city ----------------
async function selectCity(s: Summary, name: string) {
  const row = s.cities.find((c) => c.name === name)
  if (!row) return
  ;($('city-search') as HTMLInputElement).value = name
  document.querySelectorAll('#quick button').forEach((b) => b.classList.toggle('on', (b as HTMLElement).dataset.city === name))
  const d = cache.get(row.slug) ?? await getJSON<CityData>(`city/${row.slug}.json`)
  cache.set(row.slug, d)

  $('city-name').textContent = d.name
  $('city-insight').textContent = d.insight
  const med = d.stats.median
  $('city-chips').innerHTML = [
    `<span class="chip" style="--c:${band(med).color}"><b>${fmt(med)}</b> median AQI · ${band(med).name}</span>`,
    `<span class="chip"><b>${fmt(d.stats.pct_poor)}%</b> Poor days</span>`,
    `<span class="chip"><b>#${d.rank}</b> of ${s.cities.length}</span>`,
  ].join('')

  // calendar with year buttons
  const startYear = +d.start.slice(0, 4)
  const years = Array.from({ length: 2023 - startYear + 1 }, (_, i) => startYear + i)
  const show = (y: number) => {
    calendar($('calendar'), d.start, d.daily, y)
    document.querySelectorAll('#years button').forEach((b) => b.classList.toggle('on', +(b as HTMLElement).dataset.y! === y))
  }
  $('years').innerHTML = years.map((y) => `<button data-y="${y}">${y}</button>`).join('')
  $('years').onclick = (e) => { const b = (e.target as HTMLElement).closest('button'); if (b) show(+b.dataset.y!) }
  show(2023)

  draw('c-monthly', {
    type: 'bar',
    data: { labels: MONTHS, datasets: [{ data: d.monthly.map((v) => v ?? 0), backgroundColor: d.monthly.map((v) => band(v ?? 0).color), borderRadius: 4 }] },
    options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, grid: { color: '#eee' } }, x: { grid: { display: false } } } },
  })
  draw('c-yearly', {
    type: 'line',
    data: { labels: d.yearly.map((y) => String(y.year)), datasets: [
      { label: 'Median AQI', data: d.yearly.map((y) => y.median), borderColor: INK, backgroundColor: INK, tension: 0.3, yAxisID: 'y' },
      { label: '% Poor days', data: d.yearly.map((y) => y.pctPoor), borderColor: ACCENT, backgroundColor: ACCENT, borderDash: [4, 3], tension: 0.3, yAxisID: 'y1' },
    ] },
    options: { plugins: { legend: { position: 'bottom' } }, scales: {
      y: { beginAtZero: true, grid: { color: '#eee' }, title: { display: true, text: 'AQI' } },
      y1: { beginAtZero: true, position: 'right', grid: { display: false }, title: { display: true, text: '% days' } } } },
  })
  const bt = d.backtest
  draw('c-backtest', {
    type: 'line',
    data: { labels: bt.dates, datasets: [
      { label: '80% interval', data: bt.hi, borderColor: 'transparent', backgroundColor: 'rgba(224,89,42,.14)', fill: '+1', pointRadius: 0 },
      { label: '_lo', data: bt.lo, borderColor: 'transparent', pointRadius: 0, fill: false },
      { label: 'Actual', data: bt.actual, borderColor: INK, borderWidth: 1.4, pointRadius: 0 },
      { label: 'LightGBM', data: bt.lgbm, borderColor: ACCENT, borderWidth: 1.4, pointRadius: 0 },
      ...(bt.lstm.length ? [{ label: 'LSTM', data: bt.lstm, borderColor: TEAL, borderWidth: 1.1, pointRadius: 0, hidden: true }] : []),
    ] },
    options: { interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'bottom', labels: { filter: (i) => i.text !== '_lo' } }, tooltip: { filter: (i) => i.dataset.label !== '_lo' } },
      scales: { x: { type: 'category', ticks: { maxTicksLimit: 12, callback: function (v) { const l = this.getLabelForValue(v as number); return MONTHS[+l.slice(5, 7) - 1] } }, grid: { display: false } },
        y: { beginAtZero: true, grid: { color: '#eee' }, title: { display: true, text: 'AQI' } } } },
  })
  $('anomalies').innerHTML = d.anomalies.length
    ? `<table><thead><tr><th>Date</th><th>AQI</th><th>Usual for that time</th><th>Robust z</th></tr></thead><tbody>${d.anomalies.map((a) =>
        `<tr><td>${a.date}</td><td><span class="dot" style="background:${band(a.aqi).color}"></span>${a.aqi}</td><td>${a.expected}</td><td>${fmt(a.z, 1)}</td></tr>`).join('')}</tbody></table>`
    : '<p class="muted">No unusual spikes found.</p>'
  history.replaceState(null, '', `#city=${encodeURIComponent(name)}`)
}

async function main() {
  try {
    const s = await getJSON<Summary>('summary.json')
    renderSummary(s)
    const fromHash = decodeURIComponent(location.hash.match(/city=([^&]+)/)?.[1] ?? '')
    await selectCity(s, s.cities.some((c) => c.name === fromHash) ? fromHash : 'Patna')
  } catch (e) {
    $('lede').textContent = `Could not load the data (${(e as Error).message}).`
  }
}
main()
