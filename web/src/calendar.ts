import { band, MONTHS } from './aqi'

/** A GitHub-style calendar heatmap of one year's daily AQI, drawn as SVG. */
export function calendar(el: HTMLElement, start: string, daily: Array<number | null>, year: number) {
  const s = new Date(start + 'T00:00:00Z')
  const first = new Date(Date.UTC(year, 0, 1))
  const days = (Date.UTC(year + 1, 0, 1) - first.getTime()) / 864e5
  const cell = 13, gap = 2, top = 18, left = 26
  const offset = first.getUTCDay()
  const weeks = Math.ceil((days + offset) / 7)
  const w = left + weeks * (cell + gap), h = top + 7 * (cell + gap)
  let svg = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Daily AQI in ${year}">`
  ;['Mon', 'Wed', 'Fri'].forEach((d, i) => { svg += `<text x="0" y="${top + (i * 2 + 1) * (cell + gap) + 10}" class="cal-l">${d}</text>` })
  let lastMonth = -1
  for (let i = 0; i < days; i++) {
    const d = new Date(first.getTime() + i * 864e5)
    const idx = Math.round((d.getTime() - s.getTime()) / 864e5)
    const v = idx >= 0 && idx < daily.length ? daily[idx] : null
    const col = Math.floor((i + offset) / 7), row = (i + offset) % 7
    const x = left + col * (cell + gap), y = top + row * (cell + gap)
    if (d.getUTCMonth() !== lastMonth && row < 3) {
      lastMonth = d.getUTCMonth()
      svg += `<text x="${x}" y="11" class="cal-l">${MONTHS[lastMonth]}</text>`
    }
    const fill = v == null ? 'var(--empty)' : band(v).color
    const label = `${d.toISOString().slice(0, 10)}: ${v == null ? 'no data' : `AQI ${v} (${band(v).name})`}`
    svg += `<rect x="${x}" y="${y}" width="${cell}" height="${cell}" rx="2.5" fill="${fill}"><title>${label}</title></rect>`
  }
  el.innerHTML = svg + '</svg>'
}
