import { Chart, registerables, type ChartConfiguration } from 'chart.js'

Chart.register(...registerables)
Chart.defaults.font.family = "'Inter', system-ui, sans-serif"
Chart.defaults.color = '#5b5f6b'
Chart.defaults.plugins.legend.labels.boxWidth = 12
Chart.defaults.maintainAspectRatio = false

const live = new Map<string, Chart>()

/** Create or replace the chart on a canvas. */
export function draw(id: string, config: ChartConfiguration) {
  live.get(id)?.destroy()
  const el = document.getElementById(id) as HTMLCanvasElement
  live.set(id, new Chart(el, config))
}

export const INK = '#1d2230'
export const ACCENT = '#e0592a'
export const TEAL = '#1d7874'
export const MUTED = '#b6bac4'
export const CLUSTER_COLORS = ['#e0592a', '#1d7874', '#8e1b2b', '#6c8ebf', '#c49a2c', '#7a5195']
