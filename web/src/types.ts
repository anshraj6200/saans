export type Metrics = { MAE: number; RMSE: number; R2: number; category_accuracy: number }

export interface CityRow {
  slug: string; name: string; median: number; pctPoor: number; rank: number
  cluster: number | null; bihar: boolean; insight: string
}

export interface Summary {
  generated: string; source: string; rows: number; allCities: number; modelCities: number
  dateRange: [string, string]
  pollutants: Record<string, number>
  models: Record<'h1' | 'h7', Record<string, Metrics>>
  intervalCoverage: Record<'h1' | 'h7', number>
  headToHead: { n: number; metrics: Record<string, Metrics> }
  alert: Record<'model' | 'persistence_rule', { precision: number; recall: number; F1: number; ROC_AUC: number }>
  importance: Array<{ feature: string; value: number }>
  diwali: { medianJumpPct: number; n: number; byYear: Array<{ year: number; medianJumpPct: number; cities: number }> }
  lockdown: { n: number; medianRawPct: number; medianDidPct: number; shareImproved: number; cities: Array<{ city: string; didPct: number }> }
  clusters: { k: number; silhouette: Record<string, number>; names: Record<string, string>
    points: Array<{ city: string; cluster: number; x: number; y: number; level: number }> }
  ranking: Array<{ city: string; median: number; pctPoor: number }>
  trends: { improving: number; worsening: number; n: number }
  bihar: string[]
  cities: CityRow[]
}

export interface CityData {
  name: string; insight: string; rank: number
  stats: { median: number; mean: number; days: number; pct_poor: number; pct_good_satisfactory: number
    worst_month: number; best_month: number; winter_summer_ratio: number }
  start: string
  daily: Array<number | null>
  monthly: Array<number | null>
  yearly: Array<{ year: number; median: number; pctPoor: number }>
  trend: { slope_per_year: number; p_value: number; first_year: number } | null
  diwali: number | null; lockdown: number | null
  backtest: { dates: string[]; actual: number[]; lgbm: number[]; lo: number[]; hi: number[]; lstm: Array<number | null> }
  anomalies: Array<{ date: string; aqi: number; expected: number; z: number }>
}
