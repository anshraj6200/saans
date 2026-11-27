// CPCB National AQI categories and their official colour scheme.
export const BANDS = [
  { max: 50, name: 'Good', color: '#2e9d4f' },
  { max: 100, name: 'Satisfactory', color: '#9bcb5a' },
  { max: 200, name: 'Moderate', color: '#f2c94c' },
  { max: 300, name: 'Poor', color: '#f2994a' },
  { max: 400, name: 'Very Poor', color: '#e04f3f' },
  { max: 500, name: 'Severe', color: '#8e1b2b' },
]

export function band(aqi: number) {
  return BANDS.find((b) => aqi <= b.max) ?? BANDS[BANDS.length - 1]
}

export const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

export const FEATURE_LABELS: Record<string, string> = {
  lag_1: 'AQI yesterday', lag_2: 'AQI 2 days ago', lag_3: 'AQI 3 days ago', lag_7: 'AQI 1 week ago', lag_14: 'AQI 2 weeks ago',
  mean_7: '7-day average', mean_30: '30-day average', std_7: '7-day volatility', trend_7: '7-day trend',
  last_year: 'Same week last year', missing_7: 'Missing days (7d)', doy_sin: 'Season (sin)', doy_cos: 'Season (cos)',
  month: 'Month', dow: 'Day of week', diwali_days: 'Days to Diwali', city: 'City', horizon: 'Horizon',
}
