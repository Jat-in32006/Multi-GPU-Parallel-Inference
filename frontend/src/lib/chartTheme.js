// Shared chart styling using the design tokens (CSS variables), so charts follow light/dark themes.
export const COLORS = ['var(--accent)', 'var(--ink)', '#d97706', '#2563eb', '#16a34a', '#9333ea'];
// fixed colour per named series so the same system has the same colour in every chart; reference lines are dashed steel
const BY_NAME = { 'TP only': 'var(--accent)', 'PP only': 'var(--ink)', 'TP×PP': '#d97706', deepspeed: '#2563eb', vllm: '#16a34a' };
export const seriesColor = (name, i, dashed) => (dashed ? 'var(--steel)' : BY_NAME[name] || COLORS[i % COLORS.length]);
export const axisLabel = (value, extra = {}) => ({ value, fill: 'var(--steel)', fontFamily: 'var(--font-mono)', fontSize: 11, ...extra });
export const MUTED = 'var(--steel)';
export const axisProps = {
  stroke: 'var(--line)',
  tick: { fill: 'var(--steel)', fontSize: 11, fontFamily: 'var(--font-mono)' },
};
export const gridProps = { stroke: 'var(--line)', strokeDasharray: '3 3' };
export const tooltipProps = {
  contentStyle: { background: 'var(--paper)', border: '1px solid var(--line)', borderRadius: 8, fontFamily: 'var(--font-mono)', fontSize: 12, color: 'var(--ink)' },
  labelStyle: { color: 'var(--steel)' },
  itemStyle: { color: 'var(--ink)' },
};
export const legendProps = { wrapperStyle: { fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--steel)' } };
