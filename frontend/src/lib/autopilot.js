// Pure helpers for the Autopilot tab (progress, durations, tone). Tested in test/autopilot.test.js.
export const FINISHED = ['done', 'warn', 'failed', 'skipped'];

export function progress(stages) {
  const total = stages.length || 1;
  const finished = stages.filter((s) => FINISHED.includes(s.state)).length;
  const running = stages.filter((s) => s.state === 'running').length;
  return { percent: Math.round(((finished + running * 0.5) / total) * 100), finished, total, current: stages.find((s) => s.state === 'running')?.label ?? null };
}

export function fmtDuration(sec) {
  if (sec == null || !isFinite(sec) || sec < 0) return '—';
  if (sec < 60) return `${sec < 10 ? sec.toFixed(1) : Math.round(sec)} s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return m < 60 ? `${m} min ${s} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

export const stageSeconds = (s, now) => (s.started ? (s.ended ?? now) - s.started : null);

// overall state -> how the banner looks and what it says
export function tone(state) {
  return ({
    idle: { kind: 'idle', headline: 'Not started' },
    running: { kind: 'run', headline: 'Running' },
    done: { kind: 'ok', headline: 'Finished' },
    partial: { kind: 'warn', headline: 'Finished with failures' },
    failed: { kind: 'fail', headline: 'Stopped: correctness gate failed' },
    blocked: { kind: 'warn', headline: 'Waiting' },
  })[state] ?? { kind: 'idle', headline: state };
}
export const isActive = (state) => state === 'running';
export const needsAttention = (state) => ['running', 'blocked', 'failed', 'partial'].includes(state);
