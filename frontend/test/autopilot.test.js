import test from 'node:test';
import assert from 'node:assert/strict';
import { progress, fmtDuration, stageSeconds, tone, needsAttention } from '../src/lib/autopilot.js';
import { countValue, easeOutCubic } from '../src/lib/motion.js';

const S = (state) => ({ id: state, label: state, state });

test('progress counts finished stages (done/warn/failed/skipped) and half-credits the running one', () => {
  assert.deepEqual(progress([S('pending'), S('pending')]), { percent: 0, finished: 0, total: 2, current: null });
  assert.equal(progress([S('done'), S('done'), S('pending'), S('pending')]).percent, 50);
  const p = progress([S('done'), S('running'), S('pending'), S('pending')]);
  assert.equal(p.percent, Math.round((1.5 / 4) * 100)); assert.equal(p.current, 'running');
  assert.equal(progress([S('done'), S('warn'), S('failed'), S('skipped')]).percent, 100);
  assert.equal(progress([]).percent, 0);
});

test('durations read well and never lie about missing data', () => {
  assert.equal(fmtDuration(null), '—'); assert.equal(fmtDuration(-1), '—');
  assert.equal(fmtDuration(4.26), '4.3 s'); assert.equal(fmtDuration(42), '42 s'); assert.equal(fmtDuration(125), '2 min 5 s'); assert.equal(fmtDuration(3900), '1 h 5 min');
  assert.equal(stageSeconds({ started: 10, ended: 14 }, 99), 4); assert.equal(stageSeconds({ started: 10, ended: null }, 25), 15); assert.equal(stageSeconds({ started: null }, 25), null);
});

test('tone and attention rules', () => {
  assert.equal(tone('blocked').kind, 'warn'); assert.equal(tone('done').kind, 'ok'); assert.equal(tone('failed').kind, 'fail'); assert.equal(tone('nope').headline, 'nope');
  assert.ok(needsAttention('blocked') && needsAttention('running') && !needsAttention('done') && !needsAttention('idle'));
});

test('count-up easing: starts at the start, ends at the end, never overshoots, clamps time', () => {
  assert.equal(countValue(0, 100, 0), 0); assert.equal(countValue(0, 100, 1), 100); assert.equal(countValue(10, 50, 5), 50); assert.equal(countValue(10, 50, -3), 10);
  assert.ok(easeOutCubic(0.5) > 0.5 && countValue(0, 100, 0.3) < 100 && countValue(0, 100, 0.3) > 0);
  let last = -1; for (let t = 0; t <= 1; t += 0.1) { const v = countValue(0, 80, t); assert.ok(v >= last); last = v; }
});
