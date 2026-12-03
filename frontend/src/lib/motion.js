// Motion system. Everything here honours prefers-reduced-motion and degrades to "content just appears" when IntersectionObserver is missing
// (including server-side rendering), so no content is ever hidden by an animation that cannot run.
import { useEffect, useRef, useState } from 'react';

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && !!window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const canObserve = () => typeof IntersectionObserver !== 'undefined';

export const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
export const countValue = (from, to, t) => from + (to - from) * easeOutCubic(Math.min(Math.max(t, 0), 1));

// true once the element has been scrolled into view (then stays true)
export function useInView({ rootMargin = '0px 0px -6% 0px', threshold = 0.08 } = {}) {
  const ref = useRef(null);
  const [seen, setSeen] = useState(() => !canObserve() || prefersReducedMotion());
  useEffect(() => {
    if (seen) return undefined;
    const el = ref.current;
    if (!el) return undefined;
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { setSeen(true); io.disconnect(); } }, { rootMargin, threshold });
    io.observe(el);
    return () => io.disconnect();
  }, [seen, rootMargin, threshold]);
  return [ref, seen];
}

// animates a number towards `target` (from the previous value), once `start` is true
export function useCountUp(target, { duration = 900, decimals = 0, start = true } = {}) {
  const [val, setVal] = useState(() => (typeof window === 'undefined' || prefersReducedMotion() ? target : 0));
  const from = useRef(typeof window === 'undefined' || prefersReducedMotion() ? target : 0);
  useEffect(() => {
    if (!start) return undefined;
    // A hidden tab throttles or stops requestAnimationFrame, which used to leave every counter showing a stale 0.
    if (prefersReducedMotion() || (typeof document !== 'undefined' && document.hidden)) { setVal(target); from.current = target; return undefined; }
    let raf;
    const t0 = performance.now();
    const f0 = from.current;
    const tick = (now) => {
      const t = (now - t0) / duration;
      setVal(countValue(f0, target, t));
      if (t < 1) raf = requestAnimationFrame(tick); else from.current = target;
    };
    raf = requestAnimationFrame(tick);
    // same reason, for a tab that becomes hidden mid-animation: land on the real number, never on 0
    const safety = setTimeout(() => { setVal(target); from.current = target; }, duration + 120);
    return () => { cancelAnimationFrame(raf); clearTimeout(safety); };
  }, [target, start, duration]);
  return Number(val.toFixed(decimals));
}

// scroll-reveal for every card / KPI, staggered by DOM order within a batch. One shared observer; a failsafe reveals everything after 4 s.
let shared = null;
function observer() {
  if (!shared) shared = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('is-in'); shared.unobserve(e.target); } }), { threshold: 0.06, rootMargin: '0px 0px -4% 0px' });
  return shared;
}
export function useRevealAll() {
  useEffect(() => {
    const els = [...document.querySelectorAll('.card:not([data-seen]), .kpi:not([data-seen])')];
    if (!els.length) return;
    els.forEach((el, i) => { el.setAttribute('data-seen', '1'); el.setAttribute('data-reveal', ''); el.style.setProperty('--i', String(Math.min(i, 8))); });
    if (prefersReducedMotion() || !canObserve()) { els.forEach((el) => el.classList.add('is-in')); return; }
    const io = observer();
    els.forEach((el) => io.observe(el));
    setTimeout(() => els.forEach((el) => el.classList.add('is-in')), 4000); // never leave content hidden
  });
}
