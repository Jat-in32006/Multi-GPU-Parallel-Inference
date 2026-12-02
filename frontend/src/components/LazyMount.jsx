import React from 'react';
import { useInView } from '../lib/motion.js';

// Mounts children only once scrolled into view, so a chart plays its own entrance animation when you reach it (not at page load,
// off-screen). Shows a shimmering skeleton of the same height meanwhile; with reduced motion / no IntersectionObserver it mounts immediately.
export default function LazyMount({ height = 280, children }) {
  const [ref, seen] = useInView({ rootMargin: '0px 0px 10% 0px', threshold: 0.01 });
  return (
    <div ref={ref} style={seen ? undefined : { minHeight: height }}>
      {seen ? children : <div className="skeleton" style={{ height }} aria-hidden="true" />}
    </div>
  );
}
