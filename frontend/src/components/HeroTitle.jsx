import React from 'react';

// Words focus in one after another (CSS animation with backwards fill: if animations cannot run, the text is simply there).
export default function HeroTitle({ text }) {
  return (
    <h1 aria-label={text}>
      {text.split(' ').map((w, i) => (
        <React.Fragment key={i}>{i > 0 && ' '}<span className="hero-word" style={{ '--d': `${i * 90}ms` }} aria-hidden="true">{w}</span></React.Fragment>
      ))}
    </h1>
  );
}
