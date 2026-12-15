import React from 'react';

// Small line glyphs for the three goals. They are decorative; the label next to
// each one carries the meaning, so the icons stay aria-hidden.
export const GoalGlyph = ({ goal }) => {
  const common = {
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.6,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': true,
  };

  if (goal === 'focus') {
    return (
      <svg {...common}>
        <circle cx="12" cy="12" r="8" />
        <circle cx="12" cy="12" r="3.2" />
        <path d="M12 2v2M12 20v2M2 12h2M20 12h2" />
      </svg>
    );
  }

  if (goal === 'switch') {
    return (
      <svg {...common}>
        <path d="M4 8h11a4 4 0 0 1 0 8H9" />
        <path d="M7 5L4 8l3 3" />
        <path d="M17 12l3 3-3 3" />
      </svg>
    );
  }

  return (
    <svg {...common}>
      <path d="M12 20c0-5 3-8 8-8-1 5-4 8-8 8z" />
      <path d="M12 20c0-5-3-8-8-8 1 5 4 8 8 8z" />
      <path d="M12 20V9" />
    </svg>
  );
};
