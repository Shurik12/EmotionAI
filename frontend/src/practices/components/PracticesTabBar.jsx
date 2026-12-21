import React from 'react';

const TodayIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M12 20c0-4.5 2.7-7.6 7-7.6-.8 4.5-3.6 7.6-7 7.6z" />
    <path d="M12 20c0-4.5-2.7-7.6-7-7.6.8 4.5 3.6 7.6 7 7.6z" />
    <path d="M12 20V9" />
  </svg>
);

const PracticesIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M3 9c2.2 0 2.2-2 4.4-2s2.2 2 4.4 2 2.2-2 4.4-2 2.2 2 4.8 2" />
    <path d="M3 14c2.2 0 2.2-2 4.4-2s2.2 2 4.4 2 2.2-2 4.4-2 2.2 2 4.8 2" />
    <path d="M3 19c2.2 0 2.2-2 4.4-2s2.2 2 4.4 2 2.2-2 4.4-2 2.2 2 4.8 2" />
  </svg>
);

const HistoryIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M12 3l9 5-9 5-9-5 9-5z" />
    <path d="M3 12l9 5 9-5" />
    <path d="M3 16l9 5 9-5" />
  </svg>
);

const ITEMS = [
  { id: 'home', labelKey: 'practices.tabs.today', Icon: TodayIcon },
  { id: 'picker', labelKey: 'practices.tabs.practices', Icon: PracticesIcon },
  { id: 'history', labelKey: 'practices.tabs.history', Icon: HistoryIcon },
];

export const PracticesTabBar = ({ t, active, onChange }) => (
  <nav className="practices-tabbar" aria-label={t('practices.navLabel')}>
    {ITEMS.map(({ id, labelKey, Icon }) => {
      const isActive = active === id;
      return (
        <button
          key={id}
          type="button"
          className={`practices-tabbar-item${isActive ? ' is-active' : ''}`}
          aria-current={isActive ? 'page' : undefined}
          onClick={() => {
            if (!isActive) onChange(id);
          }}
        >
          <Icon />
          <span>{t(labelKey)}</span>
        </button>
      );
    })}
  </nav>
);
