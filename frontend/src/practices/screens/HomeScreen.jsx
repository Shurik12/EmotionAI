import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';

const LeafIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M12 21c0-6 3.5-10 9-10-1 6-4.5 10-9 10z" />
    <path d="M12 21c0-6-3.5-10-9-10 1 6 4.5 10 9 10z" />
    <path d="M12 21V9" />
  </svg>
);

const ChatIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M4 5h16v11H9l-5 4V5z" />
    <path d="M8 9h8M8 12h5" />
  </svg>
);

const LayersIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M12 3l9 5-9 5-9-5 9-5z" />
    <path d="M3 12l9 5 9-5" />
    <path d="M3 16l9 5 9-5" />
  </svg>
);

export const HomeScreen = ({
  t,
  onPick,
  onRecord,
  onHistory,
  onSettings,
  historyCount = 0,
}) => (
  <div className="practices-screen practices-home">
    <PracticesHeader showBack={false} onSettings={onSettings} t={t} className="practices-header--home" />

    <div className="practices-home-hero">
      <h1>{t('practices.home.title')}</h1>
      <p className="practices-home-subtitle">{t('practices.home.subtitle')}</p>
    </div>

    <div className="practices-actions">
      <button
        type="button"
        className="practices-action practices-action--primary"
        onClick={onPick}
      >
        <span className="practices-action-icon">
          <LeafIcon />
        </span>
        <span className="practices-action-text">
          <strong>{t('practices.home.pick')}</strong>
        </span>
      </button>

      <button type="button" className="practices-action" onClick={onRecord}>
        <span className="practices-action-icon">
          <ChatIcon />
        </span>
        <span className="practices-action-text">
          <strong>{t('practices.home.record')}</strong>
        </span>
      </button>

      <button type="button" className="practices-action" onClick={onHistory}>
        <span className="practices-action-icon">
          <LayersIcon />
        </span>
        <span className="practices-action-text">
          <strong>{t('practices.home.history')}</strong>
        </span>
      </button>
    </div>

    {historyCount > 0 && (
      <p className="practices-home-note">
        {t('practices.home.savedCount', { count: historyCount })}
      </p>
    )}

    <p className="practices-home-footnote">{t('practices.home.footnote')}</p>
  </div>
);
