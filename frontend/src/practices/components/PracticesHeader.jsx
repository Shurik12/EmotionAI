import React from 'react';

const BackIcon = () => (
  <svg
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.8"
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    <path d="M15 18l-6-6 6-6" />
  </svg>
);

const SettingsIcon = () => (
  <svg
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.6"
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    <circle cx="12" cy="12" r="3" />
    <path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06A1.7 1.7 0 0 0 15 19.4a1.7 1.7 0 0 0-1 1.55V21a2 2 0 1 1-4 0v-.09A1.7 1.7 0 0 0 9 19.4a1.7 1.7 0 0 0-1.88.34l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-1.55-1H3a2 2 0 1 1 0-4h.09A1.7 1.7 0 0 0 4.6 9a1.7 1.7 0 0 0-.34-1.88l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.7 1.7 0 0 0 9 4.6a1.7 1.7 0 0 0 1-1.55V3a2 2 0 1 1 4 0v.09A1.7 1.7 0 0 0 15 4.6a1.7 1.7 0 0 0 1.88-.34l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.7 1.7 0 0 0 19.4 9c.2.6.77 1 1.55 1H21a2 2 0 1 1 0 4h-.09a1.7 1.7 0 0 0-1.51 1z" />
  </svg>
);

export const PracticesHeader = ({
  title,
  onBack,
  onSettings,
  showBack = true,
  t,
  className = '',
}) => {
  const withBack = showBack && Boolean(onBack);
  if (!withBack && !title && !onSettings) return null;

  return (
    <header className={`practices-header${title ? '' : ' practices-header--bare'} ${className}`.trim()}>
      <div className="practices-header-side">
        {withBack && (
          <button
            type="button"
            className="practices-icon-btn"
            onClick={onBack}
            aria-label={t('practices.common.back')}
          >
            <BackIcon />
          </button>
        )}
      </div>

      {title ? (
        <span className="practices-header-title">{title}</span>
      ) : (
        <span className="practices-header-gap" aria-hidden="true" />
      )}

      <div className="practices-header-side practices-header-side--right">
        {onSettings && (
          <button
            type="button"
            className="practices-icon-btn"
            onClick={onSettings}
            aria-label={t('practices.settings.title')}
          >
            <SettingsIcon />
          </button>
        )}
      </div>
    </header>
  );
};
