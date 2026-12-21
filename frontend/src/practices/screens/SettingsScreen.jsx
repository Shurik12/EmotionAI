import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';

const Icon = ({ children }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {children}
  </svg>
);

const PersonIcon = () => (
  <Icon>
    <circle cx="12" cy="8" r="3.4" />
    <path d="M5 20c.8-3.5 3.5-5.5 7-5.5s6.2 2 7 5.5" />
  </Icon>
);

const StackIcon = () => (
  <Icon>
    <path d="M12 4l8 4-8 4-8-4 8-4z" />
    <path d="M4 12l8 4 8-4" />
    <path d="M4 16l8 4 8-4" />
  </Icon>
);

const TrashIcon = () => (
  <Icon>
    <path d="M5 7h14M9 7V5h6v2M7 7l1 12h8l1-12" />
    <path d="M10 11v5M14 11v5" />
  </Icon>
);

const HeadsetIcon = () => (
  <Icon>
    <path d="M5 13a7 7 0 0 1 14 0" />
    <rect x="3.5" y="13" width="4" height="6" rx="2" />
    <rect x="16.5" y="13" width="4" height="6" rx="2" />
  </Icon>
);

const ChevronIcon = () => (
  <svg className="practices-row-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M9 6l6 6-6 6" />
  </svg>
);

export const SettingsScreen = ({
  t,
  store,
  onBack,
  onHistory,
  onClear,
  onPrivacy,
  cleared,
}) => (
  <div className="practices-screen practices-settings">
    <PracticesHeader onBack={onBack} t={t} />

    <h1 className="practices-screen-title">{t('practices.settings.title')}</h1>

    <section className="practices-settings-group">
      <h2>{t('practices.settings.personalData')}</h2>
      <div className="practices-settings-card">
        {onHistory && (
          <button type="button" className="practices-settings-row" onClick={onHistory}>
            <span className="practices-settings-row-icon"><PersonIcon /></span>
            <span className="practices-settings-row-text">
              <strong>{t('practices.settings.myRecords')}</strong>
              <small>{t('practices.settings.myRecordsHint')}</small>
            </span>
            <ChevronIcon />
          </button>
        )}

        <details className="practices-settings-row practices-settings-details">
          <summary>
            <span className="practices-settings-row-icon"><StackIcon /></span>
            <span className="practices-settings-row-text">
              <strong>{t('practices.settings.storageTitle')}</strong>
              <small>
                {t('practices.settings.counts', {
                  attempts: store.attempts.length,
                  favorites: store.favorites.length,
                  notes: store.notes.length,
                })}
              </small>
            </span>
            <ChevronIcon />
          </summary>
          <div className="practices-settings-details-body">
            <p>{t('practices.settings.storageText')}</p>
            <button
              type="button"
              className="practices-btn practices-btn--danger"
              onClick={() => {
                if (window.confirm(t('practices.settings.clearConfirm'))) onClear();
              }}
            >
              {t('practices.settings.clear')}
            </button>
            {cleared && (
              <p className="practices-settings-cleared" role="status">
                {t('practices.settings.cleared')}
              </p>
            )}
          </div>
        </details>

        <button type="button" className="practices-settings-row" onClick={onPrivacy}>
          <span className="practices-settings-row-icon"><TrashIcon /></span>
          <span className="practices-settings-row-text">
            <strong>{t('practices.settings.deleteData')}</strong>
            <small>{t('practices.settings.deleteDataHint')}</small>
          </span>
          <ChevronIcon />
        </button>
      </div>
    </section>

    <section className="practices-settings-group">
      <h2>{t('practices.settings.help')}</h2>
      <div className="practices-settings-card">
        <a className="practices-settings-row" href="mailto:support@razuma.tech">
          <span className="practices-settings-row-icon"><HeadsetIcon /></span>
          <span className="practices-settings-row-text">
            <strong>{t('practices.settings.contactSupport')}</strong>
            <small>{t('practices.settings.supportText')}</small>
          </span>
          <ChevronIcon />
        </a>
      </div>
    </section>

    <section className="practices-settings-group">
      <h2>{t('practices.settings.aboutTitle')}</h2>
      <div className="practices-settings-about">
        <p>{t('practices.settings.aboutText')}</p>
        <button type="button" className="practices-btn practices-btn--ghost" onClick={onPrivacy}>
          {t('practices.settings.privacy')}
        </button>
      </div>
    </section>

    <p className="practices-settings-version">{t('practices.settings.version')}</p>
  </div>
);
