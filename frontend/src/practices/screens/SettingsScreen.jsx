import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';

export const SettingsScreen = ({ t, store, onBack, onClear, onPrivacy, cleared }) => (
  <div className="practices-screen practices-settings">
    <PracticesHeader title={t('practices.settings.title')} onBack={onBack} t={t} />

    <section className="practices-settings-block">
      <h2>{t('practices.settings.storageTitle')}</h2>
      <p>{t('practices.settings.storageText')}</p>
      <p className="practices-settings-counts">
        {t('practices.settings.counts', {
          attempts: store.attempts.length,
          favorites: store.favorites.length,
          notes: store.notes.length,
        })}
      </p>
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
    </section>

    <section className="practices-settings-block">
      <h2>{t('practices.settings.supportTitle')}</h2>
      <p>{t('practices.settings.supportText')}</p>
      <a className="practices-link" href="mailto:support@razuma.tech">
        support@razuma.tech
      </a>
    </section>

    <section className="practices-settings-block">
      <h2>{t('practices.settings.aboutTitle')}</h2>
      <p>{t('practices.settings.aboutText')}</p>
      <button type="button" className="practices-btn practices-btn--ghost" onClick={onPrivacy}>
        {t('practices.settings.privacy')}
      </button>
    </section>

    <p className="practices-settings-version">{t('practices.settings.version')}</p>
  </div>
);
