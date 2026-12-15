import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { useHardwareBack } from '../useHardwareBack';

const MicIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
    <rect x="9" y="3" width="6" height="11" rx="3" />
    <path d="M5 11a7 7 0 0 0 14 0M12 18v3M9 21h6" />
  </svg>
);

const VideoIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
    <rect x="3" y="6" width="13" height="12" rx="3" />
    <path d="M16 10l5-3v10l-5-3" />
    <circle cx="9.5" cy="12" r="2.2" />
  </svg>
);

export const RecordIntroScreen = ({ t, onBack, onSelectFormat }) => {
  useHardwareBack(() => {
    onBack();
    return true;
  });

  return (
    <div className="practices-screen practices-record-intro">
    <PracticesHeader title={t('practices.record.title')} onBack={onBack} t={t} />

    <div className="practices-record-hero">
      <div className="practices-record-orb" aria-hidden="true" />
      <h1>{t('practices.record.introTitle')}</h1>
      <p>{t('practices.record.introText')}</p>
    </div>

    <div className="practices-record-privacy">
      <strong>{t('practices.record.privacyTitle')}</strong>
      <p>{t('practices.record.privacyText')}</p>
    </div>

    <section className="practices-field">
      <h2>{t('practices.record.formatTitle')}</h2>
      <div className="practices-record-formats">
        <button
          type="button"
          className="practices-record-format"
          onClick={() => onSelectFormat('voice')}
        >
          <span className="practices-record-format-icon">
            <MicIcon />
          </span>
          <span>
            <strong>{t('practices.record.voice')}</strong>
            <small>{t('practices.record.voiceHint')}</small>
          </span>
        </button>

        <button
          type="button"
          className="practices-record-format"
          onClick={() => onSelectFormat('video')}
        >
          <span className="practices-record-format-icon">
            <VideoIcon />
          </span>
          <span>
            <strong>{t('practices.record.video')}</strong>
            <small>{t('practices.record.videoHint')}</small>
          </span>
        </button>
      </div>
      <p className="practices-hint">{t('practices.record.permissionHint')}</p>
    </section>
  </div>
  );
};
