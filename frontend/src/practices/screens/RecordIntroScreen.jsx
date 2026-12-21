import React, { useState } from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { useHardwareBack } from '../useHardwareBack';

const MicIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="9" y="3" width="6" height="11" rx="3" />
    <path d="M5 11a7 7 0 0 0 14 0M12 18v3M9 21h6" />
  </svg>
);

const VideoIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <rect x="3" y="6" width="13" height="12" rx="3" />
    <path d="M16 10l5-3v10l-5-3" />
    <circle cx="9.5" cy="12" r="2.2" />
  </svg>
);

export const RecordIntroScreen = ({ t, onBack, onSelectFormat }) => {
  const [format, setFormat] = useState('video');

  useHardwareBack(() => {
    onBack();
    return true;
  });

  return (
    <div className="practices-screen practices-record-intro">
      <PracticesHeader onBack={onBack} t={t} />

      <div className="practices-record-hero">
        <h1>{t('practices.record.introTitle')}</h1>
        <p>{t('practices.record.introText')}</p>
      </div>

      <div className="practices-record-stage" aria-hidden="true">
        <div className={`practices-record-circle${format === 'voice' ? ' is-voice' : ''}`}>
          <span className="practices-record-circle-shine" />
          {format === 'voice' && (
            <span className="practices-record-wave">
              <i /><i /><i /><i /><i /><i /><i />
            </span>
          )}
        </div>
      </div>

      <div className="practices-record-toggle" role="group" aria-label={t('practices.record.formatTitle')}>
        <button
          type="button"
          className={`practices-record-toggle-btn${format === 'video' ? ' is-active' : ''}`}
          aria-pressed={format === 'video'}
          onClick={() => setFormat('video')}
        >
          <VideoIcon />
          {t('practices.record.video')}
        </button>
        <button
          type="button"
          className={`practices-record-toggle-btn${format === 'voice' ? ' is-active' : ''}`}
          aria-pressed={format === 'voice'}
          onClick={() => setFormat('voice')}
        >
          <MicIcon />
          {t('practices.record.voice')}
        </button>
      </div>

      <div className="practices-record-privacy">
        <strong>{t('practices.record.privacyTitle')}</strong>
        <p>{t('practices.record.privacyText')}</p>
      </div>

      <button
        type="button"
        className="practices-btn practices-btn--primary"
        onClick={() => onSelectFormat(format)}
      >
        {t('practices.record.continue')}
      </button>
      <p className="practices-hint practices-record-hint">{t('practices.record.permissionHint')}</p>
    </div>
  );
};
