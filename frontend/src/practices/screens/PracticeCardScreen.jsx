import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { localize } from '../utils/i18n';

const formatDuration = (seconds) => Math.max(1, Math.round(seconds / 60));

const ClockIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <circle cx="12" cy="12" r="8.5" />
    <path d="M12 7.5V12l3 2" />
  </svg>
);

const SoundIcon = ({ on }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M4 9h3l4-3v12l-4-3H4V9z" />
    {on ? (
      <>
        <path d="M15 9.5c1.2 1.2 1.2 3.8 0 5" />
        <path d="M17.5 7c2.4 2.4 2.4 7.6 0 10" />
      </>
    ) : (
      <path d="M15.5 10l4 4m0-4l-4 4" />
    )}
  </svg>
);

export const PracticeCardScreen = ({
  t,
  language,
  practice,
  onBack,
  onStart,
  onAnother,
  onAdjust,
  noMore,
}) => {
  const minutes = formatDuration(practice.durationSec);
  const hasSound = practice.requiresSound || practice.format === 'audio';
  const formatLabel =
    practice.format === 'audio'
      ? t('practices.card.formatAudio')
      : t('practices.card.formatText');

  return (
    <div className="practices-screen practices-card-screen">
      <PracticesHeader onBack={onBack} t={t} />

      <article className="practices-practice-card">
        <div className="practices-card-meta">
          <span>
            <ClockIcon />
            {t('practices.card.duration', { n: minutes })}
          </span>
          <span>
            <SoundIcon on={hasSound} />
            {hasSound ? t('practices.conditions.sound') : t('practices.conditions.noSound')}
          </span>
          <span>{formatLabel}</span>
        </div>

        <h1>{localize(practice.title, language)}</h1>
        <p className="practices-practice-summary">{localize(practice.summary, language)}</p>

        <div className="practices-practice-panel">
          <ol className="practices-step-preview">
            {practice.steps.slice(0, 3).map((step, index) => (
              <li key={`${practice.id}-preview-${index}`}>
                <span className="practices-step-index">{index + 1}</span>
                <span>{localize(step.text, language)}</span>
              </li>
            ))}
          </ol>
        </div>

        {noMore && (
          <div className="practices-empty-inline" role="status">
            <strong>{t('practices.card.noMore')}</strong>
            <p>{t('practices.card.noMoreHint')}</p>
          </div>
        )}

        <div className="practices-card-actions">
          <button type="button" className="practices-btn practices-btn--primary" onClick={onStart}>
            {t('practices.card.start')}
          </button>
          {noMore ? (
            <button type="button" className="practices-btn practices-btn--ghost" onClick={onAdjust}>
              {t('practices.conditions.change')}
            </button>
          ) : (
            <button type="button" className="practices-btn practices-btn--ghost" onClick={onAnother}>
              {t('practices.card.another')}
            </button>
          )}
        </div>
      </article>
    </div>
  );
};
