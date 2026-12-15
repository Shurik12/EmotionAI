import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { localize } from '../utils/i18n';

const formatDuration = (seconds) => Math.max(1, Math.round(seconds / 60));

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
  const formatLabel =
    practice.format === 'audio'
      ? t('practices.card.formatAudio')
      : t('practices.card.formatText');

  return (
    <div className="practices-screen">
      <PracticesHeader title={t('practices.card.title')} onBack={onBack} t={t} />

      <article className="practices-practice-card">
        <div className="practices-practice-art" aria-hidden="true">
          <span className="practices-practice-ring" />
          <span className="practices-practice-stone" />
        </div>

        <p className="practices-kicker">
          {t('practices.card.duration', { n: minutes })} · {formatLabel}
        </p>
        <h1>{localize(practice.title, language)}</h1>
        <p className="practices-practice-summary">{localize(practice.summary, language)}</p>

        <ol className="practices-step-preview">
          {practice.steps.slice(0, 3).map((step, index) => (
            <li key={`${practice.id}-preview-${index}`}>
              <span className="practices-step-index">{index + 1}</span>
              <span>{localize(step.text, language)}</span>
            </li>
          ))}
        </ol>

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
