import React, { useState } from 'react';
import { RESULT_QUESTIONS } from '../utils/catalog';
import { localize } from '../utils/i18n';

const BookmarkIcon = ({ filled }) => (
  <svg
    viewBox="0 0 24 24"
    fill={filled ? 'currentColor' : 'none'}
    stroke="currentColor"
    strokeWidth="1.6"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    <path d="M6 4h12v17l-6-4-6 4V4z" />
  </svg>
);

export const ResultScreen = ({
  t,
  language,
  practice,
  goal,
  attempt,
  isFavorite,
  onToggleFavorite,
  onDone,
  onAnother,
  onAnswerChange,
  onNoteChange,
}) => {
  const [answer, setAnswer] = useState(attempt?.answer || null);
  const [note, setNote] = useState(attempt?.note || '');
  const [submitting, setSubmitting] = useState(false);

  const question =
    localize(RESULT_QUESTIONS[goal], language) || t('practices.result.question');

  const finish = (nextAnswer, next = 'history') => {
    if (submitting) return;
    setSubmitting(true);
    const payload = { answer: nextAnswer, note };
    if (next === 'another') onAnother(payload);
    else onDone(payload);
  };

  return (
    <div className="practices-screen practices-result">
      <div className="practices-result-hero">
        <p className="practices-kicker">{t('practices.result.kicker')}</p>
        <h1>{question}</h1>
        <p className="practices-result-practice">
          {localize(practice.title, language)} · {t('practices.card.duration', {
            n: Math.max(1, Math.round(practice.durationSec / 60)),
          })}
        </p>
      </div>

      <div className="practices-answer-list" role="group" aria-label={question}>
        {[
          { id: 'yes', label: t('practices.result.yes') },
          { id: 'somewhat', label: t('practices.result.somewhat') },
          { id: 'no', label: t('practices.result.no') },
        ].map((option) => {
          const active = answer === option.id;
          return (
            <button
              key={option.id}
              type="button"
              className={`practices-answer${active ? ' is-active' : ''}`}
              aria-pressed={active}
              onClick={() => {
                setAnswer(option.id);
                onAnswerChange?.(option.id);
              }}
            >
              <span>{option.label}</span>
              <span className="practices-answer-check" aria-hidden="true">
                {active ? '✓' : ''}
              </span>
            </button>
          );
        })}
      </div>

      <button
        type="button"
        className={`practices-save-practice${isFavorite ? ' is-saved' : ''}`}
        aria-pressed={isFavorite}
        onClick={onToggleFavorite}
      >
        <BookmarkIcon filled={isFavorite} />
        <span>
          {isFavorite ? t('practices.result.saved') : t('practices.result.save')}
        </span>
      </button>

      {answer === 'no' && (
        <div className="practices-result-no" role="status">
          <strong>{t('practices.result.noTitle')}</strong>
          <p>{t('practices.result.noText')}</p>
          <div className="practices-result-no-actions">
            <button
              type="button"
              className="practices-btn practices-btn--primary"
              onClick={() => finish('no', 'another')}
            >
              {t('practices.result.another')}
            </button>
            <button
              type="button"
              className="practices-btn practices-btn--ghost"
              onClick={() => finish('no', 'history')}
            >
              {t('practices.result.finish')}
            </button>
          </div>
        </div>
      )}

      <label className="practices-note">
        <span>{t('practices.result.note')}</span>
        <textarea
          value={note}
          onChange={(event) => {
            const next = event.target.value;
            setNote(next);
            onNoteChange?.(next);
          }}
          placeholder={t('practices.result.notePlaceholder')}
          rows={3}
          maxLength={500}
        />
      </label>

      <div className="practices-result-actions">
        <button
          type="button"
          className="practices-btn practices-btn--primary practices-result-done"
          disabled={submitting}
          onClick={() => finish(answer, 'history')}
        >
          {t('practices.result.done')}
        </button>

        <button
          type="button"
          className="practices-skip"
          disabled={submitting}
          onClick={() => {
            setAnswer(null);
            onAnswerChange?.(null);
            finish(null, 'history');
          }}
        >
          {t('practices.result.skip')}
        </button>
      </div>
    </div>
  );
};
