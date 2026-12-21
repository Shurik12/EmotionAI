import React, { useState } from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { getPractice } from '../utils/catalog';
import { GOALS } from '../utils/selection';
import { localize } from '../utils/i18n';
import {
  formatHistoryDate,
  formatWeekday,
  summarizeWeek,
} from '../utils/weekly';

const goalLabelKey = (goal) =>
  GOALS.find((item) => item.id === goal)?.labelKey || 'practices.goal.calm';

const answerLabel = (answer, t) => {
  if (answer === 'yes') return t('practices.result.yes');
  if (answer === 'somewhat') return t('practices.result.somewhat');
  if (answer === 'no') return t('practices.result.no');
  return t('practices.history.noAnswer');
};

const spentLabel = (seconds, t) => {
  if (!seconds) return '';
  if (seconds < 60) {
    return t('practices.history.spentSeconds', { n: Math.max(1, Math.round(seconds)) });
  }
  return t('practices.history.spent', { n: Math.max(1, Math.round(seconds / 60)) });
};

const formatClock = (seconds) => {
  const safe = Math.max(0, Math.round(seconds));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, '0')}`;
};

const PlayIcon = () => (
  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <path d="M8.5 5.8v12.4L18 12z" />
  </svg>
);

export const HistoryScreen = ({
  t,
  language,
  store,
  onSettings,
  onRepeat,
  onDelete,
  onUnfavorite,
  onUpdateAnswer,
  onDeleteNote,
  onPick,
}) => {
  const [filterPracticeId, setFilterPracticeId] = useState(null);
  const [editingId, setEditingId] = useState(null);

  const summary = summarizeWeek(store.attempts);
  const hasAttempts = store.attempts.length > 0;
  const hasFavorites = store.favorites.length > 0;
  const hasNotes = Array.isArray(store.notes) && store.notes.length > 0;

  // When a per-practice breakdown is selected, show exactly the completed
  // records that produced those week numbers (F07: open the records behind the
  // summary).
  const visibleAttempts = filterPracticeId
    ? summary.completedAttempts.filter((attempt) => attempt.practiceId === filterPracticeId)
    : store.attempts;

  return (
    <div className="practices-screen practices-history">
      <PracticesHeader showBack={false} onSettings={onSettings} t={t} />

      <section className="practices-week">
        <h1>{t('practices.history.title')}</h1>
        <p className="practices-week-caption">{t('practices.history.week')}</p>

        <div
          className="practices-week-days"
          role="group"
          aria-label={t('practices.history.weekAria', { count: summary.completed })}
        >
          {summary.days.map((day) => {
            const weekday = formatWeekday(day.date, language);
            return (
              <div
                key={day.date.toISOString()}
                className={`practices-week-day${day.active ? ' is-active' : ''}`}
                role="img"
                aria-label={`${weekday}${
                  day.active ? `, ${t('practices.history.dayActive')}` : ''
                }`}
              >
                <span>{weekday}</span>
                <i className={day.active ? 'is-active' : ''} aria-hidden="true" />
              </div>
            );
          })}
        </div>

        {summary.completed > 0 ? (
          <div className="practices-week-stats">
            <div>
              <strong>{summary.completed}</strong>
              <span>{t('practices.history.completed')}</span>
            </div>
            <div>
              <strong>{summary.yes}</strong>
              <span>{t('practices.history.helped')}</span>
            </div>
            <div>
              <strong>{summary.somewhat}</strong>
              <span>{t('practices.history.somewhat')}</span>
            </div>
            <div>
              <strong>{summary.skipped}</strong>
              <span>{t('practices.history.skipped')}</span>
            </div>
            <div>
              <strong>{summary.no}</strong>
              <span>{t('practices.history.notYet')}</span>
            </div>
          </div>
        ) : (
          <p className="practices-week-empty">{t('practices.history.weekEmpty')}</p>
        )}
      </section>

      {!hasAttempts && !hasFavorites && !hasNotes && (
        <div className="practices-empty">
          <h2>{t('practices.history.emptyTitle')}</h2>
          <p>{t('practices.history.emptyText')}</p>
          <button type="button" className="practices-btn practices-btn--primary" onClick={onPick}>
            {t('practices.history.first')}
          </button>
        </div>
      )}

      {summary.byPractice.length > 0 && (
        <section className="practices-history-section">
          <h2>{t('practices.history.byPractice')}</h2>
          <div className="practices-breakdown-list">
            {summary.byPractice.map((item, index) => {
              const active = filterPracticeId === item.practiceId;
              const featured = index === 0;
              const title =
                localize(item.title, language) || t('practices.history.noPractice');
              return (
                <button
                  key={item.practiceId}
                  type="button"
                  className={`practices-breakdown${featured ? ' practices-breakdown--featured' : ''}${
                    active ? ' is-active' : ''
                  }`}
                  aria-pressed={active}
                  onClick={() => setFilterPracticeId(active ? null : item.practiceId)}
                >
                  {featured ? (
                    <>
                      <strong>{title}</strong>
                      <span className="practices-breakdown-feature">
                        {item.yes > 0
                          ? t('practices.history.featureHelped', {
                              helped: item.yes,
                              completed: item.completed,
                            })
                          : t('practices.history.featureNoAnswer')}
                      </span>
                    </>
                  ) : (
                    <strong>{title}</strong>
                  )}
                  <span className="practices-breakdown-detail">
                    {t('practices.history.breakdown', {
                      completed: item.completed,
                      helped: item.yes,
                      slightly: item.somewhat,
                      skipped: item.skipped,
                    })}
                  </span>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {hasFavorites && (
        <section className="practices-history-section">
          <h2>{t('practices.history.saved')}</h2>
          <div className="practices-saved-list">
            {store.favorites.map((favorite) => {
              const practice = getPractice(favorite.practiceId);
              const available = Boolean(practice?.published);
              return (
                <div key={favorite.practiceId} className="practices-saved-item">
                  <div className="practices-saved-thumb" aria-hidden="true" />
                  <div className="practices-saved-text">
                    <strong>{localize(favorite.title || practice?.title, language)}</strong>
                    <span>
                      {available
                        ? t('practices.card.duration', {
                            n: Math.max(1, Math.round(practice.durationSec / 60)),
                          })
                        : t('practices.history.archive')}
                    </span>
                  </div>
                  <div className="practices-saved-actions">
                    <button
                      type="button"
                      className="practices-star-btn"
                      aria-label={t('practices.history.removeSaved')}
                      aria-pressed="true"
                      onClick={() =>
                        onUnfavorite({
                          practiceId: favorite.practiceId,
                          title: favorite.title,
                          version: favorite.version,
                        })
                      }
                    >
                      ★
                    </button>
                    <button
                      type="button"
                      className="practices-round-play"
                      disabled={!available}
                      aria-label={t('practices.history.repeat')}
                      title={t('practices.history.repeat')}
                      onClick={() => onRepeat(practice, null, 'favorite')}
                    >
                      <PlayIcon />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {hasNotes && (
        <section className="practices-history-section">
          <h2>{t('practices.history.notes')}</h2>
          <div className="practices-note-list">
            {store.notes.map((note) => (
              <article key={note.id} className="practices-note-item">
                <div className="practices-attempt-meta">
                  <span>{formatHistoryDate(note.createdAt, language)}</span>
                  <span>
                    {note.format === 'video'
                      ? t('practices.record.video')
                      : t('practices.record.voice')}{' '}
                    · {formatClock(note.durationSec)}
                  </span>
                </div>
                {note.text ? (
                  <p className="practices-note-text">{note.text}</p>
                ) : (
                  <p className="practices-note-text practices-note-text--muted">
                    {t('practices.history.noteNoText')}
                  </p>
                )}
                <div className="practices-attempt-actions">
                  <button
                    type="button"
                    className="practices-mini-btn practices-mini-btn--danger"
                    onClick={() => {
                      if (window.confirm(t('practices.history.removeNoteConfirm'))) {
                        onDeleteNote(note.id);
                      }
                    }}
                  >
                    {t('practices.history.remove')}
                  </button>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      {hasAttempts && (
        <section className="practices-history-section">
          <div className="practices-section-head">
            <h2>{t('practices.history.attempts')}</h2>
            {filterPracticeId && (
              <button
                type="button"
                className="practices-mini-btn"
                onClick={() => setFilterPracticeId(null)}
              >
                {t('practices.history.showAll')}
              </button>
            )}
          </div>

          {visibleAttempts.length === 0 ? (
            <p className="practices-week-empty">{t('practices.history.noWeekAttempts')}</p>
          ) : (
            <div className="practices-attempt-list">
              {visibleAttempts.map((attempt) => {
                const practice = getPractice(attempt.practiceId);
                const available = Boolean(practice?.published);
                const interrupted =
                  attempt.status === 'interrupted' || attempt.status === 'in_progress';
                const editing = editingId === attempt.id;

                return (
                  <article
                    key={attempt.id}
                    className={`practices-attempt${interrupted ? ' is-interrupted' : ''}`}
                  >
                    <div className="practices-attempt-meta">
                      <span>
                        {formatHistoryDate(
                          attempt.completedAt || attempt.endedAt || attempt.startedAt,
                          language,
                        )}
                      </span>
                      <span className="practices-attempt-meta-right">
                        {attempt.elapsedSec > 0 && (
                          <span>{spentLabel(attempt.elapsedSec, t)}</span>
                        )}
                        <span>{t(goalLabelKey(attempt.goal))}</span>
                      </span>
                    </div>
                    <h3>
                      {localize(attempt.practiceTitle, language) ||
                        t('practices.history.noPractice')}
                    </h3>
                    <p className="practices-attempt-answer">
                      {interrupted
                        ? t('practices.history.interrupted')
                        : answerLabel(attempt.answer, t)}
                    </p>
                    {attempt.note && <p className="practices-attempt-note">{attempt.note}</p>}

                    {editing && attempt.status === 'completed' && (
                      <div className="practices-answer-list practices-answer-list--inline">
                        {['yes', 'somewhat', 'no'].map((value) => (
                          <button
                            key={value}
                            type="button"
                            className={`practices-answer${
                              attempt.answer === value ? ' is-active' : ''
                            }`}
                            aria-pressed={attempt.answer === value}
                            onClick={() => {
                              onUpdateAnswer(attempt.id, value);
                              setEditingId(null);
                            }}
                          >
                            <span>{t(`practices.result.${value}`)}</span>
                            <span className="practices-answer-check" aria-hidden="true">
                              {attempt.answer === value ? '✓' : ''}
                            </span>
                          </button>
                        ))}
                        <button
                          type="button"
                          className="practices-mini-btn"
                          onClick={() => {
                            onUpdateAnswer(attempt.id, null);
                            setEditingId(null);
                          }}
                        >
                          {t('practices.result.skip')}
                        </button>
                      </div>
                    )}

                    <div className="practices-attempt-actions">
                      <button
                        type="button"
                        className="practices-mini-btn"
                        disabled={!available || interrupted}
                        onClick={() => onRepeat(practice, attempt, 'history')}
                      >
                        {available ? t('practices.history.repeat') : t('practices.history.archive')}
                      </button>
                      {attempt.status === 'completed' && (
                        <button
                          type="button"
                          className="practices-mini-btn"
                          onClick={() => setEditingId(editing ? null : attempt.id)}
                        >
                          {editing ? t('practices.common.cancel') : t('practices.history.edit')}
                        </button>
                      )}
                      <button
                        type="button"
                        className="practices-mini-btn practices-mini-btn--danger"
                        onClick={() => {
                          if (window.confirm(t('practices.history.removeConfirm'))) {
                            onDelete(attempt.id);
                          }
                        }}
                      >
                        {t('practices.history.remove')}
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      )}
    </div>
  );
};
