import React from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { GoalGlyph } from '../components/GoalGlyph';
import { GOALS, DURATION_OPTIONS } from '../utils/selection';

export const PickerScreen = ({ t, draft, onChange, onBack, onSubmit, empty, showSound = true }) => (
  <div className="practices-screen">
    <PracticesHeader title={t('practices.goal.title')} onBack={onBack} t={t} />

    <div className="practices-picker">
      <p className="practices-kicker">{t('practices.goal.kicker')}</p>

      <div className="practices-goal-list" role="group" aria-label={t('practices.goal.title')}>
        {GOALS.map((goal) => {
          const active = draft.goal === goal.id;
          return (
            <button
              key={goal.id}
              type="button"
              className={`practices-goal${active ? ' is-active' : ''}`}
              aria-pressed={active}
              onClick={() => onChange({ ...draft, goal: goal.id })}
            >
              <span className="practices-goal-icon">
                <GoalGlyph goal={goal.id} />
              </span>
              <span>{t(goal.labelKey)}</span>
              <span className="practices-goal-check" aria-hidden="true">
                {active ? '✓' : ''}
              </span>
            </button>
          );
        })}
      </div>

      <section className="practices-field">
        <h2>{t('practices.conditions.timeTitle')}</h2>
        <div className="practices-chip-row">
          {DURATION_OPTIONS.map((minutes) => {
            const active = Number(draft.minutes) === minutes;
            return (
              <button
                key={minutes}
                type="button"
                className={`practices-chip${active ? ' is-active' : ''}`}
                aria-pressed={active}
                onClick={() => onChange({ ...draft, minutes })}
              >
                {t('practices.conditions.minutes', { n: minutes })}
              </button>
            );
          })}
        </div>
      </section>

      {showSound && (
        <section className="practices-field">
          <h2>{t('practices.conditions.soundTitle')}</h2>
          <div className="practices-chip-row">
            <button
              type="button"
              className={`practices-chip${!draft.sound ? ' is-active' : ''}`}
              aria-pressed={!draft.sound}
              onClick={() => onChange({ ...draft, sound: false })}
            >
              {t('practices.conditions.noSound')}
            </button>
            <button
              type="button"
              className={`practices-chip${draft.sound ? ' is-active' : ''}`}
              aria-pressed={draft.sound}
              onClick={() => onChange({ ...draft, sound: true })}
            >
              {t('practices.conditions.sound')}
            </button>
          </div>
          <p className="practices-hint">{t('practices.conditions.soundHint')}</p>
        </section>
      )}

      {empty && (
        <div className="practices-empty-inline" role="status">
          <strong>{t('practices.conditions.emptyTitle')}</strong>
          <p>{t('practices.conditions.emptyText')}</p>
        </div>
      )}

      <button type="button" className="practices-btn practices-btn--primary" onClick={onSubmit}>
        {t('practices.conditions.submit')}
      </button>
    </div>
  </div>
);
