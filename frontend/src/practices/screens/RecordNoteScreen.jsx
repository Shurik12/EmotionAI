import React, { useEffect, useRef, useState } from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { useHardwareBack } from '../useHardwareBack';

const formatClock = (seconds) => {
  const safe = Math.max(0, Math.round(seconds));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, '0')}`;
};

export const RecordNoteScreen = ({ t, format, durationSec, onBack, onSave, onDirtyChange }) => {
  const [text, setText] = useState('');
  const savingRef = useRef(false);

  useEffect(() => {
    onDirtyChange?.({ format });
    return () => onDirtyChange?.(null);
  }, [format, onDirtyChange]);
  const formatLabel =
    format === 'video' ? t('practices.record.video') : t('practices.record.voice');

  const handleBack = () => {
    if (text.trim() && !window.confirm(t('practices.record.discardNoteConfirm'))) return;
    onBack();
  };

  const save = (next) => {
    if (savingRef.current) return;
    savingRef.current = true;
    onSave(text, next);
  };

  useHardwareBack(() => {
    handleBack();
    return true;
  });

  return (
    <div className="practices-screen practices-record-note">
      <PracticesHeader title={t('practices.record.noteTitle')} onBack={handleBack} t={t} />

      <div className="practices-record-hero">
        <div className="practices-record-orb practices-record-orb--small" aria-hidden="true" />
        <h1>{t('practices.record.noteHeading')}</h1>
        <p>
          {formatLabel} · {formatClock(durationSec)}
        </p>
      </div>

      <div className="practices-record-privacy">
        <strong>{t('practices.record.privacyTitle')}</strong>
        <p>{t('practices.record.notePrivacy')}</p>
      </div>

      <label className="practices-note">
        <span>{t('practices.record.noteLabel')}</span>
        <textarea
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder={t('practices.record.notePlaceholder')}
          rows={3}
          maxLength={500}
        />
      </label>

      <div className="practices-card-actions">
        <button
          type="button"
          className="practices-btn practices-btn--primary"
          onClick={() => save('history')}
        >
          {t('practices.record.save')}
        </button>
        <button
          type="button"
          className="practices-btn"
          onClick={() => save('goal')}
        >
          {t('practices.record.chooseGoal')}
        </button>
      </div>

      <p className="practices-record-footnote">{t('practices.record.noteFootnote')}</p>
    </div>
  );
};
