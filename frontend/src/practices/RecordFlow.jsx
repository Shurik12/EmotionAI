import React, { useState } from 'react';
import { RecordIntroScreen } from './screens/RecordIntroScreen';
import { RecordCaptureScreen } from './screens/RecordCaptureScreen';
import { RecordNoteScreen } from './screens/RecordNoteScreen';

// Internal state machine for F02: intro -> capture -> note. The original blob
// stays inside RecordCaptureScreen and is discarded when capture completes;
// `onSaveNote` receives only format/duration/text.
export const RecordFlow = ({ t, onClose, onQuickPick, onSaveNote, onDirtyChange }) => {
  const [stage, setStage] = useState('intro');
  const [format, setFormat] = useState('voice');
  const [capture, setCapture] = useState(null);

  const selectFormat = (nextFormat) => {
    setFormat(nextFormat);
    setStage('capture');
  };

  const completeCapture = (nextCapture) => {
    setCapture(nextCapture);
    setStage('note');
  };

  const saveNote = (text, next) => {
    onSaveNote(
      {
        format,
        durationSec: capture?.durationSec || 0,
        text,
      },
      next,
    );
  };

  if (stage === 'capture') {
    return (
      <RecordCaptureScreen
        key={format}
        t={t}
        format={format}
        onBack={() => setStage('intro')}
        onComplete={completeCapture}
        onTryVoice={() => selectFormat('voice')}
        onQuickPick={onQuickPick}
        onDirtyChange={onDirtyChange}
      />
    );
  }

  if (stage === 'note') {
    return (
      <RecordNoteScreen
        t={t}
        format={format}
        durationSec={capture?.durationSec || 0}
        onBack={onClose}
        onSave={saveNote}
        onDirtyChange={onDirtyChange}
      />
    );
  }

  return (
    <RecordIntroScreen
      t={t}
      onBack={onClose}
      onSelectFormat={selectFormat}
    />
  );
};
