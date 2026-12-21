import React, { useEffect, useRef } from 'react';
import { PracticesHeader } from '../components/PracticesHeader';
import { RECORD_MAX_SECONDS, useRecorder } from '../useRecorder';
import { useHardwareBack } from '../useHardwareBack';
import { track } from '../utils/analytics';

const formatClock = (seconds) => {
  const safe = Math.max(0, Math.round(seconds));
  return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, '0')}`;
};

export const RecordCaptureScreen = ({
  t,
  format,
  onBack,
  onComplete,
  onTryVoice,
  onQuickPick,
  onDirtyChange,
}) => {
  const recorder = useRecorder({ format, maxSeconds: RECORD_MAX_SECONDS });
  const videoRef = useRef(null);
  const deniedTrackedRef = useRef(false);
  const completingRef = useRef(false);

  const {
    phase,
    errorKey,
    stream,
    duration,
    previewUrl,
    maxSeconds,
    prepare,
    start,
    stop,
    reset,
    cancel,
  } = recorder;

  useEffect(() => {
    prepare();
  }, [prepare]);

  useEffect(() => {
    const dirty = phase === 'recording' || phase === 'preview' ? { format } : null;
    onDirtyChange?.(dirty);
    return () => onDirtyChange?.(null);
  }, [phase, format, onDirtyChange]);

  useEffect(() => {
    if (
      phase === 'error' &&
      errorKey === 'practices.record.errorDenied' &&
      !deniedTrackedRef.current
    ) {
      deniedTrackedRef.current = true;
      track('permission_denied', { format });
    }
  }, [phase, errorKey, format]);

  useEffect(() => {
    const element = videoRef.current;
    if (!element) return undefined;
    if (element.srcObject !== stream) element.srcObject = stream;
    return () => {
      if (element.srcObject === stream) element.srcObject = null;
    };
  }, [stream]);

  useEffect(() => {
    if (phase === 'preview') completingRef.current = false;
  }, [phase]);

  const handleBack = () => {
    const hadRecording = phase === 'recording' || phase === 'preview';
    if (hadRecording) {
      if (!window.confirm(t('practices.record.cancelConfirm'))) return;
      track('recording_cancelled', { format });
    }
    cancel();
    onBack();
  };

  useHardwareBack(() => {
    handleBack();
    return true;
  });

  const handleComplete = () => {
    if (completingRef.current) return;
    completingRef.current = true;
    const durationSec = duration;
    track('recording_confirmed', { format, duration_sec: durationSec });
    cancel();
    onComplete({ durationSec });
  };

  const handleStart = () => {
    if (start()) {
      track('recording_started', { format });
    }
  };

  const isVideo = format === 'video';

  return (
    <div className="practices-screen practices-record-capture">
      <PracticesHeader onBack={handleBack} t={t} />

      <h1 className="practices-capture-title">{t('practices.record.captureTitle')}</h1>

      <div className="practices-capture-stage">
        {isVideo ? (
          <div className="practices-capture-round">
            {phase === 'preview' ? (
              <video
                className="practices-capture-media"
                src={previewUrl}
                controls
                playsInline
                aria-label={t('practices.record.videoPreview')}
              />
            ) : (
              <video
                ref={videoRef}
                className="practices-capture-media"
                autoPlay
                muted
                playsInline
                aria-label={t('practices.record.cameraPreview')}
              />
            )}
            {phase === 'recording' && <span className="practices-recording-dot" />}
          </div>
        ) : (
          <div className={`practices-audio-orb${phase === 'recording' ? ' is-recording' : ''}`}>
            {phase === 'preview' ? (
              <span className="practices-audio-preview-mark">▶</span>
            ) : (
              <>
                <span className="practices-audio-bar" />
                <span className="practices-audio-bar" />
                <span className="practices-audio-bar" />
                <span className="practices-audio-bar" />
                <span className="practices-audio-bar" />
              </>
            )}
          </div>
        )}

        <div className="practices-capture-status" role="status" aria-live="polite">
          {phase === 'preparing' && t('practices.record.preparing')}
          {phase === 'ready' && t('practices.record.ready')}
          {phase === 'recording' && (
            <>
              <span className="practices-recording-dot" aria-hidden="true" />
              {t('practices.record.recording')}
            </>
          )}
          {phase === 'preview' && t('practices.record.previewReady')}
          {phase === 'error' && (errorKey ? t(errorKey) : t('practices.record.errorGeneric'))}
        </div>

        {phase !== 'error' && (
          <p className="practices-capture-timer">
            {formatClock(duration)} / {formatClock(maxSeconds)}
          </p>
        )}

        {phase === 'preview' && !isVideo && (
          <audio
            className="practices-audio-player"
            src={previewUrl}
            controls
            aria-label={t('practices.record.audioPreview')}
          />
        )}

        {phase === 'error' && (
          <div className="practices-record-error" role="alert">
            <p>{t('practices.record.errorFallback')}</p>
            <div className="practices-card-actions">
              {isVideo && (
                <button type="button" className="practices-btn" onClick={onTryVoice}>
                  {t('practices.record.tryVoice')}
                </button>
              )}
              <button
                type="button"
                className="practices-btn practices-btn--primary"
                onClick={onQuickPick}
              >
                {t('practices.record.quickPick')}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="practices-capture-actions">
        {phase === 'ready' && (
          <button type="button" className="practices-btn practices-btn--primary" onClick={handleStart}>
            {t('practices.record.start')}
          </button>
        )}
        {phase === 'recording' && (
          <button type="button" className="practices-btn practices-btn--primary" onClick={stop}>
            {t('practices.record.stop')}
          </button>
        )}
        {phase === 'preview' && (
          <>
            <button
              type="button"
              className="practices-btn practices-btn--primary"
              onClick={handleComplete}
            >
              {t('practices.record.continue')}
            </button>
            <button type="button" className="practices-btn" onClick={reset}>
              {t('practices.record.rerecord')}
            </button>
          </>
        )}
        {phase !== 'error' && (
          <button type="button" className="practices-btn practices-btn--ghost" onClick={handleBack}>
            {t('practices.common.cancel')}
          </button>
        )}
      </div>
    </div>
  );
};
