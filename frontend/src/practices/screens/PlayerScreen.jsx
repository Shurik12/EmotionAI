import React, { useEffect, useMemo, useRef, useState } from 'react';
import { localize } from '../utils/i18n';
import { useHardwareBack } from '../useHardwareBack';

const formatTime = (seconds) => {
  const safe = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(safe / 60);
  const rest = safe % 60;
  return `${minutes}:${String(rest).padStart(2, '0')}`;
};

export const PlayerScreen = ({
  t,
  language,
  practice,
  initialElapsed = 0,
  initialSpent = 0,
  initialRunning = true,
  onFinish,
  onExit,
  onProgress,
}) => {
  const total = practice.durationSec;
  const [elapsed, setElapsed] = useState(() => Math.min(Math.max(0, initialElapsed), total));
  const [running, setRunning] = useState(initialRunning);
  const finishedRef = useRef(false);
  const stoppedRef = useRef(false);
  const elapsedRef = useRef(elapsed);
  const spentRef = useRef(Math.min(Math.max(0, initialSpent), total));
  const progressRef = useRef(onProgress);
  const audioRef = useRef(null);

  elapsedRef.current = elapsed;
  progressRef.current = onProgress;

  const steps = useMemo(() => {
    let cursor = 0;
    return practice.steps.map((step) => {
      const start = cursor;
      cursor += step.durationSec;
      return { ...step, start, end: cursor };
    });
  }, [practice]);

  const foundIndex = steps.findIndex((step) => elapsed < step.end);
  const currentIndex = foundIndex === -1 ? steps.length - 1 : foundIndex;
  const currentStep = steps[currentIndex] || steps[steps.length - 1];
  const progress = total > 0 ? Math.min(100, (elapsed / total) * 100) : 0;

  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setInterval(() => {
      spentRef.current = Math.min(total, spentRef.current + 1);
      setElapsed((value) => Math.min(total, value + 1));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [running, total]);

  useEffect(() => {
    if (elapsed < total || finishedRef.current) return;
    finishedRef.current = true;
    stoppedRef.current = true;
    setRunning(false);
    if (audioRef.current) audioRef.current.pause();
    onFinish({ spent: spentRef.current });
  }, [elapsed, total, onFinish]);

  // A WebView pauses timers in the background; stop the clock explicitly so a
  // resumed practice does not jump forward by the time spent away.
  useEffect(() => {
    const handleVisibility = () => {
      if (!document.hidden) return;
      setRunning(false);
      if (audioRef.current) audioRef.current.pause();
      onProgress?.({ elapsed, spent: spentRef.current, running: false });
    };

    document.addEventListener('visibilitychange', handleVisibility);
    return () => document.removeEventListener('visibilitychange', handleVisibility);
  }, [elapsed, onProgress]);

  useEffect(() => {
    if (stoppedRef.current) return;
    if (elapsed % 5 === 0) {
      onProgress?.({ elapsed, spent: spentRef.current, running });
    }
  }, [elapsed, running, onProgress]);

  // Keep the screen awake for longer practices; if the API is unavailable the
  // visibility handler below still pauses the timer and the user can resume.
  useEffect(() => {
    let sentinel = null;
    let disposed = false;

    const release = () => {
      if (!sentinel) return;
      const current = sentinel;
      sentinel = null;
      current.release().catch(() => {});
    };

    const request = async () => {
      if (disposed || !running || document.hidden) return;
      if (!navigator.wakeLock || typeof navigator.wakeLock.request !== 'function') return;
      try {
        const next = await navigator.wakeLock.request('screen');
        if (disposed) {
          next.release().catch(() => {});
          return;
        }
        sentinel = next;
      } catch {
        // Unsupported / denied: the practice still works, the screen may sleep.
      }
    };

    request();
    const handleWakeVisibility = () => {
      if (document.hidden) release();
      else request();
    };

    document.addEventListener('visibilitychange', handleWakeVisibility);
    return () => {
      disposed = true;
      document.removeEventListener('visibilitychange', handleWakeVisibility);
      release();
    };
  }, [running]);

  // Switching tabs unmounts the player before the fixed 5-second save tick.
  // Save the current point on the way out, unless the practice was finished or
  // explicitly interrupted (the parent already cleared the active session).
  useEffect(
    () => () => {
      if (stoppedRef.current) return;
      progressRef.current?.({
        elapsed: elapsedRef.current,
        spent: spentRef.current,
        running: false,
      });
    },
    [],
  );

  const toggleRunning = () => {
    const next = !running;
    setRunning(next);
    onProgress?.({ elapsed, spent: spentRef.current, running: next });

    if (audioRef.current) {
      if (next) {
        audioRef.current.play().catch(() => {});
      } else {
        audioRef.current.pause();
      }
    }
  };

  const handleExit = () => {
    if (!window.confirm(t('practices.player.exitConfirm'))) return;
    stoppedRef.current = true;
    setRunning(false);
    onExit({ spent: spentRef.current });
  };

  useHardwareBack(() => {
    handleExit();
    return true;
  });

  const advanceStep = () => {
    if (!currentStep) return;
    setElapsed((value) => Math.min(total, Math.max(value, currentStep.end)));
  };

  return (
    <div className="practices-screen practices-player">
      <header className="practices-player-header">
        <button
          type="button"
          className="practices-icon-btn"
          onClick={handleExit}
          aria-label={t('practices.player.exit')}
        >
          ←
        </button>
        <span className="practices-player-label">{t('practices.card.title')}</span>
        <span className="practices-player-counter">
          {t('practices.player.step', {
            current: currentIndex + 1,
            total: steps.length,
          })}
        </span>
      </header>

      <div className="practices-player-title">
        <h1>{localize(practice.title, language)}</h1>
      </div>

      <div className="practices-player-stage">
        <p className="practices-kicker">{t('practices.player.now')}</p>
        <h2 className="practices-player-step" aria-live="polite" aria-atomic="true">
          {currentStep ? localize(currentStep.text, language) : ''}
        </h2>
      </div>

      <div className="practices-player-footer">
        <div className="practices-player-time">
          <span>{formatTime(elapsed)}</span>
          <span>{formatTime(total)}</span>
        </div>

        <div
          className="practices-progress"
          role="progressbar"
          aria-label={t('practices.player.progress')}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(progress)}
          aria-valuetext={`${formatTime(elapsed)} / ${formatTime(total)}`}
        >
          <span style={{ width: `${progress}%` }} />
        </div>

        <div className="practices-player-controls">
          <button
            type="button"
            className="practices-play-btn"
            onClick={toggleRunning}
            aria-label={running ? t('practices.player.pause') : t('practices.player.resume')}
          >
            {running ? <PauseGlyph /> : <PlayGlyph />}
          </button>
          <span>{running ? t('practices.player.pause') : t('practices.player.resume')}</span>
        </div>

        <button
          type="button"
          className="practices-btn practices-btn--ghost practices-player-next"
          onClick={advanceStep}
        >
          {currentIndex + 1 < steps.length
            ? t('practices.player.next')
            : t('practices.player.finish')}
        </button>
      </div>

      {practice.audio && (
        <audio ref={audioRef} src={practice.audio} preload="none" loop />
      )}
    </div>
  );
};

const PlayGlyph = () => (
  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <path d="M8 5.5v13l10-6.5-10-6.5z" />
  </svg>
);

const PauseGlyph = () => (
  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <rect x="6.5" y="5" width="3.5" height="14" rx="1.2" />
    <rect x="14" y="5" width="3.5" height="14" rx="1.2" />
  </svg>
);
