import { useCallback, useEffect, useRef, useState } from 'react';

export const RECORD_MAX_SECONDS = 90;

const preferredMimeTypes = (format) =>
  format === 'video'
    ? [
        'video/webm;codecs=vp8,opus',
        'video/webm;codecs=vp9,opus',
        'video/webm',
        'video/mp4',
      ]
    : [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/mp4',
        'audio/ogg;codecs=opus',
      ];

const pickMimeType = (format) => {
  if (typeof window === 'undefined' || typeof window.MediaRecorder === 'undefined') {
    return '';
  }
  const candidates = preferredMimeTypes(format);
  return (
    candidates.find((type) => {
      try {
        return window.MediaRecorder.isTypeSupported(type);
      } catch {
        return false;
      }
    }) || ''
  );
};

const errorKeyFor = (error) => {
  switch (error?.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'practices.record.errorDenied';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'practices.record.errorNoDevice';
    case 'NotReadableError':
    case 'TrackStartError':
      return 'practices.record.errorBusy';
    default:
      return 'practices.record.errorGeneric';
  }
};

// Small wrapper around getUserMedia + MediaRecorder. The original blob never
// leaves this hook: the caller gets a temporary object URL for the preview and
// only the duration/format are kept in the note store.
export const useRecorder = ({
  format = 'voice',
  maxSeconds = RECORD_MAX_SECONDS,
} = {}) => {
  const [phase, setPhase] = useState('idle'); // idle | preparing | ready | recording | preview | error
  const [errorKey, setErrorKey] = useState('');
  const [stream, setStream] = useState(null);
  const [duration, setDuration] = useState(0);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [previewType, setPreviewType] = useState('');

  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const previewUrlRef = useRef(null);
  const timerRef = useRef(null);
  const sessionRef = useRef(0);
  const maxRef = useRef(maxSeconds);
  maxRef.current = maxSeconds;

  const clearPreviewUrl = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setPreviewUrl(null);
  }, []);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setStream(null);
  }, []);

  const stopTimer = useCallback(() => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const prepare = useCallback(async () => {
    const session = (sessionRef.current += 1);
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // Already stopped.
      }
    }
    recorderRef.current = null;
    chunksRef.current = [];
    stopTimer();
    stopStream();
    clearPreviewUrl();
    setErrorKey('');
    setDuration(0);
    setPhase('preparing');

    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorKey('practices.record.errorUnsupported');
      setPhase('error');
      return;
    }
    if (typeof window.MediaRecorder === 'undefined') {
      setErrorKey('practices.record.errorUnsupported');
      setPhase('error');
      return;
    }

    try {
      const constraints =
        format === 'video'
          ? {
              audio: { echoCancellation: true, noiseSuppression: true },
              video: {
                facingMode: 'user',
                width: { ideal: 640 },
                height: { ideal: 640 },
              },
            }
          : {
              audio: { echoCancellation: true, noiseSuppression: true },
            };

      const next = await navigator.mediaDevices.getUserMedia(constraints);
      if (session !== sessionRef.current) {
        next.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = next;
      setStream(next);
      setPhase('ready');
    } catch (error) {
      if (session !== sessionRef.current) return;
      setErrorKey(errorKeyFor(error));
      setPhase('error');
    }
  }, [clearPreviewUrl, format, stopStream, stopTimer]);

  const stop = useCallback(() => {
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== 'inactive') {
      try {
        recorder.stop();
      } catch {
        // Already stopped.
      }
    }
    stopTimer();
  }, [stopTimer]);

  const start = useCallback(() => {
    if (!streamRef.current || typeof window.MediaRecorder === 'undefined') return;
    if (recorderRef.current && recorderRef.current.state !== 'inactive') return;

    const session = (sessionRef.current += 1);
    clearPreviewUrl();
    chunksRef.current = [];
    setDuration(0);
    setErrorKey('');

    const mimeType = pickMimeType(format);
    let recorder;
    try {
      recorder = mimeType
        ? new window.MediaRecorder(streamRef.current, { mimeType })
        : new window.MediaRecorder(streamRef.current);
    } catch {
      setErrorKey('practices.record.errorUnsupported');
      setPhase('error');
      return;
    }

    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      if (session !== sessionRef.current) return;
      const type =
        recorder.mimeType ||
        mimeType ||
        (format === 'video' ? 'video/webm' : 'audio/webm');
      const blob = new Blob(chunksRef.current, { type });
      chunksRef.current = [];
      const url = URL.createObjectURL(blob);
      previewUrlRef.current = url;
      setPreviewUrl(url);
      setPreviewType(type);
      setPhase('preview');
      stopStream();
    };
    recorder.onerror = () => {
      if (session !== sessionRef.current) return;
      setErrorKey('practices.record.errorGeneric');
      setPhase('error');
      stopTimer();
      stopStream();
    };

    try {
      recorder.start(250);
    } catch {
      setErrorKey('practices.record.errorGeneric');
      setPhase('error');
      return;
    }

    setPhase('recording');
    timerRef.current = window.setInterval(() => {
      setDuration((value) => Math.min(maxRef.current, value + 1));
    }, 1000);
  }, [clearPreviewUrl, format, stopStream, stopTimer]);

  // Stop automatically at the cap; the recording remains available for preview.
  useEffect(() => {
    if (phase === 'recording' && duration >= maxRef.current) stop();
  }, [duration, phase, stop]);

  const reset = useCallback(() => {
    prepare();
  }, [prepare]);

  const cancel = useCallback(() => {
    sessionRef.current += 1;
    stopTimer();
    stopStream();
    clearPreviewUrl();
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // Already stopped.
      }
    }
    recorderRef.current = null;
    chunksRef.current = [];
    setPhase('idle');
    setDuration(0);
    setErrorKey('');
  }, [clearPreviewUrl, stopStream, stopTimer]);

  useEffect(
    () => () => {
      sessionRef.current += 1;
      stopTimer();
      stopStream();
      clearPreviewUrl();
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        try {
          recorderRef.current.stop();
        } catch {
          // Already stopped.
        }
      }
    },
    [clearPreviewUrl, stopStream, stopTimer],
  );

  return {
    phase,
    errorKey,
    stream,
    duration,
    previewUrl,
    previewType,
    maxSeconds,
    prepare,
    start,
    stop,
    reset,
    cancel,
  };
};
