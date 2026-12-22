import React, { useState, useEffect, useRef } from 'react';
import { useLanguage } from '../hooks/useLanguage';
import { useNavigation } from '../hooks/useNavigation';
import { useFileUpload } from '../hooks/useFileUpload';
import { apiClient } from '../api/client';
import { useProgress } from '../hooks/useProgress';
import { DetectorUpload } from './DetectorUpload';
import { DetectorResults } from './DetectorResults';
import { ProgressIndicator } from './ProgressIndicator';
import { ErrorMessage } from './ErrorMessage';
import { PROCESSING_MODES, MODE_FILE_KINDS, detectFileKind, modeAcceptsFileKind, firstModeForFileKind } from '../utils/constants';

export const Detector = () => {
  const { t } = useLanguage();
  const { navigateTo } = useNavigation();
  const [mode, setMode] = useState('burnout'); // Changed from 'audio_burnout' to 'burnout'
  const [consentGiven, setConsentGiven] = useState(false);
  const [results, setResults] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState(null);
  const [textInput, setTextInput] = useState('');
  const [textFileName, setTextFileName] = useState('');
  const textFileRef = useRef(null);
  const isTextMode = mode === 'text';
  
  const {
    file,
    fileName,
    fileSize,
    preview,
    error: uploadError,
    isProcessing: isUploading,
    uploadProgress,
    handleFileSelect,
    clearFile,
    uploadFile,
    setError: setUploadError,
  } = useFileUpload();

  const { progress, isComplete, startTracking, stopTracking } = useProgress();

  const fileKind = detectFileKind(file);

  // Keep the selected mode valid for the chosen file type: burnout and external
  // influence are audio-only, so selecting an image/video switches to Standard
  // instead of failing later with "no audio stream".
  useEffect(() => {
    if (fileKind && !modeAcceptsFileKind(mode, fileKind)) {
      const fallback = firstModeForFileKind(fileKind);
      if (fallback) setMode(fallback);
    }
  }, [fileKind, mode]);

  // Clear progress when results arrive
  useEffect(() => {
    if (results) {
      stopTracking();
      setIsProcessing(false);
    }
  }, [results, stopTracking]);

  const handleUpload = async () => {
    if (!consentGiven) {
      setError('errors.consentRequired');
      return;
    }
    if (isTextMode) {
      if (!textInput.trim()) {
        setError('errors.textRequired');
        return;
      }
      setResults(null);
      setError(null);
      setIsProcessing(true);
      try {
        const data = await apiClient.analyzeText(textInput);
        setResults({ ...data, type: 'text' });
      } catch (err) {
        console.error('Text analysis error:', err);
        setError(err.message || 'errors.processingFailed');
      } finally {
        setIsProcessing(false);
      }
      return;
    }
    if (!modeAcceptsFileKind(mode, fileKind)) {
      setError('errors.modeFileMismatch');
      return;
    }

    setResults(null);
    setError(null);
    setIsProcessing(true);

    try {
      const data = await uploadFile(mode);
      
      startTracking(data.task_id, (result) => {
        setResults(result);
        setIsProcessing(false);
      });
    } catch (err) {
      console.error('Upload error:', err);
      setError(err.message || 'errors.uploadFailed');
      setIsProcessing(false);
    }
  };

  const handleTextFileChange = async (e) => {
    const selectedFile = e.target.files?.[0];
    e.target.value = '';
    if (!selectedFile) return;
    try {
      const content = await selectedFile.text();
      setTextInput(content);
      setTextFileName(selectedFile.name);
      setError(null);
    } catch (err) {
      console.error('Text file read error:', err);
      setError('errors.textFileReadError');
    }
  };

  const handleClearText = () => {
    setTextInput('');
    setTextFileName('');
  };

  const handleClear = () => {
    clearFile();
    handleClearText();
    setResults(null);
    setError(null);
    setIsProcessing(false);
    stopTracking();
  };

  const showProgress = !isComplete && progress && !results;

  return (
    <div className="detector-page">
      <section className="detector-hero">
        <div className="detector-hero-inner">
          <div className="detector-intro">
            <p className="detector-tagline">{t('detector.heroTagline')}</p>
            <h1>{t('detector.heroTitle')}</h1>
            <p className="detector-lead">{t('detector.heroLead')}</p>
          </div>

          <div className="detector-panel">
            <h2 className="detector-panel-title">{t('detector.panelInstruction')}</h2>

            {isTextMode ? (
              <div className="text-input-block">
                <label className="field-label" htmlFor="text-analysis-input">
                  {t('detector.text.title')}
                </label>
                <textarea
                  id="text-analysis-input"
                  className="text-input"
                  rows={6}
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  placeholder={t('detector.text.placeholder')}
                  maxLength={20000}
                  disabled={isProcessing}
                />
                <div className="text-input-meta">
                  <span>{t('detector.text.chars', { count: textInput.length })}</span>
                  <button
                    type="button"
                    className="btn text-file-btn"
                    onClick={() => textFileRef.current?.click()}
                    disabled={isProcessing}
                  >
                    {t('detector.text.uploadFile')}
                  </button>
                  <input
                    ref={textFileRef}
                    type="file"
                    className="file-input"
                    accept=".txt,text/plain"
                    onChange={handleTextFileChange}
                    disabled={isProcessing}
                  />
                </div>
                {textFileName && (
                  <div className="file-info">
                    <span>{textFileName}</span>
                    <button
                      type="button"
                      className="remove-file"
                      onClick={handleClearText}
                      disabled={isProcessing}
                      aria-label={t('common.clear')}
                    >
                      ×
                    </button>
                  </div>
                )}
                <p className="formats">{t('detector.text.hint', { max: 20000 })}</p>
              </div>
            ) : (
              <DetectorUpload
                file={file}
                fileName={fileName}
                fileSize={fileSize}
                preview={preview}
                isProcessing={isProcessing || isUploading}
                onFileSelect={handleFileSelect}
                onClear={handleClear}
              />
            )}

            <label className="field-label" htmlFor="mode-select">
              {t('detector.processingMode')}
            </label>
            <select
              id="mode-select"
              className="mode-select"
              value={mode}
              onChange={(e) => setMode(e.target.value)}
              disabled={isProcessing || isUploading}
            >
              {PROCESSING_MODES.map(({ value, labelKey }) => (
                <option
                  key={value}
                  value={value}
                  disabled={!modeAcceptsFileKind(value, fileKind)}
                >
                  {t(labelKey)}
                </option>
              ))}
            </select>

            <label className="consent-row">
              <input
                type="checkbox"
                checked={consentGiven}
                onChange={(e) => setConsentGiven(e.target.checked)}
                disabled={isProcessing || isUploading}
              />
              <span>
                {t('detector.consent')} <a href="#privacy" onClick={(e) => { e.preventDefault(); navigateTo('privacy'); }}>{t('nav.privacy')}</a>
              </span>
            </label>

            <button
              className="btn analyze-btn"
              onClick={handleUpload}
              disabled={
                (isTextMode ? !textInput.trim() : !file) ||
                !consentGiven ||
                isProcessing ||
                isUploading
              }
            >
              {isProcessing || isUploading ? t('detector.processing') : t('detector.analyze')}
            </button>

            {(error || uploadError) && (
              <ErrorMessage message={t(error || uploadError)} />
            )}

            {showProgress && (
              <ProgressIndicator
                progress={progress}
                isComplete={false}
              />
            )}

            {isUploading && uploadProgress > 0 && (
              <ProgressIndicator
                progress={{ text: 'detector.uploading', value: uploadProgress / 100 }}
                isComplete={false}
              />
            )}
          </div>

          <img
            src="/static/demo.webp"
            alt="RÁZUMA"
            className="detector-visual"
          />
        </div>
      </section>

      <section className="detector-benefits">
        <div className="detector-benefits-grid">
          <article className="detector-benefit">
            <div className="detector-benefit-icon" aria-hidden="true">
              <svg viewBox="0 0 48 48">
                <path d="M27 3 12 26h10l-2 19 16-25H26l1-17Z" />
              </svg>
            </div>
            <div>
              <h3>{t('detector.benefits.fastTitle')}</h3>
              <p>{t('detector.benefits.fastText')}</p>
            </div>
          </article>

          <article className="detector-benefit">
            <div className="detector-benefit-icon" aria-hidden="true">
              <svg viewBox="0 0 48 48">
                <circle cx="24" cy="24" r="7" />
                <path d="M24 5v5m0 28v5M5 24h5m28 0h5M10.6 10.6l3.6 3.6m19.6 19.6 3.6 3.6M37.4 10.6l-3.6 3.6M14.2 33.8l-3.6 3.6" />
              </svg>
            </div>
            <div>
              <h3>{t('detector.benefits.modeTitle')}</h3>
              <p>{t('detector.benefits.modeText')}</p>
            </div>
          </article>

          <article className="detector-benefit">
            <div className="detector-benefit-icon" aria-hidden="true">
              <svg viewBox="0 0 48 48">
                <path d="M8 40V25h7v15H8Zm13 0V14h7v26h-7Zm13 0V6h7v34h-7Z" />
              </svg>
            </div>
            <div>
              <h3>{t('detector.benefits.resultTitle')}</h3>
              <p>{t('detector.benefits.resultText')}</p>
            </div>
          </article>
        </div>
      </section>

      {results && (
        <DetectorResults
          results={results}
          fileName={isTextMode ? textFileName || null : fileName}
          mode={mode}
        />
      )}
    </div>
  );
};
