import React from 'react';
import { useLanguage } from '../hooks/useLanguage';
import {
  getExternalInfluenceStatusColor,
  getExternalInfluenceStatusKey,
  EXTERNAL_INFLUENCE_STATUS_COLORS,
} from '../utils/constants';

const pct = (value) => Math.round((value || 0) * 100);

// Backend insufficientReason codes (ExternalInfluenceAnalyzer) -> translation
// keys in translations.js externalInfluence.reasons.*
const INSUFFICIENT_REASON_KEYS = {
  low_audio_quality: 'lowAudioQuality',
  too_few_fragments: 'tooFewFragments',
  no_valid_fragments: 'noValidFragments',
  low_confidence: 'lowConfidence',
};

// Indicator bars share the status palette: the component ladder mirrors the
// backend score boundaries (0.30 / 0.50 / 0.80) so recalibration keeps the
// UI colors meaningful without editing this component.
const getIndicatorColor = (value) => {
  if (value < 30) return EXTERNAL_INFLUENCE_STATUS_COLORS.LOW;
  if (value < 50) return EXTERNAL_INFLUENCE_STATUS_COLORS.ELEVATED_TENSION;
  if (value < 80) return EXTERNAL_INFLUENCE_STATUS_COLORS.POSSIBLE_EXTERNAL_PRESSURE;
  return EXTERNAL_INFLUENCE_STATUS_COLORS.PROBABLE_EXTERNAL_INFLUENCE;
};

// Read-only result card: analysis runs fully server-side (context flags are
// supplied to the API by integrations, never chosen in the client).
export const ExternalInfluenceResults = ({ results }) => {
  const { t } = useLanguage();

  const envelope = results?.result || {};
  const res = envelope.result || null;
  const diag = envelope.diagnostics || null;

  if (!res || !diag) {
    return (
      <div className="ei-result-card">
        <h3>{t('externalInfluence.title')}</h3>
        <div className="no-results">
          <p>{t('externalInfluence.guidance.noResult')}</p>
          <details>
            <summary>{t('common.showRawData')}</summary>
            <pre className="json-output">{JSON.stringify(results, null, 2)}</pre>
          </details>
        </div>
      </div>
    );
  }

  const status = res.status || 'INSUFFICIENT_DATA';
  const statusKey = getExternalInfluenceStatusKey(status);
  const statusColor = getExternalInfluenceStatusColor(status);
  const components = diag.components || {};
  const topFactors = res.topFactors || [];
  const fragmentScores = diag.fragmentScores || [];
  const rollingScores = diag.rollingScores || [];
  const contextFlags = diag.contextFlags || [];
  const isInsufficient = status === 'INSUFFICIENT_DATA';
  const reasonKey =
    (isInsufficient && INSUFFICIENT_REASON_KEYS[diag.insufficientReason]) || null;

  const fraud = res.fraudPrediction || {};
  const verdict =
    res.fraudVerdict ||
    fraud.verdict ||
    (isInsufficient ? 'insufficient_data' : 'not_fraud');
  const isInsufficientVerdict = verdict === 'insufficient_data';
  const fraudProbability =
    typeof res.fraudProbability === 'number'
      ? res.fraudProbability
      : typeof fraud.probability === 'number'
        ? fraud.probability
        : res.score || 0;
  const measuredProbability = pct(fraudProbability);
  const fraudColor = isInsufficientVerdict
    ? '#6c757d'
    : verdict === 'fraud'
      ? '#dc3545'
      : '#28a745';
  const modalities = fraud.modalities || {};
  const available = fraud.available || {};
  const modalityKeys = [
    ['audioEmotion', available.audio !== false],
    ['speechBehavior', available.audio !== false],
    ['textEmotion', available.textEmotion !== false],
    ['scamCues', available.transcript !== false],
    ['contextFlags', available.context !== false],
  ].filter(([key, enabled]) => enabled && typeof modalities[key] === 'number');
  const scamCueCategories = fraud.scamCueCategories || res.scamCueCategories || [];
  const textAnalysis = envelope.text_analysis || {};
  const transcript = textAnalysis.transcript || '';
  const transcriptIncomplete = Boolean(
    textAnalysis.timed_out || textAnalysis.duration_limited
  );
  const textEmotion = textAnalysis.emotion || null;
  const textMain = textEmotion?.main_prediction || null;

  const sortedComponents = Object.keys(components).sort(
    (a, b) => (components[b] || 0) - (components[a] || 0)
  );

  return (
    <div className="ei-result-card">
      <h3>{t('externalInfluence.title')}</h3>

      <div
        className={`ei-fraud-banner ei-fraud-${verdict}`}
        style={{ borderLeftColor: fraudColor }}
      >
        <div className="ei-fraud-banner-main">
          <span className="ei-fraud-label">{t('externalInfluence.fraud.title')}</span>
          <strong className="ei-fraud-verdict" style={{ color: fraudColor }}>
            {t(`externalInfluence.fraud.verdict.${verdict}`)}
          </strong>
        </div>
        {!isInsufficientVerdict && (
          <div className="ei-fraud-probability">
            <span>{t('externalInfluence.fraud.probabilityShort')}: </span>
            <strong>{measuredProbability}%</strong>
          </div>
        )}
        <p className="ei-fraud-explanation">
          {t(`externalInfluence.fraud.explanations.${verdict}`)}
        </p>
      </div>

      <div className="ei-meta">
        <span>
          {t('detector.duration')}: {(envelope.duration || 0).toFixed(1)}s
        </span>
        <span>
          {t('detector.sampleRate')}: {envelope.sample_rate || 'N/A'} Hz
        </span>
        <span>
          {t('externalInfluence.quality')}: {pct(diag.audioQuality)}%
        </span>
      </div>

      <div className="ei-header">
        <div className="ei-status-badge" style={{ backgroundColor: statusColor }}>
          {t(`externalInfluence.states.${statusKey}`)}
        </div>
        <div className="ei-subtitle">{t('externalInfluence.subtitle')}</div>
      </div>

      {!isInsufficient && (
        <div className="ei-state-explanation">
          <strong>{t('externalInfluence.explanationLabel')}: </strong>
          {t(`externalInfluence.stateExplanations.${statusKey}`)}
        </div>
      )}

      {isInsufficient && (
        <div className="ei-insufficient">
          <p className="ei-guidance-text">{t('externalInfluence.guidance.insufficientData')}</p>
          {reasonKey && (
            <p className="ei-reason-text">{t(`externalInfluence.reasons.${reasonKey}`)}</p>
          )}
          <div className="ei-insufficient-detail">
            <span>{t('externalInfluence.quality')}: {pct(diag.audioQuality)}%</span>
            <span>{t('externalInfluence.score')}: {pct(res.score)}%</span>
          </div>
        </div>
      )}

      <div className="ei-metrics-grid">
        <div className="ei-metric-item ei-score-metric">
          <span className="ei-metric-label">{t('externalInfluence.fraud.probability')}</span>
          <div className="ei-score-bar">
            <div
              className="ei-score-fill"
              style={{ width: `${measuredProbability}%`, backgroundColor: fraudColor }}
            />
          </div>
          <span className="ei-metric-value">{measuredProbability}%</span>
          <span className="ei-score-hint">{t('externalInfluence.fraud.probabilityHint')}</span>
        </div>
      </div>

      {modalityKeys.length > 0 && (
        <div className="ei-section">
          <h4>{t('externalInfluence.fraud.modalities')}</h4>
          <div className="ei-indicators-grid">
            {modalityKeys.map(([key]) => {
              const value = pct(modalities[key]);
              return (
                <div key={key} className="ei-indicator-item">
                  <div className="ei-indicator-label">
                    <span>{t(`externalInfluence.fraud.modalityLabels.${key}`)}</span>
                    <span className="ei-indicator-value">{value}%</span>
                  </div>
                  <div className="ei-indicator-bar">
                    <div
                      className="ei-indicator-fill"
                      style={{ width: `${value}%`, backgroundColor: getIndicatorColor(value) }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {scamCueCategories.length > 0 && (
        <div className="ei-section">
          <h4>{t('externalInfluence.fraud.signals')}</h4>
          <ul className="ei-factors">
            {scamCueCategories.map((code) => (
              <li key={code}>{t(`externalInfluence.cueLabels.${code}`)}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="ei-chip-row">
        <span
          className={`ei-chip ${res.persistentPattern ? 'ei-chip-on' : 'ei-chip-off'}`}
          title={t('externalInfluence.persistentPattern')}
        >
          {t('externalInfluence.persistentPattern')}:{' '}
          {res.persistentPattern ? '✓' : '—'}
        </span>
        <span
          className={`ei-chip ${res.contextConfirmed ? 'ei-chip-on' : 'ei-chip-off'}`}
          title={t('externalInfluence.contextConfirmed')}
        >
          {t('externalInfluence.contextConfirmed')}:{' '}
          {res.contextConfirmed ? '✓' : '—'}
        </span>
      </div>

      {topFactors.length > 0 && (
        <div className="ei-section">
          <h4>{t('externalInfluence.topFactors')}</h4>
          <ul className="ei-factors">
            {topFactors.map((factor) => (
              <li key={factor}>{t(`externalInfluence.factors.${factor}`)}</li>
            ))}
          </ul>
        </div>
      )}

      {sortedComponents.length > 0 && (
        <div className="ei-section">
          <h4>{t('externalInfluence.componentsTitle')}</h4>
          <div className="ei-indicators-grid">
            {sortedComponents.map((key) => {
              const value = pct(components[key]);
              return (
                <div key={key} className="ei-indicator-item">
                  <div className="ei-indicator-label">
                    <span>{t(`externalInfluence.components.${key}`)}</span>
                    <span className="ei-indicator-value">{value}%</span>
                  </div>
                  <div className="ei-indicator-bar">
                    <div
                      className="ei-indicator-fill"
                      style={{ width: `${value}%`, backgroundColor: getIndicatorColor(value) }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {fragmentScores.length > 0 && (
        <div className="ei-section">
          <h4>{t('externalInfluence.fragmentTimeline')}</h4>
          <div className="ei-fragment-timeline">
            {fragmentScores.map((score, index) => (
              <div key={index} className="ei-fragment-cell">
                <div
                  className="ei-fragment-bar"
                  title={`${t('externalInfluence.fragmentLabel', { n: index + 1 })}: ${pct(score)}%`}
                  style={{
                    height: `${Math.max(4, pct(score))}%`,
                    backgroundColor:
                      diag.bestWindowIndex >= 0 &&
                      index >= diag.bestWindowIndex &&
                      index < diag.bestWindowIndex + (diag.windowSize || 1)
                        ? statusColor
                        : getIndicatorColor(pct(score)),
                  }}
                />
                <span className="ei-fragment-num">{index + 1}</span>
              </div>
            ))}
          </div>
          {rollingScores.length > 0 && (
            <div className="ei-rolling-hint">
              {diag.windowSize > 0
                ? `median ×${diag.windowSize}`
                : null}
              {typeof diag.bestWindowIndex === 'number' && diag.bestWindowIndex >= 0
                ? ` · ${t('externalInfluence.fragmentLabel', {
                    n: diag.bestWindowIndex + 1,
                  })}${diag.windowSize > 1 ? '–' + (diag.bestWindowIndex + diag.windowSize) : ''}`
                : null}
            </div>
          )}
        </div>
      )}

      {(transcript || textMain) && (
        <div className="ei-section">
          <h4>{t('externalInfluence.fraud.transcript')}</h4>
          {textMain && (
            <p className="ei-text-emotion">
              {t('externalInfluence.fraud.textEmotion')}:{' '}
              {t(`emotions.${textMain.label}`) || textMain.label} (
              {pct(textMain.probability)}%)
            </p>
          )}
          {transcript && (
            <details className="ei-transcript-details">
              <summary>{t('externalInfluence.fraud.showTranscript')}</summary>
              {transcriptIncomplete && (
                <p className="ei-transcript-note">
                  {t('externalInfluence.fraud.transcriptIncomplete')}
                </p>
              )}
              <p className="ei-transcript-text">{transcript}</p>
            </details>
          )}
        </div>
      )}

      {contextFlags.length > 0 && (
        <div className="ei-section">
          <h4>{t('externalInfluence.contextApplied')}</h4>
          <div className="ei-chip-row">
            {contextFlags.map((flag) => (
              <span key={flag} className="ei-chip ei-chip-on">
                {t(`externalInfluence.context.${flag}`)}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="ei-manager-action" style={{ borderLeftColor: statusColor }}>
        <span className="ei-manager-action-label">{t('externalInfluence.managerAction')}</span>
        <span className="ei-manager-action-value">
          {t(`externalInfluence.actions.${res.managerAction}`)}
        </span>
      </div>

      <div className="ei-disclaimer">
        <h4>{t('externalInfluence.importantNote')}</h4>
        <p>{t('externalInfluence.disclaimer')}</p>
      </div>
    </div>
  );
};
