import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useLanguage } from '../hooks/useLanguage';
import { useNavigation } from '../hooks/useNavigation';
import { PRACTICES, getPractice, validateCatalog } from './utils/catalog';
import { selectPractices } from './utils/selection';
import { track } from './utils/analytics';
import {
  addNote,
  clearActiveSession,
  clearHistory,
  completeAttempt,
  deleteAttempt,
  deleteNote,
  interruptAttempt,
  interruptInProgress,
  isFavorite,
  loadActiveSession,
  loadState,
  saveActiveSession,
  saveState,
  startAttempt,
  toggleFavorite,
  updateAttemptAnswer,
  updateAttemptNote,
  wipePracticeData,
} from './store/practiceStore';
import { HomeScreen } from './screens/HomeScreen';
import { PickerScreen } from './screens/PickerScreen';
import { PracticeCardScreen } from './screens/PracticeCardScreen';
import { PlayerScreen } from './screens/PlayerScreen';
import { ResultScreen } from './screens/ResultScreen';
import { HistoryScreen } from './screens/HistoryScreen';
import { SettingsScreen } from './screens/SettingsScreen';
import { RecordFlow } from './RecordFlow';
import { PracticesTabBar } from './components/PracticesTabBar';
import { useHardwareBack } from './useHardwareBack';
import './practices.css';

if (import.meta.env.DEV) {
  validateCatalog();
}

const HAS_AUDIO_PRACTICES = PRACTICES.some(
  (practice) =>
    practice.requiresSound ||
    practice.format === 'audio' ||
    practice.format === 'text-audio',
);

const restoreInitial = () => {
  let store = loadState();
  const active = loadActiveSession();

  // An in-progress attempt with no live active record cannot be resumed (the
  // session expired, the store was edited, or a tab switch raced with a crash).
  // Close it as interrupted instead of leaving a permanent "in_progress" row.
  const cleaned = interruptInProgress(store, active?.attemptId || null);
  if (cleaned !== store) {
    store = cleaned;
    saveState(store);
  }

  if (!active) {
    return { store, view: 'home', practice: null, attempt: null, elapsed: 0 };
  }

  const practice = getPractice(active.practiceId);

  if (active.phase === 'result') {
    const attempt = store.attempts.find(
      (item) => item.id === active.attemptId && item.status === 'completed',
    );
    if (practice && attempt) {
      return { store, view: 'result', practice, attempt, elapsed: 0, spent: 0 };
    }
    clearActiveSession();
    return { store, view: 'home', practice: null, attempt: null, elapsed: 0, spent: 0 };
  }

  const attempt = store.attempts.find(
    (item) => item.id === active.attemptId && item.status === 'in_progress',
  );

  if (!practice || !attempt) {
    clearActiveSession();
    return { store, view: 'home', practice: null, attempt: null, elapsed: 0, spent: 0 };
  }

  return {
    store,
    view: 'player',
    practice,
    attempt,
    elapsed: Number(active.elapsed) || 0,
    spent: Number(active.spent) || 0,
  };
};

const THEME_BY_VIEW = {
  home: 'water',
  picker: 'shore',
  card: 'water',
  player: 'water',
  result: 'shore',
  history: 'warm',
  settings: 'warm',
  record: 'shore',
};

const TAB_VIEWS = new Set(['home', 'picker', 'history']);

export const PracticesApp = ({ onDirtyChange, onThemeChange }) => {
  const { t, language } = useLanguage();
  const { navigateTo } = useNavigation();

  const [initial] = useState(restoreInitial);
  const [store, setStore] = useState(initial.store);
  const [view, setView] = useState(initial.view);
  const [draft, setDraft] = useState({ goal: 'calm', minutes: 5, sound: false });
  const [practice, setPractice] = useState(initial.practice);
  const [attempt, setAttempt] = useState(initial.attempt);
  const [candidates, setCandidates] = useState([]);
  const [candidateIndex, setCandidateIndex] = useState(0);
  const [noMore, setNoMore] = useState(false);
  const [empty, setEmpty] = useState(false);
  const [resumeElapsed, setResumeElapsed] = useState(initial.elapsed || 0);
  const [resumeSpent, setResumeSpent] = useState(initial.spent || 0);
  const [resumeRunning, setResumeRunning] = useState(false);
  const [cleared, setCleared] = useState(false);
  const [settingsReturn, setSettingsReturn] = useState('home');
  const [storageError, setStorageError] = useState(false);
  const startLockRef = useRef(false);
  const favoriteLockRef = useRef(false);
  const viewRef = useRef(view);
  viewRef.current = view;
  const theme = THEME_BY_VIEW[view] || 'shore';
  const showTabs = TAB_VIEWS.has(view);

  useEffect(() => {
    onThemeChange?.(theme);
  }, [theme, onThemeChange]);

  useEffect(() => {
    setStorageError(!saveState(store));
  }, [store]);

  const handleProgress = useCallback(
    ({ elapsed, spent, running }) => {
      if (!attempt?.id || !practice?.id) return;
      saveActiveSession({
        phase: 'player',
        attemptId: attempt.id,
        practiceId: practice.id,
        elapsed,
        spent,
        running,
      });
    },
    [attempt?.id, practice?.id],
  );

  const startPractice = (nextPractice, goal, source = 'quick') => {
    // A double tap on the card would otherwise build two attempts from the same
    // store snapshot and silently drop one of them.
    if (!nextPractice?.published || startLockRef.current) return false;
    startLockRef.current = true;
    window.setTimeout(() => {
      startLockRef.current = false;
    }, 600);

    const resolvedGoal = goal || draft.goal;
    const { state, attempt: created } = startAttempt(store, {
      practice: nextPractice,
      goal: resolvedGoal,
    });

    track('practice_started', {
      practice_id: nextPractice.id,
      goal: resolvedGoal,
      source,
    });

    setStore(state);
    setPractice(nextPractice);
    setAttempt(created);
    setResumeElapsed(0);
    setResumeSpent(0);
    setResumeRunning(true);
    setView('player');
    saveActiveSession({
      phase: 'player',
      attemptId: created.id,
      practiceId: nextPractice.id,
      elapsed: 0,
      spent: 0,
      running: true,
    });
    return true;
  };

  const handleDraftChange = (next) => {
    if (next.goal !== draft.goal) {
      track('goal_selected', { goal: next.goal });
    }
    setDraft(next);
    setEmpty(false);
  };

  const handlePickSubmit = () => {
    const list = selectPractices(PRACTICES, {
      goal: draft.goal,
      minutes: draft.minutes,
      soundAllowed: HAS_AUDIO_PRACTICES && draft.sound,
      attempts: store.attempts,
    });

    if (list.length === 0) {
      setEmpty(true);
      return;
    }

    setCandidates(list);
    setCandidateIndex(0);
    setPractice(list[0]);
    setNoMore(false);
    setEmpty(false);
    setView('card');
    track('card_shown', { practice_id: list[0].id, goal: draft.goal });
  };

  const handleAnother = () => {
    const nextIndex = candidateIndex + 1;
    if (nextIndex < candidates.length) {
      setCandidateIndex(nextIndex);
      setPractice(candidates[nextIndex]);
      setNoMore(false);
      track('card_shown', {
        practice_id: candidates[nextIndex].id,
        goal: draft.goal,
      });
      return;
    }
    setNoMore(true);
  };

  const handleFinish = useCallback(
    ({ spent = 0 } = {}) => {
      if (!attempt?.id) return;
      if (practice?.id) {
        track('practice_completed', {
          practice_id: practice.id,
          elapsed_sec: spent,
          duration_sec: practice.durationSec,
        });
      }
      // The attempt is completed even when the rating is skipped (F06); the
      // result phase is kept recoverable so a tab switch does not lose the
      // user's answer. `spent` is wall-clock practice time, not the timer
      // position (which can jump when the user advances a step).
      setStore((prev) =>
        completeAttempt(prev, attempt.id, { answer: null, note: '', elapsedSec: spent }),
      );
      saveActiveSession({
        phase: 'result',
        attemptId: attempt.id,
        practiceId: practice?.id,
        elapsed: spent,
        spent,
        running: false,
      });
      setView('result');
    },
    [attempt?.id, practice?.id],
  );

  const handleExit = ({ spent = 0 } = {}) => {
    if (attempt?.id) {
      setStore((prev) => interruptAttempt(prev, attempt.id, { elapsedSec: spent }));
    }
    if (practice?.id) {
      track('practice_interrupted', { practice_id: practice.id, elapsed_sec: spent });
    }
    clearActiveSession();
    setAttempt(null);
    setView('home');
  };

  const trackResult = (payload) => {
    if (payload?.answer) track('result_answered', { answer: payload.answer });
    else track('result_skipped');
  };

  const handleResultDone = (payload) => {
    if (attempt?.id) {
      setStore((prev) => completeAttempt(prev, attempt.id, payload));
    }
    trackResult(payload);
    clearActiveSession();
    setView('history');
  };

  const handleResultAnother = (payload) => {
    if (attempt?.id) {
      setStore((prev) => completeAttempt(prev, attempt.id, payload));
    }
    trackResult(payload);
    clearActiveSession();
    setNoMore(false);
    setEmpty(false);
    setView('picker');
  };

  const handleUpdateAnswer = (attemptId, answer) => {
    setStore((prev) => updateAttemptAnswer(prev, attemptId, answer));
  };

  const handleResultAnswer = (answer) => {
    if (attempt?.id) {
      setStore((prev) => updateAttemptAnswer(prev, attempt.id, answer));
    }
  };

  const handleResultNote = (note) => {
    if (attempt?.id) {
      setStore((prev) => updateAttemptNote(prev, attempt.id, note));
    }
  };

  const handleRepeat = (nextPractice, sourceAttempt, source = 'history') => {
    if (!nextPractice?.published) return;
    const goal = sourceAttempt?.goal || nextPractice.goals?.[0] || draft.goal;
    setDraft((prev) => ({ ...prev, goal }));
    if (startPractice(nextPractice, goal, 'repeat')) {
      track('practice_repeated', { practice_id: nextPractice.id, source });
    }
  };

  const handleDelete = (attemptId) => {
    setStore((prev) => deleteAttempt(prev, attemptId));
  };

  const handleDeleteNote = (noteId) => {
    setStore((prev) => deleteNote(prev, noteId));
    track('note_deleted');
  };

  const handleSaveNote = (note, next) => {
    setStore((prev) => addNote(prev, note).state);
    track('note_saved', {
      format: note.format,
      duration_sec: note.durationSec,
    });
    setNoMore(false);
    setEmpty(false);
    setView(next === 'goal' ? 'picker' : 'history');
  };

  const handleResultFavorite = () => {
    if (!practice || favoriteLockRef.current) return;
    favoriteLockRef.current = true;
    window.setTimeout(() => {
      favoriteLockRef.current = false;
    }, 350);
    const wasFavorite = isFavorite(store, practice.id);
    setStore((prev) => toggleFavorite(prev, practice));
    if (!wasFavorite) {
      track('practice_saved', { practice_id: practice.id });
    }
  };

  const handleUnfavorite = (favorite) => {
    setStore((prev) =>
      toggleFavorite(prev, {
        id: favorite.practiceId,
        title: favorite.title,
        version: favorite.version,
      }),
    );
  };

  const handleClear = () => {
    const removed = wipePracticeData();
    setStore((prev) => clearHistory(prev));
    clearActiveSession();
    track('history_cleared');
    setCleared(removed);
  };

  const handleEntry = (entry, nextView) => {
    track('entry_selected', { entry });
    setView(nextView);
  };

  const handleTabChange = (target) => {
    if (target === 'home') setView('home');
    else if (target === 'picker') handleEntry('pick', 'picker');
    else if (target === 'history') handleEntry('history', 'history');
  };

  const openSettings = (from) => {
    setSettingsReturn(from);
    setCleared(false);
    setView('settings');
  };

  const goBack = useCallback(() => {
    switch (viewRef.current) {
      case 'picker':
        setView('home');
        return true;
      case 'card':
        setView('picker');
        return true;
      case 'result': {
        // Hardware Back leaves the rating screen like an explicit skip; the
        // answer/note were persisted as the user edited them.
        const currentAttempt = store.attempts.find((item) => item.id === attempt?.id);
        const answer = currentAttempt?.answer || null;
        if (answer) track('result_answered', { answer });
        else track('result_skipped');
        clearActiveSession();
        setView('history');
        return true;
      }
      case 'history':
      case 'record':
        setView('home');
        return true;
      case 'settings':
        setView(settingsReturn);
        return true;
      default:
        // Home: let Android exit the app.
        return false;
    }
  }, [attempt, settingsReturn, store]);

  useHardwareBack(goBack, view !== 'player' && view !== 'record');

  let content;

  switch (view) {
    case 'picker':
      content = (
        <PickerScreen
          t={t}
          draft={draft}
          onChange={handleDraftChange}
          onBack={() => setView('home')}
          onSubmit={handlePickSubmit}
          empty={empty}
          showSound={HAS_AUDIO_PRACTICES}
        />
      );
      break;

    case 'card':
      content = practice ? (
        <PracticeCardScreen
          t={t}
          language={language}
          practice={practice}
          onBack={() => setView('picker')}
          onStart={() => startPractice(practice, draft.goal)}
          onAnother={handleAnother}
          onAdjust={() => {
            setNoMore(false);
            setView('picker');
          }}
          noMore={noMore}
        />
      ) : null;
      break;

    case 'player':
      content =
        practice && attempt ? (
          <PlayerScreen
            key={attempt.id}
            t={t}
            language={language}
            practice={practice}
            initialElapsed={resumeElapsed}
            initialSpent={resumeSpent}
            initialRunning={resumeRunning}
            onProgress={handleProgress}
            onFinish={handleFinish}
            onExit={handleExit}
          />
        ) : null;
      break;

    case 'result':
      content =
        practice && attempt ? (
          <ResultScreen
            t={t}
            language={language}
            practice={practice}
            goal={attempt.goal}
            attempt={attempt}
            isFavorite={isFavorite(store, practice.id)}
            onToggleFavorite={handleResultFavorite}
            onDone={handleResultDone}
            onAnother={handleResultAnother}
            onAnswerChange={handleResultAnswer}
            onNoteChange={handleResultNote}
          />
        ) : null;
      break;

    case 'history':
      content = (
        <HistoryScreen
          t={t}
          language={language}
          store={store}
          onBack={() => setView('home')}
          onSettings={() => openSettings('history')}
          onRepeat={handleRepeat}
          onDelete={handleDelete}
          onUnfavorite={handleUnfavorite}
          onUpdateAnswer={handleUpdateAnswer}
          onDeleteNote={handleDeleteNote}
          onPick={() => setView('picker')}
        />
      );
      break;

    case 'settings':
      content = (
        <SettingsScreen
          t={t}
          store={store}
          onBack={() => setView(settingsReturn)}
          onHistory={() => setView('history')}
          onClear={handleClear}
          onPrivacy={() => navigateTo('privacy')}
          cleared={cleared}
        />
      );
      break;

    case 'record':
      content = (
        <RecordFlow
          t={t}
          onClose={() => setView('home')}
          onQuickPick={() => setView('picker')}
          onSaveNote={handleSaveNote}
          onDirtyChange={onDirtyChange}
        />
      );
      break;

    case 'home':
    default:
      content = (
        <HomeScreen
          t={t}
          onPick={() => handleEntry('pick', 'picker')}
          onRecord={() => handleEntry('record', 'record')}
          onHistory={() => handleEntry('history', 'history')}
          onSettings={() => openSettings('home')}
          historyCount={store.attempts.filter((item) => item.status === 'completed').length}
        />
      );
  }

  return (
    <div
      className={`practices-root practices-root--${view} practices-theme-${theme}${
        showTabs ? ' practices-root--with-tabs' : ''
      }`}
    >
      {storageError && (
        <p className="practices-storage-error" role="status">
          {t('practices.common.storageError')}
        </p>
      )}
      {content}
      {showTabs && (
        <PracticesTabBar t={t} active={view} onChange={handleTabChange} />
      )}
    </div>
  );
};
