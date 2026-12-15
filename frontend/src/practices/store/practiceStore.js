// Local-first storage for the pilot. Everything here is device-scoped and
// touches `localStorage` only: no practice history, note or bookmark leaves the
// phone. `PracticesApp` owns the React state and passes it through these pure
// helpers, so a future server-backed store can replace the module without
// changing any screen.
const STATE_KEY = 'razuma_practices_v1';
const ACTIVE_KEY = 'razuma_practice_active_v1';
const STATE_VERSION = 1;
const ACTIVE_MAX_AGE_MS = 12 * 60 * 60 * 1000;
const ANSWER_VALUES = new Set(['yes', 'somewhat', 'no']);
const STATUS_VALUES = new Set(['in_progress', 'completed', 'interrupted']);

const emptyState = () => ({
  version: STATE_VERSION,
  attempts: [],
  favorites: [],
  // Reserved for standalone notes when the recording flow (F02) lands.
  notes: [],
});

const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);

const normalizeTitle = (title) => (isObject(title) ? title : {});

const normalizeAttempt = (attempt) => {
  if (!isObject(attempt) || typeof attempt.id !== 'string' || typeof attempt.practiceId !== 'string') {
    return null;
  }

  return {
    ...attempt,
    practiceTitle: normalizeTitle(attempt.practiceTitle),
    practiceVersion: Number(attempt.practiceVersion) || 1,
    goal: typeof attempt.goal === 'string' ? attempt.goal : 'calm',
    format: typeof attempt.format === 'string' ? attempt.format : 'text',
    status: STATUS_VALUES.has(attempt.status) ? attempt.status : 'completed',
    answer: ANSWER_VALUES.has(attempt.answer) ? attempt.answer : null,
    note: typeof attempt.note === 'string' ? attempt.note : '',
    durationSec: Number.isFinite(attempt.durationSec) ? Math.max(0, Math.round(attempt.durationSec)) : 0,
    elapsedSec: Number.isFinite(attempt.elapsedSec) ? Math.max(0, Math.round(attempt.elapsedSec)) : 0,
    startedAt: typeof attempt.startedAt === 'string' ? attempt.startedAt : new Date().toISOString(),
    completedAt: typeof attempt.completedAt === 'string' ? attempt.completedAt : null,
    endedAt: typeof attempt.endedAt === 'string' ? attempt.endedAt : null,
  };
};

const normalizeFavorite = (favorite) => {
  if (!isObject(favorite) || typeof favorite.practiceId !== 'string') return null;
  return {
    ...favorite,
    title: normalizeTitle(favorite.title),
    version: Number(favorite.version) || 1,
    savedAt: typeof favorite.savedAt === 'string' ? favorite.savedAt : new Date().toISOString(),
  };
};

const normalizeNote = (note) => {
  if (!isObject(note) || typeof note.id !== 'string') return null;
  const duration = Number(note.durationSec);
  return {
    ...note,
    createdAt: typeof note.createdAt === 'string' ? note.createdAt : new Date().toISOString(),
    format: note.format === 'video' ? 'video' : 'voice',
    durationSec: Number.isFinite(duration) ? Math.max(0, Math.round(duration)) : 0,
    text: typeof note.text === 'string' ? note.text.slice(0, 500) : '',
    analysis: isObject(note.analysis) ? note.analysis : null,
    correctedState: typeof note.correctedState === 'string' ? note.correctedState : null,
  };
};

const safeRead = (key) => {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
};

const safeWrite = (key, value) => {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch {
    // Private mode / storage full: the app keeps working for this session.
    return false;
  }
};

const safeRemove = (key) => {
  try {
    window.localStorage.removeItem(key);
    return true;
  } catch {
    return false;
  }
};

const makeId = () => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `attempt_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
};

export const loadState = () => {
  const raw = safeRead(STATE_KEY);
  if (!raw) return emptyState();

  try {
    const parsed = JSON.parse(raw);
    if (!isObject(parsed)) return emptyState();

    // A newer schema may contain fields this build does not understand. Reset
    // rather than render unknown data; the pilot has no server copy to migrate
    // from yet.
    if ((Number(parsed.version) || 1) > STATE_VERSION) return emptyState();

    return {
      ...emptyState(),
      ...parsed,
      version: STATE_VERSION,
      attempts: Array.isArray(parsed.attempts)
        ? parsed.attempts.map(normalizeAttempt).filter(Boolean)
        : [],
      favorites: Array.isArray(parsed.favorites)
        ? parsed.favorites.map(normalizeFavorite).filter(Boolean)
        : [],
      notes: Array.isArray(parsed.notes) ? parsed.notes.map(normalizeNote).filter(Boolean) : [],
    };
  } catch {
    return emptyState();
  }
};

// Returns false when the browser refused the write (quota/private mode) so the
// caller can show a save warning.
export const saveState = (state) => safeWrite(STATE_KEY, JSON.stringify(state));

export const startAttempt = (state, { practice, goal }) => {
  const attempt = {
    id: makeId(),
    practiceId: practice.id,
    practiceVersion: practice.version,
    practiceTitle: practice.title,
    goal,
    format: practice.format,
    durationSec: practice.durationSec,
    elapsedSec: 0,
    startedAt: new Date().toISOString(),
    completedAt: null,
    status: 'in_progress',
    answer: null,
    note: '',
  };

  return {
    state: { ...state, attempts: [attempt, ...state.attempts] },
    attempt,
  };
};

export const completeAttempt = (
  state,
  attemptId,
  { answer = null, note = '', elapsedSec } = {},
) => {
  const now = new Date().toISOString();
  return {
    ...state,
    attempts: state.attempts.map((attempt) => {
      if (attempt.id !== attemptId) return attempt;
      return {
        ...attempt,
        status: 'completed',
        answer: ANSWER_VALUES.has(answer) ? answer : null,
        note: (note || '').trim(),
        elapsedSec: Number.isFinite(elapsedSec)
          ? Math.max(0, Math.round(elapsedSec))
          : attempt.elapsedSec || 0,
        // A double tap on "Готово" must not move the attempt into another week.
        completedAt: attempt.completedAt || now,
      };
    }),
  };
};

export const updateAttemptAnswer = (state, attemptId, answer) => {
  const now = new Date().toISOString();
  return {
    ...state,
    attempts: state.attempts.map((attempt) =>
      attempt.id === attemptId
        ? {
            ...attempt,
            answer: ANSWER_VALUES.has(answer) ? answer : null,
            answerUpdatedAt: now,
          }
        : attempt,
    ),
  };
};

export const updateAttemptNote = (state, attemptId, note) => ({
  ...state,
  attempts: state.attempts.map((attempt) =>
    attempt.id === attemptId
      ? {
          ...attempt,
          note: typeof note === 'string' ? note.slice(0, 500) : '',
        }
      : attempt,
  ),
});

export const interruptAttempt = (state, attemptId, { elapsedSec } = {}) => {
  const now = new Date().toISOString();
  return {
    ...state,
    attempts: state.attempts.map((attempt) =>
      attempt.id === attemptId
        ? {
            ...attempt,
            status: 'interrupted',
            completedAt: null,
            endedAt: now,
            elapsedSec: Number.isFinite(elapsedSec)
              ? Math.max(0, Math.round(elapsedSec))
              : attempt.elapsedSec || 0,
          }
        : attempt,
    ),
  };
};

// The active-session record is the only thing that can resume a player. Any
// other in-progress attempt is stale (session expired, store edited or a tab
// switch raced with a crash), so close it as interrupted on the next load.
export const interruptInProgress = (state, exceptId = null) => {
  const now = new Date().toISOString();
  let changed = false;

  const attempts = state.attempts.map((attempt) => {
    if (attempt.status !== 'in_progress' || attempt.id === exceptId) return attempt;
    changed = true;
    return {
      ...attempt,
      status: 'interrupted',
      completedAt: null,
      endedAt: now,
    };
  });

  return changed ? { ...state, attempts } : state;
};

export const deleteAttempt = (state, attemptId) => ({
  ...state,
  attempts: state.attempts.filter((attempt) => attempt.id !== attemptId),
});

// A personal recording is kept as metadata only: the original blob is never
// persisted in the pilot. `analysis` / `correctedState` are reserved for F09.
export const addNote = (state, { format = 'voice', durationSec = 0, text = '' } = {}) => {
  const note = {
    id: makeId(),
    createdAt: new Date().toISOString(),
    format: format === 'video' ? 'video' : 'voice',
    durationSec: Number.isFinite(durationSec) ? Math.max(0, Math.round(durationSec)) : 0,
    text: typeof text === 'string' ? text.trim().slice(0, 500) : '',
    analysis: null,
    correctedState: null,
  };

  return {
    state: { ...state, notes: [note, ...state.notes] },
    note,
  };
};

export const deleteNote = (state, noteId) => ({
  ...state,
  notes: state.notes.filter((note) => note.id !== noteId),
});

export const clearHistory = (state) => ({
  ...state,
  attempts: [],
  favorites: [],
  notes: [],
});

export const isFavorite = (state, practiceId) =>
  state.favorites.some((favorite) => favorite.practiceId === practiceId);

export const toggleFavorite = (state, practice) => {
  const exists = isFavorite(state, practice.id);
  if (exists) {
    return {
      ...state,
      favorites: state.favorites.filter((favorite) => favorite.practiceId !== practice.id),
    };
  }

  return {
    ...state,
    favorites: [
      {
        practiceId: practice.id,
        title: practice.title,
        version: practice.version,
        savedAt: new Date().toISOString(),
      },
      ...state.favorites,
    ],
  };
};

// An in-flight practice survives a tab switch, a WebView restart or a system
// interruption. The record is discarded after half a day so a stale point can
// never be resumed silently. `phase: 'result'` keeps the rating screen
// recoverable after the player has already completed the attempt.
export const saveActiveSession = (session) =>
  safeWrite(ACTIVE_KEY, JSON.stringify({ ...session, savedAt: Date.now() }));

export const loadActiveSession = () => {
  const raw = safeRead(ACTIVE_KEY);
  if (!raw) return null;

  try {
    const parsed = JSON.parse(raw);
    if (!isObject(parsed) || typeof parsed.savedAt !== 'number') return null;
    if (Date.now() - parsed.savedAt > ACTIVE_MAX_AGE_MS) {
      clearActiveSession();
      return null;
    }
    return {
      ...parsed,
      phase: parsed.phase === 'result' ? 'result' : 'player',
    };
  } catch {
    return null;
  }
};

export const clearActiveSession = () => {
  safeRemove(ACTIVE_KEY);
};

// One entry point for the Privacy tab's "delete my data" action, so callers do
// not depend on the storage key names or the state shape. Remove keys rather
// than writing an empty state: deletion must still work when storage is full.
// Returns false if either key could not be removed.
export const wipePracticeData = () => {
  const stateRemoved = safeRemove(STATE_KEY);
  const activeRemoved = safeRemove(ACTIVE_KEY);
  return stateRemoved && activeRemoved;
};
