import test from 'node:test';
import assert from 'node:assert/strict';

const memory = new Map();
let failWrites = false;

globalThis.window = {
  localStorage: {
    getItem: (key) => (memory.has(key) ? memory.get(key) : null),
    setItem: (key, value) => {
      if (failWrites) throw new Error('quota');
      memory.set(key, String(value));
    },
    removeItem: (key) => memory.delete(key),
    clear: () => memory.clear(),
  },
};

const {
  addNote,
  completeAttempt,
  deleteNote,
  interruptInProgress,
  loadActiveSession,
  loadState,
  saveActiveSession,
  saveState,
  startAttempt,
  updateAttemptAnswer,
  updateAttemptNote,
  wipePracticeData,
} = await import('./practiceStore.js');

const practice = {
  id: 'p1',
  version: 2,
  title: { ru: 'Практика', en: 'Practice' },
  format: 'text',
  durationSec: 120,
};

const reset = () => {
  memory.clear();
  failWrites = false;
};

test('corrupt storage loads as an empty state', () => {
  reset();
  memory.set('razuma_practices_v1', '{not json');
  const state = loadState();
  assert.deepEqual(state.attempts, []);
  assert.deepEqual(state.favorites, []);
});

test('saveState reports quota / private-mode failures', () => {
  reset();
  assert.equal(saveState({ version: 1, attempts: [], favorites: [], notes: [] }), true);
  failWrites = true;
  assert.equal(saveState({ version: 1, attempts: [], favorites: [], notes: [] }), false);
});

test('completeAttempt records elapsed time and is idempotent', () => {
  reset();
  const { state, attempt } = startAttempt(loadState(), { practice, goal: 'calm' });
  assert.equal(attempt.status, 'in_progress');
  assert.equal(attempt.elapsedSec, 0);

  const first = completeAttempt(state, attempt.id, {
    answer: 'yes',
    note: '  note  ',
    elapsedSec: 118,
  });
  const saved = first.attempts[0];
  assert.equal(saved.status, 'completed');
  assert.equal(saved.answer, 'yes');
  assert.equal(saved.note, 'note');
  assert.equal(saved.elapsedSec, 118);
  const completedAt = saved.completedAt;

  const second = completeAttempt(first, attempt.id, {
    answer: 'somewhat',
    note: 'other',
    elapsedSec: 120,
  });
  assert.equal(second.attempts[0].completedAt, completedAt);
  assert.equal(second.attempts[0].answer, 'somewhat');
  assert.equal(second.attempts[0].elapsedSec, 120);
});

test('interruptInProgress only touches stale attempts', () => {
  reset();
  const state = {
    version: 1,
    attempts: [
      { id: 'active', status: 'in_progress' },
      { id: 'stale', status: 'in_progress' },
      { id: 'done', status: 'completed' },
    ],
    favorites: [],
    notes: [],
  };

  const next = interruptInProgress(state, 'active');
  assert.equal(next.attempts[0].status, 'in_progress');
  assert.equal(next.attempts[1].status, 'interrupted');
  assert.ok(next.attempts[1].endedAt);
  assert.equal(next.attempts[2].status, 'completed');
  assert.equal(interruptInProgress(next, 'active'), next);
});

test('answer/note edits update the completed attempt', () => {
  reset();
  const { state, attempt } = startAttempt(loadState(), { practice, goal: 'calm' });
  const completed = completeAttempt(state, attempt.id, { answer: 'yes', elapsedSec: 120 });

  const answered = updateAttemptAnswer(completed, attempt.id, 'no');
  assert.equal(answered.attempts[0].answer, 'no');

  const noted = updateAttemptNote(answered, attempt.id, 'x'.repeat(600));
  assert.equal(noted.attempts[0].note.length, 500);
});

test('active session keeps its result phase', () => {
  reset();
  saveActiveSession({ phase: 'result', attemptId: 'a', practiceId: 'p1', elapsed: 120 });
  const active = loadActiveSession();
  assert.equal(active.phase, 'result');
  assert.equal(active.attemptId, 'a');
});

test('notes keep only format, duration and text metadata', () => {
  reset();
  const { state, note } = addNote(loadState(), {
    format: 'video',
    durationSec: 32.4,
    text: '  что-то произошло  ',
  });
  assert.equal(note.format, 'video');
  assert.equal(note.durationSec, 32);
  assert.equal(note.text, 'что-то произошло');
  assert.equal(state.notes[0].id, note.id);

  const afterDelete = deleteNote(state, note.id);
  assert.deepEqual(afterDelete.notes, []);
});

test('loadState normalizes note records', () => {
  reset();
  memory.set(
    'razuma_practices_v1',
    JSON.stringify({
      version: 1,
      attempts: [],
      favorites: [],
      notes: [
        { id: 'n1', format: 'video', durationSec: '12', text: 42 },
        { bad: true },
      ],
    }),
  );
  const notes = loadState().notes;
  assert.equal(notes.length, 1);
  assert.equal(notes[0].format, 'video');
  assert.equal(notes[0].durationSec, 12);
  assert.equal(notes[0].text, '');
});

test('wipePracticeData clears attempts, favorites and the active session', () => {
  reset();
  const { state, attempt } = startAttempt(loadState(), { practice, goal: 'calm' });
  saveState(completeAttempt(state, attempt.id, { answer: 'yes', elapsedSec: 120 }));
  saveActiveSession({ phase: 'result', attemptId: attempt.id, practiceId: 'p1' });

  assert.equal(wipePracticeData(), true);
  assert.deepEqual(loadState().attempts, []);
  assert.equal(loadActiveSession(), null);
});
