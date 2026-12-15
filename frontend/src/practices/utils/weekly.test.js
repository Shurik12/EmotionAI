import test from 'node:test';
import assert from 'node:assert/strict';
import { summarizeWeek } from './weekly.js';

const at = (day, hour = 12) => new Date(2026, 11, day, hour, 0, 0).toISOString();
const now = new Date(2026, 11, 10, 12, 0, 0);

test('counts only completed attempts inside the last seven calendar days', () => {
  const summary = summarizeWeek(
    [
      { status: 'completed', completedAt: at(9), answer: 'yes', practiceId: 'p1' },
      { status: 'completed', completedAt: at(9), answer: 'yes', practiceId: 'p1' },
      { status: 'completed', completedAt: at(8), answer: null, practiceId: 'p1' },
      { status: 'completed', completedAt: at(1), answer: 'yes', practiceId: 'p1' },
      { status: 'interrupted', startedAt: at(10), practiceId: 'p1' },
    ],
    now,
  );

  assert.equal(summary.completed, 3);
  assert.equal(summary.yes, 2);
  assert.equal(summary.skipped, 1);
  assert.equal(summary.no, 0);
  assert.equal(summary.completedAttempts.length, 3);
});

test('groups the week by practice with answer counts', () => {
  const summary = summarizeWeek(
    [
      { status: 'completed', completedAt: at(9), answer: 'yes', practiceId: 'p1', practiceTitle: { ru: 'Первая' } },
      { status: 'completed', completedAt: at(9), answer: 'somewhat', practiceId: 'p1', practiceTitle: { ru: 'Первая' } },
      { status: 'completed', completedAt: at(8), answer: 'no', practiceId: 'p2', practiceTitle: { ru: 'Вторая' } },
    ],
    now,
  );

  assert.deepEqual(
    summary.byPractice.map((item) => ({
      id: item.practiceId,
      completed: item.completed,
      yes: item.yes,
      somewhat: item.somewhat,
      no: item.no,
      skipped: item.skipped,
    })),
    [
      { id: 'p1', completed: 2, yes: 1, somewhat: 1, no: 0, skipped: 0 },
      { id: 'p2', completed: 1, yes: 0, somewhat: 0, no: 1, skipped: 0 },
    ],
  );
});

test('marks exactly the days with a completed practice', () => {
  const summary = summarizeWeek(
    [
      { status: 'completed', completedAt: at(9), answer: 'yes', practiceId: 'p1' },
      { status: 'completed', completedAt: at(10), answer: 'yes', practiceId: 'p1' },
    ],
    now,
  );

  assert.deepEqual(summary.days.map((day) => day.active), [
    false,
    false,
    false,
    false,
    false,
    true,
    true,
  ]);
});
