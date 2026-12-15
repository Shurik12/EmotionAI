import test from 'node:test';
import assert from 'node:assert/strict';
import { selectPractices, helpfulPracticeIds } from './selection.js';

const catalog = [
  { id: 'a', goals: ['calm'], durationSec: 120, requiresSound: false, published: true, editorialOrder: 10 },
  { id: 'b', goals: ['calm'], durationSec: 120, requiresSound: false, published: true, editorialOrder: 20 },
  { id: 'c', goals: ['calm'], durationSec: 300, requiresSound: false, published: true, editorialOrder: 5 },
  { id: 'd', goals: ['calm'], durationSec: 120, requiresSound: true, published: true, editorialOrder: 1 },
  { id: 'e', goals: ['calm'], durationSec: 120, requiresSound: false, published: false, editorialOrder: 1 },
  { id: 'f', goals: ['focus'], durationSec: 120, requiresSound: false, published: true, editorialOrder: 1 },
];

test('filters by goal, available time, sound and publication', () => {
  const list = selectPractices(catalog, {
    goal: 'calm',
    minutes: 2,
    soundAllowed: false,
    attempts: [],
  });
  assert.deepEqual(list.map((practice) => practice.id), ['a', 'b']);
});

test('sound-allowed includes practices that require sound', () => {
  const list = selectPractices(catalog, {
    goal: 'calm',
    minutes: 2,
    soundAllowed: true,
    attempts: [],
  });
  assert.deepEqual(list.map((practice) => practice.id), ['d', 'a', 'b']);
});

test('a helpful practice for the same goal comes first', () => {
  const attempts = [
    { status: 'completed', goal: 'calm', answer: 'yes', practiceId: 'b' },
  ];
  const list = selectPractices(catalog, {
    goal: 'calm',
    minutes: 2,
    soundAllowed: false,
    attempts,
  });
  assert.deepEqual(list.map((practice) => practice.id), ['b', 'a']);
});

test('somewhat is a weak helpful signal; interrupted and other goals are not', () => {
  const attempts = [
    { status: 'completed', goal: 'calm', answer: 'somewhat', practiceId: 'b' },
    { status: 'completed', goal: 'focus', answer: 'yes', practiceId: 'a' },
    { status: 'interrupted', goal: 'calm', answer: 'yes', practiceId: 'a' },
  ];
  assert.deepEqual([...helpfulPracticeIds(attempts, 'calm')], ['b']);
});
