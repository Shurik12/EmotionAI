import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildEvent,
  clearAnalyticsData,
  configureAnalytics,
  flushAnalytics,
  isAllowedEvent,
  sanitizeProps,
  track,
} from './analytics.js';

test('only allowlisted product events are accepted', () => {
  assert.equal(isAllowedEvent('practice_started'), true);
  assert.equal(isAllowedEvent('result_answered'), true);
  assert.equal(isAllowedEvent('free_text_story'), false);
  assert.equal(buildEvent('free_text_story', { text: 'secret' }), null);
});

test('sanitizeProps keeps codes and numbers and drops user text', () => {
  const cleaned = sanitizeProps({
    practice_id: 'return-to-moment',
    goal: 'switch',
    answer: 'yes',
    source: 'quick',
    entry: 'pick',
    format: 'video',
    duration_sec: 42,
    elapsed_sec: 12.5,
    sound: true,
    text: 'my private story',
    note: 'secret',
    transcript: 'secret',
    session_token: 'secret',
    practice_id_bad: 'x',
  });

  assert.deepEqual(cleaned, {
    practice_id: 'return-to-moment',
    goal: 'switch',
    answer: 'yes',
    source: 'quick',
    entry: 'pick',
    format: 'video',
    duration_sec: 42,
    elapsed_sec: 12.5,
    sound: true,
  });
});

test('sanitizeProps rejects invalid enums, IDs and numbers', () => {
  const cleaned = sanitizeProps({
    goal: 'free text',
    answer: 'maybe',
    practice_id: 'id with spaces',
    duration_sec: -1,
    elapsed_sec: '12',
    minutes: 999999,
    sound: 'yes',
  });
  assert.deepEqual(cleaned, {});
});

test('buildEvent produces a stable dedupe envelope', () => {
  const event = buildEvent(
    'practice_completed',
    { practice_id: 'foot-support', elapsed_sec: 118, text: 'secret' },
    { eventId: 'evt-1', ts: '2026-12-15T10:00:00.000Z', sessionId: 'sess-1' },
  );

  assert.deepEqual(event, {
    event: 'practice_completed',
    event_id: 'evt-1',
    session_id: 'sess-1',
    ts: '2026-12-15T10:00:00.000Z',
    props: { practice_id: 'foot-support', elapsed_sec: 118 },
  });
});

test('flush keeps an event appended while another request is in flight', async () => {
  const makeStorage = () => {
    const data = new Map();
    return {
      getItem: (key) => (data.has(key) ? data.get(key) : null),
      setItem: (key, value) => data.set(key, String(value)),
      removeItem: (key) => data.delete(key),
    };
  };
  globalThis.window = {
    localStorage: makeStorage(),
    sessionStorage: makeStorage(),
    addEventListener: () => {},
  };

  const sent = [];
  configureAnalytics(async (event) => {
    sent.push(event.event);
    if (event.event === 'app_open') {
      track('entry_selected', { entry: 'pick' });
    }
  });

  track('app_open');
  await flushAnalytics();

  assert.deepEqual(sent, ['app_open', 'entry_selected']);
  assert.equal(globalThis.window.localStorage.getItem('razuma_practices_events_v1'), '[]');
  configureAnalytics(null);
});

test('clearAnalyticsData removes the queue, first-open marker and session id', () => {
  const makeStorage = () => {
    const data = new Map();
    return {
      getItem: (key) => (data.has(key) ? data.get(key) : null),
      setItem: (key, value) => data.set(key, String(value)),
      removeItem: (key) => data.delete(key),
      keys: () => [...data.keys()],
    };
  };
  const local = makeStorage();
  const session = makeStorage();
  globalThis.window = {
    localStorage: local,
    sessionStorage: session,
    addEventListener: () => {},
  };

  local.setItem('razuma_practices_first_open_v1', '1');
  session.setItem('razuma_practices_session_id_v1', 'sess-1');
  track('app_open');
  assert.ok(local.getItem('razuma_practices_events_v1'));

  clearAnalyticsData();
  assert.equal(local.getItem('razuma_practices_events_v1'), null);
  assert.equal(local.getItem('razuma_practices_first_open_v1'), null);
  assert.equal(session.getItem('razuma_practices_session_id_v1'), null);
});
