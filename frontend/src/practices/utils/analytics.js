// Minimal product analytics for the practices pilot (ТЗ section 7).
//
// Events are split into code/number/boolean props only; the user's story,
// recording, transcript and free-form note must never be passed here. Events
// are queued in localStorage and delivered one by one with a stable event_id,
// so the C++ endpoint can dedupe retries in Dragonfly.
const QUEUE_KEY = 'razuma_practices_events_v1';
const FIRST_OPEN_KEY = 'razuma_practices_first_open_v1';
const SESSION_KEY = 'razuma_practices_session_id_v1';
const MAX_QUEUE = 200;
const FLUSH_TIMEOUT_MS = 15000;
const RETRY_DELAY_MS = 15000;

export const ALLOWED_EVENTS = new Set([
  'first_open',
  'app_open',
  'entry_selected',
  'recording_started',
  'recording_confirmed',
  'recording_cancelled',
  'permission_denied',
  'analysis_status',
  'goal_selected',
  'card_shown',
  'practice_started',
  'practice_interrupted',
  'practice_completed',
  'result_answered',
  'result_skipped',
  'practice_saved',
  'practice_repeated',
  'note_saved',
  'note_deleted',
  'history_cleared',
]);

const ENUM_PROPS = {
  entry: ['pick', 'record', 'history'],
  format: ['voice', 'video'],
  goal: ['calm', 'focus', 'switch'],
  answer: ['yes', 'somewhat', 'no'],
  source: ['quick', 'repeat', 'history', 'favorite'],
  status: ['ok', 'error', 'timeout', 'unavailable'],
};

const NUMBER_PROPS = new Set(['duration_sec', 'elapsed_sec', 'minutes']);
const PRACTICE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

let memorySessionId = null;
let flushing = false;
let flushTimer = null;
let pendingFlush = false;
let flushEpoch = 0;
let appOpenTracked = false;
let transport = null;

// The mobile shell injects the API transport once, so this module stays free
// of a static apiClient import and remains unit-testable without Vite env.
export const configureAnalytics = (nextTransport) => {
  transport = typeof nextTransport === 'function' ? nextTransport : null;
};

const randomId = () => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `evt_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
};

const getSessionId = () => {
  if (memorySessionId) return memorySessionId;
  try {
    if (typeof window !== 'undefined') {
      const stored = window.sessionStorage.getItem(SESSION_KEY);
      if (stored) {
        memorySessionId = stored;
        return stored;
      }
    }
  } catch {
    // sessionStorage unavailable: keep an in-memory session id.
  }
  memorySessionId = randomId();
  try {
    if (typeof window !== 'undefined') {
      window.sessionStorage.setItem(SESSION_KEY, memorySessionId);
    }
  } catch {
    // Non-fatal.
  }
  return memorySessionId;
};

export const isAllowedEvent = (eventName) => ALLOWED_EVENTS.has(eventName);

// Keep only the known code/number/boolean fields. Anything else is dropped —
// this is the client-side guard against accidentally sending user text.
export const sanitizeProps = (props = {}) => {
  const out = {};
  if (!props || typeof props !== 'object' || Array.isArray(props)) return out;

  Object.entries(ENUM_PROPS).forEach(([key, allowed]) => {
    const value = props[key];
    if (typeof value === 'string' && allowed.includes(value)) out[key] = value;
  });

  if (typeof props.practice_id === 'string' && PRACTICE_ID_RE.test(props.practice_id)) {
    out.practice_id = props.practice_id;
  }

  NUMBER_PROPS.forEach((key) => {
    const value = props[key];
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 86400) {
      out[key] = value;
    }
  });

  if (typeof props.sound === 'boolean') out.sound = props.sound;
  return out;
};

export const buildEvent = (
  eventName,
  props = {},
  { eventId = randomId(), ts = new Date().toISOString(), sessionId = getSessionId() } = {},
) => {
  if (!isAllowedEvent(eventName)) return null;
  return {
    event: eventName,
    event_id: eventId,
    session_id: sessionId,
    ts,
    props: sanitizeProps(props),
  };
};

const readQueue = () => {
  try {
    const raw = window.localStorage.getItem(QUEUE_KEY);
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? parsed.filter((item) => item && typeof item.event_id === 'string')
      : [];
  } catch {
    return [];
  }
};

const writeQueue = (queue) => {
  try {
    window.localStorage.setItem(QUEUE_KEY, JSON.stringify(queue));
    return true;
  } catch {
    return false;
  }
};

const enqueue = (event) => {
  const queue = readQueue();
  queue.push(event);
  while (queue.length > MAX_QUEUE) queue.shift();
  writeQueue(queue);
};

const withTimeout = (promise, ms = FLUSH_TIMEOUT_MS) =>
  new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      const error = new Error('analytics_timeout');
      error.status = 0;
      reject(error);
    }, ms);

    Promise.resolve(promise).then(
      (value) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(value);
      },
      (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(error);
      },
    );
  });

export const flushAnalytics = async () => {
  if (flushing) {
    pendingFlush = true;
    return;
  }
  if (!transport) return;

  flushing = true;
  const runEpoch = flushEpoch;
  let transientFailure = false;

  try {
    while (true) {
      if (runEpoch !== flushEpoch) break;
      const queue = readQueue();
      if (queue.length === 0) break;
      const event = queue[0];

      try {
        await withTimeout(transport(event));
      } catch (error) {
        const status = Number(error?.status) || 0;
        // Permanent 4xx means this event will never be accepted: drop it.
        // Keep network/5xx/429/401/404/408 queued for a later retry (401/404
        // can mean the mobile build is ahead of the backend deployment).
        const permanent =
          status >= 400 &&
          status < 500 &&
          ![401, 404, 408, 429].includes(status);
        if (!permanent) {
          transientFailure = true;
          break;
        }
      }

      if (runEpoch !== flushEpoch) break;

      // Re-read the queue before removing: a new event may have been appended
      // while the request was in flight, and must not be overwritten.
      const latest = readQueue();
      const index = latest.findIndex((item) => item.event_id === event.event_id);
      if (index >= 0) latest.splice(index, 1);
      if (!writeQueue(latest)) break;
    }
  } finally {
    flushing = false;
    if (runEpoch === flushEpoch) {
      if (transientFailure) {
        scheduleFlush(RETRY_DELAY_MS);
      } else if (pendingFlush) {
        pendingFlush = false;
        scheduleFlush(0);
      }
    } else if (pendingFlush) {
      pendingFlush = false;
      scheduleFlush(0);
    } else {
      pendingFlush = false;
    }
  }
};

const scheduleFlush = (delay = 0) => {
  if (flushTimer) {
    if (delay === 0) clearTimeout(flushTimer);
    else return;
  }
  flushTimer = setTimeout(() => {
    flushTimer = null;
    flushAnalytics();
  }, delay);
};

// Deletion ("Delete profile and identity") removes the local analytics queue,
// session and first-open marker too, and invalidates any in-flight flush so a
// late response cannot write the old queue back.
export const clearAnalyticsData = () => {
  flushEpoch += 1;
  pendingFlush = false;
  if (flushTimer) {
    clearTimeout(flushTimer);
    flushTimer = null;
  }
  memorySessionId = null;
  appOpenTracked = false;
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.removeItem(QUEUE_KEY);
      window.localStorage.removeItem(FIRST_OPEN_KEY);
      window.sessionStorage.removeItem(SESSION_KEY);
    }
  } catch {
    // Storage unavailable: module state is still reset.
  }
};

export const track = (eventName, props = {}) => {
  const event = buildEvent(eventName, props);
  if (!event) return null;
  enqueue(event);
  scheduleFlush();
  return event;
};

// Called once per app launch from the mobile shell. StrictMode double-invokes
// effects, so the module-level flag keeps first_open/app_open single.
export const trackAppOpen = () => {
  if (appOpenTracked) return;
  appOpenTracked = true;

  let first = false;
  try {
    if (typeof window !== 'undefined') {
      first = !window.localStorage.getItem(FIRST_OPEN_KEY);
      if (first) window.localStorage.setItem(FIRST_OPEN_KEY, '1');
    }
  } catch {
    first = false;
  }

  if (first) track('first_open');
  track('app_open');

  if (typeof window !== 'undefined') {
    window.addEventListener('online', flushAnalytics);
  }
  flushAnalytics();
};
