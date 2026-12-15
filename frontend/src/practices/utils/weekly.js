// F07: the review covers the last seven calendar days in the user's own time
// zone. Only completed attempts count; an interrupted attempt is visible in
// history but never inflates the numbers.
const startOfDay = (date) => new Date(date.getFullYear(), date.getMonth(), date.getDate());

export const getWeekDays = (now = new Date()) => {
  const today = startOfDay(now);
  return Array.from({ length: 7 }, (_, index) => {
    const date = new Date(today);
    date.setDate(today.getDate() - (6 - index));
    return date;
  });
};

export const isSameLocalDay = (left, right) =>
  left.getFullYear() === right.getFullYear() &&
  left.getMonth() === right.getMonth() &&
  left.getDate() === right.getDate();

export const summarizeWeek = (attempts = [], now = new Date()) => {
  const days = getWeekDays(now);
  const start = days[0];
  const end = new Date(days[6]);
  end.setHours(23, 59, 59, 999);

  const completed = attempts.filter((attempt) => {
    if (attempt.status !== 'completed' || !attempt.completedAt) return false;
    const date = new Date(attempt.completedAt);
    return date >= start && date <= end;
  });

  const count = (answer) => completed.filter((attempt) => attempt.answer === answer).length;

  // F07 groups by "situation + practice". Quick-pick attempts have no
  // situation yet (that arrives with F02 recording), so the pilot groups the
  // week by practice and exposes the records behind each number.
  const groups = new Map();
  completed.forEach((attempt) => {
    const key = attempt.practiceId || 'unknown';
    if (!groups.has(key)) {
      groups.set(key, {
        practiceId: key,
        title: attempt.practiceTitle || {},
        completed: 0,
        yes: 0,
        somewhat: 0,
        no: 0,
        skipped: 0,
      });
    }

    const group = groups.get(key);
    group.completed += 1;
    if (attempt.answer === 'yes') group.yes += 1;
    else if (attempt.answer === 'somewhat') group.somewhat += 1;
    else if (attempt.answer === 'no') group.no += 1;
    else group.skipped += 1;
  });

  const byPractice = [...groups.values()].sort((left, right) => {
    if (right.completed !== left.completed) return right.completed - left.completed;
    const leftTitle = left.title?.ru || left.title?.en || '';
    const rightTitle = right.title?.ru || right.title?.en || '';
    return leftTitle.localeCompare(rightTitle);
  });

  return {
    days: days.map((date) => ({
      date,
      active: completed.some((attempt) => isSameLocalDay(new Date(attempt.completedAt), date)),
    })),
    completed: completed.length,
    completedAttempts: completed,
    byPractice,
    yes: count('yes'),
    somewhat: count('somewhat'),
    no: count('no'),
    skipped: completed.filter((attempt) => !attempt.answer).length,
  };
};

export const formatHistoryDate = (iso, language = 'ru') => {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return new Intl.DateTimeFormat(language === 'ru' ? 'ru-RU' : 'en-US', {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
};

export const formatWeekday = (date, language = 'ru') =>
  new Intl.DateTimeFormat(language === 'ru' ? 'ru-RU' : 'en-US', {
    weekday: 'short',
  })
    .format(date)
    .replace('.', '');
