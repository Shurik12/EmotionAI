// The goal ids are part of the data model (attempts and catalog both use them),
// so they stay stable while the visible labels live in translations.
export const GOALS = [
  { id: 'calm', labelKey: 'practices.goal.calm' },
  { id: 'focus', labelKey: 'practices.goal.focus' },
  { id: 'switch', labelKey: 'practices.goal.switch' },
];

export const DURATION_OPTIONS = [2, 5, 10];

// F04: a practice the user already found helpful for the same goal goes first,
// then the editorial order. `somewhat` counts as a weak positive signal; a
// favorite does not (F06 explicitly separates the bookmark from the rating).
const HELPFUL_ANSWERS = new Set(['yes', 'somewhat']);

export const helpfulPracticeIds = (attempts, goal) => {
  const ids = new Set();
  (attempts || []).forEach((attempt) => {
    if (
      attempt.status === 'completed' &&
      attempt.goal === goal &&
      HELPFUL_ANSWERS.has(attempt.answer)
    ) {
      ids.add(attempt.practiceId);
    }
  });
  return ids;
};

export const selectPractices = (
  catalog,
  { goal, minutes, soundAllowed = false, attempts = [] } = {},
) => {
  const maxSeconds = Math.max(1, Number(minutes) || 0) * 60;
  const helpful = helpfulPracticeIds(attempts, goal);

  return (catalog || [])
    .filter((practice) => {
      if (!practice.published) return false;
      if (!Array.isArray(practice.goals) || !practice.goals.includes(goal)) return false;
      if (practice.durationSec > maxSeconds) return false;
      if (!soundAllowed && practice.requiresSound) return false;
      return true;
    })
    .sort((a, b) => {
      const aHelpful = helpful.has(a.id) ? 0 : 1;
      const bHelpful = helpful.has(b.id) ? 0 : 1;
      if (aHelpful !== bHelpful) return aHelpful - bHelpful;
      return (a.editorialOrder || 0) - (b.editorialOrder || 0);
    });
};
