import data from '../catalog.v1.json';

// The pilot catalog ships with the app bundle so the quick-pick flow works
// offline. A remote catalog (GET /api/practices) can replace this module later
// without touching the screens: keep the same shape and bump `version`.
export const CATALOG_VERSION = data.version;
export const CATALOG_UPDATED_AT = data.updatedAt;
export const RESULT_QUESTIONS = data.resultQuestions || {};
export const PRACTICES = Array.isArray(data.practices) ? data.practices : [];

export const getPractice = (id) => PRACTICES.find((practice) => practice.id === id) || null;

// A small guard for content editors: the timer is driven by `durationSec`, so
// the steps must add up to it or the last step gets cut off / padded.
export const validateCatalog = () => {
  const issues = [];

  PRACTICES.forEach((practice) => {
    if (!practice.id) issues.push('practice without id');
    if (!practice.version) issues.push(`${practice.id}: missing version`);
    if (!Array.isArray(practice.goals) || practice.goals.length === 0) {
      issues.push(`${practice.id}: no goals`);
    }
    if (!Array.isArray(practice.steps) || practice.steps.length === 0) {
      issues.push(`${practice.id}: no steps`);
      return;
    }

    const stepTotal = practice.steps.reduce(
      (sum, step) => sum + (Number(step.durationSec) || 0),
      0,
    );
    if (stepTotal !== practice.durationSec) {
      issues.push(
        `${practice.id}: durationSec ${practice.durationSec} != steps ${stepTotal}`,
      );
    }

    if (practice.requiresSound && practice.format === 'text') {
      issues.push(`${practice.id}: requires sound but format is text`);
    }
  });

  if (issues.length > 0) {
    console.warn('[practices] catalog issues:', issues);
  }

  return issues;
};
