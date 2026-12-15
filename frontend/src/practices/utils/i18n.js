// Catalog strings are stored as `{ ru, en }`. `localize` keeps the call sites
// free of language branching and falls back to Russian for a missing English
// string, so a half-translated practice never renders as `undefined`.
export const localize = (value, language = 'ru') => {
  if (!value) return '';
  if (typeof value === 'string') return value;
  return value[language] || value.ru || value.en || '';
};
