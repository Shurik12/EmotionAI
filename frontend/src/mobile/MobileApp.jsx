import React, { useEffect, useState } from 'react';
import { LanguageProvider } from '../context/LanguageContext';
import { NavigationProvider } from '../context/NavigationContext';
import { useNavigation } from '../hooks/useNavigation';
import { useLanguage } from '../hooks/useLanguage';
import { Privacy } from '../components/Privacy';
import { PracticesApp } from '../practices/PracticesApp';
import { useHardwareBack } from '../practices/useHardwareBack';
import { wipePracticeData } from '../practices/store/practiceStore';
import { clearAnalyticsData, configureAnalytics, trackAppOpen } from '../practices/utils/analytics';
import { clearClientId } from '../utils/clientId';
import { apiClient } from '../api/client';
import '../styles/global.css';
import './mobile.css';

configureAnalytics((event) =>
  apiClient.request('/analytics/event', {
    method: 'POST',
    body: JSON.stringify(event),
  }),
);

// The Capacitor shell renders only the Practices product. Its three sections
// (Today / Practices / History) share one route and one internal tab bar, so
// the removed Demo and Focus screens cannot be reached.
const PAGES = ['practices', 'privacy'];

const Shell = () => {
  const { currentPage, navigateTo } = useNavigation();
  const { t, language, setLanguage } = useLanguage();
  const [deleteState, setDeleteState] = useState('idle'); // idle | working | done | error
  const [theme, setTheme] = useState('water');

  const page = PAGES.includes(currentPage) ? currentPage : 'practices';
  const shellTheme = page === 'practices' ? theme : 'paper';

  // Product analytics: once per app launch, independent of screen changes.
  useEffect(() => {
    trackAppOpen();
  }, []);

  // Landing/removed routes (home/features/contact/checkout, old /detector and
  // /focus deep links) have no mobile screen; fold them into Practices.
  useEffect(() => {
    if (!PAGES.includes(currentPage)) navigateTo('practices');
  }, [currentPage, navigateTo]);

  useHardwareBack(() => navigateTo('practices'), page === 'privacy');

  // Data deletion: revoking the device token also drops the saved baseline on
  // the server, so this is the app's "delete my data" action.
  const handleDeleteData = async () => {
    if (deleteState === 'working' || deleteState === 'done') return;
    if (!window.confirm(t('mobile.deleteConfirm'))) return;

    setDeleteState('working');
    try {
      await apiClient.revokeDeviceIdentity();
      setDeleteState('done');
    } catch {
      setDeleteState('error');
    } finally {
      // Practice history, queued analytics and the anonymous client id are
      // device-local, so profile deletion must clear them too.
      clearAnalyticsData();
      wipePracticeData();
      clearClientId();
    }
  };

  return (
    <div className={`mobile-shell mobile-shell--practices mobile-theme-${shellTheme}`}>
      <header className="mobile-appbar">
        <span className="mobile-appbar-side" aria-hidden="true" />
        <span className="mobile-appbar-title">Razuma</span>
        <div className="mobile-lang" role="group" aria-label="Language">
          <button
            type="button"
            className={language === 'ru' ? 'is-active' : ''}
            onClick={() => setLanguage('ru')}
          >
            RU
          </button>
          <button
            type="button"
            className={language === 'en' ? 'is-active' : ''}
            onClick={() => setLanguage('en')}
          >
            EN
          </button>
        </div>
      </header>

      {/* `key={page}` remounts the screen on route change so no state leaks
          between Practices and Privacy. */}
      <main className="app mobile-content" key={page}>
        {page === 'practices' && <PracticesApp onThemeChange={setTheme} />}
        {page === 'privacy' && (
          <>
            <div className="mobile-privacy-bar">
              <button
                type="button"
                className="mobile-back"
                onClick={() => navigateTo('practices')}
              >
                ← {t('practices.common.back')}
              </button>
            </div>
            <p className="mobile-wellness-note">{t('mobile.wellnessNote')}</p>
            <section className="mobile-data-actions">
              <h2>{t('mobile.dataTitle')}</h2>
              <p>{t('mobile.dataText')}</p>
              <button
                type="button"
                className="mobile-danger"
                onClick={handleDeleteData}
                disabled={deleteState === 'working' || deleteState === 'done'}
              >
                {deleteState === 'working'
                  ? t('mobile.deleting')
                  : deleteState === 'done'
                    ? t('mobile.deleted')
                    : t('mobile.delete')}
              </button>
              {deleteState === 'error' && (
                <p className="mobile-delete-error">{t('mobile.deleteError')}</p>
              )}
            </section>
            <Privacy />
          </>
        )}
      </main>
    </div>
  );
};

export const MobileApp = () => (
  <LanguageProvider>
    <NavigationProvider>
      <Shell />
    </NavigationProvider>
  </LanguageProvider>
);
