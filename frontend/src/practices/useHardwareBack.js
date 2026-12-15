import { useEffect, useRef } from 'react';
import { App as CapacitorApp } from '@capacitor/app';
import { Capacitor } from '@capacitor/core';

// Android's hardware Back is not a browser event. Register one Capacitor
// listener for the active screen and let the screen decide what "up" means.
// Returning `false` from the handler means "not handled" — the app exits, which
// is the normal Android behaviour on the root screen.
export const useHardwareBack = (handler, enabled = true) => {
  const handlerRef = useRef(handler);
  handlerRef.current = handler;

  useEffect(() => {
    if (!enabled || !Capacitor.isNativePlatform()) return undefined;

    let listener = null;
    let disposed = false;

    CapacitorApp.addListener('backButton', () => {
      const handled = handlerRef.current?.();
      if (handled === false) {
        CapacitorApp.exitApp().catch(() => {});
      }
    })
      .then((handle) => {
        if (disposed) handle.remove();
        else listener = handle;
      })
      .catch(() => {
        // Plugin unavailable: the in-screen back buttons still work.
      });

    return () => {
      disposed = true;
      if (listener) listener.remove();
    };
  }, [enabled]);
};
