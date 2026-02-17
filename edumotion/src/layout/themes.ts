import type { ThemeConfig } from './types.js';

export const DARK_THEME: ThemeConfig = {
  fontSize: {
    title: 64,
    subtitle: 48,
    body: 36,
    label: 28,
    caption: 24,
  },
  colors: {
    primary: '#58c4dd',
    accent: '#ff6b6b',
    background: '#1a1a2e',
    text: '#ffffff',
  },
  fontFamily: 'JetBrains Mono',
};

export const LIGHT_THEME: ThemeConfig = {
  fontSize: {
    title: 64,
    subtitle: 48,
    body: 36,
    label: 28,
    caption: 24,
  },
  colors: {
    primary: '#2563eb',
    accent: '#dc2626',
    background: '#ffffff',
    text: '#1f2937',
  },
  fontFamily: 'Inter',
};

export const THREE_B1B_THEME: ThemeConfig = {
  fontSize: {
    title: 64,
    subtitle: 48,
    body: 36,
    label: 28,
    caption: 24,
  },
  colors: {
    primary: '#58c4dd',
    accent: '#83c167',
    background: '#1c1c1c',
    text: '#ece6e2',
  },
  fontFamily: 'CMU Serif',
};

export function getTheme(name: 'dark' | 'light' | '3b1b'): ThemeConfig {
  switch (name) {
    case 'dark': return DARK_THEME;
    case 'light': return LIGHT_THEME;
    case '3b1b': return THREE_B1B_THEME;
  }
}
