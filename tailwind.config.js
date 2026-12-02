/** @type {import('tailwindcss').Config} */
const token = (name) => `rgb(var(--c-${name}) / <alpha-value>)`;

export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['var(--font-sans)', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['var(--font-mono)', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      fontSize: {
        // Type scale: 11 (mono overlays on image wells only) · 12 · 13 · 14 · 16 · 20 · 28
        11: ['11px', '15px'],
        12: ['12px', '16px'],
        13: ['13px', '18px'],
        14: ['14px', '20px'],
        16: ['16px', '22px'],
        20: ['20px', '26px'],
        28: ['28px', '34px'],
        40: ['40px', '44px'],
      },
      colors: {
        // Brand-driven semantic tokens — see src/index.css & src/state/brand.ts
        canvas: token('canvas'),
        surface: {
          1: token('surface-1'),
          2: token('surface-2'),
          3: token('surface-3'),
        },
        line: {
          DEFAULT: token('line'),
          strong: token('line-strong'),
        },
        well: token('well'),
        ink: {
          1: token('ink-1'),
          2: token('ink-2'),
          3: token('ink-3'),
        },
        accent: {
          DEFAULT: token('accent'),
          hover: token('accent-hover'),
          press: token('accent-press'),
        },
        'on-accent': token('on-accent'),
        warn: token('warn'),
        danger: token('danger'),
        info: token('info'),
      },
      borderRadius: {
        control: 'var(--radius-control)',
        panel: 'var(--radius-panel)',
      },
    },
  },
  plugins: [],
};
