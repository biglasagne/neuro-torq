/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        cath: {
          bg: '#06080d',
          panel: '#0b1018',
          card: '#101723',
          border: '#1d293b',
          accent: '#22d3ee',
          amber: '#f59e0b',
          danger: '#ef4444',
          ok: '#10b981',
        },
      },
    },
  },
  plugins: [],
};
