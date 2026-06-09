/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        // Pipeline brand colours — used consistently across cards and badges
        traditional: { DEFAULT: '#3b82f6', light: '#eff6ff', border: '#bfdbfe' },
        local:        { DEFAULT: '#8b5cf6', light: '#f5f3ff', border: '#ddd6fe' },
        global:       { DEFAULT: '#10b981', light: '#ecfdf5', border: '#a7f3d0' },
      },
    },
  },
  plugins: [],
}
