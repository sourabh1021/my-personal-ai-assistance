/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        jarvis: {
          bg: "#050a14",
          panel: "#0b1426",
          cyan: "#22d3ee",
          glow: "#06b6d4",
        },
      },
    },
  },
  plugins: [],
};
