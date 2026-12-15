import "@testing-library/jest-dom/vitest";

// jsdom does not implement scrollIntoView by default
Element.prototype.scrollIntoView = () => {};
