/*
 * TURKI-v2 upgrade.js
 * Clean, conflict-free enhancements compatible with index.html
 */
(function () {
  console.log('TURKI-v2 upgrade.js loaded');

  const origRender = window.renderTable;
  if (typeof origRender === 'function') {
    window.renderTable = function () {
      origRender();
    };
  }
})();
