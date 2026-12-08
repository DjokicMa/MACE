// The Ketcher stub (tests/gui/test_bld_sketch_e2e.py): Ketcher's part for MACE's host page, no Ketcher code.
(function () {
  "use strict";
  // Ketcher keeps its settings in localStorage: in the sandbox only the host script's stand-in answers
  localStorage.setItem("ketcher-stub-opened", String(Number(localStorage.getItem("ketcher-stub-opened") || 0) + 1));
  var EMPTY = "\n  stub\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n";
  var BENZENE = "\n  stub          2D\n\n  6  6  0  0  0  0  0  0  0  0999 V2000\n"
    + "    0.0000    1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    + "    1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    + "    1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    + "    0.0000   -1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    + "   -1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    + "   -1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    + "  1  2  2  0\n  2  3  1  0\n  3  4  2  0\n  4  5  1  0\n  5  6  2  0\n  6  1  1  0\nM  END\n";
  var current = "", subs = [];
  function changed() { subs.forEach(function (f) { f([{ operation: "stub" }]); }); }
  var api = {
    editor: {
      subscribe: function (name, f) { if (name === "change") subs.push(f); return f; },
      clear: function () { current = ""; changed(); }
    },
    getMolfile: function () { return Promise.resolve(current || EMPTY); },
    setMolecule: function (text) { current = String(text); changed(); return Promise.resolve(); }
  };
  var root = document.getElementById("root");
  root.innerHTML = '<p id="stub-state">Ketcher stub</p>'
    + '<button id="stub-benzene" type="button">Draw benzene</button> <button id="stub-clear" type="button">Clear</button>';
  document.getElementById("stub-benzene").addEventListener("click", function () { current = BENZENE; changed(); });
  document.getElementById("stub-clear").addEventListener("click", function () { api.editor.clear(); });
  window.__stubPost = function (m) { window.parent.postMessage(m, "*"); };
  window.__stubText = function () { return current; };
  window.__stubStored = function () { return localStorage.getItem("ketcher-stub-opened"); };
  setTimeout(function () {
    window.ketcher = api;
    window.parent.postMessage({ eventType: "init" }, "*");
  }, 0);
})();
