// The Builder asset stub (tests/gui/test_bld_api.py): what a fetched tool such as Ketcher needs from its
// sandboxed frame. It loads stub.wasm through fetch + WebAssembly.instantiateStreaming, starts a Worker from
// a blob: URL (an opaque origin cannot start a worker from the server's own URL), and reports both to the
// page that framed it through postMessage, with every security-policy violation it saw.
(function () {
  "use strict";
  var report = { type: "mace-builder-asset-stub", wasm: false, worker: false, errors: [] };
  document.addEventListener("securitypolicyviolation", function (e) {
    report.errors.push("csp: " + e.violatedDirective + " blocked " + (e.blockedURI || "inline"));
  });

  function loadWasm() {
    return WebAssembly.instantiateStreaming(fetch("stub.wasm"), {}).then(function (r) {
      report.wasm = r.instance instanceof WebAssembly.Instance;
    }, function (e) {
      report.errors.push("wasm: " + e);
    });
  }

  function startWorker() {
    return fetch("worker.js").then(function (r) { return r.text(); }).then(function (text) {
      var url = URL.createObjectURL(new Blob([text], { type: "text/javascript" }));
      return new Promise(function (resolve) {
        var w;
        try {
          w = new Worker(url);
        } catch (e) {
          report.errors.push("worker: " + e);
          resolve();
          return;
        }
        w.onmessage = function (ev) {
          report.worker = ev.data === "mace-builder-asset-stub-worker";
          w.terminate();
          resolve();
        };
        w.onerror = function (ev) {
          report.errors.push("worker: " + (ev.message || "error"));
          resolve();
        };
      });
    }, function (e) {
      report.errors.push("worker fetch: " + e);
    });
  }

  loadWasm().then(startWorker).then(function () {
    document.getElementById("state").textContent = report.wasm && report.worker ? "ok" : "failed";
    parent.postMessage(report, "*");
  });
})();
