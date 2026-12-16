// Speed test: runs the bot in a background worker with each available mode and reports the timings.
const ROUNDS = 200;
const statusEl = document.getElementById("status");
const tbody = document.querySelector("#results tbody");
const runBtn = document.getElementById("run");

function runMode(backend, threads) {
  return new Promise((resolve) => {
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }) => {
      worker.terminate();
      resolve(data);
    };
    worker.onerror = (e) => {
      worker.terminate();
      resolve({ ok: false, error: e.message || "worker failed" });
    };
    worker.postMessage({ backend, threads, rounds: ROUNDS });
  });
}

function addRow(label, r) {
  const tr = document.createElement("tr");
  const cells = r.ok
    ? [label, `${r.msPerPosition.toFixed(1)} ms`, `${(r.searchMs / 1000).toFixed(2)} s`]
    : [label, "failed", r.error.slice(0, 60)];
  for (const text of cells) {
    const td = document.createElement("td");
    td.textContent = text;
    tr.appendChild(td);
  }
  tbody.appendChild(tr);
}

runBtn.addEventListener("click", async () => {
  runBtn.disabled = true;
  document.getElementById("results").hidden = false;
  tbody.textContent = "";
  const cores = navigator.hardwareConcurrency || 1;
  const multi = Math.min(4, cores);
  const modes = [["wasm", 1, "CPU, 1 core"]];
  if (self.crossOriginIsolated && multi > 1) modes.push(["wasm", multi, `CPU, ${multi} cores`]);
  if (navigator.gpu) modes.push(["webgpu", 1, "Graphics chip (WebGPU)"]);

  const lines = [
    `device: ${navigator.userAgent}`,
    `cores: ${cores}, isolated: ${self.crossOriginIsolated}, webgpu: ${Boolean(navigator.gpu)}`,
  ];
  for (const [backend, threads, label] of modes) {
    statusEl.textContent = `Testing: ${label}…`;
    const r = await runMode(backend, threads);
    addRow(label, r);
    lines.push(r.ok
      ? `${label}: ${r.msPerPosition.toFixed(2)} ms/position, ${ROUNDS} rounds ${(r.searchMs / 1000).toFixed(2)} s, move ${r.move}`
      : `${label}: failed (${r.error})`);
  }
  statusEl.textContent = "Done.";
  document.getElementById("summary-text").textContent = lines.join("\n");
  document.getElementById("summary").hidden = false;
  runBtn.disabled = false;
});

document.getElementById("copy").addEventListener("click", () =>
  navigator.clipboard.writeText(document.getElementById("summary-text").textContent));
