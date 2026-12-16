// The bot, running in a background worker so the page never freezes while it thinks.
//   in:  { type: "init", model: ArrayBuffer }            out: { type: "ready" } or { type: "error" }
//   in:  { type: "think", id, moves: [uci], rounds }     out: { type: "progress", id, done }
//                                                             { type: "result", id, move, value, candidates }
import * as ort from "onnxruntime-web/wasm";
import { makeEvaluator, pickMove, search } from "../engine/mcts.js";
import { Position } from "../engine/position.js";

// Loaded unbundled from /ort/: bundled, its helper threads load the wrong script and hang.
ort.env.wasm.wasmPaths = "/ort/";
// Safari gains nothing from extra threads; Chrome and Firefox get ~3x with 4.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let evaluate = null;

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      const session = await ort.InferenceSession.create(new Uint8Array(data.model), {
        executionProviders: ["wasm"],
        enableCpuMemArena: false, // phones have little memory to spare
      });
      evaluate = makeEvaluator(ort, session);
      await evaluate(new Position()); // warm up
      self.postMessage({ type: "ready" });
    } else if (data.type === "think") {
      const pos = new Position(data.moves);
      const { root } = await search(pos, evaluate, data.rounds, (done) =>
        self.postMessage({ type: "progress", id: data.id, done }),
      );
      const move = pickMove(pos, root);
      const chosen = root.children.find((c) => c.move.uci === move.uci);
      const candidates = [...root.children]
        .sort((a, b) => b.visits - a.visits)
        .slice(0, 3)
        .map((c) => ({ uci: c.move.uci, visits: c.visits, q: c.q() }));
      self.postMessage({ type: "result", id: data.id, move: move.uci, value: chosen.q(), candidates, total: root.visits - 1 });
    }
  } catch (e) {
    self.postMessage({ type: "error", message: String(e?.message || e) });
  }
};
