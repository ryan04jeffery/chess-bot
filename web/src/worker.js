// Runs the bot off the main page, so the page never freezes while it thinks.
import * as ort from "onnxruntime-web/wasm"; // CPU-only (WebAssembly) build: about half the size of the WebGPU one
import { encodeBoard } from "../engine/encoding.js";
import { makeEvaluator, search } from "../engine/mcts.js";
import { Position } from "../engine/position.js";

// Load ONNX Runtime's WebAssembly files unbundled from /ort/ (copied there at build time).
// When bundled, its helper threads load the wrong script and multi-core mode hangs.
ort.env.wasm.wasmPaths = "/ort/";

// A normal middlegame position (from one of the Stockfish test games).
const BENCH_MOVES = "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 f8e7".split(" ");

self.onmessage = async ({ data }) => {
  try {
    const { backend, threads, rounds } = data;
    ort.env.wasm.numThreads = threads;
    const t0 = performance.now();
    const session = await ort.InferenceSession.create("/model/model-fp16.onnx", {
      executionProviders: [backend],
      enableCpuMemArena: false, // phones have little memory to spare
    });
    const loadMs = performance.now() - t0;
    const evaluate = makeEvaluator(ort, session);
    const pos = new Position(BENCH_MOVES);
    const input = new ort.Tensor("float32", encodeBoard(pos), [1, 17, 8, 8]);
    for (let i = 0; i < 5; i++) await session.run({ planes: input });
    let t = performance.now();
    for (let i = 0; i < 30; i++) await session.run({ planes: input });
    const msPerPosition = (performance.now() - t) / 30;
    t = performance.now();
    const { move } = await search(pos, evaluate, rounds);
    const searchMs = performance.now() - t;
    self.postMessage({ ok: true, loadMs, msPerPosition, searchMs, move: move.uci });
  } catch (e) {
    self.postMessage({ ok: false, error: String(e && e.message ? e.message : e) });
  }
};
