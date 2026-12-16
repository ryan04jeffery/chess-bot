// Does the JavaScript bot give the same answers as the Python bot?
// Uses the reference answers in parity.json (made by src/parity_vectors.py).
//   node engine/parity.test.js [model file]  (full-size versions are in ../runs/onnx/)
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { encodeBoard } from "./encoding.js";
import { makeEvaluator, search } from "./mcts.js";
import { Position } from "./position.js";

const modelFile = process.argv[2] || "public/model/model-fp16.onnx";
const { sims, vectors } = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url)));
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(readFileSync(modelFile));
const evaluate = makeEvaluator(ort, session);

let encodingOk = 0, maxPriorDiff = 0, maxValueDiff = 0, sameBest = 0, searchMs = 0;
const mismatches = [];
for (const v of vectors) {
  const pos = new Position(v.moves);
  const on = [];
  encodeBoard(pos).forEach((x, i) => x && on.push(i));
  if (on.join() === v.planes_on.join()) encodingOk++;

  const { moves, priors, value } = await evaluate(pos);
  const legal = Object.keys(v.priors);
  if (moves.length !== legal.length) mismatches.push(`legal move count ${moves.length} vs ${legal.length}`);
  moves.forEach((m, i) => (maxPriorDiff = Math.max(maxPriorDiff, Math.abs(priors[i] - (v.priors[m.uci] ?? 0)))));
  maxValueDiff = Math.max(maxValueDiff, Math.abs(value - v.value));

  const start = performance.now();
  const { move } = await search(pos, evaluate, sims);
  searchMs += performance.now() - start;
  if (move.uci === v.best) sameBest++;
  else mismatches.push(`moves ${v.moves.length}: JS ${move.uci} vs Python ${v.best} (Python visits ${JSON.stringify(v.top_visits)})`);
}

const n = vectors.length;
console.log(`model: ${modelFile}`);
console.log(`encoding identical:     ${encodingOk}/${n}`);
console.log(`max probability diff:   ${maxPriorDiff.toFixed(5)}`);
console.log(`max value diff:         ${maxValueDiff.toFixed(5)}`);
console.log(`same move after search: ${sameBest}/${n}  (${sims} rounds, ${(searchMs / n / 1000).toFixed(2)} s per move, 1 thread)`);
mismatches.slice(0, 10).forEach((m) => console.log("  " + m));

// Fail CI if the browser bot drifts from the Python one. A couple of different moves are allowed:
// half-precision weights can flip an exact tie (e.g. two different checkmates with equal visits).
const ok = encodingOk === n && maxPriorDiff < 0.01 && maxValueDiff < 0.01 && sameBest >= n - 2;
console.log(ok ? "PARITY OK" : "PARITY FAILED");
process.exit(ok ? 0 : 1);
