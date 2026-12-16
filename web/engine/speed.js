// Where does the thinking time go: the network, or the chess logic around it?
//   node engine/speed.js [model file]
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { encodeBoard } from "./encoding.js";
import { Position } from "./position.js";

const modelFile = process.argv[2] || "public/model/model-fp16.onnx";
const pos = new Position(["e2e4", "c7c5", "g1f3"]);
for (const threads of [1, 4]) {
  ort.env.wasm.numThreads = threads;
  const session = await ort.InferenceSession.create(readFileSync(modelFile));
  const input = new ort.Tensor("float32", encodeBoard(pos), [1, 17, 8, 8]);
  for (let i = 0; i < 5; i++) await session.run({ planes: input });
  let t = performance.now();
  for (let i = 0; i < 100; i++) await session.run({ planes: input });
  const net = (performance.now() - t) / 100;
  t = performance.now();
  for (let i = 0; i < 1000; i++) {
    pos.legalMoves();
    encodeBoard(pos);
    pos.pushUci("b8c6");
    pos.undo();
  }
  const logic = (performance.now() - t) / 1000;
  console.log(`threads ${threads}: network ${net.toFixed(2)} ms, chess logic ${logic.toFixed(2)} ms per position`);
}
