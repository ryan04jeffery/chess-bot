// Network speed when asking about several positions at once (batching), with 4 threads.
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";

ort.env.wasm.numThreads = Number(process.argv[3] || 4);
const session = await ort.InferenceSession.create(readFileSync(process.argv[2] || "public/model/model-fp16.onnx"));
for (const b of [1, 4, 8, 16]) {
  const input = new ort.Tensor("float32", new Float32Array(b * 17 * 64), [b, 17, 8, 8]);
  for (let i = 0; i < 3; i++) await session.run({ planes: input });
  const t = performance.now();
  for (let i = 0; i < 30; i++) await session.run({ planes: input });
  const ms = (performance.now() - t) / 30;
  console.log(`threads ${ort.env.wasm.numThreads}, batch ${b}: ${ms.toFixed(1)} ms per call, ${(ms / b).toFixed(2)} ms per position`);
}
