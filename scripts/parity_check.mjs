// Reads test vectors on stdin: { modelPath, vectors: [{ profile, raw, proba, prediction }] }
// Runs the Worker's pure-JS inference and reports the largest deviation.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { predictRaw, encodeProfile } from "../worker/inference.js";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const input = JSON.parse(readFileSync(0, "utf8"));
const model = JSON.parse(readFileSync(path.join(root, input.modelPath), "utf8"));

function softmax(raw) {
  const max = Math.max(...raw);
  const exps = raw.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

let maxRawDiff = 0;
let maxProbaDiff = 0;
let labelMismatch = 0;

for (const v of input.vectors) {
  const features = encodeProfile(v.profile, model.meta);
  const raw = predictRaw(features, model);
  const proba = softmax(raw);
  for (let i = 0; i < raw.length; i++) {
    maxRawDiff = Math.max(maxRawDiff, Math.abs(raw[i] - v.raw[i]));
    maxProbaDiff = Math.max(maxProbaDiff, Math.abs(proba[i] - v.proba[i]));
  }
  const bestJs = model.meta.classes[raw.indexOf(Math.max(...raw))];
  if (bestJs !== v.prediction) labelMismatch++;
}

console.log(
  JSON.stringify({
    vectors: input.vectors.length,
    maxRawDiff,
    maxProbaDiff,
    labelMismatch,
  })
);

if (maxProbaDiff > 1e-6 || labelMismatch > 0) {
  console.error("Parity check FAILED");
  process.exit(1);
}
console.log("Parity check passed");
