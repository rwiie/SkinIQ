// Runs the face-part (BiSeNet face parsing) and hand (MediaPipe palm) models for camera_guide.js off the
// page's main thread. Face parsing takes 1-2 s on a laptop; on the main thread it froze the video and the
// live face check for that long, several times a minute. Here only the small results go back to the page:
// the parsing labels (one byte per pixel) and the palm detector's raw outputs.
let ortPromise = null, parse = null, palm = null;

function loadOrt() {
  if (!ortPromise) {
    ortPromise = import(new URL("ort.wasm.bundle.min.mjs", import.meta.url).href).then((ort) => {
      ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
      ort.env.wasm.numThreads = 1;   // no SharedArrayBuffer needed
      return ort;
    });
  }
  return ortPromise;
}

async function handle(msg) {
  const ort = await loadOrt();
  if (msg.op === "init") {
    [parse, palm] = await Promise.all([
      ort.InferenceSession.create(msg.files.face_parsing, { executionProviders: ["wasm"] }),
      ort.InferenceSession.create(msg.files.palm, { executionProviders: ["wasm"] }),
    ]);
    return [{}, []];
  }
  if (msg.op === "parse") {   // input [1, 3, n, n] -> argmax label per pixel (19 classes)
    const n = msg.size, N = n * n;
    const out = await parse.run({ input: new ort.Tensor("float32", msg.input, [1, 3, n, n]) }, ["output"]);
    const logits = out.output.data, labels = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      let best = 0, bv = logits[i];
      for (let k = 1; k < 19; k++) { const v = logits[k * N + i]; if (v > bv) { bv = v; best = k; } }
      labels[i] = best;
    }
    return [{ labels }, [labels.buffer]];
  }
  if (msg.op === "palm") {    // input [1, S, S, 3] -> box regressors and scores
    const S = msg.size;
    const out = await palm.run({ input_1: new ort.Tensor("float32", msg.input, [1, S, S, 3]) });
    const reg = new Float32Array(out.Identity.data), raw = new Float32Array(out.Identity_1.data);
    return [{ reg, raw }, [reg.buffer, raw.buffer]];
  }
  throw new Error("unknown op " + msg.op);
}

self.onmessage = async (e) => {
  const { id } = e.data;
  try {
    const [result, transfer] = await handle(e.data);
    self.postMessage({ id, ok: true, result }, transfer);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
