// Camera with a face outline guide and live face checks, used by the React app
// (web/src/components/FaceCamera.tsx).
// The checks mirror skiniq/vision/quality.py; thresholds are passed in as data.settings.
// Expected DOM: .cam > .stage > (video, img.still, svg.guide, .status) and .controls > (button.shoot, button.retake).
const instances = new WeakMap();

// The visible picture is analysed as a 640x480 frame (the stage is 4:3, video uses object-fit: cover).
const FRAME_W = 640, FRAME_H = 480;
const PASS_FRAMES = 3;           // frames in a row that must pass before the outline turns green

const LOAD_TIMEOUT_MS = 25000;   // ~11 MB of WebAssembly on first load
const MAX_FRAME_ERRORS = 8;      // consecutive failed frames before falling back
const IN_W = 320, IN_H = 256;    // detector input (multiples of 32); frames are letterboxed into it
const SCORE_MIN = 0.7, NMS_IOU = 0.3;   // same face score threshold as the server check

let detectorPromise = null;
let detectorError = "";
function loadDetector(base) {
  if (!detectorPromise) {
    const load = (async () => {
      const root = new URL(base, document.baseURI).href;
      const ort = await import(root + "ort.wasm.bundle.min.mjs");
      ort.env.wasm.wasmPaths = root;
      ort.env.wasm.numThreads = 1;  // no SharedArrayBuffer needed
      const session = await ort.InferenceSession.create(root + "yunet_2023mar_dynamic.onnx",
        { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      return makeDetector(ort, session);
    })();
    const timeout = new Promise((_, reject) =>
      setTimeout(() => reject(new Error("timed out loading the face detector")), LOAD_TIMEOUT_MS));
    detectorPromise = Promise.race([load, timeout]).catch((e) => {
      detectorError = (e && e.message) ||
        (typeof Event !== "undefined" && e instanceof Event ? "a detector file could not be loaded" : String(e));
      console.warn("SkinIQ face detector unavailable:", e);
      detectorPromise = null;  // allow a retry next time the camera starts
      return null;
    });
  }
  return detectorPromise;
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a[2] * a[3] + b[2] * b[3] - inter);
}

// YuNet (OpenCV Zoo, 2023mar) on the 640x480 frame canvas. Returns faces as YuNet rows, like OpenCV:
// [x, y, w, h, eye1 x, y, eye2 x, y, nose x, y, mouth1 x, y, mouth2 x, y, score] in frame pixels.
function makeDetector(ort, session) {
  const canvas = document.createElement("canvas");
  canvas.width = IN_W; canvas.height = IN_H;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const input = new Float32Array(3 * IN_W * IN_H);
  // padded: the frame shrunk to half size in the middle of a grey input, to find a face too close to the camera
  // (a face filling or overflowing the picture is often missed, but found once it has room around it)
  return async (frame, padded = false) => {
    const sc = Math.min(IN_W / frame.width, IN_H / frame.height) * (padded ? 0.5 : 1);
    const ox = padded ? (IN_W - frame.width * sc) / 2 : 0, oy = padded ? (IN_H - frame.height * sc) / 2 : 0;
    ctx.fillStyle = padded ? "#808080" : "#000"; ctx.fillRect(0, 0, IN_W, IN_H);
    ctx.drawImage(frame, ox, oy, frame.width * sc, frame.height * sc);
    const px = ctx.getImageData(0, 0, IN_W, IN_H).data, n = IN_W * IN_H;
    for (let i = 0; i < n; i++) {  // planar BGR, 0-255 (as cv2.dnn.blobFromImage)
      input[i] = px[i * 4 + 2]; input[n + i] = px[i * 4 + 1]; input[2 * n + i] = px[i * 4];
    }
    const out = await session.run({ input: new ort.Tensor("float32", input, [1, 3, IN_H, IN_W]) });
    const cands = [];
    for (const st of [8, 16, 32]) {
      const cols = IN_W / st, cls = out["cls_" + st].data, obj = out["obj_" + st].data;
      const bb = out["bbox_" + st].data, kps = out["kps_" + st].data;
      for (let i = 0; i < cls.length; i++) {
        const score = Math.sqrt(Math.min(Math.max(cls[i], 0), 1) * Math.min(Math.max(obj[i], 0), 1));
        if (score < SCORE_MIN) continue;
        const r = Math.floor(i / cols), c = i % cols;
        const cx = (c + bb[i * 4]) * st, cy = (r + bb[i * 4 + 1]) * st;
        const w = Math.exp(bb[i * 4 + 2]) * st, h = Math.exp(bb[i * 4 + 3]) * st;
        const row = [(cx - w / 2 - ox) / sc, (cy - h / 2 - oy) / sc, w / sc, h / sc];
        for (let k = 0; k < 5; k++) row.push(((c + kps[i * 10 + 2 * k]) * st - ox) / sc, ((r + kps[i * 10 + 2 * k + 1]) * st - oy) / sc);
        row.push(score);
        cands.push(row);
      }
    }
    cands.sort((a, b) => b[14] - a[14]);
    const kept = [];
    for (const f of cands) if (kept.every((k) => iou(k, f) < NMS_IOU)) kept.push(f);
    // Like the server check: a much smaller face in the background is tolerated
    kept.sort((a, b) => b[2] * b[3] - a[2] * a[3]);
    const big = kept.length ? kept[0][2] * kept[0][3] : 0;
    return kept.filter((f) => f[2] * f[3] > 0.25 * big || f === kept[0]);
  };
}

// ---- the same checks as skiniq/vision/quality.py (thresholds passed in from Python) ----------

function landmarks(f) {
  let e1 = [f[4], f[5]], e2 = [f[6], f[7]];
  const [left, right] = e1[0] <= e2[0] ? [e1, e2] : [e2, e1];
  return { left, right, nose: [f[8], f[9]], mouth: [(f[10] + f[12]) / 2, (f[11] + f[13]) / 2] };
}

function framingProblems(f, width, height, F) {
  const [x, y, w, h] = f, codes = [], m = F.edge_margin;
  if (x < m * width || y < m * height || x + w > (1 - m) * width || y + h > (1 - m) * height) codes.push("cut_off");
  const faceH = h / height;
  if (faceH < F.min_face_height) codes.push("too_far");
  else if (faceH > F.max_face_height || (y + h) / height > F.max_chin) {
    codes.push("too_close");
    if (codes[0] === "cut_off") codes.shift();   // an oversized face runs off the edges: moving back fixes both
  }
  const cx = (x + w / 2) / width, cy = (y + h / 2) / height;
  if (!codes.includes("cut_off") && !(cx >= F.min_centre_x && cx <= F.max_centre_x &&
                                      cy >= F.min_centre_y && cy <= F.max_centre_y)) codes.push("off_centre");
  const { left, right, nose } = landmarks(f);
  const d = Math.hypot(right[0] - left[0], right[1] - left[1]);
  if (d > 0) {
    if (Math.abs(Math.atan2(right[1] - left[1], right[0] - left[0]) * 180 / Math.PI) >= F.max_roll_deg) codes.push("tilted");
    if (Math.abs(nose[0] - (left[0] + right[0]) / 2) / d > F.max_yaw) codes.push("turned");
  }
  return codes;
}

const CW = 192, CH = 224;
const CANON = [[64, 80], [128, 80], [96, 152]];   // eyes and mouth centre in the aligned face
const PATCHES = {
  eye_l: [64, 80, 34, 18], eye_r: [128, 80, 34, 18], brow_mid: [96, 62, 22, 14], forehead: [96, 34, 64, 18],
  cheek_l: [58, 122, 26, 24], cheek_r: [134, 122, 26, 24], nose: [96, 118, 18, 16], mouth: [96, 152, 40, 14],
  chin: [96, 188, 36, 16], bridge: [96, 82, 14, 14], under_l: [64, 101, 34, 10], under_r: [128, 101, 34, 10],
};

// Affine transform taking three source points to three destination points: [a, b, c, d, e, f] for setTransform.
function affine(src, dst) {
  const [[x0, y0], [x1, y1], [x2, y2]] = src;
  const det = x0 * (y1 - y2) - y0 * (x1 - x2) + (x1 * y2 - x2 * y1);
  const solve = (v0, v1, v2) => [
    (v0 * (y1 - y2) - y0 * (v1 - v2) + (v1 * y2 - v2 * y1)) / det,
    (x0 * (v1 - v2) - v0 * (x1 - x2) + (x1 * v2 - x2 * v1)) / det,
    (x0 * (y1 * v2 - y2 * v1) - y0 * (x1 * v2 - x2 * v1) + v0 * (x1 * y2 - x2 * y1)) / det,
  ];
  const [a, c, e] = solve(dst[0][0], dst[1][0], dst[2][0]);
  const [b, d, f] = solve(dst[0][1], dst[1][1], dst[2][1]);
  return [a, b, c, d, e, f];
}

function srgbToLab(r, g, b) {   // D65, as OpenCV's RGB2Lab: L* 0-100, a*, b*
  const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
  const R = lin(r), G = lin(g), B = lin(b);
  const X = (0.412453 * R + 0.357580 * G + 0.180423 * B) / 0.950456;
  const Y = 0.212671 * R + 0.715160 * G + 0.072169 * B;
  const Z = (0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.088754;
  const fn = (t) => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  const fx = fn(X), fy = fn(Y), fz = fn(Z);
  return [Y > 0.008856 ? 116 * fy - 16 : 903.3 * Y, 500 * (fx - fy), 200 * (fy - fz)];
}

function median(values) { const v = Float32Array.from(values).sort(); const n = v.length; return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; }
function mean(values) { let s = 0; for (const x of values) s += x; return s / values.length; }
function std(values) { const m = mean(values); let s = 0; for (const x of values) s += (x - m) * (x - m); return Math.sqrt(s / values.length); }

function faceVisibility(frame, f, canon) {
  const { left, right, mouth } = landmarks(f);
  const ctx = canon.getContext("2d", { willReadFrequently: true });
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#808080"; ctx.fillRect(0, 0, CW, CH);
  ctx.setTransform(...affine([left, right, mouth], CANON));
  ctx.drawImage(frame, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const px = ctx.getImageData(0, 0, CW, CH).data;
  const n = CW * CH, L = new Float32Array(n), A = new Float32Array(n), B = new Float32Array(n), G = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = px[4 * i], g = px[4 * i + 1], b = px[4 * i + 2];
    [L[i], A[i], B[i]] = srgbToLab(r, g, b);
    G[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  const region = (name, arr) => {
    const [x, y, w, h] = PATCHES[name], out = [];
    for (let yy = y - (h >> 1); yy < y + (h >> 1); yy++) for (let xx = x - (w >> 1); xx < x + (w >> 1); xx++) out.push(arr[yy * CW + xx]);
    return out;
  };
  const med = {};
  for (const name in PATCHES) med[name] = [median(region(name, L)), median(region(name, A)), median(region(name, B))];
  const med3 = (names) => [0, 1, 2].map((k) => median(names.map((nm) => med[nm][k])));
  const skin = med3(["cheek_l", "cheek_r", "nose"]), upper = med3(["brow_mid", "forehead"]), lower = med3(["nose", "mouth", "chin"]);
  const skinL = Math.max(skin[0], 1), m = {};
  for (const s of ["l", "r"]) {
    const eye = region("eye_" + s, L);
    m["eye_" + s + "_rel"] = mean(eye) / skinL;
    m["eye_" + s + "_dark"] = mean(eye.map((v) => (v < 0.6 * skinL ? 1 : 0)));
    m["eye_" + s + "_contrast"] = std(eye) / skinL;
  }
  const dist = (p, q) => Math.hypot(p[1] - q[1], p[2] - q[2]);
  m.lower_colour_diff = dist(lower, upper);
  m.lip_red = med.mouth[1] - upper[1];
  m.mouth_texture = std(region("mouth", L)) / Math.max(upper[0], 1);
  m.cheek_colour_diff = dist(med.cheek_l, med.cheek_r);
  m.cheek_light_diff = Math.abs(med.cheek_l[0] - med.cheek_r[0]);
  // Sobel 3x3 on the grey face (as cv2.Sobel, borders replicated)
  const gx = new Float32Array(n), gy = new Float32Array(n), grad = new Float32Array(n);
  const at = (x, y) => G[Math.min(CH - 1, Math.max(0, y)) * CW + Math.min(CW - 1, Math.max(0, x))];
  for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
    const i = y * CW + x;
    gx[i] = Math.abs(at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1));
    gy[i] = Math.abs(at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1));
    grad[i] = Math.hypot(gx[i], gy[i]);
  }
  const cheekDetail = (mean(region("cheek_l", grad)) + mean(region("cheek_r", grad))) / 2 + 4;
  m.bridge_edges = mean(region("bridge", grad)) / cheekDetail;
  m.under_edges = Math.max(mean(region("under_l", gy)), mean(region("under_r", gy))) / cheekDetail;
  const half = (x0, x1) => { let s = 0, c = 0; for (let y = 50; y < 200; y++) for (let x = x0; x < x1; x++) { s += grad[y * CW + x]; c++; } return s / c; };
  const hl = half(30, 88), hr = half(104, 162);
  m.half_texture_ratio = Math.min(hl, hr) / Math.max(hl, hr, 1e-6);
  let clipped = 0, crushed = 0, total = 0;
  for (const name of ["cheek_l", "cheek_r", "nose", "forehead"]) {
    const [x, y, w, h] = PATCHES[name];
    for (let yy = y - (h >> 1); yy < y + (h >> 1); yy++) for (let xx = x - (w >> 1); xx < x + (w >> 1); xx++) {
      const i = 4 * (yy * CW + xx), r = px[i], g = px[i + 1], b = px[i + 2];
      if (Math.min(r, g, b) >= 250) clipped++;
      if (Math.max(r, g, b) <= 25) crushed++;
      total++;
    }
  }
  m.clipped = clipped / total; m.crushed = crushed / total;
  return m;
}

function visibilityProblems(m, V, LI) {
  const codes = [];
  if (Math.max(m.eye_l_rel, m.eye_r_rel) < V.sunglasses_max_rel && Math.min(m.eye_l_dark, m.eye_r_dark) > V.sunglasses_min_dark) codes.push("sunglasses");
  else if (m.bridge_edges > V.glasses_min_bridge_edges && m.under_edges > V.glasses_min_under_edges) codes.push("glasses");
  if (["l", "r"].some((s) => m["eye_" + s + "_contrast"] < V.eye_min_contrast && m["eye_" + s + "_rel"] > V.eye_covered_min_rel)) codes.push("eye_covered");
  if ((m.lower_colour_diff > V.mask_min_colour_diff && m.lip_red < V.mask_max_lip_red) ||
      (m.mouth_texture < V.mask_max_mouth_texture && m.lip_red < V.mask_max_lip_red_flat)) {
    codes.push("mask");
    const g = codes.indexOf("glasses"); if (g >= 0) codes.splice(g, 1);
  }
  if ((m.cheek_colour_diff > V.half_max_colour_diff || m.half_texture_ratio < V.half_min_texture_ratio) && !codes.includes("eye_covered")) codes.push("half_covered");
  if (m.crushed > LI.max_crushed) codes.push("too_dark");
  else if (m.clipped > LI.max_clipped) codes.push("too_bright");
  if (m.cheek_light_diff > LI.max_side_diff) codes.push("uneven_light");
  return codes;
}

// ---- trained models in the browser: face parts (BiSeNet face parsing) and hands (MediaPipe palm) ----
// Same crops, measurements and thresholds as skiniq/vision/face_models.py.

const PARSE = 512, CROP_SCALE = 1.7;
const L_SKIN = 1, L_LEYE = 4, L_REYE = 5, L_GLASSES = 6, L_NOSE = 10, L_MOUTH = 11, L_ULIP = 12, L_LLIP = 13, L_HAIR = 17, L_HAT = 18;
const PARTS_EVERY_MS = 600, PARTS_FRESH_MS = 2000;

// The models run in a worker (parts_worker.js): face parsing takes 1-2 s, which on the page's own thread
// froze the video and the live face check. M.call(op, data, transfer) runs one model there.
let partsPromise = null;
function loadPartsModels(base, files) {
  if (!partsPromise) {
    partsPromise = (async () => {
      const root = new URL(base, document.baseURI).href;
      const modelsRoot = new URL("static/photo_check/", document.baseURI).href;
      const worker = new Worker(root + "parts_worker.js", { type: "module" });
      const pending = new Map();
      let next = 0;
      worker.onmessage = (e) => {
        const { id, ok, result, error } = e.data, p = pending.get(id);
        pending.delete(id);
        if (p) (ok ? p.resolve(result) : p.reject(new Error(error)));
      };
      worker.onerror = (e) => {
        for (const p of pending.values()) p.reject(new Error(e.message || "face-part worker failed"));
        pending.clear();
      };
      const call = (op, data = {}, transfer = []) => new Promise((resolve, reject) => {
        const id = next++;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, op, ...data }, transfer);
      });
      const [anchors] = await Promise.all([
        fetch(root + "palm_anchors.json").then((r) => r.json()),
        call("init", { files: { face_parsing: modelsRoot + files.face_parsing, palm: modelsRoot + files.palm } }),
      ]);
      return { call, anchors };
    })().catch((e) => { console.warn("SkinIQ face-part models unavailable:", e); return null; });
  }
  return partsPromise;
}

function cropCanvas(src, cx, cy, side, size) {
  const c = document.createElement("canvas");
  c.width = size; c.height = size;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, size, size);
  const s = size / side;
  ctx.setTransform(s, 0, 0, s, -(cx - side / 2) * s, -(cy - side / 2) * s);
  ctx.drawImage(src, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  return { canvas: c, ctx, s, x0: cx - side / 2, y0: cy - side / 2 };
}

async function parseFace(M, frame, f) {
  const [x, y, w, h] = f, side = Math.max(w, h) * CROP_SCALE, cx = x + w / 2, cy = y + h / 2;
  const { ctx, s, x0, y0 } = cropCanvas(frame, cx, cy, side, PARSE);
  const px = ctx.getImageData(0, 0, PARSE, PARSE).data, n = PARSE * PARSE;
  const input = new Float32Array(3 * n), mean = [0.485, 0.456, 0.406], sd = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) input[k * n + i] = (px[4 * i + k] / 255 - mean[k]) / sd[k];
  const { labels } = await M.call("parse", { input, size: PARSE }, [input.buffer]);
  const valid = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const fx = (i % PARSE) / s + x0, fy = Math.floor(i / PARSE) / s + y0;
    valid[i] = fx >= 0 && fy >= 0 && fx < frame.width && fy < frame.height && Math.max(px[4 * i], px[4 * i + 1], px[4 * i + 2]) > 6 ? 1 : 0;
  }
  const pts = [];
  for (let k = 0; k < 5; k++) pts.push([(f[4 + 2 * k] - x0) * s, (f[5 + 2 * k] - y0) * s]);
  return { labels, valid, pts, px };
}

function partsMeasures(P) {
  const { labels, valid, pts, px } = P;
  const [left, right] = pts[0][0] <= pts[1][0] ? [pts[0], pts[1]] : [pts[1], pts[0]];
  const iod = Math.max(Math.hypot(right[0] - left[0], right[1] - left[1]), 1);
  const lum = (i) => srgbToLab(px[4 * i], px[4 * i + 1], px[4 * i + 2]);
  const box = (cx, cy, hw, hh, fn) => {
    for (let y = Math.max(0, Math.floor(cy - hh)); y < Math.min(PARSE, Math.floor(cy + hh)); y++)
      for (let x = Math.max(0, Math.floor(cx - hw)); x < Math.min(PARSE, Math.floor(cx + hw)); x++) fn(y * PARSE + x);
  };
  const share = (cx, cy, hw, hh, ids) => {
    let hit = 0, inside = 0;
    box(cx, cy, hw, hh, (i) => { if (valid[i]) { inside++; if (ids.includes(labels[i])) hit++; } });
    return inside ? hit / inside : 0;
  };
  let skinL = [], skinA = [];
  for (let i = 0; i < labels.length; i += 3) if (labels[i] === L_SKIN && valid[i]) { const l = lum(i); skinL.push(l[0]); skinA.push(l[1]); }
  const sL = skinL.length > 50 ? median(skinL) : 50;
  const m = {}, lens = [];
  for (const [name, e] of [["left", left], ["right", right]]) {
    let eye = 0;
    box(e[0], e[1], 0.45 * iod, 0.3 * iod, (i) => {
      if (labels[i] === L_LEYE || labels[i] === L_REYE) eye++;
      if (labels[i] === L_GLASSES && valid[i]) lens.push(lum(i)[0]);
    });
    m["eye_" + name] = eye / (iod * iod);
    m["glasses_" + name] = share(e[0], e[1], 0.45 * iod, 0.3 * iod, [L_GLASSES]);
  }
  m.lens_lightness = lens.length > 30 ? median(lens) / Math.max(sL, 1) : 1;
  m.nose = share(pts[2][0], pts[2][1] - 0.15 * iod, 0.35 * iod, 0.4 * iod, [L_NOSE]);
  const mouth = [(pts[3][0] + pts[4][0]) / 2, (pts[3][1] + pts[4][1]) / 2];
  m.lips = share(mouth[0], mouth[1], 0.55 * iod, 0.35 * iod, [L_ULIP, L_LLIP, L_MOUTH]);
  m.forehead_covered = share((left[0] + right[0]) / 2, (left[1] + right[1]) / 2 - 0.75 * iod, 0.6 * iod, 0.25 * iod, [L_HAIR, L_HAT]);
  m.skin_redness = skinA.length > 50 ? median(skinA) : 0;
  return m;
}

function partsProblems(m, T) {
  const codes = [];
  if (Math.min(m.glasses_left, m.glasses_right) >= T.min_glasses_share) codes.push(m.lens_lightness < T.max_lens_lightness ? "sunglasses" : "glasses");
  else if (Math.min(m.eye_left, m.eye_right) < T.min_eye_area) codes.push("eye_hidden");
  if (m.nose < T.min_nose_share || m.lips < T.min_lips_share) codes.push("mask");
  if (m.forehead_covered > T.max_forehead_covered) codes.push("forehead_covered");
  if (m.skin_redness < T.min_skin_redness && !codes.includes("mask")) codes.push("unnatural_skin");
  return codes;
}

// MediaPipe palm detector (as skiniq/vision/vendor/mp_palmdet.py): palms in source pixels with scores.
async function palms(M, src, threshold) {
  const S = 192, h = src.height, w = src.width, ratio = Math.min(S / h, S / w);
  const rw = Math.floor(w * ratio), rh = Math.floor(h * ratio), left = Math.floor((S - rw) / 2), top = Math.floor((S - rh) / 2);
  const c = document.createElement("canvas"); c.width = S; c.height = S;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, S, S); ctx.drawImage(src, left, top, rw, rh);
  const px = ctx.getImageData(0, 0, S, S).data, input = new Float32Array(S * S * 3);
  for (let i = 0; i < S * S; i++) { input[3 * i] = px[4 * i] / 255; input[3 * i + 1] = px[4 * i + 1] / 255; input[3 * i + 2] = px[4 * i + 2] / 255; }
  const { reg, raw } = await M.call("palm", { input, size: S }, [input.buffer]);
  const scale = Math.max(w, h);
  const padX = Math.floor(left / ratio), padY = Math.floor(top / ratio), cands = [];
  for (let i = 0; i < M.anchors.length; i++) {
    const score = 1 / (1 + Math.exp(-raw[i]));
    if (score < threshold) continue;
    const [ax, ay] = M.anchors[i], cx = reg[18 * i] / S + ax, cy = reg[18 * i + 1] / S + ay;
    const bw = reg[18 * i + 2] / S, bh = reg[18 * i + 3] / S;
    cands.push([(cx - bw / 2) * scale - padX, (cy - bh / 2) * scale - padY, bw * scale, bh * scale, score]);
  }
  cands.sort((a, b) => b[4] - a[4]);
  const kept = [];
  for (const b of cands) if (kept.every((k) => iou(k, b) < 0.3)) kept.push(b);
  return kept;
}

async function handOnFace(M, frame, f, H) {
  const [x, y, w, h] = f, fx0 = x - 0.1 * w, fy0 = y - 0.1 * h, fx1 = x + 1.1 * w, fy1 = y + 1.1 * h;
  const side = 2.2 * Math.max(w, h), cx = x + w / 2, cy = y + h / 2;
  const close = cropCanvas(frame, cx, cy, side, 384);
  const sources = [[frame, 1, 0, 0], [close.canvas, 1 / close.s, close.x0, close.y0]];
  for (const [src, k, ox, oy] of sources) {
    for (const [bx, by, bw, bh, score] of await palms(M, src, H.palm_score)) {
      const px0 = bx * k + ox, py0 = by * k + oy, px1 = px0 + bw * k, py1 = py0 + bh * k;
      const overlap = Math.max(0, Math.min(px1, fx1) - Math.max(px0, fx0)) * Math.max(0, Math.min(py1, fy1) - Math.max(py0, fy0));
      if (overlap >= H.min_overlap * (px1 - px0) * (py1 - py0)) return true;
    }
  }
  return false;
}

function highlights(frame) {   // L* of the brightest 5% of the frame (as face_models.highlights)
  const c = document.createElement("canvas"); c.width = 160; c.height = 120;
  const ctx = c.getContext("2d", { willReadFrequently: true }); ctx.drawImage(frame, 0, 0, 160, 120);
  const px = ctx.getImageData(0, 0, 160, 120).data, L = [];
  for (let i = 0; i < px.length; i += 4) L.push(srgbToLab(px[i], px[i + 1], px[i + 2])[0]);
  L.sort((a, b) => a - b);
  return L[Math.floor(0.95 * (L.length - 1))];
}

async function modelProblems(M, frame, f, S) {
  const P = await parseFace(M, frame, f);
  const codes = partsProblems(partsMeasures(P), S.parts);
  if (await handOnFace(M, frame, f, S.hands)) codes.push("hand");
  if (highlights(frame) < S.parts.min_highlights) codes.push("too_dark");
  return codes;
}

// Short hints for the live guide; other problems (e.g. a tilted head) use the server check's messages.
const LIVE_HINTS = {
  too_far: "Move closer — fit your face in the outline",
  too_close: "Move back — your whole face should fit inside the outline",
  off_centre: "Center your face in the outline",
  cut_off: "Center your face in the outline",
  turned: "Face the camera straight on",
  hand: "Move your hands away from your face",
  eye_hidden: "Keep both eyes open and uncovered",
  eye_covered: "Keep both eyes open and uncovered",
  forehead_covered: "Your forehead is covered — pull your hair back or remove your hat",
  blurry: "Hold still — the picture is blurry",
};

// Sharpness of the face as the photo check measures it: variance of the Laplacian of the face box in grey,
// resized to 256 px wide (cv2.Laplacian, 3x3 kernel 0 1 0 / 1 -4 1 / 0 1 0).
function sharpness(frame, f) {
  const x = Math.max(0, f[0]), y = Math.max(0, f[1]);
  const w = Math.min(frame.width, f[0] + f[2]) - x, h = Math.min(frame.height, f[1] + f[3]) - y;
  if (w < 2 || h < 2) return 0;
  const W = 256, H = Math.max(3, Math.round(256 * h / w));
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(frame, x, y, w, h, 0, 0, W, H);
  const px = ctx.getImageData(0, 0, W, H).data, g = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) g[i] = Math.round(0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]);
  let n = 0, sum = 0, sq = 0;
  for (let r = 1; r < H - 1; r++) for (let k = 1; k < W - 1; k++) {
    const i = r * W + k, v = g[i - W] + g[i + W] + g[i - 1] + g[i + 1] - 4 * g[i];
    n++; sum += v; sq += v * v;
  }
  return n ? sq / n - (sum / n) ** 2 : 0;
}

function judge(faces, frame, canon, S, parts) {
  if (faces.length === 0) return ["red", "No face detected — look straight at the camera with nothing covering your face", []];
  if (faces.length > 1) return ["red", "More than one face — only you should be in the frame", ["several_faces"]];
  const f = faces[0];
  const framing = framingProblems(f, frame.width, frame.height, S.framing);
  // Measure the face once it is placed in the outline (size and position OK). Something covering the
  // face can also shift the landmarks and look like a turned or tilted head, so it is reported first.
  const placed = framing.every((c) => c === "tilted" || c === "turned");
  let codes = framing;
  if (placed) {
    const m = faceVisibility(frame, f, canon);
    let vis;
    // while the trained models download (53 MB on a first visit) the rule-based checks below are used, so the
    // guide works within seconds; the server checks the taken photo with the trained models either way
    if (parts.models && parts.codes) {
      // trained-model checks (latest result, refreshed every ~0.6 s) plus the lighting measures
      if (performance.now() - parts.time > PARTS_FRESH_MS) return ["red", "", ["checking"]];
      vis = [...parts.codes];
      if (m.crushed > S.lighting.max_crushed && !vis.includes("too_dark")) vis.push("too_dark");
      else if (m.clipped > S.lighting.max_clipped && !vis.includes("too_dark")) vis.push("too_bright");
      if (m.cheek_light_diff > S.lighting.max_side_diff && !vis.includes("hand")) vis.push("uneven_light");
    } else {
      vis = visibilityProblems(m, S.visibility, S.lighting);   // rule-based fallback
    }
    codes = [...vis, ...framing];
    if (S.min_sharpness && sharpness(frame, f) < S.min_sharpness) codes.push("blurry");   // as the photo check
  }
  if (codes.length) return ["red", LIVE_HINTS[codes[0]] || S.messages[codes[0]], codes];
  return ["green", "Face detected — hold still and take the photo", []];
}

// The part of the video inside the guide, in video pixels: the whole stage (object-fit: cover), or the
// `.frame` box when there is one (the full-screen phone camera: the 3:4 area around the outline).
function visibleRegion(video, stage, box) {
  const vw = video.videoWidth, vh = video.videoHeight;
  const SW = stage && stage.clientWidth, SH = stage && stage.clientHeight;
  if (!SW || !SH) {   // not laid out: the centre 4:3 crop, as before
    const scale = Math.max(FRAME_W / vw, FRAME_H / vh);
    const w = FRAME_W / scale, h = FRAME_H / scale;
    return [(vw - w) / 2, (vh - h) / 2, w, h];
  }
  const scale = Math.max(SW / vw, SH / vh);
  const ox = (SW - vw * scale) / 2, oy = (SH - vh * scale) / 2;
  let bx = 0, by = 0, bw = SW, bh = SH;
  if (box) {
    const s = stage.getBoundingClientRect(), b = box.getBoundingClientRect();
    bx = b.left - s.left; by = b.top - s.top; bw = b.width; bh = b.height;
  }
  bx = SW - bx - bw;   // the video is shown mirrored
  const x = Math.max(0, (bx - ox) / scale), y = Math.max(0, (by - oy) / scale);
  return [x, y, Math.min(vw - x, bw / scale), Math.min(vh - y, bh / scale)];
}

// Size of the canvas a region is checked on: 640 px across a landscape region, 480 px across a portrait one.
function frameSize(region) {
  const [, , w, h] = region;
  const W = w >= h ? FRAME_W : FRAME_H;
  return [W, Math.round(W * h / w)];
}

// Start downloading the face detector and the face-part models before the camera opens (the page calls
// this when "Take a selfie" is chosen), so the live checks are ready sooner.
export function preload(data) {
  loadDetector(data.static_base);
  if (data.parts_models) loadPartsModels(data.static_base, data.parts_models);
}

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const root = parentElement.querySelector(".cam");
  const stage = parentElement.querySelector(".stage");
  const box = parentElement.querySelector(".frame");
  const video = parentElement.querySelector("video");
  const still = parentElement.querySelector(".still");
  const status = parentElement.querySelector(".status");
  const shoot = parentElement.querySelector(".shoot");
  const retake = parentElement.querySelector(".retake");
  let inst = instances.get(parentElement);
  if (!inst) { inst = { stream: null, timer: null, aligned: false, detector: null }; instances.set(parentElement, inst); }

  const setState = (cls, text) => {
    root.classList.remove("red", "green");
    if (cls) root.classList.add(cls);
    status.textContent = text;
  };

  const stopLoop = () => { if (inst.timer) { clearInterval(inst.timer); inst.timer = null; } };
  const stopCamera = () => {
    stopLoop();
    if (inst.stream) { inst.stream.getTracks().forEach((t) => t.stop()); inst.stream = null; }
  };

  const fallback = (why) => {
    stopLoop();
    inst.detector = null;
    console.warn("SkinIQ face guide off:", why);
    setState(null, "Face guide unavailable on this browser (" + why + "). Fit your face in the outline " +
      "and take the photo; it is checked after you take it.");
    shoot.disabled = false;
  };

  const startLoop = () => {
    stopLoop();
    const frame = document.createElement("canvas");
    frame.width = FRAME_W; frame.height = FRAME_H;
    const fctx = frame.getContext("2d", { willReadFrequently: true });
    const canon = document.createElement("canvas");
    canon.width = CW; canon.height = CH;
    let errors = 0, passes = 0;
    setState("red", "");   // no message until the first check (the pill is hidden while empty)
    let busy = false;
    // trained face-part and hand models: loaded in the background, run every PARTS_EVERY_MS
    const parts = { models: null, loading: !!data.parts_models, codes: null, time: 0, busy: false, last: 0 };
    if (data.parts_models) loadPartsModels(data.static_base, data.parts_models).then((M) => { parts.models = M; parts.loading = false; });
    const runParts = (faces) => {
      if (!parts.models || parts.busy || faces.length !== 1 || performance.now() - parts.last < PARTS_EVERY_MS) return;
      const snap = document.createElement("canvas");
      snap.width = frame.width; snap.height = frame.height;
      snap.getContext("2d").drawImage(frame, 0, 0);
      parts.busy = true; parts.last = performance.now();
      const t0 = performance.now();
      modelProblems(parts.models, snap, faces[0], data.settings)
        .then((codes) => {
          if (!parts.codes) console.info(`SkinIQ face-part check: ${Math.round(performance.now() - t0)} ms`);
          parts.codes = codes; parts.time = performance.now();
        })
        .catch((e) => { console.warn("SkinIQ face-part check failed:", e); })
        .finally(() => { parts.busy = false; });
    };
    inst.timer = setInterval(async () => {
      if (!inst.detector || busy) return;
      if (video.readyState < 2 || !video.videoWidth) {
        return;
      }
      const detect = inst.detector;
      busy = true;
      let verdict;
      try {
        const region = visibleRegion(video, stage, box);
        const [fw, fh] = frameSize(region);
        if (frame.width !== fw || frame.height !== fh) { frame.width = fw; frame.height = fh; }
        fctx.drawImage(video, ...region, 0, 0, fw, fh);  // unmirrored, as captured
        const faces = await detect(frame);
        // no face found: look again with room around the picture; a face found then is too close
        if (!faces.length && (await detect(frame, true)).length) verdict = ["red", LIVE_HINTS.too_close, ["too_close"]];
        else verdict = judge(faces, frame, canon, data.settings, parts);
        if (!verdict[2].length || verdict[2].every((c) => c === "checking" || !["too_far", "too_close", "off_centre", "cut_off", "several_faces"].includes(c))) runParts(faces);
        errors = 0;
      } catch (e) {
        errors += 1;
        console.warn("SkinIQ face check failed on a frame:", e);
        if (errors >= MAX_FRAME_ERRORS) fallback((e && e.message) || "detection error");
        return;
      } finally {
        busy = false;
      }
      if (inst.detector !== detect || !inst.timer || root.classList.contains("captured")) return;
      const [cls, text, codes] = verdict;
      inst.lastCodes = codes;
      passes = cls === "green" ? passes + 1 : 0;
      inst.aligned = passes >= PASS_FRAMES;
      setState(cls, text);
      shoot.disabled = !inst.aligned;   // the shutter turns on once the face has passed a few frames in a row
    }, 120);
  };

  const startCamera = async () => {
    root.classList.remove("captured");
    still.hidden = true; video.hidden = false; retake.hidden = true; shoot.hidden = false;
    shoot.disabled = true;
    setState(null, "Starting camera…");
    const detectorLoad = loadDetector(data.static_base);   // downloads while the camera starts
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setState("red", "Camera needs a secure page (https or localhost). Upload a photo instead.");
      return;
    }
    try {
      if (!inst.stream) {
        inst.stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false });
      }
      video.srcObject = inst.stream;
      await video.play();
    } catch (e) {
      setState("red", e && e.name === "NotAllowedError"
        ? "Camera access was blocked. Allow the camera for this site in your browser settings, or upload a photo."
        : "No camera found. Upload a photo instead.");
      return;
    }
    setState(null, "");
    inst.detector = await detectorLoad;
    if (!inst.stream) return;  // camera stopped (photo taken or page left) while loading
    if (inst.detector) startLoop();
    else fallback(detectorError || "the face detector could not load");
  };

  shoot.onclick = () => {
    if (shoot.disabled || video.readyState < 2) return;
    const [sx, sy, sw, sh] = visibleRegion(video, stage, box);   // exactly what the guide checked
    const c = document.createElement("canvas");
    c.width = Math.round(sw); c.height = Math.round(sh);
    const cx = c.getContext("2d");
    cx.translate(c.width, 0); cx.scale(-1, 1);   // saved as the mirror view the person saw
    cx.drawImage(video, sx, sy, sw, sh, 0, 0, c.width, c.height);
    const url = c.toDataURL("image/jpeg", 0.92);
    stopCamera();
    still.src = url; still.hidden = false; video.hidden = true;
    root.classList.add("captured");
    setState(null, "Photo taken");
    shoot.hidden = true; retake.hidden = false;
    setStateValue("photo", url);
  };

  retake.onclick = () => { setStateValue("photo", null); startCamera(); };

  if (data && data.photo) {
    stopCamera();
    still.src = data.photo; still.hidden = false; video.hidden = true;
    root.classList.add("captured");
    setState(null, "Photo taken");
    shoot.hidden = true; retake.hidden = false;
  } else if (!inst.stream) {
    startCamera();
  }

  return () => stopCamera();
}
