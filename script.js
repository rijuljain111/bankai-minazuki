import {
  FilesetResolver,
  HandLandmarker,
  ImageSegmenter,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

const video = document.getElementById("webcam");
const canvas = document.getElementById("glCanvas");
const gl =
  canvas.getContext("webgl2", { preserveDrawingBuffer: true, antialias: true }) ||
  canvas.getContext("webgl", { preserveDrawingBuffer: true, antialias: true });

const els = {
  startOverlay: document.getElementById("startOverlay"),
  startWebcamBtn: document.getElementById("startWebcamBtn"),
  demoModeBtn: document.getElementById("demoModeBtn"),
  uploadBtn: document.getElementById("uploadBtn"),
  mediaInput: document.getElementById("mediaInput"),
  startNote: document.getElementById("startNote"),
  statusLine: document.getElementById("statusLine"),
  gestureLine: document.getElementById("gestureLine"),
  fpsLine: document.getElementById("fpsLine"),
  portalLine: document.getElementById("portalLine"),
  triggerBtn: document.getElementById("triggerBtn"),
  resetBtn: document.getElementById("resetBtn"),
  sizeSlider: document.getElementById("sizeSlider"),
  threadsSlider: document.getElementById("threadsSlider"),
  flipBtn: document.getElementById("flipBtn"),
  recBtn: document.getElementById("recBtn"),
  recLabel: document.getElementById("recLabel"),
  hideBtn: document.getElementById("hideBtn"),
  toast: document.getElementById("toast"),
};

// ---------- SHADER 1: FULLSCREEN BACKDROP + CIRCULAR LOOM BASE + CRISP WHITE RING ----------
const BG_VERT_SRC = `
  attribute vec2 aPos;
  varying vec2 vUv;
  void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const BG_FRAG_SRC = `
  precision highp float;
  varying vec2 vUv;

  uniform sampler2D uVideo;
  uniform vec2 uRes;
  uniform vec2 uCenter;      // 0..1 screen coords (WebGL bottom-left origin)
  uniform float uRadius;     // normalized by height
  uniform float uActivated;  // 0 = normal webcam inside ring, 1 = blush loom canvas for string art
  uniform float uFlash;      // 0..1 solid opaque white trigger flash
  uniform float uMirror;
  uniform float uHasVideo;

  void main() {
    vec2 uv = vUv;
    vec2 vidUv = vec2(uMirror > 0.5 ? 1.0 - uv.x : uv.x, 1.0 - uv.y);

    vec3 baseCol;
    if (uHasVideo > 0.5) {
      baseCol = texture2D(uVideo, vidUv).rgb;
    } else {
      float bgGrad = smoothstep(1.15, 0.0, length(uv - vec2(0.5, 0.48)));
      baseCol = mix(vec3(0.055, 0.048, 0.052), vec3(0.18, 0.145, 0.135), bgGrad);
    }

    float aspect = uRes.x / max(uRes.y, 1.0);
    vec2 d = vec2((uv.x - uCenter.x) * aspect, uv.y - uCenter.y);
    float dist = length(d);

    float inside = smoothstep(uRadius + 0.0020, uRadius - 0.0018, dist);
    float ring = smoothstep(0.0040, 0.0012, abs(dist - uRadius));

    // Pale dusty-pink / warm blush loom canvas so crimson string-art chords pop cleanly
    vec3 loomBg = vec3(0.915, 0.785, 0.795);
    vec3 insideCol = mix(baseCol, loomBg, uActivated);
    insideCol *= mix(1.0, 0.96 + 0.04 * (1.0 - smoothstep(0.0, uRadius, dist)), uActivated);

    // Opaque white flash disc (matching TouchDesigner trigger frame)
    insideCol = mix(insideCol, vec3(0.99, 0.98, 0.98), uFlash);

    vec3 outCol = mix(baseCol, insideCol, inside);
    outCol = mix(outCol, vec3(1.0, 0.99, 0.99), ring * 0.98);

    gl_FragColor = vec4(outCol, 1.0);
  }
`;

// ---------- SHADER 2: TRUE PIN-TO-PIN CRIMSON STRING-ART CHORDS (GL_LINES) ----------
const LINE_VERT_SRC = `
  attribute vec2 aPos;
  attribute vec4 aColor;
  varying vec4 vColor;
  void main() {
    vColor = aColor;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const LINE_FRAG_SRC = `
  precision mediump float;
  varying vec4 vColor;
  void main() {
    gl_FragColor = vColor;
  }
`;

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s));
  }
  return s;
}

function makeProgram(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(p));
  }
  return p;
}

const bgProg = makeProgram(BG_VERT_SRC, BG_FRAG_SRC);
const lineProg = makeProgram(LINE_VERT_SRC, LINE_FRAG_SRC);

// Fullscreen quad buffer
const quadBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
const bgAPos = gl.getAttribLocation(bgProg, "aPos");

const bgU = {
  video: gl.getUniformLocation(bgProg, "uVideo"),
  res: gl.getUniformLocation(bgProg, "uRes"),
  center: gl.getUniformLocation(bgProg, "uCenter"),
  radius: gl.getUniformLocation(bgProg, "uRadius"),
  activated: gl.getUniformLocation(bgProg, "uActivated"),
  flash: gl.getUniformLocation(bgProg, "uFlash"),
  mirror: gl.getUniformLocation(bgProg, "uMirror"),
  hasVideo: gl.getUniformLocation(bgProg, "uHasVideo"),
};

// Dynamic line buffers (supports up to 4,500 real straight pin-to-pin threads)
const MAX_LINES = 4500;
const linePosData = new Float32Array(MAX_LINES * 4);   // 2 verts * (x, y)
const lineColData = new Float32Array(MAX_LINES * 8);   // 2 verts * (r, g, b, a)
const linePosBuf = gl.createBuffer();
const lineColBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, linePosBuf);
gl.bufferData(gl.ARRAY_BUFFER, linePosData.byteLength, gl.DYNAMIC_DRAW);
gl.bindBuffer(gl.ARRAY_BUFFER, lineColBuf);
gl.bufferData(gl.ARRAY_BUFFER, lineColData.byteLength, gl.DYNAMIC_DRAW);
const lineAPos = gl.getAttribLocation(lineProg, "aPos");
const lineACol = gl.getAttribLocation(lineProg, "aColor");

const videoTex = gl.createTexture();
gl.activeTexture(gl.TEXTURE0);
gl.bindTexture(gl.TEXTURE_2D, videoTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
gl.useProgram(bgProg);
gl.uniform1i(bgU.video, 0);

// ---------- REAL-TIME CIRCULAR STRING-ART SOLVER (PRECOMPUTED LOOM TABLE) ----------
const GRID = 108;         // 108x108 scoring grid for razor-sharp eyes, brows, nose & lips!
const N_PINS = 240;       // 240 pins around the rim eliminates edge sawtooth gaps
const MIN_GAP = 16;       // skip tiny adjacent rim chords so lines span cleanly
const CHORD_STRIDE = 2;   // compact Bresenham sampling (~35 pts/chord avg) for fast solving

const pinX = new Float32Array(N_PINS);
const pinY = new Float32Array(N_PINS);
const pinIX = new Int16Array(N_PINS);
const pinIY = new Int16Array(N_PINS);

for (let i = 0; i < N_PINS; i++) {
  const th = (i / N_PINS) * Math.PI * 2;
  const cx = Math.cos(th);
  const sy = Math.sin(th);
  pinX[i] = cx;
  pinY[i] = sy;
  pinIX[i] = Math.round((cx * 0.5 + 0.5) * (GRID - 1));
  pinIY[i] = Math.round((-sy * 0.5 + 0.5) * (GRID - 1));
}

// Flat compact chord pixel-index pool for pairs (a < b)
const pairOffset = new Int32Array(N_PINS * N_PINS).fill(-1);
const pairLength = new Uint8Array(N_PINS * N_PINS);
const pixelListTmp = [];

for (let a = 0; a < N_PINS; a++) {
  for (let b = a + 1; b < N_PINS; b++) {
    const gap = Math.min(b - a, N_PINS - (b - a));
    if (gap < MIN_GAP) continue;
    let x0 = pinIX[a], y0 = pinIY[a];
    const x1 = pinIX[b], y1 = pinIY[b];
    const dx = Math.abs(x1 - x0), dy = Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1;
    const sy = y0 < y1 ? 1 : -1;
    let err = dx - dy;
    let step = 0;
    const start = pixelListTmp.length;
    while (true) {
      if (step % CHORD_STRIDE === 0) {
        pixelListTmp.push(y0 * GRID + x0);
      }
      if (x0 === x1 && y0 === y1) break;
      const e2 = err * 2;
      if (e2 > -dy) { err -= dy; x0 += sx; }
      if (e2 < dx) { err += dx; y0 += sy; }
      step++;
    }
    const len = pixelListTmp.length - start;
    pairOffset[a * N_PINS + b] = start;
    pairOffset[b * N_PINS + a] = start;
    pairLength[a * N_PINS + b] = len;
    pairLength[b * N_PINS + a] = len;
  }
}
const chordPixels = new Uint16Array(pixelListTmp);

// Working buffers for greedy solver
const rawDark = new Float32Array(GRID * GRID);
const smoothDark = new Float32Array(GRID * GRID);
const blurTmp = new Float32Array(GRID * GRID);
const errBuf = new Float32Array(GRID * GRID);
const circleMask = new Float32Array(GRID * GRID);
const faceWeight = new Float32Array(GRID * GRID);
const usedStamp = new Int32Array(N_PINS * N_PINS);
const chosenPinsA = new Uint16Array(MAX_LINES);
const chosenPinsB = new Uint16Array(MAX_LINES);
let chosenCount = 0;
let solveId = 1;
let hasSmoothedInit = false;

// Precompute circular mask & strong central face-priority weights so facial features resolve sharply
for (let y = 0; y < GRID; y++) {
  const ny = 1 - ((y + 0.5) / GRID) * 2;
  for (let x = 0; x < GRID; x++) {
    const nx = ((x + 0.5) / GRID) * 2 - 1;
    const r = Math.hypot(nx, ny);
    const idx = y * GRID + x;
    circleMask[idx] = r <= 1.0 ? 1.0 : 0.0;
    const fr = Math.hypot(nx * 1.25, (ny - 0.08) * 1.05);
    faceWeight[idx] = 0.88 + 0.82 * Math.max(0, 1.0 - fr / 0.62);
  }
}

// Offscreen canvas to crop & sample the exact screen-space circle from webcam / video / image
const sampleCanvas = document.createElement("canvas");
sampleCanvas.width = GRID;
sampleCanvas.height = GRID;
const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });

// High-detail procedural shaded portrait for Demo Mode (No Camera)
const demoDark = new Float32Array(GRID * GRID);
const demoMask = new Float32Array(GRID * GRID);
(function buildDemoPortrait() {
  for (let y = 0; y < GRID; y++) {
    const ny = 1 - ((y + 0.5) / GRID) * 2; // +1 top .. -1 bottom
    for (let x = 0; x < GRID; x++) {
      const nx = ((x + 0.5) / GRID) * 2 - 1;
      const idx = y * GRID + x;

      // Subtle bright background wall (low darkness = sparse open red threads with pale pink gaps!)
      let lum = 0.88 - 0.06 * Math.hypot(nx, ny * 0.85);
      let msk = 0.0;

      // Dark shoulders & jacket (capped slightly so they don't starve chords from the eyes/nose/lips!)
      const sp = Math.hypot(nx * 0.90, (ny + 0.90) * 1.16);
      const shoulders = clamp01((0.90 - sp) / 0.14);
      const lapel = clamp01(1.0 - Math.abs(Math.abs(nx) - (0.14 + (-0.36 - ny) * 0.25)) / 0.045) *
                    clamp01((-0.34 - ny) / 0.08);
      if (shoulders > 0) {
        lum = mix(lum, 0.20 + 0.16 * lapel + 0.06 * Math.max(0, 1 - Math.abs(nx) * 1.6), shoulders);
        msk = Math.max(msk, shoulders);
      }

      // Neck & collar shadow
      const neck = clamp01((0.18 - Math.abs(nx)) / 0.04) *
                   clamp01((ny + 0.52) / 0.12) *
                   clamp01((-0.18 - ny) / 0.14);
      if (neck > 0) {
        const neckShade = 0.36 - 0.20 * Math.exp(-((nx / 0.14) ** 2 + ((ny + 0.26) / 0.09) ** 2));
        lum = mix(lum, neckShade, neck);
        msk = Math.max(msk, neck);
      }

      // Hair crown & side volume
      const hairD = Math.hypot(nx * 1.38, (ny - 0.28) * 1.08);
      const hair = clamp01((0.52 - hairD) / 0.07) * clamp01((ny + 0.02) / 0.15);
      if (hair > 0) {
        lum = mix(lum, 0.06, hair);
        msk = Math.max(msk, hair);
      }

      // Sculpted face oval with sharper facial landmarks for string-art contrast
      const headD = Math.hypot(nx * 1.56, (ny - 0.10) * 1.04);
      const face = clamp01((0.48 - headD) / 0.05);
      if (face > 0) {
        let f = 0.64;
        // Highlights: forehead, nose bridge, cheeks, chin
        f += 0.26 * gauss(nx, ny, 0.0, 0.28, 0.16, 0.09);
        f += 0.32 * gauss(nx, ny, 0.0, 0.06, 0.048, 0.13);
        f += 0.24 * gauss(nx, ny, -0.14, 0.03, 0.10, 0.09);
        f += 0.24 * gauss(nx, ny, 0.14, 0.03, 0.10, 0.09);
        f += 0.22 * gauss(nx, ny, 0.0, -0.20, 0.09, 0.06);
        // Deep high-contrast eyes, irises, brows, nose shadow & lips
        f -= 0.56 * gauss(nx, ny, -0.115, 0.135, 0.066, 0.032);
        f -= 0.56 * gauss(nx, ny, 0.115, 0.135, 0.066, 0.032);
        f -= 0.44 * gauss(nx, ny, -0.118, 0.208, 0.088, 0.019);
        f -= 0.44 * gauss(nx, ny, 0.118, 0.208, 0.088, 0.019);
        f -= 0.42 * gauss(nx, ny, 0.0, -0.065, 0.065, 0.020);
        f -= 0.48 * gauss(nx, ny, 0.0, -0.138, 0.090, 0.020);
        // Crisp jawline & hair fringe
        f *= 0.42 + 0.58 * clamp01((0.48 - headD) / 0.28);
        const bangs = clamp01((ny - 0.29 + 0.035 * Math.sin(nx * 24.0) + 0.018 * Math.cos(nx * 50.0)) / 0.07);
        f = mix(clamp01(f), 0.07, bangs * 0.92);
        lum = mix(lum, f, face);
        msk = Math.max(msk, face);
      }

      demoDark[idx] = clamp01(1.0 - lum);
      demoMask[idx] = msk;
    }
  }
})();

function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
function mix(a, b, t) { return a + (b - a) * t; }
function gauss(x, y, cx, cy, sx, sy) {
  const dx = (x - cx) / sx;
  const dy = (y - cy) / sy;
  return Math.exp(-(dx * dx + dy * dy));
}

// Compute darkness map from the exact screen-space circular crop of the live video / image
let segMaskBuf = null;
let segMaskW = 0;
let segMaskH = 0;

function sampleCircleFromMedia(source, srcW, srcH) {
  const aspect = canvas.width / Math.max(canvas.height, 1);
  const cx = currentCenter[0];
  const cy = currentCenter[1];
  const r = currentRadius;

  // Screen UV box surrounding the circle (WebGL origin bottom-left -> top-down video UV)
  const u0 = cx - r / aspect;
  const u1 = cx + r / aspect;
  const vTop = 1.0 - (cy + r);     // top-down video v
  const vBot = 1.0 - (cy - r);

  sampleCtx.fillStyle = "#f2f2f2";
  sampleCtx.fillRect(0, 0, GRID, GRID);
  sampleCtx.save();
  if (mirror && mode === "webcam") {
    sampleCtx.translate(GRID, 0);
    sampleCtx.scale(-1, 1);
    const su = (1.0 - u1) * srcW;
    const sw = (u1 - u0) * srcW;
    const sv = vTop * srcH;
    const sh = (vBot - vTop) * srcH;
    sampleCtx.drawImage(source, su, sv, sw, sh, 0, 0, GRID, GRID);
  } else {
    const su = u0 * srcW;
    const sw = (u1 - u0) * srcW;
    const sv = vTop * srcH;
    const sh = (vBot - vTop) * srcH;
    sampleCtx.drawImage(source, su, sv, sw, sh, 0, 0, GRID, GRID);
  }
  sampleCtx.restore();

  const imgData = sampleCtx.getImageData(0, 0, GRID, GRID).data;
  for (let y = 0; y < GRID; y++) {
    for (let x = 0; x < GRID; x++) {
      const idx = y * GRID + x;
      const p = idx * 4;
      const lum = (imgData[p] * 0.299 + imgData[p + 1] * 0.587 + imgData[p + 2] * 0.114) / 255;

      // Convert luminance to crisp darkness while gently brightening background wall via MediaPipe mask
      let mVal = 0.5;
      if (segMaskBuf && segMaskW > 0) {
        const u = u0 + ((x + 0.5) / GRID) * (u1 - u0);
        const v = vTop + ((y + 0.5) / GRID) * (vBot - vTop);
        const sx = Math.max(0, Math.min(segMaskW - 1, Math.round((mirror && mode === "webcam" ? 1 - u : u) * (segMaskW - 1))));
        const sy = Math.max(0, Math.min(segMaskH - 1, Math.round(v * (segMaskH - 1))));
        mVal = segMaskBuf[sy * segMaskW + sx];
      }

      // Gently push wall lighter so pale-pink thread gaps match the Reel, while preserving face shading!
      const wallLift = segMaskBuf ? (1.0 - mVal) * 0.18 : 0.0;
      const adjLum = clamp01(Math.pow(clamp01(lum + wallLift), 0.92));
      rawDark[idx] = clamp01(1.0 - adjLum);
    }
  }
}

// Fast local contrast / unsharp mask on darkness map so eyes, eyebrows, nose, lips & hair pop in string art
function prepareErrorBuffer(sourceDark) {
  const alphaT = hasSmoothedInit ? 0.45 : 1.0;
  for (let i = 0; i < GRID * GRID; i++) {
    smoothDark[i] += (sourceDark[i] - smoothDark[i]) * alphaT;
  }
  hasSmoothedInit = true;

  // Quick 3x3 box blur for crisp local edge enhancement
  for (let y = 1; y < GRID - 1; y++) {
    const row = y * GRID;
    for (let x = 1; x < GRID - 1; x++) {
      const i = row + x;
      blurTmp[i] =
        (smoothDark[i - GRID - 1] + smoothDark[i - GRID] + smoothDark[i - GRID + 1] +
         smoothDark[i - 1] + smoothDark[i] + smoothDark[i + 1] +
         smoothDark[i + GRID - 1] + smoothDark[i + GRID] + smoothDark[i + GRID + 1]) / 9;
    }
  }

  // Remap so bright walls stay light (open pale-pink gaps!) and facial features/hair pull dark chords cleanly
  for (let i = 0; i < GRID * GRID; i++) {
    if (circleMask[i] < 0.5) {
      errBuf[i] = 0;
      continue;
    }
    const base = smoothDark[i];
    const detail = base - blurTmp[i];
    let v = base + detail * 1.45;
    v = (v - 0.08) * 1.24;
    v = clamp01(v) * faceWeight[i];
    errBuf[i] = v;
  }
}

// Classic Petros Vrellis / Radon greedy circular string-art solver!
function solveStringArt(targetLines) {
  const maxL = Math.min(MAX_LINES, Math.max(400, Math.round(targetLines)));
  solveId++;
  const subtractAmt = Math.max(0.075, Math.min(0.22, 390 / maxL));

  let currPin = 0;
  chosenCount = 0;

  // Candidate stride 3 on live webcam keeps solve snappy while full stride 1 gives gallery-grade static detail
  const isLive = mode === "webcam" || mode === "video";
  const candStride = isLive ? 3 : 1;

  for (let step = 0; step < maxL; step++) {
    let bestPin = -1;
    let bestScore = 0.002;
    const baseRow = currPin * N_PINS;
    const offset = isLive ? (step % 3) : 0;

    for (let next = offset; next < N_PINS; next += candStride) {
      if (next === currPin) continue;
      const pIdx = baseRow + next;
      const off = pairOffset[pIdx];
      if (off < 0 || usedStamp[pIdx] === solveId) continue;

      const len = pairLength[pIdx];
      let sum = 0.0;
      const end = off + len;
      for (let k = off; k < end; k++) {
        sum += errBuf[chordPixels[k]];
      }
      const score = sum / len;
      if (score > bestScore) {
        bestScore = score;
        bestPin = next;
      }
    }

    if (bestPin < 0) {
      currPin = (currPin + 37) % N_PINS;
      continue;
    }

    const chosenIdx = baseRow + bestPin;
    const revIdx = bestPin * N_PINS + currPin;
    usedStamp[chosenIdx] = solveId;
    usedStamp[revIdx] = solveId;

    const off = pairOffset[chosenIdx];
    const len = pairLength[chosenIdx];
    const end = off + len;
    for (let k = off; k < end; k++) {
      const pix = chordPixels[k];
      const nv = errBuf[pix] - subtractAmt;
      errBuf[pix] = nv > 0 ? nv : 0;
    }

    chosenPinsA[chosenCount] = currPin;
    chosenPinsB[chosenCount] = bestPin;
    chosenCount++;
    currPin = bestPin;
  }
  needsRender = true;
}

// ---------- STATE ----------
let handLandmarker = null;
let imageSegmenter = null;
let mode = "none"; // "none" | "demo" | "webcam" | "video" | "image"
let staticImg = null;
let webcamStream = null;
let mirror = true;
let lastVideoTime = -1;
let lastTs = 0;

let targetRadius = 0.0;
let currentRadius = 0.0;
let targetCenter = [0.5, 0.48];
let currentCenter = [0.5, 0.48];
let activated = 0.0;
let targetActivated = 0.0;
let flash = 0.0;
let weaveProgress = 1.0; // progressive 0 -> 1 thread-weaving intro right after Bankai flash
let needsStaticSolve = false;
let needsRender = true; // dirty flag so settled static frames keep 60 FPS with zero wasted redraws

let frameCount = 0;
let lastFpsTick = performance.now();
let mediaRecorder = null;
let recordedChunks = [];
let toastTimer = null;

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
  needsRender = true;
}

function triggerBankai() {
  flash = 1.0;
  targetActivated = 1.0;
  targetRadius = parseFloat(els.sizeSlider.value);
  targetCenter = [0.5, 0.48];
  weaveProgress = 0.08;
  needsStaticSolve = true;
  needsRender = true;
  els.portalLine.textContent = "PORTAL: MINAZUKI ACTIVE";
  els.statusLine.textContent = "STATE: BANKAI UNLEASHED";
}

function resetPortal() {
  targetActivated = 0.0;
  flash = 0.0;
  weaveProgress = 0.0;
  needsRender = true;
  if (mode === "demo") {
    targetRadius = 0.14;
    els.portalLine.textContent = "PORTAL: STANDBY RING";
    els.statusLine.textContent = "STATE: DEMO PREVIEW";
  } else {
    targetRadius = 0.0;
    els.portalLine.textContent = "PORTAL: IDLE";
    els.statusLine.textContent = "STATE: TRACKING";
  }
}

async function initModels(runningMode = "VIDEO") {
  if (handLandmarker && imageSegmenter) {
    await handLandmarker.setOptions({ runningMode });
    await imageSegmenter.setOptions({ runningMode });
    return;
  }

  els.statusLine.textContent = "STATE: LOADING MEDIAPIPE…";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
  );

  try {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode,
      numHands: 2,
    });
  } catch {
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "CPU",
      },
      runningMode,
      numHands: 2,
    });
  }

  try {
    imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
        delegate: "GPU",
      },
      runningMode,
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  } catch {
    imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
        delegate: "CPU",
      },
      runningMode,
      outputCategoryMask: false,
      outputConfidenceMasks: true,
    });
  }

  els.statusLine.textContent = "STATE: TRACKING READY";
}

function isHandOpen(lms) {
  const wrist = lms[0];
  const pairs = [[8, 6], [12, 10], [16, 14], [20, 18]];
  let open = 0;
  for (const [tip, pip] of pairs) {
    const dt = Math.hypot(lms[tip].x - wrist.x, lms[tip].y - wrist.y);
    const dp = Math.hypot(lms[pip].x - wrist.x, lms[pip].y - wrist.y);
    if (dt > dp * 1.12) open++;
  }
  return open >= 4;
}

function storeSegMask(res) {
  const conf = res?.confidenceMasks?.[0];
  if (!conf) return;
  segMaskW = conf.width;
  segMaskH = conf.height;
  segMaskBuf = conf.getAsFloat32Array().slice();
}

function processHandGestures(handRes) {
  const hands = handRes?.landmarks || [];
  if (hands.length === 1 && targetActivated < 0.5) {
    const thumb = hands[0][4];
    const index = hands[0][8];
    const cx = mirror ? 1 - (thumb.x + index.x) * 0.5 : (thumb.x + index.x) * 0.5;
    const cy = 1 - (thumb.y + index.y) * 0.5;
    const pinch = Math.hypot(thumb.x - index.x, thumb.y - index.y);
    targetCenter = [cx, cy];
    targetRadius = Math.max(0.06, Math.min(0.26, pinch * 1.4));
    els.gestureLine.textContent = "PINCH DETECTED — SPREAD BOTH HANDS";
    els.portalLine.textContent = "PORTAL: RING OPEN";
  } else if (hands.length >= 2) {
    const h0 = hands[0][9];
    const h1 = hands[1][9];
    const mx = mirror ? 1 - (h0.x + h1.x) * 0.5 : (h0.x + h1.x) * 0.5;
    const my = 1 - (h0.y + h1.y) * 0.5;
    const span = Math.hypot(h0.x - h1.x, h0.y - h1.y);
    if (targetActivated < 0.5) {
      targetCenter = [mx, my];
      targetRadius = Math.max(0.14, Math.min(0.62, span * 0.78));
      els.gestureLine.textContent = "EXPANDING — OPEN BOTH PALMS TO UNLEASH";
      els.portalLine.textContent = "PORTAL: EXPANDING";
    }
    if (isHandOpen(hands[0]) && isHandOpen(hands[1]) && targetActivated < 0.5) {
      triggerBankai();
    }
  }
}

async function startWebcam() {
  try {
    els.startWebcamBtn.disabled = true;
    await initModels("VIDEO");
    if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    webcamStream = stream;
    staticImg = null;
    segMaskBuf = null;
    hasSmoothedInit = false;
    video.src = "";
    video.srcObject = stream;
    await video.play();
    mode = "webcam";
    lastVideoTime = -1;
    els.startOverlay.classList.add("hidden");
  } catch (err) {
    els.startNote.textContent = "Error: " + err.message;
  } finally {
    els.startWebcamBtn.disabled = false;
  }
}

function startDemo() {
  mode = "demo";
  segMaskBuf = null;
  hasSmoothedInit = false;
  els.startOverlay.classList.add("hidden");
  triggerBankai();
}

async function handleMediaFile(file) {
  if (!file) return;
  if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
  try {
    if (file.type.startsWith("video/")) {
      await initModels("VIDEO");
      staticImg = null;
      segMaskBuf = null;
      hasSmoothedInit = false;
      video.srcObject = null;
      video.src = URL.createObjectURL(file);
      video.loop = true;
      await video.play();
      mode = "video";
      lastVideoTime = -1;
      els.startOverlay.classList.add("hidden");
    } else if (file.type.startsWith("image/")) {
      await initModels("IMAGE");
      const img = new Image();
      img.onload = () => {
        staticImg = img;
        mode = "image";
        hasSmoothedInit = false;
        segMaskBuf = null;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, videoTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        try {
          storeSegMask(imageSegmenter.segment(img));
        } catch (e) { console.warn(e); }
        els.startOverlay.classList.add("hidden");
        triggerBankai();
      };
      img.src = URL.createObjectURL(file);
    }
  } catch (err) {
    els.startNote.textContent = "Error: " + err.message;
  }
}

function uploadAndDrawLines() {
  if (chosenCount <= 0 || activated < 0.02 || flash > 0.85) return;

  const drawCount = Math.max(1, Math.min(chosenCount, Math.floor(chosenCount * weaveProgress)));
  const aspect = canvas.width / Math.max(canvas.height, 1);
  const cx = currentCenter[0];
  const cy = currentCenter[1];
  const r = currentRadius;

  // Dynamic alpha calibrated so single stray lines on the blush wall stay razor-clear
  // while overlapping intersections darken all the way to coagulated dark blood-maroon!
  const baseAlpha = Math.max(0.14, Math.min(0.30, 560 / Math.max(chosenCount, 800)));
  const fade = activated * (1.0 - flash * 0.92);

  for (let i = 0; i < drawCount; i++) {
    const a = chosenPinsA[i];
    const b = chosenPinsB[i];
    const pOff = i * 4;
    // Place endpoints 1.001x right underneath the crisp white circular outline
    const rp = r * 1.001;
    linePosData[pOff] = (cx + (pinX[a] * rp) / aspect) * 2 - 1;
    linePosData[pOff + 1] = (cy + pinY[a] * rp) * 2 - 1;
    linePosData[pOff + 2] = (cx + (pinX[b] * rp) / aspect) * 2 - 1;
    linePosData[pOff + 3] = (cy + pinY[b] * rp) * 2 - 1;

    // Deep coagulated maroon for structural shadow chords; vivid crimson for detail strands
    const t = i / Math.max(chosenCount, 1);
    const cr = 0.40 + 0.24 * t;
    const cg = 0.008 + 0.020 * t;
    const cb = 0.024 + 0.030 * t;
    const ca = baseAlpha * (1.10 - 0.14 * t) * fade;

    const cOff = i * 8;
    lineColData[cOff] = cr; lineColData[cOff + 1] = cg; lineColData[cOff + 2] = cb; lineColData[cOff + 3] = ca;
    lineColData[cOff + 4] = cr; lineColData[cOff + 5] = cg; lineColData[cOff + 6] = cb; lineColData[cOff + 7] = ca;
  }

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.useProgram(lineProg);

  gl.bindBuffer(gl.ARRAY_BUFFER, linePosBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, linePosData.subarray(0, drawCount * 4));
  gl.enableVertexAttribArray(lineAPos);
  gl.vertexAttribPointer(lineAPos, 2, gl.FLOAT, false, 0, 0);

  gl.bindBuffer(gl.ARRAY_BUFFER, lineColBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, lineColData.subarray(0, drawCount * 8));
  gl.enableVertexAttribArray(lineACol);
  gl.vertexAttribPointer(lineACol, 4, gl.FLOAT, false, 0, 0);

  gl.drawArrays(gl.LINES, 0, drawCount * 2);
  gl.disable(gl.BLEND);
}

function loop(now) {
  requestAnimationFrame(loop);
  frameCount++;
  if (now - lastFpsTick >= 500) {
    const fps = Math.round((frameCount * 1000) / (now - lastFpsTick));
    frameCount = 0;
    lastFpsTick = now;
    els.fpsLine.textContent = `FPS: ${fps}`;
  }

  const desiredLines = parseInt(els.threadsSlider.value, 10);

  if ((mode === "webcam" || mode === "video") && video.readyState >= 2 && video.videoWidth > 0) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, videoTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    needsRender = true;

    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const ts = Math.max(lastTs + 1, Math.round(now));
      lastTs = ts;
      if (handLandmarker) {
        try { processHandGestures(handLandmarker.detectForVideo(video, ts)); } catch (e) { console.warn(e); }
      }
      if (imageSegmenter) {
        try { storeSegMask(imageSegmenter.segmentForVideo(video, ts)); } catch (e) { console.warn(e); }
      }
      if (targetActivated > 0.5 && currentRadius > 0.05) {
        sampleCircleFromMedia(video, video.videoWidth, video.videoHeight);
        prepareErrorBuffer(rawDark);
        solveStringArt(desiredLines);
      }
    }
  } else if (mode === "image" && staticImg && needsStaticSolve && targetActivated > 0.5 && currentRadius > 0.05) {
    sampleCircleFromMedia(staticImg, staticImg.naturalWidth, staticImg.naturalHeight);
    prepareErrorBuffer(rawDark);
    solveStringArt(desiredLines);
    needsStaticSolve = false;
  } else if (mode === "demo" && needsStaticSolve && targetActivated > 0.5) {
    prepareErrorBuffer(demoDark);
    solveStringArt(desiredLines);
    needsStaticSolve = false;
  }

  const dr = targetRadius - currentRadius;
  const dx = targetCenter[0] - currentCenter[0];
  const dy = targetCenter[1] - currentCenter[1];
  const da = targetActivated - activated;
  if (Math.abs(dr) > 0.0005 || Math.abs(dx) > 0.0005 || Math.abs(dy) > 0.0005 || Math.abs(da) > 0.001 || flash > 0.002) {
    currentRadius = Math.abs(dr) > 0.0005 ? currentRadius + dr * 0.16 : targetRadius;
    currentCenter[0] = Math.abs(dx) > 0.0005 ? currentCenter[0] + dx * 0.16 : targetCenter[0];
    currentCenter[1] = Math.abs(dy) > 0.0005 ? currentCenter[1] + dy * 0.16 : targetCenter[1];
    activated = Math.abs(da) > 0.001 ? activated + da * 0.14 : targetActivated;
    flash = flash > 0.002 ? flash * 0.84 : 0.0;
    needsRender = true;
  }
  if (targetActivated > 0.5 && weaveProgress < 1.0) {
    weaveProgress = Math.min(1.0, weaveProgress + 0.075);
    needsRender = true;
  }

  if (!needsRender) return;
  needsRender = false;

  // Pass 1: Backdrop webcam + pale blush loom inside circle + crisp white border
  gl.useProgram(bgProg);
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.enableVertexAttribArray(bgAPos);
  gl.vertexAttribPointer(bgAPos, 2, gl.FLOAT, false, 0, 0);
  gl.uniform2f(bgU.res, canvas.width, canvas.height);
  gl.uniform2f(bgU.center, currentCenter[0], currentCenter[1]);
  gl.uniform1f(bgU.radius, currentRadius);
  gl.uniform1f(bgU.activated, activated);
  gl.uniform1f(bgU.flash, flash);
  gl.uniform1f(bgU.mirror, mirror && mode === "webcam" ? 1.0 : 0.0);
  gl.uniform1f(bgU.hasVideo, mode === "webcam" || mode === "video" || mode === "image" ? 1.0 : 0.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // Pass 2: True real-time pin-to-pin straight crimson string-art chords!
  uploadAndDrawLines();
}

function toggleRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  const stream = canvas.captureStream(30);
  recordedChunks = [];
  mediaRecorder = new MediaRecorder(stream, { mimeType: "video/webm" });
  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
  mediaRecorder.onstop = () => {
    const blob = new Blob(recordedChunks, { type: "video/webm" });
    const link = document.createElement("a");
    link.download = "bankai-minazuki.webm";
    link.href = URL.createObjectURL(blob);
    link.click();
    els.recBtn.classList.remove("recording");
    els.recLabel.textContent = "REC";
  };
  mediaRecorder.start();
  els.recBtn.classList.add("recording");
  els.recLabel.textContent = "STOP";
}

function toggleHideUI(force) {
  const hide = typeof force === "boolean" ? force : !document.body.classList.contains("ui-hidden");
  document.body.classList.toggle("ui-hidden", hide);
  if (hide) {
    els.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 2600);
  } else {
    els.toast.classList.add("hidden");
  }
}

window.addEventListener("resize", resizeCanvas);
els.startWebcamBtn.addEventListener("click", startWebcam);
els.demoModeBtn.addEventListener("click", startDemo);
els.uploadBtn.addEventListener("click", () => els.mediaInput.click());
els.mediaInput.addEventListener("change", (e) => handleMediaFile(e.target.files?.[0]));
els.triggerBtn.addEventListener("click", triggerBankai);
els.resetBtn.addEventListener("click", resetPortal);
els.sizeSlider.addEventListener("input", () => {
  if (targetActivated > 0.5) {
    targetRadius = parseFloat(els.sizeSlider.value);
    needsRender = true;
    if (mode === "image") needsStaticSolve = true;
  }
});
els.threadsSlider.addEventListener("input", () => {
  if (targetActivated > 0.5 && (mode === "demo" || mode === "image")) {
    needsStaticSolve = true;
    needsRender = true;
  }
});
els.flipBtn.addEventListener("click", () => {
  mirror = !mirror;
  needsRender = true;
  if (mode === "image") needsStaticSolve = true;
});
els.recBtn.addEventListener("click", toggleRecording);
els.hideBtn.addEventListener("click", () => toggleHideUI());

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); triggerBankai(); }
  else if (e.key === "r" || e.key === "R") resetPortal();
  else if (e.key === "h" || e.key === "H") toggleHideUI();
  else if (e.key === "Escape") toggleHideUI(false);
});

resizeCanvas();
requestAnimationFrame(loop);
