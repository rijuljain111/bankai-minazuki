import {
  FilesetResolver,
  HandLandmarker,
  ImageSegmenter,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

const video = document.getElementById("webcam");
const canvas = document.getElementById("glCanvas");
const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true }) || canvas.getContext("webgl", { preserveDrawingBuffer: true });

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
  flowSlider: document.getElementById("flowSlider"),
  flipBtn: document.getElementById("flipBtn"),
  recBtn: document.getElementById("recBtn"),
  recLabel: document.getElementById("recLabel"),
  hideBtn: document.getElementById("hideBtn"),
  toast: document.getElementById("toast"),
};

// ---------- WEBGL MINAZUKI FLUID SHADER ----------
const VERT_SRC = `
  attribute vec2 aPos;
  varying vec2 vUv;
  void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const FRAG_SRC = `
  precision highp float;
  varying vec2 vUv;

  uniform sampler2D uVideo;
  uniform sampler2D uMask;
  uniform vec2 uRes;
  uniform vec2 uCenter;      // 0..1 screen coords
  uniform float uRadius;     // normalized by min(res.x, res.y)
  uniform float uTime;
  uniform float uActivated;  // 0 = empty white ring, 1 = crimson fibrous fluid portal
  uniform float uFlash;      // 0..1 solid cream flash rimmed in crimson
  uniform float uFlow;
  uniform float uMirror;
  uniform float uHasVideo;
  uniform float uHasMask;
  uniform float uDemoSilhouette;

  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
      mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 5; i++) {
      v += a * noise(p);
      p = rot * p * 2.04 + vec2(1.7, 9.2);
      a *= 0.5;
    }
    return v;
  }

  float luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
  }

  // Realistic shaded bust portrait for No-Camera preview mode
  // Returns x = portrait luminance (bright wall, dark hair/jacket, 3D shaded face), y = person mask
  vec2 demoPortrait(vec2 uv) {
    vec2 q = uv - vec2(0.5, 0.44);

    // Bright backlit wall behind the subject
    float wall = 0.80 + 0.09 * smoothstep(-0.38, 0.45, q.y) - 0.10 * length(q * vec2(1.05, 0.9));

    // Hair volume around top & temples (natural silhouette rather than wide dome)
    vec2 hp = vec2(q.x * 1.48, (q.y - 0.068) * 1.15);
    float hair = smoothstep(0.145, 0.112, length(hp)) * smoothstep(-0.04, 0.04, q.y);

    // Head oval
    vec2 fp = vec2(q.x * 1.62, (q.y - 0.025) * 1.05);
    float headDist = length(fp);
    float face = smoothstep(0.125, 0.105, headDist);

    // Soft 3D facial planes (forehead, nose bridge, cheeks, chin, eye sockets, brows, nostrils, lips)
    float shade = 0.56;
    vec2 e;
    e = (q - vec2(0.0, 0.072)) / vec2(0.048, 0.028);
    shade += 0.22 * exp(-dot(e, e)); // forehead
    e = (q - vec2(0.0, 0.012)) / vec2(0.011, 0.036);
    shade += 0.28 * exp(-dot(e, e)); // nose bridge
    e = (q - vec2(-0.035, 0.006)) / vec2(0.027, 0.023);
    shade += 0.18 * exp(-dot(e, e)); // left cheek
    e = (q - vec2(0.035, 0.006)) / vec2(0.027, 0.023);
    shade += 0.18 * exp(-dot(e, e)); // right cheek
    e = (q - vec2(0.0, -0.056)) / vec2(0.023, 0.016);
    shade += 0.15 * exp(-dot(e, e)); // chin

    // Eye sockets & irises
    e = (q - vec2(-0.029, 0.035)) / vec2(0.019, 0.010);
    shade -= 0.36 * exp(-dot(e, e));
    e = (q - vec2(0.029, 0.035)) / vec2(0.019, 0.010);
    shade -= 0.36 * exp(-dot(e, e));
    // Eyebrows
    e = (q - vec2(-0.030, 0.054)) / vec2(0.023, 0.005);
    shade -= 0.26 * exp(-dot(e, e));
    e = (q - vec2(0.030, 0.054)) / vec2(0.023, 0.005);
    shade -= 0.26 * exp(-dot(e, e));
    // Nose base & lips
    e = (q - vec2(0.0, -0.018)) / vec2(0.016, 0.006);
    shade -= 0.24 * exp(-dot(e, e));
    e = (q - vec2(0.0, -0.039)) / vec2(0.021, 0.0055);
    shade -= 0.28 * exp(-dot(e, e));

    // Jaw contour shading + textured hair fringe
    shade *= smoothstep(0.140, 0.038, headDist) * 0.56 + 0.44;
    float bangs = smoothstep(0.068, 0.105, q.y + 0.014 * sin(q.x * 64.0) + 0.007 * cos(q.x * 130.0));
    float faceLit = mix(clamp(shade, 0.08, 0.90), 0.14, bangs * 0.85);

    // Neck & hoodie collar
    float neck = smoothstep(0.050, 0.038, abs(q.x)) * smoothstep(-0.18, -0.10, q.y) * smoothstep(-0.035, -0.085, q.y);
    e = (q - vec2(0.0, -0.10)) / vec2(0.038, 0.018);
    float neckLit = 0.30 - 0.14 * exp(-dot(e, e));

    // Dark jacket shoulders with soft lapel highlight
    vec2 sp = vec2(q.x * 0.92, (q.y + 0.34) * 1.18);
    float shoulders = smoothstep(0.31, 0.23, length(sp));
    float lapel = smoothstep(0.020, 0.004, abs(abs(q.x) - (0.045 + (-0.11 - q.y) * 0.28))) * smoothstep(-0.36, -0.11, q.y);
    float jacketLit = 0.14 + 0.08 * smoothstep(0.28, 0.0, abs(q.x)) + 0.14 * lapel;

    float lum = wall;
    float msk = 0.0;
    lum = mix(lum, jacketLit, shoulders); msk = max(msk, shoulders);
    lum = mix(lum, neckLit, neck); msk = max(msk, neck);
    lum = mix(lum, 0.15, hair); msk = max(msk, hair);
    lum = mix(lum, faceLit, face); msk = max(msk, face);

    return vec2(clamp(lum, 0.04, 0.96), clamp(msk, 0.0, 1.0));
  }

  float sampleLuma(vec2 uv) {
    vec2 cuv = clamp(uv, 0.0, 1.0);
    if (uHasVideo > 0.5) {
      vec2 vuv = vec2(uMirror > 0.5 ? 1.0 - cuv.x : cuv.x, 1.0 - cuv.y);
      return luma(texture2D(uVideo, vuv).rgb);
    }
    return demoPortrait(cuv).x;
  }

  // Organic irregular hair/sinew striations (non-uniform bunching so it NEVER looks like a rigid plaid grid)
  float fiberLayer(vec2 p, float freqCross, float freqAlong, float warpAmt, float sharp) {
    float nLow = fbm(vec2(p.x * 4.5, p.y * 2.2)) - 0.5;
    float nMed = noise(vec2(p.x * 16.0 + nLow * 3.5, p.y * 5.5)) - 0.5;
    float coord = p.x * freqCross + nLow * warpAmt + nMed * (warpAmt * 0.48);
    float wave = sin(coord);
    float core = pow(max(0.0, 1.0 - abs(wave)), sharp);
    // Modulate individual strand brightness so fibers organically taper & weave
    float bundle = 0.35 + 0.65 * noise(vec2(p.x * freqCross * 0.32 + nLow * 2.0, p.y * freqAlong));
    return core * bundle;
  }

  void main() {
    vec2 uv = vUv;
    vec2 vidUv = vec2(uMirror > 0.5 ? 1.0 - uv.x : uv.x, 1.0 - uv.y);

    // Unfiltered webcam / clean dark studio backdrop outside the circle
    vec3 baseCol;
    if (uHasVideo > 0.5) {
      baseCol = texture2D(uVideo, vidUv).rgb;
    } else {
      float bgGrad = smoothstep(1.15, 0.0, length(uv - vec2(0.5, 0.48)));
      baseCol = mix(vec3(0.06, 0.05, 0.055), vec3(0.18, 0.14, 0.13), bgGrad);
    }

    float aspect = uRes.x / max(uRes.y, 1.0);
    vec2 d = vec2((uv.x - uCenter.x) * aspect, uv.y - uCenter.y);
    float dist = length(d);
    float ang = atan(d.y, d.x);

    // Crisp hard-cut circular mask with thin solid white border (matching Reel)
    float inside = smoothstep(uRadius + 0.0022, uRadius - 0.0018, dist);
    float ring = smoothstep(0.0038, 0.0009, abs(dist - uRadius));
    float subtleGlow = smoothstep(0.011, 0.0, abs(dist - uRadius)) * 0.12;

    vec3 outCol = baseCol;

    if (inside > 0.001) {
      float t = uTime * 0.22 * uFlow;

      // Sample live face/body luminance + Sobel gradient so threads sculpt over facial contours
      float baseLum = sampleLuma(uv);
      vec2 texel = 1.8 / max(uRes, vec2(1.0));
      float lR = sampleLuma(uv + vec2(texel.x, 0.0));
      float lL = sampleLuma(uv - vec2(texel.x, 0.0));
      float lU = sampleLuma(uv + vec2(0.0, texel.y));
      float lD = sampleLuma(uv - vec2(0.0, texel.y));
      vec2 grad = vec2(lR - lL, lU - lD);
      float edge = clamp(length(grad) * 6.0, 0.0, 1.0);

      // Subject mask (enhances face/wall contrast without blacking out the face!)
      float maskVal = 0.0;
      if (uHasMask > 0.5) {
        maskVal = smoothstep(0.28, 0.72, texture2D(uMask, vidUv).r);
      } else if (uDemoSilhouette > 0.5) {
        maskVal = demoPortrait(uv).y;
      }

      // Origin slightly below circle center; blend radial pull toward straight-up above the head
      // so hair stretches vertically upward to the top rim while face/shoulders pull out sideways!
      vec2 pullOrigin = d - vec2(0.0, -0.02);
      float pullDist = length(pullOrigin);
      vec2 rDir = pullOrigin / max(pullDist, 1e-4);
      float upFan = smoothstep(-0.02, 0.24, d.y) * 0.62;
      vec2 pullDir = normalize(mix(rDir, vec2(rDir.x * 0.36, 0.96), upFan));
      vec2 pPerp = vec2(-pullDir.y, pullDir.x);

      // Ultra-fine per-ray angular noise for stretched hair/face fibers
      float rNoiseA = noise(vec2(ang * 88.0 + 1.3, 3.1));
      float rNoiseB = noise(vec2(ang * 215.0 + sin(t * 0.5) * 0.4, 8.7));
      float rNoiseC = noise(vec2(sin(ang * 128.0) * 1.4 + ang * 38.0, 14.2));
      float rayWeight = clamp(rNoiseA * 0.50 + rNoiseB * 0.34 + rNoiseC * 0.26, 0.0, 1.0);

      // Longer upward tension pull from hair, tight crisp detail across center of face
      float upwardBias = 0.78 + 0.55 * smoothstep(-0.12, 0.85, pullDir.y);
      float outerFade = smoothstep(0.03, 0.30, pullDist);
      float pullLen = (0.045 + 0.25 * pow(max(0.0, rayWeight), 1.15)) * upwardBias * outerFade;
      float strandBend = 0.018 * (fbm(vec2(ang * 14.0, pullDist * 4.8 - t * 0.6)) - 0.5);

      // 16-tap inward smear pulls dark hair, eyebrows, jawline & shoulders outward into taut crimson threads
      float smearDark = 0.0;
      float smearWeight = 0.0;
      for (int i = 1; i <= 16; i++) {
        float fi = float(i) / 16.0;
        vec2 off = pullDir * (fi * pullLen) + pPerp * (strandBend * fi);
        vec2 sUv = uv - vec2(off.x / aspect, off.y);
        float sl = sampleLuma(sUv);
        float w = (1.0 - fi * 0.46);
        smearDark += (1.0 - sl) * w;
        smearWeight += w;
      }
      smearDark /= max(smearWeight, 0.001);

      // Warp coordinates strongly by face gradient + organic FBM flow so fibers hug nose, cheeks, brow & lips
      float organicFlow = fbm(d * 5.6 + vec2(0.0, -t * 0.30)) - 0.5;
      vec2 warped = d + grad * 0.145 + vec2(organicFlow * 0.025, -organicFlow * 0.018);

      // Polar & upward-tensioned fine threads (taut hair/sinew filaments)
      float xTop = warped.x * 165.0 + organicFlow * 7.2;
      float upHair = pow(max(0.0, 1.0 - abs(sin(xTop))), 5.5) * smoothstep(-0.08, 0.22, d.y);
      float rFlow = ang * 112.0 + (rNoiseA - 0.5) * 4.5 + organicFlow * 4.2;
      float radialMain = pow(max(0.0, 1.0 - abs(sin(rFlow))), 4.5);
      float radialHair = pow(max(0.0, 1.0 - abs(sin(ang * 235.0 + rNoiseB * 5.0 + pullDist * 7.5))), 8.5);
      float radialThreads = clamp(radialMain * 0.58 + radialHair * 0.65 + upHair * 0.52, 0.0, 1.1);

      // Organic cross-swept crimson silk/tendon strands (warped asymmetrically so NO rigid diamond plaid!)
      mat2 rotA = mat2(0.87, 0.49, -0.49, 0.87);
      mat2 rotB = mat2(0.73, -0.68, 0.68, 0.73);
      vec2 pA = rotA * warped;
      vec2 pB = rotB * warped;

      float diagA = fiberLayer(pA + vec2(0.0, t * 0.05), 145.0, 12.0, 6.4, 3.4);
      float diagB = fiberLayer(pB - vec2(0.0, t * 0.04), 125.0, 10.0, 5.8, 3.6);
      float diagFine = fiberLayer(pA * 1.35 + vec2(0.02, -t * 0.03), 240.0, 18.0, 5.2, 6.2);

      // Vertical face-sculpting strands sweeping across forehead, nose bridge, cheeks & neck
      float vertFace = fiberLayer(warped + vec2(0.0, -t * 0.06), 155.0, 11.0, 6.8, 3.8);
      float vertSharp = fiberLayer(warped + vec2(0.011, -t * 0.05), 260.0, 16.0, 5.5, 6.5);

      // Combined organic fibrous density + crisp etched hairlines
      float fineThreads = clamp(diagA * 0.36 + diagB * 0.32 + vertFace * 0.42 + radialThreads * 0.52, 0.0, 1.35);
      float crispEtch = clamp(radialHair * 0.58 + diagFine * 0.46 + vertSharp * 0.52, 0.0, 1.15);

      // Satin micro-relief sheen along warped fiber ridges
      float sheen = smoothstep(0.46, 0.96, vertFace * 0.42 + diagA * 0.34 + radialMain * 0.30);

      // Blend live recognizable face luminance with pulled dark threads radiating off hair/face/shoulders
      float wallLift = mix(0.11, 0.0, maskVal); // pale backlit pink wall behind the darker crimson person
      float baseTone = clamp(pow(max(0.001, baseLum + wallLift), 0.90), 0.0, 1.0);

      // Pull hair & silhouette shadows outward into thin sharp threads across the bright wall
      float streakMask = clamp(smearDark * (0.42 + 1.05 * radialThreads), 0.0, 1.0);
      float outsideWall = 1.0 - maskVal * 0.76;
      float pulledTone = baseTone - streakMask * 0.56 * outsideWall;

      // Sculpt the FACE & BODY directly with organic wavy crimson threads!
      float faceSculpt = (fineThreads - 0.42) * mix(0.24, 0.42, maskVal) - crispEtch * 0.16 * mix(0.55, 0.95, baseTone);
      float contourEtch = edge * (0.14 + 0.18 * radialThreads);
      float tone = clamp(pulledTone + faceSculpt + sheen * 0.13 - contourEtch * 0.24, 0.0, 1.0);

      // Minazuki monochromatic crimson-to-pale-rose color palette (calibrated to Reel)
      vec3 cDeep = vec3(0.24, 0.016, 0.030); // rich dark blood-maroon (never crushed flat black)
      vec3 cMid  = vec3(0.57, 0.050, 0.082); // saturated crimson
      vec3 cRose = vec3(0.81, 0.33,  0.38);  // lit skin & taut mid-bright strands
      vec3 cPale = vec3(0.93, 0.74,  0.77);  // pale dusty rose-pink (wall & glossy ridge sheen)

      vec3 portalCol;
      if (tone < 0.35) {
        portalCol = mix(cDeep, cMid, tone / 0.35);
      } else if (tone < 0.71) {
        portalCol = mix(cMid, cRose, (tone - 0.35) / 0.36);
      } else {
        portalCol = mix(cRose, cPale, (tone - 0.71) / 0.29);
      }

      // Highlight taut individual fibers across dark hair/shoulders AND skin so every surface shows threadwork
      portalCol += vec3(0.20, 0.09, 0.11) * sheen * (0.34 + 0.52 * tone);
      portalCol = mix(portalCol, cDeep * 0.85, crispEtch * (0.18 + 0.26 * (1.0 - tone)));

      // Crisp dark-crimson hair strands shooting outward across the pale wall
      portalCol = mix(portalCol, cMid * 0.62, clamp(streakMask * radialHair * 0.58 * outsideWall, 0.0, 0.58));

      // Blend normal circle -> active crimson thread portrait
      vec3 insideCol = mix(baseCol, portalCol, uActivated);

      // Trigger Flash: crisp opaque white flash disc (matching TouchDesigner frame 144)
      vec3 flashCol = vec3(0.98, 0.97, 0.97);
      insideCol = mix(insideCol, flashCol, uFlash);

      outCol = mix(outCol, insideCol, inside);
    }

    // Razor-sharp crisp white circular outline
    outCol += vec3(1.0, 0.98, 0.98) * ring * 0.95;
    outCol += vec3(1.0, 0.94, 0.95) * subtleGlow * (1.0 - uActivated * 0.5);

    gl_FragColor = vec4(outCol, 1.0);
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

const prog = gl.createProgram();
gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, VERT_SRC));
gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, FRAG_SRC));
gl.linkProgram(prog);
gl.useProgram(prog);

const quadBuf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
const aPos = gl.getAttribLocation(prog, "aPos");
gl.enableVertexAttribArray(aPos);
gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

const u = {
  video: gl.getUniformLocation(prog, "uVideo"),
  mask: gl.getUniformLocation(prog, "uMask"),
  res: gl.getUniformLocation(prog, "uRes"),
  center: gl.getUniformLocation(prog, "uCenter"),
  radius: gl.getUniformLocation(prog, "uRadius"),
  time: gl.getUniformLocation(prog, "uTime"),
  activated: gl.getUniformLocation(prog, "uActivated"),
  flash: gl.getUniformLocation(prog, "uFlash"),
  flow: gl.getUniformLocation(prog, "uFlow"),
  mirror: gl.getUniformLocation(prog, "uMirror"),
  hasVideo: gl.getUniformLocation(prog, "uHasVideo"),
  hasMask: gl.getUniformLocation(prog, "uHasMask"),
  demoSilhouette: gl.getUniformLocation(prog, "uDemoSilhouette"),
};

function createTex(unit) {
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
  return tex;
}

const videoTex = createTex(0);
const maskTex = createTex(1);
gl.uniform1i(u.video, 0);
gl.uniform1i(u.mask, 1);

const maskCanvas = document.createElement("canvas");
const maskCtx = maskCanvas.getContext("2d");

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
let hasMaskFrame = false;

let frameCount = 0;
let lastFpsTick = performance.now();
let currentFps = 0;
let mediaRecorder = null;
let recordedChunks = [];
let toastTimer = null;

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  canvas.width = Math.floor(window.innerWidth * dpr);
  canvas.height = Math.floor(window.innerHeight * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
}

function triggerBankai() {
  flash = 1.0;
  targetActivated = 1.0;
  targetRadius = parseFloat(els.sizeSlider.value);
  targetCenter = [0.5, 0.46];
  els.portalLine.textContent = "PORTAL: MINAZUKI ACTIVE";
  els.statusLine.textContent = "STATE: BANKAI UNLEASHED";
}

function resetPortal() {
  targetActivated = 0.0;
  flash = 0.0;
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
  // Count extended fingers (index/middle/ring/pinky tip further from wrist than PIP)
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

function uploadMaskFromResult(res) {
  const conf = res?.confidenceMasks?.[0];
  if (!conf) return;
  const mw = conf.width;
  const mh = conf.height;
  const floats = conf.getAsFloat32Array();
  if (maskCanvas.width !== mw || maskCanvas.height !== mh) {
    maskCanvas.width = mw;
    maskCanvas.height = mh;
  }
  const imgData = maskCtx.createImageData(mw, mh);
  const px = imgData.data;
  for (let i = 0; i < floats.length; i++) {
    const v = Math.max(0, Math.min(255, Math.round(floats[i] * 255)));
    const p = i * 4;
    px[p] = v; px[p + 1] = v; px[p + 2] = v; px[p + 3] = 255;
  }
  maskCtx.putImageData(imgData, 0, 0);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, maskTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, maskCanvas);
  hasMaskFrame = true;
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
    video.src = "";
    video.srcObject = stream;
    await video.play();
    mode = "webcam";
    lastVideoTime = -1;
    hasMaskFrame = false;
    els.startOverlay.classList.add("hidden");
  } catch (err) {
    els.startNote.textContent = "Error: " + err.message;
  } finally {
    els.startWebcamBtn.disabled = false;
  }
}

function startDemo() {
  mode = "demo";
  hasMaskFrame = false;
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
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, videoTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        try {
          const seg = imageSegmenter.segment(img);
          uploadMaskFromResult(seg);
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

function loop(now) {
  requestAnimationFrame(loop);
  frameCount++;
  if (now - lastFpsTick >= 500) {
    currentFps = Math.round((frameCount * 1000) / (now - lastFpsTick));
    frameCount = 0;
    lastFpsTick = now;
    els.fpsLine.textContent = `FPS: ${currentFps}`;
  }

  if ((mode === "webcam" || mode === "video") && video.readyState >= 2 && video.videoWidth > 0) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, videoTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);

    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const ts = Math.max(lastTs + 1, Math.round(now));
      lastTs = ts;
      if (handLandmarker) {
        try { processHandGestures(handLandmarker.detectForVideo(video, ts)); } catch (e) { console.warn(e); }
      }
      if (imageSegmenter) {
        try {
          const segRes = imageSegmenter.segmentForVideo(video, ts);
          uploadMaskFromResult(segRes);
        } catch (e) { console.warn(e); }
      }
    }
  }

  currentRadius += (targetRadius - currentRadius) * 0.14;
  currentCenter[0] += (targetCenter[0] - currentCenter[0]) * 0.14;
  currentCenter[1] += (targetCenter[1] - currentCenter[1]) * 0.14;
  activated += (targetActivated - activated) * 0.12;
  flash *= 0.86;

  gl.useProgram(prog);
  gl.uniform2f(u.res, canvas.width, canvas.height);
  gl.uniform2f(u.center, currentCenter[0], currentCenter[1]);
  gl.uniform1f(u.radius, currentRadius);
  gl.uniform1f(u.time, now * 0.001);
  gl.uniform1f(u.activated, activated);
  gl.uniform1f(u.flash, flash);
  gl.uniform1f(u.flow, parseFloat(els.flowSlider.value));
  gl.uniform1f(u.mirror, mirror && mode === "webcam" ? 1.0 : 0.0);
  gl.uniform1f(u.hasVideo, mode === "webcam" || mode === "video" || mode === "image" ? 1.0 : 0.0);
  gl.uniform1f(u.hasMask, hasMaskFrame ? 1.0 : 0.0);
  gl.uniform1f(u.demoSilhouette, mode === "demo" ? 1.0 : 0.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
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
  if (targetActivated > 0.5) targetRadius = parseFloat(els.sizeSlider.value);
});
els.flipBtn.addEventListener("click", () => { mirror = !mirror; });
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
