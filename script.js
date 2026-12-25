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

  float demoSilhouette(vec2 uv) {
    // Stylized head & shoulders silhouette for No-Camera preview
    vec2 p = (uv - vec2(0.5, 0.36));
    float head = smoothstep(0.145, 0.125, length(vec2(p.x * 1.15, (p.y - 0.17) * 0.92)));
    vec2 s = (uv - vec2(0.5, 0.08));
    float body = smoothstep(0.32, 0.25, length(vec2(s.x * 0.85, s.y * 1.25)));
    float neck = smoothstep(0.068, 0.052, abs(uv.x - 0.5)) * smoothstep(0.28, 0.32, uv.y) * smoothstep(0.49, 0.43, uv.y);
    return clamp(max(max(head, body), neck), 0.0, 1.0);
  }

  void main() {
    vec2 uv = vUv;
    vec2 vidUv = vec2(uMirror > 0.5 ? 1.0 - uv.x : uv.x, 1.0 - uv.y);

    // Base webcam or moody dark demo backdrop
    vec3 baseCol;
    if (uHasVideo > 0.5) {
      baseCol = texture2D(uVideo, vidUv).rgb;
    } else {
      float bgGrad = smoothstep(1.2, 0.0, length(uv - vec2(0.5, 0.48)));
      baseCol = mix(vec3(0.04, 0.03, 0.035), vec3(0.15, 0.11, 0.1), bgGrad);
      float silBg = demoSilhouette(uv);
      baseCol = mix(baseCol, vec3(0.05, 0.04, 0.05), silBg * 0.72);
    }

    float aspect = uRes.x / max(uRes.y, 1.0);
    vec2 d = vec2((uv.x - uCenter.x) * aspect, uv.y - uCenter.y);
    float dist = length(d);

    // Subtle organic jagged rim distortion when flashing / active
    float ang = atan(d.y, d.x);
    float jag = (noise(vec2(ang * 9.0, uTime * 3.5)) - 0.5) * 0.018 * max(uFlash, uActivated * 0.35);
    float effDist = dist + jag;

    float inside = smoothstep(uRadius + 0.004, uRadius - 0.004, effDist);
    float ring = smoothstep(0.0085, 0.0018, abs(dist - uRadius));
    float outerHalo = smoothstep(0.045, 0.0, abs(dist - uRadius)) * 0.42;

    vec3 outCol = baseCol;

    if (inside > 0.001) {
      float t = uTime * 0.42 * uFlow;
      vec2 p = d * 6.5;

      // Dark silhouette mask inside portal
      float maskVal = 0.0;
      if (uHasMask > 0.5) {
        maskVal = smoothstep(0.32, 0.68, texture2D(uMask, vidUv).r);
      } else if (uDemoSilhouette > 0.5) {
        maskVal = demoSilhouette(uv);
      }

      // Compute sharp, razor-thin interwoven crimson threads (strings/filaments) instead of cloudy blobs
      float w1 = fbm(p * 0.55 + vec2(0.0, -t * 0.45));
      float w2 = fbm(p * 0.85 + vec2(4.2, t * 0.35));

      // Layer 1: Dense vertical draping threads curving around the silhouette
      float xFlow = p.x * 11.5 + sin(p.y * 1.15 - t * 0.8) * 1.9 + (w1 - 0.5) * 4.2;
      float s1 = pow(max(0.0, 1.0 - abs(sin(xFlow))), 18.0);
      float s1Fine = pow(max(0.0, 1.0 - abs(sin(xFlow * 2.15 + 1.4))), 26.0);

      // Layer 2: Diagonal tension strings criss-crossing the portal
      float dFlow1 = (p.x * 0.72 + p.y * 0.69) * 13.0 + (w2 - 0.5) * 3.8 + sin(p.x * 1.4 + t * 0.6) * 1.4;
      float dFlow2 = (p.x * -0.68 + p.y * 0.73) * 11.0 + (w1 - 0.5) * 3.4 + cos(p.y * 1.3 - t * 0.55) * 1.3;
      float s2 = pow(max(0.0, 1.0 - abs(sin(dFlow1))), 22.0);
      float s3 = pow(max(0.0, 1.0 - abs(sin(dFlow2))), 24.0);

      // Layer 3: Radial taut strings fanning outward from the center/silhouette to the ring
      float rFlow = ang * 34.0 + dist * 6.5 * sin(ang * 3.0 + t * 0.4) + (w2 - 0.5) * 2.4;
      float radial = pow(max(0.0, 1.0 - abs(sin(rFlow))), 20.0) * smoothstep(0.08, 0.28, dist);

      // Layer 4: Thin undulating horizontal silk strands binding the vertical ones
      float hFlow = p.y * 16.0 + sin(p.x * 1.6 + t * 0.7) * 1.5 + (w1 - 0.5) * 2.5;
      float horiz = pow(max(0.0, 1.0 - abs(sin(hFlow))), 24.0) * 0.65;

      // Combine into high-contrast thread density + bright intersection hot-spots
      float primaryThreads = clamp(s1 * 1.15 + s2 * 0.85 + s3 * 0.75 + radial * 0.75, 0.0, 2.0);
      float fineThreads = clamp(s1Fine * 0.9 + horiz, 0.0, 1.5);
      float knot = pow(clamp((s1 + s2 + s3 + radial) * 0.42, 0.0, 1.0), 2.8);

      // Near-black void background so every individual red string pops sharply!
      vec3 voidBg = vec3(0.025, 0.002, 0.005);
      vec3 darkCrimson = vec3(0.46, 0.01, 0.04);
      vec3 brightString = vec3(0.96, 0.06, 0.14);
      vec3 hotCore = vec3(1.0, 0.48, 0.52);

      // Subtle deep fibrous shadow web behind sharp foreground strings
      float ambientWeb = smoothstep(0.15, 0.85, w1 * 0.6 + w2 * 0.4) * 0.18;
      vec3 fluid = voidBg + darkCrimson * (ambientWeb + fineThreads * 0.85);
      fluid += brightString * primaryThreads * 0.95;
      fluid += hotCore * knot * 0.8;

      // Dark silhouette inside portal, with sharp crimson strings subtly draping over and glowing along its rim
      float silRim = smoothstep(0.08, 0.48, maskVal) * smoothstep(0.92, 0.48, maskVal);
      vec3 silBody = vec3(0.018, 0.002, 0.004) + brightString * (s1 * 0.22 + s2 * 0.14);
      vec3 portalCol = mix(fluid, silBody, maskVal * 0.9);
      portalCol += mix(brightString, hotCore, 0.45) * silRim * 1.35;

      // Jagged crimson inner border rim
      float innerRim = smoothstep(uRadius - 0.045, uRadius, effDist);
      portalCol = mix(portalCol, vec3(0.92, 0.04, 0.11), innerRim * 0.72);

      // Blend empty circle -> activated crimson thread portal
      vec3 insideCol = mix(baseCol, portalCol, uActivated);

      // Trigger Flash: solid off-white/cream flash with jagged crimson border!
      vec3 flashCol = mix(vec3(0.98, 0.95, 0.91), vec3(0.85, 0.05, 0.12), smoothstep(uRadius - 0.045, uRadius, effDist));
      insideCol = mix(insideCol, flashCol, uFlash);

      outCol = mix(outCol, insideCol, inside);
    }

    // Crisp white circular portal outline
    outCol += vec3(1.0, 0.97, 0.96) * ring * 0.95;
    outCol += mix(vec3(1.0, 1.0, 1.0), vec3(0.95, 0.12, 0.2), uActivated) * outerHalo;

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
