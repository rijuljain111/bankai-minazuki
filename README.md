# Bankai: Minazuki — Real-Time Circular String Art

[![Live App](https://img.shields.io/badge/Live%20Demo-bankai--minazuki.vercel.app-dc143c?style=for-the-badge&logo=vercel&logoColor=white)](https://bankai-minazuki.vercel.app)

> **Live App:** [https://bankai-minazuki.vercel.app](https://bankai-minazuki.vercel.app)

Real-time **pin-to-pin circular string art** (`🪡`) & MediaPipe gesture visuals recreating *Bankai: Minazuki* (**Bleach**) right inside your browser—zero TouchDesigner, zero training, and zero API keys required.

## How the Gesture Sequence Works
1. **Pinch** thumb & index finger to summon the crisp white-outlined circle.
2. **Spread both hands** apart to expand the circular loom around your face & torso.
3. **Open both palms wide** to trigger the white flash & weave your live face, hair, shoulders, and hands out of **2,800+ straight pin-to-pin crimson threads** across a blush-pink circular loom.

## Controls & Shortcuts
- **`Space` / Unleash Bankai** — Trigger the white flash & progressive thread weave
- **`R` / Reset** — Collapse portal back to idle
- **`Size` / `Threads`** — Adjust loom radius and thread count (`1,000–4,500` straight chords)
- **`H` / `Esc`** — Hide/show UI for clean screen recording
- **`REC`** — Record the live WebGL string art to `.webm`

## Tech Stack
- Greedy Radon / Petros Vrellis circular string-art solver (`240` perimeter pins, `108×108` unsharp-masked luminance grid with temporal smoothing and MediaPipe wall-lift weighting).
- Dual-pass WebGL renderer: normal live webcam + pale blush loom + razor-sharp white rim + pre-allocated `GL_LINES` vertex-alpha thread blending.
- Google MediaPipe **`HandLandmarker`** & **`ImageSegmenter`** (`selfie_segmenter.tflite`) loaded once (~10 MB) and cached by the browser.
