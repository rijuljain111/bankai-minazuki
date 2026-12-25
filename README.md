# Bankai: Minazuki — Gesture-Triggered Crimson Portal

Real-time WebGL GLSL shader & MediaPipe live visuals recreating *Bankai: Minazuki* (**Bleach**) right inside your browser—zero TouchDesigner, zero training, and zero API keys required.

## Live Demo
- **Vercel:** *(will be added as soon as deployed)*

## How the Gesture Sequence Works
1. **Pinch** thumb & index finger to summon the white-outlined circle.
2. **Spread both hands** apart to expand the portal around your head & torso.
3. **Open both palms wide** to trigger the cream flash & unleash the swirling crimson fibrous fluid portal wrapping around your live silhouette (`ImageSegmenter`).

## Controls & Shortcuts
- **`Space` / Unleash Bankai** — Manually trigger the flash & portal
- **`R` / Reset** — Collapse portal back to idle
- **`H` / `Esc`** — Hide/show UI for clean screen recording
- **`REC`** — Record the live WebGL portal to `.webm`

## Tech Stack
- Pure static HTML/CSS/JS + custom WebGL domain-warped FBM GLSL fragment shader.
- Google MediaPipe **`HandLandmarker`** & **`ImageSegmenter`** (`selfie_segmenter.tflite`) loaded once (~10 MB) and cached by the browser.
