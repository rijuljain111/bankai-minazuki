# Bankai: Minazuki — Gesture-Triggered Crimson Portal

[![Live App](https://img.shields.io/badge/Live%20Demo-bankai--minazuki.vercel.app-dc143c?style=for-the-badge&logo=vercel&logoColor=white)](https://bankai-minazuki.vercel.app)

> **Live App:** [https://bankai-minazuki.vercel.app](https://bankai-minazuki.vercel.app)

Real-time WebGL GLSL shader & MediaPipe live visuals recreating *Bankai: Minazuki* (**Bleach**) right inside your browser—zero TouchDesigner, zero training, and zero API keys required.

## How the Gesture Sequence Works
1. **Pinch** thumb & index finger to summon the crisp white-outlined circle.
2. **Spread both hands** apart to expand the portal around your head & torso.
3. **Open both palms wide** to trigger the white flash & sculpt your live face, hair, and shoulders in **dense interwoven crimson threads** pulling upward and outward across a dusty rose-pink backlit wall (`ImageSegmenter` + luminance gradient warping).

## Controls & Shortcuts
- **`Space` / Unleash Bankai** — Manually trigger the flash & portal
- **`R` / Reset** — Collapse portal back to idle
- **`H` / `Esc`** — Hide/show UI for clean screen recording
- **`REC`** — Record the live WebGL portal to `.webm`

## Tech Stack
- Pure static HTML/CSS/JS + custom WebGL GLSL shader combining a 16-tap directional luminance pull smear (stretching hair/face shadows into taut threads), Sobel facial-contour warping, and organic anisotropic crimson silk/sinew striations.
- Google MediaPipe **`HandLandmarker`** & **`ImageSegmenter`** (`selfie_segmenter.tflite`) loaded once (~10 MB) and cached by the browser.
