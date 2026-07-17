# Accessibility AI

Accessibility AI is a Next.js application for gesture-first accessibility workflows. It includes two production-facing experiences:

- **Air Gesture Whiteboard**: draw, erase, navigate, save, and export a canvas with hand gestures or pointer controls.
- **Sign Language Interpreter**: capture hand and pose landmarks, run a 30-frame ONNX sequence model in the browser, commit stable words to a transcript, and speak the final sentence.

## Features

### Air Gesture Whiteboard

Route: `/whiteboard`

- Camera-based hand tracking with MediaPipe Tasks.
- Real-time gesture recognition from hand geometry.
- Drawing tools: brush, pencil, marker, highlighter, line, rectangle, circle, arrow, eraser, and pointer.
- Pointer, wheel, and touch navigation with pan and zoom.
- Undo, redo, clear, reset view, and export to PNG/JPEG.
- Local persistence for canvas state.
- Optional live collaboration state through the whiteboard API route.
- Gesture diagnostics for confidence, handedness, FPS, and raw geometry.

Primary gestures:

| Gesture | Action |
| --- | --- |
| Pinch | Draw with the active tool |
| Open palm | Pause drawing |
| Peace sign | Eraser mode |
| Index finger | Pointer/navigation |
| Thumbs up | Save/export intent |
| Fist hold | Finish/commit interaction |

### Sign Language Interpreter

Route: `/sign-interpreter`

- Camera input with MediaPipe hand and pose detection.
- Browser-side feature extraction into `30 x 258` tensors.
- ONNX Runtime Web inference using models from `public/models`.
- Top-5 prediction display with confidence scores.
- Adaptive stability logic so low but steady predictions can commit.
- Sentence builder that appends only committed words.
- Transcript history that stores committed words only.
- Speech synthesis for the current sentence, with voice loading and overlap protection.
- One-time browser inference diagnostics for tensor shape, min/max, mean/std, logits, label index, mapped label, and confidence.

Interpreter tensor layout:

```text
[0:63]     left hand  = 21 landmarks x xyz
[63:126]   right hand = 21 landmarks x xyz
[126:258]  pose       = 33 landmarks x xyz + visibility
```

The browser preprocessing intentionally matches the Python training extractor: raw MediaPipe coordinates are concatenated in the same order and cleaned for NaN/Inf values. The model input shape is `[1, 30, 258]`.

## Tech Stack

- Next.js 16 App Router
- React 19
- TypeScript
- Tailwind CSS
- Zustand
- MediaPipe Tasks Vision
- ONNX Runtime Web
- Framer Motion
- Lucide React

## Project Structure

```text
app/
  page.tsx                         Home page
  whiteboard/page.tsx              Air Gesture Whiteboard
  sign-interpreter/page.tsx        Sign Language Interpreter
  api/                             Collaboration/session APIs

components/
  whiteboard/                      Whiteboard UI and controls
  sign-interpreter/                Interpreter UI
  camera/                          Shared camera component
  ui/                              Shared UI primitives

hooks/
  useTrackingEngine.ts             Shared MediaPipe tracking loop
  useHandTracking.ts               Whiteboard tracking adapter
  useSignTracking.ts               Interpreter tracking adapter
  useCanvas.ts                     Canvas drawing, shapes, export, pan/zoom

lib/ai/
  gestures/recognizer.ts           Whiteboard gesture geometry
  mediapipe/                       Hand and pose landmarker wrappers
  sign-language/                   ONNX model, feature extraction, speech
  drawing/                         Canvas rendering and smoothing

public/
  mediapipe/                       MediaPipe task files
  models/                          ONNX models, labels, metadata
  ort/                             ONNX Runtime Web assets

ai/
  preprocessing/                   Python feature extraction pipeline
  training/                        Model training/export scripts
  exports/                         Exported model artifacts
  reports/                         Training/evaluation reports
```

## Requirements

- Node.js compatible with Next.js 16.
- A modern browser with camera access.
- HTTPS or localhost for camera permissions.
- Model and runtime assets present in:
  - `public/models/sign_language_fp32.onnx`
  - `public/models/sign_language_int8.onnx`
  - `public/models/labels.json`
  - `public/models/model_metadata.json`
  - `public/mediapipe/*.task`
  - `public/ort/*`

## Getting Started

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the app:

```text
http://localhost:3000
```

If port `3000` is already in use, Next.js will choose another port and print it in the terminal.

## Available Scripts

```bash
npm run dev      # Start the local development server
npm run build    # Create a production build
npm run start    # Start the production server
npm run lint     # Run ESLint
```

Useful targeted checks:

```bash
npx tsc --noEmit --pretty false
npx eslint components/sign-interpreter/SignInterpreterPanel.tsx lib/ai/sign-language/featureExtractor.ts lib/ai/sign-language/speech.ts
```

## Model and Label Validation

The Sign Interpreter expects model outputs and labels to match exactly:

```text
model input:  [1, 30, 258]
model output: [1, 263]
labels:       263 entries
```

To inspect the model metadata and label count:

```bash
node -e "const fs=require('fs'); const labels=JSON.parse(fs.readFileSync('public/models/labels.json','utf8')); const meta=JSON.parse(fs.readFileSync('public/models/model_metadata.json','utf8')); const map=labels.index_to_label||labels.labels||labels; const count=Array.isArray(map)?map.length:Object.keys(map).length; console.log({input_shape:meta.input_shape, output_shape:meta.output_shape, num_classes:meta.num_classes, labels:count});"
```

## Interpreter Stability Logic

The interpreter does not rely on a single high confidence prediction. It commits a word when either:

- the repeated prediction reaches the normal confidence path, or
- the adaptive path sees the same label for consecutive windows, confidence is above the adaptive floor, the averaged softmax agrees with the label, and the top-1 margin is positive.

This prevents the UI from waiting forever when the model produces steady predictions around 20 percent confidence, while still preventing duplicate words every frame.

## Troubleshooting

### Camera does not start

- Use `localhost` or HTTPS.
- Allow camera permission in the browser.
- Close other apps using the camera.

### Landmarks show but interpreter does not commit words

- Check the browser console for the one-time `[SignInterpreter] Browser inference diagnostics` log.
- Confirm tensor shape is `[1, 30, 258]`.
- Confirm `labels.json` has the same number of entries as the ONNX output classes.
- If all confidences remain low, compare browser feature extraction with `ai/preprocessing/feature_extractor.py`.

### Build fails with a Turbopack port/binding error

Some sandboxed environments block local process or port binding during Next/Turbopack CSS processing. Run the build in a normal local terminal:

```bash
npm run build
```

### Lint scans generated assets

If `npm run lint` scans large generated folders such as `ai/.venv` or `public/ort`, run targeted lint checks on the files you changed or update the ESLint ignore configuration.

## Validation Status

Recent validation performed:

- TypeScript check passed with `npx tsc --noEmit --pretty false`.
- Targeted ESLint passed for the edited interpreter files.
- Production build passed with `npm run build`.
- Model metadata and labels matched: `[1, 30, 258]` input, `[1, 263]` output, `263` labels.

