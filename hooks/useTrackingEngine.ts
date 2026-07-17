"use client";

/**
 * useTrackingEngine — the single shared MediaPipe tracking loop.
 *
 * Architecture
 * ────────────
 * • ONE rAF loop per mounted consumer (keyed on videoRef identity).
 * • Both hand and pose detectors are module-level singletons; re-entrant
 *   calls from the same video element are guarded by `lastVideoTime`.
 * • Exponential Moving Average (EMA) smoothing on every landmark.
 * • "Hold last valid" — keeps the previous detection for HOLD_MS after
 *   the hand leaves the frame, preventing jitter during brief occlusions.
 * • Confidence gate — detections below MIN_CONFIDENCE are discarded.
 *
 * Consumers
 * ─────────
 * • useHandTracking   (Whiteboard) — writes to whiteboardStore
 * • SignInterpreterPanel — supplies videoRef and receives onSnapshot
 */

import { useEffect, useRef } from "react";
import {
  initializeHandLandmarker,
  parseHandResults,
  type ParsedHandResult,
} from "@/lib/ai/mediapipe/handTracker";
import {
  initializePoseLandmarker,
  parsePoseResult,
} from "@/lib/ai/mediapipe/poseTracker";
import type { PoseLandmark } from "@/types/interpreter";
import type { HandLandmark } from "@/types/whiteboard";

// ─── Tuning constants ────────────────────────────────────────────────────────
/** EMA blend per frame  — 0 = frozen, 1 = raw (no smoothing) */
const EMA_ALPHA = 0.35;
/** Minimum hand confidence to accept a detection */
const MIN_CONFIDENCE = 0.55;
/** How long (ms) to hold the last valid detection before marking hand-lost */
const HOLD_MS = 300;

// ─── Types ───────────────────────────────────────────────────────────────────
export interface TrackingEngineSnapshot {
  hands: ParsedHandResult[];
  pose: PoseLandmark[] | null;
  handDetected: boolean;
  poseDetected: boolean;
  /** Smoothed landmarks for the highest-confidence hand (for skeleton overlay) */
  primaryLandmarks: HandLandmark[];
  primaryHandedness: string;
  fps: number;
  error: string;
}

// ─── EMA smoother ────────────────────────────────────────────────────────────
function emaLandmarks(
  prev: HandLandmark[],
  next: HandLandmark[],
  alpha: number,
): HandLandmark[] {
  if (!prev.length) return next;
  return next.map((lm, i) => {
    const p = prev[i];
    if (!p) return lm;
    return {
      x: p.x + alpha * (lm.x - p.x),
      y: p.y + alpha * (lm.y - p.y),
      z: p.z + alpha * (lm.z - p.z),
    };
  });
}

// ─── Hook ────────────────────────────────────────────────────────────────────
export function useTrackingEngine(
  videoRef: React.RefObject<HTMLVideoElement | null> | null,
  enabled: boolean,
  onSnapshot: (snap: TrackingEngineSnapshot) => void,
): void {
  // Stable callback ref — avoids tearing down the rAF loop when the consumer
  // re-renders and passes a new function identity.
  const onSnapshotRef = useRef(onSnapshot);
  useEffect(() => {
    onSnapshotRef.current = onSnapshot;
  });

  useEffect(() => {
    if (!enabled) return;

    let live = true;
    let raf = 0;
    let lastVideoTime = -1;

    // FPS tracking
    let frames = 0;
    let fpsWindow = performance.now();
    let currentFps = 0;

    // Hold-last-valid state
    let smoothedLandmarks: HandLandmark[] = [];
    let smoothedHands: ParsedHandResult[] = [];
    let heldHands: ParsedHandResult[] = [];
    let heldPose: PoseLandmark[] | null = null;
    let lastDetectedAt = 0;
    let lastHandedness = "";

    const EMPTY: TrackingEngineSnapshot = {
      hands: [],
      pose: null,
      handDetected: false,
      poseDetected: false,
      primaryLandmarks: [],
      primaryHandedness: "",
      fps: 0,
      error: "",
    };

    const run = async () => {
      let handDetector: Awaited<ReturnType<typeof initializeHandLandmarker>>;
      let poseDetector: Awaited<ReturnType<typeof initializePoseLandmarker>> | null = null;

      try {
        handDetector = await initializeHandLandmarker();
      } catch (err) {
        const error = err instanceof Error ? err.message : "HandLandmarker init failed";
        onSnapshotRef.current({ ...EMPTY, error });
        return;
      }

      try {
        poseDetector = await initializePoseLandmarker();
      } catch {
        // Pose is optional — continue with hands only
        console.warn("[TrackingEngine] PoseLandmarker unavailable; using hands only");
      }

      const tick = () => {
        if (!live) return;

        const video = videoRef?.current;
        if (!video || video.readyState < 2 || video.currentTime === lastVideoTime) {
          raf = requestAnimationFrame(tick);
          return;
        }
        lastVideoTime = video.currentTime;

        const now = performance.now();
        let rawHands: ParsedHandResult[] = [];
        let rawPose: PoseLandmark[] | null = null;
        let error = "";

        // ── Detect ──────────────────────────────────────────────────────────
        try {
          rawHands = parseHandResults(handDetector.detectForVideo(video, now));
        } catch (e) {
          error = e instanceof Error ? e.message : "Hand detection failed";
          console.warn("[TrackingEngine] detectForVideo (hands):", e);
        }

        if (poseDetector) {
          try {
            const poseResult = poseDetector.detectForVideo(video, now);
            const parsed = parsePoseResult(poseResult);
            if (parsed.length) rawPose = parsed;
          } catch {
            // non-fatal
          }
        }

        // ── Confidence gate ─────────────────────────────────────────────────
        const confidentHands = rawHands.filter((h) => h.confidence >= MIN_CONFIDENCE);

        // ── Hold-last-valid ─────────────────────────────────────────────────
        let activeHands: ParsedHandResult[];
        let activePose: PoseLandmark[] | null;

        if (confidentHands.length > 0) {
          lastDetectedAt = now;
          heldHands = confidentHands;
          heldPose = rawPose;
          activeHands = confidentHands;
          activePose = rawPose;
        } else if (now - lastDetectedAt < HOLD_MS) {
          // Still within hold window — keep last valid
          activeHands = heldHands;
          activePose = heldPose;
        } else {
          // Truly lost — clear
          activeHands = [];
          activePose = null;
          heldHands = [];
          heldPose = null;
          smoothedLandmarks = [];
          smoothedHands = [];
          lastHandedness = "";
        }

        // ── EMA smoothing on every tracked hand ─────────────────────────────
        smoothedHands = activeHands.map((hand, index) => {
          const previous =
            smoothedHands.find((item) => item.handedness === hand.handedness) ??
            smoothedHands[index];
          return {
            ...hand,
            landmarks: emaLandmarks(previous?.landmarks ?? [], hand.landmarks, EMA_ALPHA),
          };
        });

        const primary = smoothedHands[0] ?? null;
        if (primary) {
          smoothedLandmarks = primary.landmarks;
          lastHandedness = primary.handedness;
        }

        // ── FPS counter (update every 500 ms) ───────────────────────────────
        frames++;
        if (now - fpsWindow >= 500) {
          currentFps = (frames * 1000) / (now - fpsWindow);
          frames = 0;
          fpsWindow = now;
        }

        onSnapshotRef.current({
          hands: smoothedHands,
          pose: activePose,
          handDetected: smoothedHands.length > 0,
          poseDetected: Boolean(activePose?.length),
          primaryLandmarks: smoothedLandmarks,
          primaryHandedness: lastHandedness,
          fps: currentFps,
          error,
        });

        raf = requestAnimationFrame(tick);
      };

      tick();
    };

    void run();

    return () => {
      live = false;
      cancelAnimationFrame(raf);
      onSnapshotRef.current({ ...EMPTY });
    };
  }, [enabled, videoRef]);
}
