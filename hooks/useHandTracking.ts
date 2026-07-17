"use client";

/**
 * useHandTracking — Whiteboard hand tracking.
 *
 * Delegates to useTrackingEngine (the single shared MediaPipe loop)
 * and writes the smoothed primary-hand result into whiteboardStore.
 * The Whiteboard only needs ONE hand; pose is ignored here.
 */

import { useCallback } from "react";
import { useTrackingEngine, type TrackingEngineSnapshot } from "./useTrackingEngine";
import { useWhiteboardStore } from "@/store/whiteboardStore";

export function useHandTracking(
  videoRef: React.RefObject<HTMLVideoElement | null> | null,
  enabled = true,
) {
  const setTracking = useWhiteboardStore((s) => s.setTracking);

  const onSnapshot = useCallback(
    (snap: TrackingEngineSnapshot) => {
      if (snap.handDetected) {
        setTracking({
          landmarks: snap.primaryLandmarks,
          handedness: snap.primaryHandedness,
          handDetected: true,
          fps: snap.fps,
          trackingError: snap.error,
        });
      } else {
        setTracking({
          landmarks: [],
          handDetected: false,
          handedness: "—",
          fps: snap.fps,
          trackingError: snap.error,
        });
      }
    },
    [setTracking],
  );

  useTrackingEngine(videoRef, enabled, onSnapshot);
}
