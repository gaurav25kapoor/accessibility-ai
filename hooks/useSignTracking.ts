"use client";

/**
 * useSignTracking — Sign Interpreter hand + pose tracking.
 *
 * Thin adapter over useTrackingEngine (the single shared MediaPipe loop).
 * Re-exports the TrackingEngineSnapshot as SignTrackingSnapshot so that
 * SignInterpreterPanel needs no import changes.
 */

import { useTrackingEngine, type TrackingEngineSnapshot } from "./useTrackingEngine";

/** Alias kept for backward compatibility with SignInterpreterPanel. */
export type SignTrackingSnapshot = TrackingEngineSnapshot;

export function useSignTracking(
  videoRef: React.RefObject<HTMLVideoElement | null> | null,
  enabled: boolean,
  onResult: (snapshot: SignTrackingSnapshot) => void,
): void {
  useTrackingEngine(videoRef, enabled, onResult);
}
