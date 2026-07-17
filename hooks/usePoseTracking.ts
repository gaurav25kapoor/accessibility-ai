"use client";

import { useEffect } from "react";
import { initializePoseLandmarker, parsePoseResult } from "@/lib/ai/mediapipe/poseTracker";
import type { PoseLandmark } from "@/types/interpreter";

export function usePoseTracking(
  videoRef: React.RefObject<HTMLVideoElement | null> | null,
  enabled = true,
  onResult?: (landmarks: PoseLandmark[] | null) => void,
) {
  useEffect(() => {
    let live = true;
    let raf = 0;

    const run = async () => {
      try {
        const detector = await initializePoseLandmarker();

        const tick = async () => {
          if (!live) {
            return;
          }

          const video = videoRef?.current;
          if (enabled && video && video.readyState >= 2) {
            try {
              const result = await detector.detectForVideo(video, performance.now());
              const landmarks = parsePoseResult(result);
              onResult?.(landmarks.length ? landmarks : null);
            } catch {
              onResult?.(null);
            }
          }

          raf = requestAnimationFrame(tick);
        };

        tick();
      } catch {
        onResult?.(null);
      }
    };

    run();

    return () => {
      live = false;
      cancelAnimationFrame(raf);
      onResult?.(null);
    };
  }, [videoRef, enabled, onResult]);
}
