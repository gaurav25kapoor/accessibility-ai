"use client";

import { FilesetResolver, PoseLandmarker, type PoseLandmarkerResult } from "@mediapipe/tasks-vision";
import type { PoseLandmark } from "@/types/interpreter";

const VERSION = "0.10.35";
let poseLandmarkerInstance: Promise<PoseLandmarker> | null = null;
type PoseResultWithLandmarks = PoseLandmarkerResult & {
  landmarks?: unknown;
  poseLandmarks?: unknown;
  pose_landmarks?: unknown;
};
type RawPoseLandmark = {
  x?: number;
  y?: number;
  z?: number;
  visibility?: number;
  presence?: number;
};

async function chooseModelAsset(candidates: string[]) {
  for (const url of candidates) {
    try {
      const resp = await fetch(url, { method: "HEAD", cache: "no-store" });
      if (resp.ok) return url;
      const r = await fetch(url, { headers: { Range: "bytes=0-0" }, cache: "no-store" });
      if (r.ok || r.status === 206) return url;
    } catch (_err) {
      // ignore and continue
    }
  }
  return null;
}

export function initializePoseLandmarker() {
  if (poseLandmarkerInstance) {
    return poseLandmarkerInstance;
  }

  poseLandmarkerInstance = (async () => {
    const wasmBase = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/wasm`;
    console.debug("PoseLandmarker: resolving fileset", wasmBase);
    const vision = await FilesetResolver.forVisionTasks(wasmBase);

    const modelCandidates = [
      // Local copy (downloaded to public/mediapipe/ – no CDN required)
      "/mediapipe/pose_landmarker_lite.task",
      // Corrected GCS URLs – the path requires a precision segment (float16/)
      // before the version number. The original URL was missing this segment.
      "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
      "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    ];
    const modelAsset = (await chooseModelAsset(modelCandidates)) ?? modelCandidates[0];

    const options = {
      baseOptions: {
        modelAssetPath: modelAsset,
        delegate: "GPU" as const,
      },
      runningMode: "VIDEO" as const,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
    };

    try {
      console.debug("PoseLandmarker: creating with GPU delegate; modelAsset=", modelAsset);
      return await PoseLandmarker.createFromOptions(vision, options);
    } catch (gpuErr) {
      console.warn("PoseLandmarker: GPU delegate failed, falling back to CPU", gpuErr);
      try {
        return await PoseLandmarker.createFromOptions(vision, {
          ...options,
          baseOptions: {
            ...options.baseOptions,
            delegate: "CPU" as const,
          },
        });
      } catch (cpuErr) {
        console.error("PoseLandmarker: CPU delegate failed", cpuErr);
        throw new Error(`PoseLandmarker creation failed (GPU: ${String(gpuErr)}; CPU: ${String(cpuErr)})`);
      }
    }
  })();

  return poseLandmarkerInstance;
}

export function parsePoseResult(result: PoseLandmarkerResult): PoseLandmark[] {
  const typedResult = result as PoseResultWithLandmarks;
  const rawLandmarks = typedResult.landmarks ?? typedResult.poseLandmarks ?? typedResult.pose_landmarks ?? [];
  const firstPose = Array.isArray(rawLandmarks) && Array.isArray(rawLandmarks[0]) ? rawLandmarks[0] : rawLandmarks;
  const normalized = Array.isArray(firstPose) ? firstPose : [];

  return normalized.slice(0, 33).map((landmark: RawPoseLandmark) => ({
    x: Number(landmark.x) || 0,
    y: Number(landmark.y) || 0,
    z: Number(landmark.z) || 0,
    visibility: Number(landmark.visibility ?? landmark.presence ?? 0) || 0,
  }));
}
