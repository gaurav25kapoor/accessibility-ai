"use client";
import { FilesetResolver, HandLandmarker, type HandLandmarkerResult } from "@mediapipe/tasks-vision";
import type { HandLandmark } from "@/types/whiteboard";

const VERSION="0.10.35";
let instance:Promise<HandLandmarker>|null=null;
export interface ParsedHandResult {
  landmarks: HandLandmark[];
  handedness: string;
  confidence: number;
}

async function chooseModelAsset(candidates: string[]) {
  for (const url of candidates) {
    try {
      const resp = await fetch(url, { method: "HEAD", cache: "no-store" });
      if (resp.ok) return url;
      const r = await fetch(url, { headers: { Range: "bytes=0-0" }, cache: "no-store" });
      if (r.ok || r.status === 206) return url;
    } catch (_err) {
      // ignore and try next
    }
  }
  return null;
}

export function initializeHandLandmarker() {
  if (instance) return instance;
  instance = (async () => {
    const wasmBase = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/wasm`;
    console.debug("HandLandmarker: resolving fileset", wasmBase);
    const vision = await FilesetResolver.forVisionTasks(wasmBase);

    const modelCandidates = [
      // Local copy (downloaded to public/mediapipe/ – no CDN required)
      "/mediapipe/hand_landmarker.task",
      // Corrected GCS URL as CDN fallback
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    ];
    const modelAsset = (await chooseModelAsset(modelCandidates)) ?? modelCandidates[0];

    const options = {
      baseOptions: { modelAssetPath: modelAsset, delegate: "GPU" as const },
      runningMode: "VIDEO" as const,
      numHands: 2,
      minHandDetectionConfidence: 0.65,
      minHandPresenceConfidence: 0.6,
      minTrackingConfidence: 0.6,
    };

    try {
      console.debug("HandLandmarker: creating with GPU delegate; modelAsset=", modelAsset);
      return await HandLandmarker.createFromOptions(vision, options);
    } catch (gpuErr) {
      console.warn("HandLandmarker: GPU delegate failed, falling back to CPU", gpuErr);
      try {
        return await HandLandmarker.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: "CPU" } });
      } catch (cpuErr) {
        console.error("HandLandmarker: CPU delegate failed", cpuErr);
        throw new Error(`HandLandmarker creation failed (GPU: ${String(gpuErr)}; CPU: ${String(cpuErr)})`);
      }
    }
  })();
  return instance;
}

export function parseHandResults(result:HandLandmarkerResult): ParsedHandResult[] {
  return result.landmarks.map((landmarks,index)=>{
    const category=result.handedness[index]?.[0];
    return {landmarks:landmarks.map(({x,y,z}):HandLandmark=>({x,y,z})),handedness:category?.categoryName??"Unknown",confidence:category?.score??0};
  }).sort((a,b)=>b.confidence-a.confidence);
}

export function parseHandResult(result:HandLandmarkerResult){
  return parseHandResults(result)[0]??null;
}
