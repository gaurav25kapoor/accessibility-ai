export interface PoseLandmark {
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export type SpeechStatus = "idle" | "playing" | "paused" | "stopped";
