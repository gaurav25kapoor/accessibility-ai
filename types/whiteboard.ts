export type WhiteboardTool =
  | "pointer" | "brush" | "pencil" | "marker" | "highlighter"
  | "line" | "rectangle" | "circle" | "arrow" | "eraser";

export type TrackingState = "idle" | "tracking" | "ready" | "drawing" | "paused" | "finished";
export type GestureLabel = "pinch" | "index-finger" | "open-palm" | "peace" | "thumbs-up" | "fist" | "swipe-left" | "swipe-right" | "unknown";

export interface CanvasPoint { x: number; y: number; timestamp: number }
export interface Stroke {
  id: string;
  tool: WhiteboardTool;
  color: string;
  width: number;
  points: CanvasPoint[];
  timestamp: number;
}

export interface ReplayFrame {
  timestamp: number;
  action: "commit" | "erase" | "undo" | "redo" | "clear" | "sync";
  strokes: Stroke[];
}

export interface WhiteboardDocument {
  version: 1;
  updatedAt: number;
  strokes: Stroke[];
  replay: ReplayFrame[];
}

export interface HandLandmark { x: number; y: number; z: number }
export interface FingerDiagnostics {
  thumbExtended: boolean;
  indexExtended: boolean;
  middleExtended: boolean;
  ringExtended: boolean;
  pinkyExtended: boolean;
  pinchDistance: number;
  palmSize: number;
  pinchRatio: number;
  angles: {
    thumbMcp: number; thumbIp: number;
    indexPip: number; indexDip: number;
    middlePip: number; middleDip: number;
    ringPip: number; ringDip: number;
    pinkyPip: number; pinkyDip: number;
  };
  candidate: GestureLabel;
  stableFrames: number;
}
export interface TrackingSnapshot {
  landmarks: HandLandmark[];
  detected: boolean;
  handedness: string;
  confidence: number;
  fps: number;
  error: string;
}
