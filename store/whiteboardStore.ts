import { create } from "zustand";
import type { FingerDiagnostics, GestureLabel, HandLandmark, TrackingState, WhiteboardTool } from "@/types/whiteboard";

interface WhiteboardState {
  tool: WhiteboardTool; brushColor: string; brushSize: number; isDrawing: boolean;
  cursorX: number; cursorY: number; cursorVisible: boolean;
  trackingState: TrackingState; gesture: GestureLabel; gestureConfidence: number;
  gestureDiagnostics: FingerDiagnostics | null;
  finishProgress: number;
  landmarks: HandLandmark[]; handDetected: boolean; handedness: string; fps: number; trackingError: string;
  finished: boolean; exportDialogOpen: boolean;
  zoom: number; panX: number; panY: number;
  setTool: (v: WhiteboardTool) => void; setBrushColor: (v: string) => void; setBrushSize: (v: number) => void;
  setDrawing: (v: boolean) => void; setCursor: (x: number, y: number, visible?: boolean) => void;
  setTracking: (v: Partial<Pick<WhiteboardState,"landmarks"|"handDetected"|"handedness"|"fps"|"trackingError">>) => void;
  setGesture: (gesture: GestureLabel, confidence: number, state: TrackingState) => void;
  setGestureDiagnostics: (value: FingerDiagnostics | null) => void;
  setFinishProgress: (value: number) => void;
  setViewport: (zoom: number, panX: number, panY: number) => void;
  resetViewport: () => void;
  finish: () => void; continueDrawing: () => void; setExportDialogOpen: (v: boolean) => void;
}
export const useWhiteboardStore = create<WhiteboardState>((set) => ({
  tool:"brush", brushColor:"#10B981", brushSize:6, isDrawing:false, cursorX:0, cursorY:0, cursorVisible:false,
  trackingState:"idle", gesture:"unknown", gestureConfidence:0, gestureDiagnostics:null, finishProgress:0, landmarks:[], handDetected:false, handedness:"—", fps:0, trackingError:"", finished:false, exportDialogOpen:false, zoom:1, panX:0, panY:0,
  setTool:(tool)=>set({tool}), setBrushColor:(brushColor)=>set({brushColor}), setBrushSize:(brushSize)=>set({brushSize}),
  setDrawing:(isDrawing)=>set({isDrawing}), setCursor:(cursorX,cursorY,cursorVisible=true)=>set({cursorX,cursorY,cursorVisible}),
  setTracking:(value)=>set(value), setGesture:(gesture,gestureConfidence,trackingState)=>set({gesture,gestureConfidence,trackingState}),
  setGestureDiagnostics:(gestureDiagnostics)=>set({gestureDiagnostics}),
  setFinishProgress:(finishProgress)=>set({finishProgress}),
  setViewport:(zoom,panX,panY)=>set({zoom:Math.max(.5,Math.min(4,zoom)),panX,panY}),
  resetViewport:()=>set({zoom:1,panX:0,panY:0}),
  finish:()=>set({finished:true,trackingState:"finished",isDrawing:false,finishProgress:1,exportDialogOpen:true}),
  continueDrawing:()=>set({finished:false,trackingState:"ready",finishProgress:0,exportDialogOpen:false}), setExportDialogOpen:(exportDialogOpen)=>set({exportDialogOpen}),
}));
