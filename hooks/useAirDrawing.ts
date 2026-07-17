"use client";
import { useEffect,useRef } from "react";
import { analyzeHandGeometry } from "@/lib/ai/gestures/recognizer";
import { WHITEBOARD_COLORS } from "@/components/whiteboard/ColorPalette";
import { useCanvasStore } from "@/store/canvasStore";
import { useWhiteboardStore } from "@/store/whiteboardStore";
import type { CanvasPoint,GestureLabel } from "@/types/whiteboard";

const SHAPE_TOOLS=["line","rectangle","circle","arrow"];
const SWIPE_THRESHOLD=.24;
const SWIPE_WINDOW_MS=460;
const SWIPE_COOLDOWN_MS=850;

export function useAirDrawing(canvasRef:React.RefObject<HTMLCanvasElement|null>){
  const landmarks=useWhiteboardStore(s=>s.landmarks),detected=useWhiteboardStore(s=>s.handDetected),finished=useWhiteboardStore(s=>s.finished);
  const drawing=useRef(false),previousPoint=useRef<CanvasPoint|null>(null),smoothedCursor=useRef<CanvasPoint|null>(null);
  const pinchActive=useRef(false),candidate=useRef<GestureLabel>("unknown"),stableFrames=useRef(0),stableGesture=useRef<GestureLabel>("unknown");
  const finishHoldStart=useRef(0),lastAction=useRef(0),swipeHistory=useRef<{x:number;y:number;t:number}[]>([]);

  useEffect(()=>{const ui=useWhiteboardStore.getState(),canvas=useCanvasStore.getState();
    const stopDrawing=()=>{if(drawing.current)canvas.finishStroke();drawing.current=false;previousPoint.current=null;ui.setDrawing(false)};
    if(!detected||landmarks.length!==21){stopDrawing();pinchActive.current=false;candidate.current="unknown";stableFrames.current=0;stableGesture.current="unknown";finishHoldStart.current=0;smoothedCursor.current=null;ui.setFinishProgress(0);ui.setCursor(0,0,false);ui.setGestureDiagnostics(null);ui.setGesture("unknown",0,"tracking");return}
    if(finished){stopDrawing();return}

    const now=performance.now(),tip=landmarks[8];
    const raw:CanvasPoint={x:1-tip.x,y:tip.y,timestamp:now};
    const previousCursor=smoothedCursor.current;
    const screenPoint:CanvasPoint=previousCursor?{...raw,x:previousCursor.x+.32*(raw.x-previousCursor.x),y:previousCursor.y+.32*(raw.y-previousCursor.y)}:raw;
    smoothedCursor.current=screenPoint;ui.setCursor(screenPoint.x,screenPoint.y,true);
    const rect=canvasRef.current?.getBoundingClientRect();
    const point:CanvasPoint=rect?{x:(screenPoint.x*rect.width-ui.panX)/ui.zoom/rect.width,y:(screenPoint.y*rect.height-ui.panY)/ui.zoom/rect.height,timestamp:now}:screenPoint;

    const geometry=analyzeHandGeometry(landmarks,pinchActive.current);
    if(!geometry)return;
    pinchActive.current=geometry.diagnostics.candidate==="pinch";
    const rawGesture=geometry.diagnostics.candidate;
    if(rawGesture===candidate.current)stableFrames.current+=1;else{candidate.current=rawGesture;stableFrames.current=1}
    if(stableFrames.current>=15&&stableGesture.current!==rawGesture){
      const previous=stableGesture.current;
      stableGesture.current=rawGesture;
      console.debug(`[whiteboard] gesture state: ${previous} -> ${rawGesture} (${stableFrames.current} frames)`);
    }
    ui.setGestureDiagnostics({...geometry.diagnostics,stableFrames:stableFrames.current});
    let gesture=stableGesture.current;

    swipeHistory.current=[...swipeHistory.current.filter(v=>now-v.t<SWIPE_WINDOW_MS),{x:screenPoint.x,y:screenPoint.y,t:now}];
    const first=swipeHistory.current[0];
    if(first&&now-lastAction.current>SWIPE_COOLDOWN_MS&&Math.abs(screenPoint.x-first.x)>SWIPE_THRESHOLD&&Math.abs(screenPoint.y-first.y)<.18){
      const direction=screenPoint.x-first.x<0?-1:1;
      gesture=direction<0?"swipe-left":"swipe-right";
      const index=WHITEBOARD_COLORS.indexOf(ui.brushColor.toUpperCase());
      const currentIndex=index>=0?index:0;
      ui.setBrushColor(WHITEBOARD_COLORS[(currentIndex+direction+WHITEBOARD_COLORS.length)%WHITEBOARD_COLORS.length]);
      lastAction.current=now;
      swipeHistory.current=[];
      stopDrawing();
    }

    if(rawGesture==="thumbs-up"){
      if(!finishHoldStart.current){finishHoldStart.current=now;console.debug("[whiteboard] Thumbs Up hold started")}
      const holdDuration=now-finishHoldStart.current;
      ui.setFinishProgress(Math.min(1,holdDuration/1500));
      if(gesture==="thumbs-up"&&holdDuration>=1500){stopDrawing();console.debug("[whiteboard] Thumbs Up hold completed; finishing session");ui.finish();return}
    }else if(finishHoldStart.current){
      console.debug("[whiteboard] Thumbs Up hold cancelled");
      finishHoldStart.current=0;
      ui.setFinishProgress(0);
    }

    ui.setGesture(gesture,geometry.confidence,gesture==="pinch"?"drawing":gesture==="open-palm"?"paused":"ready");
    if(gesture==="peace"){stopDrawing();canvas.eraseAt(point,Math.max(.012,ui.brushSize/(canvasRef.current?.clientWidth??800)));return}
    if(gesture!=="pinch"){stopDrawing();return}

    if(!drawing.current){canvas.startStroke(ui.tool==="pointer"?"brush":ui.tool,ui.brushColor,ui.brushSize,point);drawing.current=true;previousPoint.current=point;ui.setDrawing(true);return}
    const previous=previousPoint.current;
    if(previous){const distance=Math.hypot(point.x-previous.x,point.y-previous.y),elapsed=Math.max(1,point.timestamp-previous.timestamp);if(distance<.001||distance/elapsed>.003)return}
    if(SHAPE_TOOLS.includes(ui.tool)){const start=canvas.currentStroke?.points[0];if(start)canvas.setCurrentPoints([start,point])}else canvas.addPoint(point);
    previousPoint.current=point;
  },[landmarks,detected,finished,canvasRef]);

  useEffect(()=>()=>{if(drawing.current)useCanvasStore.getState().finishStroke()},[]);
}
