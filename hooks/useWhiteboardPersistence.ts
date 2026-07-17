"use client";
import { useEffect } from "react";
import { useCanvasStore } from "@/store/canvasStore";
import type { WhiteboardDocument } from "@/types/whiteboard";

const STORAGE_KEY="accessibility-ai:whiteboard:v1";
export function useWhiteboardPersistence(){
  useEffect(()=>{
    try{const saved=localStorage.getItem(STORAGE_KEY);if(saved){const document=JSON.parse(saved) as WhiteboardDocument;if(document.version===1&&Array.isArray(document.strokes))useCanvasStore.getState().replaceDocument(document.strokes,document.replay??[])}}catch(error){console.warn("Unable to restore whiteboard",error)}
    let timer=0;
    const unsubscribe=useCanvasStore.subscribe(state=>{window.clearTimeout(timer);timer=window.setTimeout(()=>{const document:WhiteboardDocument={version:1,updatedAt:Date.now(),strokes:state.strokes,replay:state.replay};try{localStorage.setItem(STORAGE_KEY,JSON.stringify(document))}catch(error){console.warn("Unable to persist whiteboard",error)}},250)});
    return()=>{unsubscribe();window.clearTimeout(timer)};
  },[]);
}
