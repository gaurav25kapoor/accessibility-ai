"use client";
import { useEffect,useRef } from "react";
import { useCanvasStore } from "@/store/canvasStore";
import { useCollaborationStore } from "@/store/collaborationStore";

export function useWhiteboardCollaboration(){const sessionId=useCollaborationStore(s=>s.sessionId),setStatus=useCollaborationStore(s=>s.setStatus);const clientId=useRef(crypto.randomUUID()),revision=useRef(0),remote=useRef(false);
  useEffect(()=>{if(!sessionId)return;let live=true,pushTimer=0;setStatus("connecting");const endpoint=`/api/whiteboard/${encodeURIComponent(sessionId)}`;
    const pull=async()=>{try{const response=await fetch(`${endpoint}?clientId=${clientId.current}`,{cache:"no-store"});if(!response.ok)throw new Error("Sync failed");const data=await response.json() as {revision:number;strokes:ReturnType<typeof useCanvasStore.getState>["strokes"];participants:number};const local=useCanvasStore.getState().strokes;if(data.revision===0&&local.length){const created=await fetch(endpoint,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({clientId:clientId.current,strokes:local})});const result=await created.json() as {revision:number;participants:number};revision.current=result.revision;setStatus("connected",result.participants);return}if(data.revision>revision.current){revision.current=data.revision;remote.current=true;useCanvasStore.getState().replaceDocument(data.strokes,undefined,true);queueMicrotask(()=>{remote.current=false})}setStatus("connected",data.participants)}catch{if(live)setStatus("error")}};
    void pull();const interval=window.setInterval(pull,500);
    const unsubscribe=useCanvasStore.subscribe(state=>{if(remote.current)return;window.clearTimeout(pushTimer);pushTimer=window.setTimeout(async()=>{try{const response=await fetch(endpoint,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({clientId:clientId.current,strokes:state.strokes})});if(!response.ok)throw new Error();const data=await response.json() as {revision:number;participants:number};revision.current=data.revision;setStatus("connected",data.participants)}catch{setStatus("error")}},120)});
    return()=>{live=false;window.clearInterval(interval);window.clearTimeout(pushTimer);unsubscribe()};
  },[sessionId,setStatus]);
}
