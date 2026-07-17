import { create } from "zustand";
import type { CanvasPoint, ReplayFrame, Stroke, WhiteboardTool } from "@/types/whiteboard";

interface CanvasState {
  strokes: Stroke[]; redoStack: Stroke[]; currentStroke: Stroke | null; replay: ReplayFrame[];
  startStroke: (tool: WhiteboardTool, color: string, width: number, point: CanvasPoint) => void;
  addPoint: (point: CanvasPoint) => void; setCurrentPoints: (points: CanvasPoint[]) => void;
  finishStroke: () => void; cancelStroke: () => void; eraseAt: (point: CanvasPoint, radius: number) => void;
  undo: () => void; redo: () => void; clear: () => void;
  replaceDocument: (strokes: Stroke[], replay?: ReplayFrame[], recordSync?: boolean) => void;
}
const distanceToSegment=(p:CanvasPoint,a:CanvasPoint,b:CanvasPoint)=>{const dx=b.x-a.x,dy=b.y-a.y,length=dx*dx+dy*dy,t=length?Math.max(0,Math.min(1,((p.x-a.x)*dx+(p.y-a.y)*dy)/length)):0;return Math.hypot(p.x-(a.x+t*dx),p.y-(a.y+t*dy))};
const hit=(stroke:Stroke,p:CanvasPoint,radius:number)=>stroke.points.some((point,i)=>i===0?Math.hypot(point.x-p.x,point.y-p.y)<=radius:distanceToSegment(p,stroke.points[i-1],point)<=radius);
const frame=(action:ReplayFrame["action"],strokes:Stroke[]):ReplayFrame=>({timestamp:Date.now(),action,strokes});
export const useCanvasStore=create<CanvasState>((set)=>({
  strokes:[],redoStack:[],currentStroke:null,replay:[],
  startStroke:(tool,color,width,point)=>set({currentStroke:{id:crypto.randomUUID(),tool,color,width,points:[point],timestamp:Date.now()},redoStack:[]}),
  addPoint:(point)=>set(s=>s.currentStroke?{currentStroke:{...s.currentStroke,points:[...s.currentStroke.points,point]}}:s),
  setCurrentPoints:(points)=>set(s=>s.currentStroke?{currentStroke:{...s.currentStroke,points}}:s),
  finishStroke:()=>set(s=>{if(!s.currentStroke)return s;const strokes=[...s.strokes,s.currentStroke];return{strokes,currentStroke:null,replay:[...s.replay,frame("commit",strokes)]}}),
  cancelStroke:()=>set({currentStroke:null}),
  eraseAt:(point,radius)=>set(s=>{const strokes=s.strokes.filter(stroke=>!hit(stroke,point,radius));if(strokes.length===s.strokes.length)return s;return{strokes,redoStack:[],replay:[...s.replay,frame("erase",strokes)]}}),
  undo:()=>set(s=>{if(!s.strokes.length)return s;const strokes=s.strokes.slice(0,-1);return{strokes,redoStack:[s.strokes.at(-1)!,...s.redoStack],replay:[...s.replay,frame("undo",strokes)]}}),
  redo:()=>set(s=>{if(!s.redoStack.length)return s;const strokes=[...s.strokes,s.redoStack[0]];return{strokes,redoStack:s.redoStack.slice(1),replay:[...s.replay,frame("redo",strokes)]}}),
  clear:()=>set(s=>({strokes:[],redoStack:[...s.strokes],currentStroke:null,replay:[...s.replay,frame("clear",[])]})),
  replaceDocument:(strokes,replay=[],recordSync=false)=>set(s=>({strokes,redoStack:[],currentStroke:null,replay:recordSync?[...s.replay,frame("sync",strokes)]:replay})),
}));
