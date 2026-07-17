import { create } from "zustand";
export type CollaborationRole="mentor"|"mentee";
interface CollaborationState{sessionId:string;role:CollaborationRole;status:"offline"|"connecting"|"connected"|"error";participants:number;setSession:(id:string,role:CollaborationRole)=>void;setStatus:(status:CollaborationState["status"],participants?:number)=>void;leave:()=>void}
export const useCollaborationStore=create<CollaborationState>(set=>({sessionId:"",role:"mentor",status:"offline",participants:0,setSession:(sessionId,role)=>set({sessionId,role,status:"connecting"}),setStatus:(status,participants)=>set(s=>({status,participants:participants??s.participants})),leave:()=>set({sessionId:"",status:"offline",participants:0})}));
