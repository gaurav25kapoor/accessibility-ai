import type { Stroke } from "@/types/whiteboard";

export const dynamic="force-dynamic";
interface SessionSnapshot{revision:number;strokes:Stroke[];updatedAt:number;clients:Map<string,number>}
const globalSessions=globalThis as typeof globalThis&{__whiteboardSessions?:Map<string,SessionSnapshot>};
const sessions=globalSessions.__whiteboardSessions??=new Map();
const validId=(value:string)=>/^[a-zA-Z0-9_-]{3,64}$/.test(value);
const cleanClients=(session:SessionSnapshot)=>{const cutoff=Date.now()-10_000;for(const[id,lastSeen]of session.clients)if(lastSeen<cutoff)session.clients.delete(id)};

export async function GET(request:Request,{params}:{params:Promise<{sessionId:string}>}){const{sessionId}=await params;if(!validId(sessionId))return Response.json({error:"Invalid session"},{status:400});const clientId=new URL(request.url).searchParams.get("clientId")??"anonymous";let session=sessions.get(sessionId);if(!session){session={revision:0,strokes:[],updatedAt:Date.now(),clients:new Map()};sessions.set(sessionId,session)}session.clients.set(clientId,Date.now());cleanClients(session);return Response.json({revision:session.revision,strokes:session.strokes,updatedAt:session.updatedAt,participants:session.clients.size},{headers:{"Cache-Control":"no-store"}})}
export async function PUT(request:Request,{params}:{params:Promise<{sessionId:string}>}){const{sessionId}=await params;if(!validId(sessionId))return Response.json({error:"Invalid session"},{status:400});const body=await request.json() as {clientId?:string;strokes?:Stroke[]};if(!body.clientId||!Array.isArray(body.strokes)||body.strokes.length>10_000)return Response.json({error:"Invalid document"},{status:400});const session=sessions.get(sessionId)??{revision:0,strokes:[],updatedAt:Date.now(),clients:new Map<string,number>()};session.revision++;session.strokes=body.strokes;session.updatedAt=Date.now();session.clients.set(body.clientId,Date.now());cleanClients(session);sessions.set(sessionId,session);return Response.json({revision:session.revision,participants:session.clients.size})}
