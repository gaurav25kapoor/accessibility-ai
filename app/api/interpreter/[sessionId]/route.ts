import type { InterpreterRemoteState } from "@/store/interpreterStore";

export const dynamic = "force-dynamic";

interface InterpreterSessionSnapshot {
  revision: number;
  state: InterpreterRemoteState;
  updatedAt: number;
  clients: Map<string, number>;
}

const globalSessions = globalThis as typeof globalThis & {
  __interpreterSessions?: Map<string, InterpreterSessionSnapshot>;
};
const sessions = globalSessions.__interpreterSessions ??= new Map();
const validId = (value: string) => /^[a-zA-Z0-9_-]{3,64}$/.test(value);
const cleanClients = (session: InterpreterSessionSnapshot) => {
  const cutoff = Date.now() - 10_000;
  for (const [id, lastSeen] of session.clients) {
    if (lastSeen < cutoff) session.clients.delete(id);
  }
};
const emptyState = (): InterpreterRemoteState => ({
  prediction: "",
  confidence: 0,
  sentence: "",
  history: [],
  speechStatus: "idle",
  updatedAt: Date.now(),
});

function sanitizeState(state: InterpreterRemoteState): InterpreterRemoteState | null {
  if (!state || typeof state !== "object") return null;
  const history = Array.isArray(state.history) ? state.history.slice(-60) : [];
  return {
    prediction: String(state.prediction ?? "").slice(0, 80),
    confidence: Math.max(0, Math.min(1, Number(state.confidence) || 0)),
    sentence: String(state.sentence ?? "").slice(0, 800),
    history: history.map((item) => ({
      id: String(item.id ?? crypto.randomUUID()).slice(0, 80),
      label: String(item.label ?? "").slice(0, 80),
      confidence: Math.max(0, Math.min(1, Number(item.confidence) || 0)),
      timestamp: Number(item.timestamp) || Date.now(),
      spoken: Boolean(item.spoken),
    })),
    speechStatus: ["idle", "playing", "paused", "stopped"].includes(state.speechStatus) ? state.speechStatus : "idle",
    updatedAt: Number(state.updatedAt) || Date.now(),
  };
}

export async function GET(request: Request, { params }: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await params;
  if (!validId(sessionId)) return Response.json({ error: "Invalid session" }, { status: 400 });
  const clientId = new URL(request.url).searchParams.get("clientId") ?? "anonymous";
  let session = sessions.get(sessionId);
  if (!session) {
    session = { revision: 0, state: emptyState(), updatedAt: Date.now(), clients: new Map() };
    sessions.set(sessionId, session);
  }
  session.clients.set(clientId, Date.now());
  cleanClients(session);
  return Response.json(
    { revision: session.revision, state: session.state, updatedAt: session.updatedAt, participants: session.clients.size },
    { headers: { "Cache-Control": "no-store" } },
  );
}

export async function PUT(request: Request, { params }: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await params;
  if (!validId(sessionId)) return Response.json({ error: "Invalid session" }, { status: 400 });
  const body = await request.json() as { clientId?: string; state?: InterpreterRemoteState };
  const state = body.state ? sanitizeState(body.state) : null;
  if (!body.clientId || !state) return Response.json({ error: "Invalid interpreter state" }, { status: 400 });
  const session = sessions.get(sessionId) ?? { revision: 0, state: emptyState(), updatedAt: Date.now(), clients: new Map<string, number>() };
  session.revision += 1;
  session.state = state;
  session.updatedAt = Date.now();
  session.clients.set(body.clientId, Date.now());
  cleanClients(session);
  sessions.set(sessionId, session);
  return Response.json({ revision: session.revision, participants: session.clients.size });
}
