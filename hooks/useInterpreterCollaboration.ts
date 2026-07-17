"use client";

import { useEffect, useRef } from "react";
import { useCollaborationStore } from "@/store/collaborationStore";
import { useInterpreterStore, type InterpreterRemoteState } from "@/store/interpreterStore";

export function useInterpreterCollaboration() {
  const sessionId = useCollaborationStore((state) => state.sessionId);
  const setStatus = useCollaborationStore((state) => state.setStatus);
  const clientId = useRef(crypto.randomUUID());
  const revision = useRef(0);
  const remote = useRef(false);

  useEffect(() => {
    if (!sessionId) return;

    let live = true;
    let pushTimer = 0;
    const endpoint = `/api/interpreter/${encodeURIComponent(sessionId)}`;
    setStatus("connecting");

    const snapshot = (): InterpreterRemoteState => {
      const state = useInterpreterStore.getState();
      return {
        prediction: state.prediction,
        confidence: state.confidence,
        sentence: state.sentence,
        history: state.history,
        speechStatus: state.speechStatus,
        updatedAt: state.updatedAt || Date.now(),
      };
    };

    const pull = async () => {
      try {
        const response = await fetch(`${endpoint}?clientId=${clientId.current}`, { cache: "no-store" });
        if (!response.ok) throw new Error("Interpreter sync failed");
        const data = await response.json() as { revision: number; state: InterpreterRemoteState; participants: number };

        if (data.revision === 0 && snapshot().updatedAt) {
          const created = await fetch(endpoint, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ clientId: clientId.current, state: snapshot() }),
          });
          const result = await created.json() as { revision: number; participants: number };
          revision.current = result.revision;
          setStatus("connected", result.participants);
          return;
        }

        if (data.revision > revision.current) {
          revision.current = data.revision;
          remote.current = true;
          useInterpreterStore.getState().replaceRemoteState(data.state);
          queueMicrotask(() => {
            remote.current = false;
          });
        }

        setStatus("connected", data.participants);
      } catch {
        if (live) setStatus("error");
      }
    };

    void pull();
    const interval = window.setInterval(pull, 500);
    const unsubscribe = useInterpreterStore.subscribe(() => {
      if (remote.current) return;
      window.clearTimeout(pushTimer);
      pushTimer = window.setTimeout(async () => {
        try {
          const response = await fetch(endpoint, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ clientId: clientId.current, state: snapshot() }),
          });
          if (!response.ok) throw new Error("Interpreter sync failed");
          const data = await response.json() as { revision: number; participants: number };
          revision.current = data.revision;
          setStatus("connected", data.participants);
        } catch {
          setStatus("error");
        }
      }, 120);
    });

    return () => {
      live = false;
      window.clearInterval(interval);
      window.clearTimeout(pushTimer);
      unsubscribe();
    };
  }, [sessionId, setStatus]);
}
