"use client";

import type { RefObject } from "react";
import { Camera, CameraOff, RotateCcw } from "lucide-react";
import { useCamera } from "@/hooks/useCamera";
import { useRef, useEffect } from "react";
import { useHandTracking } from "@/hooks/useHandTracking";
import { useWhiteboardStore } from "@/store/whiteboardStore";
import { useCanvasStore } from "@/store/canvasStore";

const DEBUG = process.env.NEXT_PUBLIC_DEBUG === "true";

interface CameraComponentProps {
  videoRef?: RefObject<HTMLVideoElement | null>;
  label?: string;
  enableHandTracking?: boolean;
}

export default function CameraComponent({
  videoRef: externalVideoRef,
  label = "Live camera",
  enableHandTracking = true,
}: CameraComponentProps) {
  const {
    videoRef,
    isActive,
    permissionState,
    facingMode,
    devices,
    error,
    startCamera,
    stopCamera,
    switchCamera,
    requestPermissions,
  } = useCamera(externalVideoRef);

  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  useHandTracking(videoRef, enableHandTracking && isActive);
  const landmarks = useWhiteboardStore((s) => s.landmarks);
  const active = useWhiteboardStore((s) => s.handDetected);
  const fps = useWhiteboardStore((s) => s.fps);
  const continueDrawing = useWhiteboardStore((s) => s.continueDrawing);
  const handleStart = async () => {
    continueDrawing();
    await startCamera();
  };
  const handleStop = () => {
    const canvas = useCanvasStore.getState();
    if (canvas.currentStroke) canvas.finishStroke();
    useWhiteboardStore.getState().setDrawing(false);
    stopCamera();
  };

  useEffect(() => {
    let raf = 0;
    const canvasEl = overlayRef.current;
    const videoEl = videoRef.current;
    if (!canvasEl || !videoEl) return;

    const ctx = canvasEl.getContext("2d");
    if (!ctx) return;

    const pixelRatio = window.devicePixelRatio || 1;

    // sizing will be handled inside the draw loop using local refs

    const connections: [number, number][] = [
      [0, 1], [1, 2], [2, 3], [3, 4],
      [0, 5], [5, 6], [6, 7], [7, 8],
      [5, 9], [9, 10], [10, 11], [11, 12],
      [9, 13], [13, 14], [14, 15], [15, 16],
      [13, 17], [17, 18], [18, 19], [19, 20],
      [0, 17]
    ];

    function draw() {
      const c = overlayRef.current;
      const v = videoRef.current;
      if (!c || !v) {
        raf = requestAnimationFrame(draw);
        return;
      }

      const ctx2 = c.getContext("2d");
      if (!ctx2) {
        raf = requestAnimationFrame(draw);
        return;
      }

      const rect = v.getBoundingClientRect();
      const w = Math.max(1, Math.floor(rect.width * pixelRatio));
      const h = Math.max(1, Math.floor(rect.height * pixelRatio));
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
      ctx2.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      ctx2.clearRect(0, 0, c.width, c.height);

      if (!active || !landmarks || landmarks.length === 0) {
        raf = requestAnimationFrame(draw);
        return;
      }

      // rect already computed above

      // draw connections
      ctx2.lineWidth = 2;
      ctx2.strokeStyle = "rgba(16,185,129,0.9)";
      connections.forEach(([a, b]) => {
        const A = landmarks[a];
        const B = landmarks[b];
        if (!A || !B) return;
        ctx2.beginPath();
        ctx2.moveTo(A.x * rect.width, A.y * rect.height);
        ctx2.lineTo(B.x * rect.width, B.y * rect.height);
        ctx2.stroke();
      });

      // draw points
      landmarks.forEach((lm, i) => {
        const x = lm.x * rect.width;
        const y = lm.y * rect.height;
        ctx2.beginPath();
        ctx2.fillStyle = i === 8 ? "#ffcc00" : "#10B981"; // highlight index fingertip
        ctx2.arc(x, y, i === 8 ? 6 : 4, 0, Math.PI * 2);
        ctx2.fill();
      });

      if (DEBUG) {
        ctx2.fillStyle = "rgba(255,255,255,0.9)";
        ctx2.font = "12px sans-serif";
        ctx2.fillText(`${Math.round(fps)} FPS`, 8, 16);
      }

      raf = requestAnimationFrame(draw);
    }

    draw();

    return () => cancelAnimationFrame(raf);
  }, [videoRef, overlayRef, landmarks, active, fps]);

  return (
    <div className="space-y-4">
      <div className="relative overflow-hidden rounded-3xl border border-border/80 bg-slate-950">
        <video ref={videoRef} autoPlay playsInline muted className="aspect-[4/3] w-full scale-x-[-1] bg-black object-cover" />
        <canvas ref={overlayRef} className="pointer-events-none absolute left-0 top-0 h-full w-full scale-x-[-1]" />
      </div>

      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="text-sm font-medium text-slate-700">{label}</p>
          <p className="text-xs text-slate-500">
            {isActive ? "Camera active" : permissionState === "denied" ? "Permission denied" : "Awaiting camera permission"}
          </p>
        </div>
        <span
          className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-semibold ${
            isActive ? "bg-emerald-100 text-emerald-700" : "bg-slate-100 text-slate-600"
          }`}
        >
          {isActive ? "Live" : "Idle"}
        </span>
      </div>

      {error ? (
        <p className="rounded-3xl bg-destructive/10 px-4 py-3 text-sm text-destructive">{error}</p>
      ) : null}

      <div className="grid gap-3 sm:grid-cols-2">
        <button
          type="button"
          onClick={handleStart}
          className="inline-flex h-12 items-center justify-center gap-2 rounded-3xl bg-primary px-4 text-sm font-semibold text-white transition hover:bg-primary/90"
        >
          <Camera size={16} />
          Start
        </button>
        <button
          type="button"
          onClick={handleStop}
          className="inline-flex h-12 items-center justify-center gap-2 rounded-3xl border border-border/80 bg-slate-100 px-4 text-sm font-semibold text-slate-700 transition hover:bg-slate-200"
        >
          <CameraOff size={16} />
          Stop
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <button
          type="button"
          onClick={switchCamera}
          className="inline-flex h-12 items-center justify-center gap-2 rounded-3xl border border-border/80 bg-white px-4 text-sm font-semibold text-slate-900 transition hover:bg-slate-100"
        >
          <RotateCcw size={16} />
          Switch
        </button>
        <button
          type="button"
          onClick={requestPermissions}
          className="inline-flex h-12 items-center justify-center gap-2 rounded-3xl border border-border/80 bg-slate-950 px-4 text-sm font-semibold text-white transition hover:bg-slate-900"
        >
          {devices.length ? devices.length : "No cameras"}
        </button>
      </div>

      <div className="rounded-3xl bg-slate-950/90 p-3 text-sm text-slate-300">
        <p>Facing: {facingMode}</p>
      </div>
    </div>
  );
}
