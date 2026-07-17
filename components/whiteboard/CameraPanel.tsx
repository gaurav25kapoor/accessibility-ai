"use client";

import { motion } from "framer-motion";
import CameraComponent from "@/components/camera/Camera";
import { useWhiteboardStore } from "@/store/whiteboardStore";

interface CameraPanelProps {
  videoRef?: React.RefObject<HTMLVideoElement | null>;
}

export function CameraPanel({ videoRef }: CameraPanelProps) {
  const handDetected = useWhiteboardStore((state) => state.handDetected);

  return (
    <motion.section
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: "easeOut" }}
      className="rounded-[2rem] border border-border/80 bg-background/90 p-5 shadow-sm"
    >
      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="text-sm uppercase tracking-[0.24em] text-slate-500">Camera preview</p>
          <h2 className="mt-2 text-xl font-semibold text-slate-950">Tracking feed</h2>
        </div>
        <span className={`rounded-full px-3 py-1 text-sm font-semibold ${handDetected ? "bg-emerald-100 text-emerald-700" : "bg-slate-100 text-slate-700"}`}>
          {handDetected ? "Hand tracking on" : "Waiting for camera"}
        </span>
      </div>
      <div className="mt-6">
        <CameraComponent videoRef={videoRef} label="Gesture camera feed" />
      </div>
    </motion.section>
  );
}
