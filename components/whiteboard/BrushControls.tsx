"use client";

import { useWhiteboardStore } from "@/store/whiteboardStore";
import { motion } from "framer-motion";
import { Slider } from "@/components/ui/slider";

export function BrushControls() {
  const brushSize = useWhiteboardStore((state) => state.brushSize);
  const setBrushSize = useWhiteboardStore((state) => state.setBrushSize);

  return (
    <motion.section
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: "easeOut" }}
      className="rounded-[2rem] border border-border/80 bg-background/90 p-5 shadow-sm"
    >
      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="text-sm uppercase tracking-[0.24em] text-slate-500">Brush controls</p>
          <h2 className="mt-2 text-xl font-semibold text-slate-950">Size & pressure</h2>
        </div>
      </div>
      <div className="mt-5 space-y-4">
        <div className="rounded-[1.75rem] border border-border/80 bg-white/90 p-4">
          <div className="flex items-center justify-between gap-4">
            <p className="text-sm font-medium text-slate-700">Brush size</p>
            <p className="text-sm font-semibold text-slate-950">{brushSize}px</p>
          </div>
          <div className="mt-4">
            <Slider value={brushSize} min={2} max={24} onValueChange={(value) => setBrushSize(value as number)} />
          </div>
        </div>
      </div>
    </motion.section>
  );
}
