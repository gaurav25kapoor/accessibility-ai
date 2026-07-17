"use client";

import { useWhiteboardStore } from "@/store/whiteboardStore";
import { motion } from "framer-motion";

export const WHITEBOARD_COLORS = ["#10B981", "#2563EB", "#8B5CF6", "#F59E0B", "#EF4444", "#0EA5E9"];

export function ColorPalette() {
  const brushColor = useWhiteboardStore((state) => state.brushColor);
  const setBrushColor = useWhiteboardStore((state) => state.setBrushColor);

  return (
    <motion.section
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: "easeOut" }}
      className="rounded-[2rem] border border-border/80 bg-background/90 p-5 shadow-sm"
    >
      <div>
        <p className="text-sm uppercase tracking-[0.24em] text-slate-500">Color palette</p>
        <h2 className="mt-2 text-xl font-semibold text-slate-950">Choose your stroke</h2>
      </div>
      <div className="mt-5 grid grid-cols-3 gap-3 sm:grid-cols-6">
        {WHITEBOARD_COLORS.map((color) => (
          <button
            key={color}
            type="button"
            onClick={() => setBrushColor(color)}
            aria-label={`Select color ${color}`}
            className={`relative h-14 w-full rounded-3xl border-2 transition duration-200 ${
              brushColor === color ? "border-slate-950 shadow-lg shadow-slate-950/20 ring-4 ring-slate-950/10" : "border-transparent"
            }`}
            style={{ backgroundColor: color }}
          >
            {brushColor === color ? <span className="absolute inset-x-3 bottom-2 h-1 rounded-full bg-white/90 shadow-sm" /> : null}
          </button>
        ))}
      </div>
      <label className="mt-4 flex items-center justify-between rounded-2xl border border-border p-3 text-sm text-slate-700">Custom color
        <input type="color" value={brushColor} onChange={(e)=>setBrushColor(e.target.value)} className="h-10 w-14 cursor-pointer rounded" />
      </label>
    </motion.section>
  );
}
