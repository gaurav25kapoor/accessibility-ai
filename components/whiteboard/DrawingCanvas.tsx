"use client";

import { motion } from "framer-motion";
import { useEffect } from "react";
import { useWhiteboardStore } from "@/store/whiteboardStore";
import { useCanvas } from "@/hooks/useCanvas";
import type { CanvasExportFormat } from "@/hooks/useCanvas";
import { useAirDrawing } from "@/hooks/useAirDrawing";

interface DrawingCanvasProps {
  onCanvasReady: (exportCanvas: (format?: CanvasExportFormat) => string | null) => void;
}

export function DrawingCanvas({ onCanvasReady }: DrawingCanvasProps) {
  const brushColor = useWhiteboardStore((state) => state.brushColor);
  const brushSize = useWhiteboardStore((state) => state.brushSize);
  const tool = useWhiteboardStore((state) => state.tool);
  const setIsDrawing = useWhiteboardStore((state) => state.setDrawing);
  const cursorX = useWhiteboardStore((s) => s.cursorX);
  const cursorY = useWhiteboardStore((s) => s.cursorY);
  const cursorVisible = useWhiteboardStore((s) => s.cursorVisible);

  const { canvasRef, exportCanvas, handlePointerDown, handlePointerMove, handlePointerUp, handleWheel } = useCanvas({
    brushColor,
    brushSize,
    tool,
  });

  // enable air drawing when a video feed is provided
  useAirDrawing(canvasRef);

  useEffect(() => {
    onCanvasReady(exportCanvas);
  }, [exportCanvas, onCanvasReady]);

  return (
    <motion.section
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="overflow-hidden rounded-[2rem] border border-border/80 bg-slate-950/95 shadow-xl"
    >
      <div className="border-b border-border/80 bg-slate-950/90 px-6 py-5 text-slate-50">
        <div className="flex flex-col gap-1">
          <p className="text-xs uppercase tracking-[0.24em] text-slate-400">Drawing canvas</p>
          <p className="text-lg font-semibold">Gesture-enabled board</p>
        </div>
      </div>
      <div className="space-y-4 p-6">
        <p className="text-sm leading-6 text-slate-400">
          Use the toolbar to select a tool, then draw with touch or air gestures while your camera is active.
        </p>
        <div className="relative h-[520px] rounded-[2rem] border border-white/10 bg-slate-950">
          <canvas
            ref={canvasRef}
            aria-label="Air gesture drawing canvas"
            onPointerDown={(event) => {
              setIsDrawing(true);
              handlePointerDown(event);
            }}
            onPointerMove={handlePointerMove}
            onPointerUp={(event) => {
              setIsDrawing(false);
              handlePointerUp(event);
            }}
            onPointerCancel={(event) => {
              setIsDrawing(false);
              handlePointerUp(event);
            }}
            onWheel={handleWheel}
            className="h-full w-full touch-none rounded-[2rem] bg-transparent"
          />
          {cursorVisible ? <span aria-hidden className="pointer-events-none absolute rounded-full border-2 shadow-lg" style={{left:`${cursorX*100}%`,top:`${cursorY*100}%`,width:Math.max(10,brushSize),height:Math.max(10,brushSize),borderColor:brushColor,transform:"translate(-50%,-50%)"}} /> : null}
        </div>
      </div>
      <div className="border-t border-border/80 bg-slate-950/90 px-6 py-4 text-slate-300">
        <p className="text-sm">
          Tool: <span className="font-semibold text-slate-50">{tool}</span> • Color: <span className="font-semibold text-slate-50">{brushColor}</span> • Size: <span className="font-semibold text-slate-50">{brushSize}px</span>
        </p>
      </div>
    </motion.section>
  );
}
