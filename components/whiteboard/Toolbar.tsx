"use client";

import { motion } from "framer-motion";
import { useWhiteboardStore } from "@/store/whiteboardStore";
import type { WhiteboardTool } from "@/types/whiteboard";
import { useCanvasStore } from "@/store/canvasStore";
import { Undo2, Redo2, Trash2, Scan } from "lucide-react";
import { Button } from "@/components/ui/button";

const toolLabels: Array<{ value: WhiteboardTool; label: string }> = [
  { value: "brush", label: "Brush" },
  { value: "pencil", label: "Pencil" },
  { value: "marker", label: "Marker" },
  { value: "highlighter", label: "Highlighter" },
  { value: "line", label: "Line" },
  { value: "rectangle", label: "Rectangle" },
  { value: "circle", label: "Circle" },
  { value: "arrow", label: "Arrow" },
  { value: "eraser", label: "Eraser" },
  { value: "pointer", label: "Pointer" },
];

export function Toolbar() {
  const tool = useWhiteboardStore((state) => state.tool);
  const setTool = useWhiteboardStore((state) => state.setTool);
  const undo = useCanvasStore((s) => s.undo), redo = useCanvasStore((s) => s.redo), clear = useCanvasStore((s) => s.clear);
  const canUndo = useCanvasStore((s) => s.strokes.length>0), canRedo = useCanvasStore((s) => s.redoStack.length>0);
  const resetViewport = useWhiteboardStore((s) => s.resetViewport);

  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: "easeOut" }}
      className="rounded-[1.75rem] border border-border/80 bg-background/90 p-5 shadow-sm"
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-sm uppercase tracking-[0.24em] text-slate-500">Tool palette</p>
          <p className="mt-2 text-lg font-semibold text-slate-950">Choose a drawing mode</p>
        </div>
        <div className="flex flex-wrap gap-3">
          {toolLabels.map((item) => (
            <Button
              key={item.value}
              variant={tool === item.value ? "default" : "outline"}
              size="sm"
              onClick={() => setTool(item.value)}
            >
              {item.label}
            </Button>
          ))}
          <Button variant="outline" size="sm" onClick={undo} disabled={!canUndo} aria-label="Undo"><Undo2 size={16}/></Button>
          <Button variant="outline" size="sm" onClick={redo} disabled={!canRedo} aria-label="Redo"><Redo2 size={16}/></Button>
          <Button variant="outline" size="sm" onClick={clear} disabled={!canUndo} aria-label="Clear canvas"><Trash2 size={16}/> Clear</Button>
          <Button variant="outline" size="sm" onClick={resetViewport} aria-label="Reset pan and zoom"><Scan size={16}/> Reset view</Button>
        </div>
      </div>
    </motion.div>
  );
}
