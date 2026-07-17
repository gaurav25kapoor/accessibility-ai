"use client";

import { motion } from "framer-motion";
import { useCallback, useRef, useState } from "react";
import { WhiteboardHeader } from "@/components/whiteboard/WhiteboardHeader";
import { Toolbar } from "@/components/whiteboard/Toolbar";
import { DrawingCanvas } from "@/components/whiteboard/DrawingCanvas";
import { CameraPanel } from "@/components/whiteboard/CameraPanel";
import { GestureStatus } from "@/components/whiteboard/GestureStatus";
import { BrushControls } from "@/components/whiteboard/BrushControls";
import { ColorPalette } from "@/components/whiteboard/ColorPalette";
import { ExportButton } from "@/components/whiteboard/ExportButton";
import { CollaborationPanel } from "@/components/whiteboard/CollaborationPanel";
import { useWhiteboardPersistence } from "@/hooks/useWhiteboardPersistence";
import { useWhiteboardCollaboration } from "@/hooks/useWhiteboardCollaboration";
import type { CanvasExportFormat } from "@/hooks/useCanvas";

export default function WhiteboardPage() {
  useWhiteboardPersistence();
  useWhiteboardCollaboration();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [exportCanvasCallback, setExportCanvasCallback] = useState<((format?: CanvasExportFormat) => string | null) | null>(null);

  const handleCanvasReady = useCallback((exportCanvas: (format?: CanvasExportFormat) => string | null) => {
    setExportCanvasCallback(() => exportCanvas);
  }, []);

  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: "easeOut" }}
      className="space-y-8"
    >
      <WhiteboardHeader exportReady={Boolean(exportCanvasCallback)} />

      <div className="grid gap-6 xl:grid-cols-[1.7fr_0.95fr]">
        <div className="space-y-6">
          <Toolbar />
          <DrawingCanvas onCanvasReady={handleCanvasReady} />
        </div>

        <div className="grid gap-6">
          <CameraPanel videoRef={videoRef} />
          <GestureStatus />
          <CollaborationPanel />
          <div className="rounded-[2rem] border border-border/80 bg-background/90 p-0 shadow-sm">
            <div className="grid gap-6 p-6">
              <BrushControls />
              <ColorPalette />
              <ExportButton exportCanvas={exportCanvasCallback} />
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
