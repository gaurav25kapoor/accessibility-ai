"use client";

import { motion } from "framer-motion";
import { Badge } from "@/components/ui/badge";
import { Sparkles } from "lucide-react";

interface WhiteboardHeaderProps {
  exportReady: boolean;
}

export function WhiteboardHeader({ exportReady }: WhiteboardHeaderProps) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: "easeOut" }}
      className="overflow-hidden rounded-[2rem] border border-border/80 bg-card/90 p-8 shadow-[0_30px_60px_-40px_rgba(15,23,42,0.25)] backdrop-blur-xl"
    >
      <div className="relative overflow-hidden rounded-[2rem] bg-white/90 p-8 shadow-sm ring-1 ring-slate-200/70 backdrop-blur-xl">
        <div className="absolute inset-x-0 top-0 h-40 bg-gradient-to-b from-primary/20 to-transparent opacity-80" aria-hidden="true" />
        <div className="relative grid gap-6 lg:grid-cols-[1.1fr_0.9fr] lg:items-center">
          <div className="space-y-4">
            <Badge>Air Gesture Whiteboard</Badge>
            <h1 className="text-3xl font-semibold tracking-tight text-slate-950 sm:text-4xl">
              A premium gesture canvas built for accessibility.
            </h1>
            <p className="max-w-2xl text-sm leading-7 text-slate-600 sm:text-base">
              Draw with air gestures, control strokes with your hand, and export polished visuals from a modern responsive workspace.
            </p>
          </div>
          <div className="rounded-[1.75rem] border border-border/80 bg-slate-950/95 p-5 text-white shadow-lg shadow-slate-950/10">
            <div className="flex items-center justify-between gap-3">
              <div>
                <p className="text-sm uppercase tracking-[0.24em] text-slate-400">Session status</p>
                <p className="mt-2 text-lg font-semibold text-white">Ready to capture</p>
              </div>
              <Sparkles className="h-10 w-10 text-amber-300" />
            </div>
            <div className="mt-6 rounded-[1.5rem] bg-slate-900/90 p-4">
              <p className="text-xs uppercase tracking-[0.24em] text-slate-500">Export status</p>
              <p className="mt-2 text-base font-medium text-white">
                {exportReady ? "Artwork ready to download" : "No export yet"}
              </p>
            </div>
          </div>
        </div>
      </div>
    </motion.section>
  );
}
