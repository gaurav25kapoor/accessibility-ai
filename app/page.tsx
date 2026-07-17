"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Sparkles, ShieldCheck, Fingerprint, Monitor } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";

const features = [
  {
    title: "Gesture-based canvas",
    description: "Sketch without touch and keep interactions clean, responsive, and accessible.",
    icon: Fingerprint,
  },
  {
    title: "Real-time translation",
    description: "Convert sign language to clear text with live confidence feedback.",
    icon: Monitor,
  },
  {
    title: "Accessible controls",
    description: "Large touch targets, keyboard-friendly navigation, and clear focus states.",
    icon: ShieldCheck,
  },
];

const highlights = [
  {
    title: "Air Gesture Whiteboard",
    description: "A fluid gesture workspace with auto-save, live status, and export-ready drawing.",
    href: "/whiteboard",
  },
  {
    title: "Sign Language Interpreter",
    description: "A clean interpreter UI with confidence score, transcript history, and language support.",
    href: "/sign-interpreter",
  },
];

export default function HomePage() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: "easeOut" }}
      className="space-y-10"
    >
      <section className="overflow-hidden rounded-[2rem] border border-border/80 bg-card/90 p-8 shadow-[0_40px_120px_-50px_rgba(15,23,42,0.12)] backdrop-blur-xl sm:p-12">
        <div className="absolute inset-x-0 top-0 h-48 bg-gradient-to-b from-primary/15 to-transparent opacity-70" aria-hidden="true" />
        <div className="relative grid gap-10 lg:grid-cols-[1.2fr_0.9fr] lg:items-center">
          <div className="space-y-6">
            <Badge>Premium accessible AI</Badge>
            <h1 className="max-w-3xl text-4xl font-semibold tracking-tight text-slate-950 sm:text-5xl">
              Build inclusive experiences with gesture-first AI.
            </h1>
            <p className="max-w-2xl text-base leading-8 text-slate-600 sm:text-lg">
              Accessibility AI brings a modern air gesture whiteboard and sign language interpreter together in one polished interface that feels premium and intuitive.
            </p>
            <div className="flex flex-col gap-3 sm:flex-row">
              <Button asChild size="lg">
                <Link href="/whiteboard">Start Whiteboard</Link>
              </Button>
              <Button asChild variant="outline" size="lg">
                <Link href="/sign-interpreter">Open Interpreter</Link>
              </Button>
            </div>
          </div>

          <div className="rounded-[2rem] bg-slate-950/95 p-6 text-slate-50 shadow-2xl ring-1 ring-white/10 sm:p-8">
            <div className="flex items-center justify-between gap-4">
              <div>
                <p className="text-sm uppercase tracking-[0.24em] text-slate-400">Live Accessibility Lab</p>
                <h2 className="mt-3 text-2xl font-semibold">Workspace designed for everyone.</h2>
              </div>
              <Sparkles className="h-9 w-9 text-amber-400" />
            </div>
            <div className="mt-6 grid gap-3">
              <div className="rounded-[1.5rem] bg-white/10 p-4">
                <p className="text-sm text-slate-400">Gesture feedback</p>
                <p className="mt-2 text-lg font-medium text-white">Smooth tracking, subtle guidance, clear outcomes.</p>
              </div>
              <div className="rounded-[1.5rem] bg-white/10 p-4">
                <p className="text-sm text-slate-400">Language assistance</p>
                <p className="mt-2 text-lg font-medium text-white">Confidence scores and transcripts make results simple.</p>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="grid gap-6 xl:grid-cols-[1.3fr_0.8fr]">
        <div className="space-y-6">
          <div className="grid gap-4 md:grid-cols-3">
            {features.map(({ title, description, icon: Icon }) => (
              <Card key={title} className="group overflow-hidden">
                <div className="space-y-4">
                  <div className="inline-flex h-11 w-11 items-center justify-center rounded-2xl bg-primary/10 text-primary transition-all group-hover:scale-[1.02]">
                    <Icon size={20} />
                  </div>
                  <CardTitle>{title}</CardTitle>
                  <CardDescription>{description}</CardDescription>
                </div>
              </Card>
            ))}
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            {highlights.map(({ title, description, href }) => (
              <Card key={title} className="group flex flex-col justify-between gap-6 transition hover:-translate-y-1 hover:shadow-[0_18px_60px_-30px_rgba(15,23,42,0.2)]">
                <div>
                  <CardTitle>{title}</CardTitle>
                  <CardDescription>{description}</CardDescription>
                </div>
                <Button asChild variant="outline" className="mt-2" size="sm">
                  <Link href={href}>Open</Link>
                </Button>
              </Card>
            ))}
          </div>
        </div>

        <Card className="rounded-[2rem] border-border/80 bg-background/95 p-6 shadow-xl">
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-sm uppercase tracking-[0.24em] text-slate-500">Feature highlights</p>
              <h2 className="mt-2 text-2xl font-semibold text-slate-950">Built for modern accessibility workflows.</h2>
            </div>
            <ShieldCheck className="mt-1 h-8 w-8 text-primary" />
          </div>
          <Separator className="my-6" />
          <div className="space-y-4">
            <div className="rounded-3xl bg-slate-50 p-4">
              <p className="text-sm text-slate-500">Touch-friendly controls</p>
              <p className="mt-1 text-base font-medium text-slate-700">Large buttons, generous spacing, and clear labels for every action.</p>
            </div>
            <div className="rounded-3xl bg-slate-50 p-4">
              <p className="text-sm text-slate-500">Fast workflow</p>
              <p className="mt-1 text-base font-medium text-slate-700">Launch the whiteboard or interpreter instantly with minimal distraction.</p>
            </div>
            <div className="rounded-3xl bg-slate-50 p-4">
              <p className="text-sm text-slate-500">High contrast support</p>
              <p className="mt-1 text-base font-medium text-slate-700">Clear visual hierarchy and screen reader friendly markup throughout.</p>
            </div>
          </div>
        </Card>
      </section>
    </motion.div>
  );
}
