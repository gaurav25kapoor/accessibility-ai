"use client";

import type { ChangeEvent } from "react";
import { cn } from "@/lib/utils";

interface SliderProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  onValueChange: (value: number) => void;
  className?: string;
}

export function Slider({ value, min, max, step = 1, onValueChange, className }: SliderProps) {
  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    onValueChange(Number(event.target.value));
  };

  return (
    <div className={cn("space-y-2", className)}>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={handleChange}
        className="h-2 w-full cursor-pointer appearance-none rounded-full bg-slate-200 accent-primary"
      />
      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>{min}px</span>
        <span>{value}px</span>
        <span>{max}px</span>
      </div>
    </div>
  );
}
