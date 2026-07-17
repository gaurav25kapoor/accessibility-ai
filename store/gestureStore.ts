import { create } from "zustand";

export type GestureLabel =
  | "index-finger"
  | "fist"
  | "peace"
  | "thumbs-up"
  | "open-palm"
  | "point-left"
  | "point-right"
  | "swipe-left"
  | "swipe-right"
  | "unknown";

export interface GestureState {
  label: GestureLabel;
  confidence: number;
  description: string;
  active: boolean;
}

interface GestureStoreState {
  gesture: GestureState;
  setGesture: (gesture: Partial<GestureState>) => void;
}

export const useGestureStore = create<GestureStoreState>((set) => ({
  gesture: {
    label: "unknown",
    confidence: 0,
    description: "No gesture recognized.",
    active: false,
  },
  setGesture: (gesture) => set((state) => ({ gesture: { ...state.gesture, ...gesture } })),
}));
