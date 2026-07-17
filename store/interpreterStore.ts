import { create } from "zustand";

export interface InterpreterHistoryItem {
  id: string;
  label: string;
  confidence: number;
  timestamp: number;
  spoken: boolean;
}

export interface InterpreterRemoteState {
  prediction: string;
  confidence: number;
  sentence: string;
  history: InterpreterHistoryItem[];
  speechStatus: "idle" | "playing" | "paused" | "stopped";
  updatedAt: number;
}

interface InterpreterState extends InterpreterRemoteState {
  words: string[];
  redoStack: string[];
  setPrediction: (prediction: string, confidence: number) => void;
  appendWord: (word: string, confidence: number, spoken: boolean) => void;
  undo: () => void;
  redo: () => void;
  clear: () => void;
  setSpeechStatus: (speechStatus: InterpreterRemoteState["speechStatus"]) => void;
  replaceRemoteState: (state: InterpreterRemoteState) => void;
}

const MAX_WORDS = 60;
const punctuate = (words: string[]) => {
  if (!words.length) return "";
  return words.join(" ").replace(/\s+/g, " ").trim();
};

export const useInterpreterStore = create<InterpreterState>((set) => ({
  prediction: "",
  confidence: 0,
  sentence: "",
  words: [],
  redoStack: [],
  history: [],
  speechStatus: "idle",
  updatedAt: 0,
  setPrediction: (prediction, confidence) => set({ prediction, confidence, updatedAt: Date.now() }),
  appendWord: (word, confidence, spoken) => set((state) => {
    const normalized = word.trim().replace(/\s+/g, " ");
    if (!normalized || state.words[state.words.length - 1] === normalized) return state;
    const words = [...state.words, normalized].slice(-MAX_WORDS);
    return {
      words,
      redoStack: [],
      sentence: punctuate(words),
      prediction: normalized,
      confidence,
      history: [
        ...state.history,
        { id: crypto.randomUUID(), label: normalized, confidence, timestamp: Date.now(), spoken },
      ].slice(-MAX_WORDS),
      updatedAt: Date.now(),
    };
  }),
  undo: () => set((state) => {
    const removed = state.words[state.words.length - 1];
    const words = state.words.slice(0, -1);
    return {
      words,
      redoStack: removed ? [removed, ...state.redoStack].slice(0, MAX_WORDS) : state.redoStack,
      sentence: punctuate(words),
      updatedAt: Date.now(),
    };
  }),
  redo: () => set((state) => {
    const [restored, ...redoStack] = state.redoStack;
    if (!restored) return state;
    const words = [...state.words, restored].slice(-MAX_WORDS);
    return {
      words,
      redoStack,
      sentence: punctuate(words),
      updatedAt: Date.now(),
    };
  }),
  clear: () => set({ words: [], redoStack: [], sentence: "", history: [], updatedAt: Date.now() }),
  setSpeechStatus: (speechStatus) => set({ speechStatus, updatedAt: Date.now() }),
  replaceRemoteState: (state) => set({
    ...state,
    words: state.sentence.replace(/[.!?]$/g, "").split(" ").filter(Boolean),
    redoStack: [],
  }),
}));
