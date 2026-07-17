"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import CameraComponent from "@/components/camera/Camera";
import { useSignTracking, type SignTrackingSnapshot } from "@/hooks/useSignTracking";
import { useInterpreterCollaboration } from "@/hooks/useInterpreterCollaboration";
import {
  buildSignFeatureFromHands,
  FEATURE_SIZE,
} from "@/lib/ai/sign-language/featureExtractor";
import {
  inferSignSequence,
  loadSignLanguageLabels,
  loadSignLanguageMetadata,
  loadSignLanguageModel,
  resetSignLanguageModel,
  type SignPrediction,
} from "@/lib/ai/sign-language/model";
import {
  getSpeechVoices,
  pauseSpeech,
  resumeSpeech,
  speakSentence,
  stopSpeech as cancelSpeech,
} from "@/lib/ai/sign-language/speech";
import { useCameraStore } from "@/store/cameraStore";
import {
  useCollaborationStore,
  type CollaborationRole,
} from "@/store/collaborationStore";
import { useInterpreterStore } from "@/store/interpreterStore";
import {
  AlertTriangle,
  Hand,
  Mic,
  MicOff,
  Pause,
  Play,
  RotateCcw,
  Settings,
  Square,
  Trash2,
  Undo2,
  Redo2,
  Wifi,
} from "lucide-react";

// ─── Debug flag (set NEXT_PUBLIC_DEBUG=true to enable) ───────────────────────
const DEBUG = process.env.NEXT_PUBLIC_DEBUG === "true";

// ─── Constants ────────────────────────────────────────────────────────────────
const SEQUENCE_LENGTH = 30;
/** Run inference every N frames instead of every frame. Lower = more responsive. */
const INFER_EVERY_N_FRAMES = 3;
const STABILITY_WINDOW = 7;
const STABLE_PREDICTION_COUNT = 4;
const STABLE_CONFIDENCE_FLOOR = 0.35;
const ADAPTIVE_CONFIDENCE_FLOOR = 0.2;
const ADAPTIVE_STABLE_COUNT = 5;
const ADAPTIVE_AVERAGE_CONFIDENCE = 0.2;
const ADAPTIVE_MIN_MARGIN = 0.01;
const COMMIT_COOLDOWN_MS = 1500;
const SETTINGS_KEY = "accessibility-ai.sign-interpreter.settings";

/** MediaPipe hand skeleton connections (21 landmarks, 0-indexed) */
const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// ─── Types ────────────────────────────────────────────────────────────────────
interface InterpreterSettings {
  confidenceThreshold: number;
  voiceEnabled: boolean;
  sentenceMode: boolean;
  voiceRate: number;
  voiceVolume: number;
  voicePitch: number;
  voiceURI: string;
  language: string;
  showFps: boolean;
  modelSelection: "auto" | "int8" | "fp32";
}

const DEFAULT_SETTINGS: InterpreterSettings = {
  confidenceThreshold: 0.35,
  voiceEnabled: true,
  sentenceMode: false,
  voiceRate: 0.95,
  voiceVolume: 1,
  voicePitch: 1,
  voiceURI: "",
  language: "en-US",
  showFps: true,
  modelSelection: "auto",
};

const loadSettings = (): InterpreterSettings => {
  if (typeof window === "undefined") return DEFAULT_SETTINGS;
  try {
    return {
      ...DEFAULT_SETTINGS,
      ...JSON.parse(window.localStorage.getItem(SETTINGS_KEY) ?? "{}"),
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
};

// ─── Helpers ──────────────────────────────────────────────────────────────────
interface PredictionVote {
  labelIndex: number;
  label: string;
  confidence: number;
  margin: number;
  probabilities: number[];
}

interface StableVote {
  labelIndex: number;
  label: string;
  count: number;
  consecutive: number;
  confidence: number;
  margin: number;
  averagedProbability: number;
  softmaxAgreement: boolean;
}

function majorityVote(items: PredictionVote[]): StableVote | null {
  if (!items.length) return null;
  const grouped = items.reduce<Record<string, { labelIndex: number; count: number; total: number; margin: number }>>(
    (acc, item) => {
      acc[item.label] ??= { labelIndex: item.labelIndex, count: 0, total: 0, margin: 0 };
      acc[item.label].count += 1;
      acc[item.label].total += item.confidence;
      acc[item.label].margin += item.margin;
      return acc;
    },
    {},
  );
  const [label, stats] = Object.entries(grouped).sort(
    (a, b) => b[1].count - a[1].count || b[1].total - a[1].total,
  )[0] ?? [];
  if (!stats) return null;

  let consecutive = 0;
  const averagedProbabilities = new Array(items[0]?.probabilities.length ?? 0).fill(0) as number[];
  for (const item of items) {
    item.probabilities.forEach((probability, index) => {
      averagedProbabilities[index] += probability / items.length;
    });
  }
  const averagedTopIndex = averagedProbabilities.length
    ? averagedProbabilities.reduce(
      (best, value, index) => (value > averagedProbabilities[best] ? index : best),
      0,
    )
    : -1;

  for (let index = items.length - 1; index >= 0; index -= 1) {
    if (items[index].label !== label) break;
    consecutive += 1;
  }

  return {
    labelIndex: stats.labelIndex,
    label,
    count: stats.count,
    consecutive,
    confidence: stats.total / stats.count,
    margin: stats.margin / stats.count,
    averagedProbability: averagedProbabilities[stats.labelIndex] ?? 0,
    softmaxAgreement: averagedTopIndex === stats.labelIndex,
  };
}

function formatPredictionLabel(label: string): string {
  const clean = label.replace(/^\s*\d+\.\s*/, "").replace(/\s+/g, " ").trim();
  if (!clean) return label;
  return clean.charAt(0).toUpperCase() + clean.slice(1);
}

function tensorStats(tensor: Float32Array) {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let sum = 0;
  for (let index = 0; index < tensor.length; index += 1) {
    const value = tensor[index];
    min = Math.min(min, value);
    max = Math.max(max, value);
    sum += value;
  }
  const mean = sum / tensor.length;
  let variance = 0;
  for (let index = 0; index < tensor.length; index += 1) {
    variance += (tensor[index] - mean) ** 2;
  }
  return {
    shape: [1, SEQUENCE_LENGTH, FEATURE_SIZE],
    min,
    max,
    mean,
    std: Math.sqrt(variance / tensor.length),
  };
}

// ─── Component ────────────────────────────────────────────────────────────────
export default function SignInterpreterPanel() {
  useInterpreterCollaboration();

  // ── Refs ──────────────────────────────────────────────────────────────────
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const sequenceRef = useRef<Float32Array[]>([]);
  const predictionWindowRef = useRef<PredictionVote[]>([]);
  const inferenceBusyRef = useRef(false);
  const frameCountRef = useRef(0);
  const lastCommitAtRef = useRef(0);
  const lastCommittedLabelRef = useRef("");
  const debugLoggedRef = useRef(false);
  const trackingRef = useRef<SignTrackingSnapshot | null>(null);

  // ── State ─────────────────────────────────────────────────────────────────
  const [settings, setSettings] = useState<InterpreterSettings>(loadSettings);
  const [labels, setLabels] = useState<string[]>([]);
  const [modelStatus, setModelStatus] = useState<"loading" | "ready" | "error">(
    "loading",
  );
  const [modelStatusText, setModelStatusText] = useState("Loading model…");
  const [modelLoadProgress, setModelLoadProgress] = useState(0);
  const [statusMessage, setStatusMessage] = useState(
    "Start the camera and hold a supported sign steady.",
  );
  const [currentPrediction, setCurrentPrediction] = useState<SignPrediction | null>(null);
  const [stablePrediction, setStablePrediction] = useState("");
  const [tracking, setTracking] = useState<SignTrackingSnapshot | null>(null);
  const [sequenceWindowSize, setSequenceWindowSize] = useState(0);
  const [latencyMs, setLatencyMs] = useState(0);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [sessionInput, setSessionInput] = useState("mentorship-live");

  // ── Store ─────────────────────────────────────────────────────────────────
  const cameraActive = useCameraStore((s) => s.isActive);
  const cameraError = useCameraStore((s) => s.error);
  const cameraPermission = useCameraStore((s) => s.permissionState);
  const sessionId = useCollaborationStore((s) => s.sessionId);
  const role = useCollaborationStore((s) => s.role);
  const collaborationStatus = useCollaborationStore((s) => s.status);
  const participants = useCollaborationStore((s) => s.participants);
  const setSession = useCollaborationStore((s) => s.setSession);
  const leaveSession = useCollaborationStore((s) => s.leave);
  const sentence = useInterpreterStore((s) => s.sentence);
  const history = useInterpreterStore((s) => s.history);
  const redoStack = useInterpreterStore((s) => s.redoStack);
  const speechStatus = useInterpreterStore((s) => s.speechStatus);
  const appendWord = useInterpreterStore((s) => s.appendWord);
  const undo = useInterpreterStore((s) => s.undo);
  const redo = useInterpreterStore((s) => s.redo);
  const clear = useInterpreterStore((s) => s.clear);
  const setPrediction = useInterpreterStore((s) => s.setPrediction);
  const setSpeechStatus = useInterpreterStore((s) => s.setSpeechStatus);

  // ── Settings ──────────────────────────────────────────────────────────────
  const updateSettings = useCallback((patch: Partial<InterpreterSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...patch };
      window.localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
      return next;
    });
  }, []);

  // ── ONNX model loading ────────────────────────────────────────────────────
  useEffect(() => {
    let live = true;
    const load = async () => {
      setModelStatus("loading");
      setModelStatusText("Loading model metadata…");
      setModelLoadProgress(10);
      const t0 = performance.now();
      try {
        setModelLoadProgress(20);
        const [metadata, loadedLabels] = await Promise.all([
          loadSignLanguageMetadata(),
          loadSignLanguageLabels(),
        ]);
        if (!live) return;
        setLabels(loadedLabels);
        setModelLoadProgress(50);
        setModelStatusText(`Labels loaded (${loadedLabels.length} classes). Loading ONNX…`);

        await loadSignLanguageModel();
        if (!live) return;

        const elapsed = Math.round(performance.now() - t0);
        const isInt8 = metadata.selectedModelUrl?.includes("int8") ?? false;
        setModelStatus("ready");
        setModelLoadProgress(100);
        setModelStatusText(
          `${isInt8 ? "INT8" : "FP32"} model ready · ${loadedLabels.length} labels · ${elapsed}ms`,
        );
      } catch (err) {
        if (!live) return;
        const msg = err instanceof Error ? err.message : "Unable to load ONNX model.";
        setModelStatus("error");
        setModelLoadProgress(0);
        setModelStatusText(`Load failed: ${msg}`);
        setStatusMessage(msg);
      }
    };
    void load();
    return () => { live = false; };
  }, []);

  // ── Model hot-swap on settings change ─────────────────────────────────────
  const prevModelSelection = useRef(settings.modelSelection);
  useEffect(() => {
    if (settings.modelSelection === prevModelSelection.current) return;
    prevModelSelection.current = settings.modelSelection;
    resetSignLanguageModel();
    setLabels([]);
    setModelStatus("loading");
    setModelStatusText("Switching model…");
    setModelLoadProgress(0);
    let live = true;
    const reload = async () => {
      try {
        const [metadata, loadedLabels] = await Promise.all([
          loadSignLanguageMetadata(),
          loadSignLanguageLabels(),
        ]);
        if (!live) return;
        setLabels(loadedLabels);
        setModelLoadProgress(50);
        await loadSignLanguageModel();
        if (!live) return;
        setModelStatus("ready");
        setModelLoadProgress(100);
        setModelStatusText(
          `${metadata.selectedModelUrl?.includes("int8") ? "INT8" : "FP32"} model ready · ${loadedLabels.length} labels`,
        );
      } catch (err) {
        if (!live) return;
        const msg = err instanceof Error ? err.message : "Model switch failed.";
        setModelStatus("error");
        setModelStatusText(msg);
      }
    };
    void reload();
    return () => { live = false; };
  }, [settings.modelSelection]);

  // ── TTS voices ────────────────────────────────────────────────────────────
  useEffect(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    let live = true;
    void getSpeechVoices().then((loadedVoices) => {
      if (live) setVoices(loadedVoices);
    });
    const load = () => setVoices(window.speechSynthesis.getVoices());
    window.speechSynthesis.addEventListener?.("voiceschanged", load);
    return () => {
      live = false;
      window.speechSynthesis.removeEventListener?.("voiceschanged", load);
    };
  }, []);

  const stopSpeech = useCallback(() => {
    cancelSpeech(setSpeechStatus);
  }, [setSpeechStatus]);

  const speakText = useCallback(
    async (text: string) => {
      return speakSentence(text, settings, setSpeechStatus);
    },
    [setSpeechStatus, settings],
  );


  // ── Shared tracking engine ────────────────────────────────────────────────
  const handleTracking = useCallback(
    (snap: SignTrackingSnapshot) => {
      trackingRef.current = snap;
      // Only trigger state update when fps changes to avoid extra renders
      if (snap.fps > 0 || snap.error) setTracking(snap);

      // Accumulate feature frames — missing channels produce zeros which
      // correctly represent "no hand/pose" in the 258-dim feature space.
      const feature = buildSignFeatureFromHands(snap.hands, snap.pose);
      const seq = sequenceRef.current;
      if (seq.length >= SEQUENCE_LENGTH) seq.shift();
      seq.push(feature);
      setSequenceWindowSize(seq.length);
    },
    [],
  );

  useSignTracking(videoRef, cameraActive, handleTracking);

  // ── Canvas skeleton overlay ───────────────────────────────────────────────
  // Drawn independently of React renders via rAF — zero-overhead.
  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const canvas = overlayRef.current;
      const video = videoRef.current;
      if (!canvas || !video) { raf = requestAnimationFrame(draw); return; }
      const ctx = canvas.getContext("2d");
      if (!ctx) { raf = requestAnimationFrame(draw); return; }

      const dpr = window.devicePixelRatio || 1;
      const rect = video.getBoundingClientRect();
      const w = Math.max(1, Math.floor(rect.width * dpr));
      const h = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      const snap = trackingRef.current;
      // Use smoothed primary landmarks from the engine
      const lms = snap?.primaryLandmarks;
      if (!lms?.length) { raf = requestAnimationFrame(draw); return; }

      // Skeleton connections
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "rgba(16,185,129,0.9)";
      for (const [a, b] of HAND_CONNECTIONS) {
        const A = lms[a], B = lms[b];
        if (!A || !B) continue;
        ctx.beginPath();
        // Video element has scale-x-[-1] applied via CSS — mirror coords
        ctx.moveTo((1 - A.x) * rect.width, A.y * rect.height);
        ctx.lineTo((1 - B.x) * rect.width, B.y * rect.height);
        ctx.stroke();
      }

      // Landmark dots
      for (let i = 0; i < lms.length; i++) {
        const lm = lms[i];
        if (!lm) continue;
        ctx.beginPath();
        ctx.fillStyle = i === 8 ? "#ffcc00" : "#10B981";
        ctx.arc((1 - lm.x) * rect.width, lm.y * rect.height, i === 8 ? 6 : 4, 0, Math.PI * 2);
        ctx.fill();
      }

      // FPS watermark (only in debug mode)
      if (DEBUG && snap?.fps) {
        ctx.font = "11px monospace";
        ctx.fillStyle = "rgba(255,255,255,0.7)";
        ctx.fillText(`${snap.fps.toFixed(0)} fps`, 8, 16);
      }

      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, []);

  // ── Inference loop ────────────────────────────────────────────────────────
  useEffect(() => {
    let live = true;
    let raf = 0;

    const loop = async () => {
      if (!live) return;
      const snap = trackingRef.current;

      // ── Status messages ──────────────────────────────────────────────────
      if (!cameraActive) {
        setStatusMessage(
          cameraPermission === "denied"
            ? "Camera permission denied. Please allow camera access."
            : "Start the camera to begin.",
        );
        raf = requestAnimationFrame(loop);
        return;
      }
      if (modelStatus === "loading") {
        setStatusMessage("Model is loading…");
        raf = requestAnimationFrame(loop);
        return;
      }
      if (modelStatus === "error") {
        setStatusMessage("Model failed to load. Check the console.");
        raf = requestAnimationFrame(loop);
        return;
      }
      if (!snap?.handDetected) {
        setStatusMessage("No hand detected. Hold your hand in view.");
        predictionWindowRef.current = [];
        lastCommittedLabelRef.current = "";
        setCurrentPrediction(null);
        raf = requestAnimationFrame(loop);
        return;
      }
      if (sequenceRef.current.length < SEQUENCE_LENGTH) {
        setStatusMessage(
          `Collecting frames… ${sequenceRef.current.length}/${SEQUENCE_LENGTH}`,
        );
        raf = requestAnimationFrame(loop);
        return;
      }

      // ── Throttle: run inference every N frames ──────────────────────────
      frameCountRef.current += 1;
      if (
        frameCountRef.current % INFER_EVERY_N_FRAMES !== 0 ||
        inferenceBusyRef.current ||
        !labels.length
      ) {
        raf = requestAnimationFrame(loop);
        return;
      }

      // ── Run inference ────────────────────────────────────────────────────
      inferenceBusyRef.current = true;
      try {
        const input = new Float32Array(SEQUENCE_LENGTH * FEATURE_SIZE);
        sequenceRef.current.forEach((frame, idx) =>
          input.set(frame, idx * FEATURE_SIZE),
        );
        const prediction = await inferSignSequence(input);
        if (!live) return;

        const label = formatPredictionLabel(labels[prediction.labelIndex] ?? prediction.label);
        const runnerUpConfidence = prediction.topK.find((item) => item.labelIndex !== prediction.labelIndex)?.confidence ?? 0;
        const margin = prediction.confidence - runnerUpConfidence;
        setCurrentPrediction({
          ...prediction,
          label,
          topK: prediction.topK.map((item) => ({
            ...item,
            label: formatPredictionLabel(labels[item.labelIndex] ?? item.label),
          })),
        });
        setPrediction(label, prediction.confidence);
        setLatencyMs(prediction.latencyMs);

        if (!debugLoggedRef.current) {
          debugLoggedRef.current = true;
          const stats = tensorStats(input);
          console.info("[SignInterpreter] Browser inference diagnostics", {
            tensorShape: stats.shape,
            tensorMin: stats.min,
            tensorMax: stats.max,
            tensorMean: stats.mean,
            tensorStd: stats.std,
            top5Logits: prediction.topKLogits,
            predictedIndex: prediction.labelIndex,
            mappedLabel: label,
            probability: prediction.confidence,
            chosenLabel: label,
            confidence: prediction.confidence,
          });
        }

        predictionWindowRef.current = [
          ...predictionWindowRef.current,
          {
            labelIndex: prediction.labelIndex,
            label,
            confidence: prediction.confidence,
            margin,
            probabilities: prediction.probabilities,
          },
        ].slice(-STABILITY_WINDOW);

        const stable = majorityVote(predictionWindowRef.current);
        const now = performance.now();
        const highConfidenceCommit =
          stable &&
          stable.count >= STABLE_PREDICTION_COUNT &&
          stable.confidence >= Math.max(STABLE_CONFIDENCE_FLOOR, settings.confidenceThreshold) &&
          stable.softmaxAgreement;
        const adaptiveCommit =
          stable &&
          prediction.confidence >= ADAPTIVE_CONFIDENCE_FLOOR &&
          stable.consecutive >= ADAPTIVE_STABLE_COUNT &&
          stable.averagedProbability >= ADAPTIVE_AVERAGE_CONFIDENCE &&
          stable.margin >= ADAPTIVE_MIN_MARGIN &&
          stable.softmaxAgreement;
        const canCommit =
          stable &&
          (highConfidenceCommit || adaptiveCommit) &&
          now - lastCommitAtRef.current >= COMMIT_COOLDOWN_MS &&
          stable.label !== lastCommittedLabelRef.current;

        if (canCommit && stable) {
          lastCommitAtRef.current = now;
          lastCommittedLabelRef.current = stable.label;
          predictionWindowRef.current = [];
          setStablePrediction(stable.label);
          const nextSentence = `${sentence.replace(/[.!?]$/g, "")} ${stable.label}`.trim();
          const spoken = settings.sentenceMode
            ? await speakText(nextSentence)
            : false;
          appendWord(stable.label, stable.confidence, spoken);
          setStatusMessage("Prediction committed to transcript.");
          if (DEBUG) {
            console.debug(
              `[Interpreter] Committed "${stable.label}" @ ${Math.round(stable.confidence * 100)}%`,
              {
                adaptive: Boolean(adaptiveCommit),
                consecutive: stable.consecutive,
                averagedProbability: stable.averagedProbability,
                margin: stable.margin,
              },
            );
          }
        } else if (stable && prediction.confidence >= ADAPTIVE_CONFIDENCE_FLOOR) {
          setStatusMessage(
            `Hold sign steady — ${stable.label} ${stable.consecutive}/${ADAPTIVE_STABLE_COUNT}.`,
          );
        } else {
          setStatusMessage("Hold sign steady — confidence too low.");
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Inference failed.";
        setStatusMessage(msg);
        if (DEBUG) console.error("[Interpreter] inference error:", err);
      } finally {
        inferenceBusyRef.current = false;
      }

      raf = requestAnimationFrame(loop);
    };

    raf = requestAnimationFrame(loop);
    return () => { live = false; cancelAnimationFrame(raf); };
  }, [
    appendWord,
    cameraActive,
    cameraPermission,
    labels,
    modelStatus,
    sentence,
    setPrediction,
    settings.confidenceThreshold,
    settings.sentenceMode,
    speakText,
  ]);

  // ── Session reset ─────────────────────────────────────────────────────────
  const resetSession = useCallback(() => {
    sequenceRef.current = [];
    predictionWindowRef.current = [];
    lastCommittedLabelRef.current = "";
    lastCommitAtRef.current = 0;
    frameCountRef.current = 0;
    setCurrentPrediction(null);
    setStablePrediction("");
    setSequenceWindowSize(0);
    setLatencyMs(0);
    clear();
    stopSpeech();
    setStatusMessage("Session reset. Start signing again.");
  }, [clear, stopSpeech]);

  // ── Derived ───────────────────────────────────────────────────────────────
  const currentText = useMemo(() => {
    if (!currentPrediction) return "Waiting for sign…";
    if (currentPrediction.confidence < ADAPTIVE_CONFIDENCE_FLOOR)
      return "Hold sign steady…";
    return `${currentPrediction.label} (${Math.round(currentPrediction.confidence * 100)}%)`;
  }, [currentPrediction]);

  const handDetected = tracking?.handDetected ?? false;
  const startSession = (nextRole: CollaborationRole) => {
    if (sessionInput.trim()) setSession(sessionInput.trim(), nextRole);
  };

  // ─── Render ───────────────────────────────────────────────────────────────
  return (
    <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
      {/* ── Camera panel ───────────────────────────────────────────────────── */}
      <section
        className="rounded-lg border border-border/80 bg-background/90 p-5 shadow-sm"
        aria-labelledby="interpreter-camera-heading"
      >
        <div className="flex items-center justify-between gap-3">
          <div>
            <p className="text-xs uppercase text-slate-500">Camera feed</p>
            <h1
              id="interpreter-camera-heading"
              className="mt-2 text-lg font-semibold text-slate-900"
            >
              Real-time sign interpreter
            </h1>
          </div>
          <span
            className={`rounded-lg px-3 py-1 text-xs font-semibold ${
              modelStatus === "ready"
                ? "bg-emerald-100 text-emerald-700"
                : modelStatus === "error"
                  ? "bg-red-100 text-red-700"
                  : "bg-slate-100 text-slate-600"
            }`}
          >
            {modelStatusText}
          </span>
        </div>

        {/* Loading bar */}
        {modelStatus === "loading" && (
          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
            <div
              className="h-full rounded-full bg-primary transition-all duration-300"
              style={{ width: `${modelLoadProgress}%` }}
            />
          </div>
        )}

        {/* Camera + clean skeleton overlay */}
        <div className="relative mt-5">
          <CameraComponent
            videoRef={videoRef}
            label="Interpreter camera"
            enableHandTracking={false}
          />
          {/* Skeleton canvas — mirrors the video's CSS scale-x-[-1] */}
          <canvas
            ref={overlayRef}
            aria-hidden="true"
            className="pointer-events-none absolute left-0 top-0 h-full w-full"
          />

          {/* "No hand" banner — only when camera is active */}
          {cameraActive && !handDetected && (
            <div className="pointer-events-none absolute inset-x-0 bottom-24 flex justify-center">
              <div className="flex items-center gap-2 rounded-full bg-black/60 px-4 py-2 text-sm font-medium text-white">
                <Hand size={16} />
                No hand detected
              </div>
            </div>
          )}
        </div>

        {/* Minimal status row */}
        <div
          className="mt-4 grid gap-3 text-sm text-slate-700 sm:grid-cols-4"
          aria-live="polite"
        >
          <p>
            Camera:{" "}
            {cameraActive ? "Live" : cameraError || String(cameraPermission)}
          </p>
          <p>Tracking: {handDetected ? `${tracking!.hands.length} hand(s)` : "Searching..."}</p>
          <p>Buffer: {sequenceWindowSize}/{SEQUENCE_LENGTH}</p>
          <p>Speech: {speechStatus}</p>
        </div>

        {/* FPS (opt-in via showFps setting) */}
        {settings.showFps && cameraActive && tracking?.fps ? (
          <p className="mt-1 text-xs text-slate-400">
            {tracking.fps.toFixed(0)} fps
            {latencyMs ? ` · inference ${Math.round(latencyMs)}ms` : ""}
          </p>
        ) : null}
      </section>

      {/* ── Output panel ───────────────────────────────────────────────────── */}
      <section
        className="rounded-lg bg-slate-950 p-5 text-slate-50 shadow-xl"
        aria-labelledby="interpreter-output-heading"
      >
        <div className="flex items-center justify-between gap-3">
          <div>
            <p className="text-xs uppercase text-slate-400">Translated text</p>
            <h2
              id="interpreter-output-heading"
              className="mt-2 text-lg font-semibold text-white"
            >
              Live interpretation
            </h2>
          </div>
          <Button
            variant="secondary"
            onClick={() => updateSettings({ voiceEnabled: !settings.voiceEnabled })}
            aria-label="Toggle voice"
          >
            {settings.voiceEnabled ? <Mic size={16} /> : <MicOff size={16} />}
            Voice
          </Button>
        </div>

        {/* Prediction + sentence */}
        <div className="mt-4 rounded-lg bg-slate-900 p-5 text-white" aria-live="polite">
          <p className="text-2xl font-semibold">{currentText}</p>
          <p className="mt-2 text-sm text-slate-400">{statusMessage}</p>
          {stablePrediction && (
            <p className="mt-2 text-xs font-medium text-emerald-400">
              Committed: {stablePrediction}
            </p>
          )}
          <p className="mt-4 min-h-12 text-lg text-slate-100">
            {sentence || "Sentence will appear here."}
          </p>
        </div>

        {/* Transcript history timeline */}
        {history.length > 0 && (
          <div className="mt-4 rounded-lg bg-slate-900 p-4 border border-white/5">
            <p className="mb-2 text-xs uppercase text-slate-400">Transcript history</p>
            <div className="flex flex-wrap gap-2 max-h-24 overflow-y-auto pr-1">
              {history.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center gap-1.5 rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-200"
                >
                  <span className="font-medium">{item.label}</span>
                  <span className="text-[10px] text-slate-400">
                    {Math.round(item.confidence * 100)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Top-5 predictions */}
        {currentPrediction?.topK?.length ? (
          <div className="mt-4 rounded-lg bg-slate-900 p-4">
            <p className="mb-2 text-xs uppercase text-slate-400">Top predictions</p>
            <ol className="space-y-1">
              {currentPrediction.topK.map((item, i) => (
                <li key={item.labelIndex} className="flex items-center gap-2 text-sm">
                  <span className="w-4 text-slate-500">{i + 1}.</span>
                  <span className="flex-1 truncate font-medium text-slate-100">
                    {item.label}
                  </span>
                  <span className="text-slate-400">
                    {Math.round(item.confidence * 100)}%
                  </span>
                  <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-700">
                    <div
                      className="h-full rounded-full bg-emerald-500"
                      style={{ width: `${Math.round(item.confidence * 100)}%` }}
                    />
                  </div>
                </li>
              ))}
            </ol>
          </div>
        ) : null}

        {/* Action buttons */}
        <div className="mt-4 flex flex-wrap gap-2">
          <Button variant="secondary" onClick={undo} disabled={!history.length}>
            <Undo2 size={16} /> Undo
          </Button>
          <Button variant="secondary" onClick={redo} disabled={!redoStack.length}>
            <Redo2 size={16} /> Redo
          </Button>
          <Button variant="secondary" onClick={clear} disabled={!history.length}>
            <Trash2 size={16} /> Clear
          </Button>
          <Button variant="secondary" onClick={resetSession}>
            <RotateCcw size={16} /> Reset
          </Button>
          <Button
            variant="secondary"
            onClick={() => speakText(sentence)}
            disabled={!sentence || !settings.voiceEnabled}
          >
            <Play size={16} /> Speak
          </Button>
          <Button
            variant="secondary"
            onClick={() => pauseSpeech(setSpeechStatus)}
            disabled={speechStatus !== "playing"}
          >
            <Pause size={16} /> Pause
          </Button>
          <Button
            variant="secondary"
            onClick={() => resumeSpeech(setSpeechStatus)}
            disabled={speechStatus !== "paused"}
          >
            <Play size={16} /> Resume
          </Button>
          <Button variant="secondary" onClick={stopSpeech} disabled={speechStatus === "idle"}>
            <Square size={16} /> Stop
          </Button>
        </div>

        {/* Collaboration */}
        <div className="mt-5 rounded-lg border border-white/10 bg-slate-900 p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Wifi size={16} /> Session sync
          </div>
          <div className="mt-3 grid gap-2 sm:grid-cols-[1fr_auto_auto]">
            <input
              value={sessionInput}
              onChange={(e) => setSessionInput(e.target.value)}
              className="h-9 rounded-lg border border-white/10 bg-slate-950 px-3 text-sm text-white"
              aria-label="Session ID"
            />
            <Button variant="secondary" onClick={() => startSession("mentor")}>Mentor</Button>
            <Button variant="secondary" onClick={() => startSession("mentee")}>Mentee</Button>
          </div>
          <p className="mt-2 text-xs text-slate-400">
            {sessionId
              ? `${role} in ${sessionId}: ${collaborationStatus}, ${participants} participant(s)`
              : "Not connected"}
          </p>
          {sessionId ? (
            <Button variant="secondary" className="mt-2" onClick={leaveSession}>Leave</Button>
          ) : null}
        </div>
      </section>

      {/* ── Settings panel ────────────────────────────────────────────────── */}
      <section
        className="rounded-lg border border-border/80 bg-background/90 p-5 lg:col-span-2"
        aria-labelledby="interpreter-settings-heading"
      >
        <div className="flex items-center gap-2">
          <Settings size={18} />
          <h2
            id="interpreter-settings-heading"
            className="text-base font-semibold text-slate-900"
          >
            Interpreter settings
          </h2>
        </div>

        <div className="mt-4 grid gap-4 md:grid-cols-4">
          <Range
            label="Confidence"
            min={0.15} max={0.95} step={0.01}
            value={settings.confidenceThreshold}
            onChange={(v) => updateSettings({ confidenceThreshold: v })}
          />
          <Range
            label="Voice speed"
            min={0.6} max={1.4} step={0.05}
            value={settings.voiceRate}
            onChange={(v) => updateSettings({ voiceRate: v })}
          />
          <Range
            label="Volume"
            min={0} max={1} step={0.05}
            value={settings.voiceVolume}
            onChange={(v) => updateSettings({ voiceVolume: v })}
          />
          <Range
            label="Pitch"
            min={0.5} max={2} step={0.1}
            value={settings.voicePitch}
            onChange={(v) => updateSettings({ voicePitch: v })}
          />

          <label className="grid gap-2 text-sm font-medium text-slate-700">
            Voice
            <select
              value={settings.voiceURI}
              onChange={(e) => updateSettings({ voiceURI: e.target.value })}
              className="h-10 rounded-lg border border-border bg-white px-3"
            >
              <option value="">System default</option>
              {voices.map((v) => (
                <option key={v.voiceURI} value={v.voiceURI}>
                  {v.name} ({v.lang})
                </option>
              ))}
            </select>
          </label>

          <label className="grid gap-2 text-sm font-medium text-slate-700">
            Model
            <select
              value={settings.modelSelection}
              onChange={(e) =>
                updateSettings({
                  modelSelection: e.target.value as InterpreterSettings["modelSelection"],
                })
              }
              className="h-10 rounded-lg border border-border bg-white px-3"
            >
              <option value="auto">Auto (INT8 → FP32)</option>
              <option value="int8">INT8 preferred</option>
              <option value="fp32">FP32 only</option>
            </select>
          </label>

          <Toggle
            label="Sentence speech"
            checked={settings.sentenceMode}
            onChange={(v) => updateSettings({ sentenceMode: v })}
          />
          <Toggle
            label="Show FPS"
            checked={settings.showFps}
            onChange={(v) => updateSettings({ showFps: v })}
          />
        </div>

        {modelStatus === "error" && (
          <div className="mt-4 flex items-center gap-2 rounded-lg bg-red-50 p-4 text-sm text-red-700">
            <AlertTriangle size={16} />
            <span>
              Model failed to load. Ensure{" "}
              <code className="font-mono">public/models/sign_language_int8.onnx</code> exists
              and the browser supports WebAssembly.
            </span>
          </div>
        )}
      </section>
    </div>
  );
}

// ─── Sub-components ───────────────────────────────────────────────────────────
function Range({
  label, value, min, max, step, onChange,
}: {
  label: string; value: number; min: number; max: number;
  step: number; onChange: (v: number) => void;
}) {
  return (
    <label className="grid gap-2 text-sm font-medium text-slate-700">
      {label}: {Math.round(value * 100) / 100}
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="accent-primary"
      />
    </label>
  );
}

function Toggle({
  label, checked, onChange,
}: {
  label: string; checked: boolean; onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex items-center gap-3 text-sm font-medium text-slate-700">
      <input
        type="checkbox" checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="size-4 accent-primary"
      />
      {label}
    </label>
  );
}
