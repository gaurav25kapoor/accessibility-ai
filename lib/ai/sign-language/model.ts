"use client";

import * as ort from "onnxruntime-web";

// ─── Singletons ──────────────────────────────────────────────────────────────
let sessionPromise: Promise<ort.InferenceSession> | null = null;
let labelsPromise: Promise<string[]> | null = null;
let metadataPromise: Promise<SignModelMetadata> | null = null;
let selectedModelPromise: Promise<string> | null = null;
let ortConfigured = false;
let activeSession: ort.InferenceSession | null = null;

// ─── Constants ───────────────────────────────────────────────────────────────
const MODEL_CANDIDATES = [
  "/models/sign_language_int8.onnx",
  "/models/sign_language_fp32.onnx",
] as const;
const LABELS_URL = "/models/labels.json";
const METADATA_URLS = [
  "/models/model_metadata.json",
  "/models/onnx_metadata.json",
] as const;
const SETTINGS_KEY = "accessibility-ai.sign-interpreter.settings";

type LabelPayload =
  | string[]
  | { labels?: unknown; index_to_label?: unknown }
  | Record<string, unknown>;

// ─── Types ────────────────────────────────────────────────────────────────────
export interface SignModelMetadata {
  modelName: string;
  inputShape: [number, number, number];
  outputClasses: number;
  labelsPath: string;
  preprocessing: {
    featureOrder: string[];
    featureSize: number;
    sequenceLength: number;
    normalization: "raw-mediapipe";
    padding: "zero";
    sampling: "sliding-window";
  };
  selectedModelUrl?: string;
}

export interface SignPrediction {
  labelIndex: number;
  label: string;
  confidence: number;
  probabilities: number[];
  topK: Array<{ labelIndex: number; label: string; confidence: number }>;
  topKLogits: Array<{ labelIndex: number; label: string; logit: number }>;
  latencyMs: number;
}

// ─── ORT configuration ───────────────────────────────────────────────────────
/**
 * Configure ONNX Runtime Web to use locally-served WASM files from /public/ort/.
 * This avoids CDN cross-origin issues under the COEP `require-corp` policy and
 * eliminates the need for unsafe `crossOriginIsolation` workarounds.
 */
function configureOrt(): void {
  if (ortConfigured || typeof window === "undefined") return;
  ortConfigured = true;

  // Point ORT to our locally-copied WASM files.
  // next.config.ts copies them to public/ort/ at startup.
  ort.env.wasm.wasmPaths = "/ort/";

  // Suppress warnings in the console (like EP node assignments)
  ort.env.logLevel = "error";

  // Prefer multi-threaded WASM when SharedArrayBuffer is available
  // (requires COOP/COEP headers set in next.config.ts).
  ort.env.wasm.numThreads = typeof SharedArrayBuffer !== "undefined"
    ? Math.min(navigator.hardwareConcurrency ?? 2, 4)
    : 1;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
async function urlExists(url: string): Promise<boolean> {
  try {
    const response = await fetch(url, { method: "HEAD", cache: "no-store" });
    return response.ok;
  } catch {
    try {
      const response = await fetch(url, {
        headers: { Range: "bytes=0-0" },
        cache: "no-store",
      });
      return response.ok || response.status === 206;
    } catch {
      return false;
    }
  }
}

// ─── Model selection ─────────────────────────────────────────────────────────
export async function selectSignLanguageModel(): Promise<string> {
  if (selectedModelPromise) return selectedModelPromise;

  selectedModelPromise = (async () => {
    let preference = "auto";
    if (typeof window !== "undefined") {
      try {
        preference = String(
          (
            JSON.parse(
              window.localStorage.getItem(SETTINGS_KEY) ?? "{}"
            ) as Record<string, unknown>
          ).modelSelection ?? "auto"
        );
      } catch {
        preference = "auto";
      }
    }

    const candidates: string[] =
      preference === "fp32"
        ? ["/models/sign_language_fp32.onnx"]
        : [...MODEL_CANDIDATES]; // int8 first, fp32 fallback

    for (const candidate of candidates) {
      if (await urlExists(candidate)) return candidate;
    }
    throw new Error(
      "No sign language ONNX model found in /public/models. " +
        "Expected sign_language_int8.onnx or sign_language_fp32.onnx."
    );
  })();

  return selectedModelPromise;
}

// ─── Metadata ────────────────────────────────────────────────────────────────
export async function loadSignLanguageMetadata(): Promise<SignModelMetadata> {
  if (metadataPromise) return metadataPromise;

  metadataPromise = (async () => {
    for (const url of METADATA_URLS) {
      try {
        const response = await fetch(url, { cache: "no-store" });
        if (!response.ok) continue;
        const payload = (await response.json()) as Partial<{
          model_name: string;
          input_shape: number[];
          output_shape: number[];
          num_classes: number;
          labels_path: string;
        }>;

        const numClasses =
          payload.num_classes ??
          Number(payload.output_shape?.[1] ?? 0);
        const seqLen = Number(payload.input_shape?.[1] ?? 30);
        const featSize = Number(payload.input_shape?.[2] ?? 258);

        return {
          modelName: payload.model_name ?? "sign_language_recognition",
          inputShape: [1, seqLen, featSize],
          outputClasses: numClasses,
          labelsPath: payload.labels_path ?? "labels.json",
          preprocessing: {
            featureOrder: ["left_hand_21x3", "right_hand_21x3", "pose_33x4"],
            featureSize: featSize,
            sequenceLength: seqLen,
            normalization: "raw-mediapipe",
            padding: "zero",
            sampling: "sliding-window",
          },
          selectedModelUrl: await selectSignLanguageModel(),
        } satisfies SignModelMetadata;
      } catch {
        // Try the next metadata URL.
      }
    }

    // Hard-coded fallback matching the ISL model's actual architecture.
    return {
      modelName: "sign_language_recognition",
      inputShape: [1, 30, 258],
      outputClasses: 263,
      labelsPath: "labels.json",
      preprocessing: {
        featureOrder: ["left_hand_21x3", "right_hand_21x3", "pose_33x4"],
        featureSize: 258,
        sequenceLength: 30,
        normalization: "raw-mediapipe",
        padding: "zero",
        sampling: "sliding-window",
      },
      selectedModelUrl: await selectSignLanguageModel(),
    };
  })();

  return metadataPromise;
}

// ─── Model loading ───────────────────────────────────────────────────────────
export async function loadSignLanguageModel(): Promise<ort.InferenceSession> {
  if (sessionPromise) return sessionPromise;

  configureOrt();

  sessionPromise = (async () => {
    const modelUrl = await selectSignLanguageModel();
    const providers = [
      ["webgpu"],
      ["webgl"],
      ["wasm"],
    ] satisfies NonNullable<ort.InferenceSession.SessionOptions["executionProviders"]>[];
    const failures: string[] = [];

    for (const executionProviders of providers) {
      try {
        const session = await ort.InferenceSession.create(modelUrl, {
          executionProviders,
          graphOptimizationLevel: "all",
          logSeverityLevel: 3,
        });
        activeSession = session;
        return session;
      } catch (err) {
        failures.push(`${executionProviders.join(",")}: ${String(err)}`);
      }
    }

    throw new Error(
      `[ORT] Unable to create a sign language inference session. ` +
        `Ensure /public/ort/ contains the onnxruntime-web files and /public/models contains the ONNX export. ` +
        `Tried WebGPU, WebGL, and WASM. Details: ${failures.join(" | ")}`,
    );
  })();

  return sessionPromise;
}

// ─── Label loading ────────────────────────────────────────────────────────────
export async function loadSignLanguageLabels(): Promise<string[]> {
  if (labelsPromise) return labelsPromise;

  labelsPromise = fetch(LABELS_URL, { cache: "no-store" }).then(
    async (response) => {
      if (!response.ok) {
        throw new Error(
          `Unable to load label mapping from ${LABELS_URL} (HTTP ${response.status}).`
        );
      }

      const payload = (await response.json()) as LabelPayload;

      // Format 1: plain string array  ["dog", "cat", …]
      if (Array.isArray(payload)) {
        const labels = payload.map(String);
        if (!labels.length) throw new Error("Label mapping is empty.");
        return labels;
      }

      if (payload && typeof payload === "object") {
        const obj = payload as {
          labels?: unknown;
          index_to_label?: unknown;
        };

        // Format 2: { labels: ["dog", …] }
        if (Array.isArray(obj.labels)) {
          const labels = obj.labels.map(String);
          if (!labels.length) throw new Error("Label mapping is empty.");
          return labels;
        }

        // Format 3 (ISL labels.json): { index_to_label: { "0": "1. dog", … } }
        if (
          obj.index_to_label &&
          typeof obj.index_to_label === "object"
        ) {
          const indexToLabel = obj.index_to_label as Record<string, unknown>;
          const labels = Object.keys(indexToLabel)
            .map(Number)
            .sort((a, b) => a - b)
            .map((index) => String(indexToLabel[String(index)]));
          if (!labels.length) throw new Error("Label mapping is empty.");
          return labels;
        }

        // Format 4: { "0": "dog", "1": "cat", … }
        if (
          Object.keys(payload).every((key) =>
            Number.isInteger(Number(key))
          )
        ) {
          const labels = Object.keys(payload)
            .map(Number)
            .sort((a, b) => a - b)
            .map((index) =>
              String(
                (payload as Record<string, unknown>)[String(index)]
              )
            );
          if (!labels.length) throw new Error("Label mapping is empty.");
          return labels;
        }
      }

      throw new Error(
        "Invalid label payload – unrecognised format. " +
          "Expected string[], { labels: string[] }, or { index_to_label: Record<string,string> }."
      );
    }
  );

  return labelsPromise;
}

// ─── Inference ────────────────────────────────────────────────────────────────
function softmax(scores: number[]): number[] {
  const max = Math.max(...scores);
  const exps = scores.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

function looksLikeProbabilities(scores: number[]): boolean {
  const sum = scores.reduce((a, b) => a + b, 0);
  return (
    scores.every((v) => v >= 0 && v <= 1) && Math.abs(sum - 1) < 0.03
  );
}

/**
 * Run inference on a 30×258 flattened Float32Array.
 * The feature layout must match training exactly:
 *   [0:63]   – left hand  (21 landmarks × xyz)
 *   [63:126] – right hand (21 landmarks × xyz)
 *   [126:258]– pose       (33 landmarks × xyzv)
 */
export async function inferSignSequence(
  sequence: Float32Array
): Promise<SignPrediction> {
  const EXPECTED = 30 * 258; // 7 740
  if (sequence.length !== EXPECTED) {
    throw new Error(
      `[ORT] Expected ${EXPECTED} input values (30×258), received ${sequence.length}.`
    );
  }

  const started = performance.now();
  const session = await loadSignLanguageModel();

  const inputName = session.inputNames[0] ?? "input";
  const outputName = session.outputNames.includes("logits")
    ? "logits"
    : session.outputNames[0];

  const inputs = {
    [inputName]: new ort.Tensor("float32", sequence, [1, 30, 258]),
  };

  const outputMap = await session.run(inputs);
  const logitsTensor =
    outputMap[outputName] ??
    outputMap["logits"] ??
    outputMap[Object.keys(outputMap)[0]];

  if (!logitsTensor?.data || logitsTensor.data.length === 0) {
    throw new Error("[ORT] Model returned empty output.");
  }

  const scores = Array.from(logitsTensor.data as Float32Array).map(Number);
  const labels = await loadSignLanguageLabels();
  if (scores.length !== labels.length) {
    throw new Error(
      `[ORT] Output class count (${scores.length}) does not match labels.json (${labels.length}).`,
    );
  }
  const classCount = labels.length || scores.length;
  const classScores = scores.slice(0, classCount);
  const probabilities = looksLikeProbabilities(classScores)
    ? classScores
    : softmax(classScores);

  const labelIndex = probabilities.reduce(
    (best, v, i) => (v > probabilities[best] ? i : best),
    0
  );

  const topK = probabilities
    .map((confidence, index) => ({
      labelIndex: index,
      label: labels[index] ?? String(index),
      confidence,
    }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, 5);

  const topKLogits = classScores
    .map((logit, index) => ({
      labelIndex: index,
      label: labels[index] ?? String(index),
      logit,
    }))
    .sort((a, b) => b.logit - a.logit)
    .slice(0, 5);

  return {
    labelIndex,
    label: labels[labelIndex] ?? String(labelIndex),
    confidence: probabilities[labelIndex],
    probabilities,
    topK,
    topKLogits,
    latencyMs: performance.now() - started,
  };
}

/**
 * Reset all singleton caches. Useful when the user switches model preference
 * at runtime via the settings panel.
 */
export function resetSignLanguageModel(): void {
  void activeSession?.release().catch(() => undefined);
  activeSession = null;
  sessionPromise = null;
  labelsPromise = null;
  metadataPromise = null;
  selectedModelPromise = null;
  ortConfigured = false;
}
