"use client";

export type SpeechStatus = "idle" | "playing" | "paused" | "stopped";

export interface SpeechSettings {
  voiceEnabled: boolean;
  voiceURI: string;
  language: string;
  voiceRate: number;
  voiceVolume: number;
  voicePitch: number;
}

let voicesPromise: Promise<SpeechSynthesisVoice[]> | null = null;
let activeSpeechRequest = 0;

export function getSpeechVoices(): Promise<SpeechSynthesisVoice[]> {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    return Promise.resolve([]);
  }

  const current = window.speechSynthesis.getVoices();
  if (current.length) return Promise.resolve(current);
  if (voicesPromise) return voicesPromise;

  voicesPromise = new Promise((resolve) => {
    const timeout = window.setTimeout(() => {
      window.speechSynthesis.onvoiceschanged = null;
      resolve(window.speechSynthesis.getVoices());
    }, 1200);

    window.speechSynthesis.onvoiceschanged = () => {
      window.clearTimeout(timeout);
      window.speechSynthesis.onvoiceschanged = null;
      resolve(window.speechSynthesis.getVoices());
    };
  });

  return voicesPromise;
}

export function chooseSpeechVoice(
  voices: SpeechSynthesisVoice[],
  settings: SpeechSettings,
): SpeechSynthesisVoice | null {
  const explicit = voices.find((voice) => voice.voiceURI === settings.voiceURI);
  if (explicit) return explicit;

  const language = settings.language.toLowerCase();
  const candidates = voices.filter((voice) =>
    voice.lang.toLowerCase().startsWith(language.split("-")[0]),
  );
  const pool = candidates.length ? candidates : voices;
  return pool.sort((a, b) => {
    const aScore = Number(a.localService) + (a.default ? 2 : 0) + (/natural|premium|enhanced/i.test(a.name) ? 2 : 0);
    const bScore = Number(b.localService) + (b.default ? 2 : 0) + (/natural|premium|enhanced/i.test(b.name) ? 2 : 0);
    return bScore - aScore;
  })[0] ?? null;
}

export async function speakSentence(
  text: string,
  settings: SpeechSettings,
  onStatus: (status: SpeechStatus) => void,
): Promise<boolean> {
  const cleanText = text.replace(/\s+/g, " ").trim();
  if (
    !cleanText ||
    !settings.voiceEnabled ||
    typeof window === "undefined" ||
    !("speechSynthesis" in window)
  ) {
    return false;
  }

  const requestId = activeSpeechRequest + 1;
  activeSpeechRequest = requestId;
  window.speechSynthesis.cancel();
  const voices = await getSpeechVoices();
  if (requestId !== activeSpeechRequest) return false;

  const utterance = new SpeechSynthesisUtterance(cleanText);
  const voice = chooseSpeechVoice(voices, settings);

  if (voice) utterance.voice = voice;
  utterance.lang = voice?.lang ?? settings.language;
  utterance.rate = settings.voiceRate;
  utterance.volume = settings.voiceVolume;
  utterance.pitch = settings.voicePitch;
  utterance.onstart = () => {
    if (requestId === activeSpeechRequest) onStatus("playing");
  };
  utterance.onend = () => {
    if (requestId === activeSpeechRequest) onStatus("idle");
  };
  utterance.onerror = () => {
    if (requestId === activeSpeechRequest) onStatus("stopped");
  };

  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
  return true;
}

export function pauseSpeech(onStatus: (status: SpeechStatus) => void): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  if (window.speechSynthesis.speaking && !window.speechSynthesis.paused) {
    window.speechSynthesis.pause();
    onStatus("paused");
  }
}

export function resumeSpeech(onStatus: (status: SpeechStatus) => void): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  if (window.speechSynthesis.paused) {
    window.speechSynthesis.resume();
    onStatus("playing");
  }
}

export function stopSpeech(onStatus: (status: SpeechStatus) => void): void {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
  activeSpeechRequest += 1;
  window.speechSynthesis.cancel();
  onStatus("stopped");
}
