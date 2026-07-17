import { create } from "zustand";

export type CameraPermissionState = "idle" | "prompt" | "granted" | "denied";
export type CameraFacingMode = "user" | "environment";

export interface CameraDeviceInfo {
  deviceId: string;
  label: string;
  kind: string;
}

interface CameraState {
  permissionState: CameraPermissionState;
  isActive: boolean;
  facingMode: CameraFacingMode;
  devices: CameraDeviceInfo[];
  stream: MediaStream | null;
  error: string;
  setPermissionState: (state: CameraPermissionState) => void;
  setIsActive: (active: boolean) => void;
  setFacingMode: (mode: CameraFacingMode) => void;
  setDevices: (devices: CameraDeviceInfo[]) => void;
  setStream: (stream: MediaStream | null) => void;
  setError: (message: string) => void;
}

export const useCameraStore = create<CameraState>((set) => ({
  permissionState: "idle",
  isActive: false,
  facingMode: "user",
  devices: [],
  stream: null,
  error: "",
  setPermissionState: (permissionState) => set({ permissionState }),
  setIsActive: (isActive) => set({ isActive }),
  setFacingMode: (facingMode) => set({ facingMode }),
  setDevices: (devices) => set({ devices }),
  setStream: (stream) => set({ stream, isActive: Boolean(stream) }),
  setError: (error) => set({ error }),
}));
