"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useCameraStore, type CameraFacingMode } from "@/store/cameraStore";

export interface UseCameraResult {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isActive: boolean;
  permissionState: string;
  facingMode: CameraFacingMode;
  devices: Array<{ deviceId: string; label: string; kind: string }>;
  error: string;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  switchCamera: () => Promise<void>;
  requestPermissions: () => Promise<void>;
  pauseCamera: () => void;
  resumeCamera: () => Promise<void>;
}

const getVideoDevices = async () => {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((device) => device.kind === "videoinput")
    .map((device) => ({ deviceId: device.deviceId, label: device.label || "Camera", kind: device.kind }));
};

let sharedStream: MediaStream | null = null;
let sharedOwner: HTMLVideoElement | null = null;
let sharedStartPromise: Promise<MediaStream> | null = null;

const releaseSharedStream = () => {
  sharedStream?.getTracks().forEach((track) => {
    track.onended = null;
    track.stop();
  });
  if (sharedOwner) sharedOwner.srcObject = null;
  sharedStream = null;
  sharedOwner = null;
};

export function useCamera(externalVideoRef?: React.RefObject<HTMLVideoElement | null>): UseCameraResult {
  const internalVideoRef = useRef<HTMLVideoElement | null>(null);
  const videoRef = externalVideoRef ?? internalVideoRef;
  const [permissionState, setPermissionState] = useState<string>("idle");

  const isActive = useCameraStore((state) => state.isActive);
  const facingMode = useCameraStore((state) => state.facingMode);
  const devices = useCameraStore((state) => state.devices);
  const error = useCameraStore((state) => state.error);
  const setIsActive = useCameraStore((state) => state.setIsActive);
  const setStream = useCameraStore((state) => state.setStream);
  const setFacingMode = useCameraStore((state) => state.setFacingMode);
  const setDevices = useCameraStore((state) => state.setDevices);
  const setError = useCameraStore((state) => state.setError);
  const setStorePermissionState = useCameraStore((state) => state.setPermissionState);

  const restartingRef = useRef(false);
  const startCameraRef = useRef<() => Promise<void>>(async () => undefined);

  const attachStream = useCallback(async (stream: MediaStream) => {
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
      videoRef.current.muted = true;
      videoRef.current.playsInline = true;
      try {
        await videoRef.current.play();
      } catch {
        // User interaction with the Start control is enough for most browsers;
        // if playback is delayed, metadata will still arrive on the element.
      }
    }
  }, [videoRef]);

  const stopTracks = useCallback(() => {
    releaseSharedStream();
  }, []);

  const createStream = useCallback(async (mode: CameraFacingMode) => {
    return navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
        facingMode: { ideal: mode },
      },
      audio: false,
    });
  }, []);

  const bindRecovery = useCallback((stream: MediaStream) => {
    stream.getVideoTracks().forEach((track) => {
      track.onended = async () => {
        setIsActive(false);
        setError("Camera disconnected. Reconnecting...");
        if (restartingRef.current) return;
        restartingRef.current = true;
        try {
          await startCameraRef.current();
        } catch {
          setError("Camera disconnected. Use Start to reconnect.");
        } finally {
          restartingRef.current = false;
        }
      };
    });
  }, [setError, setIsActive]);

  const requestPermissions = useCallback(async () => {
    try {
      const permissionStatus = await navigator.permissions.query({ name: "camera" as PermissionName });
      setPermissionState(permissionStatus.state);
      setStorePermissionState(permissionStatus.state);
      permissionStatus.onchange = () => {
        setPermissionState(permissionStatus.state);
        setStorePermissionState(permissionStatus.state);
      };
    } catch {
      setPermissionState("prompt");
      setStorePermissionState("prompt");
    }
  }, [setStorePermissionState]);

  const startCamera = useCallback(async () => {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires a secure browser context.");
      }
      if (sharedStartPromise) await sharedStartPromise;
      stopTracks();
      sharedStartPromise = createStream(facingMode);
      const stream = await sharedStartPromise;
      await attachStream(stream);
      sharedStream = stream;
      sharedOwner = videoRef.current;
      bindRecovery(stream);
      setStream(stream);
      setIsActive(true);
      setError("");
      setPermissionState("granted");
      setStorePermissionState("granted");
      const videoDevices = await getVideoDevices();
      setDevices(videoDevices);
    } catch (captureError) {
      const message = captureError instanceof Error && captureError.message
        ? captureError.message
        : "Unable to access the camera. Please allow camera permissions.";
      setError(message);
      setPermissionState("denied");
      setStorePermissionState("denied");
    } finally {
      sharedStartPromise = null;
    }
  }, [attachStream, bindRecovery, createStream, facingMode, setDevices, setError, setIsActive, setStorePermissionState, setStream, stopTracks, videoRef]);

  useEffect(() => {
    startCameraRef.current = startCamera;
  }, [startCamera]);

  const stopCamera = useCallback(() => {
    stopTracks();
    if (videoRef.current) videoRef.current.srcObject = null;
    setStream(null);
    setIsActive(false);
  }, [setIsActive, setStream, stopTracks, videoRef]);

  const switchCamera = useCallback(async () => {
    const nextMode: CameraFacingMode = facingMode === "user" ? "environment" : "user";
    setFacingMode(nextMode);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires a secure browser context.");
      }
      if (sharedStartPromise) await sharedStartPromise;
      stopTracks();
      sharedStartPromise = createStream(nextMode);
      const stream = await sharedStartPromise;
      await attachStream(stream);
      sharedStream = stream;
      sharedOwner = videoRef.current;
      bindRecovery(stream);
      setStream(stream);
      setIsActive(true);
      setError("");
    } catch (captureError) {
      console.error(captureError);
      setError("Unable to switch camera.");
    } finally {
      sharedStartPromise = null;
    }
  }, [attachStream, bindRecovery, createStream, facingMode, setError, setFacingMode, setIsActive, setStream, stopTracks, videoRef]);

  const pauseCamera = useCallback(() => {
    sharedStream?.getVideoTracks().forEach((track) => {
      track.enabled = false;
    });
    setIsActive(false);
  }, [setIsActive]);

  const resumeCamera = useCallback(async () => {
    const tracks = sharedStream?.getVideoTracks() ?? [];
    if (tracks.length && tracks.every((track) => track.readyState === "live")) {
      tracks.forEach((track) => {
        track.enabled = true;
      });
      if (sharedStream) {
        await attachStream(sharedStream);
        sharedOwner = videoRef.current;
      }
      setIsActive(true);
      setError("");
      return;
    }

    await startCamera();
  }, [attachStream, setError, setIsActive, startCamera, videoRef]);

  useEffect(() => {
    return () => {
      stopTracks();
    };
  }, [stopTracks]);

  return {
    videoRef,
    isActive,
    permissionState,
    facingMode,
    devices,
    error,
    startCamera,
    stopCamera,
    switchCamera,
    requestPermissions,
    pauseCamera,
    resumeCamera,
  };
}
