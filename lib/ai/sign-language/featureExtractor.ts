export const FEATURE_SIZE = 258;
export const HAND_LANDMARK_COUNT = 21;
export const POSE_LANDMARK_COUNT = 33;

export interface HandLandmark {
  x: number;
  y: number;
  z: number;
}

export interface PoseLandmark {
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export interface SignHandDetection {
  landmarks: HandLandmark[];
  handedness: string;
  confidence?: number;
}

function sanitizeLandmarks<T extends { x?: number; y?: number; z?: number }>(
  landmarks: Array<T> | null | undefined,
  expectedCount: number,
  defaultValue: T,
): Array<T> {
  if (!landmarks || landmarks.length !== expectedCount) {
    return Array.from({ length: expectedCount }, () => ({ ...defaultValue }));
  }

  return landmarks.map((landmark) => ({
    x: Number(landmark.x) || 0,
    y: Number(landmark.y) || 0,
    z: Number(landmark.z) || 0,
    ...("visibility" in landmark ? { visibility: Number((landmark as { visibility?: number }).visibility) || 0 } : {}),
  })) as Array<T>;
}

function writeHand(target: Float32Array, landmarks: HandLandmark[] | null | undefined) {
  const sanitizedHand = sanitizeLandmarks(landmarks, HAND_LANDMARK_COUNT, { x: 0, y: 0, z: 0 });
  for (let index = 0; index < HAND_LANDMARK_COUNT; index += 1) {
    const lm = sanitizedHand[index];
    const base = index * 3;
    target[base] = lm.x;
    target[base + 1] = lm.y;
    target[base + 2] = lm.z;
  }
}

function cleanFeature(feature: Float32Array): Float32Array {
  for (let index = 0; index < feature.length; index += 1) {
    if (isNaN(feature[index]) || !isFinite(feature[index])) {
      feature[index] = 0.0;
    }
  }
  return feature;
}

export function buildSignFeature(
  handLandmarks: HandLandmark[] | null,
  handedness: string | null,
  poseLandmarks: PoseLandmark[] | null,
): Float32Array {
  const leftHand = new Float32Array(63);
  const rightHand = new Float32Array(63);
  const pose = new Float32Array(132);

  const sanitizedPose = sanitizeLandmarks(poseLandmarks, 33, { x: 0, y: 0, z: 0, visibility: 0 });

  const isLeft = typeof handedness === "string" && handedness.toLowerCase().startsWith("l");
  const targetHand = isLeft ? leftHand : rightHand;
  writeHand(targetHand, handLandmarks);

  for (let index = 0; index < 33; index += 1) {
    const lm = sanitizedPose[index];
    const base = index * 4;
    pose[base] = lm.x;
    pose[base + 1] = lm.y;
    pose[base + 2] = lm.z;
    pose[base + 3] = (lm as PoseLandmark).visibility ?? 0;
  }

  const feature = new Float32Array(FEATURE_SIZE);
  feature.set(leftHand, 0);
  feature.set(rightHand, 63);
  feature.set(pose, 126);
  return cleanFeature(feature);
}

function isValidLandmarkSet(points: Float32Array): boolean {
  for (let i = 0; i < points.length; i++) {
    if (!isFinite(points[i])) return false;
  }
  for (let i = 0; i < points.length; i++) {
    if (points[i] !== 0) return true;
  }
  return false;
}

export function normalizeFeature(feature: Float32Array): Float32Array {
  const norm = new Float32Array(FEATURE_SIZE);

  const left = feature.slice(0, 63);
  const right = feature.slice(63, 126);
  const pose = feature.slice(126, 258);

  const leftPresent = isValidLandmarkSet(left);
  const rightPresent = isValidLandmarkSet(right);

  const posePresentMask = new Uint8Array(33);
  for (let i = 0; i < 33; i++) {
    const idx = i * 4;
    if (pose[idx] !== 0 || pose[idx + 1] !== 0 || pose[idx + 2] !== 0) {
      posePresentMask[i] = 1;
    }
  }

  // ---------- Center ----------
  let centerX = 0.0;
  let centerY = 0.0;

  const poseLeftShoulderX = pose[11 * 4];
  const poseLeftShoulderY = pose[11 * 4 + 1];
  const poseRightShoulderX = pose[12 * 4];
  const poseRightShoulderY = pose[12 * 4 + 1];

  if (posePresentMask[11] && posePresentMask[12]) {
    centerX = (poseLeftShoulderX + poseRightShoulderX) / 2.0;
    centerY = (poseLeftShoulderY + poseRightShoulderY) / 2.0;
  } else if (posePresentMask[0]) { // Nose index is 0
    centerX = pose[0];
    centerY = pose[1];
  } else if (leftPresent) {
    centerX = left[0];
    centerY = left[1];
  } else if (rightPresent) {
    centerX = right[0];
    centerY = right[1];
  }

  // ---------- Scale ----------
  let scale = 1.0;
  if (posePresentMask[11] && posePresentMask[12]) {
    const dx = poseLeftShoulderX - poseRightShoulderX;
    const dy = poseLeftShoulderY - poseRightShoulderY;
    scale = Math.sqrt(dx * dx + dy * dy);
  } else if (leftPresent) {
    // left[0] is wrist, left[9] is middle finger MCP (base 9 * 3 = 27)
    const dx = left[0] - left[27];
    const dy = left[1] - left[28];
    scale = Math.sqrt(dx * dx + dy * dy);
  } else if (rightPresent) {
    const dx = right[0] - right[27];
    const dy = right[1] - right[28];
    scale = Math.sqrt(dx * dx + dy * dy);
  }

  if (scale < 1e-6) {
    scale = 1.0;
  }

  // ---------- Normalize Left Hand ----------
  if (leftPresent) {
    for (let i = 0; i < 21; i++) {
      const idx = i * 3;
      left[idx] = (left[idx] - centerX) / scale;
      left[idx + 1] = (left[idx + 1] - centerY) / scale;
    }
  } else {
    left.fill(0.0);
  }

  // ---------- Normalize Right Hand ----------
  if (rightPresent) {
    for (let i = 0; i < 21; i++) {
      const idx = i * 3;
      right[idx] = (right[idx] - centerX) / scale;
      right[idx + 1] = (right[idx + 1] - centerY) / scale;
    }
  } else {
    right.fill(0.0);
  }

  // ---------- Normalize Pose ----------
  let poseAnyPresent = false;
  for (let i = 0; i < 33; i++) {
    if (posePresentMask[i]) {
      poseAnyPresent = true;
      break;
    }
  }

  if (poseAnyPresent) {
    for (let i = 0; i < 33; i++) {
      const idx = i * 4;
      if (posePresentMask[i]) {
        pose[idx] = (pose[idx] - centerX) / scale;
        pose[idx + 1] = (pose[idx + 1] - centerY) / scale;
        pose[idx + 2] = pose[idx + 2] / scale;
      } else {
        pose[idx] = 0.0;
        pose[idx + 1] = 0.0;
        pose[idx + 2] = 0.0;
        pose[idx + 3] = 0.0;
      }
    }
  } else {
    pose.fill(0.0);
  }

  norm.set(left, 0);
  norm.set(right, 63);
  norm.set(pose, 126);

  // Clean NaN / Inf values
  for (let i = 0; i < FEATURE_SIZE; i++) {
    if (isNaN(norm[i]) || !isFinite(norm[i])) {
      norm[i] = 0.0;
    }
  }

  return norm;
}

export function buildSignFeatureFromHands(
  hands: SignHandDetection[] | null,
  poseLandmarks: PoseLandmark[] | null,
): Float32Array {
  const bestLeft = hands
    ?.filter((hand) => hand.handedness.toLowerCase().startsWith("l"))
    .sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0))[0];
  const bestRight = hands
    ?.filter((hand) => hand.handedness.toLowerCase().startsWith("r"))
    .sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0))[0];

  const leftHand = new Float32Array(63);
  const rightHand = new Float32Array(63);
  const pose = new Float32Array(132);
  const sanitizedPose = sanitizeLandmarks(poseLandmarks, POSE_LANDMARK_COUNT, { x: 0, y: 0, z: 0, visibility: 0 });

  writeHand(leftHand, bestLeft?.landmarks);
  writeHand(rightHand, bestRight?.landmarks);

  for (let index = 0; index < POSE_LANDMARK_COUNT; index += 1) {
    const lm = sanitizedPose[index];
    const base = index * 4;
    pose[base] = lm.x;
    pose[base + 1] = lm.y;
    pose[base + 2] = lm.z;
    pose[base + 3] = (lm as PoseLandmark).visibility ?? 0;
  }

  const feature = new Float32Array(FEATURE_SIZE);
  feature.set(leftHand, 0);
  feature.set(rightHand, 63);
  feature.set(pose, 126);
  return cleanFeature(feature);
}
