import type { FingerDiagnostics, GestureLabel, HandLandmark } from "@/types/whiteboard";

const distance = (a: HandLandmark, b: HandLandmark) =>
  Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

const jointAngle = (a: HandLandmark, b: HandLandmark, c: HandLandmark) => {
  const ab = { x: a.x-b.x, y: a.y-b.y, z: a.z-b.z };
  const cb = { x: c.x-b.x, y: c.y-b.y, z: c.z-b.z };
  const denominator = Math.hypot(ab.x,ab.y,ab.z) * Math.hypot(cb.x,cb.y,cb.z);
  const cosine = denominator ? (ab.x*cb.x+ab.y*cb.y+ab.z*cb.z)/denominator : 1;
  return Math.acos(Math.max(-1,Math.min(1,cosine))) * 180 / Math.PI;
};

const fingerState = (l: HandLandmark[], mcp: number, pip: number, dip: number, tip: number) => {
  const pipAngle = jointAngle(l[mcp],l[pip],l[dip]);
  const dipAngle = jointAngle(l[pip],l[dip],l[tip]);
  const extended = pipAngle > 145 && dipAngle > 145 && distance(l[tip],l[0]) > distance(l[pip],l[0]) * 1.08;
  const folded = pipAngle < 125 || distance(l[tip],l[0]) < distance(l[pip],l[0]) * 1.04;
  return { extended, folded, pipAngle, dipAngle };
};

export interface GeometryResult { diagnostics: FingerDiagnostics; confidence: number; description: string }

export function analyzeHandGeometry(l: HandLandmark[], pinchActive: boolean): GeometryResult | null {
  if (l.length !== 21) return null;
  const palmSize = Math.max(.0001,distance(l[0],l[9]));
  const pinchDistance = distance(l[4],l[8]);
  const pinchRatio = pinchDistance / palmSize;
  const index=fingerState(l,5,6,7,8), middle=fingerState(l,9,10,11,12);
  const ring=fingerState(l,13,14,15,16), pinky=fingerState(l,17,18,19,20);
  const thumbMcp=jointAngle(l[1],l[2],l[3]), thumbIp=jointAngle(l[2],l[3],l[4]);
  const thumbExtended=thumbMcp>135&&thumbIp>145&&distance(l[4],l[0])>palmSize*.82;
  const pinching = pinchActive ? pinchRatio < .35 : pinchRatio < .25;
  const open=index.extended&&middle.extended&&ring.extended&&pinky.extended;
  const fist=index.folded&&middle.folded&&ring.folded&&pinky.folded&&!thumbExtended;
  const peace=index.extended&&middle.extended&&ring.folded&&pinky.folded;
  const pointer=index.extended&&middle.folded&&ring.folded&&pinky.folded;
  const thumbsUp=thumbExtended&&index.folded&&middle.folded&&ring.folded&&pinky.folded&&l[4].y<l[2].y&&l[4].y<l[0].y-palmSize*.45;
  let candidate:GestureLabel="unknown",confidence=.35,description="Raw geometry does not match a gesture.";
  if(pinching){candidate="pinch";confidence=Math.min(.99,Math.max(.7,1-pinchRatio));description="Pinch: drawing."}
  else if(thumbsUp){candidate="thumbs-up";confidence=.9;description="Thumbs up: save."}
  else if(open){candidate="open-palm";confidence=.94;description="Open palm: paused."}
  else if(peace){candidate="peace";confidence=.92;description="Peace sign: eraser."}
  else if(fist){candidate="fist";confidence=.92;description="Closed fist: hold to finish."}
  else if(pointer){candidate="index-finger";confidence=.92;description="Index finger: pointer."}
  return {confidence,description,diagnostics:{thumbExtended,indexExtended:index.extended,middleExtended:middle.extended,ringExtended:ring.extended,pinkyExtended:pinky.extended,pinchDistance,palmSize,pinchRatio,angles:{thumbMcp,thumbIp,indexPip:index.pipAngle,indexDip:index.dipAngle,middlePip:middle.pipAngle,middleDip:middle.dipAngle,ringPip:ring.pipAngle,ringDip:ring.dipAngle,pinkyPip:pinky.pipAngle,pinkyDip:pinky.dipAngle},candidate,stableFrames:0}};
}
