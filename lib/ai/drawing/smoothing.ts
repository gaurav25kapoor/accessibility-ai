export interface SmoothedPoint {
  x: number;
  y: number;
  timestamp: number;
}

const ALPHA = 0.25;

export function smoothPoint(previous: SmoothedPoint, current: SmoothedPoint): SmoothedPoint {
  return {
    x: previous.x + ALPHA * (current.x - previous.x),
    y: previous.y + ALPHA * (current.y - previous.y),
    timestamp: current.timestamp,
  };
}

export function createStablePoint(point: SmoothedPoint, target: SmoothedPoint): SmoothedPoint {
  return smoothPoint(point, target);
}
