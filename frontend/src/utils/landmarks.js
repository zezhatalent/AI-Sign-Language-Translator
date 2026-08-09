// Hand-landmark helpers.
//
// Mirrors the normalization used by the Python backend (server/app/
// sign_detector.py) so that features produced in the browser are identical to
// the ones used for training:
//
//   1. subtract the wrist (landmark 0)  -> translation invariant
//   2. divide by wrist -> middle-MCP (9) distance -> scale invariant
//   3. flatten to 63 values

export const NUM_LANDMARKS = 21;
export const WRIST = 0;
export const MIDDLE_MCP = 9;
export const FEATURE_DIM = 63;

export function normalizeLandmarks(landmarks) {
  if (!landmarks || landmarks.length !== NUM_LANDMARKS) return null;

  const pts = landmarks.map((l) => [l.x, l.y, l.z]);
  const wrist = pts[WRIST];
  const rel = pts.map((p) => [p[0] - wrist[0], p[1] - wrist[1], p[2] - wrist[2]]);
  const mcp = rel[MIDDLE_MCP];
  const span = Math.hypot(mcp[0], mcp[1], mcp[2]);
  if (span < 1e-6) return null;

  const out = new Array(FEATURE_DIM);
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    out[i * 3] = rel[i][0] / span;
    out[i * 3 + 1] = rel[i][1] / span;
    out[i * 3 + 2] = rel[i][2] / span;
  }
  return out;
}
