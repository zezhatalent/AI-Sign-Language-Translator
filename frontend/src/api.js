// Backend connectivity helpers.
//
// The FastAPI backend runs on http://localhost:8000 (override with
// VITE_API_PORT / VITE_API_HOST in frontend/.env).

const HOST = window.location.hostname || 'localhost';
const PORT = (import.meta.env && import.meta.env.VITE_API_PORT) || '8000';
const API_HOST = (import.meta.env && import.meta.env.VITE_API_HOST) || HOST;

export const API_BASE = `http://${API_HOST}:${PORT}`;
export const WS_URL = `ws://${API_HOST}:${PORT}/ws/detect`;

export async function apiGet(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`${path} -> HTTP ${res.status}`);
  return res.json();
}

export async function apiPost(path, body = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} -> HTTP ${res.status}`);
  return res.json();
}
