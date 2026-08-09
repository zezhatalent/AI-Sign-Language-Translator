import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * Minimal WebSocket wrapper with reconnect support.
 *
 * `send()` returns false when the socket is not open (the caller can then
 * fall back to REST polling). Handlers registered with `onMessage()` are
 * invoked with the parsed JSON payload.
 */
export function useWebSocket(url, { reconnect = true } = {}) {
  const wsRef = useRef(null);
  const handlersRef = useRef([]);
  const [state, setState] = useState('closed'); // connecting | open | closed | error
  const [error, setError] = useState(null);
  const reconnectRef = useRef(true);
  reconnectRef.current = reconnect;

  const connect = useCallback(() => {
    if (wsRef.current) return;
    let ws;
    try {
      ws = new WebSocket(url);
    } catch (err) {
      setError(err.message || String(err));
      setState('error');
      return;
    }
    wsRef.current = ws;
    setState('connecting');

    ws.onopen = () => {
      setState('open');
      setError(null);
    };
    ws.onclose = () => {
      wsRef.current = null;
      setState('closed');
      if (reconnectRef.current) {
        setTimeout(() => {
          if (reconnectRef.current) connect();
        }, 1500);
      }
    };
    ws.onerror = () => {
      setError('WebSocket connection error');
      setState('error');
    };
    ws.onmessage = (event) => {
      let data;
      try {
        data = JSON.parse(event.data);
      } catch {
        return;
      }
      handlersRef.current.forEach((h) => h(data));
    };
  }, [url]);

  useEffect(() => {
    connect();
    return () => {
      reconnectRef.current = false;
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [connect]);

  const send = useCallback((msg) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(msg));
      return true;
    }
    return false;
  }, []);

  const onMessage = useCallback((handler) => {
    handlersRef.current.push(handler);
    return () => {
      handlersRef.current = handlersRef.current.filter((h) => h !== handler);
    };
  }, []);

  return { state, error, send, onMessage };
}
