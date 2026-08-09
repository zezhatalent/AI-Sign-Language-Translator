import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './index.css';

// NOTE: StrictMode is intentionally not used here - it double-mounts effects
// in development, which would open the webcam / MediaPipe pipeline twice.
createRoot(document.getElementById('root')).render(<App />);
