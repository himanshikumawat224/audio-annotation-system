
/**
 * Application Entry Point
 *
 * Loads the main React application, imports global styles,
 * and mounts the application into the root HTML element.
 */

import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App.jsx';
import './styles.css';

// Create the React root and render the application.
ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
