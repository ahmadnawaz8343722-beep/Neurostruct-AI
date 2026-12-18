// NeuroStruct-AI Runtime Backend Configuration
//
// Local development: automatically targets http://localhost:8000.
// Netlify cloud deployment:
//   Option A (Recommended): Set the API_BASE_URL environment variable in
//     Netlify -> Site configuration -> Environment variables (e.g.
//     https://<your-hf-username>-neurostruct-ai.hf.space). netlify.toml
//     automatically regenerates this file during deploy.
//   Option B: Replace the production URL below directly.
(function () {
  if (window.API_BASE_URL) return;
  const host = window.location.hostname;
  const isLocal = host === "localhost" || host === "127.0.0.1" || host === "";
  window.API_BASE_URL = isLocal
    ? "http://localhost:8000"
    : "https://ahmad515292-neurostruct.hf.space";
})();
