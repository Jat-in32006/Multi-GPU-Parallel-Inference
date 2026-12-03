// Thin client for the optional backend (server/app.py). The dashboard also works fully offline with file loading.
let token = '';
export const setToken = (t) => { token = t; };

async function call(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (token) headers['X-Token'] = token;
  if (opts.body) headers['Content-Type'] = 'application/json';
  const res = await fetch(path, { ...opts, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { /* not json */ }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export const api = {
  health: () => call('/api/health'),
  capabilities: () => call('/api/capabilities'),
  env: () => call('/api/env'),
  records: (source = 'all') => call(`/api/records?source=${encodeURIComponent(source)}`),
  recordSources: () => call('/api/record-sources'),
  files: () => call('/api/results'),
  startJob: (params) => call('/api/jobs', { method: 'POST', body: JSON.stringify(params) }),
  jobs: () => call('/api/jobs'),
  job: (id, tail = 8000) => call(`/api/jobs/${id}?tail=${tail}`),
  readiness: (modelPath, tp = 2) => call(`/api/readiness?tp=${tp}` + (modelPath ? `&model_path=${encodeURIComponent(modelPath)}` : '')),
  gpus: () => call('/api/gpus'),
  autopilotStatus: () => call('/api/autopilot/status'),
  startAutopilot: (params) => call('/api/autopilot/start', { method: 'POST', body: JSON.stringify(params) }),
  plan: (params) => call('/api/plan?' + new URLSearchParams(Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined && v !== ''))).toString()),
  startProgramme: (params) => call('/api/jobs/programme', { method: 'POST', body: JSON.stringify(params) }),
  startGpuTests: () => call('/api/jobs/gpu-tests', { method: 'POST' }),
  cancel: (id) => call(`/api/jobs/${id}/cancel`, { method: 'POST' }),
};
