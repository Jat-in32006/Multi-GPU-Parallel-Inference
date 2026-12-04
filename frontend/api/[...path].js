// Read-only serverless API for the hosted dashboard. It serves the results bundled by
// scripts/bundle_results.py so the deployed site reports "online" and can switch collections.
// Starting jobs/runs is intentionally unsupported here: that needs the real backend on a GPU machine.
import fs from 'node:fs';
import path from 'node:path';

const READ_ONLY =
  'This hosted dashboard is a read-only snapshot. Run the backend on the GPU machine ' +
  '(launchers/serve.sh or launchers/autopilot.sh) to start runs or the autopilot.';

function loadSnapshot() {
  const file = path.join(process.cwd(), 'api', '_data', 'snapshot.json');
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

export default function handler(req, res) {
  const send = (code, body) => {
    res.statusCode = code;
    res.setHeader('content-type', 'application/json; charset=utf-8');
    res.setHeader('cache-control', 'no-store');
    res.end(JSON.stringify(body));
  };

  let snap;
  try {
    snap = loadSnapshot();
  } catch (e) {
    return send(500, { detail: `snapshot unavailable: ${e.message}` });
  }

  // Vercel does not populate req.query.path for a catch-all Node function, so read the URL.
  const url = new URL(String(req.url || '/'), 'http://localhost');
  const route = url.pathname.replace(/^\/api/, '') || '/';

  if (req.method !== 'GET') return send(501, { detail: READ_ONLY });

  const source = url.searchParams.get('source') || 'all';
  const pick = (id) => {
    if (id === 'all') {
      return {
        bench: [...snap.sources.kaggle.bench, ...snap.sources.nvidia_lab.bench],
        comm: [...snap.sources.kaggle.comm, ...snap.sources.nvidia_lab.comm],
      };
    }
    return snap.sources[id] || { bench: [], comm: [] };
  };

  if (route === '/health') return send(200, { ok: true, snapshot: true });
  if (route === '/capabilities') return send(200, snap.caps);
  if (route === '/env') return send(200, snap.env);
  if (route === '/records') return send(200, pick(source));
  if (route === '/record-sources') {
    const out = {};
    for (const id of Object.keys(snap.sources)) {
      out[id] = {
        bench: snap.sources[id].bench.length,
        comm: snap.sources[id].comm.length,
        files: snap.sources[id].files,
      };
    }
    return send(200, out);
  }
  if (route === '/results') {
    const files = [...snap.sources.kaggle.files, ...snap.sources.nvidia_lab.files];
    return send(200, files.map((name) => ({ name, bytes: null, modified: null, records: null })));
  }
  if (route === '/gpus') return send(200, []);
  if (route === '/readiness') {
    return send(200, {
      ready: true, blockers: [], checks: [], gpus: [], topology: null,
      gpu_count: snap.caps.gpu_count, message: 'Hosted read-only snapshot of the T4 results.',
    });
  }
  if (route === '/autopilot/status') return send(200, { state: 'idle', stages: [], message: READ_ONLY });
  if (route === '/jobs') return send(200, []);
  if (route === '/plan') return send(501, { detail: READ_ONLY });
  return send(404, { detail: `unknown endpoint /api${route}` });
}
