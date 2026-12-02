import React from 'react';
import { hasGpuData, topologyText } from '../lib/analyze.js';

export default function EnvPanel({ rows }) {
  if (!rows.length) return null;
  const gpu = hasGpuData(rows);
  const envs = new Map();
  for (const r of rows) {
    const e = r.env || {};
    const sig = JSON.stringify([e.gpus, e.nvidia_smi_driver, e.torch_cuda, e.nccl, e.packages]);
    if (!envs.has(sig)) envs.set(sig, e);
  }
  const e = [...envs.values()].find((x) => x.cuda_available) || [...envs.values()][0];
  const topo = topologyText(rows);
  const pk = e.packages || {};
  return (
    <section className="card">
      <h2>Environment <span className="muted">(PDF §11: record topology, driver, NCCL and library versions)</span></h2>
      {!gpu && (
        <div className="banner warn" role="alert">
          <strong>No GPU data loaded.</strong> These records come from CPU (gloo) runs or lack GPU information. They show that the pipeline works;{' '}
          <strong>they are not GPU performance results</strong> and must not be reported as such.
        </div>
      )}
      <dl className="grid2">
        <dt>GPUs</dt><dd>{(e.gpus || []).length ? e.gpus.join(', ') : 'none recorded'}</dd>
        <dt>Driver</dt><dd>{e.nvidia_smi_driver && !String(e.nvidia_smi_driver).startsWith('unavailable') ? e.nvidia_smi_driver : '—'}</dd>
        <dt>CUDA (torch build) / NCCL</dt><dd>{e.torch_cuda ?? '—'} / {e.nccl ?? '—'}</dd>
        <dt>torch / transformers / deepspeed / vllm</dt>
        <dd>{[pk.torch, pk.transformers, pk.deepspeed, pk.vllm].map((v) => v ?? '—').join(' / ')}</dd>
        <dt>Python / platform</dt><dd>{e.python} · {e.platform}</dd>
        <dt>Distinct environments in data</dt><dd>{envs.size}{envs.size > 1 ? ' (results from different machines/versions are mixed!)' : ''}</dd>
      </dl>
      {topo ? <pre className="topo">{topo}</pre> : <p className="muted">No topology recorded (<code>nvidia-smi topo -m</code> unavailable).</p>}
    </section>
  );
}
