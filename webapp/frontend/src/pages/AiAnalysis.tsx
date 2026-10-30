import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, Card, Empty, ErrorBox, Field, fmtTime, num, pct, saveBlob, Spinner, Tabs, toCsv, toast, useAsync } from "../components/ui";
import type { PredictionBatch, PredictionRow } from "../types";

const NOTICE = "Research source-group classification only — not a corneal damage-severity assessment or a clinical diagnosis.";
const GROUP_COLOR: Record<string, string> = { h7: "#38bdf8", hm7: "#a78bfa", m7: "#2dd4bf" };

function ProbBars({ row }: { row: PredictionRow }) {
  const data = Object.entries(row.probabilities).map(([k, v]) => ({ group: k, p: v }));
  return <div style={{ height: 110 }}><ResponsiveContainer>
    <BarChart data={data} layout="vertical" margin={{ left: 0, right: 40, top: 4, bottom: 4 }}>
      <XAxis type="number" domain={[0, 1]} hide />
      <YAxis type="category" dataKey="group" width={44} tick={{ fill: "#cbd5e1", fontSize: 12 }} />
      <Tooltip formatter={(v) => pct(Number(v))} contentStyle={{ background: "#0f2342", border: "1px solid #1e3a5f" }} />
      <Bar dataKey="p" isAnimationActive={false} label={{ position: "right", fill: "#e2e8f0", fontSize: 12, formatter: (v: unknown) => pct(Number(v)) }}>
        {data.map((d) => <Cell key={d.group} fill={GROUP_COLOR[d.group] || "#64748b"} fillOpacity={d.group === row.predicted_source_group ? 1 : 0.45} />)}
      </Bar>
    </BarChart>
  </ResponsiveContainer></div>;
}

function ResultView({ batch, previews }: { batch: PredictionBatch; previews: Record<string, string> }) {
  const flat = useMemo(() => batch.predictions.map((r) => ({
    input_file: r.input_file, sha256: r.sha256, predicted_source_group: r.predicted_source_group,
    ...Object.fromEntries(Object.entries(r.probabilities).map(([k, v]) => [`probability_${k}`, v])),
    runtime_ms_per_image: r.runtime_ms_per_image, model_id: batch.model_id, batch_id: batch.batch_id,
    predicted_utc: batch.predicted_utc, notice: NOTICE,
  })), [batch]);
  return <Card title={`Results — ${batch.images} image(s)`} actions={<div className="btn-row">
    <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([toCsv(flat)], { type: "text/csv" }), `${batch.batch_id}.csv`)}>⇩ CSV</button>
    <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([JSON.stringify(batch, null, 2)], { type: "application/json" }), `${batch.batch_id}.json`)}>⇩ JSON</button>
  </div>}>
    <Banner tone="warn" title={NOTICE} />
    <dl className="dl compact">
      <dt>Model</dt><dd className="small">{batch.model_id}</dd>
      <dt>Target</dt><dd>{batch.prediction_target}</dd>
      <dt>Runtime</dt><dd>{num(batch.runtime_ms_total / 1000, 2)} s total (CPU) · batch {batch.batch_id} · {fmtTime(batch.predicted_utc)}</dd>
      {batch.folder && <><dt>Folder</dt><dd>{batch.folder} ({batch.folder_total_images} images{batch.truncated ? ", truncated to batch limit" : ""})</dd></>}
    </dl>
    <p className="muted small">{batch.probability_note}</p>
    <div className="pred-grid">{batch.predictions.map((r) => <div key={r.input_file + r.sha256} className="pred-card">
      {previews[r.input_file] && <img src={previews[r.input_file]} alt={r.input_file} />}
      <div className="pred-body">
        <div className="small break">{r.input_file}</div>
        <div className="pred-label">Resembles source group <strong style={{ color: GROUP_COLOR[r.predicted_source_group] }}>{r.predicted_source_group}</strong></div>
        <ProbBars row={r} />
        <div className="muted small">{r.image ? `${r.image.format} ${r.image.width}×${r.image.height} · ` : ""}{num(r.runtime_ms_per_image, 0)} ms/image · sha256 {r.sha256.slice(0, 12)}…</div>
      </div>
    </div>)}</div>
  </Card>;
}

export default function AiAnalysis() {
  const { can } = useAuth();
  const status = useAsync(() => api.aiStatus(), [], 0);
  const samples = useAsync(() => api.aiSamples(), [status.data?.state]);
  const [mode, setMode] = useState<"upload" | "samples" | "folder">("upload");
  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<Record<string, string>>({});
  const [folder, setFolder] = useState("datasets/PAMR/Hypo/MT 7");
  const [batch, setBatch] = useState<PredictionBatch | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (status.data?.state === "loading" || status.data?.state === "not_loaded") {
      const t = setTimeout(status.reload, 2500);
      return () => clearTimeout(t);
    }
  }, [status.data, status.reload]);

  function pick(list: FileList | null) {
    const arr = Array.from(list || []).filter((f) => /\.(jpe?g|png|tiff?|gif|bmp|webp)$/i.test(f.name));
    Object.values(previews).forEach((u) => u.startsWith("blob:") && URL.revokeObjectURL(u));
    const map: Record<string, string> = {};
    arr.slice(0, 60).forEach((f) => { if (!/\.tiff?$/i.test(f.name)) map[f.name] = URL.createObjectURL(f); });
    setFiles(arr); setPreviews(map); setBatch(null);
  }

  async function run(fn: () => Promise<PredictionBatch>) {
    setBusy(true); setError("");
    try { const b = await fn(); setBatch(b); toast(`Predicted ${b.images} image(s)`, "ok"); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); } finally { setBusy(false); }
  }

  const s = status.data;
  return <div className="page">
    <div className="page-head"><div><h1>AI Cornea Analysis</h1>
      <p className="muted">Runs the actual exported model: frozen DINOv2-small embedding + linear SVM, predicting experimental source group h7 / hm7 / m7.</p></div></div>
    <Banner tone="danger" title={NOTICE}>Outputs must not be used for transplantation, safety or severity decisions. Control/Mild/Moderate/Severe grading lives in the <Link to="/severity">Severity Workspace</Link> and has no trained model.</Banner>

    <Card title="Model status">
      {!s ? <Spinner /> : <>
        {s.state === "ready" && <Banner tone="ok" title="Exported model loaded (CPU)">Loaded in {s.load_seconds}s from the {s.bundle_origin}. Nothing is retrained at startup.</Banner>}
        {(s.state === "loading" || s.state === "not_loaded") && <Spinner label="Loading the exported model and DINOv2 checkpoint (CPU)…" />}
        {s.state === "error" && <Banner tone="danger" title="Model unavailable">{s.error}
          {can("operator") && <div><button className="btn btn-ghost btn-sm" onClick={async () => { await api.aiLoad(); status.reload(); }}>Retry loading</button></div>}</Banner>}
        {s.state === "ready" && <dl className="dl compact">
          <dt>Selected model</dt><dd><code>{s.selected_model}</code> · backbone {s.backbone}</dd>
          <dt>Task</dt><dd>{s.task}</dd>
          <dt>Not for</dt><dd>{s.not_for}</dd>
          <dt>Training data</dt><dd>{s.training_rows} PAMR images ({Object.entries(s.class_counts || {}).map(([k, v]) => `${k} ${v}`).join(", ")})</dd>
          <dt>Recorded CV</dt><dd>mean outer-fold macro-F1 {num(s.metrics?.outer_fold_macro_f1_mean)} ± {num(s.metrics?.outer_fold_macro_f1_sd)}; pooled OOF macro-F1 {num(s.metrics?.oof_macro_f1)}; balanced accuracy {num(s.metrics?.oof_balanced_accuracy)} <span className="muted small">(see erratum on <Link to="/results">Model Results</Link>)</span></dd>
          <dt>Preprocessing</dt><dd className="small">{s.preprocessing?.input}; handcrafted resize {s.preprocessing?.handcrafted?.join("×")}; DINOv2: {s.preprocessing?.dinov2}</dd>
          <dt>Model SHA-256</dt><dd className="small break">{s.model_sha256}</dd>
        </dl>}
      </>}
    </Card>

    {can("operator") ? <Card title="Run inference">
      <Tabs value={mode} onChange={(m) => { setMode(m); setBatch(null); }} options={[["upload", "Upload images"], ["samples", "Bundled samples"], ["folder", "Project folder"]]} />
      {mode === "upload" && <div className="stack">
        <div className="btn-row">
          <label className="btn btn-ghost file-btn">Choose images<input type="file" accept="image/*,.tif,.tiff" multiple onChange={(e) => pick(e.target.files)} /></label>
          <label className="btn btn-ghost file-btn">Choose a folder<input type="file" multiple {...{ webkitdirectory: "", directory: "" }} onChange={(e) => pick(e.target.files)} /></label>
          <span className="muted small">{files.length ? `${files.length} image(s) selected` : "JPEG, PNG, TIFF, GIF (first frame), BMP, WebP"}</span>
        </div>
        {files.length > 0 && <div className="thumb-row">{files.slice(0, 24).map((f) => previews[f.name] ? <img key={f.name} src={previews[f.name]} alt={f.name} /> : <div key={f.name} className="thumb-ph">{f.name}</div>)}</div>}
        <p className="muted small">Images are stored only on this server (webapp/data/uploads) and are never sent to third-party services.</p>
        <button className="btn btn-primary" disabled={busy || !files.length || s?.state !== "ready"} onClick={() => run(() => api.aiPredict(files))}>{busy ? "Running model…" : `Predict ${files.length || ""} image(s)`}</button>
      </div>}
      {mode === "samples" && <div className="stack">
        <p className="muted small">Six images bundled with the export (training images; a functional check of the pipeline, not an accuracy estimate).</p>
        <div className="thumb-row">{samples.data?.map((x) => <figure key={x.name} className="thumb-fig"><img src={api.aiSampleUrl(x.name)} alt={x.name} /><figcaption>{x.recorded_source_group}</figcaption></figure>)}</div>
        <button className="btn btn-primary" disabled={busy || !samples.data?.length} onClick={() => {
          const map: Record<string, string> = {}; samples.data!.forEach((x) => { map[x.name] = api.aiSampleUrl(x.name); });
          setPreviews(map); run(() => api.aiPredictSamples(samples.data!.map((x) => x.name)));
        }}>{busy ? "Running model…" : "Predict bundled samples"}</button>
      </div>}
      {mode === "folder" && <div className="stack">
        <Field label="Folder inside the project (relative path)" wide hint="e.g. datasets/PAMR/Hypo/MT 7 — confined to the project directory"><input value={folder} onChange={(e) => setFolder(e.target.value)} /></Field>
        <button className="btn btn-primary" disabled={busy || !folder.trim()} onClick={() => { setPreviews({}); run(() => api.aiPredictFolder(folder.trim())); }}>{busy ? "Running model…" : "Predict folder"}</button>
      </div>}
      <ErrorBox error={error} />
    </Card> : <Banner>Operator role required to run inference.</Banner>}

    {busy && <Spinner label="Extracting features and DINOv2 embeddings on CPU…" />}
    {batch ? <ResultView batch={batch} previews={previews} /> : !busy && <Empty>No prediction yet.</Empty>}
  </div>;
}
