import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type DragEvent as ReactDragEvent, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api";
import { useAuth } from "../../auth";
import { Banner, Empty, ErrorBox, num, pct, saveBlob, toCsv, toast, useAsync } from "../../components/ui";
import { EnhanceToggle, MicroScope, useMicroEnhance } from "../../components/micro";
import { AI_FEATURES, COND_COLOR, SEVERITY, SEV_TONE } from "../Nucleus";
import type { NucAiBatch, NucAiPrediction, SevClass } from "../../types";
import "../../styles/analyze.css";

// /analyze — upload micrographs, grade them with the four-class AI severity model.
// Same API flow as AiSeverity() in pages/Nucleus.tsx, with a drop-zone-first UX.

type DemoItem = { index: number; file: string; name: string; kind: string; expected: string };
type Busy = { phase: "fetch" | "grade"; n: number };
type Filter = "All" | SevClass;

const SAMPLE_KEYS = ["real", ...SEVERITY, "all"] as const;
const STEPS = ["Finding nuclei…", "Reading the pattern…", "Grading…"];
const MAX_THUMBS = 40;
const ALL_DOT = `conic-gradient(${COND_COLOR.Control} 0 25%, ${COND_COLOR.Mild} 0 50%, ${COND_COLOR.Moderate} 0 75%, ${COND_COLOR.Severe} 0)`;

const isTiff = (f: File) => /\.tiff?$/i.test(f.name) || f.type === "image/tiff";
const isImage = (f: File) => f.type.startsWith("image/") || /\.(tiff?|jpe?g|png|bmp|gif|webp)$/i.test(f.name);
const fileKey = (f: File) => `${f.name}:${f.size}:${f.lastModified}`;
const plural = (n: number, w = "image") => `${n} ${w}${n === 1 ? "" : "s"}`;
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const reduceMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
/** Same selection rule as AiSeverity.runDemo. */
const sampleMatch = (d: DemoItem, kind: string) => kind === "all" || d.expected === kind || (kind === "real" && d.kind.startsWith("real"));
/** Ground truth compares on the first word ("Control (real)" -> "Control"). */
const isCorrect = (exp: string | undefined, p: NucAiPrediction) => exp?.split(" ")[0] === p.predicted_class;

/** Flips to true one tick after mount so CSS transitions animate from their zero state. */
function useMounted() {
  const [on, setOn] = useState(false);
  useEffect(() => { const t = window.setTimeout(() => setOn(true), 30); return () => window.clearTimeout(t); }, []);
  return on;
}

export default function AnalyzePage() {
  const { can } = useAuth();
  const operator = can("operator");
  const [enhance, setEnhance] = useMicroEnhance();
  const model = useAsync(() => api.nucSeverityAiModel(), []);
  const demo = useAsync(() => api.nucSeverityAiDemo(), []);

  const [files, setFiles] = useState<File[]>([]);
  const [thumbs, setThumbs] = useState<{ file: File; url: string }[]>([]);
  const [expected, setExpected] = useState<Record<string, string>>({});
  const [batch, setBatch] = useState<NucAiBatch | null>(null);
  const [busy, setBusy] = useState<Busy | null>(null);
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);
  const dragDepth = useRef(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const outRef = useRef<HTMLDivElement>(null);

  const m = model.data?.manifest;
  const ready = Boolean(model.data?.available);
  const unavailable = model.data !== null && !model.data.available;
  const zoneDisabled = !operator || Boolean(busy) || unavailable;

  // object-URL thumbnails (TIFF gets a placeholder tile); revoked on change/unmount
  useEffect(() => {
    const next = files.map((file) => ({ file, url: isTiff(file) ? "" : URL.createObjectURL(file) }));
    setThumbs(next);
    return () => next.forEach((t) => t.url && URL.revokeObjectURL(t.url));
  }, [files]);

  const addFiles = useCallback((list: File[]) => {
    const imgs = list.filter(isImage);
    const skipped = list.length - imgs.length;
    if (skipped) toast(`Skipped ${skipped} file${skipped === 1 ? "" : "s"} that ${skipped === 1 ? "isn't an image" : "aren't images"}`, "warn");
    if (!imgs.length) return;
    setFiles((prev) => { const seen = new Set(prev.map(fileKey)); return [...prev, ...imgs.filter((f) => !seen.has(fileKey(f)))]; });
    setBatch(null); setExpected({}); setError("");
  }, []);

  // paste-from-clipboard (operators, when idle)
  useEffect(() => {
    if (zoneDisabled) return;
    const onPaste = (e: ClipboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t?.closest?.("input, textarea, [contenteditable='true']")) return;
      const fs = Array.from(e.clipboardData?.files || []);
      if (!fs.length) return;
      e.preventDefault();
      addFiles(fs);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [zoneDisabled, addFiles]);

  // a file dropped just outside the zone should not navigate the browser away
  useEffect(() => {
    const guard = (e: DragEvent) => { if (e.dataTransfer?.types?.includes("Files")) e.preventDefault(); };
    window.addEventListener("dragover", guard);
    window.addEventListener("drop", guard);
    return () => { window.removeEventListener("dragover", guard); window.removeEventListener("drop", guard); };
  }, []);

  // keep the progress panel / results in view
  useEffect(() => {
    if (!busy && !batch) return;
    outRef.current?.scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: batch ? "start" : "nearest" });
  }, [Boolean(busy), batch]); // eslint-disable-line react-hooks/exhaustive-deps

  async function grade(list: File[]) {
    setBusy({ phase: "grade", n: list.length }); setError(""); setBatch(null);
    try { const b = await api.nucSeverityAi(list); setBatch(b); toast(`Graded ${b.images} image(s)`, "ok"); }
    catch (e) { setError(errText(e)); }
    finally { setBusy(null); }
  }

  async function runDemo(kind: string) {
    const items = (demo.data || []).filter((d) => sampleMatch(d, kind));
    if (!items.length) return;
    setBusy({ phase: "fetch", n: items.length }); setError(""); setBatch(null);
    let fs: File[];
    try {
      fs = await Promise.all(items.map(async (d) => {
        const res = await fetch(api.nucSeverityAiDemoUrl(d.index), { credentials: "same-origin" });
        if (!res.ok) throw new Error(`Could not load sample ${d.name} (${res.status})`);
        return new File([await res.blob()], d.name, { type: "image/jpeg" });
      }));
    } catch (e) { setError(errText(e)); setBusy(null); return; }
    setExpected(Object.fromEntries(items.map((d) => [d.name, d.kind.startsWith("real") ? "Control (real)" : d.expected])));
    setFiles([]);
    await grade(fs);
  }

  function browse() { if (!zoneDisabled) inputRef.current?.click(); }
  function onKey(e: ReactKeyboardEvent) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); browse(); } }
  function onDragEnter(e: ReactDragEvent) { e.preventDefault(); if (zoneDisabled) return; dragDepth.current += 1; setOver(true); }
  function onDragOver(e: ReactDragEvent) { e.preventDefault(); e.dataTransfer.dropEffect = zoneDisabled ? "none" : "copy"; }
  function onDragLeave() { dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setOver(false); }
  function onDrop(e: ReactDragEvent) {
    e.preventDefault(); dragDepth.current = 0; setOver(false);
    if (!zoneDisabled) addFiles(Array.from(e.dataTransfer.files || []));
  }

  const demoList: DemoItem[] = useMemo(() => demo.data || [], [demo.data]);
  const demoParents = useMemo(() => new Set(demoList.map((d) => d.file.split("__")[0].replace(/^.*\//, "").replace("REAL_", "").replace(".jpg", ""))).size, [demoList]);
  const totalMb = files.reduce((s, f) => s + f.size, 0) / 1048576;
  const hint = !operator ? "Operator role required to grade images"
    : unavailable ? "The grading model isn't available right now"
    : "or click to browse · JPG, PNG, TIFF · one image or a batch";

  return <MicroScope enhance={enhance} className="page az-page">
    <header className="page-head az-head">
      <div>
        <h1>Analyze micrographs</h1>
        <p>Drop corneal endothelium DAPI images and the AI grades each one Control, Mild, Moderate or Severe.</p>
      </div>
      <div className="az-head-right">
        <EnhanceToggle on={enhance} onChange={setEnhance} />
        <Link to="/accuracy" className="az-model-chip" title="See how this model was validated">
          <i className={`az-status ${ready ? "ok" : unavailable || model.error ? "warn" : ""}`} aria-hidden />
          {m ? <span className="mono">{m.model_version}</span> : <span>{model.loading ? "Loading model…" : "Model unavailable"}</span>}
          <span className="az-model-link">Model accuracy →</span>
        </Link>
      </div>
    </header>

    {model.error && <div className="az-stack"><ErrorBox error={model.error} /><div><button className="btn btn-ghost btn-sm" onClick={() => model.reload()}>Try again</button></div></div>}
    {unavailable && <Banner tone="warn" title="The AI severity model isn't installed yet">{model.data?.notice}</Banner>}

    <section className="card az-hero" aria-label="Upload micrographs">
      <div className={`az-drop${over ? " is-over" : ""}${zoneDisabled ? " is-disabled" : ""}`}
        role="button" tabIndex={zoneDisabled ? -1 : 0} aria-disabled={zoneDisabled} aria-describedby="az-drop-hint"
        aria-label="Choose DAPI micrographs to grade"
        onClick={browse} onKeyDown={onKey} onDragEnter={onDragEnter} onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}>
        <NucleusIcon />
        <div className="az-drop-title">{over ? "Release to add" : "Drop DAPI micrographs here"}</div>
        <div className={`az-drop-hint${!operator ? " is-lock" : ""}`} id="az-drop-hint">{!operator && <span aria-hidden>🔒 </span>}{hint}</div>
        {!zoneDisabled && <div className="az-drop-kbd">You can also paste an image with <kbd>Ctrl</kbd> + <kbd>V</kbd></div>}
      </div>
      <input ref={inputRef} type="file" accept="image/*,.tif,.tiff" multiple className="az-file-input" tabIndex={-1} aria-hidden
        onChange={(e) => { addFiles(Array.from(e.target.files || [])); e.target.value = ""; }} />

      {files.length > 0 && <div className="az-tray">
        <div className="az-tray-head">
          <div><strong>{plural(files.length)}</strong> ready <span className="muted small">· {totalMb < 0.1 ? "<0.1" : totalMb.toFixed(1)} MB</span></div>
          <button className="btn btn-ghost btn-sm" disabled={Boolean(busy)} onClick={() => setFiles([])}>Clear</button>
        </div>
        <ul className="az-thumbs" aria-label="Selected images">
          {thumbs.slice(0, MAX_THUMBS).map(({ file, url }, i) => <li key={fileKey(file)} className="az-thumb" style={{ "--i": Math.min(i, 12) } as CSSProperties}>
            {url ? <img src={url} alt={file.name} data-zoom="" data-caption={file.name} />
              : <div className="az-thumb-ph" title={file.name}><b>TIFF</b><small>{file.name}</small></div>}
            <button className="az-thumb-x" aria-label={`Remove ${file.name}`} disabled={Boolean(busy)}
              onClick={() => setFiles((fs) => fs.filter((f) => f !== file))}>×</button>
          </li>)}
          {files.length > MAX_THUMBS && <li className="az-thumb az-thumb-more">+{files.length - MAX_THUMBS}</li>}
        </ul>
        <div className="az-go-wrap">
          <button className="btn btn-primary btn-lg az-go" disabled={!operator || !ready || Boolean(busy)}
            onClick={() => { setExpected({}); grade(files); }}>
            {busy ? "Grading…" : `Grade ${plural(files.length)}`}
          </button>
          {!ready && model.loading && <span className="muted small">Checking the model…</span>}
        </div>
      </div>}

      {operator && demoList.length > 0 && <div className="az-samples">
        <div className="az-samples-head">
          <span className="az-samples-title">No image handy? Try a sample</span>
          <span className="muted small">{plural(demoList.length)} held out from {demoParents} micrograph{demoParents === 1 ? "" : "s"} the exported model never saw: real images plus synthetic Control → Severe versions.</span>
        </div>
        <div className="az-chips">
          {SAMPLE_KEYS.map((k) => {
            const n = demoList.filter((d) => sampleMatch(d, k)).length;
            if (!n) return null;
            const label = k === "real" ? "Real" : k === "all" ? "All" : k;
            const dot = k === "real" ? "var(--dapi)" : k === "all" ? ALL_DOT : COND_COLOR[k];
            return <button key={k} className={`az-chip${k === "all" ? " az-chip-all" : ""}`} disabled={Boolean(busy) || !ready}
              onClick={() => runDemo(k)} title={`Grade ${plural(n, "sample")}`}>
              <i className="az-dot" style={{ background: dot }} aria-hidden />{label}<span className="az-chip-n">{n}</span>
            </button>;
          })}
        </div>
      </div>}

      <p className="az-honest">Research use only, not a diagnosis. Grades come from a synthetic damage benchmark built from real micrographs; no expert-graded damaged tissue yet.</p>
    </section>

    <div ref={outRef} className="az-out">
      <ErrorBox error={error} />
      {busy && <Progress busy={busy} />}
      {batch && !busy && <Results batch={batch} expected={expected} />}
    </div>

    <footer className="az-foot">
      <span>Want the transparent rule-based grader or expert annotation?</span>
      <Link to="/lab">Research lab →</Link>
    </footer>
  </MicroScope>;
}

// ------------------------------------------------------------------ hero icon: a DAPI field of view + upload badge
function NucleusIcon() {
  const nuclei: [number, number, number, number, number][] = [
    [30, 31, 7, 5.5, -20], [47, 24, 6.5, 5, 10], [62, 36, 7, 5.5, 35], [41, 45, 7.5, 6, 0],
    [26, 53, 6, 5, -30], [55, 56, 7, 5.5, 15], [38, 66, 6, 4.8, 25], [64, 49, 4.5, 3.8, 0],
  ];
  return <svg className="az-icon" viewBox="0 0 96 96" aria-hidden focusable="false">
    <defs>
      <radialGradient id="az-nuc-g" cx="40%" cy="35%" r="70%"><stop offset="0" stopColor="#e3f8ff" /><stop offset=".5" stopColor="#5fd4ff" /><stop offset="1" stopColor="#1b6fa8" /></radialGradient>
      <linearGradient id="az-badge-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#5b4ce0" /><stop offset="1" stopColor="#7c5cf0" /></linearGradient>
    </defs>
    <circle cx="44" cy="44" r="40" fill="#fff" />
    <circle cx="44" cy="44" r="36" fill="#05070d" />
    {nuclei.map(([x, y, rx, ry, a], i) => <ellipse key={i} className="az-icon-nuc" style={{ "--k": i } as CSSProperties}
      cx={x} cy={y} rx={rx} ry={ry} transform={`rotate(${a} ${x} ${y})`} fill="url(#az-nuc-g)" />)}
    <circle cx="44" cy="44" r="36" fill="none" stroke="rgba(28,29,41,.12)" strokeWidth="1" />
    <g className="az-icon-badge">
      <circle cx="74" cy="74" r="15" fill="url(#az-badge-g)" stroke="#fff" strokeWidth="3" />
      <path d="M74 81V67.5M68 73l6-6 6 6" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
    </g>
  </svg>;
}

// ------------------------------------------------------------------ grading progress
function Progress({ busy }: { busy: Busy }) {
  const [step, setStep] = useState(0);
  useEffect(() => {
    setStep(0);
    if (busy.phase === "fetch") return;
    const t = window.setInterval(() => setStep((s) => (s + 1) % STEPS.length), 1800);
    return () => window.clearInterval(t);
  }, [busy.phase]);
  const text = busy.phase === "fetch" ? "Fetching sample images…" : STEPS[step];
  return <section className="card az-progress" role="status" aria-live="polite">
    <div className="az-scan" aria-hidden><span className="az-scan-cells" /><span className="az-scan-line" /></div>
    <div className="az-progress-text">
      <div className="eyebrow">Grading in progress</div>
      <div className="az-step" key={text}>{text}</div>
      <div className="muted small">{busy.phase === "fetch" ? `Loading ${plural(busy.n, "sample")} from the held-out set` : `${plural(busy.n)} · about 3 s per image`}</div>
      <div className="az-bar"><i /></div>
    </div>
  </section>;
}

// ------------------------------------------------------------------ results
function Results({ batch, expected }: { batch: NucAiBatch; expected: Record<string, string> }) {
  const [filter, setFilter] = useState<Filter>("All");
  const preds = batch.predictions;
  const counts = useMemo(() => Object.fromEntries(SEVERITY.map((k) => [k, preds.filter((p) => p.predicted_class === k).length])) as Record<SevClass, number>, [preds]);
  const hasTruth = Object.keys(expected).length > 0;
  const correct = preds.filter((p) => isCorrect(expected[p.filename], p)).length;
  // identical flattened export to AiSeverity
  const flat = useMemo(() => preds.map((p) => ({ filename: p.filename, sha256: p.sha256, predicted_class: p.predicted_class,
    confidence: p.confidence, expected_grade: p.expected_grade, ...p.probabilities, warnings: p.warnings.join("; "), model_version: p.model_version })), [preds]);
  const shown = filter === "All" ? preds : preds.filter((p) => p.predicted_class === filter);
  const total = preds.length || 1;

  return <section className="az-results" aria-label="Grading results">
    <div className="card az-summary">
      <div className="az-summary-top">
        <div className="az-summary-left">
          <div className="az-count"><strong>{preds.length}</strong> graded</div>
          {hasTruth && preds.length > 0 && <span className="az-acc" title="Compared with the known grade of each sample">✓ {correct} / {preds.length} correct on samples</span>}
        </div>
        <div className="az-exports">
          <button className="btn btn-ghost btn-sm" disabled={!flat.length} onClick={() => saveBlob(new Blob([toCsv(flat)], { type: "text/csv" }), "nucleus_ai_severity.csv")}>⇩ CSV</button>
          <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([JSON.stringify(batch, null, 2)], { type: "application/json" }), "nucleus_ai_severity.json")}>⇩ JSON</button>
        </div>
      </div>
      {preds.length > 0 && <div className="az-dist" role="img" aria-label={`Grade distribution: ${SEVERITY.map((k) => `${k} ${counts[k]}`).join(", ")}`}>
        {SEVERITY.filter((k) => counts[k] > 0).map((k) => <span key={k} style={{ width: `${(counts[k] / total) * 100}%`, background: COND_COLOR[k] }} title={`${k}: ${counts[k]}`} />)}
      </div>}
      <div className="az-filters" role="group" aria-label="Filter results by grade">
        {(["All", ...SEVERITY] as Filter[]).map((k) => {
          const n = k === "All" ? preds.length : counts[k];
          return <button key={k} className="az-filter" aria-pressed={filter === k} disabled={k !== "All" && !n} onClick={() => setFilter(k)}>
            {k !== "All" && <i className="az-dot" style={{ background: COND_COLOR[k] }} aria-hidden />}{k}<span className="az-chip-n">{n}</span>
          </button>;
        })}
      </div>
      <p className="az-note">{batch.probability_note}{batch.model_version && <> · model <span className="mono">{batch.model_version}</span></>}</p>
    </div>
    {shown.length > 0
      ? <div className="az-grid">{shown.map((p, i) => <ResultCard key={p.sha256 + p.filename} p={p} i={i} exp={expected[p.filename]} />)}</div>
      : <Empty>{preds.length ? `No images were graded ${filter} in this batch.` : "The server returned no predictions for this batch."}</Empty>}
  </section>;
}

function ResultCard({ p, i, exp }: { p: NucAiPrediction; i: number; exp?: string }) {
  const on = useMounted();
  const tone = SEV_TONE[p.predicted_class] || "neutral";
  const ok = exp ? isCorrect(exp, p) : null;
  const g = Math.max(0, Math.min(3, Number(p.expected_grade) || 0));
  const x = (g / 3) * 100;
  const probs = p.probabilities || ({} as Record<SevClass, number>);
  const top = SEVERITY.reduce((a, b) => ((probs[b] || 0) > (probs[a] || 0) ? b : a), SEVERITY[0]);
  const feats = AI_FEATURES.filter(([k]) => p.measured_features?.[k] !== undefined);
  const warnings = p.warnings || [];

  return <article className={`az-card az-sev-${tone}`} style={{ "--i": Math.min(i, 12) } as CSSProperties}>
    {p.overlay
      ? <div className="micro-mat az-stage"><img src={p.overlay} alt={`Segmentation overlay of ${p.filename}`} loading="lazy"
          data-caption={`${p.filename} · ${p.predicted_class} ${pct(p.confidence)} · nuclei outlined in yellow`} /></div>
      : <div className="az-stage az-stage-empty">No overlay returned</div>}
    <div className="az-card-body">
      <div className="az-file" title={p.filename}>{p.filename}</div>
      <div className="az-verdict">
        <div className="az-verdict-main">
          <div className="az-grade-eyebrow">AI grade</div>
          <div className="az-grade">{p.predicted_class}</div>
          {exp && <div className={`az-truth ${ok ? "ok" : "bad"}`}>{ok ? "✓ correct" : "✗"} · ground truth <strong>{exp}</strong></div>}
        </div>
        <Ring value={p.confidence} on={on} />
      </div>

      <div className="az-probs" aria-label="Class probabilities">
        {SEVERITY.map((k) => <div key={k} className={`az-prob${k === top ? " is-top" : ""}`}>
          <span>{k}</span>
          <div className="az-prob-bar"><i style={{ width: on ? `${Math.round((probs[k] || 0) * 100)}%` : 0, background: COND_COLOR[k] }} /></div>
          <span className="mono">{pct(probs[k] || 0)}</span>
        </div>)}
      </div>

      <div className="az-scale" role="img" aria-label={`Expected grade ${num(p.expected_grade, 2)} on a scale from 0 (Control) to 3 (Severe)`}>
        <div className="az-scale-head">Ordinal scale <span>0 = Control · 3 = Severe</span></div>
        <div className="az-scale-track">
          <span className="az-scale-pin" style={{ left: `${on ? x : 0}%` }}>
            <span className="az-scale-tag" style={{ transform: `translateX(-${on ? x : 0}%)` }}>expected grade {num(p.expected_grade, 1)}</span>
          </span>
        </div>
        <div className="az-scale-ticks" aria-hidden>
          {SEVERITY.map((k, j) => <span key={k} style={{ left: `${(j / 3) * 100}%`, transform: `translateX(-${(j / 3) * 100}%)` }}>{k}</span>)}
        </div>
      </div>

      {warnings.length > 0 && <div className="az-warn" role="note"><span aria-hidden>⚠ </span>{warnings.join("; ")}</div>}

      {feats.length > 0 && <details className="az-details">
        <summary>What the AI measured</summary>
        <div className="az-legend"><i aria-hidden /> yellow outlines = segmented nuclei</div>
        <dl>{feats.map(([k, lbl]) => {
          const v = p.measured_features[k];
          return [<dt key={k + "t"}>{lbl}</dt>, <dd key={k + "d"}>{Number.isInteger(v) ? String(v) : num(v)}</dd>];
        })}</dl>
      </details>}
    </div>
  </article>;
}

function Ring({ value, on }: { value: number; on: boolean }) {
  const r = 31, c = 2 * Math.PI * r;
  const v = Math.max(0, Math.min(1, Number(value) || 0));
  return <div className="az-ring" role="img" aria-label={`Confidence ${pct(v, 0)}`}>
    <svg viewBox="0 0 76 76" aria-hidden focusable="false">
      <circle className="az-ring-bg" cx="38" cy="38" r={r} />
      <circle className="az-ring-fg" cx="38" cy="38" r={r} strokeDasharray={c} strokeDashoffset={on ? c * (1 - v) : c} />
    </svg>
    <div className="az-ring-txt"><b>{pct(v, 0)}</b><small>confidence</small></div>
  </div>;
}
