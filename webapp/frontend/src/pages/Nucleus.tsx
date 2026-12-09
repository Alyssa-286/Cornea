import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, Cell, ErrorBar, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, Card, download, Empty, ErrorBox, Field, Kpi, Modal, num, pct, Pill, saveBlob, Spinner, Tabs, toCsv, toast, useAsync } from "../components/ui";
import type { NucAiBatch, NucAugmentation, NucBatch, NucImage, NucOverview, NucPipeline, NucPrediction, NucProvisionalBatch, NucResults } from "../types";

type Tab = "overview" | "gallery" | "audit" | "augment" | "preprocess" | "models" | "infer" | "ai" | "severity" | "annotate" | "report" | "readiness";
const TABS: [Tab, string][] = [
  ["overview", "1 · Overview"], ["gallery", "2 · Gallery"], ["audit", "3 · Audit"], ["augment", "4 · Augmentation"],
  ["preprocess", "5 · Preprocessing"], ["models", "6 · Models"], ["infer", "7 · Condition pilot"], ["ai", "8 · Severity AI (4-class)"],
  ["severity", "9 · Severity (rule-based)"], ["annotate", "10 · Annotation"], ["report", "11 · Report"], ["readiness", "12 · Readiness"],
];
// condition colours (pilot) + ordinal severity colours (Control < Mild < Moderate < Severe)
const COND_COLOR: Record<string, string> = { Control: "#22c55e", Hypo: "#f59e0b", "Hypo+Met": "#a78bfa", Met: "#38bdf8", Mild: "#facc15", Moderate: "#fb923c", Severe: "#ef4444" };
const SEVERITY = ["Control", "Mild", "Moderate", "Severe"] as const;
const tip = { background: "#0f2342", border: "1px solid #1e3a5f" };

function CondPill({ c }: { c: string }) {
  const tone = c === "Control" ? "ok" : c === "Hypo" ? "warn" : c === "Hypo+Met" ? "violet" : c === "Met" ? "blue" : "neutral";
  return <Pill tone={tone}>{c || "—"}</Pill>;
}

// ------------------------------------------------------------------ 1 overview
function Overview({ o }: { o: NucOverview }) {
  const s = o.summary;
  const counts = Object.entries(s.unique_primary_by_condition || {});
  return <>
    <div className="kpi-grid">
      <Kpi label="Primary Nucleus files" value={s.primary_files} hint={`${s.deekshaakka_files} in deekshaakka (H1) + archive Controls + 7-day series`} />
      <Kpi label="Unique images (SHA-256)" value={s.unique_primary_images_by_sha256} hint={`${s.exact_duplicate_pairs} exact-duplicate pairs removed from counts`} />
      <Kpi label="Model-eligible originals" value={s.model_eligible_condition_pilot} hint={`${s.model_eligible_leakage_groups} leakage groups`} />
      <Kpi label="Augmented training files" value={o.augmentation.generated_files ?? "—"} hint={`${o.augmentation.views_per_image} views / original · training only`} />
      <Kpi label="Verified severity labels" value={s.verified_severity_labels} tone="warn" hint="Control / Mild / Moderate / Severe" />
    </div>
    <div className="grid-2">
      <Card title="Unique images by experimental condition">
        <table className="table"><thead><tr><th>Condition</th><th>Unique images</th><th>Model-eligible</th></tr></thead><tbody>
          {counts.map(([c, n]) => <tr key={c}><td><CondPill c={c} /></td><td>{String(n)}</td><td>{String(s.model_eligible_by_condition?.[c] ?? 0)}</td></tr>)}
        </tbody></table>
        <p className="muted small">Conditions come from the documented experiment folders and slide deck — never from filenames or image appearance. They are experimental conditions, <strong>not</strong> severity grades.</p>
      </Card>
      <Card title="By magnification (unique)">
        <table className="table"><tbody>{Object.entries(s.unique_primary_by_magnification || {}).map(([m, n]) => <tr key={m}><td>{m}</td><td>{String(n)}</td></tr>)}</tbody></table>
        <p className="muted small">All 11 Controls are 40X. A magnification-only baseline is reported on the Models tab to show this confound is not what the model learns.</p>
      </Card>
    </div>
    <Card title="Severity readiness (Control < Mild < Moderate < Severe)">
      <Banner tone="warn" title="Four-class severity model: not available">{o.severity_blocker?.notice}</Banner>
      <div className="check-grid">{o.severity_readiness.checks.map((c) => <div key={c.check} className="check"><span>{c.passed ? "✔" : "✖"}</span> {c.check} — {c.value}</div>)}</div>
      <p className="muted small">{o.severity_readiness.next_step}</p>
    </Card>
    <Card title="Missing metadata">
      <ul>{(s.missing_metadata || []).map((m: string) => <li key={m} className="small">{m}</li>)}</ul>
      <p className="muted small">{o.pamr_isolation}</p>
    </Card>
  </>;
}

// ------------------------------------------------------------------ 2 gallery
function Gallery({ onOpen }: { onOpen: (img: NucImage) => void }) {
  const [condition, setCondition] = useState("");
  const [scope, setScope] = useState("primary");
  const imgs = useAsync(() => api.nucImages({ scope, condition }), [scope, condition]);
  return <Card title="Original image gallery" actions={<div className="filters">
    <select value={scope} onChange={(e) => setScope(e.target.value)}><option value="primary">Primary files</option><option value="alternate_export_reference">Alternate H1 exports</option><option value="all">All</option></select>
    <select value={condition} onChange={(e) => setCondition(e.target.value)}><option value="">All conditions</option>{["Control", "Hypo", "Hypo+Met", "Met", "H1 (undocumented)"].map((c) => <option key={c}>{c}</option>)}</select>
  </div>}>
    <ErrorBox error={imgs.error} />
    {!imgs.data ? <Spinner /> : <div className="nuc-grid">{imgs.data.map((im) => <button key={im.image_id} className="nuc-tile" onClick={() => onOpen(im)}>
      <img loading="lazy" src={api.nucThumbUrl(im.image_id, 240)} alt={im.filename} />
      <div className="nuc-tile-meta"><CondPill c={im.condition} /> <span className="small">{im.magnification}</span>
        {im.duplicate_role !== "representative" && <Pill tone="danger">duplicate</Pill>}
        {im.model_eligible !== "True" && im.duplicate_role === "representative" && <Pill tone="warn">excluded</Pill>}</div>
      <div className="small break muted">{im.filename}</div>
    </button>)}</div>}
    <p className="muted small">Thumbnails use a display-only contrast stretch and blue-cyan colour map; the originals are untouched.</p>
  </Card>;
}

function ImageModal({ img, onClose }: { img: NucImage; onClose: () => void }) {
  return <Modal title={img.filename} onClose={onClose} wide>
    <div className="grid-2">
      <img className="report-img" src={api.nucThumbUrl(img.image_id, 720)} alt={img.filename} />
      <dl className="dl compact">
        <dt>Path</dt><dd className="small break">datasets/{img.relative_path}</dd>
        <dt>Condition</dt><dd><CondPill c={img.condition} /> <span className="small">{img.condition_detail}</span></dd>
        <dt>Magnification</dt><dd>{img.magnification || "unknown"} {img.is_mip === "True" && <Pill>MIP</Pill>}</dd>
        <dt>Format</dt><dd>{img.format} {img.mode} {img.width}×{img.height} · {(Number(img.file_size_bytes) / 1024).toFixed(0)} KB</dd>
        <dt>SHA-256</dt><dd className="small break mono">{img.sha256}</dd>
        <dt>Duplicate role</dt><dd>{img.duplicate_role}{img.relation ? ` — ${img.relation}` : ""}</dd>
        <dt>Leakage group</dt><dd className="mono small">{img.leakage_group}</dd>
        <dt>Acquisition</dt><dd className="small">{img.acquisition_group}</dd>
        {img.source_file && <><dt>Source</dt><dd className="small break">{img.source_file}</dd></>}
        <dt>Modelling</dt><dd>{img.model_eligible === "True" ? <Pill tone="ok">eligible</Pill> : <span className="small">{img.exclusion_reason}</span>}</dd>
        {img.quality_issues && <><dt>Quality</dt><dd className="small text-warn">{img.quality_issues}</dd></>}
      </dl>
    </div>
  </Modal>;
}

// ------------------------------------------------------------------ 3 audit
function Audit({ o }: { o: NucOverview }) {
  const dups = useAsync(() => api.nucDuplicates(), []);
  const s = o.summary;
  return <>
    <div className="kpi-grid">
      <Kpi label="Exact duplicate pairs" value={s.exact_duplicate_pairs} hint={`${s.exact_duplicate_groups} groups (SHA-256)`} />
      <Kpi label="Near-duplicate pairs" value={s.near_duplicate_pairs_suspected} hint="pHash ≤ 8 or rotation/flip-aware correlation ≥ 0.92" />
      <Kpi label="H1 (deekshaakka)" value={`${s.deekshaakka_files} → ${s.deekshaakka_unique}`} hint="8 '_MIP' files are byte-identical copies" />
      <Kpi label="Excluded from modelling" value={Object.keys(s.excluded_primary || {}).length} />
    </div>
    <Card title="Contact sheets">
      <div className="report-grid">{["nucleus_h1_deekshaakka.jpg", "nucleus_duplicate_pairs.jpg", "nucleus_all_primary.jpg"].map((f) =>
        <a key={f} href={api.nucFileUrl(f)} target="_blank" rel="noreferrer"><img className="report-img" src={api.nucFileUrl(f)} alt={f} /><div className="small">{f}</div></a>)}</div>
    </Card>
    <Card title="Duplicate and related-image pairs">
      {!dups.data ? <Spinner /> : <div className="table-wrap"><table className="table"><thead><tr><th>Image A</th><th>Image B</th><th>Relation</th><th>pHash Δ</th><th>corr</th></tr></thead>
        <tbody>{dups.data.map((d, i) => <tr key={i}><td className="small break">{d.image_a}</td><td className="small break">{d.image_b}</td>
          <td>{d.relation === "exact_duplicate" ? <Pill tone="danger">exact</Pill> : <Pill tone="warn">near</Pill>}</td><td>{d.phash_hamming}</td><td>{d.max_dihedral_corr_64px}</td></tr>)}</tbody></table></div>}
      <p className="muted small">Visual inspection: the 4 within-condition near-duplicate pairs are the same field re-acquired (shifted / re-focused). Every duplicate family is one leakage group and can never be split between training and validation.</p>
    </Card>
    <Card title="Excluded primary files">
      <table className="table"><tbody>{Object.entries(s.excluded_primary || {}).map(([p, r]) => <tr key={p}><td className="small break">{p}</td><td className="small">{String(r)}</td></tr>)}</tbody></table>
    </Card>
  </>;
}

// ------------------------------------------------------------------ 4 augmentation
function Augmentation() {
  const aug = useAsync(() => api.nucAugmentation(), []);
  const [kind, setKind] = useState("experimental_condition");
  const [n, setN] = useState(6);
  if (!aug.data) return <Spinner />;
  const a: NucAugmentation = aug.data;
  const parents = a.parents.filter((p) => p.label_kind === kind);
  return <>
    <Card title="Augmentation pipeline">
      <div className="kpi-grid">
        <Kpi label="Generated files" value={a.total_files} />
        <Kpi label="Views per original" value={a.summary.views_per_image} hint={`policy ${a.summary.policy} · seed ${a.summary.seed}`} />
        <Kpi label="Training parents" value={a.summary.condition_pilot_parents} />
        <Kpi label="Unlabelled preview parents" value={a.summary.unlabelled_preview_parents} />
      </div>
      <ul>{a.rules.map((r) => <li key={r} className="small">{r}</li>)}</ul>
      <a href={api.nucFileUrl("augmentation_catalogue.jpg")} target="_blank" rel="noreferrer"><img className="report-img" src={api.nucFileUrl("augmentation_catalogue.jpg")} alt="catalogue" /></a>
      <p className="muted small">Full catalogue: 90/180/270° rotations, horizontal/vertical flips, flip + rotation, ±5/10/15° rotations (reflect padding), translation ≤ 4 %, zoom ×1.08, brightness/contrast ±10 %, Gaussian noise σ 0.01.</p>
    </Card>
    <Card title="Before / after" actions={<div className="filters">
      <select value={kind} onChange={(e) => setKind(e.target.value)}><option value="experimental_condition">Condition-pilot training views</option><option value="unlabelled_preview">Unlabelled H1 preview</option></select>
    </div>}>
      {parents.slice(0, n).map((p) => <div key={p.parent_image_id} className="aug-row">
        <figure className="thumb-fig"><img src={api.nucThumbUrl(p.parent_image_id, 200)} alt="original" /><figcaption><strong>ORIGINAL</strong><br />{p.parent_filename}{p.verified_class && <> · <CondPill c={p.verified_class} /></>}</figcaption></figure>
        {p.views.map((v) => <figure key={v.index} className="thumb-fig" title={`${v.description}; seed ${v.seed}; ${v.realised}`}><img loading="lazy" src={api.nucAugThumbUrl(v.index, 200)} alt={v.transform} /><figcaption>{v.transform}</figcaption></figure>)}
      </div>)}
      {parents.length > n && <button className="btn btn-ghost btn-sm" onClick={() => setN(n + 6)}>Show more ({parents.length - n} remaining)</button>}
    </Card>
  </>;
}

// ------------------------------------------------------------------ 5 preprocessing
function Preprocessing() {
  const imgs = useAsync(() => api.nucImages({ scope: "primary" }), []);
  const [id, setId] = useState("");
  useEffect(() => { if (!id && imgs.data?.length) setId(imgs.data.find((x) => x.model_eligible === "True")?.image_id || imgs.data[0].image_id); }, [imgs.data, id]);
  return <Card title="Preprocessing preview" actions={imgs.data && <select value={id} onChange={(e) => setId(e.target.value)}>
    {imgs.data.filter((x) => x.duplicate_role === "representative").map((x) => <option key={x.image_id} value={x.image_id}>{x.condition} · {x.filename}</option>)}</select>}>
    {id ? <img className="report-img" src={api.nucPreprocessUrl(id)} alt="preprocessing steps" /> : <Spinner />}
    <dl className="dl compact">
      <dt>Channel</dt><dd>DAPI = blue channel (red/green carry only JPEG noise, mean &lt; 3/255). No hue change or channel swap.</dd>
      <dt>Geometry</dt><dd>Aspect ratio preserved (zero-pad to square), area resize to the canonical 512 px; encoders get 224 px <em>without</em> centre-cropping.</dd>
      <dt>Intensity</dt><dd>float in [0,1]; no per-image normalisation of model input. Display previews use a 1–99.5 % stretch only.</dd>
      <dt>Denoising</dt><dd>None — JPEG noise is low and smoothing would blur nuclear edges (a 2 px Gaussian is used only before the Otsu morphology mask).</dd>
      <dt>Normalisation</dt><dd>Median imputation + standardisation fitted inside each training fold only.</dd>
      <dt>Tiling</dt><dd>Not used: whole-field images already contain 15–150 nuclei; tiling would multiply correlated samples without adding independent specimens.</dd>
    </dl>
  </Card>;
}

// ------------------------------------------------------------------ 6 models
function Models() {
  const res = useAsync(() => api.nucResults(), []);
  if (!res.data) return <Spinner />;
  const r: NucResults = res.data;
  if (!r.available) return <Banner tone="warn" title="No Nucleus evaluation available">{r.reason}</Banner>;
  const m = r.metrics, cv = m.cross_validation, sel = m.selected;
  const isSeverity = m.task_id === "severity";
  const rows = r.comparison.filter((c) => c.policy === "standard8" || c.policy === "online_augmentation" || c.model === "majority" || c.model === "magnification_only")
    .map((c) => ({ name: `${c.feature_set} / ${c.model}`, f1: Number(c.outer_macro_f1_mean), sd: Number(c.outer_macro_f1_sd), base: c.model === "majority" || c.model === "magnification_only", sel: c.feature_set === sel.feature_set && c.model === sel.model && c.policy === "standard8" }))
    .sort((a, b) => b.f1 - a.f1);
  const cm = cv.pooled_oof_first_repeat.confusion_matrix as number[][];
  const labels = cv.pooled_oof_first_repeat.confusion_matrix_labels as string[];
  return <>
    {isSeverity ? <Banner tone="ok" title="Four-class severity model (Control < Mild < Moderate < Severe)">{m.notice}</Banner>
      : <Banner tone="warn" title="Exploratory experimental-condition pilot — not severity">{m.notice}</Banner>}
    <div className="kpi-grid">
      <Kpi label="CV macro-F1 (mean ± SD)" value={`${num(cv.outer_macro_f1_mean, 3)} ± ${num(cv.outer_macro_f1_sd, 3)}`} hint="3 × 5-fold stratified group CV, outer folds" />
      <Kpi label="CV balanced accuracy" value={num(cv.outer_balanced_accuracy_mean, 3)} />
      <Kpi label="Pooled OOF MCC" value={num(cv.pooled_oof_mcc_mean_over_repeats, 3)} />
      <Kpi label="Majority / magnification baseline" value={`${num(m.baselines?.majority?.outer_macro_f1_mean, 2)} / ${num(m.baselines?.magnification_only?.outer_macro_f1_mean, 2)}`} hint="macro-F1" />
      {isSeverity ? <Kpi label="QWK / ordinal MAE (pooled OOF)" value={`${num(cv.pooled_oof_first_repeat.quadratic_weighted_kappa, 3)} / ${num(cv.pooled_oof_first_repeat.mean_absolute_ordinal_error, 3)}`} />
        : <Kpi label="Training macro-F1 (not generalisation)" value={num(m.training_performance?.macro_f1, 3)} tone="warn" />}
      <Kpi label="Independent test" value="none" tone="unknown" hint="no specimen IDs" />
    </div>
    <Card title={`Selected: ${sel.feature_set} / ${sel.model}`}>
      <dl className="dl compact">
        <dt>Selection rule</dt><dd>{sel.selection_rule}</dd>
        <dt>Within tie margin</dt><dd className="small">{(sel.tied_candidates || []).join(" · ")}</dd>
        <dt>Final parameters</dt><dd className="mono small">{JSON.stringify(sel.final_params)}</dd>
        <dt>Validation</dt><dd className="small">{m.validation.scheme}. {m.validation.grouping}. {m.validation.augmentation}.</dd>
        <dt>Test set</dt><dd className="small">{m.validation.independent_test_note}</dd>
      </dl>
    </Card>
    <div className="grid-2">
      <Card title="Confusion matrix (out-of-fold, repeat seed 42)">
        <table className="table confusion"><thead><tr><th>recorded ↓ / predicted →</th>{labels.map((l) => <th key={l}>{l}</th>)}</tr></thead>
          <tbody>{cm.map((row, i) => <tr key={i}><th>{labels[i]}</th>{row.map((v, j) => <td key={j} style={{ background: i === j ? "rgba(45,212,191,.25)" : v ? "rgba(239,68,68,.15)" : undefined }}>{v}</td>)}</tr>)}</tbody></table>
      </Card>
      <Card title="Per-class performance (out-of-fold, seed 42)">
        <table className="table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>n</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead>
          <tbody>{labels.map((c) => { const pc = cv.pooled_oof_first_repeat.per_class[c]; return <tr key={c}><td><CondPill c={c} /></td>
            <td>{num(pc.precision, 2)}</td><td>{num(pc.recall, 2)}</td><td>{num(pc.f1, 2)}</td><td>{pc.support}</td>
            <td>{num(cv.pooled_oof_first_repeat.per_class_roc_auc?.[c], 2)}</td><td>{num(cv.pooled_oof_first_repeat.per_class_pr_auc?.[c], 2)}</td></tr>; })}</tbody></table>
        <p className="muted small">QWK / ordinal MAE: {cv.pooled_oof_first_repeat.ordinal_metrics_note}</p>
      </Card>
    </div>
    <Card title="Algorithm comparison — mean outer-fold macro-F1 ± SD">
      <div style={{ height: Math.max(300, rows.length * 20) }}><ResponsiveContainer>
        <BarChart data={rows} layout="vertical" margin={{ left: 10, right: 30, top: 4, bottom: 4 }}>
          <XAxis type="number" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
          <YAxis type="category" dataKey="name" width={250} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
          <Tooltip formatter={(v) => num(Number(v), 3)} contentStyle={tip} />
          <Bar dataKey="f1" isAnimationActive={false}>
            {rows.map((d) => <Cell key={d.name} fill={d.sel ? "#2dd4bf" : d.base ? "#64748b" : "#38bdf8"} fillOpacity={d.sel ? 1 : 0.7} />)}
            <ErrorBar dataKey="sd" width={3} stroke="#cbd5e1" />
          </Bar>
        </BarChart>
      </ResponsiveContainer></div>
    </Card>
    <Card title="Augmentation ablation (reported; the policy was pre-declared, not re-selected)">
      <table className="table"><thead><tr><th>Candidate</th><th>Policy</th><th>Views</th><th>macro-F1</th></tr></thead>
        <tbody>{(m.augmentation_ablation || []).map((a, i) => <tr key={i}><td>{a.feature_set} / {a.model}</td><td>{a.policy}</td><td>{a.views_per_image}</td><td>{num(a.outer_macro_f1_mean, 3)} ± {num(a.outer_macro_f1_sd, 3)}</td></tr>)}</tbody></table>
    </Card>
    <Card title="Out-of-fold accuracy by magnification">
      <table className="table"><tbody>{Object.entries(m.oof_by_magnification || {}).map(([k, v]) => <tr key={k}><td>{k}</td><td>{pct(v.accuracy)}</td><td className="small">{Object.entries(v.true_class_counts_per_repeat).map(([c, n]) => `${c} ${n}`).join(", ")}</td></tr>)}</tbody></table>
    </Card>
  </>;
}

// ------------------------------------------------------------------ 7 inference
function ProbBars({ p, top }: { p: NucPrediction; top: string }) {
  const data = Object.entries(p.probabilities).map(([k, v]) => ({ k, v }));
  return <div style={{ height: 120 }}><ResponsiveContainer>
    <BarChart data={data} layout="vertical" margin={{ left: 0, right: 44, top: 2, bottom: 2 }}>
      <XAxis type="number" domain={[0, 1]} hide /><YAxis type="category" dataKey="k" width={70} tick={{ fill: "#cbd5e1", fontSize: 12 }} />
      <Tooltip formatter={(v) => pct(Number(v))} contentStyle={tip} />
      <Bar dataKey="v" isAnimationActive={false} label={{ position: "right", fill: "#e2e8f0", fontSize: 12, formatter: (v: unknown) => pct(Number(v)) }}>
        {data.map((d) => <Cell key={d.k} fill={COND_COLOR[d.k] || "#64748b"} fillOpacity={d.k === top ? 1 : 0.4} />)}
      </Bar>
    </BarChart></ResponsiveContainer></div>;
}

// ------------------------------------------------------------------ 8 four-class AI severity (synthetic damage benchmark)
const SEV_TONE: Record<string, "ok" | "warn" | "danger" | "neutral" | "violet"> = { Control: "ok", Mild: "warn", Moderate: "violet", Severe: "danger" };
const AI_FEATURES: [string, string][] = [
  ["nuclei_count", "Nuclei segmented"], ["density_scalefree", "Nuclear coverage (scale-free density)"], ["gap_fraction", "Cell-free gap fraction"],
  ["area_cv", "Nuclear area CV (pleomorphism)"], ["irregular_fraction", "Irregular nuclei fraction"], ["bright_small_fraction", "Condensed (pyknotic-like) fraction"],
  ["fragment_ratio", "DAPI fragments per nucleus"], ["spacing_index", "Spacing index"],
];

function mdTable(md: string): string[][] {
  return md.split("\n").filter((l) => l.startsWith("|") && !l.includes("---")).map((l) => l.split("|").slice(1, -1).map((c) => c.trim().replace(/\*\*/g, "").replace(/`/g, "")));
}

function SevBars({ probs }: { probs: Record<string, number> }) {
  return <div className="stack">{SEVERITY.map((k) =>
    <div key={k} className="prob-row"><span className="small">{k}</span>
      <div className="prob-bar"><i style={{ width: `${Math.round((probs[k] || 0) * 100)}%`, background: COND_COLOR[k] }} /></div>
      <span className="small mono">{pct(probs[k] || 0)}</span></div>)}</div>;
}

function AiSeverity() {
  const { can } = useAuth();
  const model = useAsync(() => api.nucSeverityAiModel(), []);
  const demo = useAsync(() => api.nucSeverityAiDemo(), []);
  const [expected, setExpected] = useState<Record<string, string>>({});
  const [files, setFiles] = useState<File[]>([]);
  const [batch, setBatch] = useState<NucAiBatch | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function run(list: File[] = files) {
    setBusy(true); setError("");
    try { const b = await api.nucSeverityAi(list); setBatch(b); toast(`Graded ${b.images} image(s)`, "ok"); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }
  async function runDemo(kind: "all" | string) {
    const items = (demo.data || []).filter((d) => kind === "all" || d.expected === kind || (kind === "real" && d.kind.startsWith("real")));
    setBusy(true); setError("");
    try {
      const fs = await Promise.all(items.map(async (d) => new File([await (await fetch(api.nucSeverityAiDemoUrl(d.index), { credentials: "same-origin" })).blob()], d.name, { type: "image/jpeg" })));
      setExpected(Object.fromEntries(items.map((d) => [d.name, d.kind.startsWith("real") ? "Control (real)" : d.expected])));
      setFiles([]); setBusy(false); await run(fs);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); setBusy(false); }
  }
  const m = model.data?.manifest;
  const cv = m?.cv_results;
  const rows = useMemo(() => mdTable(model.data?.comparison_md || ""), [model.data]);
  const flat = useMemo(() => (batch?.predictions || []).map((p) => ({ filename: p.filename, sha256: p.sha256, predicted_class: p.predicted_class,
    confidence: p.confidence, expected_grade: p.expected_grade, ...p.probabilities, warnings: p.warnings.join("; "), model_version: p.model_version })), [batch]);
  if (model.error) return <ErrorBox error={model.error} />;
  if (!model.data) return <Spinner />;
  if (!model.data.available || !m || !cv) return <Banner tone="warn" title="AI severity model not installed">{model.data.notice}</Banner>;
  const harmonised = Boolean((m.synthesis as Record<string, unknown>)?.harmonisation);
  return <>
    <Banner tone="info" title="Four-class AI severity grading · Control / Mild / Moderate / Severe">
      {m.notice} Model {m.model_version}: {m.model_kind === "timm_finetuned" ? <>{m.feature_set}, ImageNet-pretrained backbone <span className="mono">{m.backbone}</span></> : <>frozen {m.backbone} foundation features ({m.feature_set}) with a logistic-regression head</>}; {m.tta}.
    </Banner>
    <div className="kpi-grid">
      <Kpi label={`Macro-F1 (grouped 5-fold${m.model_kind === "timm_finetuned" ? "" : " × 3"})`} value={`${num(cv.fold_mean.macro_f1[0])} ± ${num(cv.fold_mean.macro_f1[1])}`} hint={`95% CI ${num(cv.macro_f1_ci95[0])}–${num(cv.macro_f1_ci95[1])}`} tone="ok" />
      <Kpi label="Quadratic weighted κ" value={num(cv.fold_mean.qwk[0])} hint={`95% CI ${num(cv.qwk_ci95[0])}–${num(cv.qwk_ci95[1])}`} tone="ok" />
      <Kpi label="Accuracy" value={pct(cv.pooled.accuracy)} hint={`MAE ${num(cv.pooled.mae_grades)} grades`} />
      <Kpi label="Real images called Control" value={pct(m.real_image_check.real_control_rate)} hint="out-of-fold, untouched real micrographs" />
    </div>
    <Card title="Per-class F1 and confusion matrix (held-out real parents)">
      <div className="table-wrap"><table className="table"><thead><tr><th>Grade</th>{SEVERITY.map((c) => <th key={c}><Pill tone={SEV_TONE[c]}>{c}</Pill></th>)}</tr></thead><tbody>
        <tr><th>F1</th>{SEVERITY.map((c) => <td key={c} className="mono">{num(cv.pooled.per_class_f1[c])}</td>)}</tr>
        {(cv.confusion || []).map((r, i) => <tr key={i}><th>true {SEVERITY[i]}</th>{r.map((v, j) => <td key={j} className="mono" style={i === j ? { color: "#22c55e", fontWeight: 700 } : undefined}>{v}</td>)}</tr>)}
      </tbody></table></div>
      <p className="muted small">Rows = true grade, columns = predicted grade (out-of-fold, repeat 0).</p>
    </Card>
    <Card title="How it was trained and validated">
      <dl className="dl compact">
        <dt>Training data</dt><dd>{m.training_images} images from {m.training_parents} real DAPI micrographs; every real image re-rendered as Control and damaged at Mild / Moderate / Severe</dd>
        <dt>Damage mechanisms</dt><dd>clustered cell loss, compensatory enlargement, pleomorphism, pyknosis, karyorrhexis, irregular outlines, DAPI fading</dd>
        <dt>Generative realism</dt><dd>{harmonised ? "DDPM (diffusion model) trained on the real micrographs; SDEdit harmonisation applied to every class" : "mechanism-based synthesis with null-damage Control resynthesis. A DDPM (diffusion model) trained on the real micrographs was also tested as an SDEdit harmoniser; it did not improve realism, so it is reported as a negative result and not used (see report)"}</dd>
        <dt>Validation</dt><dd>{m.cv_protocol}</dd>
        <dt>Real-image check</dt><dd>{m.real_image_check.real_pred_counts.map((n, i) => `${SEVERITY[i]} ${n}`).join(" · ")}</dd>
        {m.selection && <><dt>Selection rule</dt><dd>{m.selection}</dd></>}
        <dt>Evidence status</dt><dd><Pill tone="warn">{m.evidence_status}</Pill></dd>
      </dl>
    </Card>
    {rows.length > 1 && <Card title="Model comparison (same grouped folds)"><div className="table-wrap"><table className="table">
      <thead><tr>{rows[0].map((h) => <th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.slice(1).map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={j > 1 ? "mono" : undefined}>{c}</td>)}</tr>)}</tbody></table></div></Card>}
    {can("operator") && (demo.data?.length ?? 0) > 0 && <Card title={`Held-out demo set (${demo.data!.length} images from ${new Set(demo.data!.map((d) => d.file.split("__")[0].replace(/^.*\//, "").replace("REAL_", "").replace(".jpg", ""))).size} micrographs the model never saw)`}>
      <p className="muted small">Untouched real micrographs plus synthetic Control / Mild / Moderate / Severe versions of them (datasets/Nucleus/synthetic_demo).</p>
      <div className="btn-row">
        <button className="btn btn-primary" disabled={busy} onClick={() => runDemo("all")}>Grade all demo images</button>
        {["real", ...SEVERITY].map((k) => <button key={k} className="btn btn-ghost btn-sm" disabled={busy} onClick={() => runDemo(k)}>{k === "real" ? "Real only" : k}</button>)}
      </div>
    </Card>}
    {can("operator") ? <Card title="Grade images">
      <div className="stack">
        <div className="btn-row">
          <label className="btn btn-ghost file-btn">Upload DAPI image(s)<input type="file" accept="image/*,.tif,.tiff" multiple onChange={(e) => { setFiles(Array.from(e.target.files || [])); setBatch(null); }} /></label>
          <span className="muted small">{files.length ? `${files.length} selected` : "single image or a batch · held-out demo images: datasets/Nucleus/synthetic_demo/"}</span>
        </div>
        <div className="btn-row"><button className="btn btn-primary" disabled={busy || !files.length} onClick={() => { setExpected({}); run(); }}>{busy ? "Grading…" : `Grade ${files.length || ""} image(s)`}</button></div>
      </div>
      <ErrorBox error={error} />
    </Card> : <Banner>Operator role required to run grading.</Banner>}
    {busy && <Spinner label="Running the severity model and measuring nuclei…" />}
    {batch && <Card title={`AI severity grades — ${batch.images} image(s)`} actions={<div className="btn-row">
      <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([toCsv(flat)], { type: "text/csv" }), "nucleus_ai_severity.csv")}>⇩ CSV</button>
      <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([JSON.stringify(batch, null, 2)], { type: "application/json" }), "nucleus_ai_severity.json")}>⇩ JSON</button></div>}>
      <p className="muted small">{batch.probability_note}{Object.keys(expected).length > 0 && ` · Demo accuracy: ${batch.predictions.filter((p) => expected[p.filename]?.split(" ")[0] === p.predicted_class).length} / ${batch.predictions.length}`}</p>
      <div className="pred-grid">{batch.predictions.map((p) => <div key={p.sha256 + p.filename} className="pred-card">
        {p.overlay && <div className="micro-mat"><img src={p.overlay} alt={`Segmentation overlay of ${p.filename}`} data-caption={`${p.filename} · ${p.predicted_class} ${pct(p.confidence)} · nuclei outlined in yellow`} /></div>}
        <div className="stack pred-body">
          <div className="btn-row"><strong className="break">{p.filename}</strong></div>
          <div className="btn-row"><Pill tone={SEV_TONE[p.predicted_class]}>{p.predicted_class}</Pill>
            <span className="muted small">confidence {pct(p.confidence)} · expected grade {num(p.expected_grade)} (0 = Control, 3 = Severe)</span></div>
          {expected[p.filename] && <div className="small">Ground truth: <strong>{expected[p.filename]}</strong> {expected[p.filename].split(" ")[0] === p.predicted_class ? <span style={{ color: "#22c55e" }}>✓ correct</span> : <span style={{ color: "#ef4444" }}>✗</span>}</div>}
          <SevBars probs={p.probabilities} />
          {p.warnings.length > 0 && <p className="small" style={{ color: "#facc15" }}>⚠ {p.warnings.join("; ")}</p>}
          <dl className="dl compact">{AI_FEATURES.filter(([k]) => p.measured_features[k] !== undefined).map(([k, lbl]) =>
            [<dt key={k + "t"}>{lbl}</dt>, <dd key={k + "d"} className="mono">{Number.isInteger(p.measured_features[k]) ? String(p.measured_features[k]) : num(p.measured_features[k])}</dd>])}</dl>
        </div>
      </div>)}</div>
    </Card>}
  </>;
}

// ------------------------------------------------------------------ 9 provisional severity (research-derived)
const GRADE_TONE: Record<string, "ok" | "warn" | "danger" | "neutral" | "violet"> = { CONTROL: "ok", MILD: "warn", MODERATE: "violet", SEVERE: "danger", INSUFFICIENT_EVIDENCE: "neutral" };
const FEATURE_LABEL: Record<string, string> = {
  nuclei_count: "Nuclei segmented", spacing_index: "Spacing index (NN dist / nuclear diameter)", spacing_cv: "Spacing CV (disorder)",
  gap_fraction: "Cell-free gap fraction", area_cv: "Nuclear area CV (pleomorphism)", irregular_fraction: "Irregular nuclei fraction",
  condensed_fraction: "Condensed nuclei fraction", fragment_ratio: "DAPI fragments per nucleus", focus_score: "Focus score",
  calibrated_nuclear_density_per_mm2: "Nuclear density (/mm², calibrated)", jcs_ecd_band_information_only: "JCS ECD band (information only)",
};

function ProvisionalSeverity() {
  const { can } = useAuth();
  const [files, setFiles] = useState<File[]>([]);
  const [pixel, setPixel] = useState("");
  const [batch, setBatch] = useState<NucProvisionalBatch | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function run() {
    setBusy(true); setError("");
    try {
      const px = pixel.trim() ? Number(pixel) : undefined;
      if (px !== undefined && !(px > 0)) throw new Error("Pixel size must be a positive number (µm per pixel)");
      const b = await api.nucSeverityProvisional(files, px); setBatch(b); toast(`Graded ${b.images} image(s)`, "ok");
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }
  const flat = useMemo(() => (batch?.predictions || []).map((p) => ({ filename: p.filename, sha256: p.sha256, prediction: p.prediction,
    candidate_grade: p.candidate_grade ?? "", confidence: p.confidence, evidence_status: p.evidence_status, rationale: p.grading_rationale,
    ...Object.fromEntries(Object.entries(p.measured_features).map(([k, v]) => [k, v])), rubric_version: p.rubric_version })), [batch]);
  return <>
    <Banner tone="warn" title="Provisional research grading — not expert-validated">
      Grades come from measured DAPI nuclear features (spacing, gaps, pleomorphism, irregularity, condensation, fragmentation) scored against
      the untreated-control reference. Cell boundaries, hexagonality and junction (ZO-1/PAMR) integrity are NOT measurable from a nuclear stain. Expert-validated severity prediction stays unavailable until expert grades exist. Not a clinical diagnosis.
    </Banner>
    {can("operator") ? <Card title="Grade images (CONTROL / MILD / MODERATE / SEVERE)">
      <div className="stack">
        <div className="btn-row">
          <label className="btn btn-ghost file-btn">Upload DAPI image(s)<input type="file" accept="image/*,.tif,.tiff" multiple onChange={(e) => { setFiles(Array.from(e.target.files || [])); setBatch(null); }} /></label>
          <span className="muted small">{files.length ? `${files.length} selected` : "single image or a batch"}</span>
        </div>
        <Field label="Pixel size (µm/px, optional)" hint="Only from acquisition metadata (CZI). Enables calibrated nuclear density; never guessed.">
          <input inputMode="decimal" value={pixel} onChange={(e) => setPixel(e.target.value)} placeholder="0.1318" />
        </Field>
        <div className="btn-row"><button className="btn btn-primary" disabled={busy || !files.length} onClick={run}>{busy ? "Measuring…" : `Grade ${files.length || ""} image(s)`}</button></div>
      </div>
      <ErrorBox error={error} />
    </Card> : <Banner>Operator role required to run grading.</Banner>}
    {busy && <Spinner label="Segmenting nuclei and measuring features…" />}
    {batch && <Card title={`Provisional grades — ${batch.images} image(s)`} actions={<div className="btn-row">
      <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([toCsv(flat)], { type: "text/csv" }), "nucleus_provisional_severity.csv")}>⇩ CSV</button>
      <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([JSON.stringify(batch, null, 2)], { type: "application/json" }), "nucleus_provisional_severity.json")}>⇩ JSON</button></div>}>
      <p className="muted small">{batch.notice} Rubric {batch.rubric_version}; reference n = {batch.reference_n} untreated-control images.</p>
      <div className="pred-grid">{batch.predictions.map((p) => <div key={p.sha256 + p.filename} className="pred-card">
        {p.overlay && <div className="micro-mat"><img src={p.overlay} alt={`Segmentation overlay of ${p.filename}`} data-caption={`${p.filename} · ${p.prediction} · nuclei outlined in yellow`} /></div>}
        <div className="stack pred-body">
          <div className="btn-row"><strong className="break">{p.filename}</strong></div>
          <div className="btn-row"><Pill tone={GRADE_TONE[p.prediction]}>{p.prediction.replace("_", " ")}</Pill>
            <Pill tone={p.evidence_status === "PROVISIONAL" ? "warn" : "neutral"}>{p.evidence_status}</Pill>
            <span className="muted small">confidence {num(p.confidence)}{p.candidate_grade && p.prediction !== p.candidate_grade ? ` · candidate ${p.candidate_grade}` : ""}</span></div>
          {p.class_probabilities && <div className="stack">{(Object.entries(p.class_probabilities) as [string, number][]).map(([k, v]) =>
            <div key={k} className="prob-row"><span className="small">{k}</span><div className="prob-bar"><i style={{ width: `${Math.round(v * 100)}%` }} /></div><span className="small mono">{num(v)}</span></div>)}
            <span className="muted small">{p.probability_note}</span></div>}
          <p className="small">{p.grading_rationale}</p>
          <dl className="dl compact">{Object.entries(FEATURE_LABEL).filter(([k]) => p.measured_features[k] !== undefined).map(([k, lbl]) =>
            [<dt key={k + "t"}>{lbl}</dt>, <dd key={k + "d"}>{typeof p.measured_features[k] === "number" ? (Number.isInteger(p.measured_features[k]) ? String(p.measured_features[k]) : num(p.measured_features[k] as number)) : String(p.measured_features[k])}{p.robust_z[k] !== undefined ? <span className="muted small"> (z {num(p.robust_z[k])})</span> : null}</dd>])}</dl>
        </div>
      </div>)}</div>
    </Card>}
  </>;
}

function Inference({ o }: { o: NucOverview }) {
  const { can } = useAuth();
  const status = useAsync(() => api.nucModel(), []);
  const h1 = useAsync(() => api.nucImages({ scope: "primary", condition: "H1 (undocumented)" }), []);
  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<Record<string, string>>({});
  const [batch, setBatch] = useState<NucBatch | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const s = status.data;
  useEffect(() => {
    if (s && (s.state === "loading" || s.state === "not_loaded")) { const t = setTimeout(status.reload, 2500); return () => clearTimeout(t); }
  }, [s, status.reload]);
  function pick(list: FileList | null) {
    const arr = Array.from(list || []).filter((f) => /\.(jpe?g|png|tiff?|bmp)$/i.test(f.name));
    const map: Record<string, string> = {};
    arr.slice(0, 60).forEach((f) => { if (!/\.tiff?$/i.test(f.name)) map[f.name] = URL.createObjectURL(f); });
    setFiles(arr); setPreviews(map); setBatch(null);
  }
  async function run(fn: () => Promise<NucBatch>, pv?: Record<string, string>) {
    setBusy(true); setError("");
    try { const b = await fn(); if (pv) setPreviews(pv); setBatch(b); toast(`Predicted ${b.images} image(s)`, "ok"); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  }
  const unique = (h1.data || []).filter((x) => x.duplicate_role === "representative");
  const flat = useMemo(() => (batch?.predictions || []).map((p) => ({ input: p.input, predicted_condition: p.predicted_class, confidence: p.confidence, uncertainty: p.uncertainty,
    ...Object.fromEntries(Object.entries(p.probabilities).map(([k, v]) => [`probability_${k}`, v])), warnings: p.warnings.join("; "),
    note: p.evaluation_note || "", model_version: batch?.model_version, notice: batch?.notice })), [batch]);
  return <>
    {s?.severity_available ? <Banner tone="ok" title="Four-class severity model">{s.severity_notice} Research use only — not a clinical diagnosis.</Banner>
      : <Banner tone="danger" title="Severity prediction unavailable">{o.model.severity_notice} The model below predicts the <strong>experimental condition</strong> an image resembles — not damage severity, not a diagnosis.</Banner>}
    <Card title="Nucleus model status">
      {!s ? <Spinner /> : !s.bundle_present ? <Banner tone="warn" title="No exported Nucleus model">Run scripts/nucleus_benchmark.py and scripts/nucleus_export.py.</Banner> : <>
        {s.state === "ready" && <Banner tone="ok" title="Nucleus model loaded (CPU)">Loaded in {s.load_seconds}s from exports/nucleus_final_export (SHA-256 verified). Independent of the PAMR model.</Banner>}
        {(s.state === "loading" || s.state === "not_loaded") && <Spinner label="Loading the Nucleus model…" />}
        {s.state === "error" && <Banner tone="danger" title="Model unavailable">{s.error}</Banner>}
        <dl className="dl compact">
          <dt>Version</dt><dd><code>{s.model_version}</code></dd>
          <dt>Task</dt><dd>{s.task}</dd>
          <dt>Model</dt><dd>{s.feature_set} + {s.estimator} <span className="mono small">{JSON.stringify(s.params)}</span></dd>
          <dt>Training data</dt><dd>{s.training_rows} originals ({Object.entries(s.class_counts || {}).map(([k, v]) => `${k} ${v}`).join(", ")}) + 8 augmented views each</dd>
          <dt>Cross-validation</dt><dd>macro-F1 {num(s.cv_macro_f1_mean)} ± {num(s.cv_macro_f1_sd)} · balanced accuracy {num(s.cv_balanced_accuracy)}</dd>
          <dt>SHA-256</dt><dd className="small break mono">{s.model_sha256}</dd>
        </dl></>}
    </Card>
    {can("operator") ? <Card title="Run inference">
      <div className="stack">
        <div className="btn-row">
          <label className="btn btn-ghost file-btn">Upload image(s)<input type="file" accept="image/*,.tif,.tiff" multiple onChange={(e) => pick(e.target.files)} /></label>
          <span className="muted small">{files.length ? `${files.length} selected` : "single image or a batch"}</span>
          <button className="btn btn-primary" disabled={busy || !files.length || s?.state !== "ready"} onClick={() => run(() => api.nucPredict(files))}>{busy ? "Running…" : `Predict ${files.length || ""} upload(s)`}</button>
        </div>
        {files.length > 0 && <div className="thumb-row">{files.slice(0, 24).map((f) => previews[f.name] ? <img key={f.name} src={previews[f.name]} alt={f.name} /> : <div key={f.name} className="thumb-ph">{f.name}</div>)}</div>}
        <div className="btn-row">
          <button className="btn btn-ghost" disabled={busy || !unique.length || s?.state !== "ready"} onClick={() => {
            const pv: Record<string, string> = {}; unique.forEach((x) => { pv[x.filename] = api.nucThumbUrl(x.image_id, 240); });
            run(() => api.nucPredictDataset(unique.map((x) => x.image_id)), pv);
          }}>Batch: 17 unlabelled H1 images (technical test)</button>
          <span className="muted small">H1 images were never used in training; there is no ground truth, so this is a technical inference test, not an accuracy estimate.</span>
        </div>
      </div>
      <ErrorBox error={error} />
    </Card> : <Banner>Operator role required to run inference.</Banner>}
    {busy && <Spinner label="Extracting DAPI features and embeddings on CPU…" />}
    {batch && <Card title={`Results — ${batch.images} image(s)`} actions={<div className="btn-row">
      <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([toCsv(flat)], { type: "text/csv" }), `${batch.batch_id}.csv`)}>⇩ CSV</button>
      <button className="btn btn-ghost btn-sm" onClick={() => saveBlob(new Blob([JSON.stringify(batch, null, 2)], { type: "application/json" }), `${batch.batch_id}.json`)}>⇩ JSON</button></div>}>
      <Banner tone="warn" title={batch.notice} />
      <p className="muted small">{batch.probability_note}</p>
      <div className="pred-grid">{batch.predictions.map((p) => <div key={p.input + p.sha256} className="pred-card">
        {previews[p.input] && <img src={previews[p.input]} alt={p.input} />}
        <div className="pred-body">
          <div className="small break">{p.input}</div>
          <div className="pred-label">{s?.severity_available ? "Predicted severity" : "Resembles condition"} <strong style={{ color: COND_COLOR[p.predicted_class] }}>{p.predicted_class}</strong>{p.recorded_severity ? <span className="small muted"> · expert label {p.recorded_severity}</span> : null}</div>
          <div className="small">confidence {pct(p.confidence)} · margin {pct(p.margin)} · uncertainty <Pill tone={p.uncertainty === "low" ? "ok" : p.uncertainty === "moderate" ? "warn" : "danger"}>{p.uncertainty}</Pill></div>
          <ProbBars p={p} top={p.predicted_class} />
          {p.evaluation_note && <div className="small muted">{p.evaluation_note}</div>}
          {p.warnings.map((w) => <div key={w} className="small text-warn">⚠ {w}</div>)}
          <div className="muted small">{p.model_version}</div>
        </div>
      </div>)}</div>
    </Card>}
  </>;
}

// ------------------------------------------------------------------ 8 annotation
function Annotation() {
  const { can } = useAuth();
  const imgs = useAsync(() => api.nucImages({ scope: "primary" }), []);
  const anns = useAsync(() => api.nucAnnotations(), []);
  const ready = useAsync(() => api.nucReadiness(), [anns.data]);
  const [sel, setSel] = useState<NucImage | null>(null);
  const [form, setForm] = useState({ severity_label: "", confidence: "", specimen_id: "", notes: "" });
  const [error, setError] = useState("");
  const byId = Object.fromEntries((anns.data || []).map((a) => [a.image_id, a]));
  const unique = (imgs.data || []).filter((x) => x.duplicate_role === "representative");
  function open(im: NucImage) {
    const a = byId[im.image_id];
    setSel(im); setError("");
    setForm({ severity_label: a?.severity_label || "", confidence: a?.confidence || "", specimen_id: a?.specimen_id || "", notes: a?.notes || "" });
  }
  async function save() {
    try { await api.nucAnnotate({ image_id: sel!.image_id, ...form }); toast("Label saved", "ok"); setSel(null); anns.reload(); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); }
  }
  return <>
    <Card title="Expert severity annotation (Nucleus)" actions={can("operator") && <button className="btn btn-ghost btn-sm" onClick={() => download(api.nucLabelsExportUrl, "nucleus_labels.csv").catch((e) => toast(String(e), "danger"))}>⇩ Export label CSV</button>}>
      <Banner tone="info" title="How labels unblock the severity model">Experts choose Control / Mild / Moderate / Severe explicitly for each unique image. Nothing is pre-filled from conditions, filenames or the model. Labels are revisioned and audited. The exported CSV goes to webapp/data/exports/; after expert review it replaces datasets/Nucleus/annotations/nucleus_labels.csv and the severity benchmark is re-run.</Banner>
      {ready.data && <div className="check-grid">{ready.data.checks.map((c) => <div key={c.check} className="check"><span>{c.passed ? "✔" : "✖"}</span> {c.check} — {c.value}</div>)}
        <div className="check">{ready.data.annotated} / {ready.data.unique_images} unique images labelled</div></div>}
    </Card>
    <Card title="Unique images">
      {!imgs.data ? <Spinner /> : <div className="nuc-grid">{unique.map((im) => <button key={im.image_id} className="nuc-tile" onClick={() => open(im)}>
        <img loading="lazy" src={api.nucThumbUrl(im.image_id, 200)} alt={im.filename} />
        <div className="nuc-tile-meta"><CondPill c={im.condition} />{byId[im.image_id] ? <Pill tone="teal">{byId[im.image_id].severity_label}</Pill> : <Pill>unlabelled</Pill>}</div>
        <div className="small break muted">{im.filename}</div></button>)}</div>}
    </Card>
    {sel && <Modal title={`Annotate ${sel.filename}`} onClose={() => setSel(null)} wide>
      <div className="grid-2">
        <img className="report-img" src={api.nucThumbUrl(sel.image_id, 720)} alt={sel.filename} />
        <div className="stack">
          <p className="small">Recorded condition: <CondPill c={sel.condition} /> {sel.magnification} — context only; it is <strong>not</strong> a severity label.</p>
          <Field label="Severity (required, explicit)"><select value={form.severity_label} onChange={(e) => setForm({ ...form, severity_label: e.target.value })} disabled={!can("operator")}>
            <option value="">— choose —</option>{SEVERITY.map((c) => <option key={c}>{c}</option>)}</select></Field>
          <Field label="Confidence"><select value={form.confidence} onChange={(e) => setForm({ ...form, confidence: e.target.value })} disabled={!can("operator")}><option value="">—</option><option>low</option><option>medium</option><option>high</option></select></Field>
          <Field label="Specimen / cornea ID" hint="Enables specimen-level validation"><input value={form.specimen_id} onChange={(e) => setForm({ ...form, specimen_id: e.target.value })} disabled={!can("operator")} /></Field>
          <Field label="Notes"><textarea value={form.notes} onChange={(e) => setForm({ ...form, notes: e.target.value })} disabled={!can("operator")} /></Field>
          <ErrorBox error={error} />
          {can("operator") && <div className="btn-row"><button className="btn btn-primary" disabled={!form.severity_label} onClick={save}>Save label</button>
            {byId[sel.image_id] && <button className="btn btn-danger" onClick={async () => { await api.nucDeleteAnnotation(sel.image_id); setSel(null); anns.reload(); }}>Remove label</button>}</div>}
        </div>
      </div>
    </Modal>}
  </>;
}

// ------------------------------------------------------------------ 9 report
function Report() {
  const res = useAsync(() => api.nucResults(), []);
  const files = res.data?.files || [];
  return <Card title="Downloadable reports and evidence">
    <div className="btn-row"><button className="btn btn-primary btn-sm" onClick={() => download(api.nucReportUrl, "nucleus_analysis_report.md")}>⇩ Analysis report (Markdown, current state)</button></div>
    <p className="muted small">Every number in the app comes from these files.</p>
    {!res.data ? <Spinner /> : !files.length ? <Empty>No report files yet.</Empty> :
      <table className="table"><tbody>{files.map((f) => <tr key={f.name}><td>{f.name}</td><td className="small muted">{(f.bytes / 1024).toFixed(1)} KB</td>
        <td><a className="btn btn-ghost btn-sm" href={api.nucFileUrl(f.name)} target="_blank" rel="noreferrer">Open</a> <button className="btn btn-ghost btn-sm" onClick={() => download(api.nucFileUrl(f.name), f.name)}>⇩</button></td></tr>)}</tbody></table>}
  </Card>;
}

// ------------------------------------------------------------------ 10 readiness
const STEP_TONE: Record<string, "ok" | "warn" | "danger" | "neutral" | "blue"> = { done: "ok", partial: "warn", blocked: "danger", pending: "neutral", ready_to_load: "blue" };
function Readiness() {
  const pipe = useAsync(() => api.nucPipeline(), []);
  const p: NucPipeline | null | undefined = pipe.data;
  if (!p) return <><ErrorBox error={pipe.error} /><Spinner /></>;
  return <>
    <Card title="Nucleus severity pipeline — what is done, what blocks the model">
      <table className="table"><thead><tr><th>Step</th><th>State</th><th>Detail</th></tr></thead>
        <tbody>{p.steps.map((s) => <tr key={s.step}><td>{s.step}</td><td><Pill tone={STEP_TONE[s.state] || "neutral"}>{s.state.replace(/_/g, " ")}</Pill></td><td className="small">{s.detail || ""}</td></tr>)}</tbody></table>
    </Card>
    <div className="grid-2">
      <Card title="Expert severity labels">
        <div className="kpi-grid">
          <Kpi label="Verified labels" value={`${p.verified_labels} / ${p.unique_images}`} tone={p.verified_labels ? "ok" : "warn"} hint="annotator + date required" />
          {SEVERITY.map((c) => <Kpi key={c} label={c} value={p.verified_by_class[c] || 0} />)}
        </div>
        {p.blocker_problems.length > 0 && <Banner tone="warn" title="Training blocked">{p.blocker_problems.join(" · ")}</Banner>}
        <p className="muted small">Labels entered on the Annotation tab: {p.app_annotations.annotated} (export them, have them reviewed, then place them in datasets/Nucleus/annotations/nucleus_labels.csv).</p>
      </Card>
      <Card title="HPC run">
        {Object.keys(p.hpc_stages).length === 0 ? <Empty>No HPC outputs in runs_hpc/ yet. Follow hpc/nucleus/NUCLEUS_HPC_EXECUTION_GUIDE.md.</Empty> :
          <table className="table"><tbody>{Object.entries(p.hpc_stages).map(([k, v]) => <tr key={k}><td className="mono small">{k}</td><td><Pill tone={STEP_TONE[v === "running" ? "partial" : v === "failed" ? "blocked" : v] || "neutral"}>{v}</Pill></td></tr>)}</tbody></table>}
        {p.hpc_selection && <p className="small">HPC selection: <strong>{p.hpc_selection.candidate}</strong> ({p.hpc_selection.family}) — macro-F1 {num(p.hpc_selection.outer_macro_f1_mean, 3)} ± {num(p.hpc_selection.outer_macro_f1_sd, 3)}</p>}
        <p className="muted small">Loaded bundle task: <strong>{p.bundle_task || "none"}</strong>. Severity predictions are enabled only for a bundle exported with task “severity”.</p>
      </Card>
    </div>
  </>;
}

// ------------------------------------------------------------------ page
export default function NucleusPage() {
  const [tab, setTab] = useState<Tab>("overview");
  const [open, setOpen] = useState<NucImage | null>(null);
  const [enhance, setEnhance] = useState(() => localStorage.getItem("cs:micro-enhance") !== "0");
  const [zoom, setZoom] = useState<{ src: string; caption: string } | null>(null);
  const ov = useAsync(() => api.nucOverview(), []);
  useEffect(() => { localStorage.setItem("cs:micro-enhance", enhance ? "1" : "0"); }, [enhance]);
  useEffect(() => {
    if (!zoom) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setZoom(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [zoom]);
  function onPageClick(e: React.MouseEvent) {
    const t = e.target as HTMLElement;
    if (t instanceof HTMLImageElement && (t.closest(".micro-mat") || t.closest(".thumb-row"))) setZoom({ src: t.src, caption: t.dataset.caption || t.alt });
  }
  return <div className={`page${enhance ? " micro-enhance" : ""}`} onClick={onPageClick}>
    <div className="page-head"><div><h1>Nucleus Analysis</h1>
      <p className="muted">Nucleus (DAPI) workflow: original images → dataset audit → rotation &amp; augmentation → preprocessing → algorithm comparison → validated model → inference → report. Independent of PAMR.</p></div>
      <label className="micro-toggle" title="Display-only brightness/contrast boost for dark DAPI micrographs. The model always sees the raw pixels."><input type="checkbox" checked={enhance} onChange={(e) => setEnhance(e.target.checked)} /> Enhance micrograph display</label></div>
    <Tabs value={tab} onChange={setTab} options={TABS} />
    <ErrorBox error={ov.error} />
    {!ov.data ? <Spinner /> : !ov.data.available ? <Banner tone="warn" title="Nucleus dataset not audited yet">Run scripts/nucleus_audit.py.</Banner> : <>
      {tab === "overview" && <Overview o={ov.data} />}
      {tab === "gallery" && <Gallery onOpen={setOpen} />}
      {tab === "audit" && <Audit o={ov.data} />}
      {tab === "augment" && <Augmentation />}
      {tab === "preprocess" && <Preprocessing />}
      {tab === "models" && <Models />}
      {tab === "infer" && <Inference o={ov.data} />}
      {tab === "ai" && <AiSeverity />}
      {tab === "severity" && <ProvisionalSeverity />}
      {tab === "annotate" && <Annotation />}
      {tab === "report" && <Report />}
      {tab === "readiness" && <Readiness />}
    </>}
    {open && <ImageModal img={open} onClose={() => setOpen(null)} />}
    {zoom && <div className="lightbox" role="dialog" aria-label="Enlarged micrograph" onClick={(e) => { e.stopPropagation(); setZoom(null); }}>
      <div><img src={zoom.src} alt={zoom.caption} /><p>{zoom.caption} · click or Esc to close</p></div></div>}
  </div>;
}
