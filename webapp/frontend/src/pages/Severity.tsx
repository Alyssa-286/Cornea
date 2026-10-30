import { useState, type FormEvent } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, Card, download, Empty, ErrorBox, Field, fmtTime, Modal, Pill, Spinner, Tabs, toast, useAsync } from "../components/ui";
import type { Annotation, SevImage } from "../types";

const CLASSES = ["Control", "Mild", "Moderate", "Severe"] as const;
const MARKERS = ["PAMR", "ZO-1"] as const;
const STATUS_TONE: Record<string, string> = { pass: "ok", fail: "danger", warn: "warn", info: "blue" };

function AnnotationForm({ image, existing, onSaved, onCancel }: { image: SevImage; existing?: Annotation; onSaved: () => void; onCancel: () => void }) {
  const [f, setF] = useState({
    marker: existing?.marker ?? "", severity_label: existing?.severity_label ?? "", sample_id: existing?.sample_id ?? "",
    animal_donor_id: existing?.animal_donor_id ?? "", specimen_id: existing?.specimen_id ?? "",
    field_of_view_id: existing?.field_of_view_id ?? "", annotator: existing?.annotator ?? "", notes: existing?.notes ?? "",
  });
  const [error, setError] = useState("");
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });
  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    try {
      const body = { ...f, image_ref: image.ref } as Partial<Annotation>;
      if (existing) await api.updateAnnotation(existing.id, body); else await api.createAnnotation(body);
      toast("Annotation saved", "ok"); onSaved();
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  }
  const blocked = image.recorded_marker === "Nucleus";
  return <form className="form-grid" onSubmit={submit}>
    {blocked && <Banner tone="danger" title="Nucleus image">Nucleus images are not PAMR or ZO-1 images and cannot be annotated or used as PAMR controls.</Banner>}
    <Field label="Marker (required)"><select value={f.marker} onChange={set("marker")} required>
      <option value="" disabled>Select marker…</option>{MARKERS.map((m) => <option key={m} disabled={!!image.recorded_marker && image.recorded_marker !== m}>{m}</option>)}</select></Field>
    <Field label="Expert-assigned severity (required)"><select value={f.severity_label} onChange={set("severity_label")} required>
      <option value="" disabled>Select severity…</option>{CLASSES.map((c) => <option key={c}>{c}</option>)}</select></Field>
    <Field label="Sample ID (required)"><input value={f.sample_id} onChange={set("sample_id")} required maxLength={60} /></Field>
    <Field label="Animal / donor ID"><input value={f.animal_donor_id} onChange={set("animal_donor_id")} maxLength={60} /></Field>
    <Field label="Specimen (cornea) ID"><input value={f.specimen_id} onChange={set("specimen_id")} maxLength={60} /></Field>
    <Field label="Field-of-view ID"><input value={f.field_of_view_id} onChange={set("field_of_view_id")} maxLength={60} /></Field>
    <Field label="Annotator ID"><input value={f.annotator} onChange={set("annotator")} maxLength={60} /></Field>
    <Field label="Notes" wide><textarea rows={2} value={f.notes} onChange={set("notes")} /></Field>
    {error && <Banner tone="danger">{error}</Banner>}
    <div className="form-actions"><button type="button" className="btn btn-ghost" onClick={onCancel}>Cancel</button><button className="btn btn-primary" disabled={blocked}>{existing ? "Save changes" : "Save expert label"}</button></div>
  </form>;
}

function ImageModal({ image, annotations, onClose, onChanged }: { image: SevImage; annotations: Annotation[]; onClose: () => void; onChanged: () => void }) {
  const { can } = useAuth();
  const [editing, setEditing] = useState<Annotation | "new" | null>(null);
  const mine = annotations.filter((a) => a.image_ref === image.ref);
  return <Modal title={image.filename} onClose={onClose} wide>
    <div className="sev-detail">
      <img src={api.severityThumbUrl(image.ref, 1024)} alt={image.filename} className="sev-full" />
      <div>
        <dl className="dl compact">
          <dt>Source</dt><dd>{image.source === "archive" ? "audited archive (read in place, not extracted)" : "workspace file"}</dd>
          <dt>Path</dt><dd className="small break">{image.relative_path}</dd>
          <dt>Recorded marker</dt><dd>{image.recorded_marker || <span className="text-warn">not recorded</span>}</dd>
          <dt>Source folder group</dt><dd>{image.source_folder_group || "—"} <span className="muted small">(experimental group, not a severity label)</span></dd>
          <dt>Duplicate cluster</dt><dd className="small">{image.duplicate_group || "—"}</dd>
        </dl>
        <h3>Annotations ({mine.length})</h3>
        {mine.length === 0 ? <Empty>No expert label yet.</Empty> : <ul className="list">{mine.map((a) => <li key={a.id} className="list-row">
          <div className="list-main"><strong>{a.severity_label}</strong> · {a.marker} · sample {a.sample_id}
            <div className="muted small">animal {a.animal_donor_id || "—"} · specimen {a.specimen_id || "—"} · FOV {a.field_of_view_id || "—"} · by {a.annotator || a.entered_by} · rev {a.revision} · {fmtTime(a.updated_utc)}</div></div>
          {can("operator") && <div className="btn-row">
            <button className="btn btn-ghost btn-sm" onClick={() => setEditing(a)}>Edit</button>
            <button className="btn btn-ghost btn-sm" onClick={async () => { if (confirm("Delete this annotation? The deletion is audited.")) { await api.deleteAnnotation(a.id); onChanged(); } }}>Delete</button>
          </div>}
        </li>)}</ul>}
        {can("operator") && !editing && <button className="btn btn-primary" onClick={() => setEditing("new")}>+ Add expert label</button>}
      </div>
    </div>
    {editing && <AnnotationForm image={image} existing={editing === "new" ? undefined : editing} onCancel={() => setEditing(null)} onSaved={() => { setEditing(null); onChanged(); }} />}
  </Modal>;
}

export default function SeverityWorkspace() {
  const { can } = useAuth();
  const [marker, setMarker] = useState<"PAMR" | "ZO-1">("PAMR");
  const [source, setSource] = useState("");
  const [filter, setFilter] = useState<"all" | "unlabelled" | "labelled">("all");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<SevImage | null>(null);
  const gate = useAsync(() => api.severityGate(), []);
  const images = useAsync(() => api.severityImages({ source, q }), [source, q]);
  const annotations = useAsync(() => api.annotations(), []);
  const readiness = useAsync(() => api.readiness(marker), [marker, annotations.data]);
  const refresh = () => { annotations.reload(); images.reload(); };

  const shown = (images.data || []).filter((i) => (filter === "all" ? true : filter === "labelled" ? i.annotation_count > 0 : i.annotation_count === 0));
  const r = readiness.data;

  return <div className="page">
    <div className="page-head"><div><h1>Four-class Severity Workspace</h1>
      <p className="muted">Expert annotation for Control / Mild / Moderate / Severe. Labels are entered explicitly by an expert — never derived from folders, h7/hm7/m7 groups or model output.</p></div></div>

    <Card title="Severity model">
      {!gate.data ? <Spinner /> : gate.data.available ? <Banner tone="ok" title="A validated severity model was found">Its manifest, class map and model hash passed validation.</Banner> :
        <Banner tone="warn" title="No four-class severity model">{gate.data.message}
          <div className="small">Searched: {gate.data.search_patterns.join(", ")} — {gate.data.candidates_checked.length ? gate.data.candidates_checked.map((c) => `${c.directory}: ${c.reasons.join("; ")}`).join(" | ") : "no candidate runs found"}.</div></Banner>}
      <p className="muted small">No four-class predictions or probabilities are shown anywhere in this app. The existing h7/hm7/m7 model is not a severity model.</p>
    </Card>

    <Card title="Training readiness" actions={<div className="btn-row">
      <Tabs value={marker} onChange={setMarker} options={MARKERS.map((m) => [m, m] as ["PAMR" | "ZO-1", string])} />
      {can("operator") && <button className="btn btn-ghost btn-sm" onClick={() => download(api.severityExportUrl(marker), `severity_training_manifest_${marker}.csv`).then(() => toast("Training manifest exported", "ok")).catch((e) => toast(e.message, "danger"))}>⇩ Export training manifest CSV</button>}
    </div>}>
      <ErrorBox error={readiness.error} />
      {!r ? <Spinner /> : <>
        <div className="kpi-grid">
          <div className="kpi"><div className="kpi-value">{r.eligible_images}</div><div className="kpi-label">eligible {marker} images</div></div>
          <div className="kpi"><div className="kpi-value">{r.labelled_images}</div><div className="kpi-label">labelled images</div></div>
          <div className={`kpi ${r.missing_labels ? "kpi-warn" : ""}`}><div className="kpi-value">{r.missing_labels}</div><div className="kpi-label">missing labels</div></div>
          {CLASSES.map((c) => <div key={c} className="kpi"><div className="kpi-value">{r.class_counts[c]}</div><div className="kpi-label">{c} · {r.independent_groups[c]} animals</div></div>)}
        </div>
        <Banner tone={r.ready_for_training ? "ok" : "warn"} title={r.ready_for_training ? "Ready for a training run" : "Not ready for training — pending expert labels"} />
        <ul className="checklist">{r.checks.map((c) => <li key={c.requirement}><Pill tone={STATUS_TONE[c.status]}>{c.status}</Pill> <strong>{c.requirement}</strong><div className="muted small">{c.detail}</div></li>)}</ul>
      </>}
    </Card>

    <Card title="Source images">
      <div className="filters">
        <input type="search" placeholder="Filter by path…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter" />
        <select value={source} onChange={(e) => setSource(e.target.value)} aria-label="Source"><option value="">Archive + workspace</option><option value="archive">Audited archive</option><option value="workspace">Workspace files</option></select>
        <select value={filter} onChange={(e) => setFilter(e.target.value as typeof filter)} aria-label="Label filter"><option value="all">All</option><option value="unlabelled">Unlabelled</option><option value="labelled">Labelled</option></select>
      </div>
      <ErrorBox error={images.error} />
      {!images.data ? <Spinner /> : shown.length === 0 ? <Empty>No images.</Empty> :
        <div className="sev-grid">{shown.slice(0, 240).map((i) => <button key={i.ref} className="sev-tile" onClick={() => setOpen(i)}>
          <img loading="lazy" src={api.severityThumbUrl(i.ref)} alt={i.filename} />
          <div className="sev-tile-meta"><span className="small break">{i.filename}</span>
            <span>{i.recorded_marker ? <Pill tone={i.recorded_marker === "Nucleus" ? "neutral" : "blue"}>{i.recorded_marker}</Pill> : <Pill tone="warn">marker ?</Pill>}
              {i.recorded_marker === "Nucleus" ? <Pill title="Nucleus images are not PAMR/ZO-1 and cannot be labelled">excluded</Pill> : i.annotation_count ? <Pill tone="ok">{i.annotation_count} label</Pill> : <Pill>pending</Pill>}</span></div>
        </button>)}</div>}
      {shown.length > 240 && <p className="muted small">Showing the first 240 of {shown.length}; refine the filter.</p>}
    </Card>

    <Card title="Saved annotations">
      {!annotations.data ? <Spinner /> : annotations.data.length === 0 ? <Empty>No expert annotations recorded yet — training status is genuinely pending.</Empty> :
        <div className="table-wrap"><table className="table"><thead><tr><th>Sample</th><th>Marker</th><th>Label</th><th>Animal</th><th>Specimen</th><th>FOV</th><th>Annotator</th><th>Image</th><th>Updated</th></tr></thead>
          <tbody>{annotations.data.map((a) => <tr key={a.id}><td>{a.sample_id}</td><td>{a.marker}</td><td><strong>{a.severity_label}</strong></td><td>{a.animal_donor_id || "—"}</td>
            <td>{a.specimen_id || "—"}</td><td>{a.field_of_view_id || "—"}</td><td>{a.annotator || a.entered_by}</td><td className="small break">{a.relative_path}</td><td className="small">{fmtTime(a.updated_utc)} (rev {a.revision})</td></tr>)}</tbody></table></div>}
    </Card>
    {open && annotations.data && <ImageModal image={open} annotations={annotations.data} onClose={() => setOpen(null)} onChanged={refresh} />}
  </div>;
}
