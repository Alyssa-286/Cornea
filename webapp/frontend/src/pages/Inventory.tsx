import { useState, type FormEvent } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import {
  Banner, Card, DemoTag, download, Empty, ErrorBox, Field, fmtTime, fromLocalInput, Modal, Pill, SeverityBadge, Spinner,
  toast, toLocalInput, useAsync,
} from "../components/ui";
import type { Item, Settings, Unit } from "../types";
import "../styles/ops.css";

function DeadlineCell({ item }: { item: Item }) {
  if (!item.deadline_utc) return <span className="muted">not set</span>;
  const tone = item.deadline_state === "missed" ? "danger" : item.deadline_state === "approaching" ? "warn" : "neutral";
  return <Pill tone={tone}>{item.deadline_state === "missed" ? "missed · " : item.deadline_state === "approaching" ? "soon · " : ""}{fmtTime(item.deadline_utc)}</Pill>;
}

function ItemForm({ item, units, settings, onSaved, onCancel }: { item?: Item; units: Unit[]; settings: Settings; onSaved: (i: Item) => void; onCancel: () => void }) {
  const [f, setF] = useState({
    item_code: item?.item_code ?? "", category: item?.category ?? settings.inventory.categories[0], marker_study: item?.marker_study ?? "",
    unit_id: item?.unit_id?.toString() ?? "", position: item?.position ?? "", stored_utc: toLocalInput(item?.stored_utc),
    registered_utc: toLocalInput(item?.registered_utc), status: item?.status ?? settings.inventory.statuses[0],
    deadline_utc: toLocalInput(item?.deadline_utc), review_due_utc: toLocalInput(item?.review_due_utc),
    protocol_ref: item?.protocol_ref ?? "", notes: item?.notes ?? "",
  });
  const [error, setError] = useState("");
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });
  // Real items may only go into real units; demo items only into demo units.
  const eligibleUnits = units.filter((u) => (item ? !!u.is_demo === !!item.is_demo : !u.is_demo));

  async function submit(e: FormEvent) {
    e.preventDefault();
    const body: Partial<Item> = {
      item_code: f.item_code.trim(), category: f.category, marker_study: f.marker_study, unit_id: f.unit_id ? Number(f.unit_id) : null,
      position: f.position, stored_utc: fromLocalInput(f.stored_utc), status: f.status, deadline_utc: fromLocalInput(f.deadline_utc),
      review_due_utc: fromLocalInput(f.review_due_utc), protocol_ref: f.protocol_ref, notes: f.notes,
    };
    if (f.registered_utc) body.registered_utc = fromLocalInput(f.registered_utc) as string;
    try { onSaved(item ? await api.updateItem(item.id, body) : await api.createItem(body)); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  }

  return <form className="form-grid" onSubmit={submit}>
    <Banner tone="warn">Use pseudonymous IDs only — no patient names or health identifiers. Status records tracking only; this app does not judge safety, viability or transplant suitability.</Banner>
    <Field label="Tissue / sample ID"><input value={f.item_code} onChange={set("item_code")} required pattern="[A-Za-z0-9][A-Za-z0-9._\-]{1,39}" placeholder="e.g. CX-2026-0141" /></Field>
    <Field label="Category"><select value={f.category} onChange={set("category")}>{settings.inventory.categories.map((c) => <option key={c}>{c}</option>)}</select></Field>
    <Field label="Marker / study category"><input value={f.marker_study} onChange={set("marker_study")} placeholder="optional" /></Field>
    <Field label="Tracking status"><select value={f.status} onChange={set("status")}>{settings.inventory.statuses.map((s) => <option key={s}>{s}</option>)}</select></Field>
    <Field label="Storage unit"><select value={f.unit_id} onChange={set("unit_id")}><option value="">— not stored —</option>
      {eligibleUnits.map((u) => <option key={u.id} value={u.id}>{u.unit_code} · {u.name}</option>)}</select></Field>
    <Field label="Storage position"><input value={f.position} onChange={set("position")} placeholder="shelf / rack / slot" /></Field>
    <Field label="Registered" hint="blank = now"><input type="datetime-local" value={f.registered_utc} onChange={set("registered_utc")} /></Field>
    <Field label="Stored"><input type="datetime-local" value={f.stored_utc} onChange={set("stored_utc")} /></Field>
    <Field label="Protocol deadline" hint="from the authorised local protocol"><input type="datetime-local" value={f.deadline_utc} onChange={set("deadline_utc")} /></Field>
    <Field label="Next human review due"><input type="datetime-local" value={f.review_due_utc} onChange={set("review_due_utc")} /></Field>
    <Field label="Handling protocol reference" wide><input value={f.protocol_ref} onChange={set("protocol_ref")} /></Field>
    <Field label="Notes" wide><textarea rows={2} value={f.notes} onChange={set("notes")} /></Field>
    {error && <Banner tone="danger">{error}</Banner>}
    <div className="form-actions"><button type="button" className="btn btn-ghost" onClick={onCancel}>Cancel</button><button className="btn btn-primary">{item ? "Save changes" : "Register item"}</button></div>
  </form>;
}

function ItemDetail({ id, units, settings, onClose, onChanged }: { id: number; units: Unit[]; settings: Settings; onClose: () => void; onChanged: () => void }) {
  const { can } = useAuth();
  const [editing, setEditing] = useState(false);
  const d = useAsync(() => api.item(id), [id]);
  const item = d.data;
  async function quickStatus(status: string) {
    try { await api.updateItem(id, { status }); toast(`Status → ${status}`, "ok"); d.reload(); onChanged(); }
    catch (err) { toast(err instanceof Error ? err.message : String(err), "danger"); }
  }
  return <Modal title={item ? <>{item.item_code} <DemoTag show={item.is_demo} /></> : "Item"} onClose={onClose} wide>
    {!item ? (d.error ? <ErrorBox error={d.error} /> : <Spinner />) : editing ? <ItemForm item={item} units={units} settings={settings} onCancel={() => setEditing(false)}
      onSaved={() => { setEditing(false); d.reload(); onChanged(); toast("Saved", "ok"); }} /> : <>
      <dl className="dl">
        <dt>Category</dt><dd>{item.category}</dd><dt>Marker / study</dt><dd>{item.marker_study || "—"}</dd>
        <dt>Status</dt><dd><Pill tone="blue">{item.status}</Pill></dd>
        <dt>Storage</dt><dd>{item.unit_code ? `${item.unit_code} · ${item.unit_name}` : "not stored"} {item.position && `· ${item.position}`}</dd>
        <dt>Registered / stored</dt><dd>{fmtTime(item.registered_utc)} / {fmtTime(item.stored_utc)}</dd>
        <dt>Protocol deadline</dt><dd>{fmtTime(item.deadline_utc)}</dd><dt>Review due</dt><dd>{fmtTime(item.review_due_utc)}</dd>
        <dt>Protocol ref</dt><dd>{item.protocol_ref || "—"}</dd><dt>Notes</dt><dd>{item.notes || "—"}</dd>
        <dt>Last updated</dt><dd>{fmtTime(item.updated_utc)} by {item.updated_by}</dd>
      </dl>
      {can("operator") && <div className="btn-row">
        <button className="btn btn-primary btn-sm" onClick={() => setEditing(true)}>Edit</button>
        <select aria-label="Change status" value="" onChange={(e) => e.target.value && quickStatus(e.target.value)}>
          <option value="">Change status…</option>{settings.inventory.statuses.filter((s) => s !== item.status).map((s) => <option key={s}>{s}</option>)}</select>
      </div>}
      {item.alerts.length > 0 && <><h3>Alerts</h3><ul className="list">{item.alerts.map((a) => <li key={a.id} className="list-row"><SeverityBadge severity={a.severity} />
        <div className="list-main">{a.title}<div className="muted small">{a.status} · {fmtTime(a.event_utc)}</div></div></li>)}</ul></>}
      <h3>Audit history</h3>
      <ul className="timeline">{item.history.map((h) => <li key={h.id}><div><strong>{h.action}</strong> by {h.actor} · {fmtTime(h.utc)}</div>
        <code className="small break">{h.details}</code></li>)}</ul>
    </>}
  </Modal>;
}

export default function Inventory() {
  const { can } = useAuth();
  const [q, setQ] = useState("");
  const [category, setCategory] = useState("");
  const [status, setStatus] = useState("");
  const [unitId, setUnitId] = useState<number | "">("");
  const [creating, setCreating] = useState(false);
  const [openId, setOpenId] = useState<number | null>(null);
  const filters = { q, category, status, unit_id: unitId };
  const items = useAsync(() => api.inventory(filters), [q, category, status, unitId], 30000);
  const units = useAsync(() => api.units(), []);
  const settings = useAsync(() => api.settings(), []);

  return <div className="page ops">
    <div className="page-head">
      <div><div className="eyebrow">Eye bank</div><h1>Cornea inventory</h1><p>Pseudonymous tracking of corneal tissue and other cold-stored items, with deadlines from your authorised protocol.</p></div>
      <div className="ops-head-actions">
        <button className="btn btn-ghost" onClick={() => download(api.inventoryExportUrl(filters), "inventory_export.csv").catch((e) => toast(e.message, "danger"))}>⇩ Export CSV</button>
        {can("operator") && <button className="btn btn-primary" onClick={() => setCreating(true)}>+ Register item</button>}
      </div>
    </div>
    <Card>
      <div className="filters">
        <input type="search" placeholder="Search ID, study, position, protocol…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search" />
        <select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Category"><option value="">All categories</option>{settings.data?.inventory.categories.map((c) => <option key={c}>{c}</option>)}</select>
        <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Status"><option value="">All statuses</option>{settings.data?.inventory.statuses.map((c) => <option key={c}>{c}</option>)}</select>
        <select value={unitId} onChange={(e) => setUnitId(e.target.value ? Number(e.target.value) : "")} aria-label="Unit"><option value="">All units</option>{units.data?.map((u) => <option key={u.id} value={u.id}>{u.unit_code}</option>)}</select>
      </div>
      <ErrorBox error={items.error} />
      {!items.data ? <Spinner /> : items.data.length === 0 ? <Empty>No items match.</Empty> : <>
        <div className="table-wrap desktop-only"><table className="table table-click">
          <thead><tr><th>ID</th><th>Category</th><th>Marker / study</th><th>Unit · position</th><th>Status</th><th>Deadline</th><th>Review due</th><th>Updated</th></tr></thead>
          <tbody>{items.data.map((i) => <tr key={i.id} onClick={() => setOpenId(i.id)}>
            <td><strong>{i.item_code}</strong> <DemoTag show={i.is_demo} /></td><td>{i.category}</td><td>{i.marker_study || "—"}</td>
            <td>{i.unit_code || "—"}{i.position && <span className="muted"> · {i.position}</span>}</td><td><Pill tone="blue">{i.status}</Pill></td>
            <td><DeadlineCell item={i} /></td><td>{i.review_due_utc ? <Pill tone={i.review_overdue ? "danger" : "neutral"}>{i.review_overdue ? "overdue · " : ""}{fmtTime(i.review_due_utc)}</Pill> : <span className="muted">—</span>}</td>
            <td className="small">{fmtTime(i.updated_utc)}</td></tr>)}</tbody></table></div>
        <div className="mobile-only card-list">{items.data.map((i) => <button key={i.id} className="item-card" onClick={() => setOpenId(i.id)}>
          <div className="row-between"><strong>{i.item_code}</strong><span><DemoTag show={i.is_demo} /> <Pill tone="blue">{i.status}</Pill></span></div>
          <div className="muted small">{i.category}{i.marker_study && ` · ${i.marker_study}`} · {i.unit_code || "not stored"} {i.position}</div>
          <div className="row-between small"><span>Deadline: <DeadlineCell item={i} /></span>{i.review_overdue && <Pill tone="danger">review overdue</Pill>}</div>
        </button>)}</div>
      </>}
    </Card>
    {creating && units.data && settings.data && <Modal title="Register item" onClose={() => setCreating(false)} wide>
      <ItemForm units={units.data} settings={settings.data} onCancel={() => setCreating(false)} onSaved={(i) => { setCreating(false); items.reload(); toast(`Registered ${i.item_code}`, "ok"); }} />
    </Modal>}
    {openId && units.data && settings.data && <ItemDetail id={openId} units={units.data} settings={settings.data} onClose={() => setOpenId(null)} onChanged={items.reload} />}
  </div>;
}
