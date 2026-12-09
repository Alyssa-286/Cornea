import { useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { api, type UnitInput } from "../api";
import { useAuth } from "../auth";
import { Reveal } from "../components/motion";
import { CHART, TempChart } from "../components/TempChart";
import {
  ago, Banner, Card, DemoTag, Empty, ErrorBox, Field, fmtTemp, fmtTime, fromLocalInput, Modal, Pill, SeverityBadge,
  Spinner, StatusBadge, Tabs, toast, useAsync,
} from "../components/ui";
import type { Unit } from "../types";
import "../styles/ops.css";

const SOURCE_TONE: Record<string, string> = { manual: "blue", csv: "teal", simulator: "demo", sensor: "violet" };
export const SourcePill = ({ source }: { source: string }) =>
  <Pill tone={SOURCE_TONE[source] || "neutral"} title={source === "simulator" ? "Synthetic demo reading" : `Reading source: ${source}`}>{source === "simulator" ? "simulated" : source}</Pill>;

const numOrNull = (v: string) => (v.trim() === "" ? null : Number(v));

function UnitForm({ unit, onSaved, onCancel }: { unit?: Unit; onSaved: (u: Unit) => void; onCancel: () => void }) {
  const [f, setF] = useState(() => ({
    unit_code: unit?.unit_code ?? "", name: unit?.name ?? "", category: unit?.category ?? "cornea", location: unit?.location ?? "",
    storage_type: unit?.storage_type ?? "", lower: unit?.lower_limit_c?.toString() ?? "", upper: unit?.upper_limit_c?.toString() ?? "",
    warn_low: unit?.warn_low_c?.toString() ?? "", warn_high: unit?.warn_high_c?.toString() ?? "",
    excursion: unit?.excursion_minutes?.toString() ?? "", interval: unit?.expected_interval_min?.toString() ?? "15",
    protocol_ref: unit?.protocol_ref ?? "", limits_note: unit?.limits_note ?? "", door: !!unit?.door_monitoring,
    notes: unit?.notes ?? "", active: unit ? !!unit.active : true,
  }));
  const [error, setError] = useState("");
  const set = (k: keyof typeof f) => (e: { target: { value: string; checked?: boolean; type?: string } }) =>
    setF({ ...f, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });

  async function submit(e: FormEvent) {
    e.preventDefault();
    const body: UnitInput = {
      unit_code: f.unit_code, name: f.name, category: f.category, location: f.location, storage_type: f.storage_type,
      lower_limit_c: numOrNull(f.lower), upper_limit_c: numOrNull(f.upper), warn_low_c: numOrNull(f.warn_low),
      warn_high_c: numOrNull(f.warn_high), excursion_minutes: numOrNull(f.excursion), expected_interval_min: Number(f.interval),
      protocol_ref: f.protocol_ref, limits_note: f.limits_note, door_monitoring: f.door, notes: f.notes, active: f.active,
    };
    try { onSaved(unit ? await api.updateUnit(unit.id, body) : await api.createUnit(body)); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  }

  return <form onSubmit={submit} className="form-grid">
    <Banner tone="warn">Limits must come from your authorised hospital/research protocol. Leave both limits empty if they are not yet defined — the unit will show <strong>LIMITS NOT CONFIGURED</strong> and is never reported as compliant.</Banner>
    <Field label="Unit ID"><input value={f.unit_code} onChange={set("unit_code")} required pattern="[A-Za-z0-9][A-Za-z0-9._\-]{1,31}" /></Field>
    <Field label="Name"><input value={f.name} onChange={set("name")} required maxLength={200} /></Field>
    <Field label="Storage category"><select value={f.category} onChange={set("category")}>{["cornea", "reagent", "culture_media", "other"].map((c) => <option key={c}>{c}</option>)}</select></Field>
    <Field label="Storage type"><input value={f.storage_type} onChange={set("storage_type")} placeholder="refrigerator, incubator, freezer…" /></Field>
    <Field label="Location"><input value={f.location} onChange={set("location")} /></Field>
    <Field label="Expected reporting interval (min)"><input type="number" min={0.5} step="any" value={f.interval} onChange={set("interval")} required /></Field>
    <Field label="Lower permitted limit (°C)"><input type="number" step="any" value={f.lower} onChange={set("lower")} placeholder="not configured" /></Field>
    <Field label="Upper permitted limit (°C)"><input type="number" step="any" value={f.upper} onChange={set("upper")} placeholder="not configured" /></Field>
    <Field label="Lower warning threshold (°C)" hint="optional, only if the protocol defines one"><input type="number" step="any" value={f.warn_low} onChange={set("warn_low")} /></Field>
    <Field label="Upper warning threshold (°C)" hint="optional"><input type="number" step="any" value={f.warn_high} onChange={set("warn_high")} /></Field>
    <Field label="Max excursion duration (min)" hint="optional: alert when out of limits this long"><input type="number" min={0} step="any" value={f.excursion} onChange={set("excursion")} /></Field>
    <Field label="Protocol reference"><input value={f.protocol_ref} onChange={set("protocol_ref")} placeholder="e.g. SOP number and version" /></Field>
    <Field label="Limits note" wide><input value={f.limits_note} onChange={set("limits_note")} placeholder="who authorised these limits, when" /></Field>
    <label className="check"><input type="checkbox" checked={f.door} onChange={set("door")} /> Monitor door-open status (only if the connected source reports it)</label>
    <label className="check"><input type="checkbox" checked={f.active} onChange={set("active")} /> Monitoring active</label>
    <Field label="Notes" wide><textarea value={f.notes} onChange={set("notes")} rows={2} /></Field>
    {error && <Banner tone="danger">{error}</Banner>}
    <div className="form-actions"><button type="button" className="btn btn-ghost" onClick={onCancel}>Cancel</button><button className="btn btn-primary">Save unit</button></div>
  </form>;
}

function ReadingForm({ unit, onDone }: { unit: Unit; onDone: () => void }) {
  const [temp, setTemp] = useState("");
  const [when, setWhen] = useState("");
  const [status, setStatus] = useState<"ok" | "error">("ok");
  const [code, setCode] = useState("");
  const [door, setDoor] = useState<"" | "open" | "closed">("");
  const [note, setNote] = useState("");
  const [error, setError] = useState("");
  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    try {
      const r = await api.addReading(unit.id, {
        temperature_c: status === "ok" ? Number(temp) : null, recorded_utc: fromLocalInput(when) ?? undefined,
        sensor_status: status, error_code: code, door_open: door === "" ? null : door === "open", note,
      });
      const created = r.alert_actions.filter(([, a]) => a === "created" || a === "escalated" || a === "retriggered").length;
      toast(r.limits_configured ? `Reading saved${created ? ` — ${created} alert(s) raised` : ""}` : "Reading saved — LIMITS NOT CONFIGURED, not evaluated", created ? "warn" : "ok");
      setTemp(""); setNote(""); onDone();
    } catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  }
  return <form onSubmit={submit} className="form-grid">
    <Field label="Sensor status"><select value={status} onChange={(e) => setStatus(e.target.value as "ok" | "error")}><option value="ok">OK — temperature</option><option value="error">Error reported</option></select></Field>
    {status === "ok" ? <Field label="Temperature (°C)"><input type="number" step="0.01" inputMode="decimal" value={temp} onChange={(e) => setTemp(e.target.value)} required /></Field>
      : <Field label="Error code"><input value={code} onChange={(e) => setCode(e.target.value)} required /></Field>}
    <Field label="Reading time" hint="blank = now"><input type="datetime-local" value={when} onChange={(e) => setWhen(e.target.value)} /></Field>
    {!!unit.door_monitoring && <Field label="Door"><select value={door} onChange={(e) => setDoor(e.target.value as "" | "open" | "closed")}><option value="">not observed</option><option value="closed">closed</option><option value="open">open</option></select></Field>}
    <Field label="Note" wide><input value={note} onChange={(e) => setNote(e.target.value)} maxLength={500} /></Field>
    {error && <Banner tone="danger">{error}</Banner>}
    <div className="form-actions"><button className="btn btn-primary">Record manual reading</button></div>
  </form>;
}

function CsvImport({ unit, onDone }: { unit: Unit; onDone: () => void }) {
  const [result, setResult] = useState<{ accepted: number; rejected: { line: number; error: string }[] } | null>(null);
  const [error, setError] = useState("");
  async function upload(file?: File) {
    if (!file) return;
    setError(""); setResult(null);
    try { const r = await api.importCsv(unit.id, file); setResult(r); toast(`Imported ${r.accepted} readings`, "ok"); onDone(); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
  }
  return <div>
    <p className="muted small">CSV with columns <code>timestamp</code> (ISO-8601, UTC if no offset) and <code>temperature_c</code>; optional <code>sensor_status</code>, <code>error_code</code>, <code>door_open</code>, <code>note</code>. Imported rows are tagged source <em>csv</em>{unit.is_demo ? " (and DEMO, because this is a demo unit)" : ""}.</p>
    <input type="file" accept=".csv,text/csv" onChange={(e) => upload(e.target.files?.[0])} />
    {error && <Banner tone="danger">{error}</Banner>}
    {result && <Banner tone={result.rejected.length ? "warn" : "ok"} title={`${result.accepted} accepted, ${result.rejected.length} rejected`}>
      {result.rejected.slice(0, 8).map((r) => <div key={r.line} className="small">line {r.line}: {r.error}</div>)}
    </Banner>}
  </div>;
}

const SCENARIOS: [string, string][] = [["above_upper", "Above upper limit"], ["warning_high", "Warning band"], ["below_lower", "Below lower limit"],
  ["sensor_error", "Sensor error"], ["door_open", "Door open"], ["recover", "Recover to normal"]];

function UnitDetail({ unitId, onClose }: { unitId: number; onClose: () => void }) {
  const { can } = useAuth();
  const [hours, setHours] = useState(24);
  const [tab, setTab] = useState<"overview" | "readings" | "record" | "config" | "alerts" | "sensor">("overview");
  const unit = useAsync(() => api.unit(unitId), [unitId], 15000);
  const readings = useAsync(() => api.readings(unitId, hours), [unitId, hours], 15000);
  const history = useAsync(() => api.unitAlerts(unitId), [unitId, tab]);
  const [sensorKey, setSensorKey] = useState("");
  const refresh = () => { unit.reload(); readings.reload(); history.reload(); };
  const u = unit.data;
  if (!u) return <Modal title="Storage unit" onClose={onClose} wide>{unit.error ? <ErrorBox error={unit.error} /> : <Spinner />}</Modal>;

  async function scenario(s: string) {
    try { await api.demoScenario(u!.id, s); toast(`DEMO scenario applied: ${s}`, "warn"); refresh(); }
    catch (err) { toast(err instanceof Error ? err.message : String(err), "danger"); }
  }

  return <Modal title={<>{u.name} <DemoTag show={u.is_demo} /></>} onClose={onClose} wide>
    <div className="detail-head">
      <StatusBadge status={u.status} large />
      <div><div className="big-temp">{u.latest_reading?.sensor_status === "error" ? "Sensor error" : fmtTemp(u.latest_reading?.temperature_c)}</div>
        <div className="muted small">{u.reason}</div></div>
    </div>
    {u.is_demo ? <Banner tone="demo" title="DEMO DATA — NOT LIVE SENSOR DATA">Simulated readings; demo thresholds are illustrative only.</Banner> : null}
    {!u.limits_configured && <Banner tone="warn" title="LIMITS NOT CONFIGURED">Readings are recorded but this unit cannot be assessed as compliant until an authorised protocol's limits are entered.</Banner>}
    <Tabs value={tab} onChange={setTab} options={[["overview", "Overview"], ["readings", "Readings"], ["record", "Add / import"], ["alerts", "Alert history"], ["config", "Configuration"], ["sensor", "Sensor adapter"]]} />

    {tab === "overview" && <>
      <div className="row-between"><h3>Temperature</h3>
        <select value={hours} onChange={(e) => setHours(Number(e.target.value))} aria-label="Period"><option value={6}>6 h</option><option value={24}>24 h</option><option value={168}>7 days</option></select></div>
      <TempChart points={readings.data || []} unit={u} height={240} color={u.is_demo ? CHART.demo : CHART.accent} />
      <dl className="dl">
        <dt>Unit ID</dt><dd>{u.unit_code}</dd>
        <dt>Category / type</dt><dd>{u.category} · {u.storage_type || "—"}</dd>
        <dt>Location</dt><dd>{u.location || "—"}</dd>
        <dt>Limits</dt><dd>{u.limits_text}{u.excursion_minutes != null && `; max excursion ${u.excursion_minutes} min`}</dd>
        <dt>Protocol reference</dt><dd>{u.protocol_ref || "—"}{u.limits_note && <div className="muted small">{u.limits_note}</div>}</dd>
        <dt>Reporting interval</dt><dd>every {u.expected_interval_min} min · stale after {u.stale_after_min} min</dd>
        <dt>Last valid reading</dt><dd>{u.last_valid_reading ? `${fmtTemp(u.last_valid_reading.temperature_c)} at ${fmtTime(u.last_valid_reading.recorded_utc)} (${ago(u.last_valid_reading.recorded_utc)})` : "never"}</dd>
        <dt>Reading sources seen</dt><dd>{u.reading_sources.length ? u.reading_sources.map((s) => <SourcePill key={s} source={s} />) : "—"}</dd>
        <dt>Door monitoring</dt><dd>{u.door_monitoring ? "enabled (uses door status when the source reports it)" : "not monitored"}</dd>
        <dt>Stored items</dt><dd>{u.inventory_count}</dd>
      </dl>
      {u.is_demo && can("operator") ? <Card title="Demo alert scenarios" className="card-inner">
        <p className="muted small">Writes one clearly-marked simulated reading to this DEMO unit. Real units cannot be targeted.</p>
        <div className="btn-row">{SCENARIOS.map(([s, label]) => <button key={s} className={`btn btn-sm ${s === "recover" ? "btn-ok" : "btn-warn"}`} onClick={() => scenario(s)}>{label}</button>)}</div>
      </Card> : null}
    </>}

    {tab === "readings" && (readings.data && readings.data.length ? <div className="table-wrap"><table className="table">
      <thead><tr><th>Time</th><th>Temp</th><th>Status</th><th>Door</th><th>Source</th><th>By</th><th>Note</th></tr></thead>
      <tbody>{[...readings.data].reverse().slice(0, 200).map((r) => <tr key={r.id}>
        <td>{fmtTime(r.recorded_utc)}</td><td>{fmtTemp(r.temperature_c)}</td>
        <td>{r.sensor_status === "ok" ? "ok" : <span className="text-danger">error {r.error_code}</span>}</td>
        <td>{r.door_open === null ? "—" : r.door_open ? "open" : "closed"}</td><td><SourcePill source={r.source} /></td>
        <td className="small">{r.entered_by}</td><td className="small">{r.note}</td></tr>)}</tbody>
    </table></div> : <Empty>No readings in this period.</Empty>)}

    {tab === "record" && (can("operator") ? <>
      <h3>Manual reading</h3><ReadingForm unit={u} onDone={refresh} />
      <h3>CSV import</h3><CsvImport unit={u} onDone={refresh} />
    </> : <Banner>Operator role required to record readings.</Banner>)}

    {tab === "alerts" && (history.data?.length ? <ul className="list">{history.data.map((a) => <li key={a.id}><a className="list-row" href={`/alerts?id=${a.id}`}>
      <SeverityBadge severity={a.severity} /><div className="list-main"><div>#{a.id} {a.title}</div>
        <div className="muted small">{a.status} · {fmtTime(a.event_utc)} · {a.occurrences} occurrence(s), {a.suppressed_repeats} repeat(s) suppressed</div></div></a></li>)}</ul>
      : <Empty>No alerts for this unit.</Empty>)}

    {tab === "config" && (can("admin") ? <UnitForm unit={u} onSaved={() => { toast("Unit saved", "ok"); refresh(); setTab("overview"); }} onCancel={() => setTab("overview")} />
      : <Banner>Admin role required to change storage limits and configuration.</Banner>)}

    {tab === "sensor" && <div>
      <p>Connected sensors post readings to <code>POST /api/ingest/readings</code> with header <code>X-Sensor-Key</code>. Readings are stored with source <SourcePill source="sensor" /> and evaluated immediately.</p>
      <pre className="code">{`{
  "unit_code": "${u.unit_code}",
  "temperature_c": 4.2,
  "recorded_utc": "2026-10-30T09:15:00Z",
  "sensor_status": "ok",          // or "error" + "error_code"
  "door_open": false              // only if the hardware reports it
}`}</pre>
      <p className="muted small">Status: the contract is implemented and tested with HTTP clients. No physical sensor hardware has been integrated or tested. Key configured: <strong>{u.sensor_key_configured ? "yes" : "no"}</strong>.</p>
      {can("admin") && <button className="btn btn-ghost" onClick={async () => { const r = await api.rotateSensorKey(u.id); setSensorKey(r.sensor_key); refresh(); }}>{u.sensor_key_configured ? "Rotate sensor key" : "Generate sensor key"}</button>}
      {sensorKey && <Banner tone="warn" title="Copy this key now — it is shown only once"><code className="break">{sensorKey}</code></Banner>}
    </div>}
  </Modal>;
}

export default function Storage() {
  const { can } = useAuth();
  const [params, setParams] = useSearchParams();
  const [creating, setCreating] = useState(false);
  const [view, setView] = useState<"cards" | "table">("cards");
  const units = useAsync(() => api.units(), [], 15000);
  const selected = Number(params.get("unit")) || null;
  const open = (id: number | null) => { if (id) params.set("unit", String(id)); else params.delete("unit"); setParams(params, { replace: true }); };

  return <div className="page ops">
    <div className="page-head">
      <div><div className="eyebrow">Eye bank</div><h1>Storage monitoring</h1><p>A unit reads Normal only when a fresh reading sits inside its configured limits; stale, missing or unconfigured units show Unknown.</p></div>
      <div className="ops-head-actions">
        <Tabs value={view} onChange={setView} options={[["cards", "Cards"], ["table", "Table"]]} />
        {can("admin") && <button className="btn btn-primary" onClick={() => setCreating(true)}>+ Add unit</button>}
      </div>
    </div>
    <ErrorBox error={units.error} />
    {!units.data ? <Spinner /> : units.data.length === 0 ? <Empty>No storage units yet — {can("admin") ? "add one with + Add unit, or " : ""}load the demo dataset in Settings &amp; audit (Demo mode).</Empty> : view === "cards" ?
      <Reveal className="unit-grid">{units.data.map((u) => <button key={u.id} className={`unit-tile tile-${u.status}`} onClick={() => open(u.id)}>
        <div className="unit-tile-head"><StatusBadge status={u.status} /><DemoTag show={u.is_demo} /></div>
        <div className="unit-tile-name">{u.name}</div>
        <div className="unit-tile-code">{u.unit_code} · {u.category} · {u.storage_type || "type not set"}</div>
        <div className="unit-tile-temp">{u.latest_reading?.sensor_status === "error" ? "Sensor error" : fmtTemp(u.latest_reading?.temperature_c)}</div>
        <div className="unit-tile-reason">{u.reason}</div>
        <div className="unit-tile-foot"><span>{u.limits_configured ? u.limits_text : <strong className="text-warn">LIMITS NOT CONFIGURED</strong>}</span>
          <span>{u.active_alerts ? <span className="text-danger">{u.active_alerts} alert(s)</span> : ago(u.latest_reading?.recorded_utc)}</span></div>
      </button>)}</Reveal>
      : <Card><div className="table-wrap"><table className="table table-click">
        <thead><tr><th>Status</th><th>Unit</th><th>Location</th><th>Latest</th><th>Limits</th><th>Interval</th><th>Last valid</th><th>Sources</th><th>Alerts</th></tr></thead>
        <tbody>{units.data.map((u) => <tr key={u.id} onClick={() => open(u.id)}>
          <td><StatusBadge status={u.status} /></td><td><strong>{u.unit_code}</strong> {u.name} <DemoTag show={u.is_demo} /></td><td>{u.location}</td>
          <td>{fmtTemp(u.latest_reading?.temperature_c)}</td><td className="small">{u.limits_text}</td><td>{u.expected_interval_min} min</td>
          <td className="small">{fmtTime(u.last_valid_reading?.recorded_utc)}</td><td>{u.reading_sources.map((s) => <SourcePill key={s} source={s} />)}</td><td>{u.active_alerts}</td>
        </tr>)}</tbody></table></div></Card>}
    {creating && <Modal title="Add storage unit" onClose={() => setCreating(false)} wide>
      <UnitForm onSaved={(u) => { setCreating(false); units.reload(); toast(`Unit ${u.unit_code} created`, "ok"); open(u.id); }} onCancel={() => setCreating(false)} />
    </Modal>}
    {selected && <UnitDetail unitId={selected} onClose={() => { open(null); units.reload(); }} />}
  </div>;
}
