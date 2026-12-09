import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type AlertAction } from "../api";
import { useAuth } from "../auth";
import { SourcePill } from "./Storage";
import {
  ago, Banner, Card, DemoTag, Empty, ErrorBox, Field, fmtTemp, fmtTime, Modal, Pill, SeverityBadge, Spinner, Tabs, toast, useAsync,
} from "../components/ui";
import type { AlertStatus } from "../types";
import "../styles/ops.css";

const STATUS_TONE: Record<AlertStatus, string> = { open: "danger", acknowledged: "warn", investigating: "blue", resolved: "ok" };

function NotificationControls() {
  const supported = typeof window !== "undefined" && "Notification" in window;
  const [perm, setPerm] = useState(supported ? Notification.permission : "denied");
  if (!supported) return <p className="muted small">This browser does not support system notifications. In-app alerts still work.</p>;
  return <div className="row-between wrap">
    <p className="muted small">Browser notifications: <strong>{perm}</strong>. They are shown only while CorneaScope is open in a browser tab
      {window.isSecureContext ? "" : " — and require HTTPS (or localhost); this connection is not a secure context, so phones on plain-HTTP LAN cannot use them"}.
      Background push to a closed app is <strong>not implemented</strong>.</p>
    {perm === "default" && window.isSecureContext && <button className="btn btn-ghost btn-sm" onClick={async () => setPerm(await Notification.requestPermission())}>Enable browser notifications</button>}
  </div>;
}

function AlertDetailModal({ id, onClose, onChanged }: { id: number; onClose: () => void; onChanged: () => void }) {
  const { can } = useAuth();
  const d = useAsync(() => api.alert(id), [id]);
  const [note, setNote] = useState("");
  const [assignee, setAssignee] = useState("");
  const [busy, setBusy] = useState(false);
  const a = d.data;

  async function run(action: AlertAction) {
    setBusy(true);
    try {
      await api.alertAction(id, action, note, assignee);
      toast(`Alert #${id}: ${action}`, "ok");
      setNote(""); if (action === "assign") setAssignee("");
      d.reload(); onChanged();
    } catch (err) { toast(err instanceof Error ? err.message : String(err), "danger"); } finally { setBusy(false); }
  }

  return <Modal title={a ? <>Alert #{a.id} <DemoTag show={a.is_demo} /></> : `Alert #${id}`} onClose={onClose} wide>
    {!a ? (d.error ? <ErrorBox error={d.error} /> : <Spinner />) : <>
      <div className="detail-head"><SeverityBadge severity={a.severity} /><div><strong>{a.title}</strong><div className="muted small">{a.message}</div></div></div>
      {a.is_demo ? <Banner tone="demo" title="DEMO DATA — NOT LIVE SENSOR DATA">This alert was raised from simulated demo readings.</Banner> : null}
      <dl className="dl">
        <dt>Rule</dt><dd><code>{a.rule}</code></dd>
        <dt>Scope</dt><dd>{a.unit ? <Link to={`/storage?unit=${a.unit_id}`}>{a.unit.unit_code} · {a.unit.name}</Link> : null}{a.item ? <> {a.unit ? " · " : ""}item {a.item.item_code}</> : null}</dd>
        <dt>Configured threshold</dt><dd>{a.threshold_text || "—"}</dd>
        <dt>Current / previous</dt><dd>{a.current_value || "—"} / {a.previous_value || "—"}</dd>
        <dt>Event time</dt><dd>{fmtTime(a.event_utc)} · last triggered {ago(a.last_triggered_utc)}</dd>
        <dt>Status</dt><dd><Pill tone={STATUS_TONE[a.status]}>{a.status}</Pill> {a.condition_active ? <Pill tone="danger">condition active</Pill> : <Pill tone="ok">condition cleared {a.recovered_utc && fmtTime(a.recovered_utc)}</Pill>}</dd>
        <dt>Deduplication</dt><dd>{a.occurrences} occurrence(s); {a.suppressed_repeats} repeated trigger(s) suppressed</dd>
        <dt>Acknowledged</dt><dd>{a.acknowledged_by ? `${a.acknowledged_by} · ${fmtTime(a.acknowledged_utc)}` : "no"}</dd>
        <dt>Assigned to</dt><dd>{a.assigned_to || "—"}</dd>
        {a.status === "resolved" && <><dt>Resolution</dt><dd>{a.resolution} — {a.resolved_by}, {fmtTime(a.resolved_utc)}</dd></>}
      </dl>

      {can("operator") && a.status !== "resolved" && <Card title="Staff response" className="card-inner">
        <Field label="Note / resolution details" wide><textarea rows={2} value={note} onChange={(e) => setNote(e.target.value)} placeholder="What was observed or done" /></Field>
        <div className="btn-row">
          {a.status === "open" && <button className="btn btn-warn" disabled={busy} onClick={() => run("acknowledge")}>Acknowledge</button>}
          {a.status !== "investigating" && <button className="btn btn-ghost" disabled={busy} onClick={() => run("investigate")}>Mark investigating</button>}
          <button className="btn btn-ok" disabled={busy || !note.trim()} onClick={() => run("resolve")} title="Resolution details required">Resolve</button>
          <button className="btn btn-ghost" disabled={busy || !note.trim()} onClick={() => run("note")}>Add note</button>
        </div>
        <div className="btn-row">
          <input placeholder="Assign to (staff ID)" value={assignee} onChange={(e) => setAssignee(e.target.value)} maxLength={80} />
          <button className="btn btn-ghost" disabled={busy || !assignee.trim()} onClick={() => run("assign")}>Assign</button>
        </div>
        {a.condition_active ? <p className="muted small">The triggering condition is still active. Resolving now is recorded; if the condition persists a new alert will open.</p> : null}
      </Card>}

      <h3>Timeline</h3>
      <ul className="timeline">{a.events.map((e) => <li key={e.id}><div><strong>{e.event}</strong> · {e.actor} · {fmtTime(e.utc)}</div>{e.detail && <div className="small">{e.detail}</div>}</li>)}</ul>

      {a.readings.length > 0 && <><h3>Readings around the event</h3><div className="table-wrap"><table className="table">
        <thead><tr><th>Time</th><th>Temp</th><th>Status</th><th>Source</th></tr></thead>
        <tbody>{a.readings.slice(0, 12).map((r) => <tr key={r.id} className={r.id === a.reading_id ? "row-hl" : ""}>
          <td>{fmtTime(r.recorded_utc)}</td><td>{fmtTemp(r.temperature_c)}</td><td>{r.sensor_status}{r.error_code && ` ${r.error_code}`}</td><td><SourcePill source={r.source} /></td></tr>)}</tbody>
      </table></div></>}

      <h3>Notification delivery</h3>
      {a.notifications.length === 0 ? <Empty>No deliveries recorded.</Empty> : <div className="table-wrap"><table className="table">
        <thead><tr><th>Channel</th><th>Recipient</th><th>Status</th><th>Attempts</th><th>Detail</th></tr></thead>
        <tbody>{a.notifications.map((n) => <tr key={n.id}><td>{n.channel}</td><td>{n.recipient}</td>
          <td><Pill tone={n.status === "sent" ? "ok" : n.status === "failed" ? "danger" : n.status === "pending" ? "warn" : "neutral"}>{n.status}</Pill></td>
          <td>{n.attempts}</td><td className="small">{n.last_error}</td></tr>)}</tbody></table></div>}
    </>}
  </Modal>;
}

export default function Alerts() {
  const [params, setParams] = useSearchParams();
  const [status, setStatus] = useState<"active" | "resolved" | "all">("active");
  const alerts = useAsync(() => api.alerts(status), [status], 10000);
  const openId = Number(params.get("id")) || null;
  const open = (id: number | null) => { if (id) params.set("id", String(id)); else params.delete("id"); setParams(params, { replace: true }); };

  return <div className="page ops">
    <div className="page-head">
      <div><div className="eyebrow">Eye bank</div><h1>Alerts</h1><p>One alert per condition — repeats are counted, recovery is recorded, and staff resolve with notes.</p></div>
      <Tabs value={status} onChange={setStatus} options={[["active", "Active"], ["resolved", "Resolved"], ["all", "All"]]} />
    </div>
    <Card><NotificationControls /></Card>
    <ErrorBox error={alerts.error} />
    <Card>
      {!alerts.data ? <Spinner /> : alerts.data.length === 0 ? <Empty>{status === "active" ? "No active alerts." : "No alerts."} Demo alerts can be triggered from a DEMO unit in Storage monitoring.</Empty> :
        <ul className="list">{alerts.data.map((a) => <li key={a.id}><button className="list-row" onClick={() => open(a.id)}>
          <SeverityBadge severity={a.severity} />
          <div className="list-main">
            <div><strong>#{a.id}</strong> {a.title} <DemoTag show={a.is_demo} /></div>
            <div className="muted small">{a.rule} · {a.current_value && `${a.current_value} · `}{a.threshold_text}</div>
            <div className="small"><Pill tone={STATUS_TONE[a.status]}>{a.status}</Pill> {a.condition_active ? <Pill tone="danger">active</Pill> : <Pill tone="ok">cleared</Pill>}
              {a.assigned_to && <Pill tone="blue">→ {a.assigned_to}</Pill>} <span className="muted">{ago(a.last_triggered_utc)}{a.suppressed_repeats ? ` · ${a.suppressed_repeats} repeats suppressed` : ""}</span></div>
          </div>
        </button></li>)}</ul>}
    </Card>
    {openId && <AlertDetailModal id={openId} onClose={() => open(null)} onChanged={alerts.reload} />}
  </div>;
}
