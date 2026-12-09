import { useEffect, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, Card, DemoTag, ErrorBox, Field, fmtTime, Pill, Spinner, Tabs, toast, useAsync } from "../components/ui";
import type { Settings } from "../types";
import "../styles/ops.css";

type Tab = "monitoring" | "alerts" | "notifications" | "demo" | "sensor" | "inventory" | "audit" | "system";

function useSection<K extends keyof Settings>(all: Settings | null, key: K) {
  const [value, setValue] = useState<Settings[K] | null>(null);
  useEffect(() => { if (all) setValue(structuredClone(all[key])); }, [all, key]);
  return [value, setValue] as const;
}

function SaveBar({ section, value, onSaved }: { section: keyof Settings; value: unknown; onSaved: () => void }) {
  const { can } = useAuth();
  const [error, setError] = useState("");
  if (!can("admin")) return <p className="muted small">Admin role required to change settings.</p>;
  return <div className="form-actions">{error && <Banner tone="danger">{error}</Banner>}
    <button className="btn btn-primary" onClick={async () => {
      setError("");
      try { await api.saveSettings(section, value as never); toast(`${section} settings saved (audited)`, "ok"); onSaved(); }
      catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    }}>Save {section} settings</button></div>;
}

function AuditLog() {
  const [action, setAction] = useState("");
  const log = useAsync(() => api.audit({ limit: 300, action }), [action], 20000);
  return <>
    <div className="filters"><input type="search" placeholder="Filter by action prefix (e.g. alert., inventory., settings.)" value={action} onChange={(e) => setAction(e.target.value)} /></div>
    <ErrorBox error={log.error} />
    {!log.data ? <Spinner /> : <div className="table-wrap"><table className="table">
      <thead><tr><th>#</th><th>Time</th><th>Actor</th><th>Action</th><th>Entity</th><th>Details</th></tr></thead>
      <tbody>{log.data.map((a) => <tr key={a.id}><td>{a.id}</td><td className="small">{fmtTime(a.utc)}</td><td>{a.actor}</td><td><code>{a.action}</code> <DemoTag show={a.is_demo} /></td>
        <td>{a.entity} {a.entity_id}</td><td className="small break mono">{a.details.length > 220 ? a.details.slice(0, 220) + "…" : a.details}</td></tr>)}</tbody></table></div>}
    <p className="muted small">The audit log is append-only: the database rejects updates and deletions.</p>
  </>;
}

export default function SettingsPage() {
  const { can } = useAuth();
  const [tab, setTab] = useState<Tab>("monitoring");
  const all = useAsync(() => api.settings(), []);
  const sys = useAsync(() => api.system(), [tab]);
  const notes = useAsync(() => api.notifications(), [tab]);
  const [mon, setMon] = useSection(all.data, "monitoring");
  const [alr, setAlr] = useSection(all.data, "alerts");
  const [ntf, setNtf] = useSection(all.data, "notifications");
  const [dem, setDem] = useSection(all.data, "demo");
  const [sen, setSen] = useSection(all.data, "sensor");
  const [inv, setInv] = useSection(all.data, "inventory");
  const [busy, setBusy] = useState(false);

  async function demoAction(kind: "seed" | "reset") {
    if (kind === "reset" && !confirm("Delete all DEMO units, readings, items and alerts? Real records are not affected.")) return;
    setBusy(true);
    try { if (kind === "seed") await api.demoSeed(); else await api.demoReset(); toast(kind === "seed" ? "Demo dataset loaded" : "Demo dataset removed", "ok"); all.reload(); }
    catch (e) { toast(e instanceof Error ? e.message : String(e), "danger"); } finally { setBusy(false); }
  }

  return <div className="page ops">
    <div className="page-head"><div><div className="eyebrow">Eye bank</div><h1>Settings &amp; audit</h1><p>Every change is validated and audited; temperature limits are set per unit in Storage monitoring.</p></div></div>
    <Tabs value={tab} onChange={setTab} options={[["monitoring", "Monitoring"], ["alerts", "Alert rules"], ["notifications", "Notifications"], ["demo", "Demo mode"], ["sensor", "Sensor adapter"], ["inventory", "Inventory"], ["audit", "Audit log"], ["system", "System"]]} />
    <ErrorBox error={all.error} />
    {!all.data ? <Spinner /> : <>
      {tab === "monitoring" && mon && <Card title="Reading freshness">
        <div className="form-grid">
          <Field label="Stale factor" hint="A unit is Unknown/stale when its latest reading is older than interval × factor"><input type="number" step="0.1" min={1} value={mon.stale_factor} onChange={(e) => setMon({ ...mon, stale_factor: Number(e.target.value) })} /></Field>
          <Field label="Default reporting interval for new units (min)"><input type="number" step="any" min={0.5} value={mon.default_interval_min} onChange={(e) => setMon({ ...mon, default_interval_min: Number(e.target.value) })} /></Field>
        </div>
        <Banner tone="info">Temperature limits and protocol references are set per storage unit by an admin, from the authorised protocol. There are no built-in medical limits.</Banner>
        <SaveBar section="monitoring" value={mon} onSaved={all.reload} />
      </Card>}

      {tab === "alerts" && alr && <Card title="Alert rules">
        <div className="form-grid">
          <Field label="Deadline warning lead time (hours)" hint="Reminder lead time; the deadline itself comes from each item's protocol"><input type="number" min={0} step="any" value={alr.deadline_warning_hours} onChange={(e) => setAlr({ ...alr, deadline_warning_hours: Number(e.target.value) })} /></Field>
          <label className="check"><input type="checkbox" checked={alr.auto_resolve_on_recovery} onChange={(e) => setAlr({ ...alr, auto_resolve_on_recovery: e.target.checked })} /> Auto-resolve alerts when the condition recovers (default off: staff resolve with notes)</label>
        </div>
        <h3>Enabled rules</h3>
        <div className="check-grid">{Object.entries(alr.rules_enabled).map(([k, v]) => <label key={k} className="check"><input type="checkbox" checked={v} onChange={(e) => setAlr({ ...alr, rules_enabled: { ...alr.rules_enabled, [k]: e.target.checked } })} /> <code>{k}</code></label>)}</div>
        <SaveBar section="alerts" value={alr} onSaved={all.reload} />
      </Card>}

      {tab === "notifications" && ntf && <Card title="Notification channels">
        <div className="form-grid">
          <label className="check"><input type="checkbox" checked={ntf.browser_enabled} onChange={(e) => setNtf({ ...ntf, browser_enabled: e.target.checked })} /> Browser notifications (while the app is open and permission is granted)</label>
          <label className="check"><input type="checkbox" checked={ntf.email_enabled} onChange={(e) => setNtf({ ...ntf, email_enabled: e.target.checked })} /> E-mail via SMTP</label>
          <Field label="E-mail recipients (comma-separated)" wide><input value={ntf.email_recipients.join(", ")} onChange={(e) => setNtf({ ...ntf, email_recipients: e.target.value.split(",").map((s) => s.trim()).filter(Boolean) })} /></Field>
          <Field label="Minimum severity for e-mail"><select value={ntf.email_min_severity} onChange={(e) => setNtf({ ...ntf, email_min_severity: e.target.value as typeof ntf.email_min_severity })}><option>info</option><option>warning</option><option>critical</option></select></Field>
          <Field label="Max delivery attempts"><input type="number" min={1} max={10} value={ntf.max_attempts} onChange={(e) => setNtf({ ...ntf, max_attempts: Number(e.target.value) })} /></Field>
        </div>
        <Banner tone={sys.data?.smtp_configured ? "ok" : "warn"}>SMTP server: {sys.data?.smtp_configured ? "configured via environment" : "not configured — set CS_SMTP_HOST / CS_SMTP_FROM (and credentials) in webapp/backend/.env. E-mail deliveries are logged as skipped until then."}</Banner>
        <p className="muted small">SMS, pager, Web Push to a closed app and hospital alerting integrations are not implemented. The notifier has a channel interface for adding an approved integration later.</p>
        <SaveBar section="notifications" value={ntf} onSaved={all.reload} />
        <h3>Delivery log</h3>
        {notes.data && <div className="table-wrap"><table className="table"><thead><tr><th>#</th><th>Alert</th><th>Channel</th><th>Recipient</th><th>Status</th><th>Attempts</th><th>Error</th><th /></tr></thead>
          <tbody>{notes.data.slice(0, 60).map((n) => <tr key={n.id}><td>{n.id}</td><td className="small">#{n.alert_id} {n.title} <DemoTag show={n.is_demo} /></td><td>{n.channel}</td><td className="small">{n.recipient}</td>
            <td><Pill tone={n.status === "sent" ? "ok" : n.status === "failed" ? "danger" : n.status === "pending" ? "warn" : "neutral"}>{n.status}</Pill></td><td>{n.attempts}</td><td className="small">{n.last_error}</td>
            <td>{n.status === "failed" && can("admin") && <button className="btn btn-ghost btn-sm" onClick={async () => { await api.retryNotification(n.id); notes.reload(); }}>Retry</button>}</td></tr>)}</tbody></table></div>}
      </Card>}

      {tab === "demo" && dem && <Card title="Demo mode">
        <Banner tone="demo" title="DEMO DATA — NOT LIVE SENSOR DATA">The demo dataset creates DEMO-prefixed units, items and simulated readings flagged in the database. Reset removes only those rows.</Banner>
        {can("admin") && <div className="btn-row"><button className="btn btn-primary" disabled={busy} onClick={() => demoAction("seed")}>Load demo dataset</button>
          <button className="btn btn-danger" disabled={busy} onClick={() => demoAction("reset")}>Reset (delete) demo dataset</button></div>}
        <div className="form-grid">
          <label className="check"><input type="checkbox" checked={dem.show_demo_data} onChange={(e) => setDem({ ...dem, show_demo_data: e.target.checked })} /> Show demo records in dashboards and lists</label>
          <label className="check"><input type="checkbox" checked={dem.simulator_enabled} onChange={(e) => setDem({ ...dem, simulator_enabled: e.target.checked })} /> Run the synthetic simulator for DEMO units</label>
        </div>
        <h3>Demo thresholds</h3>
        <p className="muted small">{dem.thresholds.label}. Applied to DEMO units when the dataset is loaded.</p>
        <div className="form-grid">{(["lower_limit_c", "warn_low_c", "warn_high_c", "upper_limit_c", "excursion_minutes"] as const).map((k) =>
          <Field key={k} label={k}><input type="number" step="any" value={dem.thresholds[k]} onChange={(e) => setDem({ ...dem, thresholds: { ...dem.thresholds, [k]: Number(e.target.value) } })} /></Field>)}</div>
        <SaveBar section="demo" value={dem} onSaved={all.reload} />
      </Card>}

      {tab === "sensor" && sen && <Card title="Sensor adapter">
        <label className="check"><input type="checkbox" checked={sen.ingest_enabled} onChange={(e) => setSen({ ...sen, ingest_enabled: e.target.checked })} /> Accept readings on the sensor ingest endpoint</label>
        <Field label="Maximum clock skew for future timestamps (min)"><input type="number" min={0} value={sen.max_future_skew_min} onChange={(e) => setSen({ ...sen, max_future_skew_min: Number(e.target.value) })} /></Field>
        <SaveBar section="sensor" value={sen} onSaved={all.reload} />
        <h3>Integration contract</h3>
        <pre className="code">{JSON.stringify(sys.data?.sensor_contract, null, 2)}</pre>
      </Card>}

      {tab === "inventory" && inv && <Card title="Inventory categories and statuses">
        {(["categories", "statuses", "terminal_statuses"] as const).map((k) => <Field key={k} label={k.replace("_", " ")} wide hint="comma-separated">
          <input value={inv[k].join(", ")} onChange={(e) => setInv({ ...inv, [k]: e.target.value.split(",").map((s) => s.trim()).filter(Boolean) })} /></Field>)}
        <p className="muted small">Statuses describe tracking only. Closed (terminal) statuses stop deadline and review alerts. Set them according to your authorised protocol.</p>
        <SaveBar section="inventory" value={inv} onSaved={all.reload} />
      </Card>}
    </>}

    {tab === "audit" && <Card title="Audit log"><AuditLog /></Card>}
    {tab === "system" && <Card title="System">
      {!sys.data ? <Spinner /> : <dl className="dl">
        <dt>Version</dt><dd>{sys.data.version} · {sys.data.notice}</dd>
        <dt>Model</dt><dd>{sys.data.model_state}</dd>
        <dt>Scheduler</dt><dd>{sys.data.scheduler.enabled ? `every ${sys.data.scheduler.interval_s}s · ${sys.data.scheduler.runs} runs · last ${fmtTime(sys.data.scheduler.last_run_utc)}` : "disabled"}{sys.data.scheduler.last_error && <span className="text-danger"> · last error {sys.data.scheduler.last_error}</span>}</dd>
        <dt>Users (from environment)</dt><dd>{sys.data.users.map((u) => <Pill key={u.username} tone={u.active ? "blue" : "neutral"}>{u.username} · {u.role}{u.active ? "" : " (inactive)"}</Pill>)}</dd>
        {sys.data.auth_problems.length > 0 && <><dt>Credential problems</dt><dd className="text-danger">{sys.data.auth_problems.join("; ")}</dd></>}
        <dt>Channels</dt><dd>{Object.entries(sys.data.channels).map(([k, v]) => <div key={k} className="small"><code>{k}</code>: {v}</div>)}</dd>
      </dl>}
    </Card>}
  </div>;
}
