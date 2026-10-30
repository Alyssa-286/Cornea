import { Link } from "react-router-dom";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { seriesColor } from "../components/TempChart";
import { ago, Banner, Card, DemoTag, Empty, ErrorBox, fmtTemp, fmtTime, Kpi, SeverityBadge, Spinner, StatusBadge, useAsync } from "../components/ui";
import type { Dashboard } from "../types";

function TrendsPanel({ d }: { d: Dashboard }) {
  const codes = Object.keys(d.trends).filter((c) => d.trends[c].length);
  if (!codes.length) return <Empty>No temperature readings in the last 24 hours.</Empty>;
  const byTime = new Map<number, Record<string, number>>();
  codes.forEach((code) => d.trends[code].forEach((p) => {
    const t = Math.round(new Date(p.recorded_utc).getTime() / 60000) * 60000;
    byTime.set(t, { ...(byTime.get(t) || { t }), [code]: p.temperature_c });
  }));
  const data = [...byTime.values()].sort((a, b) => a.t - b.t);
  return <div className="chart" style={{ height: 280 }}>
    <ResponsiveContainer>
      <LineChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
        <CartesianGrid stroke="rgba(148,163,184,0.15)" vertical={false} />
        <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tick={{ fill: "#94a3b8", fontSize: 11 }} minTickGap={40}
          tickFormatter={(t) => new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })} />
        <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} unit="°" width={48} />
        <Tooltip contentStyle={{ background: "#0f2342", border: "1px solid #1e3a5f", borderRadius: 8 }} labelFormatter={(t) => new Date(Number(t)).toLocaleString()}
          formatter={(v, name) => [`${Number(v).toFixed(2)} °C`, name]} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {codes.map((c, i) => <Line key={c} type="monotone" dataKey={c} stroke={seriesColor(i)} dot={false} strokeWidth={2} connectNulls isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  </div>;
}

export default function CommandCentre() {
  const { data: d, error, loading } = useAsync(() => api.dashboard(), [], 15000);
  if (loading && !d) return <Spinner />;
  if (!d) return <ErrorBox error={error} />;
  const c = d.counts;
  return <div className="page">
    <div className="page-head">
      <div><h1>Command Centre</h1><p className="muted">Live overview of storage units, inventory and alerts. Refreshes every 15 s.</p></div>
      <div className="muted small">Last reading: <strong>{d.last_reading_utc ? `${fmtTime(d.last_reading_utc)} (${ago(d.last_reading_utc)})` : "none received"}</strong></div>
    </div>
    <ErrorBox error={error} />
    {d.demo_present && d.demo_visible && <Banner tone="demo" title="DEMO DATA — NOT LIVE SENSOR DATA">
      Units and items tagged DEMO are synthetic, use illustrative demo thresholds (not official limits) and are kept separate from real records.
      {d.simulator_enabled ? " The demo simulator is running." : " The demo simulator is paused, so demo units will become stale (Unknown)."}
    </Banner>}

    <div className="kpi-grid">
      <Kpi label="Storage units" value={c.units} hint={c.units_demo ? `${c.units_demo} demo` : undefined} />
      <Kpi label="Corneal tissues" value={c.corneas} hint="registered, not closed" />
      <Kpi label="Other stored items" value={c.other_items} />
      <Kpi label="Active alerts" value={c.active_alerts} tone={c.critical_alerts ? "danger" : c.active_alerts ? "warn" : undefined} hint={c.critical_alerts ? `${c.critical_alerts} critical` : undefined} />
      <Kpi label="Overdue checks" value={c.overdue_checks} tone={c.overdue_checks ? "warn" : undefined} hint="reviews / deadlines" />
      <Kpi label="Unknown status" value={c.status.unknown} tone={c.status.unknown ? "unknown" : undefined} hint="stale, missing or unconfigured" />
    </div>

    <Card title="Storage unit status" actions={<Link className="btn btn-ghost btn-sm" to="/storage">Manage units →</Link>}>
      {d.units.length === 0 ? <Empty>No storage units configured. Add one on the Storage page, or load the demo dataset in Settings.</Empty> :
        <div className="unit-grid">
          {d.units.map((u) => <Link to={`/storage?unit=${u.id}`} key={u.id} className={`unit-tile tile-${u.status}`}>
            <div className="unit-tile-head"><StatusBadge status={u.status} /><DemoTag show={u.is_demo} /></div>
            <div className="unit-tile-name">{u.name}</div>
            <div className="unit-tile-code">{u.unit_code} · {u.location || "location not set"}</div>
            <div className="unit-tile-temp">{u.latest_reading?.sensor_status === "error" ? "Sensor error" : fmtTemp(u.latest_reading?.temperature_c)}</div>
            <div className="unit-tile-reason">{u.reason}</div>
            <div className="unit-tile-foot"><span>{u.limits_configured ? u.limits_text : <strong className="text-warn">LIMITS NOT CONFIGURED</strong>}</span>
              <span>{u.latest_reading ? ago(u.latest_reading.recorded_utc) : "no data"}</span></div>
          </Link>)}
        </div>}
    </Card>

    <div className="grid-2">
      <Card title="Temperature trends — last 24 h">
        <TrendsPanel d={d} />
        {d.demo_present && <p className="muted small">Demo series are simulated readings.</p>}
      </Card>
      <Card title="Recent alerts" actions={<Link className="btn btn-ghost btn-sm" to="/alerts">All alerts →</Link>}>
        {d.recent_alerts.length === 0 ? <Empty>No alerts recorded.</Empty> :
          <ul className="list">
            {d.recent_alerts.map((a) => <li key={a.id}><Link to={`/alerts?id=${a.id}`} className="list-row">
              <SeverityBadge severity={a.severity} />
              <div className="list-main"><div>{a.title} <DemoTag show={a.is_demo} /></div>
                <div className="muted small">{a.status}{a.condition_active ? "" : " · condition cleared"} · {ago(a.last_triggered_utc)}</div></div>
            </Link></li>)}
          </ul>}
      </Card>
    </div>

    <Card title="Recent actions">
      {d.recent_actions.length === 0 ? <Empty>No actions yet.</Empty> :
        <div className="table-wrap"><table className="table">
          <thead><tr><th>Time</th><th>Who</th><th>Action</th><th>Entity</th></tr></thead>
          <tbody>{d.recent_actions.map((a) => <tr key={a.id}><td>{fmtTime(a.utc)}</td><td>{a.actor}</td><td><code>{a.action}</code></td>
            <td>{a.entity} {a.entity_id} <DemoTag show={a.is_demo} /></td></tr>)}</tbody>
        </table></div>}
    </Card>
  </div>;
}
