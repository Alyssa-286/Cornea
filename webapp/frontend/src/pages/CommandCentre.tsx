import { Link } from "react-router-dom";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { Reveal } from "../components/motion";
import { chartAxisLine, chartCursor, chartTick, chartTooltipLabel, chartTooltipStyle, CHART, seriesColor } from "../components/TempChart";
import { ago, Banner, Card, DemoTag, Empty, ErrorBox, fmtTemp, fmtTime, Kpi, SeverityBadge, Spinner, StatusBadge, useAsync } from "../components/ui";
import type { Dashboard, UnitStatus } from "../types";
import "../styles/ops.css";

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
        <CartesianGrid stroke={CHART.grid} strokeDasharray="3 4" vertical={false} />
        <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tick={chartTick} axisLine={chartAxisLine} tickLine={false} minTickGap={40}
          tickFormatter={(t) => new Date(t).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })} />
        <YAxis tick={chartTick} axisLine={false} tickLine={false} unit="°" width={48} />
        <Tooltip contentStyle={chartTooltipStyle} labelStyle={chartTooltipLabel} cursor={chartCursor} labelFormatter={(t) => new Date(Number(t)).toLocaleString()}
          formatter={(v, name) => [`${Number(v).toFixed(2)} °C`, name]} />
        <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12, color: CHART.text, paddingTop: 6 }} />
        {codes.map((c, i) => <Line key={c} type="monotone" dataKey={c} stroke={seriesColor(i)} dot={false} strokeWidth={2} connectNulls isAnimationActive={false}
          activeDot={{ r: 4, fill: "#ffffff", stroke: seriesColor(i), strokeWidth: 2 }} />)}
      </LineChart>
    </ResponsiveContainer>
  </div>;
}

const HEALTH: [UnitStatus, string, string][] = [["normal", "Normal", "var(--ok)"], ["warning", "Warning", "var(--warn)"], ["critical", "Critical", "var(--danger)"], ["unknown", "Unknown", "var(--unknown)"]];

/** One-line status mix of all units (counts from the dashboard API); labels carry the meaning, colour only reinforces it. */
function UnitHealth({ status }: { status: Record<UnitStatus, number> }) {
  const total = HEALTH.reduce((s, [k]) => s + (status[k] || 0), 0);
  if (!total) return null;
  return <div className="ops-health">
    <div className="ops-health-bar" role="img" aria-label={HEALTH.map(([k, label]) => `${status[k] || 0} ${label}`).join(", ")}>
      {HEALTH.filter(([k]) => status[k]).map(([k]) => <i key={k} className={`h-${k}`} style={{ flexGrow: status[k] }} />)}
    </div>
    <div className="ops-health-legend">
      {HEALTH.map(([k, label, c]) => <span key={k}><i style={{ background: c }} aria-hidden /><b>{status[k] || 0}</b> {label}</span>)}
    </div>
  </div>;
}

export default function CommandCentre() {
  const { data: d, error, loading } = useAsync(() => api.dashboard(), [], 15000);
  if (loading && !d) return <Spinner />;
  if (!d) return <ErrorBox error={error} />;
  const c = d.counts;
  return <div className="page ops">
    <div className="page-head">
      <div><div className="eyebrow">Eye bank</div><h1>Command centre</h1><p>Storage units, tissue and alerts at a glance — refreshes every 15 s.</p></div>
      <div className="ops-live" title="Most recent temperature reading received">
        <span className={`ops-live-dot${d.last_reading_utc ? " on" : ""}`} aria-hidden />
        <span>Last reading <strong>{d.last_reading_utc ? `${fmtTime(d.last_reading_utc)} (${ago(d.last_reading_utc)})` : "none received"}</strong></span>
      </div>
    </div>
    <ErrorBox error={error} />
    {d.demo_present && d.demo_visible && <Banner tone="demo" title="DEMO DATA — NOT LIVE SENSOR DATA">
      Units and items tagged DEMO are synthetic, use illustrative demo thresholds (not official limits) and are kept separate from real records.
      {d.simulator_enabled ? " The demo simulator is running." : " The demo simulator is paused, so demo units will become stale (Unknown)."}
    </Banner>}

    <Reveal className="kpi-grid">
      <Kpi label="Storage units" value={c.units} hint={c.units_demo ? `${c.units_demo} demo` : undefined} />
      <Kpi label="Corneal tissues" value={c.corneas} hint="registered, not closed" />
      <Kpi label="Other stored items" value={c.other_items} />
      <Kpi label="Active alerts" value={c.active_alerts} tone={c.critical_alerts ? "danger" : c.active_alerts ? "warn" : undefined} hint={c.critical_alerts ? `${c.critical_alerts} critical` : undefined} />
      <Kpi label="Overdue checks" value={c.overdue_checks} tone={c.overdue_checks ? "warn" : undefined} hint="reviews / deadlines" />
      <Kpi label="Unknown status" value={c.status.unknown} tone={c.status.unknown ? "unknown" : undefined} hint="stale, missing or unconfigured" />
    </Reveal>

    <Reveal delay={60}>
      <Card title="Storage unit status" actions={<Link className="btn btn-ghost btn-sm" to="/storage">Manage units →</Link>}>
        {d.units.length === 0 ? <Empty>No storage units configured. Add one in <Link to="/storage">Storage monitoring</Link>, or load the demo dataset in <Link to="/settings">Settings &amp; audit</Link> (Demo mode).</Empty> : <>
          <UnitHealth status={c.status} />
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
          </div>
        </>}
      </Card>
    </Reveal>

    <Reveal className="grid-2">
      <Card title="Temperature trends — last 24 h">
        <TrendsPanel d={d} />
        {d.demo_present && <p className="muted small ops-chart-note">Demo series are simulated readings.</p>}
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
    </Reveal>

    <Reveal>
      <Card title="Recent actions">
        {d.recent_actions.length === 0 ? <Empty>No actions yet.</Empty> :
          <div className="table-wrap"><table className="table">
            <thead><tr><th>Time</th><th>Who</th><th>Action</th><th>Entity</th></tr></thead>
            <tbody>{d.recent_actions.map((a) => <tr key={a.id}><td>{fmtTime(a.utc)}</td><td>{a.actor}</td><td><code>{a.action}</code></td>
              <td>{a.entity} {a.entity_id} <DemoTag show={a.is_demo} /></td></tr>)}</tbody>
          </table></div>}
      </Card>
    </Reveal>
  </div>;
}
