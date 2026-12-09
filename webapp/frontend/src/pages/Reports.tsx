import { Link } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { Reveal } from "../components/motion";
import { Banner, Card, download, Pill, toast } from "../components/ui";
import "../styles/ops.css";

const EXPORTS: { url: string; name: string; title: string; desc: string; icon: string; role?: "admin" | "operator" }[] = [
  { url: api.inventoryExportUrl({}), name: "inventory_export.csv", title: "Inventory", icon: "▤", desc: "All visible inventory records (real and, if shown, DEMO-flagged)." },
  { url: "/api/reports/readings.csv", name: "readings.csv", title: "Real temperature readings", icon: "❄", desc: "Readings from real units only, with source (manual / csv / sensor)." },
  { url: "/api/reports/readings.csv?demo_only=true", name: "demo_readings.csv", title: "DEMO readings", icon: "◌", desc: "Synthetic readings from DEMO units, exported separately." },
  { url: "/api/reports/alerts.csv", name: "alerts.csv", title: "Alert history", icon: "⚑", desc: "Alerts with thresholds, values, acknowledgement and resolution." },
  { url: "/api/reports/notifications.csv", name: "notification_log.csv", title: "Notification delivery log", icon: "✉", desc: "In-app and e-mail delivery attempts, status and errors." },
  { url: "/api/reports/predictions.csv", name: "source_group_predictions.csv", title: "AI source-group predictions", icon: "✦", desc: "All h7/hm7/m7 predictions run in the app (research only)." },
  { url: "/api/reports/audit.csv", name: "audit_log.csv", title: "Audit log", icon: "⌘", desc: "Append-only record of every meaningful action.", role: "admin" },
];

export default function Reports() {
  const { can } = useAuth();
  return <div className="page ops">
    <div className="page-head"><div><div className="eyebrow">Eye bank</div><h1>Reports</h1><p>CSV exports built from the local database at download time, audited where they contain records.</p></div></div>
    <Banner tone="warn">Exports are research records from an unvalidated MVP. DEMO data is exported separately from real readings.</Banner>
    <Reveal className="ops-export-grid">{EXPORTS.filter((e) => !e.role || can(e.role)).map((e) => <section key={e.title} className="card ops-export">
      <div className="ops-export-top">
        <span className="ops-export-icon" aria-hidden>{e.icon}</span>
        <div><h2>{e.title} {e.role && <Pill tone="neutral" title={`Requires the ${e.role} role`}>{e.role}</Pill>}</h2><p className="muted small">{e.desc}</p></div>
      </div>
      <button className="btn btn-primary btn-sm" onClick={() => download(e.url, e.name).catch((err) => toast(err.message, "danger"))}>⇩ Download CSV</button>
    </section>)}</Reveal>
    <Card title="Research reports"><p className="muted">Model evidence for the nucleus severity AI is on the <Link to="/accuracy">Accuracy</Link> page; research reports are generated in the <Link to="/lab">Research lab</Link>.</p></Card>
  </div>;
}
