import { Link } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, Card, download, toast } from "../components/ui";

const EXPORTS: { url: string; name: string; title: string; desc: string; role?: "admin" | "operator" }[] = [
  { url: api.inventoryExportUrl({}), name: "inventory_export.csv", title: "Inventory", desc: "All visible inventory records (real and, if shown, DEMO-flagged)." },
  { url: "/api/reports/readings.csv", name: "readings.csv", title: "Real temperature readings", desc: "Readings from real units only, with source (manual / csv / sensor)." },
  { url: "/api/reports/readings.csv?demo_only=true", name: "demo_readings.csv", title: "DEMO readings", desc: "Synthetic readings from DEMO units, exported separately." },
  { url: "/api/reports/alerts.csv", name: "alerts.csv", title: "Alert history", desc: "Alerts with thresholds, values, acknowledgement and resolution." },
  { url: "/api/reports/notifications.csv", name: "notification_log.csv", title: "Notification delivery log", desc: "In-app and e-mail delivery attempts, status and errors." },
  { url: "/api/reports/predictions.csv", name: "source_group_predictions.csv", title: "AI source-group predictions", desc: "All h7/hm7/m7 predictions run in the app (research only)." },
  { url: api.severityExportUrl("PAMR"), name: "severity_training_manifest_PAMR.csv", title: "Severity annotations — PAMR", desc: "Expert labels exported as a training manifest.", role: "operator" },
  { url: api.severityExportUrl("ZO-1"), name: "severity_training_manifest_ZO-1.csv", title: "Severity annotations — ZO-1", desc: "Expert labels exported as a training manifest.", role: "operator" },
  { url: "/api/reports/audit.csv", name: "audit_log.csv", title: "Audit log", desc: "Append-only record of every meaningful action.", role: "admin" },
];

export default function Reports() {
  const { can } = useAuth();
  return <div className="page">
    <div className="page-head"><div><h1>Reports</h1><p className="muted">CSV exports generated from the local database at download time. Exports are audited where they contain records.</p></div></div>
    <Banner tone="warn">Exports are research records from an unvalidated MVP. DEMO data is exported separately from real readings.</Banner>
    <div className="report-grid">{EXPORTS.filter((e) => !e.role || can(e.role)).map((e) => <Card key={e.title} title={e.title}>
      <p className="muted small">{e.desc}</p>
      <button className="btn btn-primary btn-sm" onClick={() => download(e.url, e.name).catch((err) => toast(err.message, "danger"))}>⇩ Download CSV</button>
    </Card>)}</div>
    <Card title="Research reports"><p>The scientific benchmark report files (results summary, model card, erratum, comparison CSV/JSON and charts) are on the <Link to="/results">Model Results</Link> page.</p></Card>
  </div>;
}
