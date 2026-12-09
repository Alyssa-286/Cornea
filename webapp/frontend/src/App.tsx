import { useEffect, useRef, useState } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import { useAuth } from "./auth";
import { useScrolled } from "./components/motion";
import { Spinner, Toaster, toast } from "./components/ui";
import AiAnalysis from "./pages/AiAnalysis";
import Alerts from "./pages/Alerts";
import CommandCentre from "./pages/CommandCentre";
import Inventory from "./pages/Inventory";
import Login from "./pages/Login";
import ModelResults from "./pages/ModelResults";
import AccuracyPage from "./pages/nucleus/Accuracy";
import AnalyzePage from "./pages/nucleus/Analyze";
import DatasetPage from "./pages/nucleus/Dataset";
import HomePage from "./pages/nucleus/Home";
import LabPage from "./pages/nucleus/Lab";
import Reports from "./pages/Reports";
import SettingsPage from "./pages/Settings";
import SeverityWorkspace from "./pages/Severity";
import Storage from "./pages/Storage";

/** Nucleus severity AI: the main product, always visible. */
const MAIN = [
  { to: "/", label: "Home", icon: "◎" },
  { to: "/analyze", label: "Analyze images", short: "Analyze", icon: "✦", cta: true },
  { to: "/accuracy", label: "Accuracy", icon: "◔" },
  { to: "/dataset", label: "Dataset", icon: "▦" },
  { to: "/lab", label: "Research lab", short: "Lab", icon: "⚗" },
];
/** Eye-bank operations: still available, grouped in one menu so they don't compete with the nucleus workflow.
 *  The earlier PAMR pilot pages are intentionally not linked (routes kept so old links still work). */
const EYEBANK = [
  { to: "/operations", label: "Command centre", hint: "Units, tissue and alerts at a glance", icon: "◉" },
  { to: "/storage", label: "Storage monitoring", hint: "Fridge temperatures", icon: "❄" },
  { to: "/inventory", label: "Cornea inventory", hint: "Tissue tracking and deadlines", icon: "▤" },
  { to: "/alerts", label: "Alerts", hint: "Active and past alerts", icon: "⚑" },
  { to: "/reports", label: "Reports", hint: "Exports", icon: "⇩" },
  { to: "/settings", label: "Settings & audit", hint: "Accounts, demo data, audit log", icon: "⚙" },
];

/** Polls the alert feed; raises in-app toasts and (when permitted) browser notifications while the app is open. */
function useAlertFeed(enabled: boolean) {
  const [active, setActive] = useState(0);
  const last = useRef(0);
  useEffect(() => {
    if (!enabled) return;
    let stop = false;
    const tick = async () => {
      try {
        const feed = await api.alertFeed(last.current);
        setActive(feed.active);
        for (const a of feed.new) {
          const text = `${a.is_demo ? "[DEMO] " : ""}${a.severity.toUpperCase()}: ${a.title}`;
          toast(text, a.severity === "critical" ? "danger" : "warn");
          if (feed.browser_enabled && "Notification" in window && Notification.permission === "granted") {
            const opts = { body: a.message, tag: `cs-alert-${a.id}`, icon: "/icons/icon-192.png", data: { url: `/alerts?id=${a.id}` } };
            const reg = await navigator.serviceWorker?.getRegistration();
            if (reg) reg.showNotification(`CorneaScope — ${text}`, opts);
            else new Notification(`CorneaScope — ${text}`, opts);
          }
        }
        last.current = feed.latest_id;
      } catch { /* offline or signed out; retry next tick */ }
    };
    tick();
    const t = window.setInterval(() => !stop && tick(), 10000);
    return () => { stop = true; window.clearInterval(t); };
  }, [enabled]);
  return active;
}

function useClickAway(open: boolean, close: () => void) {
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const on = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) close(); };
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
    document.addEventListener("mousedown", on);
    document.addEventListener("keydown", key);
    return () => { document.removeEventListener("mousedown", on); document.removeEventListener("keydown", key); };
  }, [open, close]);
  return ref;
}

export function BrandMark() { return <span className="brand-mark" aria-hidden><i /></span>; }

export default function App() {
  const { user, checking, signOut } = useAuth();
  const [menu, setMenu] = useState<"" | "eyebank" | "user" | "more">("");
  const location = useLocation();
  const scrolled = useScrolled();
  const activeAlerts = useAlertFeed(!!user);
  const close = () => setMenu("");
  const ebRef = useClickAway(menu === "eyebank", close);
  const userRef = useClickAway(menu === "user", close);
  useEffect(() => { setMenu(""); window.scrollTo({ top: 0 }); }, [location.pathname]);

  if (checking) return <div className="center-screen"><Spinner label="Connecting to CorneaScope…" /></div>;
  if (!user) return <><Login /><Toaster /></>;

  const ebActive = EYEBANK.some((n) => location.pathname.startsWith(n.to));
  const main = (n: (typeof MAIN)[number], compact = false) => (
    <NavLink key={n.to} to={n.to} end={n.to === "/"} className={({ isActive }) => `navlink${n.cta && !compact ? " cta" : ""}${isActive ? " active" : ""}`}>
      <span className="nav-icon" aria-hidden>{n.icon}</span><span>{compact ? n.short || n.label : n.label}</span>
    </NavLink>
  );
  const ebItem = (n: (typeof EYEBANK)[number]) => (
    <NavLink key={n.to} to={n.to} className={({ isActive }) => `menu-item${isActive ? " active" : ""}`}>
      <span className="nav-icon" aria-hidden>{n.icon}</span>
      <span style={{ flex: 1 }}>{n.label}<small>{n.hint}</small></span>
      {n.to === "/alerts" && activeAlerts > 0 && <span className="nav-count">{activeAlerts}</span>}
    </NavLink>
  );

  return <div className="shell">
    <header className={`topnav${scrolled ? " scrolled" : ""}`}>
      <div className="topnav-inner">
        <Link to="/" className="brand"><BrandMark /><span>CorneaScope<small>Nucleus severity AI</small></span></Link>
        <nav className="navlinks" aria-label="Main">{MAIN.map((n) => main(n))}</nav>
        <div className="nav-right">
          <div className="menu menu-eyebank" ref={ebRef}>
            <button className={`navlink${ebActive ? " active" : ""}`} aria-expanded={menu === "eyebank"} onClick={() => setMenu(menu === "eyebank" ? "" : "eyebank")}>
              Eye bank {activeAlerts > 0 && <span className="nav-count">{activeAlerts}</span>} <span aria-hidden>▾</span>
            </button>
            {menu === "eyebank" && <div className="menu-pop"><div className="menu-label">Eye-bank operations</div>{EYEBANK.map(ebItem)}</div>}
          </div>
          <div className="menu" ref={userRef}>
            <button className="avatar" title={`${user.username} (${user.role})`} aria-expanded={menu === "user"} onClick={() => setMenu(menu === "user" ? "" : "user")}>{user.username.slice(0, 1)}</button>
            {menu === "user" && <div className="menu-pop">
              <div className="menu-label">Signed in</div>
              <div className="menu-item" style={{ cursor: "default" }}><span style={{ flex: 1 }}>{user.username}<small>{user.role}</small></span></div>
              <button className="menu-item" onClick={signOut}><span className="nav-icon" aria-hidden>⎋</span> Sign out</button>
            </div>}
          </div>
        </div>
      </div>
    </header>
    <div className="research-note"><b>Research prototype</b> · not validated for clinical or operational decisions</div>

    <main className="content" key={location.pathname}>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/analyze" element={<AnalyzePage />} />
        <Route path="/accuracy" element={<AccuracyPage />} />
        <Route path="/dataset" element={<DatasetPage />} />
        <Route path="/lab" element={<LabPage />} />
        <Route path="/nucleus" element={<Navigate to="/analyze" replace />} />
        <Route path="/operations" element={<CommandCentre />} />
        <Route path="/storage" element={<Storage />} />
        <Route path="/inventory" element={<Inventory />} />
        <Route path="/alerts" element={<Alerts />} />
        <Route path="/reports" element={<Reports />} />
        <Route path="/settings" element={<SettingsPage />} />
        {/* PAMR pilot: hidden from navigation, kept reachable by direct link */}
        <Route path="/ai" element={<AiAnalysis />} />
        <Route path="/results" element={<ModelResults />} />
        <Route path="/severity" element={<SeverityWorkspace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </main>
    <footer className="app-foot"><span>CorneaScope · Nucleus four-class severity AI (Control · Mild · Moderate · Severe)</span><span>Research use only — not a diagnosis</span></footer>

    <nav className="bottom-nav" aria-label="Main">
      {MAIN.slice(0, 4).map((n) => main(n, true))}
      <button className={`navlink${menu === "more" ? " active" : ""}`} onClick={() => setMenu(menu === "more" ? "" : "more")} aria-expanded={menu === "more"}>
        <span className="nav-icon" aria-hidden>☰</span><span>More</span>{activeAlerts > 0 && <span className="nav-count">{activeAlerts}</span>}
      </button>
    </nav>
    {menu === "more" && <div className="more-sheet-backdrop" onClick={close}>
      <div className="more-sheet" onClick={(e) => e.stopPropagation()}>
        {main(MAIN[4])}
        <div className="menu-label" style={{ padding: "8px 12px 2px", fontSize: ".7rem", color: "var(--faint)", fontWeight: 700, letterSpacing: ".12em" }}>EYE BANK</div>
        {EYEBANK.map(ebItem)}
        <button className="menu-item" onClick={signOut}><span className="nav-icon">⎋</span> Sign out ({user.username})</button>
      </div>
    </div>}
    <Toaster />
  </div>;
}
