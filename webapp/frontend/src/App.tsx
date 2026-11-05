import { useEffect, useRef, useState } from "react";
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import { useAuth } from "./auth";
import { Spinner, Toaster, toast } from "./components/ui";
import AiAnalysis from "./pages/AiAnalysis";
import Alerts from "./pages/Alerts";
import CommandCentre from "./pages/CommandCentre";
import Inventory from "./pages/Inventory";
import Login from "./pages/Login";
import ModelResults from "./pages/ModelResults";
import NucleusPage from "./pages/Nucleus";
import Reports from "./pages/Reports";
import SettingsPage from "./pages/Settings";
import SeverityWorkspace from "./pages/Severity";
import Storage from "./pages/Storage";

const NAV = [
  { to: "/", label: "Command Centre", short: "Home", icon: "◉", primary: true },
  { to: "/storage", label: "Storage Monitoring", short: "Storage", icon: "❄", primary: true },
  { to: "/inventory", label: "Cornea Inventory", short: "Inventory", icon: "▤", primary: true },
  { to: "/alerts", label: "Alerts", short: "Alerts", icon: "⚑", primary: true },
  { to: "/nucleus", label: "Nucleus Analysis", short: "Nucleus", icon: "✦" },
  { to: "/ai", label: "PAMR pilot (separate)", short: "PAMR", icon: "◇" },
  { to: "/results", label: "PAMR pilot results", short: "PAMR results", icon: "▥" },
  { to: "/severity", label: "PAMR severity labels", short: "PAMR labels", icon: "✎" },
  { to: "/reports", label: "Reports", short: "Reports", icon: "⇩" },
  { to: "/settings", label: "Settings & Audit", short: "Settings", icon: "⚙" },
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

export default function App() {
  const { user, checking, signOut } = useAuth();
  const [moreOpen, setMoreOpen] = useState(false);
  const location = useLocation();
  const activeAlerts = useAlertFeed(!!user);
  useEffect(() => setMoreOpen(false), [location.pathname]);

  if (checking) return <div className="center-screen"><Spinner label="Connecting to CorneaScope…" /></div>;
  if (!user) return <><Login /><Toaster /></>;

  const navItem = (n: (typeof NAV)[number], compact = false) => (
    <NavLink key={n.to} to={n.to} end={n.to === "/"} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
      <span className="nav-icon" aria-hidden>{n.icon}</span>
      <span className="nav-label">{compact ? n.short : n.label}</span>
      {n.to === "/alerts" && activeAlerts > 0 && <span className="nav-count">{activeAlerts}</span>}
    </NavLink>
  );

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><img src="/icons/icon-192.png" alt="" /><div><strong>CorneaScope</strong><small>Research MVP</small></div></div>
      <nav>{NAV.map((n) => navItem(n))}</nav>
      <div className="sidebar-foot">
        <div className="who"><span>{user.username}</span><span className="role">{user.role}</span></div>
        <button className="btn btn-ghost btn-sm" onClick={signOut}>Sign out</button>
      </div>
    </aside>

    <div className="main">
      <header className="topbar">
        <div className="topbar-brand"><img src="/icons/icon-192.png" alt="" /><strong>CorneaScope</strong></div>
        <div className="mvp-flag" title="This software has not been validated">RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE</div>
        <button className="btn btn-ghost btn-sm topbar-signout" onClick={signOut}>{user.username} · Sign out</button>
      </header>
      <main className="content">
        <Routes>
          <Route path="/" element={<CommandCentre />} />
          <Route path="/storage" element={<Storage />} />
          <Route path="/inventory" element={<Inventory />} />
          <Route path="/alerts" element={<Alerts />} />
          <Route path="/nucleus" element={<NucleusPage />} />
          <Route path="/ai" element={<AiAnalysis />} />
          <Route path="/results" element={<ModelResults />} />
          <Route path="/severity" element={<SeverityWorkspace />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>

    <nav className="bottom-nav" aria-label="Main">
      {NAV.filter((n) => n.primary).map((n) => navItem(n, true))}
      <button className={`nav-item${moreOpen ? " active" : ""}`} onClick={() => setMoreOpen((v) => !v)} aria-expanded={moreOpen}>
        <span className="nav-icon" aria-hidden>☰</span><span className="nav-label">More</span>
      </button>
    </nav>
    {moreOpen && <div className="more-sheet-backdrop" onClick={() => setMoreOpen(false)}>
      <div className="more-sheet" onClick={(e) => e.stopPropagation()}>
        {NAV.filter((n) => !n.primary).map((n) => navItem(n))}
        <button className="nav-item" onClick={signOut}><span className="nav-icon">⎋</span><span className="nav-label">Sign out ({user.username})</span></button>
      </div>
    </div>}
    <Toaster />
  </div>;
}
