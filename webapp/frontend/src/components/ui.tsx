import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import type { Severity, UnitStatus } from "../types";

// ------------------------------------------------------------------ formatting
export function fmtTime(utc?: string | null, withDate = true): string {
  if (!utc) return "—";
  const d = new Date(utc);
  if (Number.isNaN(d.getTime())) return utc;
  return d.toLocaleString(undefined, withDate
    ? { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" }
    : { hour: "2-digit", minute: "2-digit" });
}

export function ago(utc?: string | null): string {
  if (!utc) return "never";
  const mins = (Date.now() - new Date(utc).getTime()) / 60000;
  if (mins < 1) return "just now";
  if (mins < 60) return `${Math.round(mins)} min ago`;
  if (mins < 48 * 60) return `${Math.round(mins / 60)} h ago`;
  return `${Math.round(mins / 1440)} d ago`;
}

export const fmtTemp = (t?: number | null) => (t === null || t === undefined ? "—" : `${t.toFixed(1)} °C`);
export const pct = (x?: number | null, digits = 1) => (x === null || x === undefined ? "—" : `${(x * 100).toFixed(digits)}%`);
export const num = (x?: number | null, digits = 3) => (x === null || x === undefined ? "—" : x.toFixed(digits));

/** ISO string -> value for <input type="datetime-local"> (local time). */
export function toLocalInput(utc?: string | null): string {
  if (!utc) return "";
  const d = new Date(utc);
  const off = d.getTimezoneOffset();
  return new Date(d.getTime() - off * 60000).toISOString().slice(0, 16);
}
export function fromLocalInput(v: string): string | null {
  return v ? new Date(v).toISOString().replace(/\.\d{3}Z$/, "Z") : null;
}

// ------------------------------------------------------------------ data hook
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = [], pollMs = 0) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const reload = useCallback(async () => {
    try {
      const value = await fnRef.current();
      setData(value);
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    setLoading(true);
    reload();
    if (!pollMs) return;
    const t = window.setInterval(() => { if (document.visibilityState === "visible") reload(); }, pollMs);
    return () => window.clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error, loading, reload, setData };
}

// ------------------------------------------------------------------ badges & banners
const STATUS_LABEL: Record<UnitStatus, string> = { normal: "Normal", warning: "Warning", critical: "Critical", unknown: "Unknown" };
const STATUS_ICON: Record<UnitStatus, string> = { normal: "●", warning: "▲", critical: "■", unknown: "?" };

export function StatusBadge({ status, large }: { status: UnitStatus; large?: boolean }) {
  return <span className={`badge status-${status}${large ? " badge-lg" : ""}`} title={STATUS_LABEL[status]}>
    <span aria-hidden>{STATUS_ICON[status]}</span> {STATUS_LABEL[status]}
  </span>;
}

export function SeverityBadge({ severity }: { severity: Severity }) {
  return <span className={`badge sev-${severity}`}>{severity.toUpperCase()}</span>;
}

export function Pill({ children, tone = "neutral", title }: { children: ReactNode; tone?: string; title?: string }) {
  return <span className={`pill pill-${tone}`} title={title}>{children}</span>;
}

export function DemoTag({ show = true }: { show?: boolean | number }) {
  if (!show) return null;
  return <span className="demo-tag" title="Synthetic demo record — not live sensor data">DEMO</span>;
}

export function Banner({ tone = "info", title, children }: { tone?: "info" | "warn" | "danger" | "demo" | "ok"; title?: ReactNode; children?: ReactNode }) {
  return <div className={`banner banner-${tone}`} role={tone === "danger" ? "alert" : undefined}>
    {title && <strong>{title}</strong>}{children && <div>{children}</div>}
  </div>;
}

export function ErrorBox({ error }: { error?: string }) {
  if (!error) return null;
  return <Banner tone="danger" title="Something went wrong">{error}</Banner>;
}

export function Card({ title, actions, children, className = "" }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={`card ${className}`}>
    {(title || actions) && <header className="card-head"><h2>{title}</h2>{actions && <div className="card-actions">{actions}</div>}</header>}
    {children}
  </section>;
}

export function Kpi({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: ReactNode; tone?: string }) {
  return <div className={`kpi ${tone ? `kpi-${tone}` : ""}`}>
    <div className="kpi-value">{value}</div>
    <div className="kpi-label">{label}</div>
    {hint && <div className="kpi-hint">{hint}</div>}
  </div>;
}

export function Spinner({ label = "Loading…" }: { label?: string }) {
  return <div className="spinner" role="status"><span className="spin" aria-hidden />{label}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

export function Modal({ title, onClose, children, wide }: { title: ReactNode; onClose: () => void; children: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    document.body.classList.add("no-scroll");
    return () => { window.removeEventListener("keydown", onKey); document.body.classList.remove("no-scroll"); };
  }, [onClose]);
  return <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
    <div className={`modal ${wide ? "modal-wide" : ""}`} role="dialog" aria-modal="true" aria-label={typeof title === "string" ? title : undefined}>
      <header className="modal-head"><h2>{title}</h2><button className="icon-btn" onClick={onClose} aria-label="Close">✕</button></header>
      <div className="modal-body">{children}</div>
    </div>
  </div>;
}

export function Field({ label, children, hint, wide }: { label: string; children: ReactNode; hint?: ReactNode; wide?: boolean }) {
  return <label className={`field ${wide ? "field-wide" : ""}`}><span className="field-label">{label}</span>{children}{hint && <span className="field-hint">{hint}</span>}</label>;
}

export function Tabs<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return <div className="tabs" role="tablist">
    {options.map(([v, label]) => <button key={v} role="tab" aria-selected={v === value} className={v === value ? "tab active" : "tab"} onClick={() => onChange(v)}>{label}</button>)}
  </div>;
}

/** Download a server file through fetch so the session cookie and errors are handled consistently. */
export async function download(url: string, fallbackName: string) {
  const res = await fetch(url, { credentials: "same-origin" });
  if (!res.ok) {
    let msg = `${res.status}`;
    try { msg = (await res.json()).detail || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  const blob = await res.blob();
  const cd = res.headers.get("content-disposition") || "";
  const m = /filename="?([^"]+)"?/.exec(cd);
  saveBlob(blob, m ? m[1] : fallbackName);
}

export function saveBlob(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

export function toCsv(rows: Record<string, unknown>[]): string {
  if (!rows.length) return "";
  const cols = Object.keys(rows[0]);
  const esc = (v: unknown) => { const s = v === null || v === undefined ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\n");
}

// ------------------------------------------------------------------ toasts
type Toast = { id: number; text: string; tone: string };
let pushToast: (text: string, tone?: string) => void = () => {};
export const toast = (text: string, tone = "info") => pushToast(text, tone);

export function Toaster() {
  const [items, setItems] = useState<Toast[]>([]);
  useEffect(() => {
    let n = 0;
    pushToast = (text, tone = "info") => {
      const id = ++n;
      setItems((xs) => [...xs.slice(-3), { id, text, tone }]);
      setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), 6000);
    };
  }, []);
  return <div className="toaster" aria-live="polite">{items.map((t) => <div key={t.id} className={`toast toast-${t.tone}`}>{t.text}</div>)}</div>;
}
