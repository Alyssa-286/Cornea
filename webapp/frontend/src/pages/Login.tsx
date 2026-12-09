import { useState, type CSSProperties, type FormEvent } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, useAsync } from "../components/ui";
import "../styles/ops.css";

/** Decorative DAPI-like nuclei for the "microscope" panel: [x%, y%, size px, rotation deg, opacity, blur px, drift s, delay s]. */
const NUCLEI: [number, number, number, number, number, number, number, number][] = [
  [12, 18, 54, 20, .78, 0, 17, 0], [28, 9, 30, -35, .55, 1.5, 21, -4], [44, 24, 62, 70, .85, 0, 19, -8], [63, 14, 40, 10, .65, .5, 23, -2],
  [80, 26, 58, -20, .8, 0, 18, -11], [90, 8, 26, 45, .45, 2, 25, -6], [8, 44, 36, 80, .55, 1.5, 22, -9], [24, 38, 66, -10, .82, 0, 20, -3],
  [52, 46, 48, 35, .75, 0, 18, -13], [70, 50, 70, -55, .8, 0, 24, -7], [88, 54, 34, 15, .5, 1.5, 19, -1], [14, 68, 58, 50, .72, 0, 21, -12],
  [36, 62, 32, -25, .5, 2, 23, -5], [48, 76, 64, 5, .78, 0, 20, -10], [66, 72, 38, 60, .6, .5, 17, -8], [84, 78, 56, -40, .72, 0, 22, -4],
  [28, 86, 40, 30, .5, 1.5, 24, -14], [6, 90, 28, -15, .4, 2.5, 26, -2], [94, 92, 44, 75, .55, 1, 18, -9],
];

const GRADES: [string, string][] = [["Control", "var(--sev-control)"], ["Mild", "var(--sev-mild)"], ["Moderate", "var(--sev-moderate)"], ["Severe", "var(--sev-severe)"]];

export default function Login() {
  const { signIn } = useAuth();
  const health = useAsync(() => api.health(), []);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try { await signIn(username.trim(), password); } catch (err) { setError(err instanceof Error ? err.message : String(err)); } finally { setBusy(false); }
  }

  const h = health.data;
  return <div className="ops-login">
    <aside className="ops-login-scope">
      <div className="ops-nuclei" aria-hidden>
        {NUCLEI.map(([x, y, s, r, o, b, t, dl], i) => <i key={i} style={{
          "--x": `${x}%`, "--y": `${y}%`, "--s": `${s}px`, "--r": `${r}deg`, "--o": o, "--b": `${b}px`, "--t": `${t}s`, "--dl": `${dl}s`,
          "--dx": `${(i % 3) * 5 - 5}px`, "--dy": `${(i % 2 ? -1 : 1) * (4 + (i % 4) * 2)}px`,
        } as CSSProperties} />)}
      </div>
      <div className="ops-login-top">
        <span className="brand-mark" aria-hidden><i /></span>
        <span>CorneaScope<small>Research prototype</small></span>
      </div>
      <div className="ops-login-story">
        <div className="eyebrow">Corneal endothelium · DAPI</div>
        <p className="ops-login-tagline">Nucleus severity AI for corneal endothelium research</p>
        <ul className="ops-grades" aria-label="Severity grades">
          {GRADES.map(([g, c]) => <li key={g}><i style={{ background: c }} aria-hidden />{g}</li>)}
        </ul>
        <p className="ops-login-foot">Research use only — not a diagnosis. Scores come from a synthetic damage benchmark built from real micrographs.</p>
      </div>
    </aside>

    <main className="ops-login-main">
      <form className="login-card" onSubmit={submit}>
        <div>
          <div className="eyebrow">Welcome back</div>
          <h1>Sign in</h1>
          <p className="ops-login-intro">Grade micrographs and manage eye-bank operations.</p>
        </div>
        <Banner tone="warn" title="RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE" />
        {health.error && <Banner tone="danger" title="Server unreachable">{health.error}</Banner>}
        {h && !h.auth_configured && <Banner tone="danger" title="No user accounts configured">
          Set CS_ADMIN_USER / CS_ADMIN_PASSWORD (and operator/viewer) in webapp/backend/.env — run scripts/setup_app.ps1 to generate one. There are no default passwords.
          {h.auth_problems.length > 0 && <ul>{h.auth_problems.map((p) => <li key={p}>{p}</li>)}</ul>}
        </Banner>}
        <label className="field"><span className="field-label">Username</span>
          <input autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required autoFocus /></label>
        <label className="field"><span className="field-label">Password</span>
          <input type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
        {error && <Banner tone="danger">{error}</Banner>}
        <button className="btn btn-primary btn-lg btn-block" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
        <p className="muted small ops-login-fine">Local demo authentication: accounts come from environment configuration on the server. Do not use real patient data.</p>
      </form>
    </main>
  </div>;
}
