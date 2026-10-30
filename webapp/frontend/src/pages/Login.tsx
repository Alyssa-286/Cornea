import { useState, type FormEvent } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Banner, useAsync } from "../components/ui";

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
  return <div className="login-screen">
    <form className="login-card" onSubmit={submit}>
      <div className="login-brand"><img src="/icons/icon-192.png" alt="" /><div><h1>CorneaScope</h1><p>Cold-storage monitoring · cornea inventory · research AI</p></div></div>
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
      <button className="btn btn-primary btn-block" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
      <p className="muted small">Local demo authentication: accounts come from environment configuration on the server. Do not use real patient data.</p>
    </form>
  </div>;
}
