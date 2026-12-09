import { useEffect, useMemo, useState, type CSSProperties } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../../api";
import { Banner, download, ErrorBox, num, pct, Pill, Spinner, toast, useAsync } from "../../components/ui";
import { CountUp, Reveal } from "../../components/motion";
import { mdTable, SEV_TONE, SEVERITY, tip } from "../Nucleus";
import "../../styles/insights.css";

// ------------------------------------------------------------------ helpers
type Family = "rule" | "handcrafted" | "frozen" | "finetuned" | "posthoc" | "other";
const FAMILY: Record<Family, { label: string; color: string }> = {
  rule: { label: "Rule-based (no training)", color: "#c4beb1" },
  handcrafted: { label: "Handcrafted morphometrics", color: "#8fb3d9" },
  frozen: { label: "Frozen foundation model", color: "#7fbfb4" },
  finetuned: { label: "Fine-tuned network", color: "#a99ff0" },
  posthoc: { label: "Fine-tuned network (post-hoc †)", color: "#d9d4f8" },
  other: { label: "Other", color: "#b9b4a8" },
};
const SEV_VAR: Record<string, string> = { Control: "var(--sev-control)", Mild: "var(--sev-mild)", Moderate: "var(--sev-moderate)", Severe: "var(--sev-severe)" };
const SEV_SHORT: Record<string, string> = { Control: "Ctrl", Mild: "Mild", Moderate: "Mod", Severe: "Sev" };

function familyOf(f: string): Family {
  const s = f.toLowerCase();
  if (s.includes("†") || s.includes("post-hoc")) return "posthoc";
  if (s.startsWith("rule")) return "rule";
  if (s.includes("handcrafted")) return "handcrafted";
  if (s.includes("frozen")) return "frozen";
  if (s.includes("fine-tuned")) return "finetuned";
  return "other";
}
const pretty = (id: string) => id.replace(/^finetune_/, "").replace(/__/g, " · ").replace(/_/g, " ");
const firstNum = (s?: string) => { const m = /-?\d*\.?\d+/.exec(s || ""); return m ? Number(m[0]) : NaN; };

function useNarrow(q = "(max-width: 640px)") {
  const [n, setN] = useState(() => typeof window !== "undefined" && !!window.matchMedia?.(q).matches);
  useEffect(() => {
    const mq = window.matchMedia?.(q);
    if (!mq) return;
    const on = () => setN(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [q]);
  return n;
}

type CmpRow = { id: string; name: string; family: Family; familyText: string; f1: number; sd: number; acc: string; qwk: string; ci: string; real: string; folds: string; sel: boolean; label: string; short: string };

// ------------------------------------------------------------------ page
export default function AccuracyPage() {
  const model = useAsync(() => api.nucSeverityAiModel(), []);
  const narrow = useNarrow();
  const reduceMotion = useNarrow("(prefers-reduced-motion: reduce)");
  const m = model.data?.manifest;
  const cv = m?.cv_results;
  const table = useMemo(() => mdTable(model.data?.comparison_md || ""), [model.data]);

  // The deployed model id, derived from the manifest (e.g. convnext_tiny + CORN head -> finetune_convnext_tiny__corn).
  const deployedId = useMemo(() => {
    if (!m) return "";
    if (m.model_kind === "timm_finetuned") return `finetune_${m.backbone.split(".")[0]}__${/corn/i.test(m.feature_set) ? "corn" : "ce"}`;
    return "";
  }, [m]);

  const rows: CmpRow[] = useMemo(() => {
    if (table.length < 2) return [];
    const h = table[0];
    const col = (pred: (s: string) => boolean) => h.findIndex(pred);
    const iModel = col((s) => s === "Model"), iFam = col((s) => s === "Family"), iF1 = col((s) => s.startsWith("Macro-F1 (mean"));
    const iAcc = col((s) => s === "Accuracy"), iQwk = col((s) => s === "QWK"), iCi = col((s) => s.startsWith("Macro-F1 95%")), iReal = col((s) => s.startsWith("Real images")), iFolds = col((s) => s.startsWith("Outer folds"));
    if (iModel < 0 || iF1 < 0) return [];
    return table.slice(1).map((r) => {
      const id = r[iModel] || "";
      const [f1s, sds] = (r[iF1] || "").split("±");
      const f1 = firstNum(f1s), sd = firstNum(sds);
      const famText = iFam >= 0 ? r[iFam] || "" : "";
      const sel = !!deployedId && id === deployedId;
      return { id, name: pretty(id), family: familyOf(famText), familyText: famText, f1, sd: Number.isFinite(sd) ? sd : 0,
        acc: iAcc >= 0 ? r[iAcc] : "—", qwk: iQwk >= 0 ? r[iQwk] : "—", ci: iCi >= 0 ? r[iCi] : "—", real: iReal >= 0 ? r[iReal] : "—", folds: iFolds >= 0 ? r[iFolds] : "—",
        sel, label: `${num(f1, 3)}${sel ? "  · deployed" : ""}`, short: num(f1, 3) };
    }).filter((r) => Number.isFinite(r.f1)).sort((a, b) => b.f1 - a.f1);
  }, [table, deployedId]);

  if (model.error) return <div className="page"><Head /><ErrorBox error={model.error} /></div>;
  if (!model.data) return <div className="page"><Head /><Spinner label="Loading the model evidence…" /></div>;
  if (!model.data.available || !m || !cv) return <div className="page"><Head /><Banner tone="warn" title="Model evidence not available">{model.data.notice || "The AI severity model bundle is not installed on this server."}</Banner></div>;

  const cm = cv.confusion || [];
  const realCounts = m.real_image_check?.real_pred_counts || [];
  const realTotal = realCounts.reduce((a, b) => a + b, 0);
  const harmonised = Boolean((m.synthesis as Record<string, unknown>)?.harmonisation);
  const familiesPresent = (Object.keys(FAMILY) as Family[]).filter((f) => rows.some((r) => r.family === f));
  const hasDagger = rows.some((r) => r.family === "posthoc");

  return <div className="page ins-page">
    <Head version={m.model_version} status={m.evidence_status} />

    {/* hero KPIs */}
    <Reveal className="ins-hero">
      <HeroStat label="Macro-F1" value={cv.fold_mean.macro_f1?.[0]} digits={3} sub={cv.fold_mean.macro_f1 ? `± ${num(cv.fold_mean.macro_f1[1])} SD · 95% CI ${num(cv.macro_f1_ci95[0])}–${num(cv.macro_f1_ci95[1])}` : undefined}
        caption="Balanced score across all four grades (1 = perfect)." />
      <HeroStat label="Quadratic weighted κ" value={cv.fold_mean.qwk?.[0]} digits={3} sub={`95% CI ${num(cv.qwk_ci95[0])}–${num(cv.qwk_ci95[1])}`}
        caption="Agreement that respects grade order — near-misses cost less than big misses." />
      <HeroStat label="Accuracy" value={cv.pooled.accuracy * 100} digits={1} suffix="%" sub={`mean error ${num(cv.pooled.mae_grades)} grades`}
        caption="Share of held-out images given exactly the right grade." />
      {realTotal > 0 ? <HeroStat label="Real micrographs called Control" value={realCounts[0]} digits={0} suffix={` / ${realTotal}`} sub={pct(m.real_image_check.real_control_rate)}
        caption="Untouched real images (no damage added) correctly left as Control." tone="control" />
        : <HeroStat label="Real micrographs called Control" value={m.real_image_check?.real_control_rate * 100} digits={1} suffix="%" caption="Untouched real images correctly left as Control." tone="control" />}
    </Reveal>

    {/* per-grade rings */}
    <section className="ins-section">
      <Reveal className="ins-section-head"><span className="eyebrow">Per grade</span><h2 className="ins-h2">How well each grade is recognised</h2>
        <p className="muted">F1 combines “did it find them all” and “was it right when it said so”, per grade.</p></Reveal>
      <div className="ins-rings">
        {SEVERITY.map((g, i) => {
          const f1 = cv.pooled.per_class_f1?.[g];
          const row = cm[i];
          const total = row ? row.reduce((a, b) => a + b, 0) : 0;
          return <Reveal key={g} delay={i * 90} className="ins-ring-card"><Ring value={f1} color={SEV_VAR[g]} delay={i * 90 + 150} label={`${g} F1`} />
            <Pill tone={SEV_TONE[g]}>{g}</Pill>
            <div className="small muted">{row && total ? `${row[i]} of ${total} graded correctly` : "F1 score"}</div></Reveal>;
        })}
      </div>
    </section>

    {/* confusion matrix */}
    {cm.length === 4 && <Reveal className="card ins-card"><ConfusionMatrix cm={cm} /></Reveal>}

    {/* comparison */}
    {rows.length > 0 && <Reveal className="card ins-card">
      <div className="ins-card-head"><div><span className="eyebrow">Model comparison</span><h2 className="ins-h2">{rows.length} models, same grouped folds</h2>
        <p className="muted small">Mean outer-fold macro-F1 with ± SD whiskers. Every model was scored on exactly the same held-out micrographs.</p></div></div>
      <div className="ins-legend" aria-label="Model families">
        {familiesPresent.map((f) => <span key={f} className="ins-legend-item"><i style={{ background: FAMILY[f].color }} />{FAMILY[f].label}</span>)}
        {rows.some((r) => r.sel) && <span className="ins-legend-item"><i style={{ background: "var(--accent)" }} />★ Deployed model</span>}
      </div>
      <div className="ins-chart" style={{ height: rows.length * (narrow ? 26 : 28) + 44 }}>
        <ResponsiveContainer>
          <BarChart data={rows} layout="vertical" margin={{ left: 4, right: narrow ? 64 : 112, top: 6, bottom: 6 }} barCategoryGap={5}>
            <CartesianGrid horizontal={false} stroke="#e7e2d9" />
            <XAxis type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={{ fill: "#6c6f80", fontSize: 11 }} axisLine={{ stroke: "#e7e2d9" }} tickLine={false} />
            <YAxis type="category" dataKey="name" width={narrow ? 118 : 250} axisLine={false} tickLine={false} interval={0}
              tick={(p) => {
                const r = rows[p.index];
                const max = narrow ? 16 : 40;
                const t = String(p.payload?.value ?? "");
                return <text x={Number(p.x) - 6} y={Number(p.y)} dy={4} textAnchor="end" fontSize={narrow ? 10.5 : 12}
                  fill={r?.sel ? "#3b2fb3" : r?.family === "posthoc" ? "#9a9caa" : "#3a3c4e"} fontWeight={r?.sel ? 700 : 500}>
                  {r?.sel ? "★ " : ""}{t.length > max ? `${t.slice(0, max - 1)}…` : t}{r?.family === "posthoc" ? " †" : ""}</text>;
              }} />
            <Tooltip cursor={{ fill: "rgba(91,76,224,.06)" }} contentStyle={tip}
              content={({ active, payload }: { active?: boolean; payload?: readonly { payload?: unknown }[] }) => {
                const r = active ? (payload?.[0]?.payload as CmpRow | undefined) : undefined;
                if (!r) return null;
                return <div className="ins-tip" style={tip}>
                  <strong className="mono">{r.id}</strong>
                  <div className="small muted">{r.familyText}{r.sel ? " · deployed" : ""}</div>
                  <div className="small">Macro-F1 <b>{num(r.f1, 3)}</b> ± {num(r.sd, 3)} · 95% CI {r.ci}</div>
                  <div className="small">Accuracy {r.acc} · QWK {r.qwk}</div>
                  <div className="small muted">Real images → C / Mi / Mo / S: {r.real} · folds {r.folds}</div>
                </div>;
              }} />
            <Bar dataKey="f1" isAnimationActive={!reduceMotion} radius={[0, 6, 6, 0]} animationDuration={900}>
              {rows.map((r) => <Cell key={r.id} fill={r.sel ? "#5b4ce0" : FAMILY[r.family].color} fillOpacity={r.family === "posthoc" ? 0.85 : 1} />)}
              <ErrorBar dataKey="sd" width={3} stroke="#9a9caa" direction="x" />
              <LabelList dataKey={narrow ? "short" : "label"} position="right" offset={10} fill="#3a3c4e" fontSize={narrow ? 10 : 11.5} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      {hasDagger && <p className="small muted ins-note">† post-hoc follow-up, not eligible for selection (run after the pre-registered selection was fixed).</p>}
      <details className="ins-details">
        <summary>Full comparison table</summary>
        <div className="table-wrap"><table className="table">
          <thead><tr>{table[0].map((h) => <th key={h}>{h}</th>)}</tr></thead>
          <tbody>{table.slice(1).map((r, i) => <tr key={i} className={r.some((c) => c === deployedId) ? "ins-row-sel" : undefined}>
            {r.map((c, j) => <td key={j} className={j > 1 ? "mono small" : "small"}>{c}</td>)}</tr>)}</tbody></table></div>
      </details>
    </Reveal>}

    {/* how it was trained */}
    <section className="ins-section">
      <Reveal className="ins-section-head"><span className="eyebrow">Method</span><h2 className="ins-h2">How it was trained</h2></Reveal>
      <ol className="ins-steps">
        <Reveal as="li" className="ins-step" delay={0}><span className="ins-step-n" aria-hidden>1</span><div>
          <h3>Real micrographs</h3>
          <p>{m.training_parents} real DAPI micrographs of corneal endothelium are the starting point.</p></div></Reveal>
        <Reveal as="li" className="ins-step" delay={90}><span className="ins-step-n" aria-hidden>2</span><div>
          <h3>Synthetic damage at 4 grades</h3>
          <p>Each micrograph is re-rendered as Control and damaged at Mild, Moderate and Severe — {m.training_images} training images in total.</p>
          <p className="small muted">Cell loss, enlargement, pleomorphism, pyknosis, fragmentation, DAPI fading.{harmonised ? " Diffusion-model harmonisation applied to every class." : " A diffusion-model harmoniser was tested and not used (negative result)."}</p></div></Reveal>
        <Reveal as="li" className="ins-step" delay={180}><span className="ins-step-n" aria-hidden>3</span><div>
          <h3>Grouped cross-validation</h3>
          <p>No micrograph ever appears in both training and test — all its variants stay in one fold.</p>
          <p className="small muted">{m.cv_protocol}</p></div></Reveal>
        <Reveal as="li" className="ins-step" delay={270}><span className="ins-step-n" aria-hidden>4</span><div>
          <h3>Pre-registered selection</h3>
          <p>The winning model was chosen by a rule fixed in advance — {m.feature_set}, {m.tta}.</p>
          {m.selection && <p className="small muted">{m.selection}</p>}</div></Reveal>
      </ol>
    </section>

    {/* honest limits + downloads */}
    <div className="ins-limits-row">
      <Reveal className="ins-limits">
        <h2 className="ins-h2">Honest limits</h2>
        <ul>
          <li>Scores come from a <strong>synthetic damage benchmark</strong> built from real micrographs.</li>
          <li><strong>Not yet validated</strong> against expert-graded real damaged tissue.</li>
          <li>For <strong>research use</strong> — not a diagnosis.</li>
        </ul>
        <div className="small muted">Evidence status: <span className="mono">{m.evidence_status}</span></div>
      </Reveal>
      <Reveal className="card ins-downloads" delay={90}>
        <h2 className="ins-h2">Go deeper</h2>
        <p className="small muted">Every number on this page comes from the exported model manifest and the analysis report.</p>
        <div className="btn-row">
          <button className="btn btn-primary" onClick={() => download(api.nucReportUrl, "nucleus_analysis_report.md").catch((e) => toast(e instanceof Error ? e.message : String(e), "danger"))}>⇩ Analysis report</button>
          <Link className="btn btn-ghost" to="/lab?tool=reports">All reports &amp; files →</Link>
        </div>
      </Reveal>
    </div>
  </div>;
}

function Head({ version, status }: { version?: string; status?: string }) {
  return <div className="page-head">
    <div><h1>How accurate is it?</h1><p>Tested on micrographs it never saw during training — here is what the evidence shows.</p></div>
    {version && <div className="ins-head-chips"><Pill tone="accent" title="Deployed model version"><span className="mono">{version}</span></Pill>{status && <Pill tone="warn">{status.replace(/_/g, " ").toLowerCase()}</Pill>}</div>}
  </div>;
}

function HeroStat({ label, value, digits, suffix = "", sub, caption, tone }: { label: string; value?: number; digits: number; suffix?: string; sub?: string; caption: string; tone?: string }) {
  const ok = typeof value === "number" && Number.isFinite(value);
  return <div className={`ins-stat${tone ? ` ins-stat-${tone}` : ""}`}>
    <div className="ins-stat-label">{label}</div>
    <div className="ins-stat-value">{ok ? <CountUp value={value!} format={(v) => v.toFixed(digits)} /> : "—"}<span className="ins-stat-suffix">{ok ? suffix : ""}</span></div>
    {sub && <div className="ins-stat-sub mono">{sub}</div>}
    <p className="ins-stat-caption">{caption}</p>
  </div>;
}

const RING_R = 50, RING_C = 2 * Math.PI * RING_R;
function Ring({ value, color, delay, label }: { value?: number; color: string; delay: number; label: string }) {
  const v = typeof value === "number" && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
  return <div className="ins-ring" role="img" aria-label={`${label}: ${typeof value === "number" ? num(value) : "not available"}`}>
    <svg viewBox="0 0 120 120" aria-hidden>
      <circle cx="60" cy="60" r={RING_R} className="ins-ring-track" />
      <circle cx="60" cy="60" r={RING_R} className="ins-ring-fg" stroke={color}
        style={{ strokeDasharray: RING_C, "--off": RING_C * (1 - v), "--c": RING_C, transitionDelay: `${delay}ms` } as CSSProperties} />
    </svg>
    <div className="ins-ring-val"><b>{typeof value === "number" ? <CountUp value={value} format={(x) => x.toFixed(3)} /> : "—"}</b><span>F1</span></div>
  </div>;
}

function ConfusionMatrix({ cm }: { cm: number[][] }) {
  const errors: { i: number; j: number; n: number }[] = [];
  cm.forEach((r, i) => r.forEach((n, j) => { if (i !== j && n > 0) errors.push({ i, j, n }); }));
  const nErr = errors.reduce((a, e) => a + e.n, 0);
  const total = cm.flat().reduce((a, b) => a + b, 0);
  const adjacentOnly = errors.every((e) => Math.abs(e.i - e.j) === 1);
  const nAdj = errors.filter((e) => Math.abs(e.i - e.j) === 1).reduce((a, e) => a + e.n, 0);
  const guide = nErr === 0 ? "No errors: every held-out image landed on the diagonal."
    : adjacentOnly ? `Errors only between neighbouring grades — ${nErr} of ${total} images, never more than one grade off.`
      : `${nErr} of ${total} images misgraded; ${nAdj} of those errors are between neighbouring grades.`;
  return <>
    <div className="ins-card-head"><div><span className="eyebrow">Confusion matrix</span><h2 className="ins-h2">Where the mistakes are</h2>
      <p className="muted small">Read across a row: of all images with that true grade, the share the model called each grade. Green = right, rose = wrong. Out-of-fold predictions, repeat 0.</p></div></div>
    <div className="table-wrap">
      <table className="ins-cm">
        <caption className="ins-sr">Confusion matrix: rows are the true grade, columns the predicted grade.</caption>
        <thead>
          <tr><th aria-hidden /><th aria-hidden /><th colSpan={4} className="ins-cm-axis">Predicted grade →</th></tr>
          <tr><th aria-hidden /><th aria-hidden />{SEVERITY.map((g) => <th key={g} scope="col"><GradeTag g={g} /></th>)}</tr>
        </thead>
        <tbody>{cm.map((row, i) => {
          const rs = row.reduce((a, b) => a + b, 0) || 1;
          return <tr key={i}>
            {i === 0 && <th rowSpan={4} className="ins-cm-axis ins-cm-axis-y"><span>True grade ↓</span></th>}
            <th scope="row" className="ins-cm-rowh"><GradeTag g={SEVERITY[i]} /></th>
            {row.map((n, j) => {
              const share = n / rs;
              const diag = i === j;
              const bg = n === 0 ? undefined : diag ? `rgba(15,159,110,${(0.1 + 0.5 * share).toFixed(3)})` : `rgba(212,38,79,${Math.min(0.55, 0.12 + 1.2 * share).toFixed(3)})`;
              return <td key={j} className={`ins-cm-cell${n === 0 ? " zero" : diag ? " diag" : " off"}`} style={{ background: bg }}
                title={`True ${SEVERITY[i]}, predicted ${SEVERITY[j]}: ${n} (${pct(share)})`}>
                <b>{n}</b><span>{pct(share)}</span></td>;
            })}
          </tr>;
        })}</tbody>
      </table>
    </div>
    <p className="ins-guide"><span aria-hidden>{adjacentOnly ? "✓" : "•"}</span> {guide}</p>
  </>;
}

function GradeTag({ g }: { g: string }) {
  return <span className={`pill pill-${SEV_TONE[g]} ins-grade`}><span className="ins-long">{g}</span><span className="ins-short" aria-hidden>{SEV_SHORT[g]}</span></span>;
}
