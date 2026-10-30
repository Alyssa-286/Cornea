import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { Banner, Card, download, ErrorBox, num, Pill, Spinner, toast, useAsync } from "../components/ui";
import type { BenchmarkModel } from "../types";

const GROUP_COLOR: Record<string, string> = { dinov2: "#38bdf8", hybrid: "#a78bfa", classical: "#64748b", baseline: "#475569" };

function Confusion({ m }: { m: BenchmarkModel }) {
  if (!m.confusion) return <p className="muted">No confusion matrix recorded.</p>;
  const max = Math.max(...m.confusion.matrix.flat());
  return <table className="confusion">
    <thead><tr><th>true ↓ / pred →</th>{m.confusion.labels.map((l) => <th key={l}>{l}</th>)}</tr></thead>
    <tbody>{m.confusion.matrix.map((row, i) => <tr key={i}><th>{m.confusion!.labels[i]}</th>
      {row.map((v, j) => <td key={j} style={{ background: `rgba(${i === j ? "45,212,191" : "248,113,113"},${0.12 + 0.75 * v / max})` }}>{v}</td>)}</tr>)}</tbody>
  </table>;
}

export default function ModelResults() {
  const { data, error } = useAsync(() => api.results(), []);
  const [chosen, setChosen] = useState<string>("");
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Spinner />;
  if (!data.available) return <Banner tone="warn" title="Benchmark artifacts not found">{data.reason}</Banner>;
  const sel = data.models.find((m) => m.model === (chosen || data.selected))!;
  const chart = data.models.map((m) => ({ name: m.label.replace("Classical: ", ""), mean: m.outer_fold_macro_f1_mean, sd: m.outer_fold_macro_f1_sd, group: m.group, selected: m.selected, label: `${m.outer_fold_macro_f1_mean.toFixed(3)} ± ${m.outer_fold_macro_f1_sd.toFixed(3)}` }));
  const r = data.selected_vs_rbf;

  return <div className="page">
    <div className="page-head"><div><h1>Model Results</h1><p className="muted">Rendered verbatim from <code>{data.source}</code>. Task: {data.task}. No metric here is recomputed or estimated.</p></div></div>
    {data.erratum_present && <Banner tone="danger" title="Erratum — duplicate images were not kept in the same fold">
      <p className="pre-wrap small">{data.erratum_summary}</p>
      <button className="btn btn-ghost btn-sm" onClick={() => download(api.resultFileUrl("ERRATUM_DUPLICATE_GROUPING.md"), "ERRATUM_DUPLICATE_GROUPING.md").catch((e) => toast(e.message, "danger"))}>Read full erratum</button>
    </Banner>}
    <Banner tone="info" title="Ranking uncertainty">
      The DINOv2 RBF SVM has the highest mean outer-fold macro-F1 ({num(r.rbf_mean)} ± {num(r.rbf_sd)}) and the selected DINOv2 linear SVM is within the pre-declared tie margin of {r.tie_margin} ({num(r.selected_mean)} ± {num(r.selected_sd)}).
      The tie was broken by the lower fold SD. With 64 images, 5 folds and fold SDs of 0.06–0.18, rankings among the top candidates are not statistically distinguishable.
    </Banner>

    <Card title="Mean outer-fold macro-F1 (± SD across 5 grouped folds)">
      <div className="chart" style={{ height: Math.max(360, chart.length * 26) }}><ResponsiveContainer>
        <BarChart data={chart} layout="vertical" margin={{ left: 10, right: 100, top: 4, bottom: 4 }}>
          <CartesianGrid stroke="rgba(148,163,184,0.15)" horizontal={false} />
          <XAxis type="number" domain={[0, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
          <YAxis type="category" dataKey="name" width={190} tick={{ fill: "#cbd5e1", fontSize: 11 }} />
          <Tooltip contentStyle={{ background: "#0f2342", border: "1px solid #1e3a5f" }} formatter={(v, _n, p) => [`${Number(v).toFixed(3)} ± ${(p.payload as { sd: number }).sd.toFixed(3)}`, "macro-F1"]} />
          <Bar dataKey="mean" isAnimationActive={false}>
            {chart.map((c) => <Cell key={c.name} fill={GROUP_COLOR[c.group] || "#64748b"} stroke={c.selected ? "#facc15" : undefined} strokeWidth={c.selected ? 2 : 0} />)}
            <LabelList dataKey="label" position="right" fill="#cbd5e1" fontSize={11} />
          </Bar>
        </BarChart>
      </ResponsiveContainer></div>
      <div className="legend-row"><Pill tone="blue">DINOv2</Pill><Pill tone="violet">Hybrid</Pill><Pill>Classical / baseline</Pill><span className="muted small">yellow outline = selected</span></div>
    </Card>

    <Card title="Comparison table">
      <div className="table-wrap"><table className="table table-click">
        <thead><tr><th>#</th><th>Model</th><th>Mean ± SD</th><th>Folds 1–5</th><th>Pooled OOF F1</th><th>Bal. acc.</th><th>MCC</th><th>ROC-AUC</th></tr></thead>
        <tbody>{data.models.map((m) => <tr key={m.model} onClick={() => setChosen(m.model)} className={m.model === sel.model ? "row-hl" : ""}>
          <td>{m.rank_by_mean_outer_macro_f1}</td><td>{m.label} {m.selected && <Pill tone="ok">selected</Pill>}</td>
          <td>{num(m.outer_fold_macro_f1_mean)} ± {num(m.outer_fold_macro_f1_sd)}</td><td className="small">{m.fold_scores.map((f) => f.toFixed(2)).join(" · ")}</td>
          <td>{num(m.oof_macro_f1)}</td><td>{num(m.oof_balanced_accuracy)}</td><td>{num(m.oof_mcc)}</td><td>{num(m.oof_macro_ovr_roc_auc)}</td></tr>)}</tbody>
      </table></div>
      <p className="muted small">Click a row to see its per-class metrics and pooled out-of-fold confusion matrix.</p>
    </Card>

    <div className="grid-2">
      <Card title={`Per-class metrics — ${sel.label}`}>
        <div className="table-wrap"><table className="table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Specificity</th><th>Support</th></tr></thead>
          <tbody>{sel.per_class.map((p) => <tr key={p.class}><td>{p.class}</td><td>{num(+p.precision)}</td><td>{num(+p.recall)}</td><td>{num(+p.f1)}</td><td>{num(+p.specificity)}</td><td>{p.support}</td></tr>)}</tbody></table></div>
      </Card>
      <Card title={`Pooled OOF confusion matrix — ${sel.label}`}><Confusion m={sel} /></Card>
    </div>

    <div className="grid-2">
      <Card title="Selection rationale (declared before DINOv2 results were inspected)">
        <pre className="code">{data.selection.rule}</pre>
        <p className="small">Tied candidates: {data.selection.tied_candidates.join(", ")} → selected <code>{data.selection.selected_model}</code>.</p>
      </Card>
      <Card title="Experiment configuration">
        <pre className="code">{JSON.stringify(Object.fromEntries(Object.entries(data.experiment_config || {}).filter(([k]) => k !== "candidate_parameter_grid" && k !== "selection")), null, 2)}</pre>
      </Card>
    </div>

    <Card title="Candidate availability">
      <div className="table-wrap"><table className="table"><thead><tr><th>Candidate</th><th>Status</th><th>Note</th></tr></thead>
        <tbody>{data.availability.map((a) => <tr key={a.model}><td>{a.model}</td><td><Pill tone={a.status === "evaluated" ? "ok" : "neutral"}>{a.status}</Pill></td><td className="small">{a.note}</td></tr>)}</tbody></table></div>
    </Card>

    <Card title="Report files and charts">
      <ul className="list">{data.files.map((f) => <li key={f.name} className="list-row">
        <div className="list-main"><strong>{f.name}</strong><div className="muted small">{f.description} · {(f.size / 1024).toFixed(1)} KB</div></div>
        <button className="btn btn-ghost btn-sm" onClick={() => download(api.resultFileUrl(f.name), f.name).catch((e) => toast(e.message, "danger"))}>Download</button>
      </li>)}</ul>
      <div className="grid-2">
        {data.files.some((f) => f.name === "model_comparison_all.png") && <img className="report-img" src={api.resultFileUrl("model_comparison_all.png")} alt="Model comparison chart from the campaign" />}
        {data.files.some((f) => f.name === "confusion_matrices.png") && <img className="report-img" src={api.resultFileUrl("confusion_matrices.png")} alt="Confusion matrices from the campaign" />}
      </div>
    </Card>
  </div>;
}
