import { useSearchParams } from "react-router-dom";
import { api } from "../../api";
import { Banner, ErrorBox, Spinner, useAsync } from "../../components/ui";
import { Reveal } from "../../components/motion";
import { EnhanceToggle, MicroScope, useMicroEnhance } from "../../components/micro";
import { Annotation, Inference, ProvisionalSeverity, Readiness, Report } from "../Nucleus";
import "../../styles/insights.css";

type Tool = "rules" | "annotation" | "readiness" | "pilot" | "reports";
const TOOLS: { id: Tool; icon: string; title: string; desc: string }[] = [
  { id: "rules", icon: "⚖", title: "Rule-based grader", desc: "Transparent grades from measured nuclear features — every step explained." },
  { id: "annotation", icon: "✎", title: "Expert annotation", desc: "Experts label each unique image Control / Mild / Moderate / Severe." },
  { id: "readiness", icon: "◷", title: "Pipeline readiness", desc: "What is done, what is blocked, and the HPC run status." },
  { id: "pilot", icon: "◑", title: "Condition pilot", desc: "Earlier model: predicts the experimental condition, not severity." },
  { id: "reports", icon: "⇩", title: "Reports & files", desc: "The analysis report and every evidence file behind the numbers." },
];

export default function LabPage() {
  const [enhance, setEnhance] = useMicroEnhance();
  const [params, setParams] = useSearchParams();
  const raw = params.get("tool");
  const tool: Tool = TOOLS.some((t) => t.id === raw) ? (raw as Tool) : "rules";
  const choose = (t: Tool) => { const p = new URLSearchParams(params); p.set("tool", t); setParams(p, { replace: true }); };
  const current = TOOLS.find((t) => t.id === tool)!;

  return <div className="page ins-page">
    <div className="page-head">
      <div><h1>Research lab</h1><p>Tools for researchers: transparent rule-based grading, expert annotation and pipeline status</p></div>
      <EnhanceToggle on={enhance} onChange={setEnhance} />
    </div>

    <Reveal className="ins-tools">
      <div role="tablist" aria-label="Research tools" className="ins-tools-grid">
        {TOOLS.map((t) => <button key={t.id} role="tab" id={`lab-tab-${t.id}`} aria-selected={t.id === tool} aria-controls="lab-panel"
          className={`ins-tool${t.id === tool ? " active" : ""}`} onClick={() => choose(t.id)}>
          <span className="ins-tool-icon" aria-hidden>{t.icon}</span>
          <span className="ins-tool-title">{t.title}</span>
          <span className="ins-tool-desc">{t.desc}</span>
        </button>)}
      </div>
      <p className="ins-lab-note small muted"><span aria-hidden>ⓘ</span> These are research tools — results are not a diagnosis.</p>
    </Reveal>

    <section id="lab-panel" role="tabpanel" aria-labelledby={`lab-tab-${tool}`} className="ins-tool-panel">
      <div className="ins-tool-panel-head"><span className="ins-tool-icon" aria-hidden>{current.icon}</span><div><h2 className="ins-h2">{current.title}</h2><p className="small muted ins-tool-panel-desc">{current.desc}</p></div></div>
      <MicroScope enhance={enhance}>
        <div key={tool} className="page ins-fade">
          {tool === "rules" && <ProvisionalSeverity />}
          {tool === "annotation" && <Annotation />}
          {tool === "readiness" && <Readiness />}
          {tool === "pilot" && <PilotTool />}
          {tool === "reports" && <Report />}
        </div>
      </MicroScope>
    </section>
  </div>;
}

/** The earlier experimental-condition pilot needs the dataset overview; loaded only when this tool is opened. */
function PilotTool() {
  const ov = useAsync(() => api.nucOverview(), []);
  if (ov.error) return <ErrorBox error={ov.error} />;
  if (!ov.data) return <Spinner label="Loading the condition pilot…" />;
  if (!ov.data.available) return <Banner tone="warn" title="Condition pilot not available">The Nucleus dataset manifest was not found on this server, so the pilot model cannot be shown.</Banner>;
  return <Inference o={ov.data} />;
}
