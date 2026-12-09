import { useState, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../../api";
import { Banner, ErrorBox, Spinner, Tabs, useAsync } from "../../components/ui";
import { CountUp, Reveal } from "../../components/motion";
import { EnhanceToggle, MicroScope, useMicroEnhance } from "../../components/micro";
import type { NucImage } from "../../types";
import { Audit, Augmentation, Gallery, ImageModal, Preprocessing } from "../Nucleus";
import "../../styles/insights.css";

type Tab = "gallery" | "audit" | "augmentation" | "preprocessing";
const TABS: [Tab, string][] = [["gallery", "Gallery"], ["audit", "Quality audit"], ["augmentation", "Augmentation"], ["preprocessing", "Preprocessing"]];
const INTRO: Record<Tab, string> = {
  gallery: "Every original micrograph in the study — tap one to see its metadata, duplicate status and whether it was used for modelling.",
  audit: "Each file was fingerprinted (SHA-256 and perceptual hashes) so exact and near-duplicates can never leak between training and test.",
  augmentation: "Training images were multiplied with label-safe flips, rotations and small intensity changes — originals are never altered.",
  preprocessing: "What happens to a micrograph before the model sees it: DAPI channel, square padding and resizing, no denoising.",
};

export default function DatasetPage() {
  const [enhance, setEnhance] = useMicroEnhance();
  const [params, setParams] = useSearchParams();
  const raw = params.get("tab") as Tab | null;
  const tab: Tab = TABS.some(([t]) => t === raw) ? (raw as Tab) : "gallery";
  const setTab = (t: Tab) => { const p = new URLSearchParams(params); p.set("tab", t); setParams(p, { replace: true }); };
  const ov = useAsync(() => api.nucOverview(), []);
  const [img, setImg] = useState<NucImage | null>(null);
  const o = ov.data;

  return <div className="page ins-page">
    <div className="page-head">
      <div><h1>The dataset</h1><p>Real DAPI micrographs behind the model — audited, de-duplicated and pre-processed</p></div>
      <EnhanceToggle on={enhance} onChange={setEnhance} />
    </div>
    <ErrorBox error={ov.error} />
    {!o ? (!ov.error && <Spinner label="Loading the dataset audit…" />)
      : !o.available ? <Banner tone="warn" title="Dataset manifest not available">The Nucleus dataset manifest was not found on this server. Run the dataset audit script to build it.</Banner>
        : <>
          <Strip s={o.summary} />
          <Reveal className="ins-tabbar">
            <Tabs value={tab} options={TABS} onChange={setTab} />
            <p className="muted ins-tab-intro">{INTRO[tab]}</p>
          </Reveal>
          <MicroScope enhance={enhance} className="ins-tabpanel">
            <div key={tab} className="ins-fade">
              {tab === "gallery" && <Gallery onOpen={setImg} />}
              {tab === "audit" && <div className="page"><Audit o={o} /></div>}
              {tab === "augmentation" && <div className="page"><Augmentation /></div>}
              {tab === "preprocessing" && <Preprocessing />}
            </div>
          </MicroScope>
          {img && <ImageModal img={img} onClose={() => setImg(null)} />}
        </>}
  </div>;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function Strip({ s }: { s: Record<string, any> }) {
  const mags = Object.entries((s.unique_primary_by_magnification || {}) as Record<string, number>).filter(([k]) => k && k.toLowerCase() !== "unknown").sort((a, b) => Number(b[1]) - Number(a[1]));
  const n = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? <CountUp value={v} /> : "—");
  const items: { label: string; value: ReactNode; hint?: string }[] = [
    { label: "Unique images", value: n(s.unique_primary_images_by_sha256), hint: s.exact_duplicate_pairs !== undefined ? `by SHA-256 · ${s.exact_duplicate_pairs} exact-duplicate pairs removed` : "by SHA-256" },
    { label: "Model-eligible originals", value: n(s.model_eligible_condition_pilot), hint: "after quality and duplicate checks" },
    { label: "Leakage groups", value: n(s.model_eligible_leakage_groups), hint: "related images always kept together" },
    { label: "Magnifications", value: mags.length ? n(mags.length) : "—", hint: mags.map(([k, v]) => `${k} ${v}`).join(" · ") || undefined },
  ];
  return <Reveal className="ins-strip">
    {items.map((it) => <div key={it.label} className="ins-strip-item">
      <div className="ins-strip-value">{it.value}</div>
      <div className="ins-strip-label">{it.label}</div>
      {it.hint && <div className="ins-strip-hint">{it.hint}</div>}
    </div>)}
  </Reveal>;
}
