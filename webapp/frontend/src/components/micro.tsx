import { useEffect, useState, type ReactNode } from "react";

/** Display-only brightness/contrast boost for dark DAPI micrographs, remembered per browser. */
export function useMicroEnhance(): [boolean, (v: boolean) => void] {
  const [on, setOn] = useState(() => localStorage.getItem("cs:micro-enhance") !== "0");
  useEffect(() => { localStorage.setItem("cs:micro-enhance", on ? "1" : "0"); }, [on]);
  return [on, setOn];
}

export function EnhanceToggle({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return <label className="micro-toggle" title="Display-only brightness/contrast boost for dark DAPI micrographs. The model always sees the raw pixels.">
    <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} /><span className="switch" aria-hidden /> Enhance micrographs
  </label>;
}

/**
 * Wraps a region that shows micrographs: applies the enhance class and opens a lightbox when an image inside
 * `.micro-mat` or `.thumb-row` (or any `img[data-zoom]`) is clicked. Esc or click closes it.
 */
export function MicroScope({ enhance, children, className = "" }: { enhance: boolean; children: ReactNode; className?: string }) {
  const [zoom, setZoom] = useState<{ src: string; caption: string } | null>(null);
  useEffect(() => {
    if (!zoom) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setZoom(null); };
    window.addEventListener("keydown", onKey);
    document.body.classList.add("no-scroll");
    return () => { window.removeEventListener("keydown", onKey); document.body.classList.remove("no-scroll"); };
  }, [zoom]);
  function onClick(e: React.MouseEvent) {
    const t = e.target as HTMLElement;
    if (t instanceof HTMLImageElement && (t.closest(".micro-mat") || t.closest(".thumb-row") || t.dataset.zoom !== undefined)) setZoom({ src: t.src, caption: t.dataset.caption || t.alt });
  }
  return <div className={`${enhance ? "micro-enhance " : ""}${className}`} onClick={onClick}>
    {children}
    {zoom && <div className="lightbox" role="dialog" aria-label="Enlarged micrograph" onClick={(e) => { e.stopPropagation(); setZoom(null); }}>
      <div><img src={zoom.src} alt={zoom.caption} /><p>{zoom.caption} · click or Esc to close</p></div></div>}
  </div>;
}
