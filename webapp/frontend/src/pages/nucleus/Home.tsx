import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { Link } from "react-router-dom";
import "../../styles/home.css";
import { api } from "../../api";
import { useAuth } from "../../auth";
import { Pill, useAsync } from "../../components/ui";
import { CountUp, Reveal, Tilt } from "../../components/motion";
import { EnhanceToggle, MicroScope, useMicroEnhance } from "../../components/micro";
import { SEVERITY, SEV_TONE } from "../Nucleus";

type Grade = (typeof SEVERITY)[number];
const SEV_VAR: Record<Grade, string> = { Control: "var(--sev-control)", Mild: "var(--sev-mild)", Moderate: "var(--sev-moderate)", Severe: "var(--sev-severe)" };

// ================================================================== canvas plumbing
/** Seeded PRNG (mulberry32) so every illustration is deterministic. */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r: () => number) { return Math.sqrt(-2 * Math.log(Math.max(1e-6, r()))) * Math.cos(2 * Math.PI * r()); }
const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
/** Rotate + non-uniform scale around (x, y), on top of the device-pixel ratio. */
function setT(ctx: CanvasRenderingContext2D, dpr: number, x: number, y: number, rot: number, sx: number, sy: number) {
  const c = Math.cos(rot), s = Math.sin(rot);
  ctx.setTransform(dpr * c * sx, dpr * s * sx, -dpr * s * sy, dpr * c * sy, dpr * x, dpr * y);
}

type Frame = { w: number; h: number; dpr: number; t: number; reduce: boolean; resized: boolean };
/** Return true to request another frame. */
type DrawFn = (ctx: CanvasRenderingContext2D, f: Frame) => boolean;

/**
 * One rAF loop per canvas: DPR- and resize-aware, paused when off-screen or the tab is hidden, and a single static
 * frame under prefers-reduced-motion. `kick()` wakes an idle loop (used by the damage explorer, which only animates
 * while it is transitioning between levels).
 */
function useCanvasLoop(draw: DrawFn) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawRef = useRef(draw);
  drawRef.current = draw;
  const kickRef = useRef<() => void>(() => undefined);
  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    let reduce = !!mq?.matches;
    let raf = 0, visible = true, w = 0, h = 0, dpr = 1, resized = true;
    const frame = (t: number) => {
      raf = 0;
      if (!visible || document.hidden || w < 2 || h < 2) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const more = drawRef.current(ctx, { w, h, dpr, t, reduce, resized });
      resized = false;
      if (more && !reduce) raf = requestAnimationFrame(frame);
    };
    const kick = () => { if (!raf) raf = requestAnimationFrame(frame); };
    kickRef.current = kick;
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = r.width; h = r.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      resized = true;
      kick();
    };
    resize();
    const ro = "ResizeObserver" in window ? new ResizeObserver(resize) : null;
    ro?.observe(canvas);
    const io = "IntersectionObserver" in window ? new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) kick(); }, { rootMargin: "60px" }) : null;
    io?.observe(canvas);
    const onVis = () => { if (!document.hidden) kick(); };
    document.addEventListener("visibilitychange", onVis);
    const onMq = () => { reduce = !!mq?.matches; kick(); };
    mq?.addEventListener?.("change", onMq);
    return () => {
      cancelAnimationFrame(raf); raf = 0;
      kickRef.current = () => undefined;
      ro?.disconnect(); io?.disconnect();
      document.removeEventListener("visibilitychange", onVis);
      mq?.removeEventListener?.("change", onMq);
    };
  }, []);
  const kick = useCallback(() => kickRef.current(), []);
  return { canvasRef, kick };
}

// ================================================================== hero: the "living microscope"
const SPR = 128, CORE_R = 34, SOFT_R = 64;
type HNuc = { x: number; y: number; r: number; asp: number; rot: number; b: number; ph: number; ph2: number; sp: number; layer: 0 | 1 | 2 };
type HeroScene = { w: number; h: number; nucs: HNuc[]; sprites: HTMLCanvasElement[]; soft: HTMLCanvasElement; lastDraw: number };

function makeSprites(): HTMLCanvasElement[] {
  const r = rng(11);
  return Array.from({ length: 6 }, () => {
    const c = document.createElement("canvas");
    c.width = c.height = SPR;
    const g = c.getContext("2d")!;
    const m = SPR / 2;
    let gr = g.createRadialGradient(m, m, 0, m, m, m);
    gr.addColorStop(0, "rgba(90,190,255,.30)"); gr.addColorStop(0.5, "rgba(50,130,240,.10)"); gr.addColorStop(1, "rgba(30,80,220,0)");
    g.fillStyle = gr; g.fillRect(0, 0, SPR, SPR);
    gr = g.createRadialGradient(m - 4, m - 5, 0, m, m, CORE_R);
    gr.addColorStop(0, "#f1fbff"); gr.addColorStop(0.45, "#9be3ff"); gr.addColorStop(0.8, "rgba(70,170,245,.95)"); gr.addColorStop(1, "rgba(40,110,230,0)");
    g.fillStyle = gr; g.beginPath(); g.arc(m, m, CORE_R, 0, Math.PI * 2); g.fill();
    // chromatin speckle
    g.save(); g.beginPath(); g.arc(m, m, CORE_R * 0.82, 0, Math.PI * 2); g.clip();
    for (let k = 0; k < 16; k++) {
      const a = r() * Math.PI * 2, rr = Math.sqrt(r()) * CORE_R * 0.8, s = 1.5 + r() * 3.5;
      g.fillStyle = r() < 0.5 ? `rgba(8,40,95,${0.16 + r() * 0.2})` : `rgba(255,255,255,${0.14 + r() * 0.24})`;
      g.beginPath(); g.arc(m + Math.cos(a) * rr, m + Math.sin(a) * rr, s, 0, Math.PI * 2); g.fill();
    }
    g.restore();
    return c;
  });
}
function makeSoft(): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = c.height = SPR;
  const g = c.getContext("2d")!;
  const gr = g.createRadialGradient(SPR / 2, SPR / 2, 0, SPR / 2, SPR / 2, SOFT_R);
  gr.addColorStop(0, "rgba(150,220,255,.9)"); gr.addColorStop(0.35, "rgba(80,170,245,.5)"); gr.addColorStop(1, "rgba(40,100,230,0)");
  g.fillStyle = gr; g.fillRect(0, 0, SPR, SPR);
  return c;
}
function buildHero(w: number, h: number): HNuc[] {
  const r = rng(2026);
  const out: HNuc[] = [];
  const d = Math.max(34, Math.min(w, h) / 10.5), m = 46;
  const nuc = (x: number, y: number, rr: number, b: number, layer: 0 | 1 | 2): HNuc =>
    ({ x, y, r: rr, asp: 0.7 + r() * 0.3, rot: r() * Math.PI, b, ph: r() * 6.283, ph2: r() * 6.283, sp: Math.floor(r() * 6), layer });
  // back layer: out-of-focus nuclei deeper in the tissue
  for (let i = 0; i < 44; i++) out.push(nuc(-m + r() * (w + 2 * m), -m + r() * (h + 2 * m), d * (0.22 + r() * 0.12), 0.16 + r() * 0.16, 0));
  // the monolayer: jittered hexagonal packing, like the endothelium
  for (let row = 0, y = -m; y < h + m; row++, y += d * 0.866) {
    for (let x = -m + (row % 2) * d / 2; x < w + m; x += d) {
      if (r() < 0.03) continue;
      out.push(nuc(x + (r() - 0.5) * d * 0.34, y + (r() - 0.5) * d * 0.34, d * (0.26 + r() * 0.08), 0.6 + r() * 0.42, 1));
    }
  }
  // front layer: a few big bokeh blobs
  for (let i = 0; i < 6; i++) out.push(nuc(r() * w, r() * h, d * (0.8 + r() * 0.8), 0.05 + r() * 0.06, 2));
  return out;
}

type Ptr = { tx: number; ty: number; x: number; y: number; last: number };
const HERO_PARALLAX = [8, 16, 40];

function drawHero(ctx: CanvasRenderingContext2D, f: Frame, sc: HeroScene, p: Ptr) {
  const { w, h, dpr } = f;
  const t = f.reduce ? 5200 : f.t;
  const idle = f.reduce || performance.now() - p.last > 2500;
  const tx = idle ? Math.sin(t * 0.00023) * 0.35 : p.tx, ty = idle ? Math.cos(t * 0.00019) * 0.3 : p.ty;
  if (f.reduce) { p.x = tx; p.y = ty; } else { p.x += (tx - p.x) * 0.06; p.y += (ty - p.y) * 0.06; }

  ctx.globalCompositeOperation = "source-over"; ctx.globalAlpha = 1;
  ctx.fillStyle = "#04060c"; ctx.fillRect(0, 0, w, h);
  const glow = ctx.createRadialGradient(w * 0.45, h * 0.4, 0, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
  glow.addColorStop(0, "rgba(24,50,104,.55)"); glow.addColorStop(1, "rgba(4,6,12,0)");
  ctx.fillStyle = glow; ctx.fillRect(0, 0, w, h);

  const R = Math.min(w, h) * 0.17;
  const cx = w * (0.5 + 0.27 * Math.sin(t * 0.00011)), cy = h * (0.5 + 0.25 * Math.sin(t * 0.000165 + 1.3));
  const hits: number[][] = [];
  ctx.globalCompositeOperation = "lighter";
  for (const n of sc.nucs) {
    const k = HERO_PARALLAX[n.layer];
    const x = n.x + p.x * k + 1.8 * Math.sin(t * 0.00042 + n.ph2), y = n.y + p.y * k + 1.8 * Math.cos(t * 0.00037 + n.ph * 1.3);
    const rx = n.r * (1 + 0.04 * Math.sin(t * 0.0011 + n.ph)), ry = rx * n.asp;
    let a = n.b * (0.86 + 0.14 * Math.sin(t * 0.0007 + n.ph2));
    if (n.layer === 1) {
      const dd = Math.hypot(x - cx, y - cy);
      if (dd < R) { const q = 1 - dd / R; a *= 1 + 0.35 * q; hits.push([x, y, rx, ry, n.rot, q]); }
    }
    ctx.globalAlpha = Math.min(1, a);
    const unit = n.layer === 1 ? CORE_R : SOFT_R;
    setT(ctx, dpr, x, y, n.rot, rx / unit, ry / unit);
    ctx.drawImage(n.layer === 1 ? sc.sprites[n.sp] : sc.soft, -SPR / 2, -SPR / 2);
  }

  // scanning reticle: nuclei inside it get a thin "detected" outline (yellow, like the app's segmentation overlays)
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  ctx.lineWidth = 1.2; ctx.strokeStyle = "rgb(255,211,92)";
  for (const [x, y, rx, ry, rot, q] of hits) {
    ctx.globalAlpha = Math.min(1, q * 1.8) * 0.85;
    ctx.beginPath(); ctx.ellipse(x, y, rx * 1.18, ry * 1.18, rot, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath();
  for (let k = 0; k < 4; k++) {
    const a = k * Math.PI / 2, c = Math.cos(a), s = Math.sin(a);
    ctx.moveTo(cx + c * (R - 7), cy + s * (R - 7)); ctx.lineTo(cx + c * (R + 5), cy + s * (R + 5));
  }
  ctx.stroke();
  ctx.setLineDash([2, 6]); ctx.lineDashOffset = -t * 0.012;
  ctx.strokeStyle = "rgba(140,210,255,.45)";
  ctx.beginPath(); ctx.arc(cx, cy, R * 1.22, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);
  const label = `${hits.length} nuclei`;
  ctx.font = "600 11px 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif";
  const lw = ctx.measureText(label).width;
  const ax = cx + R * 0.87, ay = cy - R * 0.87;
  let lx = ax + 14;
  if (lx + lw > w - 10) lx = cx - R * 0.87 - 14 - lw;
  const ly = Math.max(18, ay - 6);
  ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(lx > cx ? lx - 4 : lx + lw + 4, ly - 4); ctx.stroke();
  ctx.fillStyle = "rgba(235,246,255,.85)"; ctx.fillText(label, lx, ly);
}

function LivingMicroscope() {
  const ptr = useRef<Ptr>({ tx: 0, ty: 0, x: 0, y: 0, last: 0 });
  const scene = useRef<HeroScene | null>(null);
  const { canvasRef } = useCanvasLoop((ctx, f) => {
    let sc = scene.current;
    if (!sc || sc.w !== f.w || sc.h !== f.h) {
      sc = scene.current = { w: f.w, h: f.h, nucs: buildHero(f.w, f.h), sprites: sc?.sprites ?? makeSprites(), soft: sc?.soft ?? makeSoft(), lastDraw: 0 };
    }
    // ~30 fps is plenty for slow organic motion and halves the CPU cost
    if (!f.reduce && !f.resized && f.t - sc.lastDraw < 30) return true;
    sc.lastDraw = f.t;
    drawHero(ctx, f, sc, ptr.current);
    return true;
  });
  function onMove(e: React.PointerEvent<HTMLDivElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    const p = ptr.current;
    p.tx = ((e.clientX - r.left) / r.width - 0.5) * 2;
    p.ty = ((e.clientY - r.top) / r.height - 0.5) * 2;
    p.last = performance.now();
  }
  return <div className="home-stage" onPointerMove={onMove} onPointerLeave={() => { ptr.current.last = 0; }}>
    <canvas ref={canvasRef} className="home-canvas" role="img" aria-label="Animated illustration of glowing blue DAPI-stained nuclei packed in a single layer, with a scanning ring that outlines the nuclei it finds" />
    <div className="home-stage-vignette" aria-hidden />
    <span className="home-stage-tag" aria-hidden><i />DAPI · nuclei</span>
    <span className="home-stage-label">Illustration</span>
  </div>;
}

// ================================================================== damage explorer (procedural cell field)
type Params = { loss: number; enlarge: number; pleo: number; pyk: number; frag: number; irr: number; fade: number };
type PKey = keyof Params;
// Roughly the per-grade damage strengths used to build the synthetic benchmark (illustrative, not measured data).
const LEVELS: Params[] = [
  { loss: 0, enlarge: 1, pleo: 0, pyk: 0, frag: 0, irr: 0, fade: 0 },
  { loss: 0.12, enlarge: 1.1, pleo: 0.09, pyk: 0.045, frag: 0.04, irr: 0.08, fade: 0.02 },
  { loss: 0.3, enlarge: 1.24, pleo: 0.18, pyk: 0.14, frag: 0.08, irr: 0.15, fade: 0.06 },
  { loss: 0.56, enlarge: 1.45, pleo: 0.29, pyk: 0.22, frag: 0.17, irr: 0.26, fade: 0.1 },
];
function paramsAt(s: number): Params {
  const c = Math.max(0, Math.min(3, s)), i = Math.min(2, Math.floor(c)), f = c - i;
  const a = LEVELS[i], b = LEVELS[i + 1];
  const o = { ...a };
  (Object.keys(a) as PKey[]).forEach((k) => { o[k] = a[k] + (b[k] - a[k]) * f; });
  return o;
}

type Cell = {
  x: number; y: number; r: number; asp: number; rot: number; b: number; g: number; q: number; u: number; ui: number;
  wob: [number, number, number]; specks: { x: number; y: number; r: number; dark: boolean }[]; frags: { x: number; y: number; s: number }[]; nbr: number[];
};
function buildField(seed: number): Cell[] {
  const r = rng(seed);
  const d = 0.074;
  const cells: Cell[] = [];
  for (let row = 0, y = -0.03; y < 1.04; row++, y += d * 0.866) {
    for (let x = -0.03 + (row % 2) * d / 2; x < 1.04; x += d) {
      cells.push({
        x: x + (r() - 0.5) * d * 0.3, y: y + (r() - 0.5) * d * 0.3, r: d * (0.25 + r() * 0.06), asp: 0.74 + r() * 0.24, rot: r() * Math.PI,
        b: 0.72 + r() * 0.3, g: gauss(r), q: 0, u: r(), ui: r(), wob: [r() * 6.283, r() * 6.283, r() * 6.283],
        specks: Array.from({ length: 3 + Math.floor(r() * 3) }, () => { const a = r() * 6.283, rr = Math.sqrt(r()) * 0.55; return { x: Math.cos(a) * rr, y: Math.sin(a) * rr, r: 0.1 + r() * 0.1, dark: r() < 0.55 }; }),
        frags: Array.from({ length: 4 + Math.floor(r() * 3) }, () => { const a = r() * 6.283, rr = 0.25 + r() * 0.9; return { x: Math.cos(a) * rr, y: Math.sin(a) * rr, s: 0.2 + r() * 0.16 }; }),
        nbr: [],
      });
    }
  }
  // clustered loss: cells nearest a few random "injury" centres die first
  const centres = Array.from({ length: 4 }, () => [0.15 + r() * 0.7, 0.15 + r() * 0.7]);
  const raw = cells.map((c) => Math.min(...centres.map(([cx, cy]) => Math.hypot(c.x - cx, c.y - cy))) * 0.8 + r() * 0.09);
  raw.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).forEach(([, i], k) => { cells[i].q = k / (cells.length - 1); });
  for (let i = 0; i < cells.length; i++) {
    for (let j = i + 1; j < cells.length; j++) {
      if (Math.hypot(cells[i].x - cells[j].x, cells[i].y - cells[j].y) < d * 1.6) { cells[i].nbr.push(j); cells[j].nbr.push(i); }
    }
  }
  return cells;
}

function renderField(ctx: CanvasRenderingContext2D, w: number, h: number, dpr: number, cells: Cell[], s: number) {
  const P = paramsAt(s);
  ctx.globalCompositeOperation = "source-over"; ctx.globalAlpha = 1;
  ctx.fillStyle = "#04060c"; ctx.fillRect(0, 0, w, h);
  const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 0, w * 0.5, h * 0.5, Math.max(w, h) * 0.7);
  bg.addColorStop(0, "rgba(22,44,96,.45)"); bg.addColorStop(1, "rgba(4,6,12,0)");
  ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

  const S = Math.max(w, h), ox = (w - S) / 2, oy = (h - S) / 2;
  const grad = ctx.createRadialGradient(-0.15, -0.18, 0, 0, 0, 1);
  grad.addColorStop(0, "rgba(232,248,255,1)"); grad.addColorStop(0.45, "rgba(125,214,255,.95)");
  grad.addColorStop(0.8, "rgba(48,142,232,.75)"); grad.addColorStop(1, "rgba(25,80,200,0)");
  const n = cells.length;
  const alive = new Float32Array(n);
  for (let i = 0; i < n; i++) alive[i] = clamp01((cells[i].q - P.loss) / 0.03 + 1);
  const fadeMul = 1 - P.fade * 2.6, eg = P.enlarge - 1;

  for (let i = 0; i < n; i++) {
    const al = alive[i];
    if (al < 0.01) continue;
    const c = cells[i];
    let gap = 0, vx = 0, vy = 0;
    for (const j of c.nbr) { const dd = 1 - alive[j]; gap += dd; vx += dd * (cells[j].x - c.x); vy += dd * (cells[j].y - c.y); }
    const nn = c.nbr.length || 1;
    gap /= nn;
    // survivors slide toward and stretch into the gaps
    const slide = Math.min(1, eg * 3) * 0.5 / nn;
    const pykF = clamp01((P.pyk - c.u) / 0.015);
    const fragF = clamp01((P.frag - (1 - c.u)) / 0.015);
    const irrF = clamp01((P.irr - c.ui) / 0.02);
    const scale = (1 + eg * (0.35 + 1.6 * gap)) * Math.exp(c.g * P.pleo * 1.5) * (1 - 0.45 * pykF);
    const rx = c.r * S * scale, ry = rx * (c.asp + (1 - c.asp) * pykF);
    const x = ox + (c.x + vx * slide) * S, y = oy + (c.y + vy * slide) * S;
    const coreA = c.b * fadeMul * al * (1 + 0.5 * pykF) * (1 - fragF);

    if (coreA > 0.01) {
      setT(ctx, dpr, x, y, c.rot, rx * 1.9, ry * 1.9);
      ctx.globalCompositeOperation = "lighter"; ctx.globalAlpha = Math.min(1, 0.14 * coreA); ctx.fillStyle = grad;
      ctx.beginPath(); ctx.arc(0, 0, 1, 0, Math.PI * 2); ctx.fill();
      setT(ctx, dpr, x, y, c.rot, rx, ry);
      ctx.globalCompositeOperation = "source-over"; ctx.globalAlpha = Math.min(1, coreA);
      ctx.beginPath();
      if (irrF > 0.01) {
        const amp = 0.32 * irrF;
        for (let k = 0; k <= 20; k++) {
          const a = (k / 20) * Math.PI * 2;
          const rr = 1 + amp * (0.55 * Math.sin(2 * a + c.wob[0]) + 0.3 * Math.sin(3 * a + c.wob[1]) + 0.2 * Math.sin(5 * a + c.wob[2]));
          if (k) ctx.lineTo(Math.cos(a) * rr, Math.sin(a) * rr); else ctx.moveTo(Math.cos(a) * rr, Math.sin(a) * rr);
        }
        ctx.closePath();
      } else ctx.arc(0, 0, 1, 0, Math.PI * 2);
      ctx.fill();
      if (pykF > 0.01) {
        ctx.globalAlpha = Math.min(1, 0.8 * pykF * al * fadeMul); ctx.fillStyle = "#f2fdff";
        ctx.beginPath(); ctx.arc(0, 0, 0.5, 0, Math.PI * 2); ctx.fill();
      } else {
        ctx.globalAlpha = Math.min(1, coreA);
        for (const sp of c.specks) {
          ctx.fillStyle = sp.dark ? "rgba(4,22,60,.32)" : "rgba(255,255,255,.38)";
          ctx.beginPath(); ctx.arc(sp.x, sp.y, sp.r, 0, Math.PI * 2); ctx.fill();
        }
      }
    }
    if (fragF > 0.01) {
      ctx.globalCompositeOperation = "lighter"; ctx.fillStyle = grad;
      ctx.globalAlpha = Math.min(1, fragF * al * fadeMul * 1.1);
      const base = c.r * S;
      for (const fr of c.frags) {
        setT(ctx, dpr, x + fr.x * base * 1.25 * fragF, y + fr.y * base * 1.25 * fragF, 0, fr.s * base, fr.s * base);
        ctx.beginPath(); ctx.arc(0, 0, 1, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.globalCompositeOperation = "source-over"; ctx.globalAlpha = 1;
}

const SIGNS: { k: PKey; name: string; tech?: string; text: string }[] = [
  { k: "loss", name: "Clustered cell loss", text: "Cells drop out in patches, leaving dark gaps." },
  { k: "enlarge", name: "Neighbours enlarge", text: "Nearby cells stretch to cover the gaps." },
  { k: "pleo", name: "Size variety", tech: "pleomorphism", text: "Nuclei stop looking alike — some big, some small." },
  { k: "pyk", name: "Shrunken, bright nuclei", tech: "pyknosis", text: "Dying cells condense into small, very bright dots." },
  { k: "frag", name: "Broken-up nuclei", tech: "karyorrhexis", text: "A nucleus falls apart into a cluster of tiny fragments." },
  { k: "irr", name: "Irregular outlines", text: "Smooth ovals turn bumpy and misshapen." },
  { k: "fade", name: "Fading stain", text: "The blue DAPI glow grows dimmer overall." },
];
const GRADE_SUMMARY: Record<Grade, string> = {
  Control: "An even, tightly packed layer — no damage signs.",
  Mild: "A few small gaps; the first signs appear.",
  Moderate: "Clear patches of loss and uneven, condensed nuclei.",
  Severe: "Large bare areas, fragments and a fading stain.",
};
function signLevel(P: Params, k: PKey) {
  const max = LEVELS[3];
  return k === "enlarge" ? (P.enlarge - 1) / (max.enlarge - 1) : P[k] / max[k];
}

function DamageExplorer() {
  const cells = useMemo(() => buildField(1209), []);
  const [level, setLevel] = useState(0);
  const anim = useRef({ cur: 0, target: 0, last: 0 });
  const { canvasRef, kick } = useCanvasLoop((ctx, f) => {
    const a = anim.current;
    const dt = a.last ? Math.min(0.05, (f.t - a.last) / 1000) : 1 / 60;
    a.last = f.t;
    if (f.reduce) a.cur = a.target; else a.cur += (a.target - a.cur) * (1 - Math.exp(-dt * 6));
    if (Math.abs(a.target - a.cur) < 0.002) a.cur = a.target;
    renderField(ctx, f.w, f.h, f.dpr, cells, a.cur);
    const more = a.cur !== a.target;
    if (!more) a.last = 0;
    return more;
  });
  const go = (v: number) => { const c = Math.max(0, Math.min(3, v)); setLevel(c); anim.current.target = c; kick(); };
  const gi = Math.round(level);
  const grade = SEVERITY[gi];
  const P = paramsAt(level);
  function onKey(e: React.KeyboardEvent<HTMLInputElement>) {
    const map: Record<string, number> = { ArrowRight: Math.floor(level + 0.001) + 1, ArrowUp: Math.floor(level + 0.001) + 1, ArrowLeft: Math.ceil(level - 0.001) - 1, ArrowDown: Math.ceil(level - 0.001) - 1, Home: 0, End: 3 };
    if (e.key in map) { e.preventDefault(); go(map[e.key]); }
  }
  return <div className="home-explorer" style={{ "--g": SEV_VAR[grade] } as CSSProperties}>
    <figure className="home-field-wrap">
      <div className="home-field">
        <canvas ref={canvasRef} className="home-canvas" role="img" aria-label={`Illustrated endothelial cell field showing ${grade} damage`} />
        <div className="home-stage-vignette soft" aria-hidden />
        <span className="home-field-chip"><i />{grade}</span>
      </div>
      <figcaption className="home-caption">Illustration of the damage signs the AI was trained to recognise — not patient data.</figcaption>
    </figure>
    <div className="home-panel">
      <div className="home-panel-top">
        <span className="home-kicker">Damage level</span>
        <div className="home-grade-name" aria-live="polite">{grade}</div>
        <p className="home-grade-sum">{GRADE_SUMMARY[grade]}</p>
      </div>
      <div className="home-slider">
        <input type="range" className="home-range" min={0} max={3} step={0.01} value={level} aria-label="Damage level" aria-valuetext={grade}
          onChange={(e) => go(Number(e.target.value))} onPointerUp={(e) => go(Math.round(Number(e.currentTarget.value)))} onKeyDown={onKey} />
        <div className="home-range-labels">
          {SEVERITY.map((s, i) => <button key={s} type="button" className={`home-range-label${gi === i ? " on" : ""}`} aria-pressed={gi === i}
            style={{ left: `${(i / 3) * 100}%`, "--c": SEV_VAR[s] } as CSSProperties} onClick={() => go(i)}>{s}</button>)}
        </div>
      </div>
      <ul className="home-signs" aria-label="Damage signs">
        {SIGNS.map((s) => {
          const v = clamp01(signLevel(P, s.k));
          const on = v > 0.06;
          return <li key={s.k} className={`home-sign${on ? " on" : ""}`}>
            <span className="home-sign-dot" aria-hidden />
            <span className="home-sign-name">{s.name}{s.tech && <small> · {s.tech}</small>}<span className="home-sr">{on ? " (present)" : " (absent)"}</span></span>
            <span className="home-sign-meter" aria-hidden><i style={{ width: `${Math.round(v * 100)}%` }} /></span>
            <span className="home-sign-text">{s.text}</span>
          </li>;
        })}
      </ul>
    </div>
  </div>;
}

// ================================================================== sections
function SecHead({ eyebrow, title, children }: { eyebrow: string; title: ReactNode; children?: ReactNode }) {
  return <Reveal className="home-sec-head">
    <span className="eyebrow">{eyebrow}</span>
    <h2 className="home-h2">{title}</h2>
    {children && <p>{children}</p>}
  </Reveal>;
}

function Svg({ children, size = 26 }: { children: ReactNode; size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden>{children}</svg>;
}

function Hero() {
  const { user, can } = useAuth();
  return <section className="home-hero">
    <div className="home-hero-copy">
      <span className="eyebrow home-rise" style={{ "--d": "0ms" } as CSSProperties}>Corneal endothelium · DAPI nuclei</span>
      <h1 className="home-title home-rise" style={{ "--d": "80ms" } as CSSProperties}>See corneal cell damage <em>at a glance.</em></h1>
      <p className="home-lede home-rise" style={{ "--d": "160ms" } as CSSProperties}>
        Our AI grades a DAPI micrograph as Control, Mild, Moderate or Severe — and shows you the nuclear evidence behind the grade.
      </p>
      <div className="home-cta home-rise" style={{ "--d": "240ms" } as CSSProperties}>
        <Link to="/analyze" className="btn btn-primary btn-lg">Analyze an image <span aria-hidden>→</span></Link>
        <Link to="/accuracy" className="btn btn-ghost btn-lg">How accurate is it?</Link>
      </div>
      <p className="home-hero-meta home-rise" style={{ "--d": "320ms" } as CSSProperties}>
        Research use · not a diagnosis
        {user && !can("operator") && <><br />Grading needs an operator account — you can still explore everything below.</>}
      </p>
    </div>
    <div className="home-hero-visual home-rise" style={{ "--d": "120ms" } as CSSProperties}>
      <Tilt max={5} className="home-tilt">
        <LivingMicroscope />
        <div className="home-float" aria-hidden>
          <span className="home-float-title">Four grades</span>
          <span className="home-float-dots">{SEVERITY.map((s) => <span key={s}><i style={{ background: SEV_VAR[s] }} />{s}</span>)}</span>
        </div>
      </Tilt>
    </div>
  </section>;
}

function StatsStrip() {
  const model = useAsync(() => api.nucSeverityAiModel(), []);
  const m = model.data?.available ? model.data.manifest : undefined;
  if (model.error || !m) return null;
  const cv = m.cv_results;
  const f1 = cv?.fold_mean?.macro_f1?.[0], qwk = cv?.fold_mean?.qwk?.[0];
  const rc = m.real_image_check;
  const realN = (rc?.real_pred_counts || []).reduce((a, b) => a + b, 0);
  const stats: { value: number; fmt: (v: number) => string; label: string; hint: string }[] = [];
  if (typeof f1 === "number") stats.push({ value: f1, fmt: (v) => v.toFixed(3), label: "Macro-F1", hint: "averaged across the four grades" });
  if (typeof qwk === "number") stats.push({ value: qwk, fmt: (v) => v.toFixed(3), label: "Quadratic weighted κ", hint: "agreement that respects grade order" });
  if (rc && typeof rc.real_control_rate === "number") stats.push({ value: rc.real_control_rate * 100, fmt: (v) => `${Math.round(v)}%`, label: "Real micrographs called Control",
    hint: realN ? `${rc.real_pred_counts[0]} of ${realN} untouched real images` : "untouched real images" });
  if (typeof m.training_images === "number") stats.push({ value: m.training_images, fmt: (v) => Math.round(v).toLocaleString(), label: "Training images",
    hint: m.training_parents ? `built from ${m.training_parents} real micrographs` : "synthetic damage benchmark" });
  if (!stats.length) return null;
  return <Reveal as="section" className="home-stats-wrap" style={{ "--n": stats.length } as CSSProperties}>
    <div className="home-stats">
      {stats.map((s) => <div key={s.label} className="home-stat">
        <div className="home-stat-value"><CountUp value={s.value} format={s.fmt} duration={1400} /></div>
        <div className="home-stat-label">{s.label}</div>
        <div className="home-stat-hint">{s.hint}</div>
      </div>)}
    </div>
    <p className="home-footnote">Grouped cross-validation on a synthetic damage benchmark built from real micrographs · research use</p>
  </Reveal>;
}

const STEPS: { title: string; text: string; icon: ReactNode }[] = [
  { title: "Upload a DAPI micrograph", text: "One image or a whole batch, straight from the microscope.",
    icon: <Svg><path d="M12 15V4m0 0-4 4m4-4 4 4" /><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></Svg> },
  { title: "The AI finds every nucleus", text: "It outlines each nucleus and reads the pattern they make together.",
    icon: <Svg><circle cx="12" cy="12" r="10" strokeDasharray="2 3" /><circle cx="9" cy="9.5" r="2.4" /><circle cx="15.2" cy="8.6" r="1.8" /><circle cx="14" cy="15" r="2.4" /><circle cx="8.4" cy="15.4" r="1.6" /></Svg> },
  { title: "You get a grade — and the why", text: "A grade, its confidence, and the measurements behind it.",
    icon: <Svg><path d="M3 20h18" /><rect x="5" y="11" width="3" height="9" rx="1" /><rect x="10.5" y="6" width="3" height="14" rx="1" /><rect x="16" y="14" width="3" height="6" rx="1" /></Svg> },
];

function HowItWorks() {
  return <section className="home-section">
    <SecHead eyebrow="How it works" title="Three steps, no expertise needed." />
    <ol className="home-steps">
      {STEPS.map((s, i) => <Reveal as="li" key={s.title} delay={i * 120} className="home-step-wrap">
        <div className="home-step">
          <span className="home-step-num" aria-hidden>{String(i + 1).padStart(2, "0")}</span>
          <span className="home-step-icon">{s.icon}</span>
          <h3>{s.title}</h3>
          <p>{s.text}</p>
        </div>
      </Reveal>)}
    </ol>
  </section>;
}

function ExplorerSection() {
  return <section className="home-section">
    <SecHead eyebrow="Damage explorer" title="Slide to see what damage looks like.">
      Drag from Control to Severe and watch the signs the AI learned to spot appear one by one.
    </SecHead>
    <Reveal><DamageExplorer /></Reveal>
  </section>;
}

type DemoItem = { index: number; file: string; name: string; kind: string; expected: string };
const GRADE_NOTE: Record<Grade, string> = {
  Control: "Even, tightly packed nuclei.",
  Mild: "First small gaps and enlarging neighbours.",
  Moderate: "Clustered gaps and uneven, condensed nuclei.",
  Severe: "Large bare patches, fragments, fading stain.",
};

const PREFERRED_PARENTS = ["Nuc_H7_MET7_63X_2", "Nuc_H7_40X_1"];
const prefRank = (p: string) => { const i = PREFERRED_PARENTS.indexOf(p); return i < 0 ? PREFERRED_PARENTS.length : i; };

function GradeExamples() {
  const demo = useAsync(() => api.nucSeverityAiDemo(), []);
  const [enhance, setEnhance] = useMicroEnhance();
  const [broken, setBroken] = useState<Record<number, boolean>>({});
  const picks = useMemo(() => {
    const items = ((demo.data || []) as DemoItem[]).filter((d) => !d.kind.toLowerCase().startsWith("real") && (SEVERITY as readonly string[]).includes(d.expected));
    const byParent = new Map<string, Partial<Record<string, DemoItem>>>();
    for (const d of items) {
      const p = d.name.split("__")[0];
      const g = byParent.get(p) || {};
      if (!g[d.expected]) g[d.expected] = d;
      byParent.set(p, g);
    }
    // prefer the brightest, fully covered held-out micrographs; otherwise any parent that has all four grades
    const full = [...byParent.entries()].filter(([, g]) => SEVERITY.every((s) => g[s]));
    full.sort(([a], [b]) => prefRank(a) - prefRank(b));
    if (full.length) return SEVERITY.map((s) => full[0][1][s]!);
    return SEVERITY.map((s) => items.find((d) => d.expected === s)).filter((d): d is DemoItem => Boolean(d));
  }, [demo.data]);
  if (demo.error || !picks.length) return null;
  if (picks.every((d) => broken[d.index])) return null;
  const sameParent = new Set(picks.map((d) => d.name.split("__")[0])).size === 1;
  return <section className="home-section">
    <SecHead eyebrow="Real benchmark images" title="What each grade looks like.">
      {sameParent ? "One real micrograph the model never saw, rendered at each damage level." : "Held-out benchmark images the model never saw, one per grade."} Click to enlarge.
    </SecHead>
    <MicroScope enhance={enhance}>
      <div className="home-grades">
        {picks.map((d, i) => {
          const g = d.expected as Grade;
          return <Reveal key={d.index} delay={i * 90} className="home-grade-wrap"><div className="home-grade" style={{ "--g": SEV_VAR[g] } as CSSProperties}>
            <div className="micro-mat home-grade-mat">
              {broken[d.index]
                ? <div className="home-grade-missing">Image unavailable</div>
                : <img src={api.nucSeverityAiDemoUrl(d.index)} loading="lazy" data-zoom data-caption={`${g} · synthetic benchmark example derived from a real DAPI micrograph (${d.name})`}
                    alt={`${g} example: synthetic benchmark image derived from a real DAPI micrograph`} onError={() => setBroken((b) => ({ ...b, [d.index]: true }))} />}
            </div>
            <div className="home-grade-body">
              <Pill tone={SEV_TONE[g]}>{g}</Pill>
              <p>{GRADE_NOTE[g]}</p>
            </div>
          </div></Reveal>;
        })}
      </div>
    </MicroScope>
    <div className="home-grades-foot">
      <span className="muted small">Synthetic damage built from a real micrograph · display brightness only</span>
      <EnhanceToggle on={enhance} onChange={setEnhance} />
    </div>
  </section>;
}

const FACTS: { title: string; text: string; icon: ReactNode }[] = [
  { title: "No blood vessels", text: "The cornea has no blood vessels — one reason it can stay so clear. It gets oxygen from the air and nutrients from the fluid inside the eye.",
    icon: <Svg size={22}><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z" /><circle cx="12" cy="12" r="3" /></Svg> },
  { title: "A single-cell pump", text: "The endothelium is one layer of cells on the back of the cornea. It pumps water out, which keeps the cornea transparent.",
    icon: <Svg size={22}><path d="M12 3 2 8l10 5 10-5-10-5z" /><path d="M2 16l10 5 10-5" /></Svg> },
  { title: "Cells that don't regrow", text: "Adult human endothelial cells barely divide. When some are lost, neighbours spread out to cover the gap — so gaps and enlarged cells signal damage.",
    icon: <Svg size={22}><circle cx="8" cy="12" r="4" /><path d="M14 12h7m-3-3 3 3-3 3" /></Svg> },
  { title: "Thousands per mm²", text: "A healthy adult cornea has roughly 2,000–3,000 endothelial cells in every square millimetre.",
    icon: <Svg size={22}>{[6, 12, 18].map((x) => [6, 12, 18].map((y) => <circle key={`${x}-${y}`} cx={x} cy={y} r="1.8" />))}</Svg> },
  { title: "Why nuclei glow blue", text: "DAPI is a fluorescent dye that binds to DNA. Under ultraviolet light it glows blue, so every nucleus lights up.",
    icon: <Svg size={22}><circle cx="12" cy="12" r="4" /><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9 7 7M17 17l2.1 2.1M4.9 19.1 7 17M17 7l2.1-2.1" /></Svg> },
  { title: "Kept cold for transplant", text: "Donor corneas wait in eye banks before transplant, often cold-stored at 2–8 °C.",
    icon: <Svg size={22}><path d="M12 2v20M3.3 7l17.4 10M3.3 17 20.7 7" /><path d="m9 4 3 2 3-2M9 20l3-2 3 2" /></Svg> },
];

function Facts() {
  return <section className="home-section">
    <SecHead eyebrow="Did you know?" title="A tiny layer with a big job." />
    <div className="home-facts">
      {FACTS.map((f, i) => <Reveal key={f.title} delay={(i % 3) * 100} className="home-fact-wrap">
        <div className="home-fact">
          <span className="home-fact-icon">{f.icon}</span>
          <h3>{f.title}</h3>
          <p>{f.text}</p>
        </div>
      </Reveal>)}
    </div>
  </section>;
}

function ClosingCta() {
  return <Reveal as="section" className="home-cta-band">
    <span className="home-orb o1" aria-hidden /><span className="home-orb o2" aria-hidden /><span className="home-orb o3" aria-hidden />
    <h2 className="home-h2">Ready to try it?</h2>
    <p>Upload a DAPI micrograph and see its grade, with the evidence behind it.</p>
    <Link to="/analyze" className="btn btn-primary btn-lg">Analyze an image <span aria-hidden>→</span></Link>
    <Link to="/dataset" className="home-quiet-link">Explore the dataset <span aria-hidden>→</span></Link>
  </Reveal>;
}

export default function HomePage() {
  return <div className="home">
    <Hero />
    <StatsStrip />
    <HowItWorks />
    <ExplorerSection />
    <GradeExamples />
    <Facts />
    <ClosingCta />
  </div>;
}
