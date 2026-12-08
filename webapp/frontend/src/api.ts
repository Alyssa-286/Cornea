import type {
  Alert, AlertDetail, Annotation, AuditEntry, Dashboard, Health, Item, ModelStatus, Notification, PredictionBatch,
  Readiness, Reading, Results, Sample, SevImage, Settings, SeverityGate, SystemInfo, Unit, User,
  NucAnnotation, NucAugmentation, NucBatch, NucProvisionalBatch, NucAiBatch, NucAiModel, NucDuplicate, NucImage, NucModelStatus, NucOverview, NucPipeline, NucReadiness, NucResults,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

/** Session cookie (HttpOnly, SameSite=Strict) + X-CS-Request header on every call (CSRF guard). */
async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "X-CS-Request": "1" };
  let payload: BodyInit | undefined;
  if (body instanceof FormData) payload = body;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { method, headers, body: payload, credentials: "same-origin" });
  } catch {
    throw new ApiError(0, "Cannot reach the CorneaScope server. Check that it is running and the network is available.");
  }
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j?.detail) message = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* not JSON */ }
    if (res.status === 401) window.dispatchEvent(new Event("cs:unauthorized"));
    throw new ApiError(res.status, message);
  }
  const type = res.headers.get("content-type") || "";
  return (type.includes("application/json") ? res.json() : res.text()) as Promise<T>;
}

const get = <T,>(p: string) => request<T>("GET", p);
const post = <T,>(p: string, b?: unknown) => request<T>("POST", p, b ?? {});
const patch = <T,>(p: string, b: unknown) => request<T>("PATCH", p, b);
const put = <T,>(p: string, b: unknown) => request<T>("PUT", p, b);
const del = <T,>(p: string) => request<T>("DELETE", p);
const qs = (params: Record<string, string | number | boolean | undefined | null>) => {
  const s = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => { if (v !== undefined && v !== null && v !== "") s.set(k, String(v)); });
  const out = s.toString();
  return out ? `?${out}` : "";
};

export type AlertAction = "acknowledge" | "assign" | "investigate" | "resolve" | "note";
export type UnitInput = Partial<Omit<Unit, "door_monitoring" | "active">> & { door_monitoring?: boolean; active?: boolean };

export const api = {
  health: () => get<Health>("/health"),
  me: () => get<User>("/auth/me"),
  login: (username: string, password: string) => post<User>("/auth/login", { username, password }),
  logout: () => post<{ ok: boolean }>("/auth/logout"),

  dashboard: () => get<Dashboard>("/dashboard"),

  units: () => get<Unit[]>("/units"),
  unit: (id: number) => get<Unit>(`/units/${id}`),
  createUnit: (u: UnitInput) => post<Unit>("/units", u),
  updateUnit: (id: number, u: UnitInput) => patch<Unit>(`/units/${id}`, u),
  readings: (id: number, hours = 24) => get<Reading[]>(`/units/${id}/readings${qs({ hours })}`),
  addReading: (id: number, r: { temperature_c?: number | null; recorded_utc?: string; sensor_status?: "ok" | "error"; error_code?: string; door_open?: boolean | null; note?: string }) =>
    post<{ reading: Reading; alert_actions: [string, string][]; limits_configured: boolean }>(`/units/${id}/readings`, r),
  importCsv: (id: number, file: File) => { const f = new FormData(); f.append("file", file); return post<{ batch: string; accepted: number; rejected: { line: number; error: string }[] }>(`/units/${id}/readings/import`, f); },
  unitAlerts: (id: number) => get<Alert[]>(`/units/${id}/alerts`),
  rotateSensorKey: (id: number) => post<{ sensor_key: string; note: string }>(`/units/${id}/sensor-key`),

  inventory: (p: { q?: string; category?: string; status?: string; unit_id?: number | "" }) => get<Item[]>(`/inventory${qs(p)}`),
  inventoryExportUrl: (p: { q?: string; category?: string; status?: string; unit_id?: number | "" }) => `/api/inventory/export.csv${qs(p)}`,
  item: (id: number) => get<Item & { history: AuditEntry[]; alerts: Alert[] }>(`/inventory/${id}`),
  createItem: (i: Partial<Item>) => post<Item>("/inventory", i),
  updateItem: (id: number, i: Partial<Item>) => patch<Item>(`/inventory/${id}`, i),

  alerts: (status: "active" | "resolved" | "all") => get<Alert[]>(`/alerts${qs({ status })}`),
  alert: (id: number) => get<AlertDetail>(`/alerts/${id}`),
  alertAction: (id: number, action: AlertAction, note = "", assignee = "") => post<Alert>(`/alerts/${id}/action`, { action, note, assignee }),
  alertFeed: (after_id: number) => get<{ latest_id: number; new: Pick<Alert, "id" | "severity" | "title" | "message" | "is_demo">[]; active: number; browser_enabled: boolean }>(`/alerts/feed${qs({ after_id })}`),
  notifications: () => get<Notification[]>("/notifications"),
  retryNotification: (id: number) => post<{ ok: boolean }>(`/notifications/${id}/retry`),

  demoSeed: () => post<{ units: number; items: number }>("/demo/seed"),
  demoReset: () => post<Record<string, number>>("/demo/reset"),
  demoScenario: (unit_id: number, scenario: string) => post<{ alert_actions: [string, string][] }>("/demo/scenario", { unit_id, scenario }),

  aiStatus: () => get<ModelStatus>("/ai/status"),
  aiLoad: () => post<ModelStatus>("/ai/load"),
  aiSamples: () => get<Sample[]>("/ai/samples"),
  aiSampleUrl: (name: string) => `/api/ai/samples/${encodeURIComponent(name)}/image`,
  aiPredict: (files: File[]) => { const f = new FormData(); files.forEach((x) => f.append("files", x, (x as File & { webkitRelativePath?: string }).webkitRelativePath || x.name)); return post<PredictionBatch>("/ai/predict", f); },
  aiPredictFolder: (folder: string) => post<PredictionBatch>("/ai/predict-folder", { folder }),
  aiPredictSamples: (names: string[]) => post<PredictionBatch>("/ai/predict-samples", { names }),

  results: () => get<Results>("/results"),
  resultFileUrl: (name: string) => `/api/results/files/${encodeURIComponent(name)}`,

  severityGate: () => get<SeverityGate>("/severity/model"),
  severityImages: (p: { marker?: string; source?: string; q?: string }) => get<SevImage[]>(`/severity/images${qs(p)}`),
  severityThumbUrl: (ref: string, size = 320) => `/api/severity/images/${encodeURIComponent(ref)}/thumb?size=${size}`,
  annotations: (marker = "") => get<Annotation[]>(`/severity/annotations${qs({ marker })}`),
  createAnnotation: (a: Partial<Annotation>) => post<Annotation>("/severity/annotations", a),
  updateAnnotation: (id: number, a: Partial<Annotation>) => patch<Annotation>(`/severity/annotations/${id}`, a),
  deleteAnnotation: (id: number) => del<{ ok: boolean }>(`/severity/annotations/${id}`),
  readiness: (marker: string) => get<Readiness>(`/severity/readiness${qs({ marker })}`),
  severityExportUrl: (marker: string) => `/api/severity/export.csv${qs({ marker })}`,

  nucOverview: () => get<NucOverview>("/nucleus/overview"),
  nucImages: (p: { scope?: string; condition?: string; q?: string }) => get<NucImage[]>(`/nucleus/images${qs(p)}`),
  nucDuplicates: () => get<NucDuplicate[]>("/nucleus/duplicates"),
  nucThumbUrl: (id: string, size = 320) => `/api/nucleus/images/${encodeURIComponent(id)}/thumb?size=${size}`,
  nucPreprocessUrl: (id: string) => `/api/nucleus/images/${encodeURIComponent(id)}/preprocessing.png`,
  nucAugmentation: () => get<NucAugmentation>("/nucleus/augmentation"),
  nucAugThumbUrl: (index: number, size = 240) => `/api/nucleus/augmentation/${index}/thumb?size=${size}`,
  nucResults: () => get<NucResults>("/nucleus/results"),
  nucFileUrl: (name: string) => `/api/nucleus/files/${encodeURIComponent(name)}`,
  nucModel: () => get<NucModelStatus>("/nucleus/model"),
  nucPredict: (files: File[]) => { const f = new FormData(); files.forEach((x) => f.append("files", x, x.name)); return post<NucBatch>("/nucleus/predict", f); },
  nucPredictDataset: (image_ids: string[]) => post<NucBatch>("/nucleus/predict-dataset", { image_ids }),
  nucAnnotations: () => get<NucAnnotation[]>("/nucleus/annotations"),
  nucAnnotate: (a: { image_id: string; severity_label: string; confidence?: string; specimen_id?: string; notes?: string }) => post<NucAnnotation>("/nucleus/annotations", a),
  nucDeleteAnnotation: (id: string) => del<{ ok: boolean }>(`/nucleus/annotations/${encodeURIComponent(id)}`),
  nucReadiness: () => get<NucReadiness>("/nucleus/readiness"),
  nucPipeline: () => get<NucPipeline>("/nucleus/pipeline"),
  nucReportUrl: "/api/nucleus/report.md",
  nucSeverityProvisional: (files: File[], pixelSizeUm?: number) => { const f = new FormData(); files.forEach((x) => f.append("files", x, x.name)); return post<NucProvisionalBatch>(`/nucleus/severity/provisional${pixelSizeUm ? `?pixel_size_um=${pixelSizeUm}` : ""}`, f); },
  nucSeverityAiModel: () => get<NucAiModel>("/nucleus/severity/ai/model"),
  nucSeverityAiDemo: () => get<{ index: number; file: string; name: string; kind: string; expected: string }[]>("/nucleus/severity/ai/demo"),
  nucSeverityAiDemoUrl: (i: number) => `/api/nucleus/severity/ai/demo/${i}`,
  nucSeverityAi: (files: File[]) => { const f = new FormData(); files.forEach((x) => f.append("files", x, x.name)); return post<NucAiBatch>("/nucleus/severity/ai", f); },
  nucSeverityPredict: (files: File[]) => { const f = new FormData(); files.forEach((x) => f.append("files", x, x.name)); return post<NucBatch>("/nucleus/severity/predict", f); },
  nucLabelsExportUrl: "/api/nucleus/labels/export.csv",

  settings: () => get<Settings>("/settings"),
  saveSettings: <K extends keyof Settings>(section: K, value: Settings[K]) => put<Settings[K]>(`/settings/${section}`, value),
  audit: (p: { limit?: number; entity?: string; action?: string }) => get<AuditEntry[]>(`/audit${qs(p)}`),
  system: () => get<SystemInfo>("/system"),
};
