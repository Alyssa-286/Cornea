# CorneaScope — mobile cold-storage monitoring research MVP

> **RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE.**
> Do not use real patient data. Do not use it to make transplantation, safety or storage decisions.

CorneaScope is an installable web app (PWA) for a phone or a laptop. It has four parts:

1. **Cold-storage monitoring.** Storage units have limits that you configure. Readings come from manual entry, CSV import, a demo simulator or a sensor API.
2. **Cornea inventory.** Records use pseudonymous IDs and keep an audit history.
3. **Rule-based alerts.** Staff can acknowledge, assign, investigate and resolve them. Delivery goes to the in-app feed, browser notifications and optional e-mail.
4. **Research AI.**
   - Runs the **actual exported model**: frozen DINOv2-small + linear SVM, predicting the experimental source group `h7` / `hm7` / `m7`.
   - Shows the saved benchmark.
   - Provides an expert annotation workspace for four-class severity (Control / Mild / Moderate / Severe). That workspace is ungated only when a real severity model exists.

Everything lives in `webapp/`. The existing research code, results, models, images, `app/` (Streamlit dashboard) and `legacy/server_api_draft/` (an earlier unfinished API draft) were **not modified** (the repository was later reorganised: raw data now lives in `datasets/`).

```
webapp/
  backend/                FastAPI + SQLite  (package corneascope_server)
    requirements.txt      backend deps; model pins identical to the exported bundle
    .env.example          configuration template (copy to .env; .env is git-ignored)
    tests/                pytest suite (75 tests, includes real-model inference)
  frontend/               React 19 + TypeScript + Vite + Recharts PWA
    package.json
    public/manifest.webmanifest, public/sw.js, public/icons/
  scripts/setup_app.ps1   one-time setup (venv, deps, .env with random passwords, build)
  scripts/start_app.ps1   start (localhost by default, -Lan for the phone demo)
  docs/screenshots/       screenshots taken while verifying the app
  data/                   created at runtime: corneascope.db, uploads/, thumbs/, exports/ (git-ignored)
```

## Nucleus Analysis (added for the November 6 demo)

The sidebar's first research entry is **Nucleus Analysis** (`/nucleus`, backend `corneascope_server/nucleus.py`, routes `/api/nucleus/*`).
Ten tabs: overview, gallery, audit, augmentation, preprocessing, models, inference, annotation, report and readiness
(pipeline status: labels → HPC package → HPC outputs → exported severity model). The Report tab also downloads a generated
Markdown analysis report (`/api/nucleus/report.md`). Four-class severity predictions (`/api/nucleus/severity/predict`) are
served only when `exports/nucleus_final_export/model_manifest.json` declares `task_id: "severity"` with the ordered classes
`Control, Mild, Moderate, Severe`. Otherwise the endpoint returns 409.
- It loads only `exports/nucleus_final_export` (SHA-256-verified). The bundle code is imported as the separate package `cornea_nucleus`, so it
  cannot shadow the PAMR bundle's `cornea_ml`. Both models run side by side, and a test covers this.
- It predicts the **experimental condition** an image resembles (Control / Hypo / Hypo+Met / Met). It does not predict severity.
  `POST /api/nucleus/severity/predict` always returns 409 until expert labels exist.
- Nucleus severity annotations live in their own table (`nucleus_annotations`), are audited, and are exported to `webapp/data/exports/`.
  Nothing is written to `datasets/`.
- PAMR pages are unchanged in function and are labelled "PAMR pilot (separate)" in the navigation.
- After installing, add the Nucleus extras: `uv pip install --python .venv_app\Scripts\python.exe -r requirements-nucleus.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match`.

## 1. Install (Windows, once)

Prerequisites:
- `uv` (already on this machine). It is used only to create the project-local venv.
- Node.js ≥ 20 with npm (Node 24 is installed here).

Nothing is installed globally.

```powershell
powershell -ExecutionPolicy Bypass -File E:\cornea\webapp\scripts\setup_app.ps1
```

The script does four things:
- Creates `E:\cornea\.venv_app` (Python 3.12) and installs `webapp/backend/requirements.txt`. torch is CPU-only, and numpy/scikit-learn/torch/transformers have the same pins as the exported bundle, so the pickled model loads unchanged.
- Writes `webapp\backend\.env` with **random** passwords for `admin`, `operator` and `viewer`, and prints them once. There are no default passwords. The server refuses passwords shorter than 10 characters and known weak values.
- Runs `npm install` and `npm run build` in `webapp\frontend`.
- Leaves the SIT HPC configuration and the existing `.venv_ui` untouched.

To change passwords later, edit `webapp\backend\.env` and restart. Existing sessions for a changed account are revoked.

## 2. Start

```powershell
powershell -ExecutionPolicy Bypass -File E:\cornea\webapp\scripts\start_app.ps1
```

Open **http://127.0.0.1:8000** and sign in with a password from `webapp\backend\.env`.

- One process serves the API (`/api/...`; interactive docs at `/api/docs`) and the built PWA.
- The model loads in the background on CPU (about 20 s). The rest of the app works while it loads, or if the model is missing.
- No GPU is needed.

Equivalent manual command:

```powershell
E:\cornea\.venv_app\Scripts\python.exe -m uvicorn corneascope_server.main:create_app --factory --app-dir E:\cornea\webapp\backend --host 127.0.0.1 --port 8000
```

For frontend development with hot reload, run `npm run dev` in `webapp\frontend`. The Vite dev server listens on 127.0.0.1:5173 only and proxies `/api` to port 8000. Never expose the dev server.

## 3. Test

```powershell
cd E:\cornea\webapp\backend
E:\cornea\.venv_app\Scripts\python.exe -m pytest -q
cd E:\cornea\webapp\frontend
npm run typecheck
```

The tests cover:
- storage-unit creation and editing
- limit validation and temperature boundaries, including exact-boundary cases
- stale and never-reporting sensors (always UNKNOWN, never normal)
- alert creation, **deduplication**, escalation, **recovery**, re-trigger and auto-resolve
- acknowledge / assign / investigate / resolve
- excursion duration, sensor error, door open and disabled rules
- inventory deadlines (approaching → missed, closing recovers) and overdue reviews
- the append-only audit log and audit coverage
- roles and the CSRF header
- sensor-key ingest
- inventory CRUD, search and **CSV export**
- settings validation
- invalid readings and timestamps, and units with LIMITS NOT CONFIGURED
- **demo/real isolation**, enforced by the schema and by reset preserving real data
- error responses that hide internals
- **actual model loading and inference**: predictions on the six bundled samples must match `expected_predictions.csv` within 1e-4
- upload, corrupt files, and confinement of folder paths
- **missing-model fallback**: HTTP 503 with a clear message, and the rest of the app keeps working
- **severity-prediction gating**: always 409; a fake run carrying h7/hm7/m7 labels is rejected
- annotation validation (explicit label required, Nucleus rejected)
- readiness checks, and an export that never touches `manifests/`
- benchmark metrics matching the source files exactly

## 4. Presentation walkthrough (≈10 minutes)

Before the meeting: start the app and sign in as `admin`. Then open **Settings & Audit → Demo mode → Load demo dataset**. This creates 5 DEMO units, 7 DEMO items and 24 h of simulated readings, and starts the simulator. Everything it creates is labelled **DEMO DATA — NOT LIVE SENSOR DATA**. Remove it afterwards with **Reset (delete) demo dataset**; real records are untouched.

1. **Open the mobile dashboard.** On the phone (section 5), open the URL and sign in; the app can be added to the home screen. The Command Centre shows the counts listed below. Five tiles show the four statuses (`11_phone_command_centre.jpg`, `01_desktop_command_centre.jpg`).
   - Counts: storage units, corneal tissues, other items, active alerts, overdue checks, units in UNKNOWN status, and the last reading time.
   - Status tiles:
     - *Normal*: fridge A.
     - *Warning*: fridge B, which drifted into the warning band.
     - *Unknown*: the reagent fridge has stale readings, the incubator has **LIMITS NOT CONFIGURED**, and the freezer has never reported.
2. **Inspect storage status.** Open **Storage → DEMO-HS-01**.
   - The chart shows the configured limits and the warning band. The detail list shows the limits, protocol reference, interval, stale threshold, last valid reading and reading sources (`simulated`).
   - Point out that the demo thresholds are labelled *illustrative, not official*.
   - Real units get their limits from an authorised protocol. A unit without limits is never shown as compliant.
3. **Trigger and acknowledge a demo alert.**
   - Click **Demo alert scenarios → Above upper limit**. One simulated reading is written to the DEMO unit; real units cannot be targeted.
   - Open **Alerts**. There is a new CRITICAL alert `above_upper_bound` showing the rule, the 10.5 °C current value and the previous value, the threshold, the time and DEMO tag (`05_alerts_list.jpg`).
   - Open it, type a note and click **Acknowledge**. Then **Assign** it and **Resolve** it with details. The timeline, notification log and audit log record each step (`06_alert_acknowledged.jpg`).
   - Click *Above upper limit* again. No duplicate is created; the repeat counter increases. **Recover to normal** marks the condition cleared.
4. **Register a corneal tissue record.**
   - **Inventory → + Register item**.
   - Use a pseudonymous ID, category `cornea`, marker/study, unit, position, protocol deadline and review-due time.
   - Show the search, the filters, a status change, the audit history and **Export CSV** (`12_phone_inventory_registered.jpg`).
5. **Upload a microscopy image to the actual three-group model.**
   - **AI Cornea Analysis**. The status panel shows the exported `dinov2_linear_svm`, its SHA-256, the backbone revision and the recorded CV metrics (`07_ai_model_status.jpg`).
   - Choose images (a phone can take a photo or pick from its gallery), choose a folder, or use **Bundled samples**.
   - The results show the predicted source group, the probabilities for all three groups, metadata, runtime and CSV/JSON download (`08_ai_predictions.jpg`).
   - Read out the notice: *Research source-group classification only — not a corneal damage-severity assessment or a clinical diagnosis.*
6. **Show the scientific benchmark and its limitations.**
   - Open **Model Results**.
   - The erratum about duplicate fold grouping is shown first.
   - Then the ranking-uncertainty note: the RBF SVM scores 0.767 ± 0.075 against 0.762 ± 0.059 for the selected linear SVM, which is within the pre-declared 0.01 tie margin.
   - Then mean ± SD for all 15 candidates, the fold scores, pooled OOF macro-F1, balanced accuracy, per-class metrics, the confusion matrix, the selection rule, the configuration and the downloadable report files (`09_model_results.jpg`).
7. **Open the severity workspace.** **Severity Workspace** shows the genuine pending status (`10_severity_workspace.jpg`):
   - *No four-class severity model*.
   - 72 eligible PAMR images, 0 labelled, failing readiness checks.
   - Open an image and add an expert label to demonstrate the workflow: the marker and severity must be chosen explicitly, Nucleus images are refused, and edits are revised and audited. Then show **Export training manifest CSV**. It writes to `webapp/data/exports/`; `manifests/` is never modified.

## 5. Phone demo on a trusted local network

Only do this on a network you trust, such as a private home network or a hotspot from your own phone. Do **not** use it on public, guest or hospital networks.

1. Connect the laptop and the phone to the same trusted Wi-Fi.
2. Start in LAN mode. The script prints the URLs to use, e.g. `http://192.168.1.23:8000`:
   ```powershell
   powershell -ExecutionPolicy Bypass -File E:\cornea\webapp\scripts\start_app.ps1 -Lan
   ```
3. The first time, Windows Defender Firewall asks whether to allow `python.exe`. Allow it **for Private networks only**. Make sure the Wi-Fi profile is set to *Private* (Settings → Network → Wi-Fi → properties).
4. On the phone, open the printed URL and sign in. Prefer the `viewer` or `operator` account for the demo.
5. Afterwards, stop the server (Ctrl+C). Then remove the firewall rule if you added one, or restart without `-Lan`; it binds to 127.0.0.1 only by default.

Security constraints and limitations:
- **Plain HTTP on the LAN is not encrypted.** Anyone on the same network could read traffic, including the sign-in.
  - Use generated demo passwords only.
  - Use only DEMO data or pseudonymous research IDs.
- **Browser notifications and "install to home screen" need a secure context** (HTTPS or `localhost`). On the laptop (`http://127.0.0.1:8000`) both are permitted by the browser. Over plain-HTTP LAN the phone still shows in-app alerts and toasts, but no system notifications, and installation may be limited to a home-screen bookmark.
  - For full PWA behaviour on the phone, give uvicorn a certificate that the phone trusts, for example one created with `mkcert` for the laptop's LAN IP, with its root CA installed on the phone:
    ```powershell
    powershell -ExecutionPolicy Bypass -File E:\cornea\webapp\scripts\start_app.ps1 -Lan -CertFile lan.pem -KeyFile lan-key.pem
    ```
- This is not a public deployment. Do not port-forward it, tunnel it to the internet, or run the Vite dev server on `0.0.0.0`.
- Sessions use an HttpOnly, SameSite=Strict cookie, and every state-changing request must carry a custom header (CSRF guard). Failed logins are throttled. Responses carry security headers. Errors return a reference ID, never a stack trace.
- Uploaded images stay in `webapp/data/uploads/`. Nothing is sent to third-party services: no telemetry, CDNs or external APIs at runtime.

## 6. Configuration

| What | Where |
|---|---|
| Accounts (admin / operator / viewer) | `CS_*_USER`, `CS_*_PASSWORD` in `webapp/backend/.env` |
| E-mail (optional) | `CS_SMTP_HOST`, `CS_SMTP_PORT`, `CS_SMTP_USER`, `CS_SMTP_PASSWORD`, `CS_SMTP_FROM`, `CS_SMTP_STARTTLS`; then enable in Settings → Notifications |
| Storage limits, warning band, excursion duration, interval, protocol ref, door monitoring | per unit: Storage → unit → Configuration (admin) |
| Reading freshness (stale factor) | Settings → Monitoring |
| Alert rules on/off, deadline lead time, auto-resolve | Settings → Alert rules |
| Demo thresholds, simulator, show/hide demo data | Settings → Demo mode |
| Sensor ingest on/off, clock-skew tolerance | Settings → Sensor adapter |
| Inventory categories, statuses, closed statuses | Settings → Inventory |
| Data directory, session length, scheduler interval | `CS_DATA_DIR`, `CS_SESSION_HOURS`, `CS_SCHEDULER_INTERVAL_S` |

Roles:
- **Viewer** can read everything except the audit-log CSV.
- **Operator** can also record readings, import CSV, manage inventory, respond to alerts, run AI inference, annotate, and run demo scenarios.
- **Admin** can also manage units, limits, settings, sensor keys, the demo seed/reset and the audit export.

### Sensor integration contract

An admin generates a per-unit key on Storage → unit → Sensor adapter. The key is shown once and only its SHA-256 is stored. A gateway then posts readings:

```http
POST /api/ingest/readings
X-Sensor-Key: csk_...
Content-Type: application/json

{"unit_code": "FRIDGE-01", "temperature_c": 4.2, "recorded_utc": "2026-10-30T09:15:00Z",
 "sensor_status": "ok", "door_open": false}
```

How readings are handled:
- Each reading is stored with `source = "sensor"` and evaluated immediately.
- Use `"sensor_status": "error"` with an `error_code` to report probe faults.
- Send `door_open` only if the hardware really reports it.
- New adapter types can wrap this endpoint, or call `storage.add_reading(..., source="sensor")`.

## 7. How the main rules work

**Status:**
- **Normal**: a fresh, valid reading inside both configured limits, and outside any configured warning band.
- **Warning**: inside the limits but in the configured warning band, or the door is reported open.
- **Critical**: outside a configured limit.
- **Unknown**: no limits configured (**LIMITS NOT CONFIGURED**), no reading ever, a stale reading (older than interval × stale factor), or a sensor error.

**Alerts:**
- There is at most one unresolved alert per rule and scope, enforced by a unique index.
- A repeat increments `suppressed_repeats`. A higher severity escalates the same alert and notifies again.
- When a condition clears, `condition_active` is set to 0. The alert stays open for staff unless auto-resolve is on.
- A recurrence before resolution re-arms the same alert. After resolution, a recurrence opens a new alert.
- Stale data never clears a temperature alert.

**Scheduler:** a background task runs every 30 s. It runs the demo simulator if enabled, re-checks staleness and inventory deadlines and reviews, and retries pending e-mail deliveries.

**Demo isolation:**
- Demo rows carry `is_demo = 1`.
- SQLite constraints reject simulator readings that are not demo, and a trigger rejects any reading whose demo flag differs from its unit's.
- Real items cannot be placed in demo units.
- Reset deletes only `is_demo = 1` rows.
- Readings exports keep real and demo data separate.

## 8. Implemented vs. future integrations

| Area | Status |
|---|---|
| Storage units, configurable limits, manual / CSV / simulator readings, status logic, trends | **Implemented and tested** |
| Sensor ingest API with per-unit keys | **Implemented and tested with HTTP clients.** No physical sensor hardware has been connected or tested |
| Door-open monitoring | Implemented for sources that report it; no hardware currently reports it |
| Rule-based alerts, dedup, recovery, staff workflow, scheduler | **Implemented and tested** |
| In-app alerts (feed polled every 10 s, toasts, nav badge) | **Implemented** |
| Browser system notifications | Implemented. They work **only while the app is open** in a secure context with permission granted. The code path was not exercised in this session (the test browser had notifications blocked); not available over plain-HTTP LAN |
| E-mail via SMTP with delivery log and retries | Implemented; delivery log, skip, failure and retry paths are unit-tested with a stub channel. **Not tested against a real SMTP server.** Logged as "skipped" until configured |
| Web Push to a closed app, SMS, pager, hospital alerting | **Not implemented.** The notifier has a `Channel` interface for an approved integration |
| Inventory with pseudonymous IDs, deadlines, reviews, audit history, CSV export | **Implemented and tested** |
| Real h7/hm7/m7 model inference (upload, folder upload, project folder, bundled samples, CSV/JSON) | **Implemented and verified in the running app.** Bundled-sample outputs match the recorded predictions within 1e-4 |
| Benchmark display from saved artifacts | **Implemented.** All values come from `model_comparison_all.json` and `per_class_metrics_all.csv` |
| Expert severity annotation, readiness checks, training-manifest export | **Implemented and tested** |
| Four-class severity classifier | **Not available.** No verified labels exist. The UI and API are gated (HTTP 409); predictions would be served only after a validated run passes manifest, class-map and hash checks, and that wiring still needs verification at that time |
| Authentication | Local-demo accounts from environment variables only. **Not a production identity system** (no SSO, MFA or user management UI) |
| Clinical / operational validation | **None** |

## 9. Model facts shown in the app

- Selected model: `dinov2_linear_svm` (frozen `facebook/dinov2-small@ed25f3a31f01` + median imputation + standardisation + linear SVM, C = 0.01).
- Predicts the PAMR experimental source group `h7` / `hm7` / `m7`. It was trained on 64 images (15 / 14 / 35).
- Five-fold grouped CV:
  - mean outer-fold macro-F1 **0.762 ± 0.059**
  - pooled OOF macro-F1 **0.765**
  - balanced accuracy **0.756**
- These numbers are optimistic by an unknown amount because of the recorded duplicate-grouping erratum.
- Loaded from `exports/_verify_extract/cornea_hpc_pilot_export/` through the bundle's own `predict.py`, with its hash checks, on CPU. If that folder is missing, the app falls back to a checksum-verified extraction of `exports/cornea_hpc_pilot_export.zip`. It is never retrained.
- It must not be used for Control/Mild/Moderate/Severe, transplantation or safety decisions.
