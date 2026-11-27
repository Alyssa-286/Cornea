# System Software – Cornea Project

This chapter describes the software environment, requirements and implemented processing logic for the Cornea repository. It is written against the current repository structure and exported model bundles, rather than a proposed design.

> **Research-system limitation:** CorneaScope is a research MVP, not a clinically validated diagnostic or operational system. Do not use it for patient care, donor-tissue acceptance, transplantation, or storage decisions. The repository currently contains no verified image-level labels for the four-class damage-severity task (Control, Mild, Moderate, Severe), so that classifier is deliberately unavailable.

## 6.1 About Software Requirements

### 6.1.1 System overview

The repository contains a research pipeline and a browser-based application called **CorneaScope**. The application combines cold-storage monitoring, corneal inventory, rule-based alerts, and separate research image-analysis modules.

The main software layers are:

| Layer | Technology / repository location | Responsibility |
|---|---|---|
| Browser interface | React 19, TypeScript, Vite and Recharts in `webapp/frontend/` | Responsive PWA screens, forms, charts, image upload and result presentation |
| Application/API server | Python, FastAPI and Uvicorn in `webapp/backend/corneascope_server/` | Authentication, API routes, validation, orchestration and serving the built frontend |
| Operational data | SQLite managed by the backend | Storage units, readings, inventory, alerts, users, sessions, audit records and prediction history |
| Image-research pipeline | Python package in `src/cornea_ml/` | Image audit, preprocessing, feature extraction, model benchmarking, training and inference |
| Research dashboard | Streamlit code in `app/` | Research-oriented audit, inference, model results and severity-annotation workspace |
| Configuration and evidence | `configs/`, `manifests/`, `reports/`, `exports/` and `docs/` | Dataset/task definitions, reproducibility manifests, reports, verified model bundles and runbooks |

The PWA frontend communicates with the FastAPI backend through its `/api` endpoints. In the normal local setup, one Uvicorn process serves both the API and the compiled frontend. SQLite is used for application records; research images and source datasets remain in separate repository data locations.

### 6.1.2 Software and runtime requirements

The project is Python-first, with a separate Node.js build toolchain for the web frontend.

| Software | Requirement / version recorded in the repository | Purpose |
|---|---|---|
| Operating system | Windows is the documented local setup; PowerShell scripts are supplied. Python components are portable in principle, subject to the pinned libraries and deployment configuration. | Development and local demonstration |
| Python | Python 3.10 or newer in the core package metadata; the CorneaScope setup/runbook uses Python 3.12. | Research code, API and model inference |
| Node.js and npm | Node.js 20 or newer with npm. | Install frontend packages and build the PWA |
| FastAPI and Uvicorn | FastAPI 0.115 or newer (below 1.0); Uvicorn 0.30 or newer. | HTTP API and application server |
| React / TypeScript / Vite | React 19, TypeScript 5.9 and Vite 8 in the frontend lockfile/package definition. | Browser UI and production build |
| SQLite | SQLite database accessed by the Python backend. | Persistent application records |
| NumPy / SciPy | NumPy 2.5.4 and SciPy 1.18.1 are pinned in the CorneaScope backend environment. | Numerical arrays, image descriptors and model feature operations |
| Pillow / Matplotlib | Pillow 13.0.0 and Matplotlib 3.11.2 are pinned in the backend environment. | Image loading/resizing and research plots |
| scikit-learn | scikit-learn 1.9.1 in the model-serving environment. | SVM, logistic regression, preprocessing pipelines and evaluation |
| PyTorch / Transformers / safetensors | PyTorch 2.14.1 CPU build, Transformers 4.57.1 and safetensors 0.8.0. | Loading the frozen DINOv2-small encoder and its local weights |
| PyYAML | PyYAML 6 or newer. | Reading project configuration |
| Nucleus training extras | torchvision 0.29.1 and XGBoost 3.4.1, installed separately as described by `requirements-nucleus.txt`. | Optional Nucleus benchmark candidates / image encoder comparisons |
| Testing tools | pytest 8 or newer; httpx 0.27 or newer for API tests. | Automated unit and integration tests |
| Browser | Current browser with JavaScript, local file/image upload and modern PWA support. | Access CorneaScope from desktop or phone |

**Environment note:** the top-level `requirements.txt` is for the research/core workflow and is not a substitute for the pinned CorneaScope runtime requirements in `webapp/backend/requirements.txt`. For an installation that loads the exported model, use the versions documented and pinned in the backend requirements and the matching exported bundle. Avoid mixing environments or upgrading model-serialization dependencies casually, because saved Python model objects depend on compatible library versions.

### 6.1.3 Hardware requirements

The normal CorneaScope demonstration and exported-model inference run on CPU; the documented application does not require a GPU. A modern laptop/desktop with sufficient memory for Python, the web server, browser and image model is suitable for the local research demonstration. The repository does not define a formal minimum CPU, RAM or disk specification, so a fixed minimum should not be claimed in a project report.

GPU/HPC resources are optional and mainly relevant to heavier training or embedding experiments. The PAMR and Nucleus training workflows can produce sizeable model bundles and temporary artifacts. Ensure sufficient free disk space for the source dataset, model checkpoints, generated views and reports.

### 6.1.4 Input and output requirements

**Image inputs**

- PAMR group inference accepts JPEG, PNG, TIFF, GIF, BMP and WebP image files in the application wrapper. GIF inference uses its first frame.
- The Nucleus pipeline accepts JPEG, PNG, TIFF and BMP. Its expected signal is DAPI fluorescence in the blue channel; grayscale input is supported as a fallback.
- The archive audit records format, dimensions, hashes, duplicate information and image-read errors. The documented archive audit found 75 images and no corrupt images.
- PAMR, Nucleus and ZO-1 are separate marker tasks. Their images must not be pooled or passed to the wrong marker-specific model.

**Operational inputs**

- Storage readings may be entered manually, imported as CSV, generated by the isolated demo simulator, or sent through the sensor-ingest API.
- Sensor readings include a unit code, temperature, UTC timestamp and sensor status; the optional door-open flag should be sent only when the sensor hardware actually provides it.
- Inventory records use pseudonymous identifiers and include applicable category, storage location/unit, position, deadlines and review information.

**Outputs**

- PAMR: predicted experimental source group (h7, hm7 or m7), per-class probability estimates and model/provenance metadata.
- Nucleus: predicted experimental condition (Control, Hypo, Hypo+Met or Met), confidence/probability details and image metadata.
- Storage/inventory: current status, trends, rule-based alerts, history, audit records and CSV exports.
- Research reports: manifests, model comparisons, confusion matrices, out-of-fold predictions, integrity hashes and downloadable CSV/JSON or report files.

The two image models predict different experimental targets. Neither predicts the intended damage-severity scale of Control, Mild, Moderate and Severe.

### 6.1.5 Functional requirements

1. The application shall authenticate users and enforce viewer, operator and administrator permissions.
2. The application shall record and display storage-unit readings from supported sources and evaluate them against configured limits and freshness rules.
3. The application shall create, deduplicate, escalate and recover rule-based alerts, while preserving staff actions in an audit history.
4. The application shall maintain searchable corneal inventory records with status history, deadline/review information and CSV export.
5. The application shall accept supported microscopy images and route them only to the matching PAMR or Nucleus model.
6. The application shall display model identity, target class names, result probabilities, integrity/readiness information and scientific-use warnings.
7. The system shall provide expert annotation and readiness checks for the future four-class severity dataset; it shall not train or expose a severity predictor while the required verified labels and model evidence are absent.
8. The system shall preserve demo-data isolation and keep model outputs, uploaded files and source research datasets in their designated locations.

### 6.1.6 Security, reliability and scientific requirements

- Passwords are checked against minimum-strength rules and stored as PBKDF2-HMAC-SHA256 hashes; sessions use protected cookies and role checks. Failed logins are throttled.
- State-changing browser requests use a CSRF header. The application adds security headers and avoids returning stack traces to users.
- Sensor keys are stored as hashes. Uploaded images are size/type checked and recorded with SHA-256 hashes; model bundles and checkpoints are verified against checksums before use.
- Demo records are marked and isolated from real records. Demo reset operations must not delete real application records.
- Model preprocessing and dependencies should match their exported manifests. Do not treat training-set performance or grouped cross-validation as independent clinical validation.
- The application and outputs must retain the research-only / not-for-clinical-use warning. Real patient data must not be used in this MVP.

## 6.2 About Algorithm

### 6.2.1 Overall application algorithm

1. Start the CorneaScope server and load configuration.
2. Initialise the SQLite database, authentication services, storage/inventory/alert services and research model services.
3. Preload the available PAMR and Nucleus model bundles in background threads; model-load failure is reported in the status panel and does not prevent unrelated application functions from running.
4. Run the background scheduler at its configured interval (30 seconds in the documented setup) to re-check stale readings, inventory deadlines/reviews, demo simulation and pending notifications.
5. Authenticate the user and verify the role required for the requested operation.
6. Display the dashboard and route each request to the relevant application module.
7. Validate the request, apply the module-specific rules, persist the result and add the appropriate audit entry.
8. Return the result to the frontend for display or export.

### 6.2.2 Storage monitoring and alert algorithm

1. Receive a reading from manual entry, CSV import or the sensor API.
2. Validate the unit, numeric temperature, timestamp, source and sensor status. Reject invalid data; do not treat a failed or stale sensor as a normal reading.
3. Store the accepted reading with its source and timestamp. For sensor input, validate the per-unit sensor key.
4. Check whether the unit has configured operational limits. If limits are missing, set status to **Unknown / Limits not configured**.
5. Check data freshness. If no reading exists, the latest reading is stale, or the sensor reports an error, set status to **Unknown**.
6. Otherwise compare the temperature with the configured lower/upper limits and warning band:
   - **Critical:** outside a configured limit.
   - **Warning:** within the limits but in the warning band, or the door is reported open.
   - **Normal:** a fresh valid reading is within limits and outside the warning band.
7. Evaluate alert rules. Keep at most one unresolved alert for a given rule and scope; repeated events increment the repeat counter, and a higher severity can escalate the existing alert.
8. When the condition clears, record recovery. Keep the alert open for staff unless auto-resolution is configured. Stale readings do not by themselves clear a temperature alert.
9. Notify through configured channels, update the UI and audit relevant changes.

### 6.2.3 PAMR image-classification algorithm (experimental source group)

The active PAMR export is the frozen **DINOv2-small + linear SVM** model. Its target is the three archive folder groups h7, hm7 and m7 from the PAMR seven-day hypothermia series.

1. Accept a supported image and validate that the image can be opened. For an animated GIF, use frame zero, matching the documented training/inference policy.
2. Locate the exported PAMR model bundle. Verify its archive and model/checkpoint integrity information; do not silently substitute a Nucleus or severity model.
3. Convert the image to RGB and apply the exported DINOv2 image processor: shortest-edge resize to 256 pixels, bicubic resampling, centre crop to 224 × 224 and ImageNet normalization.
4. Pass the image through the frozen DINOv2-small encoder. The representation combines the CLS token and mean patch token into the 768-dimensional image representation.
5. Apply the model pipeline: median imputation, feature standardization, and a class-balanced linear support-vector classifier (linear SVC, C = 0.01). The exported pipeline provides internal Platt-scaled probability estimates.
6. Return the predicted source group (h7, hm7 or m7), the estimates for each class, model identity and a research-only notice.
7. Store the inference record with input hash, model identity, timing and audit information.

The exported PAMR model was trained on 64 eligible images (h7 = 15, hm7 = 14, m7 = 35). Its model card reports grouped outer-fold macro-F1 of 0.762 ± 0.059. The repository lacks animal, cornea and field identifiers and has no independent external test set; these results must be described as exploratory image-level evidence, not proof of specimen-level generalization. Probabilities are not clinically calibrated. This model does not produce damage severity.

### 6.2.4 Nucleus image-classification algorithm (experimental condition)

The active Nucleus export is **DINOv2-small + handcrafted image descriptors + logistic regression**. It predicts experimental condition labels Control, Hypo, Hypo+Met and Met. It is a separate DAPI/Nucleus workflow.

1. Accept a supported Nucleus image and inspect image metadata/quality.
2. Extract the blue channel as the DAPI signal; use a grayscale plane for a single-channel image.
3. Convert the image plane to float32 in the range 0–1. Preserve aspect ratio by padding the shorter dimension with zeros to a square, then downsample to the canonical 512 × 512 input using area/BOX resampling. No denoising or model-input contrast stretch is applied.
4. Create the DINOv2 input by replicating the DAPI plane into three channels, resizing/padding to 224 × 224 without centre cropping, and applying ImageNet normalization. Extract the frozen 768-dimensional DINOv2-small representation (CLS token plus mean patch token).
5. Compute the handcrafted descriptors used by the exported model: intensity distribution, GLCM texture, Gabor responses, local binary patterns (LBP), histogram of oriented gradients (HOG), and Otsu-thresholded bright-signal morphology. These descriptors describe thresholded image signal; they are not validated cell-instance segmentation.
6. Concatenate the DINOv2 representation and handcrafted descriptors. Apply the saved imputation/standardization/classification pipeline; the selected classifier is logistic regression with C = 0.1.
7. Return the predicted experimental condition and associated model estimates, and store the result with provenance/audit metadata.

The current bundle contains 60 training originals (Control = 11, Hypo = 7, Hypo+Met = 14 and Met = 28), with augmented views used only as training views. Its report gives mean outer-fold macro-F1 0.676 ± 0.216 and balanced accuracy 0.703. Conditions were acquired in distinct sessions, specimen IDs are unavailable, and there is no independent test set. These results are exploratory condition classification only, not severity grading.

### 6.2.5 Four-class damage-severity workflow (currently gated)

The intended severity classes are Control, Mild, Moderate and Severe. The repository provides an annotation template, annotation workspace and readiness checks, but the current dataset has **zero verified image-level severity labels**. Therefore no four-class severity model is trained or available.

When experts provide labels, the intended safe workflow is:

1. An expert reviews each eligible image and explicitly assigns one allowed severity label; marker and image identity are retained.
2. Validate the image path/hash, the annotation value and any available animal, cornea, specimen or field identifiers.
3. Check all four classes have adequate unique duplicate-separated groups and that duplicate families cannot cross training/validation folds.
4. Prefer specimen-level grouping when biological identifiers are known. The existing pipeline can currently group duplicate clusters, but cannot perform specimen-level isolation when those IDs are absent.
5. Run the configured grouped training/validation procedure only when readiness checks pass; otherwise stop and report the missing requirements.
6. Verify the severity model manifest, exact class map, feature schema, model checksum, metrics and training manifest before making the model available.
7. Only then may the application enable severity inference. The Nucleus severity endpoint currently returns HTTP 409 while no eligible model exists.

Do not infer severity labels from treatment names, source folders, or the h7/hm7/m7 classes.

### 6.2.6 Model evaluation and selection

The PAMR group pilot uses nested grouped cross-validation: up to five outer folds and three inner folds, with duplicate clusters kept within a single fold. Candidate models are compared using mean outer-fold macro-F1, with fold variability and out-of-fold metrics also recorded. The Nucleus benchmark uses stratified group folds, five outer folds repeated with seeds 42, 43 and 44, and three inner folds for parameter selection. Nucleus augmentation is applied only to training originals; validation uses untouched originals. Imputation and standardization are fitted within each training fold to prevent preprocessing leakage.

Grouped cross-validation does not replace an independent external test set. Because animal/cornea/field IDs are not currently available, duplicate-group isolation is not the same as biological specimen-level validation.

## 6.3 About Flowchart

The flowcharts for the implemented CorneaScope application and its image-analysis routing are maintained in the repository at:

- [System flowcharts](SYSTEM_FLOWCHART.md)
- [HPC runbooks](HPC_RUNBOOK.md) and [Nucleus HPC runbook](HPC_NUCLEUS_RUNBOOK.md)

The main application flow is: start services → authenticate and check role → select a module → validate input → execute its rule/model pipeline → persist records and audit entries → display results. Image requests are routed to the matching marker-specific model. Severity follows a separate expert-annotation and readiness gate and remains blocked until suitable verified labels and a valid severity model are present.

---

## Repository files referenced

- `README.md` – repository structure, research tasks and operating instructions.
- `webapp/README.md` – CorneaScope PWA, installation, features and safety/security notes.
- `configs/cornea.yaml` – research task definitions and preprocessing/evaluation configuration.
- `webapp/backend/requirements.txt`, `requirements-nucleus.txt`, `webapp/frontend/package.json` – runtime dependencies.
- `exports/_verify_extract/cornea_hpc_pilot_export/MODEL_CARD.md` – PAMR model target, architecture, validation and limitations.
- `exports/nucleus_final_export/MODEL_CARD.md` and `reports/NUCLEUS_DEMO_REPORT.md` – Nucleus model and experimental-condition workflow.
- `reports/data_audit.md` and `manifests/severity_labels_template.csv` – current data audit and expert severity-label template.
