# CorneaScope – System Flowcharts

These diagrams reflect the repository implementation as documented in `README.md`, `webapp/README.md`, the application backend, and the exported PAMR and Nucleus model manifests.

> **Research MVP only.** The current PAMR and Nucleus models predict experimental groups/conditions, not corneal damage severity. The four-class Control / Mild / Moderate / Severe classifier is not available because verified expert severity labels are absent.

## 1. Overall application flow

```mermaid
flowchart TD
    A([Start]) --> B[Launch CorneaScope]
    B --> C[Load configuration and initialise SQLite]
    C --> D[Initialise FastAPI services and background scheduler]
    D --> E[Load PAMR and Nucleus model bundles in background]
    E --> F[Sign in]
    F --> G{Credentials valid?}
    G -- No --> H[Reject login and apply throttling]
    H --> F
    G -- Yes --> I[Check user role and show dashboard]
    I --> J{Select module}

    J --> K[Storage monitoring]
    K --> K1[Manual / CSV / sensor reading]
    K1 --> K2[Validate unit, timestamp, value and source]
    K2 --> K3[Check limits, freshness and sensor status]
    K3 --> K4[Set Normal / Warning / Critical / Unknown]
    K4 --> K5[Evaluate alert rules, deduplicate and notify]
    K5 --> Z[Persist records and audit actions]

    J --> L[Corneal inventory]
    L --> L1[Register / search / update pseudonymous record]
    L1 --> L2[Validate fields, deadlines and storage location]
    L2 --> L3[Save record and history]
    L3 --> Z

    J --> M[Research AI]
    M --> M1[Upload image or choose dataset samples]
    M1 --> M2[Validate image and identify marker]
    M2 --> M3{Marker / task}
    M3 -->|PAMR| N[PAMR source-group model]
    M3 -->|Nucleus / DAPI| O[Nucleus condition model]
    N --> N1[Predict h7 / hm7 / m7]
    O --> O1[Predict Control / Hypo / Hypo+Met / Met]
    N1 --> Z
    O1 --> Z

    J --> P[Severity annotation workspace]
    P --> P1[Expert explicitly assigns Control / Mild / Moderate / Severe]
    P1 --> P2[Run label and grouped-data readiness checks]
    P2 --> Q{All readiness checks pass and validated model exists?}
    Q -->|No| R[Keep severity inference blocked]
    Q -->|Yes| S[Train / validate / verify severity model]
    S --> T[Enable severity prediction only after validation]
    R --> Z
    T --> Z

    Z --> U[Return status / results to frontend]
    U --> I
```

## 2. Image-analysis algorithm and model routing

```mermaid
flowchart TD
    A([Image submitted]) --> B[Check file type, size and image readability]
    B --> C{Valid image?}
    C -->|No| D[Return validation error]
    C -->|Yes| E[Record input metadata and image hash]
    E --> F{Choose matching marker workflow}

    F -->|PAMR| P1[Load verified PAMR export and pinned DINOv2 weights]
    P1 --> P2[RGB conversion; GIF uses first frame]
    P2 --> P3[Resize shortest edge 256; bicubic; centre crop 224; ImageNet normalization]
    P3 --> P4[Frozen DINOv2-small: CLS + mean patch representation]
    P4 --> P5[Median imputation and standardization]
    P5 --> P6[Class-balanced linear SVC, C = 0.01]
    P6 --> P7[Output source group: h7 / hm7 / m7]

    F -->|Nucleus / DAPI| N1[Load verified Nucleus export and pinned DINOv2 weights]
    N1 --> N2[Extract blue DAPI plane; grayscale fallback]
    N2 --> N3[Float normalization; zero-pad to square; area resize to 512]
    N3 --> N4[Build 224-pixel DINOv2 input; no centre crop]
    N4 --> N5[Extract frozen DINOv2 representation]
    N3 --> N6[Handcrafted features: intensity, GLCM, Gabor, LBP, HOG and thresholded morphology]
    N5 --> N7[Combine DINOv2 and handcrafted features]
    N6 --> N7
    N7 --> N8[Imputation, standardization and logistic regression, C = 0.1]
    N8 --> N9[Output condition: Control / Hypo / Hypo+Met / Met]

    F -->|Severity requested| S1[Require expert-verified severity annotations]
    S1 --> S2[Check four labels, duplicate groups and biological metadata]
    S2 --> S3{Readiness checks pass?}
    S3 -->|No| S4[Blocked: no severity model]
    S3 -->|Yes| S5[Grouped training and nested validation]
    S5 --> S6[Verify class map, model hash, feature schema and metrics]
    S6 --> S7[Enable severity prediction after successful verification]

    P7 --> R[Store prediction, provenance and audit record]
    N9 --> R
    S4 --> R
    S7 --> R
    D --> E2[Display validation error]
    R --> V[Display result with correct target and research-only warning]
```

## 3. Model target legend

| Workflow | Input marker | Current model / method | Output labels | Status |
|---|---|---|---|---|
| PAMR pilot | PAMR fluorescence | Frozen DINOv2-small representation + median imputation + standardization + linear SVC | h7, hm7, m7 | Implemented; exploratory source-group prediction |
| Nucleus pilot | Nucleus / DAPI | Frozen DINOv2-small + handcrafted descriptors + logistic regression | Control, Hypo, Hypo+Met, Met | Implemented; exploratory experimental-condition prediction |
| Damage severity | Expert-labelled eligible images | Intended separate four-class grouped training pipeline | Control, Mild, Moderate, Severe | Blocked; no verified severity labels / no trained severity model |

## 4. Storage status and alert decision flow

```mermaid
flowchart TD
    A([Reading received]) --> B[Validate source, unit, value and timestamp]
    B --> C{Valid?}
    C -->|No| D[Reject reading and record error]
    C -->|Yes| E[Store reading]
    E --> F{Limits configured?}
    F -->|No| U[Status = Unknown]
    F -->|Yes| G{Reading fresh and sensor healthy?}
    G -->|No| U
    G -->|Yes| H{Outside upper or lower limit?}
    H -->|Yes| CR[Status = Critical]
    H -->|No| I{Inside warning band or door reported open?}
    I -->|Yes| W[Status = Warning]
    I -->|No| N[Status = Normal]
    CR --> J[Evaluate alert rule]
    W --> J
    U --> K[Do not mark as compliant]
    N --> L[Evaluate recovery of existing condition]
    J --> M{Unresolved alert already exists?}
    M -->|Yes| R[Update repeat count / escalate if required]
    M -->|No| O[Create alert]
    O --> P[Notify and audit]
    R --> P
    L --> Q[Record recovery; keep staff resolution policy]
    K --> P
    P --> S([Update dashboard])
    Q --> S
```

## Implementation notes

- The app starts the API, database-backed services and scheduler. PAMR and Nucleus model loads happen in background threads; a missing model should not stop the storage/inventory modules.
- Each image must be routed to the matching marker-specific bundle. The PAMR export cannot be used for Nucleus, and neither research model is a severity model.
- Model bundles and local encoder weights are checksum-verified. The serving code loads the exported model; it does not retrain it during inference.
- Image probabilities are model estimates, not calibrated clinical probabilities.
- Grouped cross-validation is used in research benchmarks, but biological specimen identifiers are missing. Therefore current metrics are not proof of independent cornea-level generalization.
- Severity readiness must fail closed. Until an eligible verified severity model exists, severity inference remains unavailable; the Nucleus severity API returns HTTP 409.
